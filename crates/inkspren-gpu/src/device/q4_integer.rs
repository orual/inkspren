use std::{ffi::OsStr, sync::Arc};

use super::super::{
    abi::{HotArgs, MoeBatchArgs},
    model::{E, FF, NEXP, TOPK},
    prefill::PrefillPolicy,
    Result,
};
use crate::driver::{Buffer, Context, Function, LaunchConfig, PushKernelArg, Stream};

pub(super) fn q4_integer_enabled(
    iq3: bool,
    prefill: PrefillPolicy,
    selection: Option<&OsStr>,
) -> bool {
    !iq3 && prefill.is_fast() && selection.is_none_or(|value| value == "1")
}

pub(super) const fn q4_integer_words(width: usize) -> usize {
    // Two counters, two assignment lists, <= width + NEXP three-word matrix tiles,
    // TOPK * FF/32 packed activation groups per token, and TOPK * E FP16 down output planes.
    let q_groups = TOPK * (FF / 32);
    2 + NEXP * 3 + width * (2 * TOPK + 3 + q_groups * 10 + TOPK * (E / 2))
}

pub(super) struct Q4Integer {
    plan: Function,
    pack: Function,
    sparse: Function,
    matrix: Function,
    down_q3k_quant: Function,
    down_q3k: Function,
    down_q3k_sum: Function,
    #[cfg(feature = "cuda")]
    down: [Function; 3],
    narrow: Option<Buffer<u32>>,
    narrow_width: usize,
}

/// Token-local words the grouped down needs at `sum_off`: TOPK output planes, then the SiTU
/// activation as packed groups (routed_q4_scratch.h).
#[cfg(feature = "cuda")]
pub(crate) const Q4_DOWN_WORDS: usize = TOPK * E + TOPK * FF / 32 * 10;

impl Q4Integer {
    pub(super) fn new(ctx: &Arc<Context>, sparse: &Function, narrow_width: usize) -> Result<Self> {
        let module = crate::driver::load_module(
            ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/routed_q4.module")),
        )?;
        Ok(Self {
            plan: module.load_function("k_q4_route_plan")?,
            pack: module.load_function("k_q4_route_quantize")?,
            sparse: sparse.clone(),
            matrix: module.load_function("k_q4_route_matrix")?,
            down_q3k_quant: module.load_function("k_q3k_route_down_quantize")?,
            down_q3k: module.load_function("k_q3k_route_down")?,
            down_q3k_sum: module.load_function("k_q3k_down_sum")?,
            #[cfg(feature = "cuda")]
            down: [
                module.load_function("k_q4_route_down_quantize")?,
                module.load_function("k_q4_route_down")?,
                module.load_function("k_q4_route_down_sum")?,
            ],
            narrow: None,
            narrow_width,
        })
    }

    // The planner and packer publish every live word before it is read.
    fn scratch<'a>(
        narrow: &'a mut Option<Buffer<u32>>,
        narrow_width: usize,
        stream: &Arc<Stream>,
        wide: Option<&'a mut Buffer<u32>>,
    ) -> Result<&'a mut Buffer<u32>> {
        if let Some(wide) = wide {
            return Ok(wide);
        }
        if narrow.is_none() {
            *narrow = Some(unsafe { stream.alloc(q4_integer_words(narrow_width))? });
        }
        Ok(narrow.as_mut().unwrap())
    }

    pub(super) fn submit(
        &mut self,
        stream: &Arc<Stream>,
        weights: &Buffer<u8>,
        act: &mut Buffer<f32>,
        args: HotArgs<MoeBatchArgs>,
        ff: usize,
        wide: Option<&mut Buffer<u32>>,
    ) -> Result<()> {
        let batch = args.moe;
        let count = batch.token_count as usize;
        let scratch = Self::scratch(&mut self.narrow, self.narrow_width, stream, wide)?;
        assert!(q4_integer_words(count) <= scratch.len());
        assert!(batch.arena_base as usize + batch.arena_stride as usize <= act.len());
        let config = |x, y, threads| LaunchConfig {
            grid_dim: (x, y, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let is_q3k = batch.moe.gu_row_bytes as usize == (E / 256) * 110;
        // The unchanged staging path has already queued canonical slots on this stream.
        unsafe {
            stream
                .launch_builder(&self.plan)
                .arg(&mut *act)
                .arg(&batch)
                .arg(&mut *scratch)
                .launch(config(1, 1, 256))?;
            stream
                .launch_builder(&self.pack)
                .arg(&mut *act)
                .arg(&batch)
                .arg(&mut *scratch)
                .launch(config((E / 32).div_ceil(16) as u32, count as u32, 128))?;
            if !is_q3k {
                stream
                    .launch_builder(&self.sparse)
                    .arg(weights)
                    .arg(&mut *act)
                    .arg(&args)
                    .arg(&mut *scratch)
                    .launch(config((ff / 4) as u32, (count * TOPK).min(32) as u32, 128))?;
            }
            stream
                .launch_builder(&self.matrix)
                .arg(weights)
                .arg(act)
                .arg(&args)
                .arg(scratch)
                .launch(config((ff / 64) as u32, count.min(256) as u32, 128))?;
        }
        Ok(())
    }

    /// Wave32 INT8 WMMA grouped Q3_K down projection over the plan `submit` left in scratch.
    pub(super) fn submit_down_q3k(
        &mut self,
        stream: &Arc<Stream>,
        weights: &Buffer<u8>,
        act: &mut Buffer<f32>,
        args: HotArgs<MoeBatchArgs>,
        wide: Option<&mut Buffer<u32>>,
    ) -> Result<()> {
        let batch = args.moe;
        let count = batch.token_count as usize;
        let scratch = Self::scratch(&mut self.narrow, self.narrow_width, stream, wide)?;
        assert!(q4_integer_words(count) <= scratch.len());
        assert!(batch.arena_base as usize + batch.arena_stride as usize <= act.len());
        let config = |x, y| LaunchConfig {
            grid_dim: (x, y, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let total_groups = TOPK * (batch.moe.dn_row_bytes as usize / 110) * 8;
        unsafe {
            stream
                .launch_builder(&self.down_q3k_quant)
                .arg(&mut *act)
                .arg(&batch)
                .arg(&mut *scratch)
                .launch(config(total_groups.div_ceil(16) as u32, count as u32))?;
            stream
                .launch_builder(&self.down_q3k)
                .arg(weights)
                .arg(&mut *act)
                .arg(&args)
                .arg(&mut *scratch)
                .launch(config((E / 64) as u32, (count + NEXP).min(256) as u32))?;
            stream
                .launch_builder(&self.down_q3k_sum)
                .arg(act)
                .arg(&batch)
                .arg(scratch)
                .launch(config((E / 128) as u32, count as u32))?;
        }
        Ok(())
    }

    /// Down projection over the plan `submit` left in the same scratch: busy experts' tiles
    /// and each sparse assignment read their down rows once per job, not once per token.
    #[cfg(feature = "cuda")]
    pub(super) fn submit_down(
        &mut self,
        stream: &Arc<Stream>,
        weights: &Buffer<u8>,
        act: &mut Buffer<f32>,
        args: HotArgs<MoeBatchArgs>,
        wide: Option<&mut Buffer<u32>>,
    ) -> Result<()> {
        let batch = args.moe;
        let count = batch.token_count as usize;
        let [quantize, down, sum] = &self.down;
        let scratch = Self::scratch(&mut self.narrow, self.narrow_width, stream, wide)?;
        assert!(q4_integer_words(count) <= scratch.len());
        assert!(batch.arena_base as usize + batch.arena_stride as usize <= act.len());
        let config = |x, y| LaunchConfig {
            grid_dim: (x, y, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(quantize)
                .arg(&mut *act)
                .arg(&batch)
                .launch(config((TOPK * FF / 32 / 16) as u32, count as u32))?;
            stream
                .launch_builder(down)
                .arg(weights)
                .arg(&mut *act)
                .arg(&args)
                .arg(scratch)
                .launch(config((E / 32) as u32, (count * TOPK).min(512) as u32))?;
            stream
                .launch_builder(sum)
                .arg(act)
                .arg(&batch)
                .launch(config((E / 128) as u32, count as u32))?;
        }
        Ok(())
    }
}

#[test]
fn busy_tiles_fit_the_width_bound() {
    for assignments in 8usize..=4096 * TOPK {
        assert!(assignments.div_ceil(16) <= assignments / TOPK);
    }
}

#[test]
fn q4_fast_defaults_to_integer_with_explicit_float_comparison() {
    for iq3 in [true, false] {
        for prefill in [
            PrefillPolicy::Fast,
            PrefillPolicy::Reference,
            PrefillPolicy::ReferenceWide,
        ] {
            let eligible = !iq3 && prefill == PrefillPolicy::Fast;
            assert_eq!(q4_integer_enabled(iq3, prefill, None), eligible);
            assert_eq!(
                q4_integer_enabled(iq3, prefill, Some(OsStr::new("1"))),
                eligible
            );
            assert!(!q4_integer_enabled(iq3, prefill, Some(OsStr::new("0"))));
        }
    }
}
