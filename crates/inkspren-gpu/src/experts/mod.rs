#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) mod bridge;
pub(crate) mod dispatch;
pub(crate) mod routed_mmvq;
pub(crate) mod spill;

use self::dispatch::{
    load_formats, stack_range, DownFormat, ExpertRows, GuFormat, PostOffsets,
};
use self::routed_mmvq::{MmvqWeights, RoutedMmvq};
use crate::model::{ExpertScale, Iq3Experts, Situ, E, FF, TOPK};
use crate::schedule::prefill::{iq3_switch, FAST_PREFILL_WIDTH};
use crate::Result;
use crate::driver::{Buffer, DevicePtr, Function, LaunchConfig, PushKernelArg, Stream};
use std::{ffi::OsStr, sync::Arc};

#[repr(C)]
struct Rows {
    x: u32,
    routes: u32,
    y: u32,
    stride: i32,
}

// Matches the 16-byte kernel parameter in routed_gu.hip.
unsafe impl crate::driver::DeviceRepr for Rows {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct ExpertAddress {
    pub gu: u64,
    pub down: u64,
}

unsafe impl crate::driver::DeviceRepr for ExpertAddress {}

const _: () = assert!(size_of::<ExpertAddress>() == 16 && align_of::<ExpertAddress>() == 8);

const GROUP_WIDTH: usize = 4;

// Sum of ceil(assignments[e] / GROUP_WIDTH) over at most NEXP populated experts.
fn max_tiles(assignments: usize) -> usize {
    let populated = assignments.min(super::model::NEXP);
    (assignments + (GROUP_WIDTH - 1) * populated) / GROUP_WIDTH
}

const MATRIX_MIN: usize = 8;
const Q8_GROUPS: usize = E / 32;
const Q8_ROW_WORDS: usize = Q8_GROUPS * 9;
const DOWN_Q8_ROW_WORDS: usize = TOPK * (FF / 32) * 9;
const SPARSE_GRID_Y: u32 = 32;
const MATRIX_GRID_Y: u32 = 128;

fn matrix_tile_bound(original: u32, live: u32) -> u32 {
    // Each nonempty tile needs one surviving assignment, but consumed at
    // least MATRIX_MIN assignments in the original full group budget.
    (original / MATRIX_MIN as u32).min(live)
}

struct MatrixProjection {
    direct: Function,
    indirect: Function,
}

impl MatrixProjection {
    fn kernel(&self, indirect: bool) -> &Function {
        if indirect {
            &self.indirect
        } else {
            &self.direct
        }
    }
}

fn q8_gu_formats(value: Option<&OsStr>, fast_defaults: bool) -> Option<bool> {
    match value {
        None => fast_defaults.then_some(true),
        Some(value) if value == "all" => Some(true),
        Some(value) if value == "1" => Some(false),
        _ => None,
    }
}

#[test]
fn native_expert_comparison_options_override_defaults() {
    for defaults in [false, true] {
        assert_eq!(q8_gu_formats(None, defaults), defaults.then_some(true));
        for (value, expected) in [("0", None), ("1", Some(false)), ("all", Some(true))] {
            assert_eq!(q8_gu_formats(Some(OsStr::new(value)), defaults), expected);
        }
        assert_eq!(iq3_switch(None, defaults), defaults);
        assert!(iq3_switch(Some(OsStr::new("1")), defaults));
        assert!(!iq3_switch(Some(OsStr::new("0")), defaults));
        assert_eq!(mmvq_full(None, defaults).unwrap(), defaults.then_some(true));
        for (value, expected) in [("off", None), ("gu", Some(false)), ("full", Some(true))] {
            assert_eq!(
                mmvq_full(Some(OsStr::new(value)), defaults).unwrap(),
                expected
            );
        }
        assert!(mmvq_full(Some(OsStr::new("invalid")), defaults).is_err());
    }
}

fn mmvq_full(value: Option<&OsStr>, fast_defaults: bool) -> Result<Option<bool>> {
    match value {
        None => Ok(fast_defaults.then_some(true)),
        Some(value) if value == "off" => Ok(None),
        Some(value) if value == "gu" => Ok(Some(false)),
        Some(value) if value == "full" => Ok(Some(true)),
        _ => Err(crate::ModelError::InvalidMmvqEnv.into()),
    }
}

struct Q8Gu {
    all_formats: bool,
    quantize: Function,
    projection: [MatrixProjection; 5],
}

struct PairGu {
    group: Function,
    projection: [MatrixProjection; 5],
}

struct Q8Down {
    quantize: Function,
    projection: [MatrixProjection; 3],
    pair: [MatrixProjection; 3],
}

struct Matrix {
    group: Function,
    group_tail: Function,
    gu: [MatrixProjection; 5],
    down: [MatrixProjection; 3],
    sparse: Option<SparseProjection>,
    q8_gu: Option<Q8Gu>,
    q8_down: Option<Q8Down>,
    pair: Option<PairGu>,
}

struct SparseProjection {
    gu: [MatrixProjection; 5],
    down: [MatrixProjection; 3],
}

struct Projection {
    direct: Function,
    indirect: Function,
    grouped: Function,
    grouped_indirect: Function,
}

impl Projection {
    fn kernel(&self, grouped: bool, indirect: bool) -> &Function {
        match (grouped, indirect) {
            (false, false) => &self.direct,
            (false, true) => &self.indirect,
            (true, false) => &self.grouped,
            (true, true) => &self.grouped_indirect,
        }
    }
}

pub(super) struct WideExpertScratch {
    capacity: usize,
    assignments: super::cache::DedicatedBuffer<u32>,
    tiles: super::cache::DedicatedBuffer<u32>,
    tile_count: super::cache::DedicatedBuffer<u32>,
    act: super::cache::DedicatedBuffer<f32>,
    projected: super::cache::DedicatedBuffer<f32>,
    q8: super::cache::DedicatedBuffer<u32>,
}

impl WideExpertScratch {
    pub(super) fn bytes(capacity: usize) -> usize {
        let slots = capacity * TOPK;
        let q8_words = capacity * DOWN_Q8_ROW_WORDS;
        (slots + Self::tile_words(slots) + 3 + slots * (FF + E) + q8_words) * size_of::<u32>()
    }

    fn tile_words(slots: usize) -> usize {
        let matrix = slots / MATRIX_MIN;
        // The paired queue stores at most one u32 per original N16 descriptor.
        (max_tiles(slots) + matrix) * 3 + matrix
    }

    pub(super) fn allocate(stream: &Arc<Stream>, capacity: usize) -> Result<Option<Self>> {
        use super::cache::DedicatedBuffer;
        macro_rules! alloc {
            ($words:expr) => {
                match DedicatedBuffer::allocate_words(
                    stream,
                    $words,
                                    )? {
                    Some(buffer) => buffer,
                    None => return Ok(None),
                }
            };
        }
        let slots = capacity * TOPK;
        // The planner writes the live descriptors/counts and both projections fill every
        // live assignment before reduction; the stream never consumes an unwritten tail.
        Ok(Some(Self {
            capacity,
            assignments: alloc!(slots),
            tiles: alloc!(Self::tile_words(slots)),
            tile_count: alloc!(3),
            act: alloc!(slots * FF),
            projected: alloc!(slots * E),
            q8: alloc!(capacity * DOWN_Q8_ROW_WORDS),
        }))
    }

    pub(super) fn retire(self) -> std::result::Result<(), crate::driver::Error> {
        let results = [
            self.q8.retire(),
            self.assignments.retire(),
            self.tiles.retire(),
            self.tile_count.retire(),
            self.act.retire(),
            self.projected.retire(),
        ];
        results.into_iter().collect()
    }
}

pub(super) struct NativeExperts {
    stream: Arc<Stream>,
    gu: [Projection; 5],
    down: [Projection; 3],
    reduce: Function,
    reduce_post: Function,
    reduce_post_prefix: Function,
    route_group: Function,
    pub(super) spill_mask: Function,
    matrix: Option<Matrix>,
    assignments: Buffer<u32>,
    tiles: Buffer<u32>,
    tile_count: Buffer<u32>,
    act: Buffer<f32>,
    projected: Buffer<f32>,
    q8_scratch: Option<Buffer<u32>>,
    failed: Buffer<u32>,
    mmvq: Option<(RoutedMmvq, bool)>,
    capacity: usize,
}

impl NativeExperts {
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(super) fn activations(&self) -> &Buffer<f32> {
        &self.act
    }

    pub fn new(stream: &Arc<Stream>, capacity: usize, fast_defaults: bool) -> Result<Self> {
        let ctx = stream.context();
        let module = crate::driver::load_module(
            ctx,
            include_bytes!(concat!(env!("OUT_DIR"), "/routed_gu.module")),
        )?;
        let projection = |name: &str| -> Result<Projection> {
            Ok(Projection {
                direct: module.load_function(&format!("k_routed_{name}_direct"))?,
                indirect: module.load_function(&format!("k_routed_{name}_indirect"))?,
                grouped: module.load_function(&format!("k_grouped_{name}_direct"))?,
                grouped_indirect: module.load_function(&format!("k_grouped_{name}_indirect"))?,
            })
        };
        let has_wmma = crate::driver::has_wmma(ctx);
        let matrix = if capacity >= MATRIX_MIN && has_wmma {
            let bounded = capacity == FAST_PREFILL_WIDTH;
            let suffix = if bounded { "_bounded" } else { "" };
            let projection = |family: &str, name: &str| -> Result<MatrixProjection> {
                Ok(MatrixProjection {
                    direct: module.load_function(&format!("k_{family}_{name}_direct{suffix}"))?,
                    indirect: module
                        .load_function(&format!("k_{family}_{name}_indirect{suffix}"))?,
                })
            };
            let gu = |family| {
                load_formats(GuFormat::ALL, |f| {
                    projection(family, &format!("gu_{}", f.suffix()))
                })
            };
            let down = |family| {
                load_formats(DownFormat::ALL, |f| {
                    projection(family, &format!("down_{}", f.suffix()))
                })
            };
            let q8_gu_formats =
                q8_gu_formats(std::env::var_os("INK_IQ3_Q8_GU").as_deref(), fast_defaults);
            let pair = (bounded && q8_gu_formats == Some(true))
                .then(|| -> Result<_> {
                    let projection = |name| -> Result<_> {
                        Ok(MatrixProjection {
                            direct: module
                                .load_function(&format!("k_wmma_q8_gu_{name}_direct_pair"))?,
                            indirect: module
                                .load_function(&format!("k_wmma_q8_gu_{name}_indirect_pair"))?,
                        })
                    };
                    Ok(PairGu {
                        group: module.load_function("k_wmma_group_pair")?,
                        projection: load_formats(GuFormat::ALL, |f| projection(f.suffix()))?,
                    })
                })
                .transpose()?;
            Some(Matrix {
                pair,
                group: module.load_function("k_wmma_group")?,
                group_tail: module.load_function("k_wmma_group_tail")?,
                gu: gu("wmma")?,
                down: down("wmma")?,
                q8_gu: q8_gu_formats
                    .map(|all_formats| -> Result<_> {
                        Ok(Q8Gu {
                            all_formats,
                            quantize: module.load_function("k_route_quantize_q8")?,
                            projection: load_formats(GuFormat::ALL, |f| {
                                projection("wmma_q8", &format!("gu_{}", f.suffix()))
                            })?,
                        })
                    })
                    .transpose()?,
                q8_down: iq3_switch(
                    std::env::var_os("INK_IQ3_Q8_DOWN").as_deref(),
                    fast_defaults,
                )
                .then(|| -> Result<_> {
                    let module = crate::driver::load_module(
                        ctx,
                        include_bytes!(concat!(env!("OUT_DIR"), "/routed_down_q8.module")),
                    )?;
                    let load = |t, suffix| -> Result<_> {
                        Ok(MatrixProjection {
                            direct: module
                                .load_function(&format!("k_routed_down_mmq_{t}_direct{suffix}"))?,
                            indirect: module.load_function(&format!(
                                "k_routed_down_mmq_{t}_indirect{suffix}"
                            ))?,
                        })
                    };
                    Ok(Q8Down {
                        quantize: module.load_function("k_routed_down_quant_q8")?,
                        projection: load_formats(DownFormat::ALL, |f| load(f.suffix(), ""))?,
                        pair: load_formats(DownFormat::ALL, |f| load(f.suffix(), "_pair"))?,
                    })
                })
                .transpose()?,
                sparse: bounded
                    .then(|| -> Result<_> {
                        Ok(SparseProjection {
                            gu: gu("grouped")?,
                            down: down("grouped")?,
                        })
                    })
                    .transpose()?,
            })
        } else {
            None
        };
        let mmvq = mmvq_full(std::env::var_os("INK_IQ3_MMVQ").as_deref(), fast_defaults)?
            .map(|full| -> Result<_> { Ok((RoutedMmvq::new(stream)?, full)) })
            .transpose()?;
        let slots = capacity * TOPK;
        Ok(Self {
            stream: stream.clone(),
            gu: load_formats(GuFormat::ALL, |f| projection(&format!("gu_{}", f.suffix())))?,
            down: load_formats(DownFormat::ALL, |f| {
                projection(&format!("down_{}", f.suffix()))
            })?,
            reduce: module.load_function("k_routed_reduce")?,
            reduce_post: module.load_function("k_routed_reduce_post")?,
            reduce_post_prefix: module.load_function("k_routed_reduce_post_prefix")?,
            route_group: module.load_function("k_routed_group")?,
            spill_mask: module.load_function("k_routed_spill_mask")?,
            assignments: stream.alloc_zeros(slots)?,
            tiles: stream.alloc_zeros(
                (max_tiles(slots) + matrix.as_ref().map_or(0, |_| slots / MATRIX_MIN)) * 3,
            )?,
            tile_count: stream.alloc_zeros(1 + usize::from(matrix.is_some()))?,
            matrix,
            act: stream.alloc_zeros(slots * FF)?,
            projected: stream.alloc_zeros(slots * E)?,
            q8_scratch: None,
            failed: stream.alloc_zeros(1)?,
            mmvq,
            capacity,
        })
    }

    pub(super) fn matrix_enabled(&self, rows: ExpertRows) -> bool {
        let min_tokens = if self.mmvq.is_some() {
            super::routed_mmvq::MAX_GROUPED_TOKENS + 1
        } else {
            MATRIX_MIN
        };
        !rows.sibling_independent && rows.tokens >= min_tokens && self.matrix.is_some()
    }

    fn first_live(&self, rows: ExpertRows, post_rows: usize) -> usize {
        if self.matrix_enabled(rows) {
            rows.tokens - post_rows
        } else {
            0
        }
    }

    pub(super) fn staging_rows(
        &self,
        rows: ExpertRows,
        len: usize,
        post_rows: usize,
        wide: Option<&WideExpertScratch>,
    ) -> Result<usize> {
        rows.validate(len, wide.map_or(self.capacity, |w| w.capacity))?;
        Ok(self.first_live(rows, post_rows))
    }

    pub(super) fn future_workspace_bytes(&self) -> usize {
        self.matrix.as_ref().map_or(0, |m| {
            if m.q8_down.is_some() {
                self.capacity * DOWN_Q8_ROW_WORDS * size_of::<u32>()
            } else if m.q8_gu.is_some() {
                self.capacity * Q8_ROW_WORDS * size_of::<u32>()
            } else {
                0
            }
        })
    }

    pub(super) fn supports_wide_prefill(&self) -> bool {
        self.matrix.as_ref().is_some_and(|matrix| {
            matrix.q8_gu.as_ref().is_some_and(|gu| gu.all_formats) && matrix.q8_down.is_some()
        })
    }

    /// The asynchronous failure flag every native launch can raise; `EXPERT_FAILURE` explains it.
    pub(super) fn failed(&self) -> &Buffer<u32> {
        &self.failed
    }

    pub fn check(&self) -> Result<()> {
        let mut failed = [0u32];
        self.stream.memcpy_dtoh(&self.failed, &mut failed[..])?;
        if failed[0] != 0 {
            return Err(crate::ModelError::ExpertKernelFailed.into());
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.stream.memset_zeros(&mut self.failed)?;
        Ok(())
    }

    /// All producers, consumers and buffer retirement are on `stream`.
    /// Indirect addresses are indexed by physical ID and must point to allocations owned
    /// through the last queued use. The allocator may not retire them before a stream fence.
    /// In addressed mode `weights` is not accessed. A fused post is single-token only;
    /// its aligned PB weights, history and disjoint arena spans must be valid on this stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit(
        &mut self,
        layer: usize,
        slot: usize,
        weights: &Buffer<u8>,
        pb: &Buffer<u8>,
        experts: &Iq3Experts,
        arena: &mut Buffer<f32>,
        rows: ExpertRows,
        situ: Situ,
        addresses: Option<&Buffer<ExpertAddress>>,
        post: Option<(&mut Buffer<f32>, PostOffsets, [u32; 3])>,
        post_rows: usize,
        generation: bool,
        trial: bool,
        wide: Option<&mut WideExpertScratch>,
        implants: &mut super::implant::GpuPatchStack,
    ) -> Result<()> {
        let first = self.first_live(rows, post_rows);
        let matrix_enabled = self.matrix_enabled(rows);
        let stream = &self.stream;
        let (capacity, assignments_buf, tiles_buf, count_buf, act_buf, projected_buf) = (
            self.capacity,
            &mut self.assignments,
            &mut self.tiles,
            &mut self.tile_count,
            &mut self.act,
            &mut self.projected,
        );
        let leased = wide.is_some();
        let (capacity, assignments_buf, tiles_buf, count_buf, act_buf, projected_buf, wide_q8) =
            match wide {
                Some(w) => (
                    w.capacity,
                    w.assignments.buffer_mut(),
                    w.tiles.buffer_mut(),
                    w.tile_count.buffer_mut(),
                    w.act.buffer_mut(),
                    w.projected.buffer_mut(),
                    Some(w.q8.buffer_mut()),
                ),
                None => (
                    capacity,
                    assignments_buf,
                    tiles_buf,
                    count_buf,
                    act_buf,
                    projected_buf,
                    None,
                ),
            };
        debug_assert!(rows.validate(arena.len(), capacity).is_ok());
        let mut wide_q8 = wide_q8;
        debug_assert!((1..=rows.tokens).contains(&post_rows));
        let (gu, down) = experts.matrices();
        let gf = GuFormat::bound(gu.ty);
        let df = DownFormat::bound(down.ty);
        let (gi, di) = (gf as usize, df as usize);
        let [gscale, dscale] = match *experts {
            Iq3Experts::Scaled {
                gu_scale,
                down_scale,
                ..
            } => [Some(gu_scale), Some(down_scale)],
            Iq3Experts::Unscaled { .. } => [None, None],
            Iq3Experts::Mixed { scales, .. } => scales.map_or([None, None], |s| s.map(Some)),
        };
        let mut gu_ptr = 0u64;
        let mut down_ptr = 0u64;
        let _weight_reads = if addresses.is_none() {
            // The stack geometry was checked against this buffer when the set was loaded.
            let gu = stack_range(gu, E);
            let down = stack_range(down, FF);
            let (base, guard) = weights.device_ptr(stream);
            gu_ptr = super::driver::address(base) + gu.start as u64;
            down_ptr = super::driver::address(base) + down.start as u64;
            Some(guard)
        } else {
            None
        };
        let (parameters, _pb_read) = pb.device_ptr(stream);
        let scale = |scale: Option<ExpertScale>| -> u64 {
            scale.map_or(0, |s| super::driver::address(parameters) + u64::from(s.pb_offset()))
        };
        let gscale = scale(gscale);
        let dscale = scale(dscale);
        let mut table = 0u64;
        let _table_read = addresses.map(|records| {
            assert_eq!(records.len(), super::model::NEXP);
            let (ptr, guard) = records.device_ptr(stream);
            table = super::driver::address(ptr);
            guard
        });
        let tokens = u32::try_from(rows.tokens)?;
        let row = Rows {
            x: u32::try_from(rows.x)?,
            routes: u32::try_from(rows.routes)?,
            y: u32::try_from(rows.y)?,
            stride: rows.stride,
        };
        let grid = |x, y, z| LaunchConfig {
            grid_dim: (x, y, z),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let grouped = tokens > 1;
        let assignments = u32::try_from(rows.tokens * TOPK)?;
        let indirect = addresses.is_some();
        let tiles = u32::try_from(max_tiles(assignments as usize))?;
        let proj_y = if grouped { tiles } else { TOPK as u32 };
        let (inv_beta, inv_linear_beta) = (situ.inv_beta, situ.inv_linear_beta);
        let matrix = self.matrix.as_ref().filter(|_| matrix_enabled);
        let q8 = matrix
            .and_then(|m| m.q8_gu.as_ref())
            .filter(|q| q.all_formats || gf == GuFormat::Iq3Xxs);
        let q8_down = matrix.and_then(|m| m.q8_down.as_ref());
        let pair = matrix
            .and_then(|m| m.pair.as_ref())
            .filter(|_| leased && post_rows >= 32);
        if (q8.is_some() || q8_down.is_some()) && wide_q8.is_none() && self.q8_scratch.is_none() {
            // GU and down issue in order on this stream; down reuses the same backing.
            let words = if matrix.is_some_and(|m| m.q8_down.is_some()) {
                DOWN_Q8_ROW_WORDS
            } else {
                Q8_ROW_WORDS
            };
            self.q8_scratch = Some(unsafe { stream.alloc(self.capacity * words)? });
        }
        // The vector-only path and singleton stay unchanged. Busy-expert
        // eligibility uses the full group even for just one live assignment.
        let first_assignment = u32::try_from(first * TOPK)?;
        let sparse_capacity = u32::try_from(
            max_tiles((assignments - first_assignment) as usize).min(super::model::NEXP * 2),
        )?;
        let matrix_max = matrix_tile_bound(assignments, assignments - first_assignment);
        let sparse = matrix.as_ref().and_then(|m| m.sparse.as_ref());
        let matrix_y = if sparse.is_some() {
            matrix_max.min(MATRIX_GRID_Y)
        } else {
            matrix_max
        };
        let wide_matrix_y = if leased && rows.tokens > FAST_PREFILL_WIDTH {
            assert!(sparse.is_some() && rows.tokens > FAST_PREFILL_WIDTH);
            matrix_max.min(1024)
        } else {
            matrix_y
        };
        let proj_y = if sparse.is_some() {
            sparse_capacity.min(SPARSE_GRID_Y)
        } else if matrix.is_some() {
            sparse_capacity
        } else {
            proj_y
        };
        let mmvq_grouped = grouped
            && !matrix_enabled
            && rows.tokens <= super::routed_mmvq::MAX_GROUPED_TOKENS;
        let mmvq_gu = self.mmvq.is_some() && ((generation && !grouped) || mmvq_grouped);
        let mmvq_down = self.mmvq.as_ref().is_some_and(|(_, full)| *full)
            && ((generation && !grouped) || mmvq_grouped);
        // All scratch belongs to this stream. Each valid reduction operand is published in its original slot.
        unsafe {
            if grouped {
                let plan = matrix.as_ref().map_or(&self.route_group, |m| {
                    if first == 0 {
                        &m.group
                    } else {
                        &m.group_tail
                    }
                });
                let plan = pair.map_or(plan, |pair| &pair.group);
                let mut call = stream.launch_builder(plan);
                call.arg(&*arena)
                    .arg(&row)
                    .arg(&assignments)
                    .arg(&mut *assignments_buf)
                    .arg(&mut *tiles_buf)
                    .arg(&mut *count_buf);
                if matrix.is_some() {
                    call.arg(&sparse_capacity);
                    if pair.is_some() {
                        call.arg(&matrix_max);
                    }
                    if pair.is_some() || first != 0 {
                        call.arg(&first_assignment);
                    }
                }
                call.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            if let Some((mmvq, _)) = self.mmvq.as_mut().filter(|_| mmvq_gu) {
                if grouped {
                    mmvq.grouped_gate_up(
                        gi,
                        MmvqWeights {
                            stack: gu_ptr,
                            table,
                            scale: gscale,
                        },
                        &*arena,
                        row.x,
                        row.stride,
                        rows.tokens,
                        proj_y as usize,
                        &mut *act_buf,
                        &*assignments_buf,
                        &*tiles_buf,
                        &*count_buf,
                        situ.beta,
                        situ.linear_beta,
                    )?;
                } else {
                    mmvq.gate_up(
                        gi,
                        MmvqWeights {
                            stack: gu_ptr,
                            table,
                            scale: gscale,
                        },
                        &*arena,
                        row.x,
                        row.routes,
                        &mut *act_buf,
                        situ.beta,
                        situ.linear_beta,
                    )?;
                }
            } else {
                let gu = sparse.map_or_else(
                    || self.gu[gi].kernel(grouped, indirect),
                    |p| p.gu[gi].kernel(indirect),
                );
                let mut call = stream.launch_builder(gu);
                call.arg(&gu_ptr)
                    .arg(&table)
                    .arg(&gscale)
                    .arg(&*arena)
                    .arg(&mut *act_buf)
                    .arg(&row)
                    .arg(&situ.beta)
                    .arg(&situ.linear_beta)
                    .arg(&inv_beta)
                    .arg(&inv_linear_beta);
                if grouped {
                    call.arg(&*assignments_buf)
                        .arg(&*tiles_buf)
                        .arg(&*count_buf);
                }
                call.launch(grid((FF / 4) as u32, proj_y, 1))?;
            }

            if let Some(m) = matrix {
                let first_live = first as u32;
                let mut call = if let Some(q8) = q8 {
                    let scratch = wide_q8.as_deref_mut().or(self.q8_scratch.as_mut()).unwrap();
                    stream
                        .launch_builder(&q8.quantize)
                        .arg(&*arena)
                        .arg(&row)
                        .arg(&first_live)
                        .arg(&*count_buf)
                        .arg(&mut *scratch)
                        .launch(grid(Q8_GROUPS.div_ceil(16) as u32, post_rows as u32, 1))?;
                    let projection = pair.map_or(&q8.projection[gi], |pair| &pair.projection[gi]);
                    let mut call = stream.launch_builder(projection.kernel(indirect));
                    call.arg(&gu_ptr)
                        .arg(&table)
                        .arg(&gscale)
                        .arg(&*scratch)
                        .arg(&mut *act_buf)
                        .arg(&first_live);
                    call
                } else {
                    let mut call = stream.launch_builder(m.gu[gi].kernel(indirect));
                    call.arg(&gu_ptr)
                        .arg(&table)
                        .arg(&gscale)
                        .arg(&*arena)
                        .arg(&mut *act_buf)
                        .arg(&row);
                    call
                };
                call.arg(&situ.beta)
                    .arg(&situ.linear_beta)
                    .arg(&inv_beta)
                    .arg(&inv_linear_beta)
                    .arg(&*assignments_buf)
                    .arg(&*tiles_buf)
                    .arg(&*count_buf)
                    .arg(&sparse_capacity);
                if pair.is_some() {
                    call.arg(&matrix_max);
                }
                call.launch(grid((FF / 64) as u32, wide_matrix_y, 1))?;
            }

            if let Some((mmvq, _)) = self.mmvq.as_mut().filter(|_| mmvq_down) {
                if grouped {
                    mmvq.grouped_down(
                        di,
                        MmvqWeights {
                            stack: down_ptr,
                            table,
                            scale: 0,
                        },
                        assignments as usize,
                        proj_y as usize,
                        &*act_buf,
                        &mut *projected_buf,
                        &*assignments_buf,
                        &*tiles_buf,
                        &*count_buf,
                    )?;
                } else if let Some((cs, offsets, _)) = post {
                    return mmvq.down_post(
                        di,
                        MmvqWeights {
                            stack: down_ptr,
                            table,
                            scale: dscale,
                        },
                        arena,
                        row.routes,
                        row.y,
                        act_buf,
                        &mut self.failed,
                        pb,
                        cs,
                        offsets,
                    );
                } else {
                    mmvq.down(
                        di,
                        MmvqWeights {
                            stack: down_ptr,
                            table,
                            scale: 0,
                        },
                        &*arena,
                        row.routes,
                        &*act_buf,
                        &mut *projected_buf,
                    )?;
                }
            } else {
                let down = sparse.map_or_else(
                    || self.down[di].kernel(grouped, indirect),
                    |p| p.down[di].kernel(indirect),
                );
                let mut call = stream.launch_builder(down);
                call.arg(&down_ptr).arg(&table);
                if !grouped {
                    call.arg(&*arena);
                }
                call.arg(&*act_buf).arg(&mut *projected_buf);
                if grouped {
                    call.arg(&*assignments_buf)
                        .arg(&*tiles_buf)
                        .arg(&*count_buf);
                } else {
                    call.arg(&row);
                }
                call.launch(grid((E / 4) as u32, proj_y, 1))?;
            }

            if let Some(m) = matrix {
                if let Some(q8) = q8_down {
                    let scratch = wide_q8.or(self.q8_scratch.as_mut()).unwrap();
                    stream
                        .launch_builder(&q8.quantize)
                        .arg(&*act_buf)
                        .arg(&mut *scratch)
                        .arg(&*assignments_buf)
                        .arg(&*tiles_buf)
                        .arg(&*count_buf)
                        .arg(&sparse_capacity)
                        .launch(grid((FF / 128) as u32, matrix_y, 1))?;
                    let paired = pair.is_some();
                    let projection = if paired { &q8.pair } else { &q8.projection };
                    let mut call = stream.launch_builder(projection[di].kernel(indirect));
                    call.arg(&down_ptr)
                        .arg(&table)
                        .arg(&*scratch)
                        .arg(&mut *projected_buf)
                        .arg(&*assignments_buf)
                        .arg(&*tiles_buf)
                        .arg(&*count_buf)
                        .arg(&sparse_capacity);
                    if paired {
                        call.arg(&matrix_max);
                    }
                    call.launch(grid((E / 64) as u32, wide_matrix_y, 1))?;
                } else {
                    stream
                        .launch_builder(m.down[di].kernel(indirect))
                        .arg(&down_ptr)
                        .arg(&table)
                        .arg(&*act_buf)
                        .arg(&mut *projected_buf)
                        .arg(&*assignments_buf)
                        .arg(&*tiles_buf)
                        .arg(&*count_buf)
                        .arg(&sparse_capacity)
                        .launch(grid((E / 64) as u32, matrix_y, 1))?;
                }
            }
            let had_post = post.is_some();
            if let Some((cs, ref offsets, prefix)) = post {
                debug_assert_eq!(first, 0);
                if tokens == 1 {
                    stream
                        .launch_builder(&self.reduce_post)
                        .arg(&dscale)
                        .arg(&*projected_buf)
                        .arg(&mut *arena)
                        .arg(&mut self.failed)
                        .arg(&row)
                        .arg(pb)
                        .arg(cs)
                        .arg(offsets)
                        .launch(grid((E / 128) as u32, 1, 1))?;
                } else {
                    stream
                        .launch_builder(&self.reduce_post_prefix)
                        .arg(&dscale)
                        .arg(&*projected_buf)
                        .arg(&mut *arena)
                        .arg(&mut self.failed)
                        .arg(&row)
                        .arg(pb)
                        .arg(cs)
                        .arg(offsets)
                        .arg(&tokens)
                        .arg(&prefix[0])
                        .arg(&prefix[1])
                        .arg(&prefix[2])
                        .launch(LaunchConfig {
                            grid_dim: ((E / 32) as u32, 1, 1),
                            block_dim: (32, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            } else {
                let mut call = stream.launch_builder(&self.reduce);
                call.arg(&dscale);
                if first == 0 {
                    call.arg(&*projected_buf)
                        .arg(&mut *arena)
                        .arg(&mut self.failed)
                        .arg(&row)
                        .launch(grid((E / 128) as u32, tokens, 1))?;
                } else {
                    debug_assert!(!had_post);
                    // Keep original flat GU/down slots; rebase only the reduction view.
                    let delta = first as i64 * i64::from(row.stride);
                    let live = Rows {
                        x: (i64::from(row.x) + delta) as u32,
                        routes: (i64::from(row.routes) + delta) as u32,
                        y: (i64::from(row.y) + delta) as u32,
                        stride: row.stride,
                    };
                    let projected = projected_buf.slice(first * TOPK * E..rows.tokens * TOPK * E);
                    call.arg(&projected)
                        .arg(&mut *arena)
                        .arg(&mut self.failed)
                        .arg(&live)
                        .launch(grid((E / 128) as u32, post_rows as u32, 1))?;
                }
            }
            if generation && tokens == 1 {
                implants
                    .run_moe_sensors_decode(stream, arena, act_buf, layer, slot, row.routes, 0)?;
                implants
                    .run_moe_persona_decode(stream, arena, act_buf, layer, row.routes, 0, row.y)?;
            }
            if trial {
                // Single-stream speculative trial: the grouped persona MoE down
                // runs for every trial row between the reduce and the post
                // convolution, uncounted; the trial transaction replays accepted
                // rows. Ordinary prefill (trial unset) keeps scalar-only persona.
                implants.run_moe_persona_trial(
                    stream,
                    arena,
                    act_buf,
                    layer,
                    row.routes,
                    row.stride,
                    row.y,
                    tokens,
                )?;
            }
            implants.run_moe_writers(
                stream,
                arena,
                act_buf,
                layer,
                slot,
                generation,
                trial,
                first as u32,
                post_rows as u32,
                row.routes,
                row.y,
                row.stride,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Engine, SessionKind};

    #[test]
    fn grouped_tile_bound_includes_sparse_tail() {
        assert_eq!(max_tiles(32), 32);
        assert_eq!(max_tiles(128), 128);
        assert_eq!(max_tiles(2048), 608);
        // One token above each four-wide tile maximizes rounding slack.
        let counts = (0..128).map(|e| if e < 8 { 17usize } else { 13 });
        let total = counts.clone().sum();
        assert_eq!(
            counts.map(|n| n.div_ceil(4)).sum::<usize>(),
            max_tiles(total)
        );
    }

    #[test]
    fn sparse_and_matrix_metadata_bounds_cover_realistic_counts() {
        let assignments = 2048usize;
        for pattern in 0..8usize {
            let mut routes = [0usize; 128];
            for a in 0..assignments {
                let expert = (a.wrapping_mul(97) + (a / 8).wrapping_mul(59)) % (1 << pattern);
                routes[expert] += 1;
            }
            let mut sparse = 0;
            let mut matrix = 0;
            for count in routes {
                if count >= MATRIX_MIN {
                    matrix += count.div_ceil(16);
                } else {
                    sparse += count.div_ceil(GROUP_WIDTH);
                }
            }
            assert!(matrix <= assignments / 8 && sparse <= max_tiles(assignments).min(256));
        }
    }

    #[test]
    #[ignore = "requires the guarded gfx1201 slot and canonical IQ3 GGUF"]
    fn matrix_and_sparse_prefill_agree_with_reversed_singletons() -> std::result::Result<(), Box<dyn std::error::Error>> {
        use crate::model::RuntimeExperts;
        let batch = 15;
        let model = std::env::var("INK_TEST_IQ3_MODEL")?;
        assert_eq!(std::env::var("INK_IQ3_EXPERTS").as_deref(), Ok("native"));
        let mut e = Engine::load(
            &model,
            128,
            0,
            SessionKind::Command,
            inkspren_core::guidance::Guidance::Off,
        )?;
        let stride = e.arena.stride as usize;
        assert!(e.prefill_width >= batch);
        let x = e.arena.fin as usize;
        let routes = e.arena.sel_log as usize;
        let y = e.arena.part as usize;
        let mut exercised = [false; 5];
        for (layer, metadata) in e.model.layers.iter().enumerate() {
            let RuntimeExperts::Iq3(experts) = &metadata.experts else {
                unreachable!()
            };
            use inkspren_core::gguf::{T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_IQ3_XXS};
            let family = match experts {
                Iq3Experts::Unscaled { .. } => 4,
                Iq3Experts::Mixed { .. } => unreachable!("expected IQ3 checkpoint"),
                Iq3Experts::Scaled { gu, .. } => match gu.matrix().ty {
                    T_IQ2_XXS => 0,
                    T_IQ2_XS => 1,
                    T_IQ2_S => 2,
                    T_IQ3_XXS => 3,
                    _ => unreachable!(),
                },
            };
            if exercised[family] {
                continue;
            }
            exercised[family] = true;
            for t in 0..batch {
                let base = (batch - 1 - t) * stride;
                let input: Vec<f32> = (0..E)
                    .map(|i| (((i * 71 + t * 29) % 211) as f32 - 105.0) / 128.0)
                    .collect();
                let mut route = [0.0f32; 2 * TOPK];
                // Cover a ragged WMMA tile (127), a ten-row busy tile (1),
                // a five-row sparse tail (0), and singleton experts.
                route[(t + 2) % TOPK] = 127.0;
                let mut j = 0;
                for s in 0..TOPK {
                    if s != (t + 2) % TOPK {
                        route[s] = if t < 10 && j == 0 {
                            1.0
                        } else if t >= 10 && j == 0 {
                            0.0
                        } else {
                            (2 + t * 7 + j) as f32
                        };
                        j += 1;
                    }
                    route[s + TOPK] = (s + 1) as f32 / 36.0;
                }
                e.device
                    .stream
                    .memcpy_htod(&input, &mut e.device.act.slice_mut(base + x..base + x + E))?;
                e.device.stream.memcpy_htod(
                    &route,
                    &mut e
                        .device
                        .act
                        .slice_mut(base + routes..base + routes + 2 * TOPK),
                )?;
                e.device.iq3_experts(
                    &e.model,
                    layer,
                    layer,
                    experts,
                    ExpertRows {
                        x: base + x,
                        routes: base + routes,
                        y: base + y,
                        stride: -(stride as i32),
                        tokens: 1,
                        sibling_independent: false,
                    },
                    None,
                    false,
                    false,
                    1,
                )?;
            }
            e.device.check_experts()?;
            let read = |e: &Engine| -> Result<Vec<Vec<u32>>> {
                (0..batch)
                    .map(|t| {
                        let base = (batch - 1 - t) * stride + y;
                        let vals = e
                            .device
                            .stream
                            .clone_dtoh(&e.device.act.slice(base..base + E))?;
                        assert!(vals.iter().all(|x| x.is_finite()));
                        Ok(vals.into_iter().map(f32::to_bits).collect())
                    })
                    .collect()
            };
            let scalar = read(&e)?;
            let oldest = (batch - 1) * stride;
            e.device.iq3_experts(
                &e.model,
                layer,
                layer,
                experts,
                ExpertRows {
                    x: oldest + x,
                    routes: oldest + routes,
                    y: oldest + y,
                    stride: -(stride as i32),
                    tokens: batch,
                    sibling_independent: false,
                },
                None,
                false,
                false,
                batch,
            )?;
            e.device.check_experts()?;
            let grouped = read(&e)?;
            let mut error = 0.0;
            let mut energy = 0.0;
            let mut worst = 0.0f64;
            let mut peak = 0.0f64;
            for (want, actual) in scalar.iter().flatten().zip(grouped.iter().flatten()) {
                let exact = f64::from(f32::from_bits(*want));
                let found = f64::from(f32::from_bits(*actual));
                let delta = (exact - found).abs();
                energy += exact * exact;
                error += delta * delta;
                worst = worst.max(delta);
                peak = peak.max(exact.abs());
            }
            let relative_rms = (error / energy).sqrt();
            let max_over_peak = worst / peak;
            eprintln!("[native IQ3 witness] family={family} layer={layer} batch={batch} relative_rms={relative_rms:.8e} max_over_peak={max_over_peak:.8e}");
            assert!(relative_rms <= 0.005 && max_over_peak <= 0.02);
        }
        assert_eq!(exercised, [true; 5]);
        Ok(())
    }
    #[test]
    #[ignore = "requires the guarded gfx1201 slot and canonical IQ3 GGUF"]
    fn grouped_arithmetic_is_independent_of_bin_insertion_order() -> std::result::Result<(), Box<dyn std::error::Error>> {
        use crate::model::{RuntimeExperts, RuntimeModel};
        const BATCH: usize = 23;
        const Y: usize = E + 2 * TOPK;
        const STRIDE: usize = Y + E;
        let model = RuntimeModel::load_runtime(&std::env::var("INK_TEST_IQ3_MODEL")?)?;
        let ctx = crate::driver::new_context(crate::driver::device_ordinal()?)?;
        crate::driver::validate_device(&ctx)?;
        let stream = ctx.new_stream()?;
        let pb = stream.clone_htod(&model.pb)?;
        let mut native = NativeExperts::new(&stream, BATCH, false)?;
        let mut arena = vec![f32::NAN; STRIDE * BATCH];
        for (t, row) in arena.as_chunks_mut::<STRIDE>().0.iter_mut().enumerate() {
            for (k, x) in row[..E].iter_mut().enumerate() {
                *x = (((k * 71 + t * 29) % 211) as f32 - 105.0) / 128.0;
            }
            let hot = (t + 2) % TOPK;
            for slot in 0..TOPK {
                row[E + slot] = if slot == hot {
                    127.0
                } else if slot == (hot + 1) % TOPK {
                    if t < 17 {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    (2 + (t * TOPK + slot) % 125) as f32
                };
                row[E + TOPK + slot] = (slot + 1) as f32 / 36.0;
            }
        }
        for layer in [0, 20] {
            let RuntimeExperts::Iq3(experts) = &model.layers[layer].experts else {
                unreachable!()
            };
            let set = &model.weights[layer];
            let mut packed = vec![0; set.size()];
            set.pack(&model.g, &mut packed);
            let weights = stream.clone_htod(&packed)?;
            let mut implants = crate::implant::GpuPatchStack::new(
                &stream,
                inkspren_core::implant::PatchPlan::default(),
            )?;
            let mut run = |reverse: bool, live: usize| -> Result<_> {
                let mut act = stream.clone_htod(&arena)?;
                let first = if reverse { (BATCH - 1) * STRIDE } else { 0 };
                let stride = if reverse {
                    -(STRIDE as i32)
                } else {
                    STRIDE as i32
                };
                // The two descriptors address the same disjoint physical fields. Only the
                // logical order changes; each result still lands in its original arena row.
                unsafe {
                    native.submit(
                        layer,
                        layer,
                        &weights,
                        &pb,
                        experts,
                        &mut act,
                        ExpertRows {
                            x: first,
                            routes: first + E,
                            y: first + Y,
                            stride,
                            tokens: BATCH,
                            sibling_independent: false,
                        },
                        model.situ,
                        None,
                        None,
                        live,
                        false,
                        false,
                        None,
                        &mut implants,
                    )?;
                }
                native.check()?;
                let permutation = stream.clone_dtoh(&native.assignments)?;
                let hot = &permutation[live * TOPK - live..live * TOPK];
                if live == 1 {
                    let counts = stream.clone_dtoh(&native.tile_count)?;
                    let tiles = stream.clone_dtoh(&native.tiles)?;
                    let base = max_tiles(TOPK).min(super::super::model::NEXP * 2);
                    let busy = tiles[base * 3..(base + counts[1] as usize) * 3]
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .find(|tile| tile[0] == 127)
                        .expect("busy expert must remain WMMA with one live assignment");
                    assert_eq!(busy[2], 1);
                    assert_eq!(permutation[busy[1] as usize] as usize / TOPK, BATCH - 1);
                }
                // Permutations use logical token/slot. Map both back to physical rows.
                let hot: Vec<_> = hot
                    .iter()
                    .map(|&assignment| {
                        let (token, slot) =
                            (assignment as usize / TOPK, assignment as usize % TOPK);
                        let physical = if reverse { BATCH - 1 - token } else { token };
                        assert_eq!(arena[physical * STRIDE + E + slot], 127.0);
                        physical
                    })
                    .collect();
                let raw = stream.clone_dtoh(&act)?;
                let output: Vec<_> = raw
                    .as_chunks::<STRIDE>()
                    .0
                    .iter()
                    .enumerate()
                    .flat_map(|(physical, row)| {
                        let token = if reverse {
                            BATCH - 1 - physical
                        } else {
                            physical
                        };
                        let kept = token >= BATCH - live;
                        row[Y..].iter().map(move |value| {
                            assert_eq!(value.is_finite(), kept);
                            value.to_bits()
                        })
                    })
                    .collect();
                Ok((hot, output))
            };
            let (forward_bin, forward_output) = run(false, BATCH)?;
            let (reverse_bin, reverse_output) = run(true, BATCH)?;
            let (last_bin, last_output) = run(true, 1)?;
            assert_eq!(last_bin, vec![0]);
            assert_eq!(&last_output[..E], &reverse_output[..E]);
            // The half-padded tile must receive different operands, not merely different
            // ordering among the same rows in its first full tile.
            let tail = |bin: &[usize]| {
                bin[16..]
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>()
            };
            assert_ne!(tail(&forward_bin), tail(&reverse_bin));
            assert_eq!(
                forward_output
                    .iter()
                    .zip(&reverse_output)
                    .position(|(a, b)| a != b),
                None,
                "layer {layer}"
            );
            eprintln!(
                "[native IQ3 permutation] layer {layer}: {} words exact, tail {:?} → {:?}",
                forward_output.len(),
                tail(&forward_bin),
                tail(&reverse_bin)
            );
        }
        Ok(())
    }
}
