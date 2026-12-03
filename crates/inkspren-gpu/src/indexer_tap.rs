//! Opt-in teacher-attention & hidden-state tap for Lightning Indexer distillation.
//!
//! Activated ONLY when `INK_INDEXER_TAP_DIR` is set in the environment. Zero
//! overhead when disabled. Captures exact pre-attention normed hidden states
//! (`xin[1]` for keys, `xin[0]` for sampled queries), exact post-clip scaled
//! `Q` and `R`, `sink`, `relbias`, and exact post-conv/post-clip KV cache keys
//! from all 8 full-attention visits during exact dense prefill, and atomically
//! writes `shard.bin` to `INK_INDEXER_TAP_DIR`.

use crate::cache::Geometry;
use crate::device::Device;
use crate::driver::{Buffer, DevicePtrMut, Stream};
use crate::model::abi::Argument;
use crate::model::arena::Arena;
use crate::model::{RuntimeModel, E, EXT, HD, NH, NKV, NREL};
use crate::Result;
use inkspren_core::traversal::Visit;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TapPackHkArgs {
    pub(crate) out_f16: [u32; 2],
    pub(crate) arena_base: u32,
    pub(crate) arena_stride: u32,
    pub(crate) xk_off: u32,
    pub(crate) rows: u32,
}
const _: () = assert!(size_of::<TapPackHkArgs>() == 24 && align_of::<TapPackHkArgs>() == 4);
unsafe impl Argument for TapPackHkArgs {}

const NUM_FULL_VISITS: usize = 8;
const QK_CLIP: f32 = 22.627_417;
const REL_CLIP: f32 = 8.0;
const INV_SQRT_HD: f32 = 0.088_388_35; // 1.0 / sqrt(128.0)

pub(crate) struct IndexerTap {
    dir: PathBuf,
    seq_len: usize,
    q_pos: Vec<u32>,
    full_slots: [u32; NUM_FULL_VISITS],
    full_layers: [usize; NUM_FULL_VISITS],
    visit_count: usize,
    // Per-visit accumulated host buffers (f16 bit patterns as u16)
    h_k: Vec<Vec<u16>>,      // [8][L * E]
    h_q: Vec<Vec<u16>>,      // [8][M * E]
    q_scaled: Vec<Vec<u16>>, // [8][M * NH * HD]
    r_scaled: Vec<Vec<u16>>, // [8][M * NH * NREL]
    sink: Vec<Vec<f32>>,     // [8][M * NH]
    // Reusable compact GPU buffer for f16-packed h_k [rows * E] (2.3 MB for 512 rows)
    gpu_hk: Option<Buffer<u16>>,
    // Small reusable host scratch buffers for sampled query rows only (M=192 total)
    hq_scratch: Vec<f32>,
    q_scratch: Vec<f32>,
    r_scratch: Vec<f32>,
    s_scratch: Vec<f32>,
}

impl IndexerTap {
    /// Returns `Some(IndexerTap)` iff `indexer_tap_dir` is configured and `seq_len >= 512`.
    pub(crate) fn from_options(
        seq_len: usize,
        sparse: &inkspren_core::runtime::SparseOptions,
    ) -> Option<Self> {
        let dir = sparse.indexer_tap_dir.as_ref().filter(|d| !d.as_os_str().is_empty())?;
        if seq_len < 512 {
            return None;
        }
        let num_queries = sparse.indexer_tap_queries.clamp(16, seq_len);

        let q_pos = sample_query_positions(seq_len, num_queries);
        let m = q_pos.len();
        Some(Self {
            dir: dir.clone(),
            seq_len,
            q_pos,
            full_slots: [u32::MAX; NUM_FULL_VISITS],
            full_layers: [0; NUM_FULL_VISITS],
            visit_count: 0,
            h_k: (0..NUM_FULL_VISITS).map(|_| vec![0u16; seq_len * E]).collect(),
            h_q: (0..NUM_FULL_VISITS).map(|_| vec![0u16; m * E]).collect(),
            q_scaled: (0..NUM_FULL_VISITS)
                .map(|_| vec![0u16; m * NH * HD])
                .collect(),
            r_scaled: (0..NUM_FULL_VISITS)
                .map(|_| vec![0u16; m * NH * NREL])
                .collect(),
            sink: (0..NUM_FULL_VISITS).map(|_| vec![0f32; m * NH]).collect(),
            gpu_hk: None,
            hq_scratch: vec![0.0f32; E],
            q_scratch: vec![0.0f32; NH * HD],
            r_scratch: vec![0.0f32; NH * NREL],
            s_scratch: vec![0.0f32; NH],
        })
    }

    fn slot_index(&mut self, visit: Visit) -> Option<usize> {
        let s = visit.slot as u32;
        for i in 0..self.visit_count {
            if self.full_slots[i] == s {
                return Some(i);
            }
        }
        if self.visit_count < NUM_FULL_VISITS {
            let idx = self.visit_count;
            self.full_slots[idx] = s;
            self.full_layers[idx] = visit.layer;
            self.visit_count += 1;
            return Some(idx);
        }
        None
    }

    /// Ensure `gpu_hk` has space for `rows * E` f16 values and return `TapPackHkArgs`
    /// for launching `k_tap_pack_hk_f16` on the active prefill arena.
    pub(crate) fn prepare_hk_pack(
        &mut self,
        stream: &Arc<Stream>,
        rows: usize,
        arena_stride: u32,
        xk_off: u32,
    ) -> Result<TapPackHkArgs> {
        let need = rows * E;
        let realloc = match &self.gpu_hk {
            Some(buf) => buf.len() < need,
            None => true,
        };
        if realloc {
            self.gpu_hk = Some(stream.alloc_zeros::<u16>(need)?);
        }
        let buf = self.gpu_hk.as_mut().expect("gpu_hk allocated");
        let (ptr, _guard) = buf.device_ptr_mut(stream);
        let addr = ptr as usize as u64;
        let arena_base = if rows <= 1 {
            0
        } else {
            (rows - 1) as u32 * arena_stride
        };
        Ok(TapPackHkArgs {
            out_f16: [addr as u32, (addr >> 32) as u32],
            arena_base,
            arena_stride,
            xk_off,
            rows: rows as u32,
        })
    }

    /// Capture `h_k` for all rows in `positions` (from GPU-packed f16 buffer) and
    /// `h_q`, `q_scaled`, `r_scaled`, `sink` for any sampled query positions falling inside `positions`.
    /// Must be called RIGHT AFTER `k_tap_pack_hk_f16` and BEFORE `attention_output_chunk`.
    pub(crate) fn record_full_visit(
        &mut self,
        device: &Device,
        model: &RuntimeModel,
        ar: Arena,
        visit: Visit,
        positions: Range<usize>,
        arenas: Range<usize>,
        arena_stride: u32,
        xin: [u32; 3],
    ) -> Result<()> {
        let Some(v_idx) = self.slot_index(visit) else {
            return Ok(());
        };
        let rows = positions.len();
        let stride = arena_stride as usize;

        // 1. Copy GPU-packed f16 h_k [valid_rows * E] directly into host h_k buffer.
        //    This transfers ~2.3 MB per 512-row chunk instead of ~500 MB of the full arena!
        let valid_rows = self.seq_len.saturating_sub(positions.start).min(rows);
        if valid_rows > 0 {
            let gpu_hk = self.gpu_hk.as_ref().expect("prepare_hk_pack called before record_full_visit");
            let dst = &mut self.h_k[v_idx][positions.start * E..(positions.start + valid_rows) * E];
            device
                .stream
                .memcpy_dtoh(&gpu_hk.slice(0..valid_rows * E), dst)?;
        }

        // 2. Find the sub-slice of q_pos that overlaps `positions` (only ~192 total across entire prompt).
        let q_lo = self.q_pos.partition_point(|&p| (p as usize) < positions.start);
        let q_hi = self.q_pos.partition_point(|&p| (p as usize) < positions.end);
        if q_lo >= q_hi {
            return Ok(());
        }

        let layer = &model.layers[visit.layer];
        let qclip = pb_f32_slice(&model.pb, layer.q_clip as usize, NH * HD);
        let relclip = pb_f32_slice(&model.pb, layer.rel_clip as usize, NH * NREL);

        let xq_off = xin[0] as usize;
        let q_off = ar.q as usize;
        let r_off = ar.rel as usize;
        let s_off = ar.sink as usize;
        let act = device.active_act();

        // Copy only the 4 tiny slices (~25 KB) for each sampled query row in this chunk.
        for m in q_lo..q_hi {
            let pos = self.q_pos[m] as usize;
            let r = pos - positions.start;
            let row_abs = arenas.start + if rows == 1 { 0 } else { (rows - 1 - r) * stride };
            let tau = 1.0 + model.log_alpha * (((pos + 1) as f32 / model.log_floor).max(1.0)).ln();

            // h_q = xin[0]
            device
                .stream
                .memcpy_dtoh(&act.slice(row_abs + xq_off..row_abs + xq_off + E), &mut self.hq_scratch)?;
            let hq_dst = &mut self.h_q[v_idx][m * E..(m + 1) * E];
            for d in 0..E {
                hq_dst[d] = f32_to_f16(self.hq_scratch[d]);
            }

            // q_scaled[H, d] = q_raw * qclip * clamp(QK_CLIP / (||q||_2 + 1e-6), 0, 1) * tau / sqrt(HD)
            device
                .stream
                .memcpy_dtoh(&act.slice(row_abs + q_off..row_abs + q_off + NH * HD), &mut self.q_scratch)?;
            let q_dst = &mut self.q_scaled[v_idx][m * NH * HD..(m + 1) * NH * HD];
            for h in 0..NH {
                let mut norm2 = 0.0f32;
                let mut tmp = [0.0f32; HD];
                for d in 0..HD {
                    let v = self.q_scratch[h * HD + d] * qclip[h * HD + d];
                    tmp[d] = v;
                    norm2 += v * v;
                }
                let f = (QK_CLIP / (norm2.sqrt() + 1e-6)).clamp(0.0, 1.0) * tau * INV_SQRT_HD;
                for d in 0..HD {
                    q_dst[h * HD + d] = f32_to_f16(tmp[d] * f);
                }
            }

            // r_scaled[H, i] = r_raw * relclip * clamp(REL_CLIP / (||r||_2 + 1e-6), 0, 1) * tau
            device
                .stream
                .memcpy_dtoh(&act.slice(row_abs + r_off..row_abs + r_off + NH * NREL), &mut self.r_scratch)?;
            let r_dst = &mut self.r_scaled[v_idx][m * NH * NREL..(m + 1) * NH * NREL];
            for h in 0..NH {
                let mut norm2 = 0.0f32;
                let mut tmp = [0.0f32; NREL];
                for i in 0..NREL {
                    let v = self.r_scratch[h * NREL + i] * relclip[h * NREL + i];
                    tmp[i] = v;
                    norm2 += v * v;
                }
                let rf = (REL_CLIP / (norm2.sqrt() + 1e-6)).clamp(0.0, 1.0) * tau;
                for i in 0..NREL {
                    r_dst[h * NREL + i] = f32_to_f16(tmp[i] * rf);
                }
            }

            // sink[H]
            device
                .stream
                .memcpy_dtoh(&act.slice(row_abs + s_off..row_abs + s_off + NH), &mut self.s_scratch)?;
            let s_dst = &mut self.sink[v_idx][m * NH..(m + 1) * NH];
            s_dst.copy_from_slice(&self.s_scratch);
        }

        Ok(())
    }

    /// Dump the exact dense KV keys from `device.full` and atomically write `shard.bin`.
    pub(crate) fn finish_and_write(
        self,
        device: &Device,
        model: &RuntimeModel,
        cache: &Geometry,
    ) -> Result<()> {
        if self.visit_count != NUM_FULL_VISITS {
            eprintln!(
                "[indexer-tap] skipping write: captured {}/{} full visits",
                self.visit_count, NUM_FULL_VISITS
            );
            return Ok(());
        }
        fs::create_dir_all(&self.dir)?;
        let tmp_path = self.dir.join("shard.bin.tmp");
        let final_path = self.dir.join("shard.bin");

        let is_kv8 = cache.encoding().is_kv8();
        let vec_words = cache.encoding().vector_words(); // 64 (u16) for KV8, 128 (u16) for FP16
        let l = self.seq_len;
        let m = self.q_pos.len();

        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(8 * 1024 * 1024, file);

        // 64-byte header
        let mut header = [0u8; 64];
        header[0..4].copy_from_slice(b"INKT");
        put_u32(&mut header, 4, 1); // version
        put_u32(&mut header, 8, NUM_FULL_VISITS as u32);
        put_u32(&mut header, 12, l as u32);
        put_u32(&mut header, 16, m as u32);
        put_u32(&mut header, 20, E as u32);
        put_u32(&mut header, 24, NH as u32);
        put_u32(&mut header, 28, NKV as u32);
        put_u32(&mut header, 32, HD as u32);
        put_u32(&mut header, 36, NREL as u32);
        put_u32(&mut header, 40, EXT as u32);
        put_u32(&mut header, 44, is_kv8 as u32);
        w.write_all(&header)?;

        // 1. full_slots [8] u32
        write_u32_slice(&mut w, &self.full_slots)?;
        // 2. q_pos [M] u32
        write_u32_slice(&mut w, &self.q_pos)?;
        // 3. h_k [8, L, E] u16
        for v in &self.h_k {
            write_u16_slice(&mut w, v)?;
        }
        // 4. h_q [8, M, E] u16
        for v in &self.h_q {
            write_u16_slice(&mut w, v)?;
        }
        // 5. q_scaled [8, M, NH, HD] u16
        for v in &self.q_scaled {
            write_u16_slice(&mut w, v)?;
        }
        // 6. r_scaled [8, M, NH, NREL] u16
        for v in &self.r_scaled {
            write_u16_slice(&mut w, v)?;
        }
        // 7. relbias [8, EXT, NREL] u16
        let mut rb_f16 = vec![0u16; EXT * NREL];
        for v_idx in 0..NUM_FULL_VISITS {
            let layer = &model.layers[self.full_layers[v_idx]];
            let rb = pb_f32_slice(&model.pb, layer.rel_bias as usize, EXT * NREL);
            for i in 0..EXT * NREL {
                rb_f16[i] = f32_to_f16(rb[i]);
            }
            write_u16_slice(&mut w, &rb_f16)?;
        }
        // 8. sink [8, M, NH] f32
        for v in &self.sink {
            write_f32_slice(&mut w, v)?;
        }
        // 9. Exact dense keys from device.full: [8, NKV, L, vec_words] u16
        //    For KV8: vec_words = 64 u16 = 128 i8 bytes verbatim.
        //    For FP16: vec_words = 128 u16 = 128 f16 values verbatim.
        let kv_buf = device.full.buffer();
        let mut head_buf = vec![0u16; l * vec_words];
        for v_idx in 0..NUM_FULL_VISITS {
            let slot = self.full_slots[v_idx] as usize;
            let (k_base, _v_base, cap) = cache.slot(slot);
            let gstr = cap as usize * vec_words;
            for g in 0..NKV {
                let start = k_base as usize + g * gstr;
                let end = start + l * vec_words;
                device
                    .stream
                    .memcpy_dtoh(&kv_buf.slice(start..end), &mut head_buf)?;
                write_u16_slice(&mut w, &head_buf)?;
            }
        }

        w.flush()?;
        drop(w);
        rename_atomic(&tmp_path, &final_path)?;
        eprintln!(
            "[indexer-tap] wrote {} (L={}, M={}, kv8={})",
            final_path.display(),
            l,
            m,
            is_kv8
        );
        Ok(())
    }
}

fn sample_query_positions(seq_len: usize, num_queries: usize) -> Vec<u32> {
    let tail = (num_queries / 3).min(64).min(seq_len);
    let tail_start = seq_len - tail;
    let mid_n = num_queries.saturating_sub(tail);
    let mid_start = (seq_len / 4).min(tail_start);

    let mut out = Vec::with_capacity(num_queries);
    if mid_n > 0 && tail_start > mid_start {
        let span = tail_start - mid_start;
        for i in 0..mid_n {
            let p = mid_start + (i * span) / mid_n;
            if out.last().copied() != Some(p as u32) {
                out.push(p as u32);
            }
        }
    }
    for p in tail_start..seq_len {
        if out.last().copied() != Some(p as u32) {
            out.push(p as u32);
        }
    }
    out
}

fn pb_f32_slice(pb: &[u8], byte_off: usize, count: usize) -> Vec<f32> {
    let slice = &pb[byte_off..byte_off + count * 4];
    slice
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn put_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u32_slice<W: Write>(w: &mut W, data: &[u32]) -> Result<()> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    w.write_all(bytes)?;
    Ok(())
}

fn write_u16_slice<W: Write>(w: &mut W, data: &[u16]) -> Result<()> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    w.write_all(bytes)?;
    Ok(())
}

fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> Result<()> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    w.write_all(bytes)?;
    Ok(())
}

fn rename_atomic(src: &Path, dst: &Path) -> Result<()> {
    fs::rename(src, dst)?;
    Ok(())
}

/// IEEE-754 binary32 -> binary16 (round-to-nearest-even).
#[inline]
fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let round = (m >> 12) & 1;
        let sticky = if (m & 0x0fff) != 0 { 1 } else { 0 };
        let res = (m >> 13) + (round & (sticky | ((m >> 13) & 1)));
        return sign | (res as u16);
    }
    let round_bit = (mant >> 12) & 1;
    let sticky = if (mant & 0x0fff) != 0 { 1 } else { 0 };
    let lsb = (mant >> 13) & 1;
    let mut frac = (mant >> 13) + (round_bit & (sticky | lsb));
    let mut e = new_exp as u32;
    if frac == 0x0400 {
        frac = 0;
        e += 1;
        if e >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((e << 10) as u16) | (frac as u16)
}
