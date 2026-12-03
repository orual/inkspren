//! Runtime Lightning Indexer (DeepSeek-V3.2-style learned sparse page selector).
//!
//! Opt-in via `INK_INDEXER_PATH=/path/to/indexer_best.safetensors`.
//! Zero overhead when unset.
//!
//! For each of the 8 full-attention visits (`full_slots` from safetensors metadata,
//! default `[5, 11, 17, 29, 35, 41, 47, 23]`):
//!   - `k_I = quant_i8(LayerNorm(W_k @ xin[1]))`  (64 i8 + 1 f32 scale = 68 B/token)
//!   - `q_I = quant_i8(W_q @ xin[0])`             (4 heads x 64 i8 + 4 f32 scales)
//!   - `w_I = W_head @ xin[0]`                    (4 head weights)
//!   - `score(t, s) = sum_{h=0..3} w_I[h] * ReLU((q_I[h] . k_I[s]) * q_sc[h] * k_sc[s] / 8.0)`
//!   - `page_score(p) = max_{s in page p} score(t, s)`
//!
//! Writes the exact same top-K page bitmask layout into `SparseArgs.work` as `k_wht_select`,
//! so all downstream `WhtFoldPages`, `WhtFoldPagesKv4`, `WhtFetchUnion`, and `cold` cache
//! paths work unmodified — with all 8 KV heads sharing the same top-K pages (3-4x less
//! cold-page PCIe H2D traffic).

use crate::cache::pager::wht::SparseArgs;
use crate::driver::{Buffer, DevicePtr, DevicePtrMut, Stream};
use crate::model::abi::Argument;
use crate::model::{E, N_SLOT};
use crate::Result;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

pub(crate) const NUM_VISITS: usize = 8;
pub(crate) const MAX_HEADS: usize = 8;
/// Precomputed quantized query scratch capacity (rows * 264 u32s = 528 KiB).
const MAX_Q_ROWS: usize = 512;
const Q_REC_BYTES: usize = (MAX_HEADS * 32 + MAX_HEADS) * 4; // 1056 B/row
const INITIAL_KEY_CAP: usize = 4096;

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct IndexerProjKArgs {
    pub weights: [u32; 2],
    pub keys: [u32; 2],
    pub arena_base: u32,
    pub arena_stride: u32,
    pub xk_off: u32,
    pub start_pos: u32,
    pub rows: u32,
    pub wk_off: u32,
    pub knorm_w_off: u32,
    pub knorm_b_off: u32,
    pub head_dim: u32,
}
const _: () = assert!(size_of::<IndexerProjKArgs>() == 52 && align_of::<IndexerProjKArgs>() == 4);
unsafe impl Argument for IndexerProjKArgs {}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct IndexerScoreArgs {
    pub sparse: SparseArgs,
    pub weights: [u32; 2],
    pub keys: [u32; 2],
    pub q_buf: [u32; 2],
    pub wq_off: u32,
    pub w_head_off: u32,
    pub xq_off: u32,
    /// Packed `(num_heads << 16) | head_dim` (e.g. `8x128`).
    pub shape: u32,
}
const _: () = assert!(size_of::<IndexerScoreArgs>() == 824 && align_of::<IndexerScoreArgs>() == 4);
unsafe impl Argument for IndexerScoreArgs {}

#[derive(Clone, Copy, Default)]
struct VisitOffsets {
    wq: u32,
    wk: u32,
    w_head: u32,
    knorm_w: u32,
    knorm_b: u32,
}

pub(crate) struct LightningIndexer {
    weights: Buffer<u8>,
    num_heads: usize,
    head_dim: usize,
    key_record_bytes: usize,
    offsets: [VisitOffsets; NUM_VISITS],
    /// Maps physical visit slot (0..48) -> indexer visit index (0..8), or None for SWA slots.
    slot_to_visit: [Option<usize>; N_SLOT],
    /// Per-visit GPU int8 key cache: [cap * key_record_bytes] bytes.
    keys: [Option<Buffer<u8>>; NUM_VISITS],
    caps: [usize; NUM_VISITS],
    /// Precomputed per-row quantized query buffer (filled once by k_indexer_proj_q).
    q_buf: Buffer<u8>,
    /// Optional hybrid union top-K (when set, ORs indexer top-K on top of WHT per-head top-K).
    pub(crate) hybrid_top: Option<u32>,
}

fn split_addr(ptr: u64) -> [u32; 2] {
    [ptr as u32, (ptr >> 32) as u32]
}

impl LightningIndexer {
    /// Load from `sparse.indexer_path` if configured.
    pub(crate) fn from_options(
        stream: &Arc<Stream>,
        sparse: &inkspren_core::runtime::SparseOptions,
    ) -> Result<Option<Self>> {
        let Some(path) = sparse.indexer_path.as_ref().filter(|p| !p.as_os_str().is_empty()) else {
            return Ok(None);
        };
        let hybrid_top = (sparse.indexer_hybrid_top > 0).then_some(sparse.indexer_hybrid_top as u32);
        let idx = Self::load(path, stream, hybrid_top)?;
        eprintln!(
            "[inkspren] Lightning Indexer loaded from {} (H_I={}, d_I={}, {:.2} MiB weights)",
            path.display(),
            idx.num_heads,
            idx.head_dim,
            idx.weights.len() as f64 / (1024.0 * 1024.0)
        );
        Ok(Some(idx))
    }

    pub(crate) fn load(path: &Path, stream: &Arc<Stream>, hybrid_top: Option<u32>) -> Result<Self> {
        let bytes = fs::read(path)?;
        if bytes.len() < 8 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "safetensors file too short",
            )
            .into());
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let data_start = 8 + header_len;
        if data_start > bytes.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "safetensors header truncated",
            )
            .into());
        }
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..data_start])
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let obj = header.as_object().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "safetensors header not object")
        })?;

        let meta = obj.get("__metadata__");
        let num_heads: usize = meta
            .and_then(|m| m.get("num_heads"))
            .and_then(|s| s.as_str())
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4);
        let head_dim: usize = meta
            .and_then(|m| m.get("head_dim"))
            .and_then(|s| s.as_str())
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(64);
        if !(1..=MAX_HEADS).contains(&num_heads) || (head_dim != 64 && head_dim != 128) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported indexer shape H_I={num_heads}, d_I={head_dim} (supported: H_I<=8, d_I in {{64, 128}})"),
            )
            .into());
        }
        let key_record_bytes = head_dim + 4;

        let default_slots: [usize; NUM_VISITS] = [5, 11, 17, 29, 35, 41, 47, 23];
        let full_slots: Vec<usize> = meta
            .and_then(|m| m.get("full_slots"))
            .and_then(|s| s.as_str())
            .map(|s| {
                s.split(',')
                    .filter_map(|tok| tok.trim().parse::<usize>().ok())
                    .collect()
            })
            .filter(|v: &Vec<usize>| v.len() == NUM_VISITS)
            .unwrap_or_else(|| default_slots.to_vec());

        let mut slot_to_visit = [None; N_SLOT];
        for (v, &slot) in full_slots.iter().enumerate() {
            if slot < N_SLOT {
                slot_to_visit[slot] = Some(v);
            }
        }

        // Pack all tensors into one 256-byte-aligned GPU buffer.
        let mut packed: Vec<u8> = Vec::with_capacity(14 * 1024 * 1024);
        let mut offsets = [VisitOffsets::default(); NUM_VISITS];

        let mut tensor_map: HashMap<String, (usize, usize)> = HashMap::new();
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let offs = val
                .get("data_offsets")
                .and_then(|o| o.as_array())
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("missing data_offsets for {name}"),
                    )
                })?;
            let lo = offs[0].as_u64().unwrap_or(0) as usize;
            let hi = offs[1].as_u64().unwrap_or(0) as usize;
            tensor_map.insert(name.clone(), (data_start + lo, data_start + hi));
        }

        let mut append_tensor = |name: &str, expected_bytes: usize| -> Result<u32> {
            let &(lo, hi) = tensor_map.get(name).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("missing tensor {name} in indexer safetensors"),
                )
            })?;
            if hi - lo != expected_bytes || hi > bytes.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "tensor {name} size mismatch: got {}, expected {}",
                        hi - lo,
                        expected_bytes
                    ),
                )
                .into());
            }
            while !packed.len().is_multiple_of(256) {
                packed.push(0);
            }
            let off = packed.len() as u32;
            packed.extend_from_slice(&bytes[lo..hi]);
            Ok(off)
        };

        for v in 0..NUM_VISITS {
            offsets[v] = VisitOffsets {
                wq: append_tensor(&format!("visit.{v}.wq.weight"), num_heads * head_dim * E * 2)?,
                wk: append_tensor(&format!("visit.{v}.wk.weight"), head_dim * E * 2)?,
                w_head: append_tensor(&format!("visit.{v}.w_head.weight"), num_heads * E * 2)?,
                knorm_w: append_tensor(&format!("visit.{v}.k_norm.weight"), head_dim * 4)?,
                knorm_b: append_tensor(&format!("visit.{v}.k_norm.bias"), head_dim * 4)?,
            };
        }

        let weights = stream.clone_htod(&packed)?;
        if let Some(ht) = hybrid_top {
            eprintln!("[inkspren] Lightning Indexer hybrid union mode: +{ht} semantic pages on top of WHT");
        }
        let q_buf = stream.alloc_zeros::<u8>(MAX_Q_ROWS * Q_REC_BYTES)?;
        Ok(Self {
            weights,
            num_heads,
            head_dim,
            key_record_bytes,
            offsets,
            slot_to_visit,
            keys: std::array::from_fn(|_| None),
            caps: [0; NUM_VISITS],
            q_buf,
            hybrid_top,
        })
    }

    pub(crate) fn visit_index(&self, slot: usize) -> Option<usize> {
        self.slot_to_visit.get(slot).copied().flatten()
    }

    /// Ensure `keys[v]` has capacity for at least `required_tokens` rows.
    /// Always synchronizes the stream before dropping the old GPU buffer to avoid
    /// GPU use-after-free while async copies or kernels are in flight, and grows in
    /// bounded 64k-token increments above 64k to avoid VRAM spikes on 16 GiB GPUs.
    pub(crate) fn reserve_keys(
        &mut self,
        stream: &Arc<Stream>,
        slot: usize,
        required_tokens: usize,
    ) -> Result<()> {
        let Some(v) = self.visit_index(slot) else {
            return Ok(());
        };
        if self.caps[v] >= required_tokens {
            return Ok(());
        }
        const LINEAR_STEP: usize = 65_536;
        let mut next_cap = self.caps[v].max(INITIAL_KEY_CAP);
        while next_cap < required_tokens {
            if next_cap < LINEAR_STEP {
                next_cap *= 2;
            } else {
                next_cap += LINEAR_STEP;
            }
        }
        let mut next = stream.alloc_zeros::<u8>(next_cap * self.key_record_bytes)?;
        if let Some(old) = self.keys[v].as_ref() {
            let copy_bytes = self.caps[v] * self.key_record_bytes;
            if copy_bytes > 0 {
                stream.memcpy_dtod(&old.slice(..copy_bytes), &mut next.slice_mut(..copy_bytes))?;
            }
        }
        // Drain stream BEFORE dropping the old buffer (hipFree on live async ops faults amdgpu!).
        stream.synchronize()?;
        self.keys[v] = Some(next);
        self.caps[v] = next_cap;
        Ok(())
    }

    /// Build `IndexerProjKArgs` for `k_indexer_proj_k` (caller holds stream synchronization).
    pub(crate) fn proj_k_args(
        &mut self,
        stream: &Arc<Stream>,
        slot: usize,
        start_pos: usize,
        rows: usize,
        arena_base: u32,
        arena_stride: u32,
        xk_off: u32,
    ) -> Option<IndexerProjKArgs> {
        let v = self.visit_index(slot)?;
        let keys = self.keys[v].as_mut()?;
        let (w_ptr, _wg) = self.weights.device_ptr(stream);
        let (k_ptr, _kg) = keys.device_ptr_mut(stream);
        let off = self.offsets[v];
        Some(IndexerProjKArgs {
            weights: split_addr(w_ptr as usize as u64),
            keys: split_addr(k_ptr as usize as u64),
            arena_base,
            arena_stride,
            xk_off,
            start_pos: start_pos as u32,
            rows: rows as u32,
            wk_off: off.wk,
            knorm_w_off: off.knorm_w,
            knorm_b_off: off.knorm_b,
            head_dim: self.head_dim as u32,
        })
    }

    /// Build `IndexerScoreArgs` for `k_indexer_score` / `k_indexer_topk`.
    pub(crate) fn score_args(
        &self,
        stream: &Arc<Stream>,
        slot: usize,
        sparse: SparseArgs,
        xq_off: u32,
    ) -> Option<IndexerScoreArgs> {
        let v = self.visit_index(slot)?;
        let keys = self.keys[v].as_ref()?;
        let (w_ptr, _wg) = self.weights.device_ptr(stream);
        let (k_ptr, _kg) = keys.device_ptr(stream);
        let (q_ptr, _qg) = self.q_buf.device_ptr(stream);
        let off = self.offsets[v];
        Some(IndexerScoreArgs {
            sparse,
            weights: split_addr(w_ptr as usize as u64),
            keys: split_addr(k_ptr as usize as u64),
            q_buf: split_addr(q_ptr as usize as u64),
            wq_off: off.wq,
            w_head_off: off.w_head,
            xq_off,
            shape: ((self.num_heads as u32) << 16) | (self.head_dim as u32),
        })
    }
}
