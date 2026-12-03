//! Salsa-backed asynchronous incremental dense KV4 page oracle.
//!
//! Activated ONLY when `INK_SALSA_ORACLE_TOP=<K>` is set (e.g. `INK_SALSA_ORACLE_TOP=64`).
//! Zero overhead when unset.
//!
//! Architecture:
//!   - Uses `salsa` (`#[salsa::db]`, `#[salsa::input]`, `#[salsa::tracked]`) to track
//!     immutable sealed KV4 key chunks (`SealedChunk`, 32 pages/chunk) and decode queries
//!     (`VisitQuery`).
//!   - Runs on a dedicated low-footprint `rayon::ThreadPool` (`INK_SALSA_ORACLE_THREADS`,
//!     default 6 threads so 18+ cores stay free for compilation & desktop responsiveness).
//!   - Completely asynchronous with respect to GPU decode: the GPU never stalls waiting
//!     for the CPU oracle; it unions the latest completed exact per-KV-head bitmask (~2 KB)
//!     on top of live WHT4 selection and submits the current rotated `q_wht` (12 KB) to the
//!     background Salsa coordinator thread.

use crate::driver::{Buffer, DevicePtr, Stream};
use crate::model::{HD, NH, NKV, N_SLOT};
use crate::Result;
use rayon::prelude::*;
use salsa::Setter;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

const PAGE_ROWS: usize = 128;
/// Pages per immutable Salsa chunk (32 pages = 4,096 tokens = 2.1 MB of KV4 keys).
const CHUNK_PAGES: usize = 32;
/// Key nibbles per page: 8 KV heads * 128 rows * 64 bytes (128 4-bit nibbles).
const PAGE_KEY_NIBBLE_BYTES: usize = NKV * PAGE_ROWS * (HD / 2);
/// Key f16 scales offset inside a Mode::Kv4 page payload (after K+V nibbles).
const PAGE_KV_NIBBLE_BYTES: usize = 2 * PAGE_KEY_NIBBLE_BYTES; // 131,072 bytes
const PAGE_KEY_SCALES: usize = NKV * PAGE_ROWS; // 1,024 f16 scales

// ---------------------------------------------------------------------------
// Salsa incremental database & tracked queries
// ---------------------------------------------------------------------------

#[salsa::db]
#[derive(Clone, Default)]
struct OracleDb {
    storage: salsa::Storage<Self>,
}

#[salsa::db]
impl salsa::Database for OracleDb {}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ChunkKeys {
    page_ids: Vec<u32>,
    /// Packed 4-bit KV4 key nibbles: `[page_idx][kv_head][row][64 bytes]`
    nibbles: Vec<u8>,
    /// Unpacked f32 key scales (stored as u32 bits for Eq): `[page_idx][kv_head][row]`
    scale_bits: Vec<u32>,
}

#[salsa::input]
struct SealedChunk {
    #[returns(ref)]
    data: Arc<ChunkKeys>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RowQuery {
    /// Pre-split even dims (0,2,...,126) and odd dims (1,3,...,127) for 1-load AVX-512 VNNI vpdpbusd!
    q_even: [[i8; 64]; NH],
    q_odd: [[i8; 64]; NH],
    q_sc_bits: [u32; NH],
    q_sum8: [i32; NH],
    sink_bits: [u32; NH],
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct QuantQuery {
    /// Up to 4 frontier speculative rows scored in one single DDR5 ZMM pass!
    rows: Vec<RowQuery>,
}

#[salsa::input]
struct VisitQuery {
    far_pages: usize,
    top_k: usize,
    #[returns(ref)]
    q: Arc<QuantQuery>,
    #[returns(ref)]
    chunks: Arc<Vec<SealedChunk>>,
}

#[derive(Clone, Debug, PartialEq)]
struct ChunkScores {
    /// Per KV head `g in 0..8`: `(page_id, max_score)` for every page in this chunk.
    per_head: [Vec<(u32, f32)>; NKV],
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn score_head_page_avx512vnni(
    nibbles: &[u8],
    scale_bits: &[u32],
    rows: &[RowQuery],
    h0: usize,
) -> f32 {
    use std::arch::x86_64::*;

    let v_mask = _mm512_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let n_rows = rows.len().min(4);

    // Preload all speculative rows' Q vectors into registers/stack once per page.
    let mut v_qe = [[zero; 3]; 4];
    let mut v_qo = [[zero; 3]; 4];
    let mut sc = [[0.0f32; 3]; 4];
    let mut sum8 = [[0i32; 3]; 4];
    let mut snk = [[0.0f32; 3]; 4];
    for ri in 0..n_rows {
        let rq = &rows[ri];
        for h in 0..3 {
            v_qe[ri][h] = _mm512_loadu_si512(rq.q_even[h0 + h].as_ptr() as *const _);
            v_qo[ri][h] = _mm512_loadu_si512(rq.q_odd[h0 + h].as_ptr() as *const _);
            sc[ri][h] = f32::from_bits(rq.q_sc_bits[h0 + h]);
            sum8[ri][h] = rq.q_sum8[h0 + h];
            snk[ri][h] = f32::from_bits(rq.sink_bits[h0 + h]);
        }
    }

    let mut best = f32::NEG_INFINITY;
    for r in 0..PAGE_ROWS {
        let k_sc = f32::from_bits(*scale_bits.get_unchecked(r));
        if k_sc == 0.0 {
            continue;
        }
        // Load each 64-byte KV4 key row ONCE and dot against all 1..4 frontier rows!
        let raw = _mm512_loadu_si512(nibbles.as_ptr().add(r * 64) as *const _);
        let lo = _mm512_and_si512(raw, v_mask);
        let hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), v_mask);

        for ri in 0..n_rows {
            let d0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, lo, v_qe[ri][0]), hi, v_qo[ri][0]);
            let d1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, lo, v_qe[ri][1]), hi, v_qo[ri][1]);
            let d2 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, lo, v_qe[ri][2]), hi, v_qo[ri][2]);

            let a0 = _mm512_reduce_add_epi32(d0);
            let a1 = _mm512_reduce_add_epi32(d1);
            let a2 = _mm512_reduce_add_epi32(d2);

            let s0 = ((a0 - sum8[ri][0]) as f32 * sc[ri][0]) * k_sc - snk[ri][0];
            let s1 = ((a1 - sum8[ri][1]) as f32 * sc[ri][1]) * k_sc - snk[ri][1];
            let s2 = ((a2 - sum8[ri][2]) as f32 * sc[ri][2]) * k_sc - snk[ri][2];
            let m = s0.max(s1).max(s2);
            if m > best {
                best = m;
            }
        }
    }
    best
}

/// Salsa-tracked exact KV4 `Q . K` scoring of one 32-page chunk across all 8 KV heads.
#[salsa::tracked]
fn score_chunk(db: &dyn salsa::Database, query: VisitQuery, chunk: SealedChunk) -> Arc<ChunkScores> {
    let q = query.q(db);
    let ck = chunk.data(db);
    let far = *query.far_pages(db) as u32;
    let n_pages = ck.page_ids.len();

    #[cfg(target_arch = "x86_64")]
    let use_vnni = std::arch::is_x86_feature_detected!("avx512vnni")
        && std::arch::is_x86_feature_detected!("avx512bw");
    #[cfg(not(target_arch = "x86_64"))]
    let use_vnni = false;

    let mut per_head: [Vec<(u32, f32)>; NKV] = std::array::from_fn(|_| Vec::with_capacity(n_pages));

    for pi in 0..n_pages {
        let pid = ck.page_ids[pi];
        if pid >= far {
            continue;
        }
        let page_nib_base = pi * PAGE_KEY_NIBBLE_BYTES;
        let page_sc_base = pi * PAGE_KEY_SCALES;

        for g in 0..NKV {
            let h0 = g * 3;
            let head_nib = &ck.nibbles[page_nib_base + g * PAGE_ROWS * 64
                ..page_nib_base + (g + 1) * PAGE_ROWS * 64];
            let head_sc = &ck.scale_bits[page_sc_base + g * PAGE_ROWS
                ..page_sc_base + (g + 1) * PAGE_ROWS];

            let best = if use_vnni {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    score_head_page_avx512vnni(head_nib, head_sc, &q.rows, h0)
                }
                #[cfg(not(target_arch = "x86_64"))]
                unreachable!()
            } else {
                let mut best = f32::NEG_INFINITY;
                for r in 0..PAGE_ROWS {
                    let k_sc = f32::from_bits(head_sc[r]);
                    if k_sc == 0.0 {
                        continue;
                    }
                    let row = &head_nib[r * 64..(r + 1) * 64];
                    for rq in &q.rows {
                        let mut a0 = 0i32;
                        let mut a1 = 0i32;
                        let mut a2 = 0i32;
                        for i in 0..64 {
                            let b = row[i];
                            let lo = (b & 0x0F) as i32;
                            let hi = (b >> 4) as i32;
                            a0 += lo * (rq.q_even[h0][i] as i32) + hi * (rq.q_odd[h0][i] as i32);
                            a1 += lo * (rq.q_even[h0 + 1][i] as i32) + hi * (rq.q_odd[h0 + 1][i] as i32);
                            a2 += lo * (rq.q_even[h0 + 2][i] as i32) + hi * (rq.q_odd[h0 + 2][i] as i32);
                        }
                        let s0 = ((a0 - rq.q_sum8[h0]) as f32 * f32::from_bits(rq.q_sc_bits[h0])) * k_sc
                            - f32::from_bits(rq.sink_bits[h0]);
                        let s1 = ((a1 - rq.q_sum8[h0 + 1]) as f32 * f32::from_bits(rq.q_sc_bits[h0 + 1])) * k_sc
                            - f32::from_bits(rq.sink_bits[h0 + 1]);
                        let s2 = ((a2 - rq.q_sum8[h0 + 2]) as f32 * f32::from_bits(rq.q_sc_bits[h0 + 2])) * k_sc
                            - f32::from_bits(rq.sink_bits[h0 + 2]);
                        let m = s0.max(s1).max(s2);
                        if m > best {
                            best = m;
                        }
                    }
                }
                best
            };
            per_head[g].push((pid, best));
        }
    }

    Arc::new(ChunkScores { per_head })
}

// ---------------------------------------------------------------------------
// Public async host controller
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct OracleMask {
    pub far_pages: usize,
    pub mask_words: usize,
    /// `[NKV * mask_words]` u32 bitmask ready for GPU upload.
    pub bits: Vec<u32>,
}

struct PendingPage {
    slot: usize,
    page_id: u32,
    nibbles: Vec<u8>,
    scale_bits: Vec<u32>,
}

struct PendingQuery {
    far_pages: usize,
    q: Arc<QuantQuery>,
}

struct SharedState {
    shutdown: bool,
    incoming_pages: VecDeque<PendingPage>,
    pending_queries: [Option<PendingQuery>; N_SLOT],
    ready_masks: [Option<Arc<OracleMask>>; N_SLOT],
}

pub(crate) struct SalsaOracle {
    _top_k: usize,
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
    /// Reusable GPU buffer holding `[NKV * mask_words]` u32 bitmask for `k_wht_or_mask`.
    gpu_mask: Option<Buffer<u32>>,
    /// Reusable host scratch for reading `q_wht[24*128]` and `sink[24]` from GPU.
    q_scratch: Vec<f32>,
    sink_scratch: Vec<f32>,
}

impl SalsaOracle {
    pub(crate) fn from_options(sparse: &inkspren_core::runtime::SparseOptions) -> Option<Self> {
        if !sparse.salsa_oracle || sparse.salsa_oracle_top == 0 {
            return None;
        }
        let top_k = sparse.salsa_oracle_top;
        let threads = sparse.salsa_oracle_threads.clamp(1, 16);

        eprintln!(
            "[inkspren] Salsa incremental CPU KV4 oracle enabled: top_k={top_k} pages/head, threads={threads}"
        );

        let shared = Arc::new((
            Mutex::new(SharedState {
                shutdown: false,
                incoming_pages: VecDeque::new(),
                pending_queries: std::array::from_fn(|_| None),
                ready_masks: std::array::from_fn(|_| None),
            }),
            Condvar::new(),
        ));

        let shared_bg = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("salsa-kv4-oracle".into())
            .spawn(move || run_worker(shared_bg, top_k, threads))
            .expect("spawn salsa-kv4-oracle worker");

        Some(Self {
            _top_k: top_k,
            shared,
            worker: Some(worker),
            gpu_mask: None,
            q_scratch: vec![0.0; NH * HD],
            sink_scratch: vec![0.0; NH],
        })
    }

    /// Mirror a newly spilled KV4 page's key half (`66 KB`) into the Salsa oracle.
    /// Called on the host right after `cold.spill` — zero GPU work.
    pub(crate) fn ingest_kv4_page(&self, slot: usize, page_id: usize, payload: &[u16]) {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                payload.as_ptr() as *const u8,
                std::mem::size_of_val(payload),
            )
        };
        if bytes.len() < PAGE_KV_NIBBLE_BYTES + PAGE_KEY_SCALES * 2 {
            return;
        }
        let nibbles = bytes[..PAGE_KEY_NIBBLE_BYTES].to_vec();
        let sc_u16 = &payload[PAGE_KV_NIBBLE_BYTES / 2..PAGE_KV_NIBBLE_BYTES / 2 + PAGE_KEY_SCALES];
        let mut scale_bits = Vec::with_capacity(PAGE_KEY_SCALES);
        for &h in sc_u16 {
            scale_bits.push(f16_to_f32(h).to_bits());
        }

        let (lock, cv) = &*self.shared;
        if let Ok(mut st) = lock.lock() {
            st.incoming_pages.push_back(PendingPage {
                slot,
                page_id: page_id as u32,
                nibbles,
                scale_bits,
            });
            cv.notify_one();
        }
    }

    /// Upload the latest completed Salsa oracle mask for `slot` (non-blocking).
    /// Returns `Some((gpu_ptr, mask_words))` if a mask is ready.
    pub(crate) fn upload_ready_mask(
        &mut self,
        stream: &Arc<Stream>,
        slot: usize,
        far_pages: usize,
    ) -> Result<Option<(usize, u32)>> {
        let mut mask = {
            let (lock, _) = &*self.shared;
            lock.lock()
                .ok()
                .and_then(|st| st.ready_masks[slot].clone())
        };
        // On the very first decode step (cold start), briefly wait up to 25ms for
        // the prompt-tail Salsa query submitted at the end of prefill to finish.
        if mask.is_none() && far_pages > 32 {
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(25);
            while std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
                let (lock, _) = &*self.shared;
                mask = lock
                    .lock()
                    .ok()
                    .and_then(|st| st.ready_masks[slot].clone());
                if mask.is_some() {
                    break;
                }
            }
        }
        let Some(mask) = mask else {
            return Ok(None);
        };
        if mask.far_pages == 0 || mask.mask_words == 0 {
            return Ok(None);
        }
        let needed_words = far_pages.div_ceil(32);
        let copy_words = mask.mask_words.min(needed_words);
        let total = NKV * needed_words;
        if self.gpu_mask.as_ref().is_none_or(|b| b.len() < total) {
            let cap = total.next_power_of_two().max(NKV * 64);
            let next = stream.alloc_zeros::<u32>(cap)?;
            stream.synchronize()?;
            self.gpu_mask = Some(next);
        }
        let mut host_packed = vec![0u32; total];
        for g in 0..NKV {
            let src = &mask.bits[g * mask.mask_words..g * mask.mask_words + copy_words];
            let dst = &mut host_packed[g * needed_words..g * needed_words + copy_words];
            dst.copy_from_slice(src);
        }
        let buf = self.gpu_mask.as_mut().unwrap();
        stream.memcpy_htod(&host_packed, &mut buf.slice_mut(..total))?;
        let (ptr, _guard) = buf.device_ptr(stream);
        Ok(Some((ptr as usize, needed_words as u32)))
    }

    /// Submit up to 4 newest frontier decode/verify rows (`q_wht[24*128]` + `sink[24]`)
    /// to the background Salsa worker (non-blocking; overwrites any unstarted older query).
    pub(crate) fn submit_query_from_gpu(
        &mut self,
        stream: &Arc<Stream>,
        act: &Buffer<f32>,
        act_start: usize,
        stride: usize,
        rows: usize,
        q_off: usize,
        sink_off: usize,
        slot: usize,
        far_pages: usize,
    ) -> Result<()> {
        let n_rows = rows.clamp(1, 4);
        let mut quant_rows = Vec::with_capacity(n_rows);
        // Physical rows run in reverse chronological order: act_start + 0*stride is the NEWEST token!
        for ri in 0..n_rows {
            let row_base = act_start + ri * stride;
            stream.memcpy_dtoh(
                &act.slice(row_base + q_off..row_base + q_off + NH * HD),
                &mut self.q_scratch,
            )?;
            stream.memcpy_dtoh(
                &act.slice(row_base + sink_off..row_base + sink_off + NH),
                &mut self.sink_scratch,
            )?;

            let mut q_even = [[0i8; 64]; NH];
            let mut q_odd = [[0i8; 64]; NH];
            let mut q_sc_bits = [0u32; NH];
            let mut q_sum8 = [0i32; NH];
            let mut sink_bits = [0u32; NH];
            for h in 0..NH {
                let qh = &self.q_scratch[h * HD..(h + 1) * HD];
                let mut amax = 0.0f32;
                for &v in qh {
                    amax = amax.max(v.abs());
                }
                let sc = (amax / 127.0).max(1e-7);
                let inv = 1.0 / sc;
                let mut s = 0i32;
                for i in 0..64 {
                    let ve = (qh[2 * i] * inv).round().clamp(-127.0, 127.0) as i8;
                    let vo = (qh[2 * i + 1] * inv).round().clamp(-127.0, 127.0) as i8;
                    q_even[h][i] = ve;
                    q_odd[h][i] = vo;
                    s += ve as i32 + vo as i32;
                }
                q_sc_bits[h] = sc.to_bits();
                q_sum8[h] = 8 * s;
                sink_bits[h] = self.sink_scratch[h].to_bits();
            }
            quant_rows.push(RowQuery {
                q_even,
                q_odd,
                q_sc_bits,
                q_sum8,
                sink_bits,
            });
        }

        let qq = Arc::new(QuantQuery { rows: quant_rows });

        let (lock, cv) = &*self.shared;
        if let Ok(mut st) = lock.lock() {
            st.pending_queries[slot] = Some(PendingQuery { far_pages, q: qq });
            cv.notify_one();
        }
        Ok(())
    }
}

impl Drop for SalsaOracle {
    fn drop(&mut self) {
        let (lock, cv) = &*self.shared;
        if let Ok(mut st) = lock.lock() {
            st.shutdown = true;
            cv.notify_all();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Background Salsa coordinator + bounded rayon worker pool
// ---------------------------------------------------------------------------

struct PartialChunk {
    page_ids: Vec<u32>,
    nibbles: Vec<u8>,
    scale_bits: Vec<u32>,
}

impl PartialChunk {
    fn new() -> Self {
        Self {
            page_ids: Vec::with_capacity(CHUNK_PAGES),
            nibbles: Vec::with_capacity(CHUNK_PAGES * PAGE_KEY_NIBBLE_BYTES),
            scale_bits: Vec::with_capacity(CHUNK_PAGES * PAGE_KEY_SCALES),
        }
    }
    fn push(&mut self, page_id: u32, nibbles: &[u8], scale_bits: &[u32]) {
        self.page_ids.push(page_id);
        self.nibbles.extend_from_slice(nibbles);
        self.scale_bits.extend_from_slice(scale_bits);
    }
    fn is_full(&self) -> bool {
        self.page_ids.len() >= CHUNK_PAGES
    }
    fn to_arc(&self) -> Arc<ChunkKeys> {
        Arc::new(ChunkKeys {
            page_ids: self.page_ids.clone(),
            nibbles: self.nibbles.clone(),
            scale_bits: self.scale_bits.clone(),
        })
    }
}

fn run_worker(shared: Arc<(Mutex<SharedState>, Condvar)>, top_k: usize, threads: usize) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("salsa-oracle-{i}"))
        .build()
        .expect("build salsa oracle rayon pool");

    let mut db = OracleDb::default();
    let mut sealed_chunks: [Vec<SealedChunk>; N_SLOT] = std::array::from_fn(|_| Vec::new());
    let mut partial: [PartialChunk; N_SLOT] = std::array::from_fn(|_| PartialChunk::new());
    let mut partial_dirty: [bool; N_SLOT] = [false; N_SLOT];
    let mut active_partial_input: [Option<SealedChunk>; N_SLOT] = std::array::from_fn(|_| None);
    let mut visit_queries: [Option<VisitQuery>; N_SLOT] = std::array::from_fn(|_| None);
    let mut refreshes: u64 = 0;
    let mut total_ms: f64 = 0.0;

    loop {
        // 1. Drain incoming spilled pages and grab any pending queries.
        let (pages, queries) = {
            let (lock, cv) = &*shared;
            let mut st = lock.lock().unwrap();
            loop {
                if st.shutdown {
                    return;
                }
                let has_pages = !st.incoming_pages.is_empty();
                let has_query = st.pending_queries.iter().any(|q| q.is_some());
                if has_pages || has_query {
                    break;
                }
                st = cv.wait(st).unwrap();
            }
            let pages: Vec<PendingPage> = st.incoming_pages.drain(..).collect();
            let queries: Vec<(usize, PendingQuery)> = st
                .pending_queries
                .iter_mut()
                .enumerate()
                .filter_map(|(slot, opt)| opt.take().map(|q| (slot, q)))
                .collect();
            (pages, queries)
        };

        // 2. Commit newly spilled pages into immutable Salsa SealedChunk inputs (no redundant cloning).
        for p in pages {
            let s = p.slot;
            if s >= N_SLOT {
                continue;
            }
            partial[s].push(p.page_id, &p.nibbles, &p.scale_bits);
            partial_dirty[s] = true;
            if partial[s].is_full() {
                let data = partial[s].to_arc();
                if let Some(inp) = active_partial_input[s].take() {
                    inp.set_data(&mut db).to(data);
                    sealed_chunks[s].push(inp);
                } else {
                    let inp = SealedChunk::new(&db, data);
                    sealed_chunks[s].push(inp);
                }
                partial[s] = PartialChunk::new();
                partial_dirty[s] = false;
            }
        }

        // 3. Evaluate Salsa tracked `score_chunk` across our bounded rayon pool (AVX-512 VNNI)!
        for (slot, pq) in queries {
            if partial_dirty[slot] && !partial[slot].page_ids.is_empty() {
                let data = partial[slot].to_arc();
                if let Some(inp) = active_partial_input[slot] {
                    inp.set_data(&mut db).to(data);
                } else {
                    active_partial_input[slot] = Some(SealedChunk::new(&db, data));
                }
                partial_dirty[slot] = false;
            }
            let mut all_chunks = sealed_chunks[slot].clone();
            if let Some(part_inp) = active_partial_input[slot] {
                all_chunks.push(part_inp);
            }
            if all_chunks.is_empty() || pq.far_pages == 0 {
                continue;
            }
            let t0 = std::time::Instant::now();
            let chunks_arc = Arc::new(all_chunks);
            let vq = match visit_queries[slot] {
                Some(existing) => {
                    existing.set_far_pages(&mut db).to(pq.far_pages);
                    existing.set_top_k(&mut db).to(top_k);
                    existing.set_q(&mut db).to(pq.q);
                    existing.set_chunks(&mut db).to(Arc::clone(&chunks_arc));
                    existing
                }
                None => {
                    let created = VisitQuery::new(&db, pq.far_pages, top_k, pq.q, Arc::clone(&chunks_arc));
                    visit_queries[slot] = Some(created);
                    created
                }
            };

            let snap = db.clone();
            let chunks_ref = Arc::clone(&chunks_arc);
            let chunk_scores: Vec<Arc<ChunkScores>> = pool.install(move || {
                chunks_ref
                    .par_iter()
                    .map_with(snap, |s, &chunk| Arc::clone(score_chunk(s, vq, chunk)))
                    .collect()
            });

            // Merge per-KV-head top-K pages and pack into `[NKV * mask_words]` u32 bitmask.
            let mask_words = pq.far_pages.div_ceil(32);
            let mut bits = vec![0u32; NKV * mask_words];
            for g in 0..NKV {
                let mut scores: Vec<(u32, f32)> = Vec::with_capacity(pq.far_pages);
                for cs in &chunk_scores {
                    scores.extend_from_slice(&cs.per_head[g]);
                }
                if scores.len() > top_k {
                    scores.select_nth_unstable_by(top_k, |a, b| b.1.total_cmp(&a.1));
                    scores.truncate(top_k);
                }
                let base = g * mask_words;
                for (pid, _) in scores {
                    let p = pid as usize;
                    if p < pq.far_pages {
                        bits[base + p / 32] |= 1u32 << (p % 32);
                    }
                }
            }

            let mask = Arc::new(OracleMask {
                far_pages: pq.far_pages,
                mask_words,
                bits,
            });
            let (lock, _) = &*shared;
            if let Ok(mut st) = lock.lock() {
                st.ready_masks[slot] = Some(mask);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            refreshes += 1;
            total_ms += ms;
            if refreshes == 8 || refreshes % 200 == 0 {
                eprintln!(
                    "[salsa-oracle] refreshes={refreshes} slot={slot} far={} last={ms:.2}ms avg={:.2}ms",
                    pq.far_pages,
                    total_ms / refreshes as f64
                );
            }
        }
    }
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = 127 - 14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn quantize_row_query(q: &[f32; NH * HD], sink: &[f32; NH]) -> RowQuery {
        let mut q_even = [[0i8; 64]; NH];
        let mut q_odd = [[0i8; 64]; NH];
        let mut q_sc_bits = [0u32; NH];
        let mut q_sum8 = [0i32; NH];
        let mut sink_bits = [0u32; NH];
        for h in 0..NH {
            let qh = &q[h * HD..(h + 1) * HD];
            let mut amax = 0.0f32;
            for &v in qh {
                amax = amax.max(v.abs());
            }
            let sc = (amax / 127.0).max(1e-7);
            let inv = 1.0 / sc;
            let mut s = 0i32;
            for i in 0..64 {
                let ve = (qh[2 * i] * inv).round().clamp(-127.0, 127.0) as i8;
                let vo = (qh[2 * i + 1] * inv).round().clamp(-127.0, 127.0) as i8;
                q_even[h][i] = ve;
                q_odd[h][i] = vo;
                s += ve as i32 + vo as i32;
            }
            q_sc_bits[h] = sc.to_bits();
            q_sum8[h] = 8 * s;
            sink_bits[h] = sink[h].to_bits();
        }
        RowQuery { q_even, q_odd, q_sc_bits, q_sum8, sink_bits }
    }

    #[test]
    fn avx512vnni_matches_scalar_and_exact_kv4_ground_truth() {
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        // Build 1 KV4 page (8 KV heads x 128 rows x 128 dims) in exact wht_pool.h layout.
        let mut nibbles = vec![0u8; PAGE_KEY_NIBBLE_BYTES];
        let mut scale_bits = vec![0u32; PAGE_KEY_SCALES];
        let mut k_exact = vec![0.0f32; NKV * PAGE_ROWS * HD];

        for g in 0..NKV {
            for r in 0..PAGE_ROWS {
                let k_sc = 0.05 + 0.3 * (lcg(&mut rng).abs());
                scale_bits[g * PAGE_ROWS + r] = k_sc.to_bits();
                let nib_row = &mut nibbles[(g * PAGE_ROWS + r) * 64..(g * PAGE_ROWS + r + 1) * 64];
                for i in 0..64 {
                    let lo = ((lcg(&mut rng) * 7.5 + 8.0).round().clamp(0.0, 15.0)) as u8;
                    let hi = ((lcg(&mut rng) * 7.5 + 8.0).round().clamp(0.0, 15.0)) as u8;
                    nib_row[i] = lo | (hi << 4);
                    let base = (g * PAGE_ROWS + r) * HD;
                    k_exact[base + 2 * i] = (lo as i32 - 8) as f32 * k_sc;
                    k_exact[base + 2 * i + 1] = (hi as i32 - 8) as f32 * k_sc;
                }
            }
        }

        // Build 4 speculative frontier rows of Q and sink.
        let mut q_raw = [[0.0f32; NH * HD]; 4];
        let mut sink_raw = [[0.0f32; NH]; 4];
        let mut rows = Vec::with_capacity(4);
        for ri in 0..4 {
            for v in q_raw[ri].iter_mut() {
                *v = lcg(&mut rng) * 2.0;
            }
            for v in sink_raw[ri].iter_mut() {
                *v = lcg(&mut rng) * 3.0;
            }
            rows.push(quantize_row_query(&q_raw[ri], &sink_raw[ri]));
        }

        for g in 0..NKV {
            let h0 = g * 3;
            let head_nib = &nibbles[g * PAGE_ROWS * 64..(g + 1) * PAGE_ROWS * 64];
            let head_sc = &scale_bits[g * PAGE_ROWS..(g + 1) * PAGE_ROWS];

            // Exact f32 ground truth (dequantized KV4).
            let mut gt_best = f32::NEG_INFINITY;
            for r in 0..PAGE_ROWS {
                let k_vec = &k_exact[(g * PAGE_ROWS + r) * HD..(g * PAGE_ROWS + r + 1) * HD];
                for ri in 0..4 {
                    for h in 0..3 {
                        let q_vec = &q_raw[ri][(h0 + h) * HD..(h0 + h + 1) * HD];
                        let mut dot = 0.0f32;
                        for d in 0..HD {
                            dot += q_vec[d] * k_vec[d];
                        }
                        let s = dot - sink_raw[ri][h0 + h];
                        if s > gt_best {
                            gt_best = s;
                        }
                    }
                }
            }

            // Scalar int8 path.
            let mut scalar_best = f32::NEG_INFINITY;
            for r in 0..PAGE_ROWS {
                let k_sc = f32::from_bits(head_sc[r]);
                let row = &head_nib[r * 64..(r + 1) * 64];
                for rq in &rows {
                    for h in 0..3 {
                        let mut a = 0i32;
                        for i in 0..64 {
                            let b = row[i];
                            let lo = (b & 0x0F) as i32;
                            let hi = (b >> 4) as i32;
                            a += lo * (rq.q_even[h0 + h][i] as i32) + hi * (rq.q_odd[h0 + h][i] as i32);
                        }
                        let s = ((a - rq.q_sum8[h0 + h]) as f32 * f32::from_bits(rq.q_sc_bits[h0 + h])) * k_sc
                            - f32::from_bits(rq.sink_bits[h0 + h]);
                        if s > scalar_best {
                            scalar_best = s;
                        }
                    }
                }
            }

            // AVX-512 VNNI path.
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx512vnni") {
                let vnni_best = unsafe { score_head_page_avx512vnni(head_nib, head_sc, &rows, h0) };
                let diff_vs_scalar = (vnni_best - scalar_best).abs();
                let diff_vs_gt = (vnni_best - gt_best).abs();
                eprintln!(
                    "g={g}: gt={gt_best:.4} scalar={scalar_best:.4} vnni={vnni_best:.4} |vnni-scalar|={diff_vs_scalar:.2e} |vnni-gt|={diff_vs_gt:.4}"
                );
                assert!(diff_vs_scalar < 1e-5, "AVX-512 VNNI != scalar: {vnni_best} vs {scalar_best}");
                assert!(diff_vs_gt < 0.15, "VNNI diverged from f32 GT: {vnni_best} vs {gt_best}");
            }
        }
    }
}
