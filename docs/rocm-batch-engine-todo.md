# ROCm Multi-Sequence `BatchEngine` & Mode C Macro-Batching (TODO)

This note tracks the future port of Eris's Apple Metal multi-sequence batched engine (`crates/inkspren-metal/src/batch.rs`, `crates/inkspren-metal/src/cache/offload.rs`, `docs/technical_report.html` Acts 2–5) to `crates/inkspren-gpu/`.

## What Is Already Built in `inkspren-gpu`

- **Batched non-attention compute:** Wide prefill (`w = 256..3072`) already has fast batched HIP/CUDA kernels for RMSNorm, QKV/O GEMMs, MoE routing, IQ3/Q4 `MoeGuBatch` + `MoeDownBatch`, and LM head.
- **Mode B Per-Expert Zipf Hot Cache (`INK_EXPERT_HOT_SLOTS=<N>`):** Implemented in `crates/inkspren-gpu/src/experts/spill.rs`. Keeps a flat GPU pool of hot experts across cold prelude/coda banks with decayed LFU+LRU eviction (`B=1..8` decode traffic cut by ~80–97%).
- **Mode C Async Double-Buffered Layer-Prefetch (`INK_EXPERT_PREFETCH=1`):** Implemented in `crates/inkspren-gpu/src/experts/spill.rs`. Uses a dedicated HIP copy stream + double-buffered staging ring (`alt_stage` + `ready`/`done` events) to overlap cold Layer `L+1` H2D upload with Layer `L` GPU compute during wide prefill.
- **Act 5 WHT Upgrades:** `INK_WHT_DC_MEAN=1` (DC key mean subtraction + `-q·μ` sink compensation) and `INK_WHT_CENTROID=0` (centroid-off toggle) are implemented in `crates/inkspren-gpu/src/kernels/wht_attention.hip` and `crates/inkspren-gpu/src/cache/pager/wht.rs`.

## What Remains for Full Multi-Sequence `BatchEngine` (`B = 64..2048`)

1. **Multi-Sequence State & Scheduler (`crates/inkspren-gpu/src/batch/`):**
   - Per-sequence metadata (`seq_pos[b]`, `seq_cs[b]`, per-sequence KV page tables, active/finished masks, radix prefix sharing).
   - **FP16 Conv State Pool (`CS_POOL`):** `48 × 6656 × 3` f16 (`1.83 MiB/seq`, saving `468 MiB` at `B=256` at `rel_L2 = 0.000098`).
   - **Inter-Layer FP16 Macro-Batch State (`H_macro`):** `[B_macro, E]` (`~9 MiB` at `B_macro = 2048`, `~18 MiB` at `B_macro = 4096`) so Mode C can load each cold layer once and step `M` micro-batches (`micro = 256`) through it while streaming Layer `L+1` on the copy stream.
2. **Batched Multi-Sequence HIP Kernels:**
   - Batched decode short-conv (`k_kvprep_batch`) indexed by per-row `(seq_pos[b], seq_cs[b])` instead of contiguous `pos + row`.
   - Batched decode attention (`k_attn_batch_swa`, `k_attn_batch_wht_sparse`) reading per-sequence page tables + shared radix prefix blocks (TokenDance `k_attn_master_diff_b` style).
   - GPU top-k/top-p batched sampling.
3. **Tiered SWA (`SWA outer 256..1024 → WHT-K3V2`):**
   - Compresses outer 768 tokens of all 40 SWA rings (`~80 MiB → ~39–55 MiB` per session at `KL 0.00405`, `23/24` argmax) — negligible at `B=1`, huge at `B=64..256` (`-2.6 to -10.5 GiB` VRAM).
4. **Wide Prefill + Expert Spill Interop:**
   - Allow wide prefill (`w = 1024..3072`) when `expert_spill` is active so prefill amortizes cold layer uploads across `2,048–3,072` tokens instead of falling back to `w = 256`.
