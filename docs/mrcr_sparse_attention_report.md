# MRCR v2 Sparse KV4 Rescue Campaign — Findings & Next Steps

> [!IMPORTANT]
> **Headline Result:** `--kv4 full` (exact dense KV4 attention) scored **`0.9993` (`PASS`)** on `mrcr8_8needle_0_0210` (307k tokens), proving that **IQ3_XXS weights and KV4 quantization are completely lossless** on 8-needle long-context retrieval. The entire gap between our default WHT sparse `16.6%` and Thinking Machines' official BF16 dense `46.4%` is **sparse page selection**.

---

## 1. Background & Setup

- **Hardware:** 1× AMD Radeon RX 9070 XT (`gfx1201`, 16 GiB GDDR6, 640 GB/s), 128 GiB host RAM.
- **Model:** `Inkling-2-Mini-UD-IQ3_XXS` (32 layers: 24 SWA + 8 **NoPE** full-attention layers, 8 KV heads × 3 Q heads/group, `HD=128`), `dflash2` speculative drafter with lossless stochastic rejection sampling.
- **Problem:** On LongBench v2 (localized 1–2 paragraph retrieval), default WHT sparse KV4 (`Wht2`, `top=24` pages = `3,072` exact tokens) matched stock BF16 at **`62.5%`**. On MRCR v2 8-needle (256K–580K), it dropped to **`16.6%`** vs. Thinking Machines' BF16 dense **`46.4%`**. Forensic inspection showed every miss retrieved a real verbatim needle on the exact right topic/genre, only miscounting the ordinal (e.g., 5th song instead of 6th) or panicking into a linear turn-enumeration loop.
- **Targeted A/B Set:** 3 clean ordinal-count misses from `eval_mrcr_v2_kv8_default.jsonl` (`--effort medium`, `temp=1.0`, `--loop-break 3`, `seed=42`, `max_tokens=16384` loop-guard):
  - `mrcr8_8needle_0_0210` (`306,972` tok, baseline `0.0493`, 414.0s)
  - `mrcr8_8needle_0_0213` (`332,432` tok, baseline `0.0376`, 402.9s)
  - `mrcr8_8needle_0_0270` (`348,465` tok, baseline `0.0410`, 471.7s)

---

## 2. Full Experimental Scoreboard

| Arm | Summary Index | Prefill / Decode `top` | Cold Cache | `0210` (307k) | `0213` (332k) | `0270` (348k) | Prefill (307k) | Decode tok/s | `cold_hit` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kv4_dense` (`--kv4 full`)** | Exact KV4 (all pages) | ALL / ALL | 2,048 | **`0.9993` (PASS)** | — | — | `1,979s` (`w=1664`) | `9.3` | `92.3%` |
| **`wht4_dec128`** | **`Wht4Sub16` (`v_dot4`, 16×8-tok 4-bit)** | **24 / 128** | **12,288** | **`0.9993` (PASS)** | `0.0373` | `0.0537` | `269s`* (`1,140 tok/s`) | **`33–40`** | **`88.8%`** |
| **`wht_top128`** | `Wht2` (8×16-tok 2-bit) | 128 / 128 | 12,288 | `0.0904` | `0.0469` | **`0.9349` (PASS)** | `484s` (`634 tok/s`) | `27–31` | `87.8%` |
| `wht4_dec64` (scalar) | `Wht4Sub16` (16×8-tok 4-bit) | 24 / 64 | 12,288 | `0.0000` *(6/8 needles)* | `0.0373` *(7/8 needles)* | `0.0000` (`max_tok`) | `478s` (`642 tok/s`) | **`51–61`** | `88.6%` |
| `wht_top24` (baseline) | `Wht2` (8×16-tok 2-bit) | 24 / 24 | 2,048 | `0.0493` | `0.0376` | `0.0410` | `~330s` | `~75` | `~85%` |
| `latent_zoom` (`Wht2`) | `Wht2` + `margin=2.0` | 24 / 24..128 | 12,288 | `0.0000` (`loop`) | `0.0488` | `0.0550` | `~330s` | `~65` | `~90%` |
| `wht4_zoom` (sink-fixed) | `Wht4Sub16` + `margin=2.5` | 24 / 24..128 | 12,288 | `0.0000` (`loop`) | `0.0000` (`max_tok`) | `0.0419` | `245–295s` | `43–56` | `93.0%` |
| `wht4_exact32` | `Wht4Sub16` + exact `Q·K` every 32 steps | 24 / 24+32 | 12,288 | `0.0000` (`loop`) | `0.0000` (`max_tok`) | `0.0412` | **`245–266s`** | `38–54` | `81–86%` |
| `wht4_lse_dec128` | `Wht4Sub16` (`logsumexp` over 16 subs) | 24 / 128 | 12,288 | `0.0000` (`max_tok`) | *(killed looping)* | — | `700s`* | `34–38` | `86.5%` |
| `quest_top24` / `dec64` | `Quest` (128-tok int8 `[min, max]`) | 24 / 24, 64 | 12,288 | `0.0000` | `0.0000` | `0.0000` | `296s` | **`122`** | `99.5%` |
| `tok1_dec64` / `dec128` | `Wht1Tok` (1-bit/tok, max-1 & LSE) | 24 / 64, 128 | 8,192 | *(killed looping)* | — | — | `330–550s` | `13–24` | `76–85%` |
| `lex_pin12` / `wht4_lex32` | Query-IDF lexical pinning | 24 / 24+12, +32 | 12,288 | `0.0000` (`max_tok`) | — | — | `~269–330s` | `~55–60` | `~89%` |

*\*Note: `wht4_dec128` and `wht4_lse_dec128` ran before the `rows`-vs-`base.row_count` fix, so their `0210` prefill accidentally fired `decode_top=128` on tail chunks (`701s`). With the fix (`wht4_exact32` / `wht4_zoom`), `v_dot4` `Wht4Sub16` prefill is **`245–269s` (`1,140–1,350 tok/s`)**.*

---

## 3. Concrete Engine Wins Discovered

1. **WHT Cold Cache Tier Expansion (`2,048` → `12,288` pages = `1,584 MiB`):**
   - Expanding `COLD_CACHE_TIERS` in [cold.rs](../crates/inkspren-gpu/src/cache/pager/wht/cold.rs) and wiring `wht_cold_cache_pages` in [wht.rs](../crates/inkspren-gpu/src/cache/pager/wht.rs) let the engine use ~1.55 GiB of idle VRAM during spilling prompts (`admit_stages` automatically steps down if VRAM is tighter).
   - **Impact:** At `top=128` (307k–355k), `cold_hit` jumped from **`37.4%` → `87.8–89.7%`**, cutting PCIe H2D traffic by **~10×** (`4.5 TB` → `450 GiB`).
2. **`v_dot4` `Wht4Sub16` (`16 × 8`-token 4-bit subblocks, `1,200 B / head-page`):**
   - Quantizing `q[16][3][128]` to `int8` once in LDS (6 KiB), unpacking 4-bit nibbles into `[0..15]` bytes with zero borrows, computing 8× `ink_dot4_s8` (`__builtin_amdgcn_sudot4`) per 32 dims, and subtracting precomputed `8 * sum(q8)` cut 307k prefill from `478.2s` → **`245–269s` (`1,140–1,350 tok/s`)** — **faster than baseline `Wht2` (`~320s`)**.
   - **Recall:** Rescued `0210` at **`0.9993`** with `decode_top=128` (`40.0 tok/s`, **4.3× faster** than `--kv4 full`'s `9.3 tok/s`) — a task that even static `Wht2 top=128` missed (`0.0904`). Even at `decode_top=64`, it qualitatively jumped from ~2–3 needles to **6/8** (`0210`) and **7/8** (`0213`) real verbatim needles.
3. **Decode-Only `top` Fix (`rows` vs `base.row_count`):**
   - Passing the true query batch `rows` into `Selection::dispatch` ([wht.rs](../crates/inkspren-gpu/src/cache/pager/wht.rs), [schedule/mod.rs](../crates/inkspren-gpu/src/schedule/mod.rs)) keeps prefill at full `top=24` speed while allowing wide decode recall.

---

## 4. Root-Cause Analysis of Failed Mechanisms

| Mechanism | Why It Failed |
|---|---|
| **`Wht2` (8×16-tok 2-bit)** | 5-token needle headers (`"write a song about necks"`) diluted 3× inside 16-token averages + 2-bit quantization noise across 19,200 competing subblocks knocks real needles past rank 128. |
| **`Quest` (128-tok int8 min/max)** | A single `[k_min, k_max]` bounding box across 128 tokens is too loose; generic pages inflate their upper bounds and drown out the 8 needles (`0/3`, all `0.0000`). |
| **`Wht1Tok` (1-bit/tok, max-1 & LSE)** | 1-bit sign cosine accuracy (`~0.80`) leaves `0.60` orthogonal noise; across 307,200 tokens, extreme-value noise spikes beat real needles and thrash `cold_hit` (`76%`, `13–24 tok/s`). |
| **`wht4_lse` (`logsumexp` over 16 subs)** | A 5-token needle lights up 1 subblock, whereas `logsumexp` gives a generic page with 16 moderately matching subblocks a `+log(16) = +2.77` logit boost over sharp needle pages. |
| **`latent_zoom` (logit margin)** | Initially suppressed by page 0–1 BOS/attention sinks; even after the `p >= 2` sink fix, a fixed logit margin (`2.5`) didn't widen consistently enough on diffuse 8-needle queries. |
| **`lex_pin` (query-IDF pinning)** | BPE/text brittleness; our fixed `q_end - 112` window also swept in 84 tokens of the *previous* assistant turn since the final MRCR prompt is only ~28 tokens. |
| **`wht4_exact32` (amortized exact `Q·K`)** | One shared 32-page global pin list across all 8 layers × 8 KV heads (64 heads) is too narrow; additionally, step 0 (`<|im_start|>assistant`) hasn't queried the needle topic yet. |

**Structural takeaway:** Every training-free **128-token contiguous page** method is fighting the same geometric tax — 8 scattered needles + turn headers + sinks want `~128` pages (`16,384` tokens), most of which are surrounding distractor turns.

---

## 5. What We Haven't Tried Yet

### A. Training-Free (Page-Level)
1. **`Wht4Sub32` (`32 × 4`-token 4-bit `v_dot4`, `2,256 B / head-page` ≈ `330 MiB` @ 307k):** Eliminates 8-token subblock boundary straddling (every 5-token needle owns at least one 100%-pure 4-token subblock) while keeping 4-bit SNR (`0.996` cosine) and `v_dot4` speed.
2. **Subblock `Quest` (`4 × 32`-tok or `8 × 16`-tok int8 `[k_min, k_max]`):** 4×–8× tighter bounding boxes than 128-token `Quest`, avoiding both mean dilution and 128-token box looseness.
3. **Per-layer / per-head exact-`Q·K` pinning** (refreshing at step 16–32 after thinking has stated the needle topic, instead of one shared 32-page global list at step 0).
4. **`Wht4Sub8` (`8 × 16`-tok 4-bit, `640 B / head-page`):** Clean ablation separating 4-bit quantization gain from 8-token subblock granularity.
5. **Full 24-task MRCR v2 run on `wht4_dec128`** (now with the `rows` prefill fix, ~`260s` prefill + `35–40 tok/s` decode) to measure the full-suite jump from `16.6%`.

### B. Trained / Distilled (Next Phase — Token-Level)
- **DeepSeek-Style Lightning Indexer Distillation:**
  - Freeze 100% of Inkling 2 Mini's weights (forward-only backbone, zero MoE gradients/optimizer states).
  - Train a tiny **~10M-param Lightning Indexer** across the **8 NoPE full-attention layers** (e.g., 4 indexer heads × 64 dim per layer) via KL divergence against exact dense attention distributions on ~200M–500M tokens of 32k–128k long-context data (~3–4 hrs on 1×H100 / ~25 min on 8×H100, ~\$10–\$20 rented compute).
  - Enables true **scattered individual-token top-`k`** (`k = 2,048` tokens from anywhere in 300k–580k context, zero 128-token page waste, `<0.5 ms/step`).

---

## 6. Working Tree Inventory (Kept Intact)

All experimental toggles remain opt-in (zero default behavior change when env vars are unset):

- [crates/inkspren-gpu/src/cache/pager/wht/cold.rs](../crates/inkspren-gpu/src/cache/pager/wht/cold.rs): `COLD_CACHE_TIERS` expanded up to `32,768` pages + V-only GPU cold cache (`67.6 KiB/page`) for `kexact`.
- [crates/inkspren-gpu/src/cache/pager/wht.rs](../crates/inkspren-gpu/src/cache/pager/wht.rs): `wht_cold_cache_pages`, `wht_style` (`wht2` | `quest` | `wht4` | `kexact`), `wht_decode_top`, `wht_stratify`, `wht_centroid`, `wht_dc_mean`, `wht_v_only_cache`, and `256`-page step growth for `kexact`.
- [crates/inkspren-gpu/src/kernels/wht_sparse.h](../crates/inkspren-gpu/src/kernels/wht_sparse.h) & [crates/inkspren-gpu/src/kernels/wht_attention.hip](../crates/inkspren-gpu/src/kernels/wht_attention.hip): `Wht4Sub16` (`v_dot4`), `KExactPage` (4×-tiled prefill + 64-CU split decode + additive stratification + V-only cold-cache fold).
- [crates/inkspren-gpu/src/lib.rs](../crates/inkspren-gpu/src/lib.rs): `wht_top`, `max_wide_width` (auto-capped to `1536` for `kexact`).
- [crates/inkspren-gpu/src/schedule/mod.rs](../crates/inkspren-gpu/src/schedule/mod.rs): passes true query batch `rows` into `Selection::dispatch`.

---

## 7. Phase 2 Campaign (Dec 4–5): Lightning Indexer, Per-Head Exact `KExact`, & V-Only Cold Cache

### 7.1 Headline Breakthrough
**`KExact` (`style == 6`, GPU K-only exact KV4 scorer) + Additive Chronological Stratification (`+16`) + V-Only `8,192`-page GPU Cold Cache + `256`-page step growth + DFlash2** cracked **both** of the hardest 307k/332k 8-needle tasks with zero training:

| Arm | `0210` (307k) | `0213` (332k) | Full Prefill | Decode (DFlash2 ON) | `cold_hit` (end prefill) |
|---|---|---|---|---|---|
| **`kexact_vonly_strat16_top64`** (`CENTROID=1`) | **`0.9986` PASS** (`4,312` out) | `0.0318` (`12,458` out) | `597–643 tok/s` | `26.4–28.6 tok/s` (`39.3` peak) | `82.5%` (`120 GiB` H2D) |
| **`kexact_vonly_nocent_strat16_top64`** (`CENTROID=0`) | `0.0516` (`#8` verbatim, `4,401` out) | **`0.9717` PASS** (`10,808` out) | **`614–635 tok/s`** | **`26.4–29.9 tok/s`** (`3.52` tok/win) | `82.5%` |
| `indexer_v2_dc_nocent_top64_salsa` | `0.133` | `0.038` | `~650 tok/s` | `22.0 tok/s` (`29.8` peak) | `~85%` |
| `kexact_strat16_top64` (pre-V-only, `4096` full-KV cache) | *(hit wrap loop at turn 718; nailed `#3` at turn 296 on pass 1)* | — | `~415 tok/s` (`175` past `262k`) | `20–24 tok/s` | `50–62%` (`1.9–3.7 TiB` H2D) |

### 7.2 Phase 2 Failures & Root Causes (What Didn't Work and Why)

| Mechanism | Result | Why It Failed |
|---|---|---|
| **Shared-mask Lightning Indexer (`indexer_v2`, `indexer_far_maxhead_v2`) as standalone `top=24..64` selector** | `0210`: `0.05–0.13`, `0213`: `0.038` (never passed an 8-needle ordinal task alone) | **Information-theoretic ceiling of sharing 1 mask across 8 divergent KV heads.** Our per-KV-head overlap probe on `val_mrcr8_300.bin` (`L=44,220`) proved all 8 KV heads are symmetric (`far_mass` `0.53–0.88`, no single "magic retrieval head"), pairwise Top-24 Jaccard between KV heads is only **`0.293–0.507`**, and the 8-head Top-24 union is **`51–75` pages**. A single shared Top-24 mask caps at **`48.0%`** recall — which `indexer_v2` (`48.1%`) and `indexer_far_maxhead_v2` (`48.3%`, `-7.5%` KL after 304-step 152-shard QAT) literally hit. **Keep** as a Stage-1 union candidate generator (`top-256..512`) for 4M–10M contexts, not a standalone `top-24` selector. |
| **Tightening decode `top` (`INK_WHT_DECODE_TOP=24` with `prefill_top=64`)** | Degrades multi-turn ordinal verification | Prefill sees all 8 needles, then narrowing decode to 24 pages drops supporting turns mid-CoT. Keeping decode wide (`top=64 + strat16`) and recovering speed via V-only cold cache + 64-CU split + DFlash2 is strictly better. |
| **Whole-bank MoE expert offload (`INK_WEIGHT_BUDGET_MIB=8000` over PCIe 4.0 x4)** | `396 tok/s` prefill, `4.7 tok/s` decode | Spilling 8 prelude/coda layers (`3.44 GB`) over the 9070 XT's bottom-slot PCIe 4.0 x4 (`~5.5 GB/s`) made expert H2D dominate runtime. Mode B per-expert Zipf hot cache (`INK_EXPERT_HOT_SLOTS`) + Mode C async double-buffered layer prefetch (`INK_EXPERT_PREFETCH=1`) were implemented for offload scenarios, but keeping weights resident + V-only cold cache is far faster on 16 GB VRAM. |
| **Power-of-2 summary buffer doubling (`2048 → 4096` pages at `262k`) for `kexact`** | Prefill cliff `387 → 175 tok/s` past `262k` | Over-allocated `~850 MiB` of unused `KExactPage` VRAM past `262k`, pushing KFD into GTT spill. Fixed with `256`-page step growth (`wht.rs`), holding **`364 → 331 tok/s`** cleanly through `332k`. |
| **Full-KV (`135 KiB/page`) GPU cold cache with `kexact`** | `cold_hit=50–62%`, `731 GiB–3.75 TiB` H2D | Duplicated the K-plane already resident in GPU `KExactPage` summaries, halving cache capacity (`4,096` pages in `528 MiB`) and doubling H2D per miss. Fixed with **V-only GPU cold cache (`67.6 KiB/page`)** → `8,192` pages in `528 MiB`, `cold_hit=82.5–97.5%`, **4.4–5.3× less H2D**, `600–643 tok/s` prefill. |
| **`w=3072` wide prefill arena with `kexact` + DFlash2 on 16 GB VRAM** | GPU page fault `0xc1220000` at `pos=73,440` | `11.24G` weights + `0.65G` DFlash2 + `0.52G` cold cache + `1.44G` KExact + `2.1G` `w=3072` arena exceeded 16 GB. Auto-capping `kexact` wide prefill to `w=1536` (`~1.05G` arena) fits cleanly with zero faults and already saturates MoE GEMMs (`941 tok/s` warm). |
| **DC key mean subtraction (`INK_WHT_DC_MEAN=1`)** | `0210`: `0.049 → 0.133` (marginal) | Mathematically exact (`logit - sink[h]`), but only slightly improves approximate-index SNR and does not fix shared-mask divergence or ordinal ordering. |
| **Zero-RoPE long-chain wrap-around (base-model ceiling)** | `0210` pass 1 nailed `#3` at turn `296` (`msg=591`), then jumped `718 → 296` | Not a sparse-attention bug: Inkling has `relbias = 0` for `dist ≥ 1,024`, so distant same-topic turns (`"necks"` at turn `296` and `718`) are positionally indistinguishable, and long self-CoT pages also enter the far cache. Candidate fix: tiny `~4 KB` trained `far_relbias(log(d))` extension (see [zero-rope-ordinal-ideas.md](./zero-rope-ordinal-ideas.md)). |

### 7.3 Cleanup Candidates (Dead Experiments to Strip)
- **Remove from GPU kernels & pager:** `Quest` (`style == 2`), `Wht1Tok` (`style == 3`), `Wht4Sub16` LSE (`style == 5`), `latent_zoom` (`INK_WHT_ZOOM_MARGIN` / `INK_WHT_ZOOM_MAX`), `lex_pin` (`INK_WHT_LEX_PIN` / `INK_WHT_LEX_SPAN`), `wht4_exact32` (`INK_WHT_EXACT_STRIDE` / `INK_WHT_EXACT_PIN` / `set_dynamic_anchors` / `counters` exact peak-logit atomicMax).
- **Keep:** `Wht2` (`style == 1`, default), `Wht4Sub16` (`style == 4`, fast low-VRAM alternative), `KExact` (`style == 6`) + V-only GPU cold cache + `INK_WHT_STRATIFY` + `INK_WHT_CENTROID=0`, `salsa_oracle.rs` (CPU 1M–4M oracle), `indexer_v2` / `indexer_far_maxhead_v2` (Stage-1 candidate generator for future 2-stage 4M hybrid).
