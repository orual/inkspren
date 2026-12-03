# Zero-RoPE Chronological / Ordinal Retrieval Ideas

Inkling-2-Mini is Zero-RoPE past `1,024` tokens (`relbias(d) = 0` for all `d >= 1024`). That makes `.ikv` cartridge stitching position-free, but it means far-context keys (`d >= 1024`) carry **zero explicit positional signal** — causing ordinal off-by-one errors on multi-occurrence retrieval tasks (e.g. MRCR v2 8-needle) even under exact per-head `Q·K` (`INK_GPU_K_EXACT=1`).

## 1. Zero-Training Idea (Test First): Stratified Chronological Top-K

When selecting `K = 64` far pages from `score[0..far]` (already computed in `k_wht_kexact_score`):
- Pure global Top-64 can allocate 30–40 slots to a single high-similarity cluster (often near the end of the prompt), starving earlier occurrences at 3%–25% depth.
- **Stratified Top-K:** reserve e.g. `16` slots for the **best-scoring page in each of 16 equal chronological slices** of `0..far`, and fill the remaining `48` slots with global Top-K.
- **Properties:** Zero training, zero extra memory bandwidth (scores are already computed), completely general across codebases, logs, and multi-turn conversations, and guarantees every chronological era of a long context stays represented.

## 2. Learned Implant Idea (Future): `far_relbias(log(d))`

Inkling already adds a live 16-dim relative bias (`r_sc · relbias[d]`) at attention time for `d < 1024` without baking position into stored `K/V`.
- Extending `relbias` past `1,024` with a tiny learned log-distance basis (`4–8` smooth `log(d)` basis functions per head × `8` full visits × `24` heads = `~1.5k–3k` parameters, optionally paired with a tiny LoRA on `w_q`/`w_o`) trained on long-context chronological ordering & multi-needle tasks would give full-attention heads an explicit, monotonic sense of distance from `1k` to `4M+` tokens.
- **Cartridge-safe:** Because the bias is applied **live at attention time** as a function of relative distance `d`, stored `K/V` vectors remain 100% Zero-RoPE and `.ikv` cartridges remain freely stitchable.
