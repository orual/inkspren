//! Opt-in per-step logit, residual, pass-convergence, and sparse-page diagnostic tap
//! (`INK_LOOP_DIAG=/path/to/diag.jsonl`, `INK_LOOP_DIAG_EVERY=8`).
//!
//! Zero overhead when `INK_LOOP_DIAG` is unset.

use crate::driver::{Buffer, Stream};
use crate::model::E;
use crate::Result;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::sync::Arc;

/// The 5 architectural residual checkpoints (all are full-attention cuts):
///   0: slot  5 (end of pre-loop)
///   1: slot 17 (end of Pass 0)
///   2: slot 35 (end of Pass 1)
///   3: slot 47 (end of Pass 2)
///   4: slot 23 (coda)
fn checkpoint_idx(slot: usize) -> Option<usize> {
    match slot {
        5 => Some(0),
        17 => Some(1),
        35 => Some(2),
        47 => Some(3),
        23 => Some(4),
        _ => None,
    }
}

pub(crate) struct LoopDiag {
    out: Option<BufWriter<std::fs::File>>,
    every: u64,
    request_idx: u64,
    prompt_len: usize,
    prompt_pages: usize,
    step_idx: u64,
    active: bool,
    cur_pos: usize,
    cur_gen: usize,

    // Per-step checkpoint residuals h_q[0..5]
    ckpt_vecs: [Vec<f32>; 5],
    ckpt_valid: [bool; 5],

    // Per-step sparse union mask stats across the 8 full-attention visits
    far_pages_max: usize,
    sel_union_sum: usize,
    sel_union_visits: usize,
    self_sel_sum: usize,
    self_sel_total: usize,
    coda_self_sel: usize,
    coda_sel_total: usize,
    jaccard_sum: f64,
    jaccard_visits: usize,
    prev_masks: [Vec<u32>; 8],

    // Residual history for limit-cycle detection (capped at 2048 snapshots)
    fout_hist: Vec<Vec<f32>>,
    fout_norms: Vec<f32>,
    fout_scratch: Vec<f32>,
    logit_scratch: Vec<f32>,
}

impl LoopDiag {
    pub(crate) fn from_options(sparse: &inkspren_core::runtime::SparseOptions) -> Option<Self> {
        let adaptive_on = sparse.wht_adaptive_top;
        let path_opt = sparse.loop_diag.as_ref().filter(|p| !p.as_os_str().is_empty());
        if path_opt.is_none() && !adaptive_on {
            return None;
        }
        let every = (sparse.loop_diag_every as u64).max(1);
        let out = if let Some(path) = path_opt {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .ok()?;
            eprintln!(
                "[loop-diag] enabled: path={} every={} steps",
                path.display(),
                every
            );
            Some(BufWriter::new(file))
        } else {
            None
        };
        Some(Self {
            out,
            every,
            request_idx: 0,
            prompt_len: 0,
            prompt_pages: 0,
            step_idx: 0,
            active: false,
            cur_pos: 0,
            cur_gen: 0,
            ckpt_vecs: std::array::from_fn(|_| vec![0.0f32; E]),
            ckpt_valid: [false; 5],
            far_pages_max: 0,
            sel_union_sum: 0,
            sel_union_visits: 0,
            self_sel_sum: 0,
            self_sel_total: 0,
            coda_self_sel: 0,
            coda_sel_total: 0,
            jaccard_sum: 0.0,
            jaccard_visits: 0,
            prev_masks: std::array::from_fn(|_| Vec::new()),
            fout_hist: Vec::with_capacity(512),
            fout_norms: Vec::with_capacity(512),
            fout_scratch: vec![0.0f32; E],
            logit_scratch: Vec::new(),
        })
    }

    pub(crate) fn on_prefill(&mut self, prompt_len: usize) {
        self.request_idx += 1;
        self.prompt_len = prompt_len;
        self.prompt_pages = prompt_len / 128;
        self.step_idx = 0;
        self.active = false;
        self.fout_hist.clear();
        self.fout_norms.clear();
        for m in &mut self.prev_masks {
            m.clear();
        }
    }

    pub(crate) fn begin_step(&mut self, pos: usize, gen: usize) {
        if self.prompt_len == 0 || (gen <= 1 && self.cur_gen > 1) || pos < self.cur_pos {
            self.on_prefill(pos);
        }
        self.active = self.step_idx % self.every == 0;
        self.step_idx += 1;
        self.cur_pos = pos;
        self.cur_gen = gen;
        if self.active {
            self.ckpt_valid = [false; 5];
            self.far_pages_max = 0;
            self.sel_union_sum = 0;
            self.sel_union_visits = 0;
            self.self_sel_sum = 0;
            self.self_sel_total = 0;
            self.coda_self_sel = 0;
            self.coda_sel_total = 0;
            self.jaccard_sum = 0.0;
            self.jaccard_visits = 0;
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    /// Record pre-attention residual `h_q` (oldest chronological row in the window, i.e., `pos`)
    /// at one of the 5 checkpoint slots (5, 17, 35, 47, 23).
    pub(crate) fn record_visit_residual(
        &mut self,
        stream: &Arc<Stream>,
        act: &Buffer<f32>,
        act_start: usize,
        stride: usize,
        rows: usize,
        xq_off: u32,
        slot: usize,
    ) -> Result<()> {
        if !self.active || rows == 0 {
            return Ok(());
        }
        let Some(ci) = checkpoint_idx(slot) else {
            return Ok(());
        };
        // Physical rows run in reverse chronological order: row `rows - 1` is chronological `pos`.
        let phys_row = rows - 1;
        let base = act_start + phys_row * stride + xq_off as usize;
        stream.memcpy_dtoh(&act.slice(base..base + E), &mut self.ckpt_vecs[ci])?;
        stream.synchronize()?;
        self.ckpt_valid[ci] = true;
        Ok(())
    }

    /// Record the already-host-resident union bitmask for a sparse full-attention visit.
    pub(crate) fn record_sparse_union(
        &mut self,
        slot: usize,
        hot_start: usize,
        union: &[u32],
    ) {
        if !self.active {
            return;
        }
        let v_idx = match slot {
            5 => 0,
            11 => 1,
            17 => 2,
            29 => 3,
            35 => 4,
            41 => 5,
            47 => 6,
            23 => 7,
            _ => return,
        };
        self.far_pages_max = self.far_pages_max.max(hot_start);
        let mut sel = 0usize;
        let mut self_sel = 0usize;
        for (wi, &w) in union.iter().enumerate() {
            let mut bits = w;
            let base = wi * 32;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                let page = base + b;
                if page >= hot_start {
                    break;
                }
                sel += 1;
                if page >= self.prompt_pages {
                    self_sel += 1;
                }
                bits &= bits - 1;
            }
        }
        self.sel_union_sum += sel;
        self.sel_union_visits += 1;
        self.self_sel_sum += self_sel;
        self.self_sel_total += sel;
        if slot == 23 {
            self.coda_self_sel = self_sel;
            self.coda_sel_total = sel;
        }

        // Jaccard overlap vs previous sampled step for this visit.
        let prev = &mut self.prev_masks[v_idx];
        if !prev.is_empty() {
            let common_len = prev.len().min(union.len());
            let mut inter = 0u32;
            let mut uni = 0u32;
            for i in 0..common_len {
                inter += (prev[i] & union[i]).count_ones();
                uni += (prev[i] | union[i]).count_ones();
            }
            for &w in &prev[common_len..] {
                uni += w.count_ones();
            }
            for &w in &union[common_len..] {
                uni += w.count_ones();
            }
            if uni > 0 {
                self.jaccard_sum += (inter as f64) / (uni as f64);
                self.jaccard_visits += 1;
            }
        }
        prev.clear();
        prev.extend_from_slice(union);
    }

    /// Finish the sampled step: read `fout` and `logits` from GPU, compute summary stats,
    /// and append one JSON line.
    pub(crate) fn finish_step(
        &mut self,
        stream: &Arc<Stream>,
        act: &Buffer<f32>,
        fout_off: usize,
        logits_off: usize,
        n_vocab: usize,
        softcap: f32,
        eos: u32,
    ) -> Result<Option<(f32, f32, f32, usize)>> {
        if !self.active {
            return Ok(None);
        }
        self.active = false;

        stream.memcpy_dtoh(&act.slice(fout_off..fout_off + E), &mut self.fout_scratch)?;
        if self.logit_scratch.len() != n_vocab {
            self.logit_scratch.resize(n_vocab, 0.0);
        }
        stream.memcpy_dtoh(
            &act.slice(logits_off..logits_off + n_vocab),
            &mut self.logit_scratch,
        )?;
        stream.synchronize()?;

        // 1. Apply softcap (matches Sampler) and compute logit distribution stats.
        let mut z_max = f32::NEG_INFINITY;
        let mut z_sum = 0.0f64;
        let mut z_sq = 0.0f64;
        let mut top5: [(u32, f32); 5] = [(0, f32::NEG_INFINITY); 5];
        for (i, slot) in self.logit_scratch.iter_mut().enumerate() {
            let mut z = *slot;
            if softcap > 0.0 {
                z = (z / softcap).tanh() * softcap;
                *slot = z;
            }
            if z > z_max {
                z_max = z;
            }
            z_sum += z as f64;
            z_sq += (z as f64) * (z as f64);
            if z > top5[4].1 {
                top5[4] = (i as u32, z);
                let mut k = 4;
                while k > 0 && top5[k].1 > top5[k - 1].1 {
                    top5.swap(k, k - 1);
                    k -= 1;
                }
            }
        }
        let n_f = n_vocab as f64;
        let z_mean = z_sum / n_f;
        let z_std = (z_sq / n_f - z_mean * z_mean).max(0.0).sqrt();

        let mut exp_sum = 0.0f64;
        for &z in &self.logit_scratch {
            exp_sum += ((z - z_max) as f64).exp();
        }
        let inv_exp = 1.0 / exp_sum;
        let mut entropy = 0.0f64;
        for &z in &self.logit_scratch {
            let p = ((z - z_max) as f64).exp() * inv_exp;
            if p > 1e-12 {
                entropy -= p * p.ln();
            }
        }
        let prob_of = |z: f32| -> f64 { ((z - z_max) as f64).exp() * inv_exp };
        let top1_id = top5[0].0;
        let top1_z = top5[0].1;
        let top1_p = prob_of(top1_z);
        let top2_id = top5[1].0;
        let top2_z = top5[1].1;
        let top2_p = prob_of(top2_z);
        let margin = top1_z - top2_z;
        let z_eos = self.logit_scratch.get(eos as usize).copied().unwrap_or(0.0);
        let p_eos = prob_of(z_eos);

        // 2. Final residual `fout` norms and recurrence cosines.
        let (fout_norm, fout_max_abs) = norm_and_max(&self.fout_scratch);
        let hist_len = self.fout_hist.len();
        let cos_at_lag = |lag: usize| -> Option<f32> {
            if hist_len >= lag {
                let idx = hist_len - lag;
                Some(cosine(&self.fout_scratch, fout_norm, &self.fout_hist[idx], self.fout_norms[idx]))
            } else {
                None
            }
        };
        let cos_prev = cos_at_lag(1);
        let cos_lag4 = cos_at_lag(4);
        let cos_lag16 = cos_at_lag(16);
        let cos_lag64 = cos_at_lag(64);
        let mut max_cos_hist = -1.0f32;
        let mut max_cos_lag = 0usize;
        if hist_len >= 4 {
            for idx in 0..=(hist_len - 4) {
                let c = cosine(&self.fout_scratch, fout_norm, &self.fout_hist[idx], self.fout_norms[idx]);
                if c > max_cos_hist {
                    max_cos_hist = c;
                    max_cos_lag = hist_len - idx;
                }
            }
        }
        if self.fout_hist.len() < 2048 {
            self.fout_hist.push(self.fout_scratch.clone());
            self.fout_norms.push(fout_norm);
        } else {
            // Keep rolling window of last 2048 snapshots
            self.fout_hist.remove(0);
            self.fout_norms.remove(0);
            self.fout_hist.push(self.fout_scratch.clone());
            self.fout_norms.push(fout_norm);
        }

        // 3. Pass-to-pass recurrent residual convergence.
        let mut pass_norms = [0.0f32; 5];
        for i in 0..5 {
            if self.ckpt_valid[i] {
                pass_norms[i] = norm_and_max(&self.ckpt_vecs[i]).0;
            }
        }
        let pass01_cos = if self.ckpt_valid[1] && self.ckpt_valid[2] {
            cosine(&self.ckpt_vecs[1], pass_norms[1], &self.ckpt_vecs[2], pass_norms[2])
        } else {
            0.0
        };
        let pass12_cos = if self.ckpt_valid[2] && self.ckpt_valid[3] {
            cosine(&self.ckpt_vecs[2], pass_norms[2], &self.ckpt_vecs[3], pass_norms[3])
        } else {
            0.0
        };
        let pass01_rel = if self.ckpt_valid[1] && self.ckpt_valid[2] && pass_norms[1] > 0.0 {
            l2_diff(&self.ckpt_vecs[2], &self.ckpt_vecs[1]) / pass_norms[1]
        } else {
            0.0
        };
        let pass12_rel = if self.ckpt_valid[2] && self.ckpt_valid[3] && pass_norms[2] > 0.0 {
            l2_diff(&self.ckpt_vecs[3], &self.ckpt_vecs[2]) / pass_norms[2]
        } else {
            0.0
        };
        let coda_cos = if self.ckpt_valid[3] && self.ckpt_valid[4] {
            cosine(&self.ckpt_vecs[3], pass_norms[3], &self.ckpt_vecs[4], pass_norms[4])
        } else {
            0.0
        };

        // 4. Sparse union stats.
        let sel_union_avg = if self.sel_union_visits > 0 {
            (self.sel_union_sum as f64) / (self.sel_union_visits as f64)
        } else {
            0.0
        };
        let self_page_frac = if self.self_sel_total > 0 {
            (self.self_sel_sum as f64) / (self.self_sel_total as f64)
        } else {
            0.0
        };
        let coda_self_frac = if self.coda_sel_total > 0 {
            (self.coda_self_sel as f64) / (self.coda_sel_total as f64)
        } else {
            0.0
        };
        let mask_jaccard = if self.jaccard_visits > 0 {
            self.jaccard_sum / (self.jaccard_visits as f64)
        } else {
            0.0
        };

        // Write compact JSONL line (when INK_LOOP_DIAG path is configured).
        if let Some(out) = self.out.as_mut() {
            let _ = writeln!(
                out,
            "{{\"req\":{},\"pos\":{},\"gen\":{},\"prompt_len\":{},\
             \"top1_id\":{},\"top1_p\":{:.5},\"top1_z\":{:.3},\
             \"top2_id\":{},\"top2_p\":{:.5},\"top2_z\":{:.3},\
             \"margin\":{:.3},\"entropy\":{:.4},\"p_eos\":{:.6},\"z_eos\":{:.3},\
             \"z_mean\":{:.3},\"z_std\":{:.3},\
             \"top5\":[[{},{:.4}],[{},{:.4}],[{},{:.4}],[{},{:.4}],[{},{:.4}]],\
             \"fout_norm\":{:.3},\"fout_max\":{:.3},\
             \"cos_prev\":{},\"cos_lag4\":{},\"cos_lag16\":{},\"cos_lag64\":{},\
             \"max_cos_hist\":{:.4},\"max_cos_lag\":{},\
             \"pass_norms\":[{:.2},{:.2},{:.2},{:.2},{:.2}],\
             \"pass01_cos\":{:.4},\"pass12_cos\":{:.4},\"pass01_rel\":{:.4},\"pass12_rel\":{:.4},\"coda_cos\":{:.4},\
             \"far_pages\":{},\"sel_union_avg\":{:.1},\"self_page_frac\":{:.4},\"coda_self_frac\":{:.4},\"mask_jaccard\":{:.4}}}",
            self.request_idx,
            self.cur_pos,
            self.cur_gen,
            self.prompt_len,
            top1_id,
            top1_p,
            top1_z,
            top2_id,
            top2_p,
            top2_z,
            margin,
            entropy,
            p_eos,
            z_eos,
            z_mean,
            z_std,
            top5[0].0,
            prob_of(top5[0].1),
            top5[1].0,
            prob_of(top5[1].1),
            top5[2].0,
            prob_of(top5[2].1),
            top5[3].0,
            prob_of(top5[3].1),
            top5[4].0,
            prob_of(top5[4].1),
            fout_norm,
            fout_max_abs,
            opt_f32(cos_prev),
            opt_f32(cos_lag4),
            opt_f32(cos_lag16),
            opt_f32(cos_lag64),
            max_cos_hist,
            max_cos_lag,
            pass_norms[0],
            pass_norms[1],
            pass_norms[2],
            pass_norms[3],
            pass_norms[4],
            pass01_cos,
            pass12_cos,
            pass01_rel,
            pass12_rel,
            coda_cos,
            self.far_pages_max,
            sel_union_avg,
            self_page_frac,
            coda_self_frac,
            mask_jaccard,
            );
            let _ = out.flush();
        }
        Ok(Some((entropy as f32, margin, max_cos_hist, self.far_pages_max)))
    }
}

fn opt_f32(v: Option<f32>) -> String {
    match v {
        Some(x) => format!("{x:.4}"),
        None => "null".to_string(),
    }
}

fn norm_and_max(v: &[f32]) -> (f32, f32) {
    let mut sq = 0.0f64;
    let mut mx = 0.0f32;
    for &x in v {
        sq += (x as f64) * (x as f64);
        mx = mx.max(x.abs());
    }
    (sq.sqrt() as f32, mx)
}

fn cosine(a: &[f32], na: f32, b: &[f32], nb: f32) -> f32 {
    let denom = (na as f64) * (nb as f64);
    if denom <= 1e-12 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
    }
    (dot / denom) as f32
}

fn l2_diff(a: &[f32], b: &[f32]) -> f32 {
    let mut sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y) as f64;
        sq += d * d;
    }
    sq.sqrt() as f32
}
