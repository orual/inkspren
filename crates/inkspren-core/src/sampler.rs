//! CPU sampler over the GPU logits: softcap -> top-k -> temperature -> top-p -> draw.

use std::cmp::Ordering;

#[derive(Clone, Copy)]
pub struct SamplerRng(u64);

impl SamplerRng {
    pub fn seeded(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
}

pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub softcap: f32,
    state: SamplerRng,
    cand: Vec<(f32, u32)>,
}

impl Sampler {
    pub fn new(temp: f32, top_k: usize, top_p: f32, softcap: f32, seed: u64) -> Sampler {
        Sampler { temp, top_k: top_k.max(1), top_p, softcap, state: SamplerRng::seeded(seed), cand: Vec::with_capacity(256) }
    }

    pub fn greedy(&self) -> bool { self.temp <= 0.0 }

    pub fn rng(&self) -> SamplerRng { self.state }

    pub fn set_rng(&mut self, state: SamplerRng) { self.state = state; }

    /// Advance the RNG and return a fresh 64-bit seed (used to seed GPU draft sampling).
    pub fn next_seed(&mut self) -> u64 {
        self.state.0 = self.state.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_seed() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        self.sample_with_softcap(logits, self.softcap)
    }

    /// Sample from `logits` using an explicit `softcap` override (pass `0.0` when `logits` are
    /// already post-softcap, e.g. from `LoopCD-Logits`/`Adaptive`).
    pub fn sample_with_softcap(&mut self, logits: &[f32], softcap: f32) -> u32 {
        self.sample_filtered_with_softcap(logits, None, softcap)
    }

    /// Sample from `logits` while excluding `banned` (used only by opt-in
    /// `--loop-break 3` on a 2nd consecutive verbatim-cycle trigger).
    /// Handles both greedy (`temp <= 0`) and stochastic (`temp > 0`) decoding.
    pub fn sample_excluding(&mut self, logits: &[f32], banned: u32) -> u32 {
        if self.greedy() {
            let mut best_id = None;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &x) in logits.iter().enumerate() {
                if i as u32 == banned {
                    continue;
                }
                if best_id.is_none() || x.total_cmp(&best_val) == Ordering::Greater {
                    best_val = x;
                    best_id = Some(i as u32);
                }
            }
            return best_id.unwrap_or(banned);
        }
        self.sample_filtered_with_softcap(logits, Some(banned), self.softcap)
    }

    fn sample_filtered_with_softcap(&mut self, logits: &[f32], banned: Option<u32>, softcap: f32) -> u32 {
        // top-k on raw logits (softcap is monotonic, so the order is the same).
        // `total_cmp` keeps a NaN logit ordered instead of panicking.
        let avail = logits.len().saturating_sub(usize::from(banned.is_some_and(|b| (b as usize) < logits.len())));
        if avail == 0 {
            return banned.unwrap_or(0);
        }
        let k = self.top_k.min(avail);
        self.cand.clear();
        let mut floor = f32::NEG_INFINITY;
        let mut floor_at = 0;
        for (i, &x) in logits.iter().enumerate() {
            if banned == Some(i as u32) {
                continue;
            }
            if self.cand.len() < k {
                self.cand.push((x, i as u32));
                if self.cand.len() == 1 || x.total_cmp(&floor) == Ordering::Less {
                    floor = x;
                    floor_at = self.cand.len() - 1;
                }
            } else if x.total_cmp(&floor) == Ordering::Greater {
                self.cand[floor_at] = (x, i as u32);
                floor_at = (0..k)
                    .min_by(|&a, &b| self.cand[a].0.total_cmp(&self.cand[b].0))
                    .unwrap();
                floor = self.cand[floor_at].0;
            }
        }
        self.cand
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        self.sample_sorted_candidates(softcap)
    }

    /// Exact fast path over GPU-extracted top candidates (`[count, gmax, Z, bad, (raw, id)...]`).
    /// Returns `None` when the 256-slot cutoff buffer overflowed or didn't cover `top_k`/`top_p`,
    /// signaling the caller to fall back to a full-row CPU readback.
    pub fn sample_candidates(&mut self, buf: &[u32]) -> Option<u32> {
        let n = self.prepare_gpu_candidates(buf)?;
        Some(self.draw_normalized_candidates(n))
    }

    /// Lossless speculative rejection verification over GPU-extracted top candidates.
    /// Returns `None` when the candidate buffer requires full-row CPU fallback; otherwise
    /// returns `Ok(())` if `draft_tok` is accepted with `min(1, p_target(d) / q_draft(d))`,
    /// or `Err(bonus)` sampled from `norm(max(0, p_target - q_draft))`.
    pub fn verify_draft_candidates(
        &mut self,
        buf: &[u32],
        draft_tok: u32,
        draft_dist: &[(u32, f32)],
    ) -> Option<Result<(), u32>> {
        let n = self.prepare_gpu_candidates(buf)?;
        Some(self.verify_normalized_candidates(n, draft_tok, draft_dist))
    }

    /// Lossless speculative rejection verification over full-vocab target logits.
    pub fn verify_draft_logits(
        &mut self,
        logits: &[f32],
        draft_tok: u32,
        draft_dist: &[(u32, f32)],
    ) -> Result<(), u32> {
        let k = self.top_k.min(logits.len());
        if k == 0 {
            return Err(0);
        }
        self.cand.clear();
        let mut floor = f32::NEG_INFINITY;
        let mut floor_at = 0;
        for (i, &x) in logits.iter().enumerate() {
            if self.cand.len() < k {
                self.cand.push((x, i as u32));
                if self.cand.len() == 1 || x.total_cmp(&floor) == Ordering::Less {
                    floor = x;
                    floor_at = self.cand.len() - 1;
                }
            } else if x.total_cmp(&floor) == Ordering::Greater {
                self.cand[floor_at] = (x, i as u32);
                floor_at = (0..k)
                    .min_by(|&a, &b| self.cand[a].0.total_cmp(&self.cand[b].0))
                    .unwrap();
                floor = self.cand[floor_at].0;
            }
        }
        self.cand
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let n = self.normalize_sorted_candidates(self.softcap);
        self.verify_normalized_candidates(n, draft_tok, draft_dist)
    }

    fn prepare_gpu_candidates(&mut self, buf: &[u32]) -> Option<usize> {
        if buf.len() < 516 {
            return None;
        }
        let count = buf[0] as usize;
        let gmax = f32::from_bits(buf[1]);
        let z = f32::from_bits(buf[2]);
        let bad = buf[3];
        if bad != 0 || count == 0 || count > 256 || !gmax.is_finite() || !z.is_finite() || z <= 0.0 {
            return None;
        }
        self.cand.clear();
        for i in 0..count {
            let raw = f32::from_bits(buf[4 + 2 * i]);
            let id = buf[4 + 2 * i + 1];
            self.cand.push((raw, id));
        }
        self.cand
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        if self.top_k <= count {
            self.cand.truncate(self.top_k);
            return Some(self.normalize_sorted_candidates(self.softcap));
        }
        // top_k > count: safe when top_p < 1.0 and our candidates already cover top_p * Z.
        if self.top_p < 1.0 {
            let c = self.softcap;
            let t = self.temp;
            for slot in &mut self.cand {
                slot.0 = (if c > 0.0 { c * (slot.0 / c).tanh() } else { slot.0 }) / t;
            }
            let m = gmax / t;
            let mut cum = 0.0f32;
            let mut n = 0usize;
            for (i, slot) in self.cand.iter_mut().enumerate() {
                slot.0 = (slot.0 - m).exp();
                cum += slot.0;
                if cum >= self.top_p * z {
                    n = i + 1;
                    break;
                }
            }
            if n > 0 {
                let total: f32 = self.cand[..n].iter().map(|slot| slot.0).sum();
                if total > 0.0 {
                    let inv = 1.0 / total;
                    for slot in &mut self.cand[..n] {
                        slot.0 *= inv;
                    }
                }
                return Some(n);
            }
        }
        None
    }

    fn normalize_sorted_candidates(&mut self, softcap: f32) -> usize {
        // Softcap, temperature and softmax happen in the candidate slots themselves.
        let c = softcap;
        let t = self.temp;
        for slot in &mut self.cand {
            slot.0 = (if c > 0.0 { c * (slot.0 / c).tanh() } else { slot.0 }) / t;
        }
        let m = self.cand[0].0;
        let mut sum = 0.0f32;
        for slot in &mut self.cand {
            slot.0 = (slot.0 - m).exp();
            sum += slot.0;
        }
        // top-p cut
        let mut cum = 0.0;
        let mut n = self.cand.len();
        for (i, slot) in self.cand.iter().enumerate() {
            cum += slot.0;
            if cum >= self.top_p * sum {
                n = i + 1;
                break;
            }
        }
        let total: f32 = self.cand[..n].iter().map(|slot| slot.0).sum();
        if total > 0.0 {
            let inv = 1.0 / total;
            for slot in &mut self.cand[..n] {
                slot.0 *= inv;
            }
        }
        n
    }

    fn draw_normalized_candidates(&mut self, n: usize) -> u32 {
        let mut r = self.next_f32();
        for slot in &self.cand[..n] {
            r -= slot.0;
            if r <= 0.0 {
                return slot.1;
            }
        }
        self.cand[n - 1].1
    }

    fn verify_normalized_candidates(
        &mut self,
        n: usize,
        draft_tok: u32,
        draft_dist: &[(u32, f32)],
    ) -> Result<(), u32> {
        if draft_dist.is_empty() {
            let picked = self.draw_normalized_candidates(n);
            return if picked == draft_tok { Ok(()) } else { Err(picked) };
        }
        let p_d = self.cand[..n]
            .iter()
            .find(|slot| slot.1 == draft_tok)
            .map_or(0.0, |slot| slot.0);
        let q_d = draft_dist
            .iter()
            .find(|&&(id, _)| id == draft_tok)
            .map_or(0.0, |&(_, q)| q.max(0.0));
        let u = self.next_f32();
        if q_d > 0.0 && u * q_d < p_d {
            return Ok(());
        }
        // Reject: sample bonus token from residual distribution norm(max(0, p_target - q_draft)).
        let mut res_sum = 0.0f32;
        for slot in &mut self.cand[..n] {
            let q = draft_dist
                .iter()
                .find(|&&(id, _)| id == slot.1)
                .map_or(0.0, |&(_, q)| q.max(0.0));
            let r = (slot.0 - q).max(0.0);
            slot.0 = r;
            res_sum += r;
        }
        if res_sum > 0.0 {
            let mut r = self.next_f32() * res_sum;
            for slot in &self.cand[..n] {
                r -= slot.0;
                if r <= 0.0 {
                    return Err(slot.1);
                }
            }
        }
        Err(self.cand[n - 1].1)
    }

    fn sample_sorted_candidates(&mut self, softcap: f32) -> u32 {
        let n = self.normalize_sorted_candidates(softcap);
        self.draw_normalized_candidates(n)
    }
}

#[cfg(test)]
mod tests {
    use super::Sampler;

    #[test]
    fn sample_excluding_skips_banned_token_in_greedy_and_sampled() {
        let logits = [1.0f32, 9.0, 5.0, 2.0];
        let mut greedy = Sampler::new(0.0, 64, 0.95, 0.0, 42);
        assert_eq!(greedy.sample_excluding(&logits, 1), 2);
        assert_eq!(greedy.sample_excluding(&logits, 2), 1);

        let mut sampled = Sampler::new(0.7, 64, 0.95, 0.0, 42);
        for _ in 0..64 {
            assert_ne!(sampled.sample_excluding(&logits, 1), 1);
        }
    }

    #[test]
    fn verify_draft_logits_preserves_target_distribution_and_acceptance() {
        // Target distribution p over 4 tokens: ~[0.50, 0.30, 0.15, 0.05]
        let p = [0.50f32, 0.30, 0.15, 0.05];
        let logits = p.map(f32::ln);
        // Deliberately mismatched draft distribution q (shifted mass + one out-of-support token)
        let q = [(0u32, 0.35f32), (1, 0.45), (2, 0.15), (3, 0.05)];
        let expected_accept: f32 = (0..4).map(|i| p[i].min(q[i].1)).sum(); // 0.35 + 0.30 + 0.15 + 0.05 = 0.85

        let mut sampler = Sampler::new(1.0, 64, 1.0, 0.0, 12345);
        let mut draft_rng = Sampler::new(1.0, 64, 1.0, 0.0, 99999);
        let trials = 200_000usize;
        let mut counts = [0usize; 4];
        let mut accepts = 0usize;

        for _ in 0..trials {
            let mut u = draft_rng.next_f32();
            let mut d = q[3].0;
            for &(id, prob) in &q {
                u -= prob;
                if u <= 0.0 {
                    d = id;
                    break;
                }
            }
            let emitted = match sampler.verify_draft_logits(&logits, d, &q) {
                Ok(()) => {
                    accepts += 1;
                    d
                }
                Err(bonus) => bonus,
            };
            counts[emitted as usize] += 1;
        }

        let obs_accept = accepts as f32 / trials as f32;
        assert!(
            (obs_accept - expected_accept).abs() < 0.005,
            "acceptance rate {obs_accept:.4} != expected {expected_accept:.4}"
        );
        for i in 0..4 {
            let obs = counts[i] as f32 / trials as f32;
            assert!(
                (obs - p[i]).abs() < 0.005,
                "token {i} prob {obs:.4} != target {:.4}",
                p[i]
            );
        }
    }
}
