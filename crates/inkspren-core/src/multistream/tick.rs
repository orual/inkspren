//! Backend-neutral ordered-channel tick planner.
//!
//! This is the CPU half of the Metal multi-stream engine: the channel layout,
//! Option-B active-token ordering, dense output feedback, sparse input silence
//! and shared non-silent KV append order are the same as the GPU step, but no
//! model, GPU or cloud state is involved. A caller asks [`TickState::plan`] for
//! the rows of one tick, runs its backend on them, and publishes the sampled
//! tokens with [`TickState::commit`].

use std::fmt;

/// All channels: three legacy inputs, four outputs, plus privileged `system_input` at ch7.
pub const CHANNELS: usize = 8;
/// Input channels (`user_input`, `agent_msg_input`, `tool_input`, `system_input`).
pub const INPUTS: usize = 4;
/// Output channels (`thinking`, `user_output`, `agent_msg_output`, `tool_calls`).
pub const OUTPUTS: usize = 4;

pub const CH_USER_IN: usize = 0;
pub const CH_AGENT_IN: usize = 1;
pub const CH_TOOL_IN: usize = 2;
pub const CH_THINKING: usize = 3;
pub const CH_USER_OUT: usize = 4;
pub const CH_AGENT_OUT: usize = 5;
pub const CH_TOOL_CALLS: usize = 6;
pub const CH_SYSTEM_IN: usize = 7;

pub const CHANNEL_NAMES: [&str; CHANNELS] = [
    "user_input",
    "agent_msg_input",
    "tool_input",
    "thinking",
    "user_output",
    "agent_msg_output",
    "tool_calls",
    "system_input",
];

pub const MAX_CHANNELS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Input,
    Output,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Channel {
    pub name: String,
    pub direction: Direction,
}

/// Stable full-channel indices are schema positions. Input and output axes
/// independently preserve their relative order in the same schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelLayout {
    channels: Vec<Channel>,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
}

impl ChannelLayout {
    pub fn new(channels: Vec<Channel>) -> std::result::Result<Self, String> {
        if channels.len() > MAX_CHANNELS {
            return Err(format!(
                "channel layout supports at most {MAX_CHANNELS} channels"
            ));
        }
        let mut names = std::collections::BTreeSet::new();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for (i, c) in channels.iter().enumerate() {
            let name = c.name.as_bytes();
            if name.is_empty()
                || name.len() > 32
                || !name[0].is_ascii_alphabetic()
                || !name
                    .iter()
                    .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
            {
                return Err(format!("invalid channel name {:?}", c.name));
            }
            if !names.insert(name) {
                return Err(format!("duplicate channel name {:?}", c.name));
            }
            match c.direction {
                Direction::Input => inputs.push(i),
                Direction::Output => outputs.push(i),
            }
        }
        if inputs.is_empty() || outputs.is_empty() {
            return Err("channel layout needs at least one input and one output".into());
        }
        Ok(Self {
            channels,
            inputs,
            outputs,
        })
    }

    pub fn legacy() -> Self {
        Self::new(
            CHANNEL_NAMES
                .into_iter()
                .enumerate()
                .map(|(i, name)| Channel {
                    name: name.into(),
                    direction: if matches!(i, CH_USER_IN | CH_AGENT_IN | CH_TOOL_IN | CH_SYSTEM_IN) {
                        Direction::Input
                    } else {
                        Direction::Output
                    },
                })
                .collect(),
        )
        .expect("valid legacy multistream layout")
    }

    pub fn from_json(value: &serde_json::Value) -> std::result::Result<Self, String> {
        let rows = value
            .as_array()
            .ok_or("channels must be an ordered array")?;
        if rows.len() > MAX_CHANNELS {
            return Err(format!(
                "channel layout supports at most {MAX_CHANNELS} channels"
            ));
        }
        let mut channels = Vec::with_capacity(rows.len());
        for row in rows {
            let fields = row.as_object().ok_or("channel must be an object")?;
            let direction = match fields.get("direction").and_then(serde_json::Value::as_str) {
                Some("input") => Direction::Input,
                Some("output") => Direction::Output,
                _ => return Err("channel direction must be input or output".into()),
            };
            let name = fields
                .get("name")
                .and_then(serde_json::Value::as_str)
                .ok_or("channel must have a string name")?;
            if fields.len() != 2 {
                return Err("channel must contain only name and direction".into());
            }
            channels.push(Channel {
                name: name.into(),
                direction,
            });
        }
        Self::new(channels)
    }

    pub fn json(&self) -> Vec<serde_json::Value> {
        self.channels
            .iter()
            .map(|c| {
                serde_json::json!({"name":c.name,"direction":match c.direction {
                    Direction::Input => "input", Direction::Output => "output",
                }})
            })
            .collect()
    }

    pub fn channels(&self) -> &[Channel] {
        &self.channels
    }
    pub fn inputs(&self) -> &[usize] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[usize] {
        &self.outputs
    }
}

/// The shared KV cache cannot hold this tick's non-silent tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvFull {
    /// Keys written by earlier ticks.
    pub used: usize,
    /// Non-silent tokens this tick wants to append.
    pub needed: usize,
    /// Capacity the planner was created with.
    pub cap: usize,
}

impl fmt::Display for KvFull {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "shared KV cache full: {} keys + {} new exceeds {} max",
            self.used, self.needed, self.cap
        )
    }
}

impl std::error::Error for KvFull {}

pub type Result<T> = std::result::Result<T, KvFull>;

/// One active token of a tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Row {
    pub token: u32,
    pub channel: usize,
    /// Channel-local position, counting only ticks in which the channel had a row.
    pub position: u32,
    /// Absolute shared append index, for non-silent tokens only.
    pub key: Option<usize>,
}

/// The rows of one tick, in execution order. Attention sees prior shared keys
/// and each row’s own fresh self value; current siblings appear on the next tick.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TickPlan {
    /// Tick the plan was made for; the state only advances on [`TickState::commit`].
    pub tick: u32,
    /// Non-silent inputs first, then one dense row per output channel.
    pub rows: Vec<Row>,
    /// Keys in the shared cache once this tick's rows are appended.
    pub key_count: usize,
    /// Keys written by earlier ticks: the first key of this tick's appended range.
    pub past_keys: usize,
    /// First key inside the attention window, so attentive rows read
    /// `[window_start, past_keys)` plus their own freshly computed K/V.
    pub window_start: usize,
    /// Index of the first output row; `rows[first_output..]` is dense.
    pub first_output: usize,
}

impl TickPlan {
    /// The four output rows, one per output channel, always present and in channel order.
    #[must_use]
    pub fn output_rows(&self) -> &[Row] {
        &self.rows[self.first_output..]
    }
}

/// Tick state of one multistream session: channel positions, the shared key history
/// and last tick's sampled outputs.
#[derive(Debug)]
pub struct TickState {
    silence: u32,
    /// Token IDs that do NOT allocate a shared KV key (always includes `silence`).
    /// Additional sparse IDs (e.g. short-silence `<sh_sil>`) still run as rows so
    /// per-channel conv1d states advance, while skipping KV append.
    sparse_ids: Vec<u32>,
    max_kv: usize,
    window: u32,
    tick: u32,
    /// Tick of every non-silent key, in append order (bounded by `max_kv`).
    keys: Vec<u32>,
    positions: Vec<u32>,
    feedback: Vec<u32>,
    layout: ChannelLayout,
}

impl TickState {
    /// A fresh stream at tick 0 with no keys and silent output feedback.
    ///
    /// # Panics
    ///
    /// Panics when `window` is zero or wider than a `u32` tick count.
    #[must_use]
    pub fn new(silence: u32, max_kv: usize, window: usize) -> Self {
        Self::with_layout(silence, max_kv, window, ChannelLayout::legacy())
    }

    pub fn with_layout(silence: u32, max_kv: usize, window: usize, layout: ChannelLayout) -> Self {
        let window = u32::try_from(window).expect("window must fit u32 ticks");
        assert!(window > 0, "attention window must be non-empty");
        Self {
            silence,
            sparse_ids: vec![silence],
            max_kv,
            window,
            tick: 0,
            keys: Vec::new(),
            positions: vec![0; layout.channels().len()],
            feedback: vec![silence; layout.outputs().len()],
            layout,
        }
    }

    /// Configure the set of KV-sparse token IDs (`silence` is always retained).
    #[must_use]
    pub fn with_sparse_ids(mut self, ids: impl IntoIterator<Item = u32>) -> Self {
        for id in ids {
            if !self.sparse_ids.contains(&id) {
                self.sparse_ids.push(id);
            }
        }
        self
    }

    /// Whether `token` skips shared KV append.
    #[must_use]
    pub fn is_sparse(&self, token: u32) -> bool {
        self.sparse_ids.contains(&token)
    }

    /// Configured KV-sparse token IDs.
    #[must_use]
    pub fn sparse_ids(&self) -> &[u32] {
        &self.sparse_ids
    }

    /// Plan one tick without mutating state. Silence tokens never enter the rows
    /// of input channels and never take a key, but every output channel keeps its
    /// dense row so its position advances.
    ///
    /// # Errors
    ///
    /// Returns [`KvFull`] when this tick's non-silent tokens do not fit the
    /// remaining KV capacity; the state is left untouched.
    pub fn plan(&self, inputs: impl AsRef<[Option<u32>]>) -> Result<TickPlan> {
        let inputs = inputs.as_ref();
        assert_eq!(
            inputs.len(),
            self.layout.inputs().len(),
            "input axis must match layout"
        );
        let pending = |token: u32, channel: usize| Row {
            token,
            channel,
            position: self.positions[channel],
            key: None,
        };
        let mut rows = Vec::with_capacity(self.layout.channels().len());
        for (&channel, &input) in self.layout.inputs().iter().zip(inputs) {
            if let Some(token) = input {
                if token != self.silence {
                    rows.push(pending(token, channel));
                }
            }
        }
        let first_output = rows.len();
        for (&channel, &token) in self.layout.outputs().iter().zip(&self.feedback) {
            rows.push(pending(token, channel));
        }

        let past_keys = self.keys.len();
        let mut key_count = past_keys;
        for row in &mut rows {
            if !self.is_sparse(row.token) {
                row.key = Some(key_count);
                key_count += 1;
            }
        }
        if key_count > self.max_kv {
            return Err(KvFull {
                used: past_keys,
                needed: key_count - past_keys,
                cap: self.max_kv,
            });
        }

        let window_start = self.window_start();
        Ok(TickPlan {
            tick: self.tick,
            rows,
            key_count,
            past_keys,
            window_start,
            first_output,
        })
    }

    /// Publish a planned tick: append its keys, advance the positions of every
    /// channel it touched, and hold `emitted` as next tick's output feedback.
    pub fn commit(&mut self, plan: &TickPlan, emitted: impl AsRef<[u32]>) {
        let emitted = emitted.as_ref();
        assert_eq!(
            emitted.len(),
            self.feedback.len(),
            "output axis must match layout"
        );
        debug_assert_eq!(plan.tick, self.tick, "stale plan");
        debug_assert_eq!(plan.past_keys, self.keys.len(), "stale plan");
        debug_assert!(plan.key_count <= self.max_kv, "commit past KV capacity");
        let new_keys = plan.key_count - plan.past_keys;
        self.keys.extend(std::iter::repeat_n(plan.tick, new_keys));
        for row in &plan.rows {
            self.positions[row.channel] += 1;
        }
        self.feedback.copy_from_slice(emitted);
        self.tick += 1;
    }

    /// Forget all ticks and sampled outputs.
    pub fn reset(&mut self) {
        self.tick = 0;
        self.keys.clear();
        self.positions.fill(0);
        self.feedback.fill(self.silence);
    }

    /// Adopt history held outside the planner, such as keys restored with a
    /// session preamble. `key_ticks` is the append-ordered tick of each key.
    ///
    /// # Panics
    ///
    /// Panics when the restored history does not fit `max_kv`.
    pub fn resume(&mut self, tick: u32, key_ticks: &[u32], positions: impl AsRef<[u32]>) {
        let positions = positions.as_ref();
        assert_eq!(
            positions.len(),
            self.positions.len(),
            "position axis must match layout"
        );
        assert!(
            key_ticks.len() <= self.max_kv,
            "history exceeds KV capacity"
        );
        debug_assert!(key_ticks.windows(2).all(|pair| pair[0] <= pair[1]));
        self.tick = tick;
        self.keys.clear();
        self.keys.extend_from_slice(key_ticks);
        self.positions.copy_from_slice(positions);
        self.feedback.fill(self.silence);
    }

    pub fn layout(&self) -> &ChannelLayout {
        &self.layout
    }

    /// Current tick, equal to the number of committed ticks since `new` or `reset`.
    #[must_use]
    pub fn tick(&self) -> u32 {
        self.tick
    }

    /// Tick of every key appended so far, in append order.
    #[must_use]
    pub fn key_ticks(&self) -> &[u32] {
        &self.keys
    }

    /// First key still inside the window ending at the current tick.
    fn window_start(&self) -> usize {
        let oldest = self.tick.saturating_sub(self.window - 1);
        self.keys.partition_point(|&tick| tick < oldest)
    }
}

/// Backend-neutral sampler for 7-channel Multi-Stream inference (shared by Metal & ROCm/CUDA).
#[derive(Clone, Debug)]
pub struct MsSamplerCfg {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub silence_penalty: f32,
    pub seed: u64,
    rng_state: u64,
    /// Top candidates `(capped value, id, raw value)` and their probabilities, reused per draw.
    cand: Vec<(f32, u32, f32)>,
    probs: Vec<f32>,
}

fn splitmix(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}

impl MsSamplerCfg {
    pub fn new(temp: f32, top_k: usize, top_p: f32, silence_penalty: f32, seed: u64) -> Self {
        Self {
            temp,
            top_k: top_k.max(1),
            top_p: top_p.clamp(0.01, 1.0),
            silence_penalty,
            seed,
            rng_state: seed ^ 0x9E37_79B9_7F4A_7C15,
            cand: Vec::new(),
            probs: Vec::new(),
        }
    }

    /// Sample one token from pre-softcap raw logits (after silence/tool/peer deltas are added).
    /// Returns `(token_id, silence_prob_estimate)`, or `None` for a non-finite logit; this
    /// is the only pass over the row, so it carries the finite check.
    pub fn sample_one(
        &mut self,
        logits: &mut [f32],
        softcap: f32,
        silence_id: u32,
    ) -> Option<(u32, f32)> {
        let sil_idx = silence_id as usize;
        let apply_cap = |x: f32| {
            if softcap > 0.0 {
                softcap * (x / softcap).tanh()
            } else {
                x
            }
        };

        if self.temp <= 0.0 {
            // The cap is monotonic, so only a new raw record among the ordinary ids can
            // raise the choice; the capped value decides between records that saturate alike.
            let mut best_i = 0u32;
            let mut best_raw = f32::NEG_INFINITY;
            let mut best_v = f32::NEG_INFINITY;
            let mut non_sil_raw = f32::NEG_INFINITY;
            let mut non_sil_v = f32::NEG_INFINITY;
            for (i, &raw) in logits.iter().enumerate() {
                if !raw.is_finite() {
                    return None;
                }
                if i == sil_idx {
                    continue;
                }
                if raw > non_sil_raw {
                    non_sil_raw = raw;
                    non_sil_v = apply_cap(raw);
                }
                if raw > best_raw {
                    best_raw = raw;
                    let v = apply_cap(raw);
                    if v > best_v {
                        best_v = v;
                        best_i = i as u32;
                    }
                }
            }
            let sil_v = apply_cap(logits[sil_idx]) - self.silence_penalty;
            if sil_v > best_v || (sil_v == best_v && sil_idx < best_i as usize) {
                best_i = sil_idx as u32;
            }
            let diff = (non_sil_v - sil_v).clamp(-30.0, 30.0);
            let sil_p = 1.0 / (1.0 + diff.exp());
            return Some((best_i, sil_p));
        }

        let k = self.top_k.min(logits.len()).min(128);
        let Self {
            cand,
            probs,
            rng_state,
            temp,
            top_p,
            ..
        } = self;
        cand.clear();
        cand.reserve(k + 1);
        let mut floor = f32::NEG_INFINITY;
        let mut raw_floor = f32::NEG_INFINITY;
        let mut sil_val = f32::NEG_INFINITY;
        for (i, &raw) in logits.iter().enumerate() {
            if !raw.is_finite() {
                return None;
            }
            // Below the floor's raw value the capped value is below the floor too.
            if cand.len() == k && raw <= raw_floor {
                continue;
            }
            let v = apply_cap(raw);
            let v = if i == sil_idx {
                sil_val = v - self.silence_penalty;
                sil_val
            } else {
                v
            };
            if v <= floor && cand.len() == k {
                continue;
            }
            if cand.len() < k {
                cand.push((v, i as u32, raw));
            } else {
                let j = cand.iter().position(|c| c.0 == floor).unwrap();
                cand[j] = (v, i as u32, raw);
            }
            if cand.len() == k {
                let lowest = cand.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
                floor = lowest.0;
                raw_floor = lowest.2;
            }
        }
        cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let t = temp.max(1e-5);
        let m = cand[0].0 / t;
        probs.clear();
        probs.extend(cand.iter().map(|&(v, _, _)| (v / t - m).exp()));
        let sum: f32 = probs.iter().sum();
        for p in probs.iter_mut() {
            *p /= sum;
        }
        let sil_p = cand
            .iter()
            .zip(probs.iter())
            .find(|(c, _)| c.1 == silence_id)
            .map(|(_, &p)| p)
            .unwrap_or_else(|| ((sil_val / t - m).exp() / sum).clamp(0.0, 1.0));

        let mut cum = 0.0f32;
        let mut n = probs.len();
        for (i, &p) in probs.iter().enumerate() {
            cum += p;
            if cum >= *top_p {
                n = i + 1;
                break;
            }
        }
        let tot: f32 = probs[..n].iter().sum();
        let mut r = splitmix(rng_state) * tot;
        for i in 0..n {
            r -= probs[i];
            if r <= 0.0 {
                return Some((cand[i].1, sil_p));
            }
        }
        Some((cand[n - 1].1, sil_p))
    }
}

/// Output of one 7-channel Multi-Stream tick (shared by Metal & ROCm/CUDA WebUI).
#[derive(Clone, Debug)]
pub struct TickOut {
    pub tick: u32,
    pub inputs: [Option<u32>; 3],
    pub emitted: [u32; 4], // [thinking, user_output, agent_msg_output, tool_calls]
    pub sil_probs: [f32; 4],
    pub n_kv: usize,
    pub active_m: usize,
    pub elapsed_ms: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIL: u32 = 4095;

    // The published API fixes these widths: three input slots and four outputs.
    const _: [Option<u32>; 4] = [None; INPUTS];
    const _: [u32; 4] = [0; OUTPUTS];

    fn rows_of(plan: &TickPlan) -> Vec<(u32, usize, u32, Option<usize>)> {
        plan.rows
            .iter()
            .map(|row| (row.token, row.channel, row.position, row.key))
            .collect()
    }

    fn tick(
        state: &mut TickState,
        inputs: [Option<u32>; INPUTS],
        emitted: [u32; OUTPUTS],
    ) -> TickPlan {
        let plan = state.plan(inputs).expect("tick admits");
        state.commit(&plan, emitted);
        plan
    }

    fn state_with_one_key_per_tick(window: usize, ticks: u32) -> TickState {
        let mut state = TickState::new(SIL, 64, window);
        for i in 0..ticks {
            tick(&mut state, [Some(100 + i), None, None, None], [SIL; OUTPUTS]);
        }
        state
    }

    #[test]
    fn channel_layout_matches_names() {
        assert_eq!(CHANNELS, INPUTS + OUTPUTS);
        assert_eq!([CH_USER_IN, CH_AGENT_IN, CH_TOOL_IN], [0, 1, 2]);
        assert_eq!(
            [CH_THINKING, CH_USER_OUT, CH_AGENT_OUT, CH_TOOL_CALLS],
            [3, 4, 5, 6]
        );
        assert_eq!(
            CHANNEL_NAMES,
            [
                "user_input",
                "agent_msg_input",
                "tool_input",
                "thinking",
                "user_output",
                "agent_msg_output",
                "tool_calls",
                "system_input",
            ]
        );
    }

    #[test]
    fn first_tick_puts_non_silent_inputs_before_dense_outputs() {
        let state = TickState::new(SIL, 64, 8);
        let plan = state.plan([Some(10), None, Some(12), None]).expect("tick admits");
        assert_eq!(plan.tick, 0);
        assert_eq!(plan.first_output, 2);
        assert_eq!(plan.past_keys, 0);
        assert_eq!(plan.key_count, 2);
        assert_eq!(plan.window_start, 0);
        assert_eq!(
            rows_of(&plan),
            [
                (10, CH_USER_IN, 0, Some(0)),
                (12, CH_TOOL_IN, 0, Some(1)),
                (SIL, CH_THINKING, 0, None),
                (SIL, CH_USER_OUT, 0, None),
                (SIL, CH_AGENT_OUT, 0, None),
                (SIL, CH_TOOL_CALLS, 0, None),
            ]
        );
        assert_eq!(plan.output_rows(), &plan.rows[2..]);
    }

    #[test]
    fn dense_output_silence_advances_positions_without_keys() {
        let mut state = TickState::new(SIL, 64, 8);
        tick(&mut state, [Some(10), None, None, None], [SIL; OUTPUTS]);

        let plan = state.plan([Some(11), None, None, None]).expect("tick admits");
        assert_eq!(plan.first_output, 1);
        assert_eq!(plan.past_keys, 1);
        assert_eq!(plan.key_count, 2);
        assert_eq!(rows_of(&plan)[0], (11, CH_USER_IN, 1, Some(1)));
        for row in plan.output_rows() {
            assert_eq!(row.token, SIL);
            assert_eq!(
                row.position, 1,
                "output channel {}",
                CHANNEL_NAMES[row.channel]
            );
            assert_eq!(row.key, None, "silent output takes no key");
        }
    }

    #[test]
    fn sparse_input_silence_skips_row_key_and_position() {
        let mut state = TickState::new(SIL, 64, 8);
        let silent = state.plan([Some(SIL), Some(7), None, None]).expect("tick admits");
        assert_eq!(silent.first_output, 1);
        assert_eq!(silent.key_count, 1);
        assert_eq!(rows_of(&silent)[0], (7, CH_AGENT_IN, 0, Some(0)));
        state.commit(&silent, [SIL; OUTPUTS]);

        let plan = state.plan([None, None, Some(9), None]).expect("tick admits");
        assert_eq!(plan.first_output, 1);
        assert_eq!(plan.past_keys, 1);
        assert_eq!(rows_of(&plan)[0], (9, CH_TOOL_IN, 0, Some(1)));
    }

    #[test]
    fn concurrent_inputs_and_feedback_append_in_row_order() {
        let mut state = TickState::new(SIL, 64, 8);
        tick(&mut state, [None; INPUTS], [21, 22, 23, 24]);

        let plan = state
            .plan([Some(2), Some(3), Some(4), Some(5)])
            .expect("tick admits");
        assert_eq!(plan.first_output, INPUTS);
        assert_eq!(plan.past_keys, 0);
        assert_eq!(plan.key_count, CHANNELS);
        assert_eq!(
            rows_of(&plan),
            [
                (2, CH_USER_IN, 0, Some(0)),
                (3, CH_AGENT_IN, 0, Some(1)),
                (4, CH_TOOL_IN, 0, Some(2)),
                (5, CH_SYSTEM_IN, 0, Some(3)),
                (21, CH_THINKING, 1, Some(4)),
                (22, CH_USER_OUT, 1, Some(5)),
                (23, CH_AGENT_OUT, 1, Some(6)),
                (24, CH_TOOL_CALLS, 1, Some(7)),
            ]
        );
        assert!(plan.rows.iter().all(|row| row
            .key
            .is_some_and(|key| key >= plan.window_start && key < plan.key_count)));

        state.commit(&plan, [31, 32, 33, 34]);
        let next = state.plan([None; INPUTS]).expect("tick admits");
        assert_eq!(next.past_keys, CHANNELS);
        assert_eq!(
            rows_of(&next),
            [
                (31, CH_THINKING, 2, Some(8)),
                (32, CH_USER_OUT, 2, Some(9)),
                (33, CH_AGENT_OUT, 2, Some(10)),
                (34, CH_TOOL_CALLS, 2, Some(11)),
            ]
        );
    }

    #[test]
    fn window_start_drops_keys_older_than_the_window() {
        for (window, ticks, expected) in [(3, 5, 3), (1, 3, 3), (8, 5, 0)] {
            let state = state_with_one_key_per_tick(window, ticks);
            let plan = state.plan([None; INPUTS]).expect("tick admits");
            assert_eq!(plan.past_keys, ticks as usize);
            assert_eq!(
                plan.window_start, expected,
                "window {window} at tick {ticks}"
            );
        }
    }

    #[test]
    fn admission_failure_leaves_state_untouched() {
        let mut state = TickState::new(SIL, 5, 4);
        tick(&mut state, [Some(1), Some(2), Some(3), None], [SIL; OUTPUTS]);

        let error = state.plan([Some(4), Some(5), Some(6), None]).unwrap_err();
        assert_eq!(
            error,
            KvFull {
                used: 3,
                needed: 3,
                cap: 5
            }
        );
        assert_eq!(state.tick(), 1);
        assert_eq!(state.key_ticks(), [0, 0, 0]);

        let fits = state
            .plan([Some(7), None, Some(8), None])
            .expect("two keys still fit");
        assert_eq!((fits.past_keys, fits.key_count), (3, 5));
        state.commit(&fits, [SIL; OUTPUTS]);

        let full = state.plan([Some(9), None, None, None]).unwrap_err();
        assert_eq!(
            full,
            KvFull {
                used: 5,
                needed: 1,
                cap: 5
            }
        );
        assert_eq!(state.key_ticks(), [0, 0, 0, 1, 1]);
        assert_eq!(state.tick(), 2);
    }

    #[test]
    fn planning_is_pure() {
        let mut state = TickState::new(SIL, 64, 4);
        tick(&mut state, [Some(1), None, None, None], [11, SIL, SIL, SIL]);

        let first = state.plan([Some(2), None, Some(3), None]).expect("tick admits");
        let second = state.plan([Some(2), None, Some(3), None]).expect("tick admits");
        assert_eq!(first, second);
        assert_eq!(state.tick(), 1);
        assert_eq!(state.key_ticks(), [0]);
    }

    #[test]
    fn reset_returns_to_a_fresh_stream() {
        let mut state = TickState::new(SIL, 64, 4);
        tick(&mut state, [Some(1), Some(2), None, None], [11, 12, 13, 14]);
        tick(&mut state, [None, Some(5), None, None], [SIL; OUTPUTS]);
        state.reset();

        let fresh = TickState::new(SIL, 64, 4);
        assert_eq!(state.tick(), 0);
        assert_eq!(state.key_ticks().len(), 0);
        assert_eq!(
            state.plan([Some(1), Some(2), None, None]).expect("tick admits"),
            fresh.plan([Some(1), Some(2), None, None]).expect("tick admits")
        );
    }

    #[test]
    fn resume_adopts_restored_history() {
        let mut state = TickState::new(SIL, 64, 4);
        state.resume(7, &[5, 5, 6], [1, 0, 2, 3, 3, 3, 3, 0]);

        let plan = state.plan([Some(1), None, Some(2), None]).expect("tick admits");
        assert_eq!(plan.tick, 7);
        assert_eq!(plan.past_keys, 3);
        assert_eq!(plan.key_count, 5);
        assert_eq!(plan.window_start, 0);
        assert_eq!(
            rows_of(&plan),
            [
                (1, CH_USER_IN, 1, Some(3)),
                (2, CH_TOOL_IN, 2, Some(4)),
                (SIL, CH_THINKING, 3, None),
                (SIL, CH_USER_OUT, 3, None),
                (SIL, CH_AGENT_OUT, 3, None),
                (SIL, CH_TOOL_CALLS, 3, None),
            ]
        );
    }

    #[test]
    fn scheduled_ticks_keep_positions_keys_and_window() {
        let xorshift = |seed: &mut u64| -> u32 {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (*seed >> 32) as u32
        };
        let mut seed = 0x5EED_1234_ABCD_0001u64;
        let mut state = TickState::new(SIL, 512, 5);
        let mut activity = [0u32; CHANNELS];
        let mut key_ticks: Vec<u32> = Vec::new();
        let mut feedback = [SIL; OUTPUTS];

        for expected_tick in 0..60u32 {
            let mut inputs = [None; INPUTS];
            for slot in &mut inputs {
                let roll = xorshift(&mut seed);
                *slot = match roll % 4 {
                    0 => None,
                    1 => Some(SIL),
                    _ => Some(1000 + (roll >> 8) % 100),
                };
            }

            let plan = state.plan(inputs).expect("tick admits within capacity");
            let mut expected_rows: Vec<(u32, usize, u32, Option<usize>)> = Vec::new();
            let mut key_count = key_ticks.len();
            for (&channel, input) in state.layout().inputs().iter().zip(&inputs) {
                let Some(token) = *input else { continue };
                if token == SIL {
                    continue;
                }
                expected_rows.push((token, channel, activity[channel], Some(key_count)));
                key_count += 1;
            }
            for (&channel, &token) in state.layout().outputs().iter().zip(&feedback) {
                let key = (token != SIL).then(|| {
                    let key = key_count;
                    key_count += 1;
                    key
                });
                expected_rows.push((token, channel, activity[channel], key));
            }

            assert_eq!(plan.tick, expected_tick);
            assert_eq!(rows_of(&plan), expected_rows);
            assert_eq!(plan.past_keys, key_ticks.len());
            assert_eq!(plan.key_count, key_count);
            assert_eq!(plan.first_output, expected_rows.len() - OUTPUTS);
            assert_eq!(plan.output_rows().len(), OUTPUTS);
            let oldest = expected_tick.saturating_sub(5 - 1);
            let expired = key_ticks
                .iter()
                .filter(|&&key_tick| key_tick < oldest)
                .count();
            assert_eq!(plan.window_start, expired);
            assert!(plan.rows.iter().all(|row| row
                .key
                .is_none_or(|key| key >= plan.window_start && key < plan.key_count)));

            let mut emitted = [SIL; OUTPUTS];
            for (offset, slot) in emitted.iter_mut().enumerate() {
                if xorshift(&mut seed) % 3 != 0 {
                    *slot =
                        2000 + expected_tick * 10 + u32::try_from(offset).expect("small offset");
                }
            }
            key_ticks.extend(std::iter::repeat_n(
                expected_tick,
                key_count - plan.past_keys,
            ));
            for row in &plan.rows {
                activity[row.channel] += 1;
            }
            state.commit(&plan, emitted);
            feedback = emitted;

            assert_eq!(state.tick(), expected_tick + 1);
            assert_eq!(state.key_ticks(), key_ticks.as_slice());
        }
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use serde_json::json;

    fn layout(directions: &[Direction]) -> ChannelLayout {
        ChannelLayout::new(
            directions
                .iter()
                .enumerate()
                .map(|(i, &direction)| Channel {
                    name: format!("c{i}"),
                    direction,
                })
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn alternate_channels_use_only_their_declared_rows_keys_and_feedback() {
        use Direction::{Input as I, Output as O};
        for directions in [&[O, I, O, O][..], &[I, O, I, I, O, I, O, I, I, O][..]] {
            let shape = layout(directions);
            let input_order = shape.inputs().to_vec();
            let output_order = shape.outputs().to_vec();
            let mut clock = TickState::with_layout(99, 64, 8, shape.clone());
            assert_eq!(
                ChannelLayout::from_json(&json!(shape.json())).unwrap(),
                shape
            );
            let inputs = vec![Some(21); input_order.len()];
            let first = clock.plan(&inputs).unwrap();
            assert_eq!(
                first.rows.iter().map(|r| r.channel).collect::<Vec<_>>(),
                [input_order.as_slice(), output_order.as_slice()].concat()
            );
            assert_eq!(first.first_output, input_order.len());
            assert!(first
                .output_rows()
                .iter()
                .all(|r| r.position == 0 && r.key.is_none() && r.token == 99));
            let outputs: Vec<u32> = (0..output_order.len() as u32).map(|i| 41 + i).collect();
            clock.commit(&first, &outputs);
            let second = clock.plan(vec![Some(99); input_order.len()]).unwrap();
            assert_eq!(second.past_keys, input_order.len());
            assert_eq!(second.first_output, 0);
            for (i, row) in second.output_rows().iter().enumerate() {
                assert_eq!(
                    (row.channel, row.position, row.token, row.key),
                    (output_order[i], 1, outputs[i], Some(input_order.len() + i))
                );
            }
            clock.reset();
            assert_eq!(clock.plan(&inputs).unwrap().past_keys, 0);
        }
    }

    #[test]
    fn schema_rejects_ambiguous_or_unbounded_axes() {
        let channel = |name: &str, direction| json!({"name": name, "direction": direction});
        for bad in [
            json!(null),
            json!([channel("x", "input")]),
            json!([channel("x", "input"), channel("x", "output")]),
            json!([channel("bad name", "input"), channel("y", "output")]),
            json!([channel("x", "thinking"), channel("y", "output")]),
            json!((0..=MAX_CHANNELS)
                .map(|i| channel(&format!("c{i}"), if i == 0 { "input" } else { "output" }))
                .collect::<Vec<_>>()),
        ] {
            assert!(ChannelLayout::from_json(&bad).is_err());
        }
    }
}
