//! Backend-neutral host parser for IMSA0001 `.imsa` multistream adapter archives.
//!
//! Mirrors the upstream reader (`multistream.rs` at 4be5bed6, lines 485-817): the file is
//! an `IMSA0001` magic, a little-endian `u32` JSON header length, a JSON header with the
//! scalar framing fields and a tensor directory, then one flat binary payload. Header
//! tensor offsets address the payload only, never the file, so the payload uploads to any
//! device backend unchanged and `Tensor::offset` doubles as the device-side offset.
//!
//! Everything the format itself can check is validated here: in-payload ranges, natural
//! alignment, shape/byte agreement, duplicate names, LoRA pairing with 1 or 3 passes,
//! channel/output embedding and output-head shapes, and the optional silence/tool/peer
//! delta adapters. Matching descriptors against the live base model (engine dims, layer
//! counts, `in_dim`/`out_dim` versus the bound weights) belongs to the caller.

use super::tick::ChannelLayout;
use serde_json::Value;
use smol_str::SmolStr;
use std::collections::BTreeMap;

/// Channels in one multistream tick: three inputs plus four outputs.
pub use super::tick::CHANNELS;
/// Output channels (thinking, user, agent, tool calls); output-head slots `0..4`.
pub use super::tick::OUTPUTS;
/// LoRA pass multiplicity of the looped core; a pair is single-pass or all-pass.
pub const LORA_PASSES: usize = 3;
/// Largest output-head bottleneck rank the consuming kernels accept (`k_ms_out_prep`).
pub const MAX_HEAD_RANK: usize = 128;

const MAGIC: &[u8; 8] = b"IMSA0001";
const HEADER_PREFIX: usize = 12;

/// Element types the format defines; anything else is rejected at parse time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
}

impl Dtype {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "f32" => Some(Dtype::F32),
            "f16" => Some(Dtype::F16),
            _ => None,
        }
    }

    /// Bytes per element.
    pub const fn item_size(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::F16 => 2,
        }
    }
}

/// One tensor directory entry. `offset` is a byte offset into `Adapter::payload`, already
/// aligned to `dtype` and range-checked at parse time.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub offset: u32,
    pub nbytes: usize,
    pub dtype: Dtype,
}

/// Pass-specific LoRA descriptor, mirroring upstream `LoraPair::pass_offsets`: `a_off` and
/// `b_off` are advanced to the requested pass (`a + pass*rank*in_dim*2`,
/// `b + pass*out_dim*rank*2`); a single-pass pair folds every pass to pass 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoraPass {
    pub a_off: u32,
    pub b_off: u32,
    pub rank: u32,
    pub in_dim: u32,
    pub out_dim: u32,
}

#[derive(Clone, Copy, Default)]
struct LoraPair {
    a_off: u32,
    b_off: u32,
    num_passes: u32,
    rank: u32,
    in_dim: u32,
    out_dim: u32,
}

/// A parsed, validated `.imsa` adapter.
pub struct Adapter {
    /// Binary payload; every `Tensor::offset` indexes this buffer, never the file.
    pub payload: bytes::Bytes,
    pub layout: ChannelLayout,
    pub preamble: String,
    pub native_framing: bool,
    pub silence_id: u32,
    pub tool_id: u32,
    pub peer_id: u32,
    pub eom_id: u32,
    pub lora_alpha: f32,
    /// Header rank hint; per-pair ranks live in the `lora()` descriptors.
    pub lora_rank: u32,
    /// Bottleneck rank of `output_channel_head`, 0 when the head is absent.
    pub out_head_rank: u32,
    /// Header flag or a present `tool_adapter.unembed_delta`, as upstream computes it.
    pub has_tool_adapter: bool,
    /// Header flag or a present `peer_adapter.unembed_delta`, as upstream computes it.
    pub has_peer_adapter: bool,
    tensors: BTreeMap<SmolStr, Tensor>,
    loras: BTreeMap<SmolStr, LoraPair>,
}

impl std::fmt::Debug for Adapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Adapter")
            .field("payload", &self.payload.len())
            .field("tensors", &self.tensors.len())
            .field("loras", &self.loras.len())
            .field("preamble", &self.preamble)
            .field("native_framing", &self.native_framing)
            .field("silence_id", &self.silence_id)
            .field("tool_id", &self.tool_id)
            .field("peer_id", &self.peer_id)
            .field("eom_id", &self.eom_id)
            .field("lora_alpha", &self.lora_alpha)
            .field("lora_rank", &self.lora_rank)
            .field("out_head_rank", &self.out_head_rank)
            .field("has_tool_adapter", &self.has_tool_adapter)
            .field("has_peer_adapter", &self.has_peer_adapter)
            .finish()
    }
}

/// Parse an in-memory `.imsa` archive; identical to `Adapter::parse`, spelled for
/// `multistream_imsa::parse(raw)` call sites.
pub fn parse(raw: Vec<u8>) -> Result<Adapter, String> {
    Adapter::parse(raw)
}

impl Adapter {
    pub fn parse(raw: Vec<u8>) -> Result<Adapter, String> {
        if raw.len() < HEADER_PREFIX {
            return Err("imsa: file shorter than the 12-byte magic+length prefix".into());
        }
        if &raw[0..8] != MAGIC {
            return Err("imsa: bad magic (expected IMSA0001)".into());
        }
        let hlen = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let data_start = HEADER_PREFIX + hlen;
        if data_start > raw.len() {
            return Err(format!(
                "imsa: header length {hlen} runs past the {}-byte file",
                raw.len()
            ));
        }
        let hdr: Value = serde_json::from_slice(&raw[HEADER_PREFIX..data_start])
            .map_err(|e| format!("imsa: header is not valid JSON: {e}"))?;
        if !hdr.is_object() {
            return Err("imsa: header must be a JSON object".into());
        }

        let payload = bytes::Bytes::from(raw).slice(data_start..);
        // Offsets and the pass arithmetic over them are u32; keep the payload addressable.
        if payload.len() > u32::MAX as usize {
            return Err(format!(
                "imsa: payload of {} bytes exceeds the u32 offset space",
                payload.len()
            ));
        }

        let silence_id = opt_u32(&hdr, "silence_token_id", 200_007)?;
        let tool_id = opt_u32(&hdr, "tool_token_id", 200_049)?;
        let peer_id = opt_u32(&hdr, "peer_token_id", 200_009)?;
        let eom_id = opt_u32(&hdr, "end_message_token_id", 200_010)?;
        let lora_rank = opt_u32(&hdr, "lora_rank", 32)?;
        let lora_alpha = opt_f32(&hdr, "lora_alpha", 64.0)?;
        let has_tool_adapter = opt_bool(&hdr, "has_tool_adapter", false)?;
        let has_peer_adapter = opt_bool(&hdr, "has_peer_adapter", false)?;
        let native_framing = opt_bool(&hdr, "native_framing", false)?;
        let preamble = opt_str(&hdr, "preamble", "")?;
        let layout = match hdr.get("channels") {
            None => ChannelLayout::legacy(),
            Some(channels) => {
                ChannelLayout::from_json(channels).map_err(|e| format!("imsa: {e}"))?
            }
        };

        let tensors = tensor_map(&hdr, &payload)?;
        let loras = lora_pairs(&tensors)?;
        let mut dims: Vec<(String, usize)> = Vec::new();
        let out_head_rank = check_output_head(&tensors, &mut dims, layout.outputs().len())?;
        check_channel_embeddings(&tensors, &mut dims, layout.channels().len())?;
        check_deltas(&tensors, &mut dims)?;
        check_structural(&tensors)?;
        check_model_dims(&dims)?;

        Ok(Adapter {
            has_tool_adapter: has_tool_adapter
                || tensors.contains_key("tool_adapter.unembed_delta"),
            has_peer_adapter: has_peer_adapter
                || tensors.contains_key("peer_adapter.unembed_delta"),
            payload,
            layout,
            preamble,
            native_framing,
            silence_id,
            tool_id,
            peer_id,
            eom_id,
            lora_alpha,
            lora_rank,
            out_head_rank,
            tensors,
            loras,
        })
    }

    /// Directory entry for one tensor, or `None` when the archive has no such tensor.
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    /// Every tensor directory entry, ordered by name; a base binding can walk this for
    /// coverage of structural patches and unknown (future) entries.
    pub fn iter_tensors(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.tensors.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Pass-specific LoRA descriptor for `"{prefix}.lora_a"`/`"{prefix}.lora_b"`, or `None`
    /// when the pair is absent or `pass` is past a multi-pass pair's pass count.
    pub fn lora(&self, prefix: &str, pass: usize) -> Option<LoraPass> {
        let p = self.loras.get(prefix)?;
        let pass = if p.num_passes > 1 {
            if pass >= p.num_passes as usize {
                return None;
            }
            pass as u32
        } else {
            0
        };
        Some(LoraPass {
            // Parse-time range validation keeps this u32 arithmetic in bounds.
            a_off: p.a_off + pass * p.rank * p.in_dim * 2,
            b_off: p.b_off + pass * p.out_dim * p.rank * 2,
            rank: p.rank,
            in_dim: p.in_dim,
            out_dim: p.out_dim,
        })
    }

    /// LoRA pair prefixes present in the archive, ordered by name.
    pub fn lora_prefixes(&self) -> impl Iterator<Item = &str> {
        self.loras.keys().map(|k| k.as_str())
    }
}

// ----------------------------------------------------------------------------- header scalars

fn opt_u32(hdr: &Value, key: &str, default: u32) -> Result<u32, String> {
    match hdr.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .filter(|&u| u <= u32::MAX as u64)
            .map(|u| u as u32)
            .ok_or_else(|| format!("imsa: header field {key} must be an unsigned 32-bit integer")),
    }
}

fn opt_f32(hdr: &Value, key: &str, default: f32) -> Result<f32, String> {
    match hdr.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| format!("imsa: header field {key} must be a number"))?;
            let f = f as f32;
            if f.is_finite() {
                Ok(f)
            } else {
                Err(format!("imsa: header field {key} must be finite as f32"))
            }
        }
    }
}

fn opt_bool(hdr: &Value, key: &str, default: bool) -> Result<bool, String> {
    match hdr.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("imsa: header field {key} must be a boolean")),
    }
}

fn opt_str(hdr: &Value, key: &str, default: &str) -> Result<String, String> {
    match hdr.get(key) {
        None | Some(Value::Null) => Ok(default.to_string()),
        Some(v) => v
            .as_str()
            .map(|s| s.to_string())
            .ok_or_else(|| format!("imsa: header field {key} must be a string")),
    }
}

// ----------------------------------------------------------------------------- tensor directory

fn tensor_map(hdr: &Value, payload: &[u8]) -> Result<BTreeMap<SmolStr, Tensor>, String> {
    let entries = match hdr.get("tensors") {
        None | Some(Value::Null) => return Ok(BTreeMap::new()),
        Some(v) => v
            .as_array()
            .ok_or("imsa: header field tensors must be an array")?,
    };
    let mut map = BTreeMap::new();
    for item in entries {
        let obj = item
            .as_object()
            .ok_or("imsa: every tensors[] entry must be an object")?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or("imsa: tensor entry is missing a string name")?;
        if name.is_empty() {
            return Err("imsa: tensor with empty name".into());
        }
        let dtype_s = obj
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("tensor {name}: dtype must be a string"))?;
        let dtype = Dtype::parse(dtype_s)
            .ok_or_else(|| format!("tensor {name}: unknown dtype '{dtype_s}'"))?;
        let shape: Vec<usize> = match obj.get("shape") {
            Some(Value::Array(a)) => {
                let mut shape = Vec::with_capacity(a.len());
                for d in a {
                    let d = d
                        .as_u64()
                        .and_then(|d| usize::try_from(d).ok())
                        .ok_or_else(|| format!("tensor {name}: shape must be unsigned integers"))?;
                    shape.push(d);
                }
                shape
            }
            _ => return Err(format!("tensor {name}: shape must be an array")),
        };
        let offset = obj
            .get("offset")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("tensor {name}: offset must be an unsigned integer"))?;
        let offset = u32::try_from(offset)
            .map_err(|_| format!("tensor {name}: offset {offset} exceeds u32"))?;
        let nbytes = obj
            .get("nbytes")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("tensor {name}: nbytes must be an unsigned integer"))?;
        let nbytes = usize::try_from(nbytes)
            .map_err(|_| format!("tensor {name}: nbytes {nbytes} does not fit usize"))?;

        let numel = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| format!("tensor {name}: shape {shape:?} overflows"))?;
        let expect = numel
            .checked_mul(dtype.item_size())
            .ok_or_else(|| format!("tensor {name}: shape {shape:?} overflows"))?;
        if nbytes != expect {
            return Err(format!(
                "tensor {name}: {nbytes} bytes for shape {shape:?} ({dtype:?}), expected {expect}"
            ));
        }
        if nbytes == 0 {
            return Err(format!("tensor {name}: empty tensor"));
        }
        if !(offset as usize).is_multiple_of(dtype.item_size()) {
            return Err(format!(
                "tensor {name}: offset {offset} is not {}-byte aligned",
                dtype.item_size()
            ));
        }
        let end = offset as usize + nbytes;
        if end > payload.len() {
            return Err(format!(
                "tensor {name}: [{offset}, {end}) leaves the {}-byte payload",
                payload.len()
            ));
        }
        if map
            .insert(
                name.into(),
                Tensor {
                    shape,
                    offset,
                    nbytes,
                    dtype,
                },
            )
            .is_some()
        {
            return Err(format!("imsa: duplicate tensor name '{name}'"));
        }
    }
    Ok(map)
}

// ----------------------------------------------------------------------------- LoRA pairs

fn lora_pairs(tensors: &BTreeMap<SmolStr, Tensor>) -> Result<BTreeMap<SmolStr, LoraPair>, String> {
    let mut a_sides: BTreeMap<&str, &Tensor> = BTreeMap::new();
    let mut b_sides: BTreeMap<&str, &Tensor> = BTreeMap::new();
    for (name, t) in tensors {
        if let Some(p) = name.strip_suffix(".lora_a") {
            a_sides.insert(p, t);
        }
        if let Some(p) = name.strip_suffix(".lora_b") {
            b_sides.insert(p, t);
        }
    }
    let mut loras = BTreeMap::new();
    for (prefix, a) in &a_sides {
        let a: &Tensor = a;
        let b = match b_sides.get(prefix) {
            Some(b) => *b,
            None => {
                return Err(format!("imsa: {prefix}.lora_a is missing its .lora_b half"));
            }
        };
        for (side, t) in [("lora_a", a), ("lora_b", b)] {
            if t.dtype != Dtype::F16 {
                return Err(format!("{prefix}.{side} must be f16"));
            }
            if t.shape.len() != 3 {
                return Err(format!(
                    "{prefix}.{side} must be 3-D [passes, dim, dim], got shape {:?}",
                    t.shape
                ));
            }
        }
        let num_passes = a.shape[0];
        let rank = a.shape[1];
        let in_dim = a.shape[2];
        let out_dim = b.shape[1];
        if b.shape[2] != rank {
            return Err(format!(
                "{prefix}: lora_a rank {rank} disagrees with lora_b rank {}",
                b.shape[2]
            ));
        }
        if b.shape[0] != num_passes {
            return Err(format!(
                "{prefix}: lora_a has {num_passes} passes, lora_b has {}",
                b.shape[0]
            ));
        }
        if num_passes != 1 && num_passes != LORA_PASSES {
            return Err(format!(
                "{prefix}.lora_a has {num_passes} passes; only 1 or {LORA_PASSES} are valid"
            ));
        }
        loras.insert(
            (*prefix).into(),
            LoraPair {
                a_off: a.offset,
                b_off: b.offset,
                num_passes: num_passes as u32,
                rank: rank as u32,
                in_dim: in_dim as u32,
                out_dim: out_dim as u32,
            },
        );
    }
    for prefix in b_sides.keys() {
        if !a_sides.contains_key(prefix) {
            return Err(format!("imsa: {prefix}.lora_b is missing its .lora_a half"));
        }
    }
    Ok(loras)
}

// ----------------------------------------------------------------------------- named tensors

/// Both embeddings have the full declared channel axis, indexed by the schema position.
fn check_channel_embeddings(
    tensors: &BTreeMap<SmolStr, Tensor>,
    dims: &mut Vec<(String, usize)>,
    channels: usize,
) -> Result<(), String> {
    for name in [
        "channel_embedding.weight",
        "output_channel_embedding.weight",
    ] {
        if let Some(t) = tensors.get(name) {
            let dim = embedding_dim(t, name, channels)?;
            dims.push((name.to_string(), dim));
        }
    }
    Ok(())
}

fn embedding_dim(t: &Tensor, name: &str, channels: usize) -> Result<usize, String> {
    if t.dtype != Dtype::F32 {
        return Err(format!("tensor {name} must be f32, got {:?}", t.dtype));
    }
    if t.shape.len() != 2 || t.shape[0] != channels {
        return Err(format!(
            "tensor {name}: expected shape [{channels}, dim], got {:?}",
            t.shape
        ));
    }
    Ok(t.shape[1])
}

/// The gated output head is indexed by the packed output ordinal, not the full channel id.
fn check_output_head(
    tensors: &BTreeMap<SmolStr, Tensor>,
    dims: &mut Vec<(String, usize)>,
    outputs: usize,
) -> Result<u32, String> {
    let w1 = tensors.get("output_channel_head.w1");
    let b1 = tensors.get("output_channel_head.b1");
    let w2 = tensors.get("output_channel_head.w2");
    let (w1, b1, w2) = match (w1, b1, w2) {
        (None, None, None) => return Ok(0),
        (Some(w1), Some(b1), Some(w2)) => (w1, b1, w2),
        _ => return Err("imsa: output_channel_head requires w1, b1 and w2 together".into()),
    };
    for (name, t) in [
        ("output_channel_head.w1", w1),
        ("output_channel_head.b1", b1),
        ("output_channel_head.w2", w2),
    ] {
        if t.dtype != Dtype::F32 {
            return Err(format!("tensor {name} must be f32, got {:?}", t.dtype));
        }
    }
    if w1.shape.len() != 3 || w1.shape[0] != outputs {
        return Err(format!(
            "tensor output_channel_head.w1: expected shape [{outputs}, rank, dim], got {:?}",
            w1.shape
        ));
    }
    let rank = w1.shape[1];
    if rank == 0 || rank > MAX_HEAD_RANK {
        return Err(format!(
            "tensor output_channel_head.w1: rank {rank} outside 1..={MAX_HEAD_RANK}"
        ));
    }
    if b1.shape.len() != 2 || b1.shape[0] != outputs || b1.shape[1] != rank {
        return Err(format!(
            "tensor output_channel_head.b1: expected shape [{outputs}, {rank}], got {:?}",
            b1.shape
        ));
    }
    if w2.shape.len() != 3
        || w2.shape[0] != outputs
        || w2.shape[2] != rank
        || w2.shape[1] != w1.shape[2]
    {
        return Err(format!(
            "tensor output_channel_head.w2: expected shape [{outputs}, {}, {rank}], got {:?}",
            w1.shape[2], w2.shape
        ));
    }
    dims.push(("output_channel_head.w1".to_string(), w1.shape[2]));
    dims.push(("output_channel_head.w2".to_string(), w2.shape[1]));
    Ok(rank as u32)
}

/// Optional `silence_adapter` / `tool_adapter` / `peer_adapter` blocks: an `embed_delta`
/// of one model dim, a vocab-sized `unembed_delta` (equal across blocks), and a singleton
/// `unembed_bias`.
fn check_deltas(
    tensors: &BTreeMap<SmolStr, Tensor>,
    dims: &mut Vec<(String, usize)>,
) -> Result<(), String> {
    let mut unembed_len: Option<usize> = None;
    for kind in ["silence_adapter", "tool_adapter", "peer_adapter"] {
        for part in ["embed_delta", "unembed_delta", "unembed_bias"] {
            let name = format!("{kind}.{part}");
            let Some(t) = tensors.get(name.as_str()) else {
                continue;
            };
            if t.dtype != Dtype::F32 {
                return Err(format!("tensor {name} must be f32, got {:?}", t.dtype));
            }
            match part {
                "embed_delta" => {
                    if t.shape.len() != 1 {
                        return Err(format!(
                            "tensor {name}: expected a 1-D [dim] shape, got {:?}",
                            t.shape
                        ));
                    }
                    dims.push((name, t.shape[0]));
                }
                "unembed_delta" => {
                    if t.shape.len() != 1 {
                        return Err(format!(
                            "tensor {name}: expected a 1-D [vocab] shape, got {:?}",
                            t.shape
                        ));
                    }
                    if let Some(len) = unembed_len {
                        if len != t.shape[0] {
                            return Err(format!(
                                "tensor {name}: unembed_delta length {} disagrees with earlier {len}",
                                t.shape[0]
                            ));
                        }
                    }
                    unembed_len = Some(t.shape[0]);
                }
                _ => {
                    let numel: usize = t.shape.iter().product();
                    if numel != 1 {
                        return Err(format!(
                            "tensor {name}: must hold exactly one f32, shape {:?}",
                            t.shape
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Structural fp32 tensors the reader patches into the base parameter buffer: short-conv
/// weights `layers.{i}.{k,v,attn,mlp}_sconv.weight` of shape `[dim, 4]`, the attention
/// residual queries, and the looped-core cross-pass queries.
fn check_structural(tensors: &BTreeMap<SmolStr, Tensor>) -> Result<(), String> {
    for (name, t) in tensors {
        if name.ends_with(".lora_a") || name.ends_with(".lora_b") {
            continue;
        }
        let sconv = is_sconv(name);
        let query = name.starts_with("attn_res_mlp_queries.")
            || name.starts_with("attn_res_attn_queries.")
            || name == "attn_res_output_query"
            || name == "middle_cycle_cross_pass_queries"
            || name == "middle_cycle_cross_pass_kv_queries";
        if !sconv && !query {
            continue;
        }
        if t.dtype != Dtype::F32 {
            return Err(format!("tensor {name} must be f32, got {:?}", t.dtype));
        }
        if sconv && (t.shape.len() != 2 || t.shape[1] != 4) {
            return Err(format!(
                "tensor {name}: short-conv weights must be [dim, 4], got {:?}",
                t.shape
            ));
        }
    }
    Ok(())
}

/// Short-conv structural weights: `layers.{i}.{k,v,attn,mlp}_sconv.weight`.
fn is_sconv(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("layers.") else {
        return false;
    };
    let Some((_, tail)) = rest.split_once('.') else {
        return false;
    };
    matches!(
        tail,
        "k_sconv.weight" | "v_sconv.weight" | "attn_sconv.weight" | "mlp_sconv.weight"
    )
}

fn check_model_dims(dims: &[(String, usize)]) -> Result<(), String> {
    let Some((first, d)) = dims.first() else {
        return Ok(());
    };
    if let Some((other, _)) = dims.iter().find(|(_, x)| *x != *d) {
        return Err(format!(
            "imsa: model dim disagrees: {first} says {d}, {other} disagrees"
        ));
    }
    Ok(())
}

// ----------------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Map, Value};

    #[test]
    fn explicit_channel_axes_are_independent_of_loop_passes() {
        use crate::multistream::tick::{Channel, Direction};
        for (channels, outputs) in [(4, 3), (10, 4)] {
            let layout = ChannelLayout::new(
                (0..channels)
                    .map(|i| Channel {
                        name: format!("c{i}"),
                        direction: if i < outputs {
                            Direction::Output
                        } else {
                            Direction::Input
                        },
                    })
                    .collect(),
            )
            .unwrap();
            let mut b = Builder::new();
            b.field("channels", json!(layout.json()))
                .tensor(
                    "channel_embedding.weight",
                    "f32",
                    &[channels, 8],
                    fill(channels * 8 * 4),
                )
                .tensor(
                    "output_channel_embedding.weight",
                    "f32",
                    &[channels, 8],
                    fill(channels * 8 * 4),
                )
                .tensor(
                    "output_channel_head.w1",
                    "f32",
                    &[outputs, 2, 8],
                    fill(outputs * 2 * 8 * 4),
                )
                .tensor(
                    "output_channel_head.b1",
                    "f32",
                    &[outputs, 2],
                    fill(outputs * 2 * 4),
                )
                .tensor(
                    "output_channel_head.w2",
                    "f32",
                    &[outputs, 8, 2],
                    fill(outputs * 8 * 2 * 4),
                )
                .tensor("p.lora_a", "f16", &[3, 2, 8], fill(3 * 2 * 8 * 2))
                .tensor("p.lora_b", "f16", &[3, 8, 2], fill(3 * 8 * 2 * 2));
            let a = Adapter::parse(b.build()).unwrap();
            assert_eq!(a.layout, layout);
            assert_eq!(a.out_head_rank, 2);
            assert!(a.lora("p", 2).is_some() && a.lora("p", 3).is_none());
            let mut bad = Builder::new();
            bad.field("channels", json!(layout.json())).tensor(
                "output_channel_embedding.weight",
                "f32",
                &[outputs, 8],
                fill(outputs * 8 * 4),
            );
            assert!(Adapter::parse(bad.build()).is_err());
            let mut implicit = Builder::new();
            implicit.tensor(
                "channel_embedding.weight",
                "f32",
                &[channels, 8],
                fill(channels * 8 * 4),
            );
            assert!(Adapter::parse(implicit.build()).is_err());
        }
        assert_eq!(
            Adapter::parse(file("{}", &[])).unwrap().layout,
            ChannelLayout::legacy()
        );
    }

    /// Deterministic filler bytes.
    fn fill(n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(7))
            .collect()
    }

    /// Raw archive from a serialized header and payload bytes.
    fn file(header: &str, payload: &[u8]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(HEADER_PREFIX + header.len() + payload.len());
        raw.extend_from_slice(MAGIC);
        raw.extend_from_slice(&(header.len() as u32).to_le_bytes());
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(payload);
        raw
    }

    /// Archive builder: appends tensors left-to-right and emits their directory entries.
    struct Builder {
        hdr: Map<String, Value>,
        payload: Vec<u8>,
        tensors: Vec<Value>,
    }

    impl Builder {
        fn new() -> Self {
            Builder {
                hdr: Map::new(),
                payload: Vec::new(),
                tensors: Vec::new(),
            }
        }

        /// Override a header scalar field.
        fn field(&mut self, key: &str, value: Value) -> &mut Self {
            self.hdr.insert(key.into(), value);
            self
        }

        /// Append a tensor with payload bytes sized to its shape.
        fn tensor(
            &mut self,
            name: &str,
            dtype: &str,
            shape: &[usize],
            bytes: Vec<u8>,
        ) -> &mut Self {
            let offset = self.payload.len();
            self.payload.extend_from_slice(&bytes);
            self.directory(name, dtype, shape, offset, bytes.len());
            self
        }

        /// Register a directory entry without touching the payload (negative tests).
        fn directory(
            &mut self,
            name: &str,
            dtype: &str,
            shape: &[usize],
            offset: usize,
            nbytes: usize,
        ) {
            self.tensors.push(json!({
                "name": name,
                "dtype": dtype,
                "shape": shape,
                "offset": offset,
                "nbytes": nbytes,
            }));
        }

        fn build(&mut self) -> Vec<u8> {
            let mut hdr = std::mem::take(&mut self.hdr);
            let payload = std::mem::take(&mut self.payload);
            let tensors = std::mem::take(&mut self.tensors);
            hdr.insert("tensors".into(), Value::Array(tensors));
            file(&serde_json::to_string(&hdr).unwrap(), &payload)
        }
    }

    /// A realistic archive: embeddings, head, 1-pass and 3-pass LoRA, deltas, structural.
    fn full_adapter() -> Vec<u8> {
        Builder::new()
            .field("silence_token_id", json!(111))
            .field("tool_token_id", json!(222))
            .field("peer_token_id", json!(333))
            .field("end_message_token_id", json!(444))
            .field("lora_rank", json!(8))
            .field("lora_alpha", json!(16.5))
            .field("native_framing", json!(true))
            .field("preamble", json!("h\u{e9}\"llo\n"))
            .tensor(
                "channel_embedding.weight",
                "f32",
                &[CHANNELS, 64],
                fill(CHANNELS * 64 * 4),
            )
            .tensor(
                "output_channel_embedding.weight",
                "f32",
                &[CHANNELS, 64],
                fill(CHANNELS * 64 * 4),
            )
            .tensor("layers.0.wq.lora_a", "f16", &[1, 8, 64], fill(8 * 64 * 2))
            .tensor("layers.0.wq.lora_b", "f16", &[1, 48, 8], fill(48 * 8 * 2))
            .tensor(
                "layers.6.ctrl_q.down.lora_a",
                "f16",
                &[LORA_PASSES, 4, 64],
                fill(LORA_PASSES * 4 * 64 * 2),
            )
            .tensor(
                "layers.6.ctrl_q.down.lora_b",
                "f16",
                &[LORA_PASSES, 32, 4],
                fill(LORA_PASSES * 32 * 4 * 2),
            )
            .tensor(
                "output_channel_head.w1",
                "f32",
                &[OUTPUTS, 16, 64],
                fill(OUTPUTS * 16 * 64 * 4),
            )
            .tensor(
                "output_channel_head.b1",
                "f32",
                &[OUTPUTS, 16],
                fill(OUTPUTS * 16 * 4),
            )
            .tensor(
                "output_channel_head.w2",
                "f32",
                &[OUTPUTS, 64, 16],
                fill(OUTPUTS * 64 * 16 * 4),
            )
            .tensor("silence_adapter.embed_delta", "f32", &[64], fill(64 * 4))
            .tensor(
                "silence_adapter.unembed_delta",
                "f32",
                &[100],
                fill(100 * 4),
            )
            .tensor("silence_adapter.unembed_bias", "f32", &[1], fill(4))
            .tensor("tool_adapter.unembed_delta", "f32", &[100], fill(100 * 4))
            .tensor("layers.0.k_sconv.weight", "f32", &[64, 4], fill(64 * 4 * 4))
            .tensor("attn_res_output_query", "f32", &[64], fill(64 * 4))
            .tensor(
                "middle_cycle_cross_pass_queries",
                "f32",
                &[24, 64],
                fill(24 * 64 * 4),
            )
            .build()
    }

    fn err(raw: Vec<u8>, needle: &str) {
        let msg = parse(raw).expect_err("parse should fail");
        assert!(
            msg.contains(needle),
            "error {msg:?} should mention {needle:?}"
        );
    }

    #[test]
    fn round_trips_a_full_adapter() {
        let a = parse(full_adapter()).unwrap();
        assert_eq!(a.silence_id, 111);
        assert_eq!(a.tool_id, 222);
        assert_eq!(a.peer_id, 333);
        assert_eq!(a.eom_id, 444);
        assert_eq!(a.lora_rank, 8);
        assert_eq!(a.lora_alpha, 16.5);
        assert!(a.native_framing);
        assert_eq!(a.preamble, "h\u{e9}\"llo\n");
        assert_eq!(a.out_head_rank, 16);
        assert!(a.has_tool_adapter); // via tool unembed_delta, no header flag
        assert!(!a.has_peer_adapter);

        let ce = a.tensor("channel_embedding.weight").unwrap();
        assert_eq!(ce.shape, vec![CHANNELS, 64]);
        assert_eq!(ce.offset, 0);
        assert_eq!(ce.nbytes, CHANNELS * 64 * 4);
        assert_eq!(ce.dtype, Dtype::F32);

        // Offset 0 addresses the payload, not the file: the first tensor's bytes are
        // the payload's first bytes even though the file starts with magic + header.
        assert_eq!(&a.payload[..8], &fill(8)[..]);

        let expected = [
            "attn_res_output_query",
            "channel_embedding.weight",
            "layers.0.k_sconv.weight",
            "layers.0.wq.lora_a",
            "layers.0.wq.lora_b",
            "layers.6.ctrl_q.down.lora_a",
            "layers.6.ctrl_q.down.lora_b",
            "middle_cycle_cross_pass_queries",
            "output_channel_embedding.weight",
            "output_channel_head.b1",
            "output_channel_head.w1",
            "output_channel_head.w2",
            "silence_adapter.embed_delta",
            "silence_adapter.unembed_bias",
            "silence_adapter.unembed_delta",
            "tool_adapter.unembed_delta",
        ];
        let names: Vec<&str> = a.iter_tensors().map(|(n, _)| n).collect();
        assert_eq!(names, expected);
        let prefixes: Vec<&str> = a.lora_prefixes().collect();
        assert_eq!(prefixes, ["layers.0.wq", "layers.6.ctrl_q.down"]);
        assert!(a.tensor("nope").is_none());
    }

    #[test]
    fn lora_pass_offsets_match_upstream_formula() {
        let a = parse(full_adapter()).unwrap();
        let a_base = a.tensor("layers.6.ctrl_q.down.lora_a").unwrap().offset;
        let b_base = a.tensor("layers.6.ctrl_q.down.lora_b").unwrap().offset;
        let (rank, in_dim, out_dim) = (4u32, 64u32, 32u32);
        for pass in 0..LORA_PASSES {
            let d = a.lora("layers.6.ctrl_q.down", pass).unwrap();
            assert_eq!(
                d,
                LoraPass {
                    a_off: a_base + pass as u32 * rank * in_dim * 2,
                    b_off: b_base + pass as u32 * out_dim * rank * 2,
                    rank,
                    in_dim,
                    out_dim,
                }
            );
        }
        assert!(a.lora("layers.6.ctrl_q.down", LORA_PASSES).is_none());
        assert!(a.lora("layers.23.wq", 0).is_none());

        // Single-pass pairs fold every pass to pass 0, like upstream pass_offsets.
        let folded = a.lora("layers.0.wq", 0).unwrap();
        assert_eq!(a.lora("layers.0.wq", 2).unwrap(), folded);
        assert_eq!(folded.rank, 8);
        assert_eq!(folded.in_dim, 64);
        assert_eq!(folded.out_dim, 48);
    }

    #[test]
    fn header_defaults_match_upstream() {
        let a = parse(file("{}", b"")).unwrap();
        assert_eq!(a.silence_id, 200_007);
        assert_eq!(a.tool_id, 200_049);
        assert_eq!(a.peer_id, 200_009);
        assert_eq!(a.eom_id, 200_010);
        assert_eq!(a.lora_rank, 32);
        assert_eq!(a.lora_alpha, 64.0);
        assert!(!a.native_framing);
        assert_eq!(a.preamble, "");
        assert_eq!(a.out_head_rank, 0);
        assert_eq!(a.iter_tensors().count(), 0);
        assert_eq!(a.lora_prefixes().count(), 0);
        assert_eq!(a.payload.len(), 0);

        // A JSON null field reads like an absent one, as upstream's get().and_then() does.
        let raw = file(r#"{"preamble": null}"#, b"");
        assert_eq!(parse(raw).unwrap().preamble, "");
    }

    #[test]
    fn tolerates_unknown_tensors_and_scalar_bias() {
        let raw = Builder::new()
            .tensor(
                "channel_embedding.weight",
                "f32",
                &[CHANNELS, 8],
                fill(CHANNELS * 8 * 4),
            )
            .tensor("silence_adapter.unembed_bias", "f32", &[], fill(4))
            .tensor("future.unknown_thing", "f16", &[3], fill(6))
            .build();
        let a = parse(raw).unwrap();
        assert_eq!(a.iter_tensors().count(), 3);
        assert_eq!(a.tensor("future.unknown_thing").unwrap().nbytes, 6);
    }

    #[test]
    fn rejects_broken_files() {
        err(vec![0; 8], "12-byte");
        let mut bad_magic = full_adapter();
        bad_magic[0] = b'X';
        err(bad_magic, "magic");
        let short = file("{}", b"");
        err(short[..11].to_vec(), "12-byte");
        err(file("{\"tensors\": [", b""), "JSON");
        err(file("[1, 2]", b""), "object");
        let mut no_room = file("{}", b"");
        no_room[8..12].copy_from_slice(&100u32.to_le_bytes());
        err(no_room, "runs past");
    }

    #[test]
    fn rejects_bad_tensor_entries() {
        let mut b = Builder::new();
        b.directory("t", "f32", &[2, 2], 0, 15); // bytes disagree with shape
        err(b.build(), "expected 16");

        let mut b = Builder::new();
        b.directory("t", "f32", &[0], 0, 0); // empty tensor
        err(b.build(), "empty tensor");

        let mut b = Builder::new();
        b.directory("t", "bf16", &[1], 0, 2); // unknown dtype
        err(b.build(), "unknown dtype");

        let mut b = Builder::new();
        b.directory("t", "f16", &[1], 1, 2); // odd offset for f16
        b.payload = fill(4);
        err(b.build(), "aligned");

        let mut b = Builder::new();
        b.directory("t", "f32", &[1], 2, 4); // f32 at offset 2
        b.payload = fill(8);
        err(b.build(), "aligned");

        let mut b = Builder::new();
        b.directory("t", "f32", &[2], 4, 8); // leaves the payload
        b.payload = fill(8);
        err(b.build(), "leaves the");

        let mut b = Builder::new();
        b.directory("t", "f32", &[1], 0, 4);
        b.directory("t", "f32", &[1], 4, 4); // duplicate name
        b.payload = fill(8);
        err(b.build(), "duplicate");

        let mut b = Builder::new();
        b.directory("", "f32", &[1], 0, 4); // empty name
        b.payload = fill(4);
        err(b.build(), "empty name");

        let mut b = Builder::new();
        b.directory("t", "f32", &[1], 4_294_967_296, 4); // offset past u32
        b.payload = fill(8);
        err(b.build(), "exceeds u32");
    }

    #[test]
    fn rejects_bad_lora_pairs() {
        // Payloads stay large enough that range checks never fire first.
        let mut b = Builder::new();
        b.directory("p.lora_a", "f32", &[1, 8, 64], 0, 8 * 64 * 4);
        b.directory("p.lora_b", "f32", &[1, 48, 8], 2048, 48 * 8 * 4);
        b.payload = fill(8192);
        err(b.build(), "must be f16");

        let mut b = Builder::new();
        b.directory("p.lora_a", "f16", &[1, 8, 64], 0, 8 * 64 * 2);
        b.directory("p.lora_b", "f16", &[1, 48, 4], 1024, 48 * 4 * 2); // rank 4 vs 8
        b.payload = fill(8192);
        err(b.build(), "rank 8 disagrees");

        let mut b = Builder::new();
        b.directory("p.lora_a", "f16", &[1, 8, 64], 0, 8 * 64 * 2);
        b.payload = fill(8192);
        err(b.build(), "missing its .lora_b half");

        let mut b = Builder::new();
        b.directory("p.lora_b", "f16", &[1, 48, 8], 0, 48 * 8 * 2);
        b.payload = fill(8192);
        err(b.build(), "missing its .lora_a half");

        for passes in [2, 4] {
            let mut b = Builder::new();
            b.directory("p.lora_a", "f16", &[passes, 8, 64], 0, passes * 8 * 64 * 2);
            b.directory(
                "p.lora_b",
                "f16",
                &[passes, 48, 8],
                passes * 8 * 64 * 2,
                passes * 48 * 8 * 2,
            );
            b.payload = fill(8192);
            err(b.build(), "passes");
        }

        let mut b = Builder::new();
        b.directory("p.lora_a", "f16", &[1, 8, 64], 0, 8 * 64 * 2); // b with 3 passes
        b.directory("p.lora_b", "f16", &[3, 48, 8], 1024, 3 * 48 * 8 * 2);
        b.payload = fill(8192);
        err(b.build(), "lora_b has 3");
    }

    #[test]
    fn rejects_bad_embeddings_and_head() {
        let mut b = Builder::new();
        b.tensor(
            "channel_embedding.weight",
            "f32",
            &[6, 64],
            fill(6 * 64 * 4),
        );
        err(b.build(), "expected shape [8, dim]");

        let mut b = Builder::new();
        b.tensor(
            "output_channel_embedding.weight",
            "f32",
            &[4, 64],
            fill(4 * 64 * 4),
        );
        err(b.build(), "expected shape [8, dim]");

        let mut b = Builder::new();
        b.tensor(
            "channel_embedding.weight",
            "f32",
            &[CHANNELS, 64],
            fill(CHANNELS * 64 * 4),
        );
        b.tensor(
            "output_channel_embedding.weight",
            "f32",
            &[CHANNELS, 65],
            fill(CHANNELS * 65 * 4),
        );
        err(b.build(), "model dim disagrees");

        let mut b = Builder::new();
        b.tensor(
            "output_channel_head.w1",
            "f32",
            &[OUTPUTS, 16, 64],
            fill(OUTPUTS * 16 * 64 * 4),
        );
        err(b.build(), "w1, b1 and w2 together");

        let mut b = Builder::new();
        b.tensor(
            "output_channel_head.w1",
            "f32",
            &[OUTPUTS, 129, 64],
            fill(OUTPUTS * 129 * 64 * 4),
        );
        b.tensor(
            "output_channel_head.b1",
            "f32",
            &[OUTPUTS, 129],
            fill(OUTPUTS * 129 * 4),
        );
        b.tensor(
            "output_channel_head.w2",
            "f32",
            &[OUTPUTS, 64, 129],
            fill(OUTPUTS * 64 * 129 * 4),
        );
        err(b.build(), "rank 129 outside 1..=128");

        let mut b = Builder::new();
        b.tensor(
            "output_channel_head.w1",
            "f32",
            &[OUTPUTS, 16, 64],
            fill(OUTPUTS * 16 * 64 * 4),
        );
        b.tensor(
            "output_channel_head.b1",
            "f32",
            &[OUTPUTS, 17],
            fill(OUTPUTS * 17 * 4),
        );
        b.tensor(
            "output_channel_head.w2",
            "f32",
            &[OUTPUTS, 64, 16],
            fill(OUTPUTS * 64 * 16 * 4),
        );
        err(b.build(), "expected shape [4, 16]");

        let mut b = Builder::new();
        b.tensor(
            "output_channel_head.w1",
            "f16",
            &[OUTPUTS, 16, 64],
            fill(OUTPUTS * 16 * 64 * 2),
        );
        b.tensor(
            "output_channel_head.b1",
            "f32",
            &[OUTPUTS, 16],
            fill(OUTPUTS * 16 * 4),
        );
        b.tensor(
            "output_channel_head.w2",
            "f32",
            &[OUTPUTS, 64, 16],
            fill(OUTPUTS * 64 * 16 * 4),
        );
        err(b.build(), "must be f32");
    }

    #[test]
    fn rejects_bad_deltas_and_structural_tensors() {
        let mut b = Builder::new();
        b.tensor(
            "channel_embedding.weight",
            "f32",
            &[CHANNELS, 64],
            fill(CHANNELS * 64 * 4),
        );
        b.tensor("silence_adapter.embed_delta", "f32", &[63], fill(63 * 4));
        err(b.build(), "model dim disagrees");

        let mut b = Builder::new();
        b.tensor(
            "silence_adapter.unembed_delta",
            "f32",
            &[100],
            fill(100 * 4),
        );
        b.tensor("tool_adapter.unembed_delta", "f32", &[101], fill(101 * 4));
        err(b.build(), "unembed_delta length 101 disagrees");

        let mut b = Builder::new();
        b.tensor("silence_adapter.unembed_bias", "f32", &[2], fill(8));
        err(b.build(), "exactly one f32");

        let mut b = Builder::new();
        b.tensor("layers.0.k_sconv.weight", "f32", &[64, 5], fill(64 * 5 * 4));
        err(b.build(), "[dim, 4]");

        let mut b = Builder::new();
        b.tensor("layers.0.k_sconv.weight", "f16", &[64, 4], fill(64 * 4 * 2));
        err(b.build(), "must be f32");

        let mut b = Builder::new();
        b.tensor("attn_res_output_query", "f16", &[64], fill(64 * 2));
        err(b.build(), "must be f32");

        let mut b = Builder::new();
        b.tensor(
            "middle_cycle_cross_pass_kv_queries",
            "f16",
            &[24, 64],
            fill(24 * 64 * 2),
        );
        err(b.build(), "must be f32");
    }

    #[test]
    fn rejects_bad_header_scalars() {
        err(file(r#"{"silence_token_id": 4294967296}"#, b""), "32-bit");
        err(file(r#"{"lora_alpha": 1e39}"#, b""), "finite"); // f64-finite, f32-infinite
        err(file(r#"{"preamble": 7}"#, b""), "must be a string");
        err(
            file(r#"{"native_framing": "yes"}"#, b""),
            "must be a boolean",
        );
        err(
            file(
                r#"{"tensors": [{"name": "t", "dtype": "f32", "shape": [1], "offset": 0}]}"#,
                b"",
            ),
            "nbytes",
        );
    }
}
