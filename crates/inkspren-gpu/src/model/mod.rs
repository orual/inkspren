//! CPU-only native GPU weight binding. The common graph binds the physical layers once; each format
//! owns its projection types, expert operands, and device allocation layout.

use inkspren_core::gguf::{
    type_name, Gguf, Tensor, Value, T_F32, T_Q2_K, T_Q3_K, T_Q4_K, T_Q5_0, T_Q6_K, T_Q8_0,
};

pub(crate) mod abi;
pub(crate) mod arena;
#[cfg(test)]
mod tests;
pub(crate) mod embedding;
#[cfg(any(test, feature = "iq3"))]
mod iq3;
pub(crate) mod kernel;
#[cfg(feature = "iq3")]
use smol_str::SmolStr;
#[cfg(feature = "iq3")]
use iq3::{Bf16Projection, DenseProjection, Iq3, Q5KOutput};
#[cfg(feature = "iq3")]
pub(super) use iq3::{ExpertScale, Iq3Experts};
mod runtime_model;
#[cfg(feature = "iq3")]
pub(super) use runtime_model::RuntimeExperts;
pub(super) use runtime_model::RuntimeModel;

pub const E: usize = 2304;
pub const NH: usize = 24;
pub const NKV: usize = 8;
pub const HD: usize = 128;
pub const NREL: usize = 16;
pub const EXT: usize = 1024;
pub const NEXP: usize = 128;
pub const TOPK: usize = 8;
pub const FF: usize = 1152;
pub const NCH: usize = 2 * NKV * HD + 2 * E;
pub(super) use inkspren_core::traversal::{BLOCK, LOOP_END, LOOP_START, N_PASS, N_PHYS, N_SLOT};
/// weight sets beyond the physical layers: `weights[EMBED_SET]` holds the embedding, `weights[OUTPUT_SET]` the lm head
pub const EMBED_SET: usize = N_PHYS;
pub const OUTPUT_SET: usize = N_PHYS + 1;

const ARCH: &str = "inkling2_loop";
/// rank of the loop control gates (loop.gate_rank)
const LOOP_RANK: usize = 64;
/// attn_res_query may drive at most the three attention input mixes
const N_ATTN_Q_MAX: usize = 3;

pub type Er = crate::GpuError;

// ----------------------------------------------------------------------------- weights

/// one quantized matrix (or expert stack); `off` is relative to the owning weight set
#[derive(Clone, Copy, Default, Debug)]
pub struct QW {
    pub off: u64,
    pub row_bytes: u32,
    pub ty: u32,
    pub rows: u32,
    pub k: u32,
    pub expert_bytes: u64,
}

pub struct Layer<F: WeightFormat = Q4> {
    pub swa: bool,
    pub wq: F::Dense,
    pub wgate: F::Dense,
    pub wk: F::Dense,
    pub wv: F::Dense,
    pub wo: F::Dense,
    pub wrel: F::Dense,
    pub wsink: F::Small,
    pub kconvp: Option<F::Small>,
    pub vconvp: Option<F::Small>,
    pub attn_norm: i32,
    pub q_inp_norm: i32,
    pub k_inp_norm: i32,
    pub v_inp_norm: i32,
    pub attn_res_query: i32,
    pub n_attn_q: u32,
    pub ffn_res_query: u32,
    pub ffn_norm: u32,
    pub q_clip: u32,
    pub rel_clip: u32,
    pub rel_bias: u32,
    pub k_conv: u32,
    pub v_conv: u32,
    pub attn_post_conv: u32,
    pub ffn_post_conv: u32,
    pub router: u32,
    pub exp_bias: u32,
    pub experts: F::Experts,
}

pub struct LoopW {
    pub msg_query: u32,
    pub down: [u32; 4],
    pub gain: [u32; 4],
    pub forget: [u32; 4],
}

/// One range in the set: raw tensor payload followed by synthetic zero MMQ guard bytes.
#[derive(Debug)]
pub struct ResidentPart {
    #[cfg(any(test, feature = "iq3"))]
    pub name: SmolStr,
    pub at: usize,
    pub file_off: usize,
    pub len: usize,
    pub guard: usize,
}

/// A packed allocation per physical layer, embedding, or head. A stage may pack a bounded
/// range without materializing the whole allocation. Alignment gaps are not written.
#[derive(Debug)]
pub struct WeightSet {
    parts: Vec<ResidentPart>,
    size: usize,
    #[cfg(test)]
    align: usize,
}

impl WeightSet {
    pub fn size(&self) -> usize {
        self.size
    }
    #[cfg(test)]
    pub fn alignment(&self) -> usize {
        self.align
    }
    #[cfg(test)]
    pub fn parts(&self) -> &[ResidentPart] {
        &self.parts
    }

    pub fn pack(&self, g: &Gguf, dst: &mut [u8]) {
        let fill = self.size.min(dst.len());
        self.pack_range(g, 0, &mut dst[..fill]);
    }

    pub fn packed_span<'a>(&self, g: &'a Gguf, offset: usize, length: usize) -> &'a [u8] {
        let end = offset + length;
        let part = self
            .parts
            .iter()
            .find(|p| p.at <= offset && end <= p.at + p.len)
            .expect("expert range must lie within its tensor payload");
        let source = part.file_off + offset - part.at;
        g.span(source, length)
    }

    pub fn pack_range(&self, g: &Gguf, offset: usize, dst: &mut [u8]) {
        let limit = offset + dst.len();
        assert!(limit <= self.size);
        for p in &self.parts {
            let start = offset.max(p.at);
            let tail = p.at + p.len;
            let end = limit.min(tail);
            if start < end {
                let source = p.file_off + start - p.at;
                let src = g.span(source, end - start);
                dst[start - offset..end - offset].copy_from_slice(src);
            }
            let start = offset.max(tail);
            let end = limit.min(tail + p.guard);
            if start < end {
                dst[start - offset..end - offset].fill(0);
            }
        }
    }
}

struct SetPlanner {
    off: usize,
    align: usize,
    parts: Vec<ResidentPart>,
}
impl SetPlanner {
    fn new(align: usize) -> Self {
        Self {
            off: 0,
            align,
            parts: Vec::new(),
        }
    }

    fn place(&mut self, t: &Tensor, guard: usize) -> QW {
        let at = self.off.next_multiple_of(self.align);
        let len = t.nbytes as usize;
        self.parts.push(ResidentPart {
            #[cfg(any(test, feature = "iq3"))]
            name: t.name.clone(),
            at,
            file_off: t.file_off as usize,
            len,
            guard,
        });
        self.off = at + len + guard;
        let rb = t.row_bytes();
        QW {
            off: at as u64,
            row_bytes: rb as u32,
            ty: t.ty,
            rows: t.ne[1] as u32,
            k: t.ne[0] as u32,
            expert_bytes: rb * t.ne[1],
        }
    }

    fn finish(self) -> WeightSet {
        WeightSet {
            parts: self.parts,
            size: self.off.next_multiple_of(self.align),
            #[cfg(test)]
            align: self.align,
        }
    }
}

fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (14 - e);
        let round = (mant | 0x800000) & ((1u32 << (14 - e)) - 1);
        let half = 1u32 << (13 - e);
        let inc = u32::from(round > half || (round == half && (m & 1) != 0));
        return sign | (m + inc) as u16;
    }
    let m = mant >> 13;
    let round = mant & 0x1fff;
    let inc = u32::from(round > 0x1000 || (round == 0x1000 && (m & 1) != 0));
    sign | (((e as u32) << 10) + m + inc) as u16
}

struct Pb {
    data: Vec<u8>,
    #[cfg(any(test, feature = "iq3"))]
    roles: Vec<SmolStr>,
}
impl Pb {
    /// every table starts 256-byte aligned; the kernels' vector loads into PB rely on it
    fn align(&mut self) {
        while !self.data.len().is_multiple_of(256) {
            self.data.push(0);
        }
    }
    fn f32(&mut self, g: &Gguf, name: &str, ne: &[u64]) -> Result<u32, Er> {
        self.align();
        let off = self.data.len() as u32;
        let t = tensor(g, name)?;
        check(t, name, &[T_F32], ne)?;
        self.data.extend_from_slice(g.bytes(t));
        #[cfg(any(test, feature = "iq3"))]
        self.roles.push(t.name.clone());
        Ok(off)
    }
    /// F32 -> BF16 (round to nearest even). Lossless for this model's bf16-origin matrices.
    #[allow(dead_code)]
    fn bf16(&mut self, g: &Gguf, name: &str, ne: &[u64]) -> Result<u32, Er> {
        self.align();
        let off = self.data.len() as u32;
        let t = tensor(g, name)?;
        check(t, name, &[T_F32], ne)?;
        for c in g.bytes(t).as_chunks::<4>().0 {
            let u = u32::from_le_bytes(*c);
            let r = u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16;
            self.data.extend_from_slice(&(r as u16).to_le_bytes());
        }
        #[cfg(any(test, feature = "iq3"))]
        self.roles.push(t.name.clone());
        Ok(off)
    }
    /// F32 -> Q8_0 (34 bytes per 32 floats: f16 scale + 32 i8).
    /// Halves PB VRAM (~33 MiB saved) and enables INT8/FP16 WMMA & MALL residency.
    fn q8_0(&mut self, g: &Gguf, name: &str, ne: &[u64]) -> Result<u32, Er> {
        self.align();
        let off = self.data.len() as u32;
        let t = tensor(g, name)?;
        check(t, name, &[T_F32], ne)?;
        assert!(ne[0].is_multiple_of(32), "{name}: Q8_0 requires K % 32 == 0");
        let raw = g.bytes(t);
        for chunk in raw.chunks_exact(32 * 4) {
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            for (i, c) in chunk.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                vals[i] = v;
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0f32;
            let inv_d = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
            self.data.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            for v in vals {
                let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                self.data.push(q as u8);
            }
        }
        #[cfg(any(test, feature = "iq3"))]
        self.roles.push(t.name.clone());
        Ok(off)
    }
    /// like `f32`, but the table's presence must match `expect` (the swa pattern decides which layers carry it)
    fn opt_f32(&mut self, g: &Gguf, name: &str, ne: &[u64], expect: bool) -> Result<i32, Er> {
        if g.opt(name).is_some() != expect {
            return Err(crate::ModelError::TensorPresenceMismatch {
                name: name.into(),
            }
            .into());
        }
        Ok(if expect {
            self.f32(g, name, ne)? as i32
        } else {
            -1
        })
    }
}

// ----------------------------------------------------------------------------- model

/// Activation scales with their reciprocals; the kernels take both forms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Situ {
    pub beta: f32,
    pub linear_beta: f32,
    pub inv_beta: f32,
    pub inv_linear_beta: f32,
}

impl Situ {
    fn new(beta: f32, linear_beta: f32) -> Self {
        Self {
            beta,
            linear_beta,
            inv_beta: beta.recip(),
            inv_linear_beta: linear_beta.recip(),
        }
    }
}

pub struct BoundModel<F: WeightFormat> {
    pub g: Gguf,
    pub layers: Vec<Layer<F>>,
    pub loops: Vec<LoopW>,
    pub tok_embd: QW,
    pub tok_norm: u32,
    pub output: F::Head,
    pub output_norm: u32,
    pub output_res_query: u32,
    /// unpadded vocabulary; `tok_embd.rows` / `output.rows` carry the padded count
    pub n_vocab: usize,
    /// per-expert FFN width (`1152` for standard Inkling-2-Mini, `1024` for compressed FF1024)
    pub ff: usize,
    pub eps: f32,
    pub log_alpha: f32,
    pub log_floor: f32,
    pub situ: Situ,
    pub wscale: f32,
    pub softcap: f32,
    pub pb: Vec<u8>,
    /// one set per physical layer, then the embedding and the output alone
    pub weights: Vec<WeightSet>,
}

#[cfg(test)]
pub type Model = BoundModel<Q4>;

#[cfg(test)]
impl BoundModel<Q4> {
    pub fn load(path: &str) -> Result<Self, Er> {
        bind::<Q4>(Gguf::open(path)?)
    }
}

#[cfg(test)]
fn bind<F: BindFormat + Default>(g: Gguf) -> Result<BoundModel<F>, Er> {
    bind_format(g, F::default())
}

fn bind_format<F: BindFormat>(g: Gguf, format: F) -> Result<BoundModel<F>, Er> {
    format.metadata(&g)?;
    let arch = match g.kv.get("general.architecture") {
        Some(Value::S(s)) => s.to_string(),
        _ => {
            return Err(crate::ModelError::InvalidMetadataType {
                key: "general.architecture".into(),
                expected: "a string",
            }
            .into());
        }
    };
    if arch != ARCH {
        return Err(crate::ModelError::UnsupportedArchitecture { got: arch.into() }.into());
    }
    let a = |k: &str| format!("{ARCH}.{k}");
    let kv = |k: &str, want: usize| -> Result<(), Er> {
        let v = ku(&g, k)?;
        if v as usize != want {
            return Err(crate::ModelError::UnexpectedMetadataValue {
                key: k.into(),
                expected: want,
                got: v,
            }
            .into());
        }
        Ok(())
    };
    kv(&a("embedding_length"), E)?;
    kv(&a("block_count"), N_PHYS)?;
    kv(&a("expert_count"), NEXP)?;
    kv(&a("expert_used_count"), TOPK)?;
    kv(&a("loop.start"), LOOP_START)?;
    kv(&a("loop.end"), LOOP_END)?;
    kv(&a("loop.count"), N_PASS)?;
    kv(&a("attn_res.block_size"), BLOCK)?;
    kv(&a("attention.sliding_window"), EXT)?;
    kv(&a("attention.relative_extent"), EXT)?;
    kv(&a("attention.relative_length"), NREL)?;
    kv(&a("attention.key_length"), HD)?;
    kv(&a("attention.value_length"), HD)?;
    kv(&a("attention.key_length_swa"), HD)?;
    kv(&a("attention.value_length_swa"), HD)?;
    let ff = ku(&g, &a("expert_feed_forward_length"))? as usize;
    if ff != FF && ff != 1024 {
        return Err(crate::ModelError::UnexpectedMetadataValue {
            key: a("expert_feed_forward_length").into(),
            expected: FF,
            got: ff as u64,
        }
        .into());
    }
    if g.kv.contains_key(a("feed_forward_length").as_str()) {
        kv(&a("feed_forward_length"), ff)?;
    }
    let ints = |k: &str, want: usize| -> Result<(), Er> {
        match g.kv.get(k) {
            Some(Value::AI(v)) if v.len() == N_PHYS => {
                if v.iter().all(|&x| x as usize == want) {
                    Ok(())
                } else {
                    Err(crate::ModelError::InvalidMetadataList {
                        key: k.into(),
                        expected_len: N_PHYS,
                        expected_val: want,
                    }
                    .into())
                }
            }
            _ => Err(crate::ModelError::InvalidMetadataType {
                key: k.into(),
                expected: "an integer list",
            }
            .into()),
        }
    };
    ints(&a("attention.head_count"), NH)?;
    ints(&a("attention.head_count_kv"), NKV)?;
    let swa_pat = match g.kv.get(a("attention.sliding_window_pattern").as_str()) {
        Some(Value::AB(v)) if v.len() == N_PHYS => v.clone(),
        _ => {
            return Err(
                crate::ModelError::InvalidSlidingWindowPattern { expected_len: N_PHYS }.into(),
            );
        }
    };
    let n_vocab = ku(&g, &a("vocab_size_unpadded"))? as usize;
    let vocab_pad = ku(&g, &a("vocab_size"))? as usize;
    if n_vocab > vocab_pad {
        return Err(crate::ModelError::VocabSizeExceedsPadded {
            unpadded: n_vocab,
            padded: vocab_pad,
        }
        .into());
    }

    let mut pb = Pb {
        data: Vec::new(),
        #[cfg(any(test, feature = "iq3"))]
        roles: Vec::new(),
    };
    let mut layers = Vec::new();
    let mut weights = Vec::new();
    for (i, &swa) in swa_pat.iter().enumerate() {
        let n = |s: &str| format!("blk.{i}.{s}");
        let attn_norm = pb.opt_f32(&g, &n("attn_norm.weight"), &[E as u64], swa)?;
        let q_inp_norm = pb.opt_f32(&g, &n("attn_q_inp_norm.weight"), &[E as u64], !swa)?;
        let k_inp_norm = pb.opt_f32(&g, &n("attn_k_inp_norm.weight"), &[E as u64], !swa)?;
        let v_inp_norm = pb.opt_f32(&g, &n("attn_v_inp_norm.weight"), &[E as u64], !swa)?;
        let arq = n("attn_res_query.weight");
        let (attn_res_query, n_attn_q) = match g.opt(&arq) {
            Some(t) => {
                let rows = t.ne.get(1).copied().unwrap_or(1);
                if t.ty != T_F32
                    || t.ne.first() != Some(&(E as u64))
                    || t.ne.len() > 2
                    || rows == 0
                    || rows as usize > N_ATTN_Q_MAX
                {
                    return Err(crate::ModelError::InvalidAttnResQuery {
                        name: arq.into(),
                        got_ty: type_name(t.ty),
                        got_shape: t.ne.clone(),
                    }
                    .into());
                }
                (pb.f32(&g, &arq, &t.ne)? as i32, rows as u32)
            }
            None => (-1, 0),
        };
        format.layer_geometry(i, swa, n_attn_q)?;
        let mut set = SetPlanner::new(format.alignment());
        let wq = format.dense(&mut set, &g, &n("attn_q.weight"), DenseRole::Q)?;
        let wgate = format.dense(&mut set, &g, &n("attn_gate.weight"), DenseRole::Gate)?;
        let wk = format.dense(&mut set, &g, &n("attn_k.weight"), DenseRole::K)?;
        let wv = format.dense(&mut set, &g, &n("attn_v.weight"), DenseRole::V)?;
        let wo = format.dense(&mut set, &g, &n("attn_output.weight"), DenseRole::Out)?;
        let wrel = format.dense(&mut set, &g, &n("attn_rel.weight"), DenseRole::Rel)?;
        let wsink = format.small(&mut set, &g, &n("attn_sink_proj.weight"), NH as u64)?;
        let mut conv = |name: String| match (g.opt(name.as_str()), !swa) {
            (Some(_), true) => format
                .small(&mut set, &g, &name, (4 * NKV) as u64)
                .map(Some),
            (None, false) => Ok(None),
            _ => Err(crate::ModelError::TensorPresenceMismatch { name: name.into() }.into()),
        };
        let kconvp = conv(n("attn_k_conv_proj.weight"))?;
        let vconvp = conv(n("attn_v_conv_proj.weight"))?;
        let experts = format.experts(&mut set, &mut pb, &g, i, ff)?;
        let layer = Layer {
            swa,
            wq,
            wgate,
            wk,
            wv,
            wo,
            wrel,
            wsink,
            kconvp,
            vconvp,
            attn_norm,
            q_inp_norm,
            k_inp_norm,
            v_inp_norm,
            attn_res_query,
            n_attn_q,
            ffn_res_query: pb.f32(&g, &n("ffn_res_query.weight"), &[E as u64])?,
            ffn_norm: pb.f32(&g, &n("ffn_norm.weight"), &[E as u64])?,
            q_clip: pb.f32(&g, &n("attn_q_clip.weight"), &[HD as u64, NH as u64])?,
            rel_clip: pb.f32(&g, &n("attn_rel_clip.weight"), &[NREL as u64, NH as u64])?,
            rel_bias: pb.f32(&g, &n("attn_rel_bias.weight"), &[NREL as u64, EXT as u64])?,
            k_conv: pb.f32(&g, &n("attn_k_conv.weight"), &[4, (NKV * HD) as u64])?,
            v_conv: pb.f32(&g, &n("attn_v_conv.weight"), &[4, (NKV * HD) as u64])?,
            attn_post_conv: pb.f32(&g, &n("attn_post_conv.weight"), &[4, E as u64])?,
            ffn_post_conv: pb.f32(&g, &n("ffn_post_conv.weight"), &[4, E as u64])?,
            router: pb.q8_0(&g, &n("ffn_gate_inp.weight"), &[E as u64, NEXP as u64])?,
            exp_bias: pb.f32(&g, &n("exp_probs_b.bias"), &[NEXP as u64])?,
            experts,
        };
        layers.push(layer);
        weights.push(set.finish());
    }
    let mut loops = Vec::new();
    for i in LOOP_START..LOOP_END {
        let n = |s: &str| format!("blk.{i}.{s}");
        let names = ["q", "k", "v", "ffn"];
        let mut lw = LoopW {
            msg_query: pb.f32(&g, &n("loop_msg_query.weight"), &[E as u64, 4])?,
            down: [0; 4],
            gain: [0; 4],
            forget: [0; 4],
        };
        for (c, name) in names.iter().enumerate() {
            lw.down[c] = pb.q8_0(
                &g,
                &n(&format!("loop_{name}_ctrl_down.weight")),
                &[(2 * E) as u64, LOOP_RANK as u64],
            )?;
            lw.gain[c] = pb.q8_0(
                &g,
                &n(&format!("loop_{name}_ctrl_gain.weight")),
                &[LOOP_RANK as u64, E as u64],
            )?;
            lw.forget[c] = pb.q8_0(
                &g,
                &n(&format!("loop_{name}_ctrl_forget.weight")),
                &[LOOP_RANK as u64, E as u64],
            )?;
        }
        loops.push(lw);
    }
    let tok_norm = pb.f32(&g, "token_embd_norm.weight", &[E as u64])?;
    let output_norm = pb.f32(&g, "output_norm.weight", &[E as u64])?;
    let output_res_query = pb.f32(&g, "output_res_query.weight", &[E as u64])?;
    let mut embed = SetPlanner::new(format.alignment());
    let tok_embd = format.embedding(&mut embed, &g, vocab_pad as u64)?;
    weights.push(embed.finish());
    let mut head = SetPlanner::new(format.alignment());
    let output = format.head(&mut head, &g, vocab_pad as u64)?;
    weights.push(head.finish());

    let eps = kf(&g, &a("attention.layer_norm_rms_epsilon"))? as f32;
    let log_alpha = kf(&g, &a("attention.log_scale_alpha"))? as f32;
    let log_floor = kf(&g, &a("attention.log_scale_floor"))? as f32;
    let situ = Situ::new(
        kf(&g, &a("activation.situ_beta"))? as f32,
        kf(&g, &a("activation.situ_linear_beta"))? as f32,
    );
    let wscale = kf(&g, &a("expert_weights_scale"))? as f32;
    let softcap = kf(&g, &a("final_logit_softcapping"))? as f32;
    #[cfg(any(test, feature = "iq3"))]
    format.check_roles(&g, &pb.roles, &weights)?;
    let pb = pb.data;
    Ok(BoundModel {
        g,
        layers,
        loops,
        tok_embd,
        tok_norm,
        output,
        output_norm,
        output_res_query,
        n_vocab,
        ff,
        eps,
        log_alpha,
        log_floor,
        situ,
        wscale,
        softcap,
        pb,
        weights,
    })
}

/// Only the checked format binders below can construct a runnable weight binding.
pub trait WeightFormat {
    type Dense;
    type Small;
    type Experts;
    type Head;
}

trait BindFormat: WeightFormat {
    fn alignment(&self) -> usize;
    fn metadata(&self, _g: &Gguf) -> Result<(), Er> {
        Ok(())
    }
    fn layer_geometry(&self, _layer: usize, _swa: bool, _rows: u32) -> Result<(), Er> {
        Ok(())
    }
    #[cfg(any(test, feature = "iq3"))]
    fn check_roles(&self, _g: &Gguf, _pb: &[SmolStr], _sets: &[WeightSet]) -> Result<(), Er> {
        Ok(())
    }
    fn dense(
        &self,
        set: &mut SetPlanner,
        g: &Gguf,
        name: &str,
        role: DenseRole,
    ) -> Result<Self::Dense, Er>;
    fn small(
        &self,
        set: &mut SetPlanner,
        g: &Gguf,
        name: &str,
        rows: u64,
    ) -> Result<Self::Small, Er>;
    fn experts(
        &self,
        set: &mut SetPlanner,
        pb: &mut Pb,
        g: &Gguf,
        layer: usize,
        ff: usize,
    ) -> Result<Self::Experts, Er>;
    fn embedding(&self, set: &mut SetPlanner, g: &Gguf, rows: u64) -> Result<QW, Er> {
        qw(set, g, "token_embd.weight", &[T_Q4_K], &[E as u64, rows])
    }
    fn head(&self, set: &mut SetPlanner, g: &Gguf, rows: u64) -> Result<Self::Head, Er>;
}

#[derive(Clone, Copy)]
enum DenseRole {
    Q,
    Gate,
    K,
    V,
    Out,
    Rel,
}

impl DenseRole {
    fn shape(self) -> [u64; 2] {
        let (k, rows) = match self {
            Self::Q | Self::Gate => (E, NH * HD),
            Self::K | Self::V => (E, NKV * HD),
            Self::Out => (NH * HD, E),
            Self::Rel => (E, NH * NREL),
        };
        [k as u64, rows as u64]
    }
}

const GU_SHAPE: [u64; 3] = [E as u64, (2 * FF) as u64, NEXP as u64];
const DOWN_SHAPE: [u64; 3] = [FF as u64, E as u64, NEXP as u64];

#[derive(Default)]
pub struct Q4;

pub struct Q4Experts {
    pub gu: QW,
    pub dn: QW,
}

impl WeightFormat for Q4 {
    type Dense = QW;
    type Small = QW;
    type Experts = Q4Experts;
    type Head = QW;
}

impl BindFormat for Q4 {
    fn alignment(&self) -> usize {
        16
    }

    fn dense(&self, set: &mut SetPlanner, g: &Gguf, name: &str, role: DenseRole) -> Result<QW, Er> {
        let tys: &[u32] = if matches!(role, DenseRole::V) {
            &[T_Q4_K, T_Q6_K]
        } else {
            &[T_Q4_K]
        };
        qw(set, g, name, tys, &role.shape())
    }

    fn small(&self, set: &mut SetPlanner, g: &Gguf, name: &str, rows: u64) -> Result<QW, Er> {
        qw(set, g, name, &[T_Q4_K], &[E as u64, rows])
    }

    fn experts(
        &self,
        set: &mut SetPlanner,
        _pb: &mut Pb,
        g: &Gguf,
        layer: usize,
        ff: usize,
    ) -> Result<Q4Experts, Er> {
        let gu_shape = [E as u64, (2 * ff) as u64, NEXP as u64];
        let dn_shape = [ff as u64, E as u64, NEXP as u64];
        let gu = qw(
            set,
            g,
            &format!("blk.{layer}.ffn_gate_up_exps.weight"),
            &[T_Q4_K, T_Q3_K, T_Q2_K],
            &gu_shape,
        )?;
        let dn_tys: &[u32] = if ff == FF {
            &[T_Q8_0, T_Q5_0]
        } else {
            &[T_Q3_K, T_Q2_K]
        };
        let dn = qw(
            set,
            g,
            &format!("blk.{layer}.ffn_down_exps.weight"),
            dn_tys,
            &dn_shape,
        )?;
        Ok(Q4Experts { gu, dn })
    }

    fn head(&self, set: &mut SetPlanner, g: &Gguf, rows: u64) -> Result<QW, Er> {
        qw(set, g, "output.weight", &[T_Q6_K], &[E as u64, rows])
    }
}

/// validates one tensor and places it in `set`
fn qw(set: &mut SetPlanner, g: &Gguf, name: &str, tys: &[u32], ne: &[u64]) -> Result<QW, Er> {
    let t = tensor(g, name)?;
    check(t, name, tys, ne)?;
    Ok(set.place(t, 0))
}

fn tensor<'a>(g: &'a Gguf, name: &str) -> Result<&'a Tensor, Er> {
    g.tensors.get(name).ok_or_else(|| {
        crate::ModelError::MissingTensor {
            name: name.into(),
        }
        .into()
    })
}

/// exact type and shape: every QW/PB offset the engine hands a kernel is only as safe as the
/// shape it was validated against here
fn check(t: &Tensor, name: &str, tys: &[u32], ne: &[u64]) -> Result<(), Er> {
    if !tys.contains(&t.ty) {
        let want = tys
            .iter()
            .map(|&t| type_name(t))
            .collect::<Vec<_>>()
            .join("|");
        return Err(crate::ModelError::UnexpectedTensorType {
            name: name.into(),
            expected: want.into(),
            got: type_name(t.ty),
        }
        .into());
    }
    if t.ne != ne {
        return Err(crate::ModelError::UnexpectedTensorShape {
            name: name.into(),
            expected: ne.to_vec(),
            got: t.ne.clone(),
        }
        .into());
    }
    Ok(())
}

fn ku(g: &Gguf, key: &str) -> Result<u64, Er> {
    match g.kv.get(key) {
        Some(Value::U(u)) => Ok(*u),
        Some(Value::I(i)) => Ok(*i as u64),
        Some(_) => Err(crate::ModelError::InvalidMetadataType {
            key: key.into(),
            expected: "an integer",
        }
        .into()),
        None => Err(crate::ModelError::MissingMetadata {
            key: key.into(),
        }
        .into()),
    }
}

fn kf(g: &Gguf, key: &str) -> Result<f64, Er> {
    match g.kv.get(key) {
        Some(Value::F(f)) => Ok(*f),
        Some(Value::U(_) | Value::I(_) | Value::B(_)) => ku(g, key).map(|u| u as f64),
        Some(_) => Err(crate::ModelError::InvalidMetadataType {
            key: key.into(),
            expected: "a number",
        }
        .into()),
        None => Err(crate::ModelError::MissingMetadata {
            key: key.into(),
        }
        .into()),
    }
}
