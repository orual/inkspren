use super::*;
use inkspren_core::gguf::{
    type_block, T_BF16, T_IQ1_S, T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_IQ3_XXS, T_IQ4_NL, T_IQ4_XS,
    T_NVFP4, T_Q2_0, T_Q5_K,
};
use std::collections::HashSet;
use smol_str::SmolStr;

#[derive(Default)]
pub struct Iq3;
#[cfg(test)]
pub type Iq3Model = BoundModel<Iq3>;

/// No external dense projection or activation scale is present in this GGUF.
#[derive(Debug, Clone, Copy)]
pub enum DenseProjection {
    Q4K(QW),
    Q5K(QW),
    Q6K(QW),
    Q8_0(QW),
}

impl DenseProjection {
    pub fn matrix(self) -> QW {
        match self {
            Self::Q4K(w) | Self::Q5K(w) | Self::Q6K(w) | Self::Q8_0(w) => w,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Bf16Projection(QW);
impl Bf16Projection {
    pub fn matrix(self) -> QW {
        self.0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Q5KOutput(QW);
impl Q5KOutput {
    pub fn matrix(self) -> QW {
        self.0
    }
}

#[derive(Debug, Clone, Copy)]
pub enum GateUpProjection {
    Iq2Xxs(QW),
    Iq2Xs(QW),
    Iq2S(QW),
    Iq3Xxs(QW),
}
impl GateUpProjection {
    pub fn matrix(self) -> QW {
        match self {
            Self::Iq2Xxs(w) | Self::Iq2Xs(w) | Self::Iq2S(w) | Self::Iq3Xxs(w) => w,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Nvfp4Down(QW);
impl Nvfp4Down {
    pub fn matrix(self) -> QW {
        self.0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Iq4NlDown(QW);
impl Iq4NlDown {
    pub fn matrix(self) -> QW {
        self.0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Iq3XxsGateUp(QW);
impl Iq3XxsGateUp {
    pub fn matrix(self) -> QW {
        self.0
    }
}

/// Byte offset of a resident F32[128] table in `Iq3Model::pb`, indexed by physical expert ID.
#[derive(Debug, Clone, Copy)]
pub struct ExpertScale(u32);
impl ExpertScale {
    pub fn pb_offset(self) -> u32 {
        self.0
    }
}

#[derive(Debug)]
pub enum Iq3Experts {
    /// Scale merged gate and up before SITU; scale down before weighting each route.
    Scaled {
        gu: GateUpProjection,
        gu_scale: ExpertScale,
        down: Nvfp4Down,
        down_scale: ExpertScale,
    },
    /// Neither stack has an external scale. Quant-block scales remain part of the packed weights.
    Unscaled { gu: Iq3XxsGateUp, down: Iq4NlDown },
    Mixed {
        gu: QW,
        down: QW,
        scales: Option<[ExpertScale; 2]>,
    },
}

impl WeightFormat for Iq3 {
    type Dense = DenseProjection;
    type Small = Bf16Projection;
    type Experts = Iq3Experts;
    type Head = Q5KOutput;
}

#[cfg(test)]
impl Iq3Model {
    pub fn load(path: &str) -> Result<Self, Er> {
        bind::<Iq3>(Gguf::open(path)?)
    }
}

impl BindFormat for Iq3 {
    fn alignment(&self) -> usize {
        128
    }

    fn metadata(&self, g: &Gguf) -> Result<(), Er> {
        for (key, expected) in [
            ("inkling2_loop.vocab_size", 201024),
            ("inkling2_loop.vocab_size_unpadded", 200058),
            ("inkling2_loop.loop.gate_rank", LOOP_RANK as u64),
            ("inkling2_loop.shortconv.l_cache", 4),
            ("inkling2_loop.rope.dimension_count", 0),
        ] {
            let actual = ku(g, key)?;
            if actual != expected {
                return Err(crate::ModelError::UnexpectedMetadataValue {
                    key: key.into(),
                    expected: expected as usize,
                    got: actual,
                }
                .into());
            }
        }
        if !matches!(
            g.kv.get("inkling2_loop.loop.varying"),
            Some(Value::B(false))
        ) {
            return Err(crate::ModelError::VaryingLoopWeights.into());
        }
        Ok(())
    }

    fn layer_geometry(&self, layer: usize, swa: bool, rows: u32) -> Result<(), Er> {
        let want_swa = !(layer + 1).is_multiple_of(BLOCK);
        let want_rows = if layer == 0 {
            0
        } else if want_swa {
            1
        } else {
            3
        };
        if (swa, rows) != (want_swa, want_rows) {
            return Err(crate::ModelError::UnexpectedLayerGeometry {
                layer,
                want_swa,
                got_swa: swa,
                want_rows,
                got_rows: rows,
            }
            .into());
        }
        Ok(())
    }

    fn check_roles(&self, g: &Gguf, pb: &[SmolStr], sets: &[WeightSet]) -> Result<(), Er> {
        let mut roles = HashSet::new();
        for name in pb
            .iter()
            .chain(sets.iter().flat_map(|s| s.parts.iter().map(|p| &p.name)))
        {
            assert!(roles.insert(name.as_str()));
        }
        if let Some(name) = g.tensors.keys().find(|name| !roles.contains(name.as_str())) {
            return Err(crate::ModelError::UnexpectedTensor {
                name: name.clone(),
            }
            .into());
        }
        Ok(())
    }

    fn dense(
        &self,
        set: &mut SetPlanner,
        g: &Gguf,
        name: &str,
        role: DenseRole,
    ) -> Result<DenseProjection, Er> {
        let mut types = vec![T_Q8_0, T_Q6_K];
        if matches!(
            role,
            DenseRole::Q | DenseRole::Gate | DenseRole::K | DenseRole::Rel
        ) {
            types.push(T_Q5_K);
        }
        if matches!(role, DenseRole::Q) {
            types.push(T_Q4_K);
        }
        let w = mmq(set, g, name, &types, &role.shape())?;
        Ok(match w.ty {
            T_Q4_K => DenseProjection::Q4K(w),
            T_Q5_K => DenseProjection::Q5K(w),
            T_Q6_K => DenseProjection::Q6K(w),
            T_Q8_0 => DenseProjection::Q8_0(w),
            _ => unreachable!(),
        })
    }

    fn small(
        &self,
        set: &mut SetPlanner,
        g: &Gguf,
        name: &str,
        rows: u64,
    ) -> Result<Bf16Projection, Er> {
        qw(set, g, name, &[T_BF16], &[E as u64, rows]).map(Bf16Projection)
    }

    fn experts(
        &self,
        set: &mut SetPlanner,
        pb: &mut Pb,
        g: &Gguf,
        layer: usize,
        _ff: usize,
    ) -> Result<Iq3Experts, Er> {
        let prefix = format!("blk.{layer}.ffn_");
        let gu_weight = format!("{prefix}gate_up_exps.weight");
        let down_weight = format!("{prefix}down_exps.weight");
        if layer < 20 {
            let gu_format = match layer {
                0 => T_IQ2_XXS,
                4 => T_IQ2_XS,
                1..=3 | 5..=8 | 12 | 18 => T_IQ2_S,
                _ => T_IQ3_XXS,
            };
            let gu = mmq(set, g, &gu_weight, &[gu_format], &GU_SHAPE)?;
            let gu = match gu_format {
                T_IQ2_XXS => GateUpProjection::Iq2Xxs(gu),
                T_IQ2_XS => GateUpProjection::Iq2Xs(gu),
                T_IQ2_S => GateUpProjection::Iq2S(gu),
                T_IQ3_XXS => GateUpProjection::Iq3Xxs(gu),
                _ => unreachable!(),
            };
            let down = Nvfp4Down(mmq(set, g, &down_weight, &[T_NVFP4], &DOWN_SHAPE)?);
            let gu_scale =
                ExpertScale(pb.f32(g, &format!("{prefix}gate_up_exps.scale"), &[NEXP as u64])?);
            let down_scale =
                ExpertScale(pb.f32(g, &format!("{prefix}down_exps.scale"), &[NEXP as u64])?);
            Ok(Iq3Experts::Scaled {
                gu,
                gu_scale,
                down,
                down_scale,
            })
        } else {
            let gu = Iq3XxsGateUp(mmq(set, g, &gu_weight, &[T_IQ3_XXS], &GU_SHAPE)?);
            let down = Iq4NlDown(mmq(set, g, &down_weight, &[T_IQ4_NL], &DOWN_SHAPE)?);
            Ok(Iq3Experts::Unscaled { gu, down })
        }
    }

    fn head(&self, set: &mut SetPlanner, g: &Gguf, rows: u64) -> Result<Q5KOutput, Er> {
        mmq(set, g, "output.weight", &[T_Q5_K], &[E as u64, rows]).map(Q5KOutput)
    }
}

fn mmq(set: &mut SetPlanner, g: &Gguf, name: &str, tys: &[u32], ne: &[u64]) -> Result<QW, Er> {
    let t = tensor(g, name)?;
    check(t, name, tys, ne)?;
    // Pinned GGML CUDA/ROCm buffer allocation, not per-row/expert storage.
    let k = t.ne[0] as usize;
    let extra = k.next_multiple_of(512) - k;
    let (bytes, elements) = type_block(t.ty);
    assert!(extra.is_multiple_of(elements));
    Ok(set.place(t, extra / elements * bytes))
}

#[cfg(feature = "iq3")]
impl Iq3Experts {
    pub(crate) fn matrices(&self) -> (QW, QW) {
        match *self {
            Self::Scaled { gu, down, .. } => (gu.matrix(), down.matrix()),
            Self::Unscaled { gu, down } => (gu.matrix(), down.matrix()),
            Self::Mixed { gu, down, .. } => (gu, down),
        }
    }
}

#[cfg(feature = "iq3")]
pub(super) fn mixed_experts(
    set: &mut SetPlanner,
    pb: &mut Pb,
    g: &Gguf,
    layer: usize,
) -> Result<Iq3Experts, Er> {
    let prefix = format!("blk.{layer}.ffn_");
    let gu = mmq(
        set,
        g,
        &format!("{prefix}gate_up_exps.weight"),
        &[T_IQ1_S, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S],
        &GU_SHAPE,
    )?;
    let down = mmq(
        set,
        g,
        &format!("{prefix}down_exps.weight"),
        &[T_NVFP4, T_Q2_0],
        &DOWN_SHAPE,
    )?;
    let gate_scale = format!("{prefix}gate_up_exps.scale");
    let down_scale = format!("{prefix}down_exps.scale");
    let scales = match (g.opt(&gate_scale), g.opt(&down_scale)) {
        (Some(_), Some(_)) => Some([
            ExpertScale(pb.f32(g, &gate_scale, &[NEXP as u64])?),
            ExpertScale(pb.f32(g, &down_scale, &[NEXP as u64])?),
        ]),
        (None, None) => None,
        _ => {
            return Err(crate::ModelError::MismatchedExpertScaleTables { layer }.into())
        }
    };
    Ok(Iq3Experts::Mixed { gu, down, scales })
}

#[cfg(feature = "iq3")]
pub(super) fn mixed_dense(
    set: &mut SetPlanner,
    g: &Gguf,
    name: &str,
    role: DenseRole,
) -> Result<QW, Er> {
    let types: &[u32] = match role {
        DenseRole::Q => &[T_Q8_0, T_Q4_K, T_Q5_K, T_Q6_K, T_IQ3_XXS],
        DenseRole::Gate | DenseRole::K | DenseRole::Rel => &[T_Q8_0, T_Q4_K, T_Q5_K, T_Q6_K],
        DenseRole::V | DenseRole::Out => &[T_Q8_0, T_Q5_K, T_Q6_K],
    };
    mmq(set, g, name, types, &role.shape())
}

#[cfg(feature = "iq3")]
pub(super) fn mixed_head(set: &mut SetPlanner, g: &Gguf, rows: u64) -> Result<QW, Er> {
    mmq(set, g, "output.weight", &[T_IQ4_XS], &[E as u64, rows])
}
