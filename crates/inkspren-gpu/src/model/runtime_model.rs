use super::*;
use inkspren_core::gguf::{T_IQ4_XS, T_Q5_K};

/// Registration is explicit; the discriminator chooses a binder, not a fallback.
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum RuntimeFormat {
    #[cfg(feature = "q4")]
    Q4,
    #[cfg(feature = "iq3")]
    Iq3,
    #[cfg(feature = "iq3")]
    MixedIq,
}

pub enum RuntimeExperts {
    #[cfg(feature = "q4")]
    Q4(Q4Experts),
    #[cfg(feature = "iq3")]
    Iq3(Iq3Experts),
}

pub type RuntimeModel = BoundModel<RuntimeFormat>;

impl RuntimeModel {
    pub fn uses_packed_iq(&self) -> bool {
        matches!(self.output.ty, T_Q5_K | T_IQ4_XS)
    }

    pub fn uses_mixed_iq(&self) -> bool {
        self.output.ty == T_IQ4_XS
    }

    pub fn uses_q4_k_experts(&self) -> bool {
        self.ff == FF
            && self.layers.first().is_some_and(|l| {
                l.experts
                    .q4()
                    .is_some_and(|e| e.gu.ty == T_Q4_K && matches!(e.dn.ty, T_Q8_0 | T_Q5_0))
            })
    }

    pub fn uses_q3_k_experts(&self) -> bool {
        self.layers.first().is_some_and(|l| {
            l.experts
                .q4()
                .is_some_and(|e| e.gu.ty == T_Q3_K && e.dn.ty == T_Q3_K)
        })
    }

    pub(crate) fn load_runtime(path: &str) -> Result<Self, Er> {
        let g = Gguf::open(path)?;
        let embedding = tensor(&g, "token_embd.weight")?.ty;
        let output = tensor(&g, "output.weight")?.ty;
        let format = match (embedding, output) {
            (T_Q4_K, T_Q6_K) => {
                #[cfg(feature = "q4")]
                {
                    RuntimeFormat::Q4
                }
                #[cfg(not(feature = "q4"))]
                return Err(crate::ModelError::UnsupportedFormat {
                    format: "Q4_K_M",
                    hint: crate::driver::Q4_FEATURE_ERROR,
                }
                .into());
            }
            (T_Q4_K, T_Q5_K) | (T_IQ4_XS, T_IQ4_XS) => {
                #[cfg(feature = "iq3")]
                {
                    if output == T_IQ4_XS {
                        RuntimeFormat::MixedIq
                    } else {
                        RuntimeFormat::Iq3
                    }
                }
                #[cfg(not(feature = "iq3"))]
                return Err(crate::ModelError::UnsupportedFormat {
                    format: "IQ3_XXS / IQ2_XXS",
                    hint: crate::driver::IQ3_FEATURE_ERROR,
                }
                .into());
            }
            _ => {
                return Err(crate::ModelError::UnsupportedEmbeddingOutput {
                    embedding_ty: embedding,
                    output_ty: output,
                }
                .into());
            }
        };
        bind_format(g, format)
    }
}

impl RuntimeExperts {
    pub fn q4(&self) -> Option<&Q4Experts> {
        match self {
            #[cfg(feature = "q4")]
            Self::Q4(e) => Some(e),
            #[cfg(feature = "iq3")]
            Self::Iq3(_) => None,
        }
    }

    #[cfg(feature = "iq3")]
    pub fn iq3(&self) -> Option<&Iq3Experts> {
        match self {
            #[cfg(feature = "q4")]
            Self::Q4(_) => None,
            Self::Iq3(e) => Some(e),
        }
    }
}

impl WeightFormat for RuntimeFormat {
    type Dense = QW;
    type Small = QW;
    type Experts = RuntimeExperts;
    type Head = QW;
}

impl BindFormat for RuntimeFormat {
    fn alignment(&self) -> usize {
        match self {
            #[cfg(feature = "q4")]
            Self::Q4 => Q4.alignment(),
            #[cfg(feature = "iq3")]
            Self::Iq3 | Self::MixedIq => Iq3.alignment(),
        }
    }

    fn metadata(&self, g: &Gguf) -> Result<(), Er> {
        match self {
            #[cfg(feature = "q4")]
            Self::Q4 => Q4.metadata(g),
            #[cfg(feature = "iq3")]
            Self::Iq3 | Self::MixedIq => Iq3.metadata(g),
        }
    }

    fn layer_geometry(&self, layer: usize, swa: bool, rows: u32) -> Result<(), Er> {
        match self {
            #[cfg(feature = "q4")]
            Self::Q4 => Q4.layer_geometry(layer, swa, rows),
            #[cfg(feature = "iq3")]
            Self::Iq3 | Self::MixedIq => Iq3.layer_geometry(layer, swa, rows),
        }
    }

    #[cfg(any(test, feature = "iq3"))]
    fn check_roles(&self, g: &Gguf, pb: &[SmolStr], sets: &[WeightSet]) -> Result<(), Er> {
        match self {
            #[cfg(feature = "q4")]
            Self::Q4 => Q4.check_roles(g, pb, sets),
            #[cfg(feature = "iq3")]
            Self::Iq3 | Self::MixedIq => Iq3.check_roles(g, pb, sets),
        }
    }

    fn dense(&self, set: &mut SetPlanner, g: &Gguf, name: &str, role: DenseRole) -> Result<QW, Er> {
        match self {
            #[cfg(feature = "q4")]
            Self::Q4 => Q4.dense(set, g, name, role),
            #[cfg(feature = "iq3")]
            Self::Iq3 => Iq3.dense(set, g, name, role).map(DenseProjection::matrix),
            #[cfg(feature = "iq3")]
            Self::MixedIq => iq3::mixed_dense(set, g, name, role),
        }
    }

    fn small(&self, set: &mut SetPlanner, g: &Gguf, name: &str, rows: u64) -> Result<QW, Er> {
        match self {
            #[cfg(feature = "q4")]
            Self::Q4 => Q4.small(set, g, name, rows),
            #[cfg(feature = "iq3")]
            Self::Iq3 | Self::MixedIq => Iq3.small(set, g, name, rows).map(Bf16Projection::matrix),
        }
    }

    fn experts(
        &self,
        set: &mut SetPlanner,
        pb: &mut Pb,
        g: &Gguf,
        layer: usize,
        ff: usize,
    ) -> Result<RuntimeExperts, Er> {
        match self {
            #[cfg(feature = "q4")]
            Self::Q4 => Q4.experts(set, pb, g, layer, ff).map(RuntimeExperts::Q4),
            #[cfg(feature = "iq3")]
            Self::Iq3 => Iq3.experts(set, pb, g, layer, ff).map(RuntimeExperts::Iq3),
            #[cfg(feature = "iq3")]
            Self::MixedIq => iq3::mixed_experts(set, pb, g, layer).map(RuntimeExperts::Iq3),
        }
    }

    fn embedding(&self, set: &mut SetPlanner, g: &Gguf, rows: u64) -> Result<QW, Er> {
        let ty = match self {
            #[cfg(feature = "iq3")]
            Self::MixedIq => T_IQ4_XS,
            _ => T_Q4_K,
        };
        qw(set, g, "token_embd.weight", &[ty], &[E as u64, rows])
    }

    fn head(&self, set: &mut SetPlanner, g: &Gguf, rows: u64) -> Result<QW, Er> {
        match self {
            #[cfg(feature = "q4")]
            Self::Q4 => Q4.head(set, g, rows),
            #[cfg(feature = "iq3")]
            Self::Iq3 => Iq3.head(set, g, rows).map(Q5KOutput::matrix),
            #[cfg(feature = "iq3")]
            Self::MixedIq => iq3::mixed_head(set, g, rows),
        }
    }
}
