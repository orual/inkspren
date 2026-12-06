use super::{Device, RuntimeModel, WeightStorage};
use crate::{decode_graph::DecodeGraph, Result};

#[cfg(all(feature = "rocm", feature = "iq3"))]
use crate::schedule::verify_graph::{VerifyKey, WIDTH as VERIFY_MAX_WIDTH};

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) const VERIFY_GRAPH_SLOTS: usize = VERIFY_MAX_WIDTH - 1;

#[cfg(all(feature = "rocm", feature = "iq3"))]
#[derive(Clone, Copy)]
pub(crate) struct PagedCut {
    pub slot: usize,
    pub layer: usize,
    pub weight: usize,
    pub remaining: usize,
    pub xin: [u32; 3],
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) struct PagedVerifyGraph {
    pub segments: Vec<DecodeGraph>,
    pub cuts: Vec<PagedCut>,
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) struct VerifyBuffers {
    // Drop executables before they can lose any of their operands.
    // Indexed by `width - 2` for widths `2..=VERIFY_MAX_WIDTH`.
    pub graphs: [Option<(VerifyKey, DecodeGraph)>; VERIFY_GRAPH_SLOTS],
    pub paged_graphs: [Option<(VerifyKey, PagedVerifyGraph)>; VERIFY_GRAPH_SLOTS],
    pub table: std::sync::Arc<crate::driver::Buffer<u8>>,
    pub proposals: crate::driver::Buffer<u32>,
    pub metadata: crate::driver::Buffer<u32>,
    pub receipt: crate::driver::Buffer<u32>,
    pub builds: u64,
    pub replays: u64,
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
impl VerifyBuffers {
    pub(crate) fn has_graphs(&self) -> bool {
        self.graphs.iter().any(Option::is_some) || self.paged_graphs.iter().any(Option::is_some)
    }

    pub(crate) fn clear_graphs(&mut self) {
        self.graphs = std::array::from_fn(|_| None);
        self.paged_graphs = std::array::from_fn(|_| None);
    }
}

#[cfg(all(feature = "serve", all(feature = "rocm", feature = "iq3")))]
impl VerifyBuffers {
    pub(crate) const DEVICE_BYTES: usize =
        (VERIFY_MAX_WIDTH + 8 * VERIFY_MAX_WIDTH + crate::schedule::verify_graph::RECEIPT_WORDS) * size_of::<u32>();

    pub(crate) fn for_sequence(&self, stream: &std::sync::Arc<crate::driver::Stream>) -> Result<Self> {
        Ok(Self {
            graphs: std::array::from_fn(|_| None),
            paged_graphs: std::array::from_fn(|_| None),
            table: self.table.clone(),
            proposals: stream.alloc_zeros(VERIFY_MAX_WIDTH)?,
            metadata: stream.alloc_zeros(8 * VERIFY_MAX_WIDTH)?,
            receipt: stream.alloc_zeros(crate::schedule::verify_graph::RECEIPT_WORDS)?,
            builds: 0,
            replays: 0,
        })
    }
}

pub(crate) struct WholeDecode {
    pub(crate) graphs: [Option<DecodeGraph>; 4],
    pub(crate) enabled: bool,
    pub(crate) builds: u64,
    pub(crate) replays: u64,
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) verify: Option<VerifyBuffers>,
}

impl Default for WholeDecode {
    fn default() -> Self {
        Self {
            graphs: std::array::from_fn(|_| None),
            enabled: false,
            builds: 0,
            replays: 0,
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            verify: None,
        }
    }
}

impl Device {
    pub(crate) fn can_capture_whole_decode(&self) -> bool {
        self.whole_decode.enabled
            && self.wide.is_none()
            && !self.policy_armed()
            && !self.implants.has_persona()
            && match &self.weights {
                WeightStorage::Iq3 { backend, spill: None, .. } => {
                    backend.mode().uses_native(true, 1)
                }
                WeightStorage::Q4(cache) => cache
                    .resident
                    .iter()
                    .enumerate()
                    .all(|(i, s)| i == crate::model::EMBED_SET || s.is_some()),
                _ => false,
            }
    }

    /// The eager verifier also supports cold banks: routing, uploads and the
    /// expert kernels execute in order at each visit on the same stream.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn can_verify_native(&self) -> bool {
        self.wide.is_none()
            && match &self.weights {
                WeightStorage::Iq3 { backend, sets, .. } => {
                    matches!(backend.as_ref(), super::Iq3Backend::Native(_))
                        && sets[crate::model::OUTPUT_SET].is_some()
                }
                WeightStorage::Q4(cache) => cache
                    .resident
                    .iter()
                    .enumerate()
                    .all(|(i, s)| i == crate::model::EMBED_SET || s.is_some()),
            }
    }

    pub(crate) fn upload_whole_decode(
        &mut self,
        model: &RuntimeModel,
        token: u32,
        meta: [u32; 8],
    ) -> Result<[u32; 2]> {
        self.embedding.upload_step(&self.stream, model, token, meta)
    }

    pub(crate) fn clear_whole_decode(&mut self) -> Result<()> {
        let has_graph = self.whole_decode.graphs.iter().any(Option::is_some);
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        let has_graph = has_graph
            || self
                .whole_decode
                .verify
                .as_ref()
                .is_some_and(VerifyBuffers::has_graphs);
        if has_graph {
            self.stream.synchronize()?;
            self.whole_decode.graphs = std::array::from_fn(|_| None);
            #[cfg(all(feature = "rocm", feature = "iq3"))]
            if let Some(v) = &mut self.whole_decode.verify {
                v.clear_graphs();
            }
        }
        Ok(())
    }

    // Invalidate possibly-stale captured verify graphs: their packs bake the
    // journal row0 pointer of the Verify that captured them.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn drop_verify_graph(&mut self) -> Result<()> {
        if self
            .whole_decode
            .verify
            .as_ref()
            .is_some_and(VerifyBuffers::has_graphs)
        {
            self.stream.synchronize()?;
            if let Some(v) = &mut self.whole_decode.verify {
                v.clear_graphs();
            }
        }
        Ok(())
    }

    // Capture instantiate failed before any launch: drain captured state and
    // fall back to the eager body until the device can capture again.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn drain_whole_decode(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        self.whole_decode.graphs = std::array::from_fn(|_| None);
        if let Some(v) = &mut self.whole_decode.verify {
            v.clear_graphs();
        }
        self.whole_decode.enabled = false;
        Ok(())
    }

    // Drain in-flight verify replays and readbacks, then drop the executable
    // and its buffers. Call before dropping the Undo journal whose row0
    // pointer the captured graph baked in.
    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn release_verify(&mut self) -> Result<()> {
        if self.whole_decode.verify.is_some() {
            self.stream.synchronize()?;
            self.whole_decode.verify = None;
        }
        Ok(())
    }
}
