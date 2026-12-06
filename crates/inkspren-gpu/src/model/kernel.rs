//! The kernels the device binds by name. One list defines every id and the symbol it is
//! loaded by; the module tables, the launch sites and the optional-backend slots all
//! name these ids, so a kernel cannot be spelled one way at load and another at launch.

use crate::driver::Function;

macro_rules! kernels {
    ($($variant:ident => $name:literal),* $(,)?) => {
        #[repr(usize)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum KernelId {
            $($variant,)*
        }

        impl KernelId {
            /// Every kernel, whether or not this backend binds it.
            pub(crate) const ALL: &'static [Self] = &[$(Self::$variant),*];
            pub(crate) const COUNT: usize = Self::ALL.len();

            /// The exported symbol.
            pub(crate) const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)*
                }
            }
        }
    };
}

kernels! {
    // `state.module`
    Embed => "k_embed",
    EmbedIq4Xs => "k_embed_iq4_xs",
    EmbedBatch => "k_embed_batch",
    EmbedIq4XsBatch => "k_embed_iq4_xs_batch",
    Mix => "k_mix",
    CtrlApply => "k_ctrl_apply",
    Norm => "k_norm",
    Topk => "k_topk",
    TopkBatch => "k_topk_batch",
    GatherRoutes => "k_gather_routes",
    Argmax1 => "k_argmax1",
    Argmax2 => "k_argmax2",
    SampleCands1 => "k_sample_cands_stage1",
    SampleCands2 => "k_sample_cands_stage2",
    WholeArgmax2 => "k_whole_argmax2",
    DraftTap => "k_draft_tap",
    RingXfer => "k_ring_xfer",
    VerifyEmbed => "k_verify_embed",
    VerifyPack => "k_verify_pack",
    VerifyCollect => "k_verify_collect",

    // `matvec.module`
    Mv => "k_mv",
    FfnNormRouter => "k_ffn_norm_router",
    MvFfnCtrl => "k_mv_ffn_ctrl",
    MvQ8Proj => "k_mv_q8_proj",
    MvQ8Proj1r => "k_mv_q8_proj_1r",
    MvQkProj => "k_mv_qk_proj",
    VerifyQ5Head => "k_verify_q5_head",
    VerifyQ5HeadWide => "k_verify_q5_head_wide",
    MoePostChunk => "k_moe_post_chunk",
    MoePostPar => "k_moe_post_par",
    MoePostCs => "k_moe_post_cs",
    MoeGu => "k_moe_gu",
    QuantizeQ8Groups => "k_quantize_q8_groups",
    MoeGuQ8 => "k_moe_gu_q8",
    MoeDown => "k_moe_down",
    MoeDownQ8 => "k_moe_down_q8",
    MoeGuBatch => "k_moe_gu_batch",
    Q4RouteSparse => "k_q4_route_sparse",
    MoeDownBatch => "k_moe_down_batch",
    MoePostBatch => "k_moe_post_batch",
    MsMoePostChunk => "k_ms_moe_post_chunk",

    // `attention.module`
    Attn => "k_attn",
    AttnCombine => "k_attn_combine",
    WholeAttn => "k_whole_attn",
    WholeAttnCombine => "k_whole_attn_combine",
    AttnShared => "k_attn_shared",
    MsAttn => "k_ms_attn",
    MsAttnBatch => "k_ms_attn_batch",
    MsKvPrepareChunk => "k_ms_kv_prepare_chunk",
    MsAttnChunk => "k_ms_attn_chunk",

    // Fast generation modules
    CtrlNormB1 => "k_ctrl_norm_b1",
    CtrlNormRow => "k_ctrl_norm_row",
    CtrlPostNorm => "k_ctrl_post_norm",
    AttnPostChunk => "k_attn_post_chunk",
    MsAttnPostChunk => "k_ms_attn_post_chunk",
    AttnPostPar => "k_attn_post_par",
    AttnPostCs => "k_attn_post_cs",
    AttnCombineChunk => "k_attn_combine_chunk",
    FullKvPrepare => "k_full_kv_prepare",
    FullKvPreparePar => "k_full_kv_prepare_par",
    FullKvCsUpdate => "k_full_kv_cs_update",
    FullAttnChunk => "k_full_attn_chunk",
    SwaKvPrepare => "k_swa_kv_prepare",
    SwaKvPreparePar => "k_swa_kv_prepare_par",
    SwaKvCsUpdate => "k_swa_kv_cs_update",
    SwaAttnChunk => "k_swa_attn_chunk",
    SwaKvCommit => "k_swa_kv_commit",
    FullAttnTensor => "k_full_attn_tensor",
    SwaAttnTensor => "k_swa_attn_tensor",
    MvQ8Wmma => "k_mv_q8_wmma",
    QuantX8 => "k_quant_x_q8",
    MvQkWmma => "k_mv_qk_wmma",
    MixB1Attn => "k_mix_b1_attn",
    LoopcdReference => "k_loopcd_reference",
    LoopcdHidden => "k_loopcd_hidden",
    SteerL17Coda => "k_steer_l17_coda",

    // Hot expert staging (`matvec.module`, Fast Q4 only)
    MoeGuHot => "k_moe_gu_hot",
    MoeDownHot => "k_moe_down_hot",
    MoeGuBatchHot => "k_moe_gu_batch_hot",
    MoeDownBatchHot => "k_moe_down_batch_hot",

    // `wht_attention.module`
    WhtQuery => "k_wht_query",
    WhtComputeDcMean => "k_wht_compute_dc_mean",
    WhtComputeDcMeanArena => "k_wht_compute_dc_mean_arena",
    WhtImportPage => "k_wht_import_page",
    WhtImportSummary => "k_wht_import_summary",
    WhtRecentSave => "k_wht_recent_save",
    WhtRecentFinish => "k_wht_recent_finish",
    WhtAppendChunk => "k_wht_append_chunk",
    WhtPrepareAppendChunk => "k_wht_prepare_append_chunk",
    PagedKvCsUpdate => "k_paged_kv_cs_update",
    WhtFoldPages => "k_wht_fold_pages",
    WhtFoldPagesKv4 => "k_wht_fold_pages_kv4",
    WhtFoldPagesKv4Wmma => "k_wht_fold_pages_kv4_wmma",
    WhtFoldPagesKv4DecodeWmma => "k_wht_fold_pages_kv4_decode_wmma",
    WhtFoldPagesKv4IndependentWmma => "k_wht_fold_pages_kv4_independent_wmma",
    WhtMergeDecode => "k_wht_merge_decode",
    WhtFoldPagesKv4Independent => "k_wht_fold_pages_kv4_independent",
    WhtFetchUnion => "k_wht_fetch_union",
    WhtFetchUnionIndependent => "k_wht_fetch_union_independent",
    WhtMergePages => "k_wht_merge_pages",
    WhtSealChunk => "k_wht_seal_chunk",
    WhtSelect => "k_wht_select",
    WhtSelectIndependent => "k_wht_select_independent",
    WhtKExactScore => "k_wht_kexact_score",
    WhtKExactScoreIndependent => "k_wht_kexact_score_independent",
    WhtKExactTopk => "k_wht_kexact_topk",
    IndexerProjK => "k_indexer_proj_k",
    IndexerProjQ => "k_indexer_proj_q",
    IndexerScore => "k_indexer_score",
    IndexerScoreIndependent => "k_indexer_score_independent",
    IndexerTopk => "k_indexer_topk",
    IndexerTopkUnion => "k_indexer_topk_union",
    TapPackHk => "k_tap_pack_hk_f16",
    WhtCrossPass => "k_wht_cross_pass",
    WhtOrMask => "k_wht_or_mask",

    // Paged attention, FP16 and KV8
    PagedKvPrepare => "k_paged_kv_prepare",
    PagedKvPreparePrefix => "k_paged_kv_prepare_prefix",
    PagedAttnHistory => "k_paged_attn_history",
    PagedAttnCurrent => "k_paged_attn_current",
    PagedAttnFinish => "k_paged_attn_finish",
    PagedKvPack => "k_paged_kv_pack",
    PagedKvCommitRecent => "k_paged_kv_commit_recent",
    PagedPublish => "k_paged_publish",
    PagedAttnPages => "k_paged_attn_pages",
    PagedAttnMerge => "k_paged_attn_merge",
    PagedTensorHistory => "k_paged_tensor_history",
    PagedTensorCurrent => "k_paged_tensor_current",
    PagedAttnHistoryV8 => "k_paged_attn_history_v8",
    PagedAttnPagesV8 => "k_paged_attn_pages_v8",
    PagedSealV8 => "k_paged_seal_v8",
    PagedPublishV8 => "k_paged_publish_v8",
    PagedTensorHistoryV8 => "k_paged_tensor_history_v8",

    // Dense W4 verifier prefix modules
    AttnPostChunkPrefix => "k_attn_post_chunk_prefix",
    CommitConvPrefix => "k_commit_conv_prefix",
    Copy2dU16 => "k_copy_2d_u16",
    SwaKvPreparePrefix => "k_swa_kv_prepare_prefix",
    FullKvPreparePrefix => "k_full_kv_prepare_prefix",
    VerifyFullKvPrepare => "k_verify_full_kv_prepare",
    VerifyFullAttn => "k_verify_full_attn",
    VerifySwaKvPrepare => "k_verify_swa_kv_prepare",
    VerifySwaAttn => "k_verify_swa_attn",
    VerifySwaKvCommit => "k_verify_swa_kv_commit",
    VerifyAttnCombine => "k_verify_attn_combine",
    MoePostChunkPrefix => "k_moe_post_chunk_prefix",
}

impl KernelId {
    /// Paged-attention launches, which the scheduler's conformance tests count by shape.
    #[cfg(test)]
    pub(crate) const fn paged(self) -> bool {
        matches!(
            self,
            Self::PagedKvPrepare
                | Self::PagedAttnHistory
                | Self::PagedAttnCurrent
                | Self::PagedAttnFinish
                | Self::PagedKvPack
                | Self::PagedPublish
                | Self::PagedAttnPages
                | Self::PagedAttnMerge
                | Self::PagedTensorHistory
                | Self::PagedTensorCurrent
                | Self::PagedAttnHistoryV8
                | Self::PagedAttnPagesV8
                | Self::PagedSealV8
                | Self::PagedPublishV8
                | Self::PagedTensorHistoryV8
        )
    }
}

/// Bound kernel handles. A slot stays empty while its backend, module or encoding is
/// not loaded: `get` reports that, and `require` refuses to launch without it.
pub(crate) struct Kernels(Box<[Option<Function>; KernelId::COUNT]>);

impl Kernels {
    pub(crate) fn new() -> Self {
        Self(Box::new(std::array::from_fn(|_| None)))
    }

    pub(crate) fn get(&self, id: KernelId) -> Option<&Function> {
        self.0[id as usize].as_ref()
    }

    pub(crate) fn require(&self, id: KernelId) -> &Function {
        self.get(id)
            .unwrap_or_else(|| panic!("kernel {} is not loaded", id.name()))
    }

    pub(crate) fn bind(&mut self, id: KernelId, function: Function) {
        self.0[id as usize] = Some(function);
    }
}
