//! The command line as one typed tree.
//!
//! Figue derives everything from [`Cli`]: a help flag, the [`Command`] subcommand, and the shared
//! [`Settings`] as the single configuration root, so every setting is a flag, an `INKSPREN__FIELD`
//! environment variable, and a key of the optional JSONC file (`--cfg FILE`, else
//! `$XDG_CONFIG_HOME/inkspren/config.jsonc`), with the command line over the environment over the
//! file over the defaults declared here. Subcommand variants carry only the arguments that belong
//! to that command alone; those are flags only. Figue 4.0.5 cannot attach a short flag to a
//! configuration-root field, so shared settings spell their long names and nothing is rewritten on
//! the way in.

use facet::Facet;
use facet_error as error;
use figue::{self as args, Driver, DriverError, MockEnv};
use std::path::{Path, PathBuf};

use super::multistream::MultistreamArgs;
use super::policy::PolicyArgs;

/// The optional configuration file, relative to the XDG configuration home.
pub(crate) const CONFIG_FILE: &str = "inkspren/config.jsonc";

#[derive(Debug, Facet)]
#[repr(u8)]
pub(crate) enum Command {
    /// Stream a single prompt. Uses --model, --prompt/--file, --max-tokens, --ctx, --effort,
    /// --system, sampling options, --patch, --drafter, cache options, and --loopcd/--profile on
    /// GPU. Run `inkspren --help` for the full list.
    Run,
    /// Start an interactive multi-turn chat that keeps KV state between turns. Uses the same
    /// options as `run`, plus --local-slots and --reuse-prefix-tokens on GPU. Type `/reset` to
    /// clear the conversation.
    Chat,
    /// Start the loopback HTTP server: the Messages API on Linux (--port, --parking-*, --active-*,
    /// --admitted-requests, --output-buffer-kib, --tool-prefix-file), or the Multi-Stream WebUI on
    /// Metal (requires --adapter, plus --port, --max-kv, --temp, --seed, --top-k, --top-p,
    /// --silence-penalty).
    Serve,
    /// Run a greedy prefill and decode benchmark (--prompt/--file, --max-tokens defaults to 128,
    /// --ctx, --patch, cache options, --loopcd, --profile).
    Bench,
    /// Compare logits against a llama.cpp reference dump (--reference PREFIX, --model, --patch).
    Check,
    /// Evaluate a typed policy against JSONL input (see `inkspren policy --help`).
    Policy(#[facet(flatten)] PolicyArgs),
    /// Run Multi-Stream ticks: a JSONL tick script or WebUI on Linux (--tick-script, --base or
    /// --adapter, --webui), or a transcript runner on Metal (requires --adapter). Shared options:
    /// --adapter, --port, --max-kv, --max-ticks, --temp, --seed, --patch.
    #[cfg(any(
        all(target_os = "linux", feature = "rocm"),
        all(target_os = "macos", feature = "metal")
    ))]
    Multistream(#[facet(flatten)] MultistreamArgs),
    /// Run two local continuations from one shared prefix (see `inkspren fork-exact --help`).
    #[cfg(all(
        feature = "serve",
        all(feature = "rocm", feature = "iq3"),
        target_os = "linux"
    ))]
    ForkExact(#[facet(flatten)] super::fork_exact::ForkExactArgs),
    /// Work with pre-compiled IKV cartridges: inspect, pack, read, verify, check, task-bench,
    /// harness.
    Cartridge(#[facet(flatten)] super::cartridge::CartridgeArgs),
    /// Verify speculative drafting against exact target logits (Metal today; ROCm/CUDA pending).
    CheckSpec,
    /// Benchmark speculative decoding throughput (Metal today; ROCm/CUDA pending).
    BenchSpec,
    /// Benchmark Turbo decoding (WS3P / QuaRot dnQ4 / DSpark; Metal today; ROCm/CUDA pending).
    BenchTurbo,
    /// Verify LoopCD (Hidden / Logits / Adaptive) against reference (Metal today; ROCm/CUDA pending).
    CheckLoopcd,
    /// Calibrate LoopCD / weight-space `.ipatch` sidecar (Metal today; ROCm/CUDA pending).
    CalibrateLoopcd,
    /// Run mechanistic interpretability & L17-Coda effort-circuit diagnostics (Metal today; ROCm/CUDA pending).
    DiagMechinterp,
    /// Run Metal diagnostics: state, bw, kbench, kgemm, kmode, kmoe, kmoepf, kpeak, ksg, kvdump,
    /// kvprune, kvscreen, lazytest, prof, prof-pf, qclip, routes, vcost.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Debug(#[facet(flatten)] super::metal::DebugArgs),
    /// Metal: run shared or independent batch generation.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Batch(super::metal::BatchRunArgs),
    /// Metal: sweep batch prefill and decode throughput.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    BenchBatch(super::metal::BatchModeArgs),
    /// Metal: compare batch logits against a reference dump.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    CheckBatch(super::metal::BatchArgs),
    /// Metal: profile batch execution on the GPU.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    ProfBatch(super::metal::BatchModeArgs),
    /// Metal: run the batch kernel probe.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Kbatch,
    /// Metal: sweep SSD expert-offload policies.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    BenchOffload(super::metal::OffloadArgs),
    /// Metal: sweep MoE GEMM kernels.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    BenchMoeOpt(super::metal::BatchArgs),
    /// Metal: benchmark sparse 256K context paging.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(rename = "bench-256k")]
    Bench256k(super::metal::SparseBenchArgs),
    /// Metal: run needle retrieval over a local text corpus.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(rename = "needle-10m")]
    Needle10m(super::metal::NeedleArgs),
    /// Metal: run KV quantization and pruning ablations.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    KvProbe(super::metal::ProbeArgs),
    /// Metal: run the Zero-RoPE paste and KVCOMM sharing probe.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    KvShareProbe,
    /// Metal: check a persona adapter archive.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    PersonaCheck(super::metal::PersonaArgs),
    /// Metal: start the persona WebUI.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    PersonaServe(super::metal::PersonaServeArgs),
    /// Print this help message and exit.
    Help,
}

impl Command {
    pub(crate) fn as_str(&self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Chat => "chat",
            Self::Serve => "serve",
            Self::Bench => "bench",
            Self::Check => "check",
            Self::Policy(_) => "policy",
            #[cfg(any(
                all(target_os = "linux", feature = "rocm"),
                all(target_os = "macos", feature = "metal")
            ))]
            Self::Multistream(_) => "multistream",
            #[cfg(all(
                feature = "serve",
                all(feature = "rocm", feature = "iq3"),
                target_os = "linux"
            ))]
            Self::ForkExact(_) => "fork-exact",
            Self::Cartridge(args) => args.name(),
            Self::CheckSpec => "check-spec",
            Self::BenchSpec => "bench-spec",
            Self::BenchTurbo => "bench-turbo",
            Self::CheckLoopcd => "check-loopcd",
            Self::CalibrateLoopcd => "calibrate-loopcd",
            Self::DiagMechinterp => "diag-mechinterp",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Debug(_) => "debug",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Batch(_) => "batch",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::BenchBatch(_) => "bench-batch",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::CheckBatch(_) => "check-batch",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::ProfBatch(_) => "prof-batch",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Kbatch => "kbatch",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::BenchOffload(_) => "bench-offload",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::BenchMoeOpt(_) => "bench-moe-opt",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Bench256k(_) => "bench-256k",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Needle10m(_) => "needle-10m",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::KvProbe(_) => "kv-probe",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::KvShareProbe => "kv-share-probe",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::PersonaCheck(_) => "persona-check",
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::PersonaServe(_) => "persona-serve",
            Self::Help => "help",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet)]
#[repr(u8)]
pub(crate) enum DrafterChoice {
    #[facet(rename = "auto")]
    #[default]
    Auto,
    #[facet(rename = "dspark")]
    DSpark,
    #[facet(rename = "dflash2")]
    DFlash2,
    #[facet(rename = "off")]
    Off,
}

impl DrafterChoice {
    pub(crate) fn explicit(self) -> bool {
        matches!(self, Self::DSpark | Self::DFlash2)
    }
}

impl From<DrafterChoice> for inkspren_core::DrafterChoice {
    fn from(value: DrafterChoice) -> Self {
        match value {
            DrafterChoice::Auto => Self::Auto,
            DrafterChoice::DSpark => Self::DSpark,
            DrafterChoice::DFlash2 => Self::DFlash2,
            DrafterChoice::Off => Self::Off,
        }
    }
}

/// Generation guidance mode for the CLI (`hidden` or `off`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub(crate) enum GuidanceArg {
    Off,
    Hidden,
}

impl From<GuidanceArg> for inkspren_core::guidance::Guidance {
    fn from(value: GuidanceArg) -> Self {
        match value {
            GuidanceArg::Off => Self::Off,
            GuidanceArg::Hidden => Self::Hidden,
        }
    }
}

/// Execution profile of the GPU backends; Metal always dispatches its own kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub(crate) enum Profile {
    #[default]
    Fast,
    Reference,
    Ws3p,
}

impl From<Profile> for inkspren_core::GpuProfile {
    fn from(value: Profile) -> Self {
        match value {
            Profile::Fast => Self::Fast,
            Profile::Reference => Self::Reference,
            Profile::Ws3p => Self::Ws3p,
        }
    }
}

/// Lossy Full-attention K/V for the ROCm native IQ3 backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub(crate) enum Kv4 {
    Full,
    Sparse,
}

impl From<Kv4> for inkspren_core::Kv4Selection {
    fn from(value: Kv4) -> Self {
        match value {
            Kv4::Full => Self::Full,
            Kv4::Sparse => Self::Sparse,
        }
    }
}

/// WHT sparse summary index style for the ROCm KV4 pager.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub(crate) enum WhtStyleArg {
    Wht2,
    Quest,
    Wht4,
    #[default]
    Kexact,
}

impl From<WhtStyleArg> for inkspren_core::runtime::WhtStyle {
    fn from(value: WhtStyleArg) -> Self {
        match value {
            WhtStyleArg::Wht2 => Self::Wht2,
            WhtStyleArg::Quest => Self::Quest,
            WhtStyleArg::Wht4 => Self::Wht4,
            WhtStyleArg::Kexact => Self::Kexact,
        }
    }
}

/// Every setting shared by the inference commands. Doc comments are the help text; the defaults
/// are the lowest layer. Backend-specific meaning is decided by [`policy`], never by omission.
#[derive(Debug, Facet)]
pub(crate) struct Settings {
    /// Named checkpoint (auto, iq3, iq2, q4) or path to a local GGUF file. `auto` picks by free
    /// VRAM plus KV headroom (>=20 GiB: q4, >=13 GiB: iq3, >=10 GiB: iq2; below 10 GiB or unknown
    /// falls back to iq3 on IQ3 builds because iq3 currently has cold-bank staging, drafting, and
    /// growing KV4 while iq2 does not yet).
    #[facet(default = "auto")]
    pub(crate) model: String,
    /// Prompt text for run and bench.
    #[facet(default = "Write a haiku about the ocean.")]
    pub(crate) prompt: String,
    /// Read the prompt from a file instead of --prompt.
    #[facet(default)]
    pub(crate) file: Option<PathBuf>,
    /// Maximum new tokens to generate (omitted uses each command's default: 16384, bench 128, cartridge read 4096, serve: request).
    #[facet(default)]
    pub(crate) max_tokens: Option<usize>,
    /// Context limit in tokens (at least 64; omitted means no configured cap).
    #[facet(default)]
    pub(crate) ctx: Option<usize>,
    /// Reasoning effort: none, minimal, low, medium, high, xhigh, or a number in 0..0.99.
    #[facet(default = "high")]
    pub(crate) effort: String,
    /// System prompt text.
    #[facet(default)]
    pub(crate) system: String,
    /// Sampling temperature (omitted defaults to 1.0; 0 selects greedy decoding).
    #[facet(default)]
    pub(crate) temp: Option<f32>,
    /// Use greedy decoding (equivalent to --temp 0).
    #[facet(default)]
    pub(crate) greedy: bool,
    /// Nucleus sampling probability threshold (top-p).
    #[facet(default = 0.95f32)]
    pub(crate) top_p: f32,
    /// Maximum candidate tokens considered during sampling (top-k).
    #[facet(default = 64)]
    pub(crate) top_k: usize,
    /// Random seed for sampling (0 draws a seed from the system clock).
    #[facet(default)]
    pub(crate) seed: u64,
    /// Hide the model's reasoning stream from output.
    #[facet(default)]
    pub(crate) hide_thinking: bool,
    /// Skip the chat template and print special tokens verbatim.
    #[facet(default)]
    pub(crate) raw: bool,
    /// Suppress generated token output.
    #[facet(default)]
    pub(crate) quiet: bool,
    /// Path prefix for a llama.cpp reference logit dump (used by `check`).
    #[facet(default)]
    pub(crate) reference: String,
    /// Speculative drafter: auto, dspark, dflash2, or off (dspark/dflash2 need the ROCm IQ3 backend).
    #[facet(default)]
    pub(crate) drafter: DrafterChoice,
    /// Use a lossy 8-bit KV cache from token zero (halves KV memory, not exact).
    #[facet(default)]
    pub(crate) kv8: bool,
    /// Keep half of the exact KV cache in RAM and the older half in a temporary file (Metal).
    #[facet(default)]
    pub(crate) kv_disk: bool,
    /// Generation guidance mode: hidden or off (GPU backends).
    #[facet(default)]
    pub(crate) loopcd: Option<GuidanceArg>,
    /// Execution profile: fast or reference (GPU backends).
    #[facet(default)]
    pub(crate) profile: Option<Profile>,
    /// Allow compressing older GPU value pages to lossy 8-bit before spilling to RAM (GPU run/chat/serve).
    #[facet(default)]
    pub(crate) kv_v8_on_spill: bool,
    /// Use lossy 4-bit full-attention KV from token zero while keeping sliding-window KV in FP16 (ROCm IQ3 run).
    #[facet(default)]
    pub(crate) kv4: Option<Kv4>,
    /// Keep exact FP16 KV storage at all context lengths, even when paging to RAM or disk (ROCm).
    #[facet(default)]
    pub(crate) kv_exact: bool,
    /// Enable up to four named, RAM-backed chat slots (GPU chat).
    #[facet(default)]
    pub(crate) local_slots: bool,
    /// Save this many prefix tokens across /reuse calls; must be a positive multiple of 16 (GPU chat).
    #[facet(default)]
    pub(crate) reuse_prefix_tokens: Option<usize>,
    /// IP address to bind the Messages server to (default 127.0.0.1; e.g. 172.17.0.1 or 0.0.0.0; Linux serve).
    #[facet(default)]
    pub(crate) host: Option<String>,
    /// TCP port to listen on; 0 picks a free port (omitted defaults to 8899 for Messages or 8765 for a WebUI).
    #[facet(default)]
    pub(crate) port: Option<u16>,
    /// Path to a Multi-Stream adapter (.imsa); required by `serve` and `multistream` on Metal.
    #[facet(default)]
    pub(crate) adapter: Option<PathBuf>,
    /// Maximum non-silent keys in the shared Multi-Stream KV cache.
    #[facet(default = 4096)]
    pub(crate) max_kv: usize,
    /// Maximum Multi-Stream ticks (script limit on Linux, WebUI run length on Metal).
    #[facet(default)]
    pub(crate) max_ticks: Option<u32>,
    /// Penalty applied to silence tokens in the Multi-Stream WebUI.
    #[facet(default = 0.0f32)]
    pub(crate) silence_penalty: f32,
    /// Total host RAM budget for saved checkpoints in MiB; 0 disables reuse (Linux serve).
    #[facet(default = 512)]
    pub(crate) parking_ram_mib: u64,
    /// Maximum saved checkpoints to keep, up to 64 (Linux serve).
    #[facet(default = 8)]
    pub(crate) parking_sessions: usize,
    /// Release idle GPU KV memory after this many seconds; 0 keeps it allocated (Linux serve).
    #[facet(default = 60)]
    pub(crate) parking_device_after: u64,
    /// Directory for anonymous temporary checkpoints on disk (Linux serve).
    #[facet(default)]
    pub(crate) parking_disk: Option<PathBuf>,
    /// Total disk budget for temporary checkpoints in MiB (Linux serve).
    #[facet(default = 2048)]
    pub(crate) parking_disk_mib: u64,
    /// Move checkpoints to disk after this many idle seconds, or under RAM pressure (Linux serve).
    #[facet(default = 900)]
    pub(crate) parking_disk_after: u64,
    /// Maximum concurrent live requests; 1 selects serial mode (Linux serve).
    #[facet(default = 3)]
    pub(crate) active_requests: usize,
    /// Combined KV and state budget for overlapping requests in MiB (Linux serve).
    #[facet(default = 2048)]
    pub(crate) active_kv_mib: usize,
    /// Cap total live GPU KV and state in MiB; defaults to available VRAM headroom (Linux serve).
    #[facet(default)]
    pub(crate) active_device_kv_mib: Option<usize>,
    /// Maximum total active plus waiting HTTP requests in concurrent mode (Linux serve).
    #[facet(default = 8)]
    pub(crate) admitted_requests: usize,
    /// Maximum queued response text per request in KiB in concurrent mode (Linux serve).
    #[facet(default = 64)]
    pub(crate) output_buffer_kib: usize,
    /// Periodic stderr telemetry interval in seconds during long prefill/decode; 0 disables (Linux serve).
    #[facet(default = 5)]
    pub(crate) serve_progress_secs: u64,
    /// Stream decoded model thinking, text, and tool tokens live to stderr (Linux serve).
    #[facet(default)]
    pub(crate) serve_log_tokens: bool,
    /// Emit per-quantum scheduler telemetry to stderr (Linux serve).
    #[facet(default)]
    pub(crate) serve_trace: bool,
    /// Fail with HTTP 500 on malformed tool-call JSON instead of repairing or falling back to text (Linux serve).
    #[facet(default)]
    pub(crate) strict_tool_json: bool,
    /// Closed-loop loop-break strength: 0=off, 1=L17 sensor only, 2=default (+CycleEscape-512->TOP16), 3=opt-in (+2nd-trigger cycle-token ban).
    #[facet(default = 2)]
    pub(crate) loop_break: u8,
    /// Patches applied before the `--patch` repeats, in order; `off` in either resets all
    /// (config file array or `INKSPREN__PATCHES` list; the command line spells them `--patch`).
    #[facet(default)]
    pub(crate) patches: Vec<String>,
    /// File snapshots authorized for idle tool-prefix preparation until a `--tool-prefix-file`
    /// repeat replaces them (Linux serve; config file array or `INKSPREN__TOOL_PREFIX_FILES`).
    #[facet(default)]
    pub(crate) tool_prefix_files: Vec<PathBuf>,
    /// Pre-indexed `.ikv` cartridge directories or files to mount/splice during serve prefill.
    #[facet(default)]
    pub(crate) cartridge_dirs: Vec<PathBuf>,
    /// Minimum contiguous token span length to splice from a pre-indexed cartridge (default 128).
    #[facet(default = 128)]
    pub(crate) cartridge_min_tokens: usize,
    /// Trailing tokens of each spliced span to prefill normally for SWA/conv warmup (default 0).
    #[facet(default)]
    pub(crate) cartridge_warm_tail: usize,
    /// Enable or disable the fast preset (WS3P + DSpark + L17-Coda; Metal today; ROCm/CUDA pending).
    #[facet(default)]
    pub(crate) fast: Option<bool>,
    /// Repack MoE down-projection weights to Q4_0 on GPU (Metal today; ROCm/CUDA pending).
    #[facet(default)]
    pub(crate) dn_q4: bool,
    /// Apply QuaRot WHT-32 rotation when repacking MoE down-projection weights to Q4_0.
    #[facet(default)]
    pub(crate) dn_q4_wht: bool,
    /// Path to a calibrated weight-space `.ipatch` sidecar file (Metal today; ROCm/CUDA pending).
    #[facet(default)]
    pub(crate) ws_patch: Option<PathBuf>,
    /// Override recurrent loop pass count (1..=3; Metal today; ROCm/CUDA pending).
    #[facet(default)]
    pub(crate) n_pass: Option<usize>,
    /// WHT sparse summary index style: kexact (default), wht2, quest, or wht4 (ROCm).
    #[facet(default)]
    pub(crate) wht_style: WhtStyleArg,
    /// WHT sparse top-K far pages per query group (1..=128, default 64; ROCm).
    #[facet(default = 64)]
    pub(crate) wht_top: usize,
    /// Optional decode-only override for WHT sparse top-K pages (1..=128; ROCm).
    #[facet(default)]
    pub(crate) wht_decode_top: Option<usize>,
    /// Additive chronological stratification buckets for kexact top-K (0..=64, default 16; ROCm).
    #[facet(default = 16)]
    pub(crate) wht_stratify: u32,
    /// Fold unselected far-page centroids into attention (default false; ROCm).
    #[facet(default)]
    pub(crate) wht_centroid: Option<bool>,
    /// Subtract per-(visit, kv_head) DC key mean before WHT packing (default false; ROCm).
    #[facet(default)]
    pub(crate) wht_dc_mean: bool,
    /// GPU cold-page cache capacity in pages (64..=32768; ROCm).
    #[facet(default)]
    pub(crate) wht_cold_cache_pages: Option<usize>,
    /// Store V-only pages (66 KiB) in GPU cold cache when using kexact (default true; ROCm).
    #[facet(default)]
    pub(crate) wht_v_only_cache: Option<bool>,
    /// Dual-stream async DMA staging for dense full-kv4 cold fetches (ROCm).
    #[facet(default)]
    pub(crate) wht_cold_async_dma: bool,
    /// Adaptive decode top-K broadening on loop-sensor triggers (ROCm).
    #[facet(default)]
    pub(crate) wht_adaptive_top: bool,
    /// Maximum top-K pages for adaptive broadening (default 256; ROCm).
    #[facet(default = 256)]
    pub(crate) wht_adaptive_max_top: usize,
    /// Cross-pass consensus page pinning minimum votes (0 = off; ROCm).
    #[facet(default)]
    pub(crate) wht_cross_pass_pin: u32,
    /// Path to distilled Lightning Indexer weights (.safetensors; ROCm).
    #[facet(default)]
    pub(crate) indexer_path: Option<PathBuf>,
    /// Hybrid WHT4 + indexer top-K page union count (0 = off; ROCm).
    #[facet(default)]
    pub(crate) indexer_hybrid_top: usize,
    /// Directory to dump indexer distillation tap shards (ROCm).
    #[facet(default)]
    pub(crate) indexer_tap_dir: Option<PathBuf>,
    /// Number of queries sampled per indexer tap shard (default 128; ROCm).
    #[facet(default = 128)]
    pub(crate) indexer_tap_queries: usize,
    /// Enable CPU Salsa exact-K oracle alongside sparse selection (ROCm).
    #[facet(default)]
    pub(crate) salsa_oracle: bool,
    /// Top-K pages returned by the CPU Salsa oracle (default 24; ROCm).
    #[facet(default = 24)]
    pub(crate) salsa_oracle_top: usize,
    /// CPU worker threads for the Salsa oracle (default 6; ROCm).
    #[facet(default = 6)]
    pub(crate) salsa_oracle_threads: usize,
    /// Cap wide prefill batch width (e.g. 1536, 2048; ROCm).
    #[facet(default)]
    pub(crate) max_wide_width: Option<usize>,
    /// Cap resident GPU weight budget in MiB for MoE expert spilling (ROCm).
    #[facet(default)]
    pub(crate) weight_budget_mib: Option<usize>,
    /// Per-expert GPU hot-cache slots for spilled MoE banks (0 = off; ROCm).
    #[facet(default)]
    pub(crate) expert_hot_slots: usize,
    /// Async double-buffered layer prefetch for spilled MoE banks (ROCm).
    #[facet(default)]
    pub(crate) expert_prefetch: bool,
    /// JSONL output path for loop-sensor diagnostic telemetry (ROCm).
    #[facet(default)]
    pub(crate) loop_diag: Option<PathBuf>,
    /// Emit loop-diag telemetry every N decode steps (default 8; ROCm).
    #[facet(default = 8)]
    pub(crate) loop_diag_every: usize,
}

/// Native inference engine for Thinking Machines' Inkling 2 Mini.
#[derive(Debug, Facet)]
pub(crate) struct Cli {
    /// Print this help message and exit.
    #[facet(args::named, args::short = 'h', args::help, default)]
    help: bool,
    #[facet(args::subcommand)]
    command: Command,
    /// Attach a runtime patch or implant (repeatable: loop-escape, loopcd, policy:<path>, off, ...).
    #[facet(args::named, default)]
    pub(crate) patch: Vec<String>,
    /// Disable default runtime patches such as loop-escape.
    #[facet(args::named, default)]
    pub(crate) no_patch: bool,
    /// Register a file snapshot for idle tool-prefix checkpoint preparation (Linux serve, repeatable).
    #[facet(args::named, default)]
    pub(crate) tool_prefix_file: Vec<PathBuf>,
    /// Register a directory or `.ikv` file of pre-indexed cartridges for serve splicing (Linux serve, repeatable).
    #[facet(args::named, default)]
    pub(crate) cartridge_dir: Vec<PathBuf>,
    #[facet(args::config, args::env_prefix = "INKSPREN")]
    #[facet(flatten)]
    pub(crate) cfg: Settings,
}

/// Where a setting came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Origin {
    File,
    Env,
    Cli,
}

impl Origin {
    pub(crate) fn describe(self) -> &'static str {
        match self {
            Self::File => "config.jsonc",
            Self::Env => "environment",
            Self::Cli => "command line",
        }
    }
}

/// What `parse` hands back: the typed command line, plus where each setting came from.
#[derive(Debug)]
pub(crate) struct Parsed {
    pub(crate) command: Command,
    pub(crate) patch: Vec<String>,
    pub(crate) no_patch: bool,
    pub(crate) tool_prefix_file: Vec<PathBuf>,
    pub(crate) cartridge_dir: Vec<PathBuf>,
    pub(crate) startup: Settings,
    /// The setting layers that were read, lowest priority first: file, environment, command line.
    layers: [Option<figue::ConfigValue>; 3],
}

impl Parsed {
    fn layer<'a>(&'a self, field: &'a str) -> impl Iterator<Item = (usize, &'a figue::ConfigValue)> + 'a {
        self.layers.iter().enumerate().filter_map(move |(index, layer)| {
            layer
                .as_ref()
                .and_then(|layer| layer.get_by_path(&vec!["cfg".to_string(), field.to_string()]))
                .map(|value| (index, value))
        })
    }

    /// The origin of an explicitly set setting, `None` when it keeps its default. The root lists
    /// (`patch`, `tool_prefix_file`) live beside the settings in the command-line layer.
    pub(crate) fn origin(&self, field: &str) -> Option<Origin> {
        if let Some((index, _)) = self.layer(field).max_by_key(|(index, _)| *index) {
            return Some([Origin::File, Origin::Env, Origin::Cli][index]);
        }
        self.layers[2]
            .as_ref()
            .filter(|cli| cli.get_by_path(&vec![field.to_string()]).is_some())
            .map(|_| Origin::Cli)
    }

    /// The text of an explicitly set setting as its highest layer wrote it.
    pub(crate) fn startup_field_value(&self, field: &str) -> Option<String> {
        self.layer(field)
            .max_by_key(|(index, _)| *index)
            .map(|(_, value)| match value {
                figue::ConfigValue::String(text) => text.value.clone(),
                figue::ConfigValue::Bool(flag) => flag.value.to_string(),
                figue::ConfigValue::Integer(number) => number.value.to_string(),
                _ => String::new(),
            })
    }

    /// Where in its layer `field` was written, in the order the layer was read; ties are impossible.
    fn position(&self, field: &str) -> usize {
        self.layer(field)
            .find_map(|(index, _)| {
                let object = self.layers[index].as_ref()?.get_by_path(&vec!["cfg".to_string()])?;
                let figue::ConfigValue::Object(object) = object else { return None };
                object.value.keys().position(|key| key == field)
            })
            .unwrap_or(usize::MAX)
    }

    /// The temperature to run with. `--greedy` means 0; when both it and `--temp` are set, the
    /// one from the higher layer wins and, within one layer, the one written last.
    pub(crate) fn temperature(&self, default: f32) -> f32 {
        match (self.startup.greedy, self.startup.temp) {
            (false, temp) => temp.unwrap_or(default),
            (true, None) => 0.0,
            (true, Some(temp)) => match self.origin("greedy").cmp(&self.origin("temp")) {
                std::cmp::Ordering::Greater => 0.0,
                std::cmp::Ordering::Less => temp,
                std::cmp::Ordering::Equal if self.position("greedy") > self.position("temp") => 0.0,
                std::cmp::Ordering::Equal => temp,
            },
        }
    }

    /// Whether the prompt comes from `--file` rather than `--prompt`: when both are set, the one
    /// from the higher layer wins and, within one layer, the one written last.
    pub(crate) fn prompt_from_file(&self) -> bool {
        match self.origin("file").cmp(&self.origin("prompt")) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => self.origin("file").is_some() && self.position("file") > self.position("prompt"),
        }
    }
}

/// The execution backend a setting reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum Backend {
    Metal,
    Rocm,
    Cuda,
}

impl Backend {
    pub(crate) fn current() -> Self {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            Self::Metal
        }
        #[cfg(all(target_os = "linux", feature = "rocm"))]
        {
            Self::Rocm
        }
        #[cfg(all(target_os = "linux", not(feature = "rocm"), feature = "cuda"))]
        {
            Self::Cuda
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Metal => "Metal",
            Self::Rocm => "ROCm",
            Self::Cuda => "CUDA",
        }
    }
}

impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Every setting field name in declaration order, derived directly from [`Settings`]'s [`Facet`] shape.
pub(crate) fn setting_fields() -> impl Iterator<Item = &'static str> {
    let facet::Type::User(facet::UserType::Struct(s)) = <Settings as facet::Facet>::SHAPE.ty else {
        unreachable!("Settings is a struct")
    };
    s.fields.iter().map(|f| f.name)
}

/// The fallback that applies when a backend ignores a setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fallback {
    NativeGuidance,
    NativeKernels,
    MessagesHasNoAdapter,
    MessagesBudgets,
    MessagesSerial,
    MessagesSamplesPerRequest,
    WebuiPaused,
    WebuiNoScheduler,
    PromptDrivenTicks,
    AdapterLayout,
    MetalDevice,
    GpuPagerTiers,
    CudaNeverMigrates,
    MaxKvIsTheKeyCache,
    BrowserSuppliesInputs,
    AdapterFramesPrompt,
    CartridgeAction(&'static str),
}

impl std::fmt::Display for Fallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NativeGuidance => "Metal runs its native hidden guidance",
            Self::NativeKernels => "using the native Metal kernel selection",
            Self::MessagesHasNoAdapter => "the Messages service has no Multi-Stream adapter",
            Self::MessagesBudgets => "KV capacity follows --ctx and the concurrency budgets",
            Self::MessagesSerial => "the Messages service runs one request at a time",
            Self::MessagesSamplesPerRequest => "the Messages service samples per request",
            Self::WebuiPaused => "the WebUI starts paused; the browser controls ticks",
            Self::WebuiNoScheduler => "the loopback Multi-Stream WebUI has no Messages request scheduler or checkpoint parking",
            Self::PromptDrivenTicks => "using the prompt-driven Metal tick runner",
            Self::AdapterLayout => "the adapter declares its layout and arithmetic",
            Self::MetalDevice => "Metal selects the device",
            Self::GpuPagerTiers => "the GPU pager keeps exact K/V in its own host and file tiers (--parking-disk DIR for serve)",
            Self::CudaNeverMigrates => "CUDA never migrates KV, so the cache is exact regardless",
            Self::MaxKvIsTheKeyCache => "the Multi-Stream engine uses --max-kv for its shared key cache",
            Self::BrowserSuppliesInputs => "the browser supplies the channel inputs",
            Self::AdapterFramesPrompt => "the adapter frames the prompt; the chat template is not applied",
            Self::CartridgeAction(action) => return write!(f, "that cartridge action ({action}) does not use it"),
        })
    }
}

/// What a backend does with an explicitly set setting it has no use for: the fallback that
/// applies instead. `None` means the backend uses the setting (or rejects it, see [`unsupported`]).
pub(crate) fn ignored(setting: &str, backend: Backend, command: &str) -> Option<Fallback> {
    match (backend, setting, command) {
        (Backend::Metal, "loopcd" | "loop_break", _) => Some(Fallback::NativeGuidance),
        (Backend::Metal, "profile", _) => Some(Fallback::NativeKernels),
        (Backend::Metal, "kv_exact", _) => None, // rejected by `unsupported`: exactness is not negotiable
        (_, "adapter", "serve") if backend != Backend::Metal => Some(Fallback::MessagesHasNoAdapter),
        (_, "max_kv", "serve") if backend != Backend::Metal => Some(Fallback::MessagesBudgets),
        (_, "max_ticks", "serve") if backend != Backend::Metal => Some(Fallback::MessagesSerial),
        (_, "silence_penalty", "serve") if backend != Backend::Metal => Some(Fallback::MessagesSamplesPerRequest),
        (Backend::Metal, "max_tokens" | "max_ticks", "serve") => Some(Fallback::WebuiPaused),
        (Backend::Metal, "host" | "parking_ram_mib" | "parking_sessions" | "parking_device_after" | "parking_disk"
            | "parking_disk_mib" | "parking_disk_after" | "active_requests" | "active_kv_mib"
            | "active_device_kv_mib" | "admitted_requests" | "output_buffer_kib"
            | "serve_progress_secs" | "serve_log_tokens" | "serve_trace" | "strict_tool_json" | "tool_prefix_files"
            | "cartridge_dirs" | "cartridge_min_tokens" | "cartridge_warm_tail", "serve") => Some(Fallback::WebuiNoScheduler),
        (Backend::Metal, "tick_script", "multistream") => Some(Fallback::PromptDrivenTicks),
        (Backend::Metal, "layout" | "scheduling", "multistream") => Some(Fallback::AdapterLayout),
        (Backend::Metal, "device", "multistream") => Some(Fallback::MetalDevice),
        (Backend::Metal, "ctx", "serve" | "multistream") => Some(Fallback::MaxKvIsTheKeyCache),
        (Backend::Metal, "prompt" | "file" | "system" | "effort", "serve") => Some(Fallback::BrowserSuppliesInputs),
        (Backend::Metal, "system" | "effort", "multistream") => Some(Fallback::AdapterFramesPrompt),
        (Backend::Rocm | Backend::Cuda, "kv_disk", _) => Some(Fallback::GpuPagerTiers),
        (Backend::Cuda, "kv_exact", _) => Some(Fallback::CudaNeverMigrates),
        _ => None,
    }
}

/// An explicitly set setting the backend ignores, with everything the warning names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IgnoredSetting {
    pub(crate) setting: &'static str,
    pub(crate) origin: Origin,
    pub(crate) backend: Backend,
    pub(crate) fallback: Fallback,
}

impl IgnoredSetting {
    /// The option as it was given.
    fn option(&self) -> String {
        match self.origin {
            Origin::Cli => format!("--{}", self.setting.replace('_', "-")),
            Origin::Env => format!("INKSPREN__{}", self.setting.to_uppercase()),
            Origin::File => self.setting.to_string(),
        }
    }
}

impl std::fmt::Display for IgnoredSetting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.fallback {
            Fallback::CartridgeAction(action) => write!(
                f,
                "[inkspren] {} ({}) is ignored by cartridge {action}; {}",
                self.option(),
                self.origin.describe(),
                self.fallback
            ),
            _ => write!(f, "[inkspren] {} ({}) is ignored on {}; {}", self.option(), self.origin.describe(), self.backend, self.fallback),
        }
    }
}

/// A request a backend must refuse rather than quietly not honour: exactness guarantees,
/// semantic modes, and every command or value rule. One variant per rule; tests match on it.
#[derive(Debug, PartialEq, Eq, facet::Facet)]
#[repr(u8)]
#[facet(derive(Error))]
pub(crate) enum UsageError {
    /// --{flag} is only supported by {commands}
    CommandScope {
        flag: smol_str::SmolStr,
        commands: &'static str,
    },
    /// --{flag} is not supported by serve
    ServeGenerationFlag { flag: &'static str },
    /// --ctx must be an integer of at least 64 tokens
    CtxMinimum,
    /// --local-slots is only supported by native GPU chat
    LocalSlotsBackend,
    /// --reuse-prefix-tokens is only supported by native GPU chat
    ReusePrefixBackend,
    /// --reuse-prefix-tokens expects a positive multiple of 16
    ReusePrefixMultiple,
    /// --local-slots cannot be combined with --reuse-prefix-tokens
    SlotsAndReuse,
    /// --reuse-prefix-tokens must be less than the context cap ({cap})
    ReusePrefixCap { cap: usize },
    /// --kv8 and --kv-disk are mutually exclusive
    Kv8AndKvDisk,
    /// --profile requires a native GPU inference command
    ProfileCommand,
    /// --kv-v8-on-spill is only supported by run, chat, and serve
    SpillFlagCommand,
    /// --kv-exact is only supported by run, chat, and serve
    ExactFlagCommand,
    /// --kv-exact cannot be combined with lossy cache options
    ExactWithLossy,
    /// --loopcd hidden requires ROCm run, chat, or serve
    LoopcdCommand,
    /// native drafters are available for run, chat, serve, and ROCm cartridge read
    DrafterCommand,
    /// --active-requests cannot exceed --admitted-requests
    ActiveExceedsAdmitted,
    /// {flag} expects a value from 1 to {maximum}
    Range { flag: &'static str, maximum: usize },
    /// --active-device-kv-mib expects a nonzero capacity in MiB
    DeviceKvCapacity,
    /// --{flag} is a GPU pager option; Metal's cache is exact and has no pager
    PagerOptionOnMetal { flag: smol_str::SmolStr },
    /// --kv4 requires the ROCm native IQ3 backend
    Kv4Backend,
    /// --{flag} is a GPU chat mode
    GpuChatMode { flag: smol_str::SmolStr },
    /// --drafter {value} requires an x86_64 Linux ROCm IQ3 build; use --drafter off
    DrafterBackend { value: smol_str::SmolStr },
    /// --max-kv must be a positive number of keys
    MaxKvPositive,
    /// --max-ticks must be a positive tick count
    MaxTicksPositive,
    /// --base and --adapter are exclusive
    BaseAndAdapter,
    /// --layout is only supported with --base; the adapter declares its layout
    LayoutWithoutBase,
    /// one of --adapter PATH or --base is required
    AdapterOrBaseRequired,
    /// --adapter PATH is required on Metal
    AdapterRequired,
    /// --model PATH is required by Metal serve and the release modes
    MetalModelRequired,
    /// pass --reference or -m MODEL
    PolicyMode,
    /// --reference and -m MODEL are exclusive
    PolicyModeExclusive,
    /// {feature} is not yet implemented on {backend}
    NotYetImplementedOnBackend {
        feature: smol_str::SmolStr,
        backend: &'static str,
    },
    /// {message}
    Message { message: smol_str::SmolStr },
}

impl UsageError {
    /// The flag spelling of a setting field.
    pub(crate) fn flag(setting: &str) -> smol_str::SmolStr {
        setting.replace('_', "-").into()
    }
}

impl From<String> for UsageError {
    fn from(message: String) -> Self {
        Self::Message {
            message: message.into(),
        }
    }
}

impl From<&'static str> for UsageError {
    fn from(message: &'static str) -> Self {
        Self::Message {
            message: message.into(),
        }
    }
}

/// Requests a backend must refuse rather than quietly not honour.
pub(crate) fn unsupported(setting: &str, backend: Backend, value: &str) -> Option<UsageError> {
    match (backend, setting) {
        (Backend::Metal, "kv_v8_on_spill" | "kv_exact") => Some(UsageError::PagerOptionOnMetal { flag: UsageError::flag(setting) }),
        (Backend::Metal | Backend::Cuda, "kv4") => Some(UsageError::Kv4Backend),
        (Backend::Metal, "local_slots" | "reuse_prefix_tokens") => Some(UsageError::GpuChatMode { flag: UsageError::flag(setting) }),
        (
            Backend::Rocm | Backend::Cuda,
            "fast" | "dn_q4" | "dn_q4_wht" | "ws_patch" | "n_pass",
        ) => Some(UsageError::NotYetImplementedOnBackend {
            feature: format!("--{}", UsageError::flag(setting)).into(),
            backend: backend.name(),
        }),
        (_, "drafter") if value == "dspark" => {
            if backend == Backend::Metal || (backend == Backend::Rocm && cfg!(all(feature = "rocm", feature = "iq3"))) {
                None
            } else {
                Some(UsageError::DrafterBackend { value: value.into() })
            }
        }
        (_, "drafter") if value == "dflash2" => {
            if backend == Backend::Rocm && cfg!(all(feature = "rocm", feature = "iq3")) {
                None
            } else {
                Some(UsageError::DrafterBackend { value: value.into() })
            }
        }
        _ => None,
    }
}

/// Failures after the layers were accepted: a model or file could not be resolved.
#[derive(Debug, facet::Facet)]
#[repr(u8)]
#[facet(derive(Error))]
pub(crate) enum StartupError {
    /// failed to read prompt file `{path}`
    PromptFile {
        path: smol_str::SmolStr,
        #[facet(opaque)]
        #[facet(error::source)]
        source: std::io::Error,
    },
    /// command-line arguments must be valid UTF-8
    NonUtf8Args,
    /// unknown command; use inkspren help
    UnknownCommand,
    /// serve requires building with the serve feature
    ServeNeedsFeature,
    /// a native drafter requires a Linux ROCm IQ3 build; use --drafter off
    DrafterBackendBuild,
    /// target GGUF path is not UTF-8
    NonUtf8ModelPath,
    /// failed to resolve model asset
    Asset {
        #[facet(opaque)]
        #[facet(error::source)]
        source: std::io::Error,
    },
    /// the failure was already reported on stderr; exit nonzero without repeating it
    Reported,
}

/// Why parsing stopped before producing a [`Parsed`].
#[derive(Debug)]
pub(crate) enum ParseError {
    /// `--help` or no command at all: figue's help for the requested scope, printed, exit 0.
    Help(String),
    /// A required argument is missing; the rendered diagnostics go to stderr, exit code 2.
    Missing(String),
    /// An invalid invocation; the rendered diagnostics are meant for stderr, exit code 2.
    Usage(String),
    /// Anything else that stopped the configured layers from being read.
    Other(String),
}

/// The directory holding [`CONFIG_FILE`] when the XDG convention applies.
pub(crate) fn xdg_config_home() -> Option<PathBuf> {
    std::env::var_os("XDG_CONFIG_HOME")
        .filter(|dir| Path::new(dir).is_absolute())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
}

/// How the layers and the backend policy behave, shown under every help.
const DESCRIPTION: &str = "Options come from four layers, highest priority first: command-line \
     flags, INKSPREN__<FIELD> environment variables in SCREAMING_SNAKE_CASE (escape a literal \
     comma as `\\,`), a JSONC config file (--cfg FILE or $XDG_CONFIG_HOME/inkspren/config.jsonc), \
     and the built-in defaults below. Passing a missing --cfg file is an error, while the default \
     XDG file is optional. Higher layers replace lower values as a whole. If you set an option \
     that the current backend does not use, inkspren warns once on stderr with the fallback it \
     chose; if an option would change numerical exactness, inkspren exits with an error instead.";

/// Help for the whole command line, rendered from the same schema that parses it.
pub(crate) fn help_text() -> String {
    figue::generate_help::<Cli>(&args::HelpConfig {
        program_name: Some("inkspren".into()),
        version: None,
        description: Some(DESCRIPTION.to_string()),
        width: 80,
    })
}

/// Parse the command line against the environment and the optional config file.
///
/// `None` reads the process environment and looks for no default file; tests pass a [`MockEnv`]
/// and a temporary directory so nothing leaks in from the machine running them.
pub(crate) fn parse(
    argv: impl IntoIterator<Item = String>,
    env: Option<MockEnv>,
    config_home: Option<PathBuf>,
) -> Result<Parsed, ParseError> {
    let builder = args::builder::<Cli>()
        .map_err(|error| ParseError::Other(error.to_string()))?
        .cli(|cli| cli.args(argv))
        .env(|env_layer| {
            let env_layer = env_layer.strict();
            match env {
                Some(env) => env_layer.source(env),
                None => env_layer,
            }
        })
        .help(|help| help.program_name("inkspren").description(DESCRIPTION))
        .file(|file| {
            let file = file.format(args::JsoncFormat).strict();
            match config_home.and_then(|dir| dir.join(CONFIG_FILE).into_os_string().into_string().ok()) {
                Some(path) => file.default_paths([path]),
                None => file,
            }
        })
        .build();
    match Driver::new(builder).run().into_result() {
        Ok(output) => {
            output.print_warnings();
            let report = output.report;
            let layers = report.layers;
            Ok(Parsed {
                command: output.value.command,
                patch: output.value.patch,
                no_patch: output.value.no_patch,
                tool_prefix_file: output.value.tool_prefix_file,
                cartridge_dir: output.value.cartridge_dir,
                startup: output.value.cfg,
                layers: [layers.file.value, layers.env.value, layers.cli.value],
            })
        }
        Err(DriverError::Help { text, suggestion: Some(suggestion), .. }) => {
            Err(ParseError::Missing(format!("{text}
{}", suggestion.render_pretty())))
        }
        Err(DriverError::Help { text, .. }) => Err(ParseError::Help(text)),
        Err(DriverError::Failed { report }) => Err(ParseError::Usage(report.render_pretty())),
        Err(error) => Err(ParseError::Other(error.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_with(args: &[&str], env: &[(&str, &str)], config_home: Option<PathBuf>) -> Result<Parsed, ParseError> {
        parse(
            args.iter().map(|s| s.to_string()),
            Some(MockEnv::from_pairs(env.iter().map(|(k, v)| (k.to_string(), v.to_string())))),
            config_home,
        )
    }

    fn write_config(dir: &Path, body: &str) {
        std::fs::create_dir_all(dir.join("inkspren")).unwrap();
        std::fs::write(dir.join(CONFIG_FILE), body).unwrap();
    }

    fn is_usage(result: &Result<Parsed, ParseError>) -> bool {
        matches!(result, Err(ParseError::Usage(_)))
    }

    #[test]
    fn no_command_is_help_and_an_unknown_command_is_a_usage_error() {
        assert!(matches!(parse_with(&[], &[], None), Err(ParseError::Help(_))));
        assert!(is_usage(&parse_with(&["chatt"], &[], None)));
    }

    #[test]
    fn cli_beats_env_beats_file_beats_defaults_and_origins_are_named() {
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"temp": 0.7, "top_p": 0.1, "max_tokens": 5}"#);
        let parsed = parse_with(
            &["run", "--temp", "0"],
            &[("INKSPREN__TEMP", "0.8"), ("INKSPREN__MAX_TOKENS", "9")],
            Some(dir.path().to_path_buf()),
        )
        .unwrap();
        assert_eq!(parsed.temperature(1.0), 0.0, "an explicit zero on the CLI wins");
        assert_eq!(parsed.startup.top_p, 0.1, "untouched by the higher layers");
        assert_eq!(parsed.startup.max_tokens, Some(9), "the environment beats the file");
        assert_eq!(parsed.origin("temp"), Some(Origin::Cli));
        assert_eq!(parsed.origin("max_tokens"), Some(Origin::Env));
        assert_eq!(parsed.origin("top_p"), Some(Origin::File));
        assert_eq!(parsed.origin("seed"), None, "a default has no origin");
        assert_eq!(parsed.startup_field_value("max_tokens").as_deref(), Some("9"));
    }

    #[test]
    fn an_explicit_cfg_must_exist_while_the_xdg_file_is_optional() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.jsonc");
        assert!(is_usage(&parse_with(&["run", "--cfg", missing.to_str().unwrap()], &[], None)));
        assert!(parse_with(&["run"], &[], Some(dir.path().to_path_buf())).is_ok());
        write_config(dir.path(), "{ // comments allowed\n \"temp\": 0.25 }");
        assert_eq!(parse_with(&["run"], &[], Some(dir.path().to_path_buf())).unwrap().startup.temp, Some(0.25));
    }

    #[test]
    fn omitted_optionals_stay_omitted_and_explicit_zero_is_kept() {
        let parsed = parse_with(&["run"], &[], None).unwrap();
        assert_eq!((parsed.startup.temp, parsed.startup.max_tokens, parsed.startup.ctx), (None, None, None));
        assert_eq!(parse_with(&["run", "--temp", "0", "--max-tokens", "0"], &[], None).unwrap().startup.temp, Some(0.0));
        assert_eq!(parse_with(&["run", "--max-tokens", "0"], &[], None).unwrap().startup.max_tokens, Some(0));
        assert_eq!(parse_with(&["run", "--patch", "a", "--patch", "b"], &[], None).unwrap().patch, ["a", "b"]);
        assert_eq!(parse_with(&["run", "--patch", "a"], &[], None).unwrap().patch, ["a"]);
        // the qualified spelling reaches the same field through the same layer
        assert_eq!(parse_with(&["run", "--cfg.max-tokens", "7"], &[], None).unwrap().startup.max_tokens, Some(7));
        assert_eq!(parse_with(&["run", "--cfg.max-tokens", "7"], &[], None).unwrap().origin("max_tokens"), Some(Origin::Cli));
    }

    #[test]
    fn unknown_keys_and_mistyped_values_are_usage_errors() {
        assert!(is_usage(&parse_with(&["run"], &[("INKSPREN__TEMPP", "1")], None)));
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"tempp": 1}"#);
        assert!(is_usage(&parse_with(&["run"], &[], Some(dir.path().to_path_buf()))));
        assert!(is_usage(&parse_with(&["run", "--temp", "abc"], &[], None)));
        assert!(is_usage(&parse_with(&["run", "--bogus"], &[], None)));
    }

    #[test]
    fn greedy_and_prompt_file_follow_layer_then_position() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), "from a file").unwrap();
        let path = file.path().to_str().unwrap();
        assert_eq!(parse_with(&["run", "--temp", "0.7", "--greedy"], &[], None).unwrap().temperature(1.0), 0.0);
        assert_eq!(parse_with(&["run", "--greedy", "--temp", "0.7"], &[], None).unwrap().temperature(1.0), 0.7);
        assert!(parse_with(&["run", "--prompt", "hi", "--file", path], &[], None).unwrap().prompt_from_file());
        assert!(!parse_with(&["run", "--file", path, "--prompt", "hi"], &[], None).unwrap().prompt_from_file());
        // a higher layer wins regardless of position: the file sets --file, the CLI sets --prompt
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), &format!(r#"{{"file": {path:?}}}"#));
        assert!(!parse_with(&["run", "--prompt", "hi"], &[], Some(dir.path().to_path_buf())).unwrap().prompt_from_file());
    }

    #[test]
    fn configured_lists_come_from_the_file_or_the_environment_in_order() {
        let dir = tempfile::tempdir().unwrap();
        write_config(dir.path(), r#"{"patches": ["loopcd", "policy:p.json"], "tool_prefix_files": ["b.txt", "a.txt"]}"#);
        let parsed = parse_with(&["serve"], &[], Some(dir.path().to_path_buf())).unwrap();
        assert_eq!(parsed.startup.patches, ["loopcd", "policy:p.json"]);
        assert_eq!(parsed.startup.tool_prefix_files, [PathBuf::from("b.txt"), PathBuf::from("a.txt")]);
        assert_eq!(parsed.origin("patches"), Some(Origin::File));
        assert_eq!(parsed.origin("tool_prefix_files"), Some(Origin::File));
        assert_eq!(parsed.patch, Vec::<String>::new(), "no CLI repeat");
        let parsed = parse_with(&["run"], &[("INKSPREN__PATCHES", "loopcd,policy:p.json")], None).unwrap();
        assert_eq!(parsed.startup.patches, ["loopcd", "policy:p.json"]);
        assert_eq!(parsed.origin("patches"), Some(Origin::Env));
        assert_eq!(parse_with(&["run"], &[], None).unwrap().origin("patches"), None);
        // the environment beats the file for the configured list, as for every setting
        let parsed = parse_with(&["run"], &[("INKSPREN__PATCHES", "x,y")], Some(dir.path().to_path_buf())).unwrap();
        assert_eq!(parsed.startup.patches, ["x", "y"]);
    }

    #[test]
    fn usage_errors_are_typed_with_their_structured_fields() {
        assert_eq!(
            unsupported("kv_exact", Backend::Metal, "true"),
            Some(UsageError::PagerOptionOnMetal { flag: "kv-exact".into() })
        );
        assert_eq!(unsupported("kv4", Backend::Cuda, "full"), Some(UsageError::Kv4Backend));
        assert_eq!(unsupported("local_slots", Backend::Metal, "true"), Some(UsageError::GpuChatMode { flag: "local-slots".into() }));
        assert_eq!(unsupported("drafter", Backend::Metal, "dspark"), None);
        assert_eq!(unsupported("drafter", Backend::Metal, "dflash2"), Some(UsageError::DrafterBackend { value: "dflash2".into() }));
        assert_eq!(unsupported("drafter", Backend::Rocm, "auto"), None);
        assert_eq!(UsageError::from("owned elsewhere"), UsageError::Message { message: "owned elsewhere".into() });
        assert_eq!(UsageError::from(String::from("owned elsewhere")), UsageError::Message { message: "owned elsewhere".into() });
        // a typed runtime error keeps its cause as a source
        let error = StartupError::PromptFile { path: "/nonexistent/prompt.txt".into(), source: std::io::Error::from(std::io::ErrorKind::NotFound) };
        let source = std::error::Error::source(&error).and_then(|s| s.downcast_ref::<std::io::Error>());
        assert_eq!(source.map(std::io::Error::kind), Some(std::io::ErrorKind::NotFound));
        assert!(std::error::Error::source(&UsageError::CtxMinimum).is_none());
    }
}
