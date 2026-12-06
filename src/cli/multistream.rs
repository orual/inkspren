//! Arguments of the `multistream` subcommand that belong to it alone. Everything it shares with
//! `serve` (adapter, port, max-kv, max-ticks, silence-penalty, temperature, seed, patches) is a
//! root setting, so the two backends spell those the same way.

use super::startup;
use facet::Facet;
use figue as args;
use inkspren_core::Opts;
use std::path::PathBuf;

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub(crate) enum SchedulingArg {
    Adaptive,
    Strict,
}

#[cfg(target_os = "linux")]
impl From<SchedulingArg> for inkspren_core::Scheduling {
    fn from(value: SchedulingArg) -> Self {
        match value {
            SchedulingArg::Adaptive => Self::Adaptive,
            SchedulingArg::Strict => Self::Strict,
        }
    }
}

#[derive(Clone, Debug, Facet)]
pub(crate) struct MultistreamArgs {
    /// Path to a JSONL tick script, one JSON object per line, or `-` for stdin (Linux).
    #[cfg(target_os = "linux")]
    #[facet(args::named, default)]
    pub(crate) tick_script: Option<PathBuf>,
    /// Teacher-forced episode JSONL feature dump path (`.msfeat`) for fast GPU adapter training (Linux).
    #[cfg(target_os = "linux")]
    #[facet(args::named, default)]
    pub(crate) dump_features: Option<PathBuf>,
    /// Teacher-forced Layer-23 backbone LoRA cut dump path (`.mscut`) for Stage 2 2-GPU training (Linux).
    #[cfg(target_os = "linux")]
    #[facet(args::named, default)]
    pub(crate) dump_lora_cut: Option<PathBuf>,
    /// Teacher-forced Coda-entry (post-LoopCD, pre-L18) BF16 state cut dump path (`.msck`) (Linux).
    #[cfg(target_os = "linux")]
    #[facet(args::named, default)]
    pub(crate) dump_coda_cut: Option<PathBuf>,
    /// Teacher-forced Loop-Pass-2-entry (pre-L6 pass 2) BF16 state cut dump path (`.msck`) (Linux).
    #[cfg(target_os = "linux")]
    #[facet(args::named, default)]
    pub(crate) dump_loop2_cut: Option<PathBuf>,
    /// Keep model permanently resident and accept JSONL dump/swap_adapter commands on stdin (Linux).
    #[cfg(target_os = "linux")]
    #[facet(args::named, default)]
    pub(crate) dump_daemon: bool,
    /// Run the base model without an adapter; cannot be combined with --adapter (Linux).
    #[cfg(target_os = "linux")]
    #[facet(args::named, default)]
    pub(crate) base: bool,
    /// Path to a JSON array declaring custom channels for --base (defaults to the 7-channel layout; Linux).
    #[cfg(target_os = "linux")]
    #[facet(args::named, default)]
    pub(crate) layout: Option<PathBuf>,
    /// Projection scheduling policy: adaptive (default) or strict per-row arithmetic (Linux).
    #[cfg(target_os = "linux")]
    #[facet(args::named, default)]
    pub(crate) scheduling: Option<SchedulingArg>,
    /// GPU device index, defaulting to 0 (Linux).
    #[cfg(target_os = "linux")]
    #[facet(args::named, default)]
    pub(crate) device: Option<usize>,
    /// Start the 7-channel Multi-Stream HTTP+SSE WebUI on 127.0.0.1; implied by --port (Linux).
    #[cfg(target_os = "linux")]
    #[facet(args::named, default)]
    pub(crate) webui: bool,
    /// Text queued as the peer's reply at --interrupt-at ticks (Metal).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(args::named, default)]
    pub(crate) interrupt: String,
    /// Tick number at which to inject --interrupt; defaults to 14 (Metal).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(args::named, default = 14)]
    pub(crate) interrupt_at: u32,
    /// Peer KV snapshot pasted before ticks begin (Metal).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[facet(args::named, default)]
    pub(crate) peer_kv: String,
}

#[cfg(target_os = "linux")]
impl From<MultistreamArgs> for inkspren_core::MultistreamRun {
    fn from(args: MultistreamArgs) -> Self {
        Self {
            tick_script: args.tick_script,
            dump_features: args.dump_features,
            dump_lora_cut: args.dump_lora_cut,
            dump_coda_cut: args.dump_coda_cut,
            dump_loop2_cut: args.dump_loop2_cut,
            dump_daemon: args.dump_daemon,
            base: args.base,
            layout: args.layout,
            scheduling: args.scheduling.map(Into::into),
            device: args.device,
            webui: args.webui,
        }
    }
}

impl MultistreamArgs {
    /// The rules that need both the arguments and the shared settings.
    pub(crate) fn validate(&self, options: &Opts, parsed: &startup::Parsed) -> std::result::Result<(), startup::UsageError> {
        use startup::UsageError;
        if options.max_kv == 0 {
            return Err(UsageError::MaxKvPositive);
        }
        if matches!(options.max_ticks, Some(0)) {
            return Err(UsageError::MaxTicksPositive);
        }
        let adapter_given = parsed.origin("adapter").is_some();
        #[cfg(target_os = "linux")]
        {
            if self.base && adapter_given {
                return Err(UsageError::BaseAndAdapter);
            }
            if self.layout.is_some() && !self.base {
                return Err(UsageError::LayoutWithoutBase);
            }
            if !adapter_given && !self.base {
                return Err(UsageError::AdapterOrBaseRequired);
            }
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let _ = self;
            if !adapter_given {
                return Err(UsageError::AdapterRequired);
            }
        }
        #[cfg(not(any(target_os = "linux", all(target_os = "macos", feature = "metal"))))]
        {
            let _ = self;
            if !adapter_given {
                return Err(UsageError::AdapterRequired);
            }
        }
        Ok(())
    }
}
