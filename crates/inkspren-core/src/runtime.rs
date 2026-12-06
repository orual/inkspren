//! Backend-neutral runtime configuration, session trait, and shared `run`/`chat`/`bench` loops.

use crate::error::Result;
use crate::guidance::Guidance;
use crate::renderer::Renderer;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Duration;

pub fn effort_str(e: &str) -> String {
    let v = match e.trim() {
        "none" => 0.0,
        "minimal" => 0.1,
        "low" => 0.2,
        "medium" => 0.7,
        "high" => 0.9,
        "xhigh" | "max" => 0.99,
        x => x.parse::<f64>().unwrap_or(0.9).clamp(0.0, 0.99),
    };
    if v == 0.0 {
        "0".into()
    } else {
        format!("{v}")
    }
}

pub fn first_turn(o: &Opts, user: &str) -> String {
    let mut s = String::new();
    if !o.system.is_empty() {
        s += &format!("<|message_system|><|content_text|>{}<|end_message|>", o.system);
    }
    s += &format!(
        "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>",
        effort_str(&o.effort)
    );
    s += &format!("<|message_user|><|content_text|>{user}<|end_message|>");
    s
}

pub fn softcap(x: f32, c: f32) -> f32 {
    if c > 0.0 {
        c * (x / c).tanh()
    } else {
        x
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DrafterChoice {
    #[default]
    Auto,
    DSpark,
    DFlash2,
    Off,
}

impl DrafterChoice {
    pub fn explicit(self) -> bool {
        matches!(self, Self::DSpark | Self::DFlash2)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DSpark => "dspark",
            Self::DFlash2 => "dflash2",
            Self::Off => "off",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kv4Selection {
    Full,
    Sparse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuProfile {
    Fast,
    Reference,
    /// Fast kernels + 3-pass batch-invariant stage-mass MoE routing (`[m85, tk2(d50), m70, m75, m85]`).
    Ws3p,
}

impl GpuProfile {
    pub fn selectable(command: &str) -> bool {
        matches!(command, "run" | "chat" | "serve" | "bench" | "check")
    }

    pub fn select(command: &str, requested: Option<Self>) -> Self {
        if Self::selectable(command) {
            requested.unwrap_or(Self::Fast)
        } else {
            Self::Reference
        }
    }

    /// Per-stage `(pad0, pad1)` packed `MoeArgs` routing options for the given traversal slot
    /// (`0..6` Prelude, `6..18` Pass 0, `24..36` Pass 1, `36..48` Pass 2, `18..24` Coda).
    /// Returns `(0, 0)` for `Fast` and `Reference` (bit-exact unmodified Top-8).
    #[inline]
    pub const fn stage_moe_pack(self, slot: usize) -> (u32, u32) {
        match self {
            Self::Fast | Self::Reference => (0, 0),
            Self::Ws3p => {
                const M85: (u32, u32) = (8 | (3 << 16) | (85 << 24), 8 | (50 << 8));
                const TK2: (u32, u32) = (2, 8 | (50 << 8));
                const M70: (u32, u32) = (8 | (2 << 16) | (70 << 24), 8 | (50 << 8));
                const M75: (u32, u32) = (8 | (2 << 16) | (75 << 24), 8 | (50 << 8));
                if slot < 6 {
                    M85 // Prelude
                } else if slot < 18 {
                    TK2 // Pass 0
                } else if slot < 24 {
                    M85 // Coda
                } else if slot < 36 {
                    M70 // Pass 1
                } else {
                    M75 // Pass 2
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scheduling {
    #[default]
    Adaptive,
    Strict,
}

#[derive(Clone, Debug, Default)]
pub struct MultistreamRun {
    pub tick_script: Option<PathBuf>,
    pub dump_features: Option<PathBuf>,
    pub dump_lora_cut: Option<PathBuf>,
    pub dump_coda_cut: Option<PathBuf>,
    pub dump_loop2_cut: Option<PathBuf>,
    pub dump_daemon: bool,
    pub base: bool,
    pub layout: Option<PathBuf>,
    pub scheduling: Option<Scheduling>,
    pub device: Option<usize>,
    pub webui: bool,
}

#[derive(Clone, Debug)]
pub struct ForkExactConfig {
    pub model: PathBuf,
    pub plan: PathBuf,
    pub kv_exact: bool,
}

#[derive(Clone, Debug)]
pub struct ConcurrencyOptions {
    pub active_requests: usize,
    pub active_kv_mib: usize,
    pub active_device_kv_mib: Option<usize>,
    pub admitted_requests: usize,
    pub output_buffer_kib: usize,
    pub serve_progress_secs: u64,
    pub serve_log_tokens: bool,
    pub serve_trace: bool,
    pub strict_tool_json: bool,
}

impl Default for ConcurrencyOptions {
    fn default() -> Self {
        Self {
            active_requests: 3,
            active_kv_mib: 2048,
            active_device_kv_mib: None,
            admitted_requests: 8,
            output_buffer_kib: 64,
            serve_progress_secs: 5,
            serve_log_tokens: false,
            serve_trace: false,
            strict_tool_json: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WhtStyle {
    Wht2,
    Quest,
    Wht4,
    #[default]
    Kexact,
}

/// WHT sparse KV4, indexer, Salsa oracle, MoE spill, and diagnostic options (GPU backends).
#[derive(Clone, Debug)]
pub struct SparseOptions {
    pub wht_style: WhtStyle,
    pub wht_top: usize,
    pub wht_decode_top: Option<usize>,
    pub wht_stratify: u32,
    pub wht_centroid: bool,
    pub wht_dc_mean: bool,
    pub wht_cold_cache_pages: Option<usize>,
    pub wht_v_only_cache: bool,
    pub wht_cold_async_dma: bool,
    pub wht_adaptive_top: bool,
    pub wht_adaptive_max_top: usize,
    pub wht_cross_pass_pin: u32,
    pub indexer_path: Option<PathBuf>,
    pub indexer_hybrid_top: usize,
    pub indexer_tap_dir: Option<PathBuf>,
    pub indexer_tap_queries: usize,
    pub salsa_oracle: bool,
    pub salsa_oracle_top: usize,
    pub salsa_oracle_threads: usize,
    pub max_wide_width: Option<usize>,
    pub weight_budget_mib: Option<usize>,
    pub expert_hot_slots: usize,
    pub expert_prefetch: bool,
    pub loop_diag: Option<PathBuf>,
    pub loop_diag_every: usize,
}

impl Default for SparseOptions {
    fn default() -> Self {
        Self {
            wht_style: WhtStyle::Kexact,
            wht_top: 64,
            wht_decode_top: None,
            wht_stratify: 16,
            wht_centroid: false,
            wht_dc_mean: false,
            wht_cold_cache_pages: None,
            wht_v_only_cache: true,
            wht_cold_async_dma: false,
            wht_adaptive_top: false,
            wht_adaptive_max_top: 256,
            wht_cross_pass_pin: 0,
            indexer_path: None,
            indexer_hybrid_top: 0,
            indexer_tap_dir: None,
            indexer_tap_queries: 128,
            salsa_oracle: false,
            salsa_oracle_top: 24,
            salsa_oracle_threads: 6,
            max_wide_width: None,
            weight_budget_mib: None,
            expert_hot_slots: 0,
            expert_prefetch: false,
            loop_diag: None,
            loop_diag_every: 8,
        }
    }
}

pub mod parking {
    use std::{path::PathBuf, time::Duration};

    const MIB: u64 = 1 << 20;

    #[derive(Clone, Debug)]
    pub struct Limits {
        pub ram_bytes: u64,
        pub sessions: usize,
        pub disk: Option<Disk>,
    }

    #[derive(Clone, Debug)]
    pub struct Disk {
        pub dir: PathBuf,
        pub bytes: u64,
        pub after: Duration,
    }

    #[derive(Clone, Debug)]
    pub struct Options {
        pub ram_mib: u64,
        pub sessions: usize,
        pub device_after_s: u64,
        pub disk_dir: Option<PathBuf>,
        pub disk_mib: u64,
        pub disk_after_s: u64,
    }

    impl Default for Options {
        fn default() -> Self {
            Self {
                ram_mib: 512,
                sessions: 8,
                device_after_s: 60,
                disk_dir: None,
                disk_mib: 2048,
                disk_after_s: 900,
            }
        }
    }

    impl Options {
        pub fn device_idle_after(&self) -> crate::Result<Option<Duration>> {
            if self.device_after_s > 365 * 24 * 60 * 60 {
                return Err(crate::ConfigError::ParkingDeviceIdleTooLarge.into());
            }
            Ok((self.device_after_s != 0).then(|| Duration::from_secs(self.device_after_s)))
        }

        pub fn limits(&self) -> crate::Result<Limits> {
            let ram_bytes = self
                .ram_mib
                .checked_mul(MIB)
                .ok_or(crate::ConfigError::ParkingRamOverflow)?;
            let disk = match &self.disk_dir {
                None => None,
                Some(dir) => {
                    if self.disk_after_s > 365 * 24 * 60 * 60 {
                        return Err(crate::ConfigError::ParkingDiskIdleTooLarge.into());
                    }
                    let bytes = self
                        .disk_mib
                        .checked_mul(MIB)
                        .ok_or(crate::ConfigError::ParkingDiskOverflow)?;
                    Some(Disk {
                        dir: dir.clone(),
                        bytes,
                        after: Duration::from_secs(self.disk_after_s),
                    })
                }
            };
            Ok(Limits {
                ram_bytes,
                sessions: self.sessions,
                disk,
            })
        }
    }
}

/// The runtime's view of the startup configuration: backend code reads this, never the layers.
#[derive(Clone, Debug)]
pub struct Opts {
    /// serve bind address; omitted defaults to 127.0.0.1
    pub host: std::net::IpAddr,
    /// serve / Multi-Stream WebUI port; omitted means 8899 for Messages, 8765 for a WebUI
    pub port: u16,
    /// whether --port was set by any layer (on Linux multistream it implies the WebUI)
    pub port_configured: bool,
    /// Metal diagnostics step stop (kept for the diagnostics handlers)
    pub stop: usize,
    pub parking: parking::Options,
    pub tool_prefix_files: Vec<PathBuf>,
    pub cartridge_dirs: Vec<PathBuf>,
    pub cartridge_min_tokens: usize,
    pub cartridge_warm_tail: usize,
    pub concurrency: ConcurrencyOptions,
    pub kv8: bool,
    pub kv_disk: bool,
    pub kv_v8_on_spill: bool,
    pub kv4: Option<Kv4Selection>,
    pub kv_exact: bool,
    pub sparse: SparseOptions,
    pub reuse_prefix_tokens: Option<usize>,
    pub local_slots: bool,
    pub guidance: Guidance,
    pub gpu_profile: Option<GpuProfile>,
    pub patches: Vec<String>,
    pub no_patch: bool,
    /// Closed-loop loop-break strength: 0=off, 1=L17 sensor only, 2=default (+CycleEscape-512->TOP16), 3=opt-in (+2nd-trigger cycle-token ban).
    pub loop_break: u8,
    pub drafter: DrafterChoice,
    pub registered_iq3: bool,
    pub model: String,
    pub prompt: String,
    pub n: usize,
    pub ctx: Option<usize>,
    pub raw: bool,
    pub effort: String,
    pub reference: String,
    pub quiet: bool,
    pub system: String,
    pub temp: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub seed_set: bool,
    pub hide_thinking: bool,
    pub n_set: bool,
    /// Multi-Stream: adapter, shared KV capacity in keys, tick limit, WebUI silence penalty
    pub adapter: Option<PathBuf>,
    pub max_kv: usize,
    pub max_ticks: Option<u32>,
    pub silence_penalty: f32,
}

/// What a backend reports after a prefill/generate. The arithmetic over it (per-turn deltas, tok/s) is backend-neutral.
#[derive(Default, Copy, Clone)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub prompt_time: Duration,
    pub gen_tokens: usize,
    pub gen_time: Duration,
}

/// The part of a backend's session that the shared commands use.
pub trait InferenceSession {
    fn reset(&mut self) -> Result<()>;
    fn rewind_prefix(&mut self) -> Result<()> {
        self.reset()
    }
    fn chat_command(&mut self, _line: &str) -> Result<bool> {
        Ok(false)
    }
    fn ctx_left(&self) -> usize;
    fn position(&self) -> usize;
    fn context_cap(&self) -> Option<usize>;
    fn softcap(&self) -> f32;
    fn prepare(&mut self, tokens: usize) -> Result<()>;
    fn prefill(&mut self, toks: &[u32], greedy: bool) -> Result<Option<u32>>;
    fn generate(
        &mut self,
        first: Option<u32>,
        max: usize,
        sampler: &mut Sampler,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<()>;
    fn stats(&self) -> Stats;
    fn memory_note(&self, bench: bool) -> String;
}

/// Dispatch the commands every backend shares. Any other command belongs to the backend.
pub fn command<S: InferenceSession>(
    cmd: &str,
    o: &Opts,
    tk: &Tokenizer,
    s: &mut S,
) -> Result<()> {
    match cmd {
        "run" => run(o, tk, s),
        "chat" => chat(o, tk, s, false).map(|_| ()),
        "bench" => bench(o, tk, s),
        _ => Ok(()),
    }
}

fn run<S: InferenceSession>(o: &Opts, tk: &Tokenizer, s: &mut S) -> Result<()> {
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, s.softcap(), o.seed);
    let toks = tk.encode(&prompt_text(o), true);
    s.prepare(toks.len())?;
    let first = s.prefill(&toks, sampler.greedy())?;
    let mut out = std::io::stdout();
    let mut r = Renderer::new(!o.hide_thinking, o.raw);
    s.generate(first, o.n, &mut sampler, |t| {
        if !o.quiet {
            r.push(tk, t, &mut out);
        }
        true
    })?;
    r.end(&mut out);
    let st = s.stats();
    eprintln!(
        "\n[inkspren] prompt {} tok @ {:.1} tok/s | generated {} tok @ {:.2} tok/s{} | {} at {} tokens",
        st.prompt_tokens,
        rate(st.prompt_tokens, st.prompt_time),
        st.gen_tokens,
        rate(st.gen_tokens, st.gen_time),
        if sampler.greedy() { " (greedy)" } else { "" },
        s.memory_note(false),
        s.position()
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatExit {
    Done,
    Reload,
}

fn is_reload(line: &str, enabled: bool) -> bool {
    enabled && line.trim() == "/reload"
}

#[cfg(test)]
#[test]
fn reload_is_an_exact_command_and_only_enabled_by_the_owner() {
    assert!(is_reload(" /reload\r\n", true));
    assert!(!is_reload("/reload", false));
    assert!(!is_reload("/reload another.gguf", true));
    assert!(!is_reload("/reuse", true));
}

pub fn chat<S: InferenceSession>(
    o: &Opts,
    tk: &Tokenizer,
    s: &mut S,
    reload: bool,
) -> Result<ChatExit> {
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, s.softcap(), o.seed);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    let reuse_enabled = o.reuse_prefix_tokens.is_some();
    let reuse_help = if reuse_enabled {
        " /reuse to clear the context but keep the prefix checkpoint."
    } else {
        ""
    };
    let reload_help = if reload {
        " /reload to reopen the model and clear the context."
    } else {
        ""
    };
    let slots_help = if o.local_slots {
        " /slot NAME to switch, /slots to list, /drop NAME to remove a parked conversation."
    } else {
        ""
    };
    eprintln!(
        "[inkspren] chat ready (effort {}, {}). empty line or Ctrl-D to quit, /reset to clear the context.{reuse_help}{reload_help}{slots_help}",
        o.effort,
        if sampler.greedy() {
            "greedy".to_string()
        } else {
            format!("temp {}", o.temp)
        }
    );
    loop {
        print!("\n\x1b[1m> \x1b[0m");
        out.flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        if reuse_enabled && matches!(line.as_str(), "/reuse" | "/reuse\n" | "/reuse\r\n") {
            s.rewind_prefix()?;
            eprintln!("[context cleared; prefix checkpoint retained if present]");
            continue;
        }
        let line = line.trim_end_matches(['\n', '\r']);
        if line.trim().is_empty() {
            break;
        }
        if is_reload(line, reload) {
            return Ok(ChatExit::Reload);
        }
        if line.trim() == "/reset" {
            s.reset()?;
            eprintln!("[context cleared]");
            continue;
        }
        if s.chat_command(line)? {
            continue;
        }
        let text = if s.position() == 0 {
            first_turn(o, line)
        } else {
            format!("<|message_user|><|content_text|>{line}<|end_message|>")
        };
        let before = s.stats();
        let toks = tk.encode(&text, true);
        if s.ctx_left().saturating_sub(64) < toks.len() {
            eprintln!("[context full: /reset]");
            continue;
        }
        let first = s.prefill(&toks, sampler.greedy())?;
        let mut r = Renderer::new(!o.hide_thinking, o.raw);
        let max = o.n.min(s.ctx_left().saturating_sub(4));
        s.generate(first, max, &mut sampler, |t| {
            r.push(tk, t, &mut out);
            true
        })?;
        r.end(&mut out);
        let st = s.stats();
        let (pt, gt) = (
            st.prompt_tokens - before.prompt_tokens,
            st.gen_tokens - before.gen_tokens,
        );
        let ctx = context_usage(s.position(), s.context_cap());
        eprintln!(
            "\n\x1b[2m[{pt} prompt tok @ {:.0} tok/s · {gt} tok @ {:.1} tok/s · {ctx} · {}]\x1b[0m",
            rate(pt, st.prompt_time - before.prompt_time),
            rate(gt, st.gen_time - before.gen_time),
            s.memory_note(false)
        );
    }
    Ok(ChatExit::Done)
}

fn bench<S: InferenceSession>(o: &Opts, tk: &Tokenizer, s: &mut S) -> Result<()> {
    let n = if o.n_set { o.n } else { 128 };
    let toks = tk.encode(&prompt_text(o), true);
    let mut sampler = Sampler::new(0.0, 1, 1.0, s.softcap(), 0);
    let first = s.prefill(&toks[..toks.len().min(64)], true)?;
    s.generate(first, 8, &mut sampler, |_| true)?;
    s.reset()?;
    s.prepare(toks.len())?;
    let first = s.prefill(&toks, true)?;
    s.generate(first, n, &mut sampler, |_| true)?;
    let st = s.stats();
    println!(
        "prompt {:5} tok: {:8.1} ms  {:7.1} tok/s | decode {:4} tok: {:8.1} ms  {:6.2} tok/s",
        st.prompt_tokens,
        st.prompt_time.as_secs_f64() * 1e3,
        rate(st.prompt_tokens, st.prompt_time),
        st.gen_tokens,
        st.gen_time.as_secs_f64() * 1e3,
        rate(st.gen_tokens, st.gen_time)
    );
    println!("memory besides the weights: {}", s.memory_note(true));
    Ok(())
}

fn prompt_text(o: &Opts) -> String {
    if o.raw {
        o.prompt.clone()
    } else {
        first_turn(o, &o.prompt)
    }
}

fn rate(tokens: usize, time: Duration) -> f64 {
    tokens as f64 / time.as_secs_f64()
}

fn context_usage(occupied: usize, cap: Option<usize>) -> String {
    match cap {
        Some(cap) => format!("context {occupied}/{cap}"),
        None => format!("context {occupied} tokens (no configured cap)"),
    }
}
