//! The redesigned command line, pinned without a model: defaults, explicitness, layering, the
//! per-backend policy and its warnings, all through `startup::parse`, `validate` and
//! `startup_options`, so the same checks run on every machine. Assertions match typed
//! variants, origins, numeric state and side effects; nothing depends on rendered text.

use super::*;
use figue::MockEnv;
use inkspren_core::DrafterChoice;
use std::path::PathBuf;
use startup::{Backend, Origin, ParseError, UsageError};

fn layers(args: &[&str], env: &[(&str, &str)], config: Option<&str>) -> startup::Parsed {
    let dir = tempfile::tempdir().unwrap();
    if let Some(body) = config {
        std::fs::create_dir_all(dir.path().join("inkspren")).unwrap();
        std::fs::write(dir.path().join(startup::CONFIG_FILE), body).unwrap();
    }
    startup::parse(
        args.iter().map(|s| s.to_string()),
        Some(MockEnv::from_pairs(env.iter().map(|(k, v)| (k.to_string(), v.to_string())))),
        Some(dir.path().to_path_buf()),
    )
    .unwrap_or_else(|error| panic!("{}: {error:?}", args.join(" ")))
}

fn options(args: &[&str]) -> (String, Opts) {
    let parsed = layers(args, &[], None);
    let command = parsed.command.as_str().to_string();
    validate(&command, &parsed).unwrap_or_else(|error| panic!("{}: {error:?}", args.join(" ")));
    let options = startup_options(&command, &parsed).unwrap();
    (command, options)
}

fn usage_error(args: &[&str]) -> UsageError {
    let parsed = layers(args, &[], None);
    validate(parsed.command.as_str(), &parsed).unwrap_err()
}

fn parse_failure(args: &[&str]) -> ParseError {
    startup::parse(args.iter().map(|s| s.to_string()), Some(MockEnv::default()), None).unwrap_err()
}

#[test]
fn run_defaults_keep_every_omission_meaningful() {
    let (command, o) = options(&["run"]);
    assert_eq!(command, "run");
    assert_eq!(o.model, "auto");
    assert_eq!(o.prompt, "Write a haiku about the ocean.");
    assert_eq!(o.n, 16384);
    assert!(!o.n_set);
    assert_eq!(o.ctx, None);
    assert!(!o.raw && !o.quiet && !o.hide_thinking);
    assert_eq!(o.effort, "high");
    assert!(o.system.is_empty() && o.reference.is_empty());
    assert_eq!((o.temp, o.top_p, o.top_k), (1.0, 0.95, 64));
    assert_ne!(o.seed, 0, "an omitted seed is drawn from the clock");
    assert!(!o.kv8 && !o.kv_disk && !o.local_slots);
    assert_eq!((o.adapter.as_ref(), o.max_kv, o.max_ticks, o.silence_penalty), (None, 4096, None, 0.0));
    assert_eq!(o.port, 8899, "the Messages default; a WebUI command resolves to 8765");
    assert!(!o.port_configured);
    assert!(o.patches.is_empty() && !o.no_patch);
    assert_eq!(o.drafter, DrafterChoice::Auto);
}

#[test]
fn explicit_settings_are_spelled_in_full_and_zero_is_kept() {
    let (command, o) = options(&[
        "run", "--model", "./q4", "--prompt", "hello", "--max-tokens", "0", "--ctx", "4096", "--effort", "low",
        "--system", "be terse", "--temp", "0", "--top-p", "0.5", "--top-k", "7", "--seed", "41", "--hide-thinking",
        "--quiet", "--raw", "--patch", "loop-escape", "--patch", "policy:p.json", "--no-patch", "--drafter", "off",
    ]);
    assert_eq!(command, "run");
    assert_eq!((o.model.as_str(), o.prompt.as_str()), ("./q4", "hello"));
    assert_eq!((o.n, o.n_set), (0, true));
    assert_eq!(o.ctx, Some(4096));
    assert_eq!(o.effort, "low");
    assert_eq!(o.system, "be terse");
    assert_eq!(o.temp, 0.0, "an explicit zero is kept, not treated as omitted");
    assert_eq!((o.top_p, o.top_k, o.seed), (0.5, 7, 41));
    assert!(o.hide_thinking && o.quiet && o.raw);
    assert_eq!(o.patches, ["loop-escape", "policy:p.json"]);
    assert!(o.no_patch);
    assert_eq!(o.drafter, DrafterChoice::Off);
    // the reference is check's alone
    assert_eq!(usage_error(&["run", "--reference", "x"]), UsageError::CommandScope { flag: "reference".into(), commands: "check" });
    assert_eq!(options(&["check", "--reference", "ref/dump"]).1.reference, "ref/dump");
}

#[test]
fn single_letter_aliases_are_gone_with_the_handwritten_grammar() {
    for args in [&["run", "-n", "7"][..], &["run", "-m", "q4"], &["run", "-c", "64"], &["run", "-p", "x"], &["run", "-q"]] {
        assert!(matches!(parse_failure(args), ParseError::Usage(_)), "{args:?}");
    }
}

#[test]
fn greedy_and_prompt_file_follow_layer_then_position() {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), "from a file").unwrap();
    let path = file.path().to_str().unwrap();
    assert_eq!(options(&["run", "--temp", "0.7", "--greedy"]).1.temp, 0.0);
    assert_eq!(options(&["run", "--greedy", "--temp", "0.7"]).1.temp, 0.7);
    assert_eq!(options(&["run", "--prompt", "hi", "--file", path]).1.prompt, "from a file");
    assert_eq!(options(&["run", "--file", path, "--prompt", "hi"]).1.prompt, "hi");
    // a higher layer wins regardless of position: the file sets --file, the CLI sets --prompt
    let parsed = layers(&["run", "--prompt", "hi"], &[], Some(&format!(r#"{{"file": {path:?}}}"#)));
    assert!(!parsed.prompt_from_file());
    // an unreadable prompt file is a typed runtime error with the cause as its source
    let parsed = layers(&["run", "--file", "/nonexistent/inkspren-prompt.txt"], &[], None);
    let error = match startup_options("run", &parsed) {
        Ok(_) => panic!("an unreadable prompt file must not resolve"),
        Err(error) => error,
    };
    assert!(matches!(&error, startup::StartupError::PromptFile { path, .. } if path == "/nonexistent/inkspren-prompt.txt"));
    let source = std::error::Error::source(&error).and_then(|s| s.downcast_ref::<std::io::Error>());
    assert_eq!(source.map(std::io::Error::kind), Some(std::io::ErrorKind::NotFound));
}

#[cfg(all(feature = "serve", target_os = "linux"))]
#[test]
fn serve_settings_and_their_command_scope() {
    let (command, o) = options(&[
        "serve", "--port", "0", "--parking-ram-mib", "1", "--parking-sessions", "2", "--parking-device-after", "3",
        "--parking-disk", "/tmp/inky", "--parking-disk-mib", "4", "--parking-disk-after", "5", "--active-requests", "2",
        "--active-kv-mib", "100", "--admitted-requests", "4", "--output-buffer-kib", "8", "--tool-prefix-file", "f.txt",
    ]);
    assert_eq!(command, "serve");
    assert_eq!(o.port, 0);
    assert!(o.port_configured);
    assert_eq!(o.parking.ram_mib, 1);
    assert_eq!(o.parking.sessions, 2);
    assert_eq!(o.parking.device_after_s, 3);
    assert_eq!(o.parking.disk_dir.as_deref(), Some(std::path::Path::new("/tmp/inky")));
    assert_eq!(o.parking.disk_mib, 4);
    assert_eq!(o.parking.disk_after_s, 5);
    assert_eq!((o.concurrency.active_requests, o.concurrency.active_kv_mib, o.concurrency.admitted_requests, o.concurrency.output_buffer_kib), (2, 100, 4, 8));
    assert_eq!(o.tool_prefix_files, [std::path::PathBuf::from("f.txt")]);
    assert_eq!(usage_error(&["run", "--port", "9"]), UsageError::CommandScope { flag: "port".into(), commands: "serve and multistream" });
    assert_eq!(usage_error(&["run", "--tool-prefix-file", "f"]), UsageError::CommandScope { flag: "tool-prefix-file".into(), commands: "serve" });
    assert_eq!(usage_error(&["serve", "--active-requests", "9"]), UsageError::ActiveExceedsAdmitted);
    assert_eq!(usage_error(&["serve", "--output-buffer-kib", "0"]), UsageError::Range { flag: "--output-buffer-kib", maximum: 1024 });
    assert_eq!(usage_error(&["serve", "--active-device-kv-mib", "0"]), UsageError::DeviceKvCapacity);
    // serve rejects per-request generation flags only where `validate` compiles that rule (ROCm)
    #[cfg(all(target_os = "linux", feature = "rocm"))]
    {
        assert_eq!(usage_error(&["serve", "--system", "x"]), UsageError::ServeGenerationFlag { flag: "system" });
        assert_eq!(usage_error(&["serve", "--raw"]), UsageError::ServeGenerationFlag { flag: "raw" });
    }
    // the same keys from the file are merely unused by the other commands
    let parsed = layers(&["run"], &[], Some(r#"{"port": 9, "system": "from the file"}"#));
    assert_eq!(validate("run", &parsed), Ok(()));
}

#[cfg(all(target_os = "linux", any(feature = "rocm", feature = "cuda")))]
#[test]
fn private_chat_and_native_cache_settings() {
    assert!(options(&["chat", "--local-slots"]).1.local_slots);
    let o = options(&["chat", "--reuse-prefix-tokens", "32", "--ctx", "64"]).1;
    assert_eq!((o.reuse_prefix_tokens, o.ctx), (Some(32), Some(64)));
    assert_eq!(usage_error(&["run", "--local-slots"]), UsageError::LocalSlotsBackend);
    assert_eq!(usage_error(&["run", "--reuse-prefix-tokens", "32"]), UsageError::ReusePrefixBackend);
    assert_eq!(usage_error(&["chat", "--reuse-prefix-tokens", "8"]), UsageError::ReusePrefixMultiple);
    assert_eq!(usage_error(&["chat", "--reuse-prefix-tokens", "64", "--ctx", "64"]), UsageError::ReusePrefixCap { cap: 64 });
    assert_eq!(usage_error(&["chat", "--local-slots", "--reuse-prefix-tokens", "32"]), UsageError::SlotsAndReuse);
    let o = options(&["run", "--kv-v8-on-spill", "--profile", "reference"]).1;
    assert!(o.kv_v8_on_spill);
    assert_eq!(o.gpu_profile, Some(gpu::Profile::Reference));
    assert_eq!(options(&["run"]).1.guidance, guidance::Guidance::Hidden);
    assert_eq!(options(&["run", "--loopcd", "off"]).1.guidance, guidance::Guidance::Off);
    assert_eq!(options(&["bench"]).1.guidance, guidance::Guidance::Off, "diagnostics are never guided");
    assert_eq!(usage_error(&["bench", "--loopcd", "hidden"]), UsageError::LoopcdCommand);
    assert_eq!(usage_error(&["bench", "--kv-v8-on-spill"]), UsageError::SpillFlagCommand);
    assert_eq!(usage_error(&["policy", "--policy", "p.json", "--reference", "--profile", "fast"]), UsageError::ProfileCommand);
    assert_eq!(usage_error(&["run", "--ctx", "63"]), UsageError::CtxMinimum);
    assert_eq!(usage_error(&["run", "--kv8", "--kv-disk"]), UsageError::Kv8AndKvDisk);
}

#[cfg(all(target_os = "linux", feature = "rocm"))]
#[test]
fn rocm_cache_settings() {
    assert_eq!(options(&["run", "--kv4", "sparse"]).1.kv4, Some(gpu::Kv4Selection::Sparse));
    assert!(options(&["run", "--kv-exact"]).1.kv_exact);
    assert_eq!(usage_error(&["run", "--kv-exact", "--kv8"]), UsageError::ExactWithLossy);
    assert_eq!(usage_error(&["bench", "--kv-exact"]), UsageError::ExactFlagCommand);
}

#[test]
fn the_policy_table_classifies_every_backend_the_same_way() {
    use startup::Fallback;
    let ignored = startup::ignored;
    assert_eq!(ignored("kv_disk", Backend::Rocm, "run"), Some(Fallback::GpuPagerTiers));
    assert_eq!(ignored("kv_disk", Backend::Metal, "run"), None);
    assert_eq!(ignored("loopcd", Backend::Metal, "chat"), Some(Fallback::NativeGuidance));
    assert_eq!(ignored("profile", Backend::Metal, "run"), Some(Fallback::NativeKernels));
    assert_eq!(ignored("kv_exact", Backend::Cuda, "run"), Some(Fallback::CudaNeverMigrates));
    assert_eq!(ignored("adapter", Backend::Rocm, "serve"), Some(Fallback::MessagesHasNoAdapter));
    assert_eq!(ignored("adapter", Backend::Metal, "serve"), None, "required there instead");
    assert_eq!(ignored("max_ticks", Backend::Metal, "serve"), Some(Fallback::WebuiPaused));
    assert_eq!(ignored("ctx", Backend::Metal, "multistream"), Some(Fallback::MaxKvIsTheKeyCache));
    assert_eq!(ignored("effort", Backend::Metal, "serve"), Some(Fallback::BrowserSuppliesInputs));
    assert_eq!(ignored("effort", Backend::Metal, "multistream"), Some(Fallback::AdapterFramesPrompt));
    assert_eq!(ignored("ctx", Backend::Rocm, "multistream"), None);
    assert_eq!(ignored("tick_script", Backend::Metal, "multistream"), Some(Fallback::PromptDrivenTicks));
    assert_eq!(ignored("temp", Backend::Metal, "run"), None, "used everywhere");
}

#[test]
fn warnings_are_typed_records_by_origin_backend_and_fallback() {
    use startup::{Fallback, IgnoredSetting};
    let one = |warnings: &[IgnoredSetting], setting: &str| warnings.iter().find(|w| w.setting == setting).copied();
    let parsed = layers(&["run", "--kv-disk"], &[], None);
    assert_eq!(
        one(&ignored_warnings_on(Backend::Rocm, "run", &parsed), "kv_disk"),
        Some(IgnoredSetting { setting: "kv_disk", origin: Origin::Cli, backend: Backend::Rocm, fallback: Fallback::GpuPagerTiers })
    );
    let parsed = layers(&["run"], &[("INKSPREN__KV_DISK", "true")], None);
    assert_eq!(one(&ignored_warnings_on(Backend::Cuda, "run", &parsed), "kv_disk").map(|w| (w.origin, w.backend)), Some((Origin::Env, Backend::Cuda)));
    let parsed = layers(&["run"], &[], Some(r#"{"kv_disk": true}"#));
    assert_eq!(one(&ignored_warnings_on(Backend::Rocm, "run", &parsed), "kv_disk").map(|w| w.origin), Some(Origin::File));
    // defaults never warn, on any backend, for any command
    for backend in [Backend::Metal, Backend::Rocm, Backend::Cuda] {
        let commands: &[&str] = if cfg!(any(all(target_os = "linux", feature = "rocm"), all(target_os = "macos", feature = "metal"))) {
            &["run", "chat", "serve", "bench", "check", "multistream"]
        } else {
            // `multistream` only exists on ROCm and Metal builds
            &["run", "chat", "serve", "bench", "check"]
        };
        for &command in commands {
            let parsed = layers(&[command], &[], None);
            assert!(ignored_warnings_on(backend, command, &parsed).is_empty(), "{backend:?} {command}");
        }
    }
    // a setting that is used where it was given never warns; ctx on the WebUI names its fallback
    let parsed = layers(&["serve", "--adapter", "a.imsa", "--max-kv", "1024", "--ctx", "8192"], &[], None);
    let warnings = ignored_warnings_on(Backend::Metal, "serve", &parsed);
    assert_eq!(warnings.len(), 1);
    assert_eq!((warnings[0].setting, warnings[0].fallback), ("ctx", Fallback::MaxKvIsTheKeyCache));
}

#[test]
fn exactness_requests_fail_before_anything_runs() {
    assert_eq!(startup::unsupported("kv_exact", Backend::Metal, "true"), Some(UsageError::PagerOptionOnMetal { flag: "kv-exact".into() }));
    assert_eq!(startup::unsupported("kv4", Backend::Cuda, "full"), Some(UsageError::Kv4Backend));
    assert_eq!(startup::unsupported("local_slots", Backend::Metal, "true"), Some(UsageError::GpuChatMode { flag: "local-slots".into() }));
}

#[cfg(all(target_os = "linux", feature = "rocm"))]
#[test]
fn multistream_args_need_an_adapter_or_base() {
    use multistream::MultistreamArgs;
    let parsed = layers(&["multistream", "--base"], &[], None);
    let options = startup_options("multistream", &parsed).unwrap();
    assert_eq!(options.port, 8765, "a WebUI command's default port");
    let base = MultistreamArgs { tick_script: None, base: true, layout: None, scheduling: None, device: None, webui: false };
    assert_eq!(base.validate(&options, &parsed), Ok(()));
    assert_eq!(base.validate(&options, &layers(&["multistream", "--adapter", "a.imsa"], &[], None)), Err(UsageError::BaseAndAdapter));
    let bare = MultistreamArgs { base: false, ..base.clone() };
    assert_eq!(bare.validate(&options, &parsed), Err(UsageError::AdapterOrBaseRequired));
    let layout = MultistreamArgs { layout: Some("l.json".into()), ..bare.clone() };
    assert_eq!(layout.validate(&options, &parsed), Err(UsageError::LayoutWithoutBase));
    let zero = layers(&["multistream", "--base", "--max-kv", "0", "--max-ticks", "0"], &[], None);
    let options = startup_options("multistream", &zero).unwrap();
    assert_eq!(bare.validate(&options, &zero), Err(UsageError::MaxKvPositive));
    let zero_ticks = layers(&["multistream", "--base", "--max-ticks", "0"], &[], None);
    assert_eq!(bare.validate(&startup_options("multistream", &zero_ticks).unwrap(), &zero_ticks), Err(UsageError::MaxTicksPositive));
}

#[test]
fn policy_args_need_exactly_one_mode() {
    use policy::PolicyArgs;
    let args = |reference, model: Option<&str>| PolicyArgs { policy: "p.json".into(), reference, model: model.map(String::from) };
    assert_eq!(args(true, None).validate(), Ok(()));
    assert_eq!(args(false, Some("m.gguf")).validate(), Ok(()));
    assert_eq!(args(true, Some("m.gguf")).validate(), Err(UsageError::PolicyModeExclusive));
    assert_eq!(args(false, None).validate(), Err(UsageError::PolicyMode));
}

#[cfg(all(target_os = "linux", feature = "cartridge"))]
#[test]
fn cartridge_warnings_follow_the_action_and_the_origin() {
    use startup::{Fallback, IgnoredSetting};
    let parsed = layers(&["cartridge", "inspect", "x.ikv", "--temp", "0.7"], &[("INKSPREN__EFFORT", "low")], Some(r#"{"model": "q4"}"#));
    let startup::Command::Cartridge(args) = &parsed.command else { panic!("cartridge") };
    let warnings = cartridge_warnings(args, &parsed);
    assert_eq!(warnings.len(), 3, "model, effort and temp are not inspect's; nothing else was set");
    assert_eq!((warnings[0].setting, warnings[0].origin), ("model", Origin::File));
    assert_eq!((warnings[1].setting, warnings[1].origin), ("effort", Origin::Env));
    assert_eq!((warnings[2].setting, warnings[2].origin), ("temp", Origin::Cli));
    assert!(matches!(warnings[0].fallback, Fallback::CartridgeAction("inspect")));
    let settings = cartridge_settings(&parsed);
    assert_eq!(settings.model.as_deref(), Some("q4"));
    assert_eq!(settings.temp, Some(0.7));
    assert_eq!(settings.effort.as_deref(), Some("low"));
    assert_eq!(settings.ctx, None, "omitted stays omitted");
    let _ = IgnoredSetting { setting: "", origin: Origin::Cli, backend: Backend::Rocm, fallback: Fallback::MetalDevice };
}

#[cfg(all(feature = "serve", target_os = "linux"))]
#[test]
fn cli_patch_repeats_append_to_the_configured_list_in_order() {
    let configured = Some(r#"{"patches": ["loopcd", "off"]}"#);
    // configured only
    assert_eq!(options_config(&["run"], configured).1.patches, ["loopcd", "off"]);
    // a singleton and repeats on the command line
    assert_eq!(options(&["run", "--patch", "a"]).1.patches, ["a"]);
    assert_eq!(options(&["run", "--patch", "a", "--patch", "b"]).1.patches, ["a", "b"]);
    // both: configured first, then the repeats, in order; each keeps its origin
    let parsed = layers(&["run", "--patch", "c", "--patch", "d"], &[], Some(r#"{"patches": ["a", "b"]}"#));
    assert_eq!(validate("run", &parsed), Ok(()));
    assert_eq!(startup_options("run", &parsed).unwrap().patches, ["a", "b", "c", "d"]);
    assert_eq!((parsed.origin("patches"), parsed.origin("patch")), (Some(Origin::File), Some(Origin::Cli)));
    // `off` keeps its reset meaning wherever it appears in the merged list
    for patches in [["off", "a"], ["a", "off"]] {
        let (_, o) = options_config(&["run"], Some(&format!(r#"{{"patches": {patches:?}}}"#)));
        assert_eq!(inkspren_core::implant::presets::default_bundles("run", &o.patches, o.no_patch), Ok(Vec::new()));
    }
    assert_eq!(options(&["run", "--patch", "a", "--no-patch"]).1.patches, ["a"], "--no-patch is carried separately");
}

#[cfg(all(feature = "serve", target_os = "linux"))]
#[test]
fn cli_tool_prefix_files_replace_the_configured_authorization_set() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("inkspren")).unwrap();
    std::fs::write(dir.path().join(startup::CONFIG_FILE), r#"{"tool_prefix_files": ["b.txt", "a.txt"]}"#).unwrap();
    let config = Some(dir.path().to_path_buf());
    let parse = |args: &[&str]| {
        startup::parse(args.iter().map(|s| s.to_string()), Some(MockEnv::default()), config.clone())
            .unwrap_or_else(|error| panic!("{}: {error:?}", args.join(" ")))
    };
    let resolve = |parsed: &startup::Parsed| startup_options("serve", parsed).unwrap().tool_prefix_files;
    // configured only: the exact configured set, in order
    let files = resolve(&parse(&["serve"]));
    assert_eq!(files, [PathBuf::from("b.txt"), PathBuf::from("a.txt")]);
    assert_eq!(parse(&["serve"]).origin("tool_prefix_files"), Some(Origin::File));
    // a singleton repeat replaces the whole configured set
    assert_eq!(resolve(&parse(&["serve", "--tool-prefix-file", "solo.txt"])), [PathBuf::from("solo.txt")]);
    // repeats replace it with exactly the repeated entries, in order
    assert_eq!(resolve(&parse(&["serve", "--tool-prefix-file", "x.txt", "--tool-prefix-file", "y.txt"])), [PathBuf::from("x.txt"), PathBuf::from("y.txt")]);
    // configured files outside serve are unused, like every serve-only setting; a CLI repeat is scoped
    assert_eq!(validate("run", &parse(&["run"])), Ok(()));
    assert_eq!(validate("run", &parse(&["run", "--tool-prefix-file", "x.txt"])), Err(UsageError::CommandScope { flag: "tool-prefix-file".into(), commands: "serve" }));
    // two repeats of the config-root twin do reach the scope rule (a lone value is a sequence error in Figue)
    assert_eq!(validate("run", &parse(&["run", "--tool-prefix-files", "x.txt", "--tool-prefix-files", "y.txt"])), Err(UsageError::CommandScope { flag: "tool-prefix-files".into(), commands: "serve" }));
    // the WebUI ignores the configured set with the scheduler fallback, by origin
    let warnings = ignored_warnings_on(Backend::Metal, "serve", &parse(&["serve"]));
    assert_eq!(warnings.iter().find(|w| w.setting == "tool_prefix_files").map(|w| (w.origin, w.fallback)), Some((Origin::File, startup::Fallback::WebuiNoScheduler)));
    let _ = dir;
}

#[cfg(all(feature = "serve", target_os = "linux"))]
fn options_config(args: &[&str], config: Option<&str>) -> (String, Opts) {
    let parsed = layers(args, &[], config);
    let command = parsed.command.as_str().to_string();
    validate(&command, &parsed).unwrap_or_else(|error| panic!("{}: {error:?}", args.join(" ")));
    let options = startup_options(&command, &parsed).unwrap();
    (command, options)
}
