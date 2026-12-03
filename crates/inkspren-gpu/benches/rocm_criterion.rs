use std::path::{Path, PathBuf};
use std::time::Duration;

use criterion::{
    black_box, criterion_group, criterion_main, BenchmarkId, Criterion, SamplingMode, Throughput,
};
use inkspren_core::assets::{self, TargetChoice, TargetKind};
use inkspren_core::guidance::Guidance;
use inkspren_core::runtime::{ConcurrencyOptions, DrafterChoice, GpuProfile, Kv4Selection, Opts};
use inkspren_gpu::bench_api::BenchSession;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn resolve_iq3_model() -> Option<String> {
    if let Ok(p) = std::env::var("INK_BENCH_MODEL") {
        if Path::new(&p).is_file() {
            return Some(p);
        }
    }
    assets::resolve_target(TargetChoice::Registered(TargetKind::Iq3))
        .ok()
        .map(|p| p.to_string_lossy().to_string())
}

fn base_opts(model: &str, kv_exact: bool, kv4: Option<Kv4Selection>, drafter: DrafterChoice, no_patch: bool) -> Opts {
    Opts {
        host: std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
        port: 8899,
        port_configured: false,
        stop: 0,
        parking: Default::default(),
        tool_prefix_files: Vec::new(),
        cartridge_dirs: Vec::new(),
        cartridge_min_tokens: 128,
        cartridge_warm_tail: 0,
        concurrency: ConcurrencyOptions::default(),
        kv8: false,
        kv_disk: false,
        kv_v8_on_spill: false,
        kv4,
        kv_exact,
        sparse: Default::default(),
        reuse_prefix_tokens: None,
        local_slots: false,
        guidance: Guidance::Hidden,
        gpu_profile: Some(GpuProfile::Fast),
        patches: Vec::new(),
        no_patch,
        loop_break: 2,
        drafter,
        registered_iq3: true,
        model: model.to_string(),
        prompt: String::new(),
        n: 128,
        ctx: Some(20_480),
        raw: false,
        effort: "0.2".to_string(),
        reference: String::new(),
        quiet: true,
        system: String::new(),
        temp: 0.0,
        top_p: 0.95,
        top_k: 64,
        seed: 42,
        seed_set: true,
        hide_thinking: false,
        n_set: true,
        adapter: None,
        max_kv: 0,
        max_ticks: None,
        silence_penalty: 0.0,
    }
}

fn build_prefill_text(target_approx_tokens: usize) -> String {
    let base = std::fs::read_to_string(repo_root().join("ref/long_prompt.txt"))
        .expect("read ref/long_prompt.txt");
    if target_approx_tokens <= 128 {
        return "Summarize the key tradeoff between sliding-window attention and full attention in two sentences.".to_string();
    }
    if target_approx_tokens <= 2600 {
        return base;
    }
    let reps = (target_approx_tokens / 2394).max(1);
    let mut out = String::with_capacity(base.len() * reps + 512);
    for i in 0..reps {
        out.push_str(&format!("\n\n### Archive Section {:03}\n", i + 1));
        out.push_str(&base);
    }
    out.push_str("\n\nState the final archive section number.");
    out
}

fn sample_count() -> usize {
    std::env::var("INK_CRITERION_SAMPLES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(15)
        .max(10)
}

fn arm_selected(group: &str, arm_name: &str) -> bool {
    match std::env::var("INK_CRITERION_ARM") {
        Ok(val) if !val.trim().is_empty() => {
            let full = format!("{group}/{arm_name}");
            val.split(',').any(|tok| {
                let t = tok.trim();
                t == arm_name || t == full || t == group
            })
        }
        _ => true,
    }
}

fn bench_rocm_prefill(c: &mut Criterion) {
    let Some(model) = resolve_iq3_model() else {
        eprintln!("skipping rocm_prefill criterion bench (IQ3 model not cached)");
        return;
    };

    let arms: &[(&str, bool, Option<Kv4Selection>)] = &[
        ("kv8_default", false, None),
        ("fp16_exact", true, None),
        ("kv4_sparse", false, Some(Kv4Selection::Sparse)),
    ];
    let lengths: &[(&str, usize)] = &[
        ("short_64", 64),
        ("medium_2.4k", 2400),
        ("long_11.4k", 11400),
    ];

    let mut group = c.benchmark_group("rocm_prefill");
    group.sampling_mode(SamplingMode::Flat);
    group.sample_size(sample_count());
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(40));

    for &(arm_name, kv_exact, kv4) in arms {
        if !arm_selected("rocm_prefill", arm_name) {
            continue;
        }
        let opts = base_opts(&model, kv_exact, kv4, DrafterChoice::Off, false);
        let mut session = BenchSession::open(&opts).expect("open ROCm prefill bench session");

        for &(len_label, approx_tok) in lengths {
            let text = build_prefill_text(approx_tok);
            let mut pf_opts = opts.clone();
            pf_opts.effort = "0.0".to_string();
            let tokens = session.encode_turn(&pf_opts, &text);
            // One untimed warmup to compile/populate kernels and graph state.
            let _ = session.prefill_timed(&tokens).expect("warmup prefill");

            group.throughput(Throughput::Elements(tokens.len() as u64));
            group.bench_with_input(
                BenchmarkId::new(arm_name, format!("{len_label}_{}tok", tokens.len())),
                &tokens,
                |b, toks| {
                    b.iter_custom(|iters| {
                        let mut total = Duration::ZERO;
                        for _ in 0..iters {
                            total += black_box(session.prefill_timed(black_box(toks)).unwrap());
                        }
                        total
                    })
                },
            );
        }
        // Synchronously drain async HIP frees before opening the next arm on 16 GiB VRAM.
        session.close().expect("retire ROCm prefill bench session");
    }
    group.finish();
}

fn bench_rocm_decode(c: &mut Criterion) {
    let Some(model) = resolve_iq3_model() else {
        eprintln!("skipping rocm_decode criterion bench (IQ3 model not cached)");
        return;
    };

    let decode_tokens: usize = 128;
    let prompt = "Write a concise C++17 red-black tree insertion implementation with left/right rotations and fixup logic.";

    let arms: &[(&str, bool, Option<Kv4Selection>, DrafterChoice, bool, f32)] = &[
        ("kv8_default_greedy", false, None, DrafterChoice::Auto, false, 0.0),
        ("kv8_default_sampled", false, None, DrafterChoice::Auto, false, 0.7),
        ("fp16_exact_greedy", true, None, DrafterChoice::Auto, false, 0.0),
        ("kv4_sparse_greedy", false, Some(Kv4Selection::Sparse), DrafterChoice::Auto, false, 0.0),
        ("kv8_no_escape_greedy", false, None, DrafterChoice::Auto, true, 0.0),
        ("kv8_no_drafter_greedy", false, None, DrafterChoice::Off, false, 0.0),
    ];

    let mut group = c.benchmark_group("rocm_decode");
    group.sampling_mode(SamplingMode::Flat);
    group.sample_size(sample_count());
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(30));
    group.throughput(Throughput::Elements(decode_tokens as u64));

    for &(arm_name, kv_exact, kv4, drafter, no_patch, temp) in arms {
        if !arm_selected("rocm_decode", arm_name) {
            continue;
        }
        let opts = base_opts(&model, kv_exact, kv4, drafter, no_patch);
        let mut session = BenchSession::open(&opts).expect("open ROCm decode bench session");
        let prompt_toks = session.encode_turn(&opts, prompt);
        // Untimed warmup captures verify graphs before Criterion starts timing.
        let _ = session
            .decode_timed(&prompt_toks, decode_tokens, temp, 42)
            .expect("warmup decode");

        group.bench_function(BenchmarkId::new(arm_name, format!("{decode_tokens}tok")), |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for i in 0..iters {
                    let (n, dt) = session
                        .decode_timed(black_box(&prompt_toks), decode_tokens, temp, 42 + i)
                        .unwrap();
                    black_box(n);
                    total += dt;
                }
                total
            })
        });
        session.close().expect("retire ROCm decode bench session");
    }
    group.finish();
}

criterion_group!(benches, bench_rocm_prefill, bench_rocm_decode);
criterion_main!(benches);
