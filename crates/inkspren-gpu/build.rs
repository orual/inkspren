use std::{
    env,
    ffi::OsString,
    path::{Path, PathBuf},
    process::Command,
    sync::Mutex,
    thread,
};

#[path = "src/draft/native/build.rs"]
mod draft_build;

const KERNELS: &[(&str, &str, &[&str])] = &[
    ("state", "state", &[]),
    ("prefill_graph_state", "state", &["-DINK_PREFILL_GRAPH"]),
    (
        "prefill_graph_attention",
        "attention",
        &["-DINK_PREFILL_GRAPH"],
    ),
    (
        "prefill_graph_combine",
        "attention",
        &["-DINK_PREFILL_GRAPH", "-DINK_BATCH_COMBINE_ONLY"],
    ),
    (
        "prefill_graph_full",
        "attention",
        &["-DINK_PREFILL_GRAPH", "-DINK_FULL_ATTN_ONLY"],
    ),
    (
        "prefill_graph_swa",
        "attention",
        &["-DINK_PREFILL_GRAPH", "-DINK_SWA_ATTN_ONLY"],
    ),
    (
        "prefill_graph_tensor",
        "tensor_attention",
        &["-DINK_PREFILL_GRAPH"],
    ),
    (
        "prefill_graph_swa_tensor",
        "tensor_attention",
        &["-DINK_PREFILL_GRAPH", "-DINK_SWA_TENSOR"],
    ),
    (
        "kv8_prefill_graph_attention",
        "attention",
        &["-DINK_PREFILL_GRAPH", "-DINK_KV8"],
    ),
    (
        "kv8_prefill_graph_full",
        "attention",
        &["-DINK_PREFILL_GRAPH", "-DINK_KV8", "-DINK_FULL_ATTN_ONLY"],
    ),
    (
        "kv8_prefill_graph_swa",
        "attention",
        &["-DINK_PREFILL_GRAPH", "-DINK_KV8", "-DINK_SWA_ATTN_ONLY"],
    ),
    (
        "kv8_prefill_graph_tensor",
        "tensor_attention",
        &["-DINK_PREFILL_GRAPH", "-DINK_KV8"],
    ),
    (
        "kv8_prefill_graph_swa_tensor",
        "tensor_attention",
        &["-DINK_PREFILL_GRAPH", "-DINK_KV8", "-DINK_SWA_TENSOR"],
    ),
    ("multistream", "multistream", &[]),
    ("typed_policy", "typed_policy", &[]),
    ("matvec", "matvec", &[]),
    ("routed_q4", "routed_q4", &[]),
    ("routed_gu", "routed_gu", &[]),
    ("routed_down_q8", "routed_down_q8", &[]),
    ("routed_mmvq", "routed_mmvq", &[]),
    ("wsp_sparse", "wsp_sparse", &[]),
    ("persona_lora", "persona_lora", &[]),
    ("attention", "attention", &[]),
    ("kv8_attention", "attention", &["-DINK_KV8"]),
    (
        "kv8_full_attention",
        "attention",
        &["-DINK_KV8", "-DINK_FULL_ATTN_ONLY"],
    ),
    (
        "kv8_sliding_attention",
        "attention",
        &["-DINK_KV8", "-DINK_SWA_ATTN_ONLY"],
    ),
    ("kv8_tensor_attention", "tensor_attention", &["-DINK_KV8"]),
    (
        "kv8_swa_tensor_attention",
        "tensor_attention",
        &["-DINK_KV8", "-DINK_SWA_TENSOR"],
    ),
    ("loopcd", "loopcd", &[]),
    ("ctrl_b1", "ctrl_b1", &[]),
    ("ctrl_row", "ctrl_row", &[]),
    ("mix_b1", "mix_b1", &[]),
    ("paged_attention", "paged_attention", &[]),
    ("wht_attention", "wht_attention", &[]),
    ("kv8_paged_attention", "paged_attention", &["-DINK_KV8"]),
    ("paged_tensor", "paged_tensor", &[]),
    ("kv8_paged_tensor", "paged_tensor", &["-DINK_KV8"]),
    ("attn_output", "attn_output", &[]),
    ("q8_wmma", "q8_wmma", &[]),
    ("qk_wmma", "qk_wmma", &[]),
    ("attn_combine", "attention", &["-DINK_BATCH_COMBINE_ONLY"]),
    ("full_attention", "attention", &["-DINK_FULL_ATTN_ONLY"]),
    ("sliding_attention", "attention", &["-DINK_SWA_ATTN_ONLY"]),
    ("tensor_attention", "tensor_attention", &[]),
    (
        "swa_tensor_attention",
        "tensor_attention",
        &["-DINK_SWA_TENSOR"],
    ),
];

fn cuda_gencode_args(nvcc: &OsString) -> Vec<String> {
    if let Ok(raw) = env::var("INK_CUDA_ARCHS") {
        return raw
            .split(',')
            .map(str::trim)
            .map(|arch| {
                let digits = arch.strip_prefix("sm_").unwrap_or(arch);
                let sm = digits.parse::<u16>().ok().filter(|&n| n >= 75);
                assert!(
                    sm.is_some() && digits.bytes().all(|c| c.is_ascii_digit()),
                    "invalid INK_CUDA_ARCHS entry {arch:?}; expected SM 75 or newer"
                );
                format!("--generate-code=arch=compute_{digits},code=sm_{digits}")
            })
            .collect();
    }

    let list = Command::new(nvcc)
        .arg("--list-gpu-code")
        .output()
        .unwrap_or_else(|error| panic!("could not run CUDA compiler {nvcc:?}: {error}"));
    assert!(
        list.status.success(),
        "nvcc --list-gpu-code failed: {}",
        String::from_utf8_lossy(&list.stderr)
    );
    let supported = String::from_utf8_lossy(&list.stdout);
    let targets: Vec<_> = ["75", "80", "86", "89", "120"]
        .into_iter()
        .filter(|arch| supported.lines().any(|l| l.trim() == format!("sm_{arch}")))
        .collect();
    assert!(
        !targets.is_empty(),
        "nvcc at {nvcc:?} reported none of sm_75/80/86/89/120; set INK_CUDA_ARCHS for another supported architecture"
    );
    let mut args: Vec<_> = targets
        .iter()
        .map(|arch| format!("--generate-code=arch=compute_{arch},code=sm_{arch}"))
        .collect();
    let ptx = targets
        .iter()
        .rev()
        .find(|&&arch| arch != "120")
        .unwrap_or_else(|| targets.last().unwrap());
    args.push(format!(
        "--generate-code=arch=compute_{ptx},code=compute_{ptx}"
    ));
    args
}

const SUPPORTED_ROCM_ARCHS: &[&str] = &[
    // RDNA 4 (Wave32 + native GFX12 WMMA)
    "gfx1201", "gfx1200",
    // RDNA 3 / 3.5 (Wave32 + native GFX11 WMMA)
    "gfx1151", "gfx1150", "gfx1103", "gfx1102", "gfx1101", "gfx1100",
    // RDNA 2 (Wave32 + hardware sdot4 + Wave32 WMMA fallback)
    "gfx1030", "gfx1031", "gfx1032", "gfx1034", "gfx1035", "gfx1036",
];

fn rocm_archs() -> Vec<String> {
    let raw = env::var("INK_ROCM_ARCH").unwrap_or_else(|_| "gfx1201".to_owned());
    if raw.trim().eq_ignore_ascii_case("all") {
        return SUPPORTED_ROCM_ARCHS.iter().map(|s| (*s).to_owned()).collect();
    }
    let mut targets = Vec::new();
    for entry in raw.split(',') {
        let arch = entry.trim();
        if arch.is_empty() {
            continue;
        }
        assert!(
            SUPPORTED_ROCM_ARCHS.contains(&arch),
            "invalid INK_ROCM_ARCH entry {arch:?}; supported Wave32 targets: {}",
            SUPPORTED_ROCM_ARCHS.join(", ")
        );
        if !targets.iter().any(|existing| existing == arch) {
            targets.push(arch.to_owned());
        }
    }
    assert!(
        !targets.is_empty(),
        "INK_ROCM_ARCH must specify at least one supported Wave32 target ({})",
        SUPPORTED_ROCM_ARCHS.join(", ")
    );
    targets
}

fn rocm_lib_dir() -> Option<PathBuf> {
    env::var_os("ROCM_PATH")
        .filter(|path| !path.is_empty())
        .map(|path| PathBuf::from(path).join("lib"))
        .or_else(|| {
            let default = PathBuf::from("/opt/rocm/lib");
            default.is_dir().then_some(default)
        })
}

fn compile_rocm(
    compiler: &OsString,
    archs: &[String],
    source: &str,
    defines: &[&str],
    iq3: bool,
    module: &str,
    output: &Path,
) {
    let mut command = Command::new(compiler);
    if module == "matvec" && iq3 {
        command.arg("-DINK_ROCM_IQ3");
    }
    command.args(defines).arg("--genco");
    for arch in archs {
        command.arg(format!("--offload-arch={arch}"));
    }
    let status = command
        .args([
            "-mno-wavefrontsize64",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            source,
            "-o",
        ])
        .arg(output)
        .status()
        .unwrap_or_else(|error| {
            panic!("could not run {compiler:?}; use the ROCm dev shell: {error}")
        });
    assert!(status.success(), "HIP compilation failed for {source}");
}

fn compile_cuda(
    compiler: &OsString,
    gencodes: &[String],
    source: &str,
    defines: &[&str],
    iq3: bool,
    module: &str,
    output: &Path,
) {
    let mut command = Command::new(compiler);
    if module == "matvec" && iq3 {
        command.arg("-DINK_ROCM_IQ3");
    }
    let status = command
        .args(defines)
        .args(gencodes)
        .args([
            "-x",
            "cu",
            "--fatbin",
            "-std=c++17",
            "-O3",
            "--fmad=false",
            "-Xcompiler=-Wall,-Wextra,-Wno-unused-parameter",
            "-Isrc/kernels",
            source,
            "-o",
        ])
        .arg(output)
        .status()
        .unwrap_or_else(|error| {
            panic!("could not run {compiler:?}; ensure CUDA nvcc is on PATH: {error}")
        });
    assert!(status.success(), "CUDA compilation failed for {source}");
}

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    let rocm = env::var_os("CARGO_FEATURE_ROCM").is_some();
    let cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();
    assert!(
        !(rocm && cuda),
        "enable either the `rocm` or `cuda` Cargo feature on Linux, not both"
    );
    if !rocm && !cuda {
        return;
    }

    println!("cargo:rerun-if-changed=src/kernels");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=INK_ROCM_ARCH");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=INK_CUDA_ARCHS");

    let q4 = env::var_os("CARGO_FEATURE_Q4").is_some();
    let iq3 = env::var_os("CARGO_FEATURE_IQ3").is_some();
    assert!(
        q4 || iq3,
        "enable at least one weight format feature (`q4` and/or `iq3`, e.g. `rocm-q4`, `rocm-iq3`, or `rocm,q4,iq3`) with `rocm` or `cuda`"
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));

    let mut jobs = Vec::new();
    for &(module, stem, defines) in KERNELS {
        if (module.starts_with("prefill_graph_") || module.starts_with("kv8_prefill_graph_"))
            && !(rocm && iq3)
        {
            continue;
        }
        if module == "routed_q4" && !q4 {
            continue;
        }
        let source = format!("src/kernels/{stem}.hip");
        if matches!(
            module,
            "routed_gu" | "routed_down_q8" | "routed_mmvq" | "qk_wmma"
        ) && !iq3
            && !(module == "qk_wmma" && cuda && q4)
        {
            continue;
        }
        jobs.push((
            module,
            source,
            defines,
            out.join(format!("{module}.module")),
        ));
    }

    let compiler = if cuda {
        env::var_os("NVCC").unwrap_or_else(|| "nvcc".into())
    } else {
        env::var_os("HIPCC").unwrap_or_else(|| "hipcc".into())
    };
    let gencodes = if cuda {
        cuda_gencode_args(&compiler)
    } else {
        Vec::new()
    };
    let rocm_targets = if rocm {
        let targets = rocm_archs();
        println!("cargo:rustc-env=INK_ROCM_ARCH={}", targets.join(","));
        targets
    } else {
        Vec::new()
    };

    let cargo_jobs = env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse::<std::num::NonZeroUsize>().ok())
        .map_or(1, |n| n.get());
    let workers = thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(cargo_jobs)
        .min(jobs.len());
    let queue = Mutex::new(jobs.into_iter());
    thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let Some((module, source, defines, output)) = queue.lock().unwrap().next() else {
                    break;
                };
                if cuda {
                    compile_cuda(&compiler, &gencodes, &source, defines, iq3, module, &output);
                } else {
                    compile_rocm(
                        &compiler,
                        &rocm_targets,
                        &source,
                        defines,
                        iq3,
                        module,
                        &output,
                    );
                }
            });
        }
    });

    if rocm {
        let rocm_lib = rocm_lib_dir();
        if iq3 {
            draft_build::compile(&compiler, &out, &rocm_targets, rocm_lib.as_deref());
        }
        if let Some(lib) = rocm_lib {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
        }
    }
}
