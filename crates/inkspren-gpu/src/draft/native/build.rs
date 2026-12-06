use std::{env, ffi::OsStr, path::Path, process::Command};

pub(super) fn compile(hipcc: &OsStr, out: &Path, targets: &[String], rocm_lib: Option<&Path>) {
    let root = Path::new("src/draft/native");
    let vendor = root.join("vendor/nib");
    println!("cargo:rerun-if-changed={}", root.display());
    println!("cargo:rerun-if-env-changed=AR");
    assert!(
        !targets.is_empty(),
        "draft build requires at least one ROCm offload target"
    );
    let offload_args: Vec<String> = targets
        .iter()
        .map(|target| format!("--offload-arch={target}"))
        .collect();
    let archive = out.join("libinkling_native_draft.a");
    let mut objects = Vec::new();
    for source in [
        root.join("bridge.hip"),
        vendor.join("dspark_mtp.cpp"),
        vendor.join("dflash2_mtp.cpp"),
        vendor.join("kernels_dspark_mtp.hip"),
        vendor.join("kernels_dflash2_mtp.hip"),
        vendor.join("kernels_step7j_fdot2.hip"),
        vendor.join("repack_k.hip"),
    ] {
        let object = out.join(source.file_name().unwrap()).with_extension("o");
        let status = Command::new(hipcc)
            .args(&offload_args)
            .args([
                "-mno-wavefrontsize64",
                "--no-offload-compress",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-ffunction-sections",
                "-fdata-sections",
                "-fvisibility=hidden",
                "-Werror",
                "-I",
            ])
            .arg(&vendor)
            .args(["-c", "-x", "hip"])
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .status()
            .unwrap_or_else(|error| panic!("could not run {hipcc:?}: {error}"));
        assert!(
            status.success(),
            "HIP draft compilation failed for {}",
            source.display()
        );
        objects.push(object);
    }
    let ar = env::var_os("AR").unwrap_or_else(|| "ar".into());
    let status = Command::new(&ar)
        .arg("crs")
        .arg(&archive)
        .args(objects)
        .status()
        .unwrap_or_else(|error| panic!("could not run {ar:?}: {error}"));
    assert!(status.success(), "could not archive the native draft");
    println!("cargo:rustc-link-search=native={}", out.display());
    if let Some(lib) = rocm_lib {
        println!("cargo:rustc-link-search=native={}", lib.display());
    }
    println!("cargo:rustc-link-lib=static=inkling_native_draft");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
