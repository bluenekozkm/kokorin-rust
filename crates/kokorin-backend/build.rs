use std::path::{Path, PathBuf};
use std::process::Command;

/// Locates hipBLASLt (header + shared library).
fn find_hipblaslt() -> bool {
    let header = [
        "/usr/include/hipblaslt/hipblaslt.h",
        "/usr/local/include/hipblaslt/hipblaslt.h",
        "/opt/rocm/include/hipblaslt/hipblaslt.h",
    ]
    .iter()
    .any(|p| Path::new(p).exists());
    if !header {
        return false;
    }
    Command::new("sh")
        .arg("-c")
        .arg("ldconfig -p | grep -q 'libhipblaslt\\.so '")
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn main() {
    let sources = [
        "runtime.cpp",
        "gemm.cpp",
        "elementwise.cpp",
        "transform.cpp",
        "norms.cpp",
        "vae.cpp",
        "attention.cpp",
    ];

    println!("cargo:rerun-if-changed=src/kernels/kokorin_hip.h");
    println!("cargo:rerun-if-changed=src/kernels/common.hpp");
    for src in &sources {
        println!("cargo:rerun-if-changed=src/kernels/{src}");
    }

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());

    // Search for hipcc
    let hipcc_candidates = ["hipcc", "/usr/bin/hipcc", "/opt/rocm/bin/hipcc"];
    let hipcc = hipcc_candidates
        .iter()
        .find(|&&cmd| Command::new(cmd).arg("--version").output().is_ok())
        .copied();

    let gpu_tests_enabled = std::env::var("CARGO_FEATURE_GPU_TESTS").is_ok();

    match hipcc {
        Some(compiler) => {
            let arch = std::env::var("HIP_ARCH").unwrap_or_else(|_| "gfx1201".to_string());
            let lib_path = out_dir.join("libkokorin_hip.a");

            let have_hipblaslt = find_hipblaslt();
            if have_hipblaslt {
                println!("cargo:rustc-cfg=has_hipblaslt");
                println!("cargo:rustc-link-lib=dylib=hipblaslt");
            } else {
                println!("cargo:warning=hipBLASLt not found; GEMM falls back to the SIMT kernel");
            }

            let mut obj_paths = Vec::new();

            for src in &sources {
                let stem = Path::new(src).file_stem().unwrap().to_str().unwrap();
                let obj_path = out_dir.join(format!("{stem}.o"));

                let mut args: Vec<String> = vec![
                    "-O3".into(),
                    "-fPIC".into(),
                    format!("--offload-arch={arch}"),
                    "-Isrc/kernels".into(),
                    "-c".into(),
                    format!("src/kernels/{src}"),
                    "-o".into(),
                    obj_path.display().to_string(),
                ];
                if have_hipblaslt {
                    args.insert(0, "-DKOKORIN_HAVE_HIPBLASLT=1".into());
                }

                let status = Command::new(compiler)
                    .args(&args)
                    .status()
                    .unwrap_or_else(|e| panic!("Failed to execute hipcc for {src}: {e}"));

                if !status.success() {
                    panic!("hipcc compilation failed for {src} ({arch})");
                }

                obj_paths.push(obj_path);
            }

            let _ = std::fs::remove_file(&lib_path);
            let mut ar_cmd = Command::new("ar");
            ar_cmd.arg("crs").arg(&lib_path);
            for obj in &obj_paths {
                ar_cmd.arg(obj);
            }

            let ar_status = ar_cmd
                .status()
                .expect("Failed to execute ar to create libkokorin_hip.a");

            if !ar_status.success() {
                panic!("ar archive creation failed");
            }

            println!("cargo:rustc-link-search=native={}", out_dir.display());
            println!("cargo:rustc-link-lib=static=kokorin_hip");
            println!("cargo:rustc-link-search=native=/usr/lib64");
            println!("cargo:rustc-link-lib=dylib=amdhip64");
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-cfg=has_hip");
        }
        None => {
            if gpu_tests_enabled {
                panic!("hipcc compiler not found, but feature 'gpu-tests' was requested!");
            } else {
                println!("cargo:warning=hipcc not found. GPU backend disabled, CPU mode active.");
            }
        }
    }
}
