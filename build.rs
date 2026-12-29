use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=native");
    println!("cargo:rerun-if-changed=include");
    for key in ["CUDA_HOME", "BLAZE_CUDA_ARCHS", "NVCC", "NVCC_CCBIN"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let mut cpp = cc::Build::new();
    cpp.cpp(true)
        .std("c++17")
        .file("native/cpu.cpp")
        .file("native/api.cpp")
        .flag_if_supported("-fno-math-errno")
        .flag_if_supported("-ffp-contract=fast")
        .flag_if_supported("-fopenmp-simd");
    if env::var_os("CARGO_FEATURE_NATIVE_CPU").is_some() {
        // Only tune for the build machine; a cross compiler would otherwise
        // receive `-mcpu=native` for the wrong architecture.
        let host = env::var("HOST").unwrap_or_default();
        let target = env::var("TARGET").unwrap_or_default();
        if !host.is_empty() && host == target {
            if env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "aarch64" {
                cpp.flag_if_supported("-mcpu=native");
            } else {
                cpp.flag_if_supported("-march=native");
            }
        }
    }
    let cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();
    if cuda {
        cpp.define("BLAZE_CUDA", None);
        let root =
            PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
        let nvcc = env::var_os("NVCC").unwrap_or_else(|| root.join("bin/nvcc").into());
        let obj = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("cuda.o");
        let mut command = Command::new(nvcc);
        command
            .args([
                "-O3",
                "-std=c++17",
                "-Xcompiler=-fPIC",
                "-c",
                "native/cuda.cu",
                "-o",
            ])
            .arg(&obj);
        if let Some(ccbin) = env::var_os("NVCC_CCBIN").filter(|v| !v.is_empty()) {
            command.arg("-ccbin").arg(ccbin);
        }
        let archs = env::var("BLAZE_CUDA_ARCHS").unwrap_or_else(|_| "90,100,103,120,121".into());
        for arch in archs.split(',') {
            assert!(
                !arch.is_empty() && arch.bytes().all(|c| c.is_ascii_digit()),
                "invalid SM number"
            );
            command.arg(format!("-gencode=arch=compute_{arch},code=sm_{arch}"));
        }
        command.arg("-gencode=arch=compute_90,code=compute_90");
        assert!(command
            .status()
            .expect("Set CUDA_HOME to a CUDA Toolkit installation")
            .success());
        cpp.object(obj);
        let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
        let mut dirs = vec![root.join("lib64"), root.join("lib")];
        if !arch.is_empty() {
            // CUDA runfile and distro layouts on x86-64 and Arm64 Grace hosts.
            let target = root.join("targets").join(format!("{arch}-linux"));
            dirs.push(target.join("lib"));
            dirs.push(target.join("lib64"));
        }
        let triplet = match arch.as_str() {
            "aarch64" => Some("aarch64-linux-gnu"),
            "x86_64" => Some("x86_64-linux-gnu"),
            _ => None,
        };
        if let Some(triplet) = triplet {
            dirs.push(root.join("lib").join(triplet));
        }
        for dir in dirs {
            if dir.exists() {
                println!("cargo:rustc-link-search=native={}", dir.display());
            }
        }
        // Keep the nominal lib64/lib paths even when CUDA_HOME is a staging
        // directory populated later in the build.
        for dir in ["lib64", "lib"] {
            let path = root.join(dir);
            if !path.exists() {
                println!("cargo:rustc-link-search=native={}", path.display());
            }
        }
    }
    cpp.compile("blaze_kernels");
    // With GNU ld --as-needed, the archive referencing these symbols must
    // precede the CUDA libraries. Reject an unloadable shared object at link time.
    if cuda {
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=cudart");
    }
    if env::var("CARGO_CFG_TARGET_OS").unwrap() == "linux" {
        println!("cargo:rustc-link-arg-cdylib=-Wl,-z,defs");
    }
}
