use std::{env, path::PathBuf, process::Command};

const REV: &str = "d8d390125964c7f1c60d5f1e0e5d9656e5614852";

fn main() {
    println!("cargo:rerun-if-changed=cuda");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    for name in ["CUDA_HOME", "GEMMUL8_ROOT"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").expect("set CUDA_HOME to CUDA >= 12.9"));
    let upstream =
        PathBuf::from(env::var_os("GEMMUL8_ROOT").expect("set GEMMUL8_ROOT to GEMMul8 v3.5.7"));
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .current_dir(&upstream)
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "git {args:?} failed");
        String::from_utf8(output.stdout).unwrap()
    };
    assert_eq!(git(&["rev-parse", "HEAD"]).trim(), REV);
    assert!(
        git(&["status", "--porcelain", "--", "include", "src"]).is_empty(),
        "use a clean GEMMul8 checkout"
    );
    for path in ["include", "src", ".git/HEAD"] {
        println!("cargo:rerun-if-changed={}", upstream.join(path).display());
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let status = Command::new(cuda.join("bin/nvcc"))
        .args(["-std=c++20", "-arch=sm_80", "-O3", "-Xcompiler=-fPIC", "-I"])
        .arg(&upstream)
        .args(["--lib", "cuda/scaling.cu", "cuda/rowwise.cu", "-o"])
        .arg(out.join("libt4a_scaling.a"))
        .status()
        .expect("running nvcc");
    assert!(status.success(), "building CUDA scaling failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    for dir in ["lib64", "lib"] {
        println!(
            "cargo:rustc-link-search=native={}",
            cuda.join(dir).display()
        );
    }
    println!("cargo:rustc-link-lib=static=t4a_scaling");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
