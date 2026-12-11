use std::{env, path::PathBuf, process::Command};

fn run(cmd: &mut Command) {
    let status = cmd.status().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
    assert!(status.success(), "{cmd:?} failed with {status}");
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    for variable in ["CUPQC_SDK_DIR", "CUDA_PATH", "CUDA_ARCH"] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    let sdk = env::var_os("CUPQC_SDK_DIR").expect("set CUPQC_SDK_DIR to the extracted cuPQC SDK");
    let sdk = PathBuf::from(sdk)
        .canonicalize()
        .expect("CUPQC_SDK_DIR must exist");
    let nvcc = match env::var_os("CUDA_PATH") {
        Some(root) => PathBuf::from(root).join("bin/nvcc"),
        None => env::split_paths(&env::var_os("PATH").unwrap_or_default())
            .map(|path| path.join("nvcc"))
            .find(|path| path.is_file())
            .expect("set CUDA_PATH or put nvcc on PATH"),
    };
    let nvcc = nvcc.canonicalize().expect("CUDA nvcc compiler missing");
    let toolkit = nvcc.parent().unwrap().parent().unwrap();
    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_120".into());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let source =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("src/cuda/bridge.cu");
    println!("cargo:rerun-if-changed={}", source.display());
    let libs = sdk.join("lib");
    for path in [
        sdk.join("include"),
        libs.join("libcupqc-pk.a"),
        libs.join("libcupqc-hash.a"),
    ] {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    let compiler = || {
        let mut cmd = Command::new(&nvcc);
        cmd.current_dir(&out)
            .args(["-std=c++17", "-O3", "-dlto", "-Xcompiler=-fPIC", "-arch"])
            .arg(&arch);
        cmd
    };
    let mut compile = compiler();
    for include in ["include", "include/cupqc", "include/commondx"] {
        compile.arg("-I").arg(sdk.join(include));
    }
    run(compile.arg("-dc").arg(source).args(["-o", "bridge.o"]));
    run(compiler()
        .args(["-dlink", "bridge.o", "-L"])
        .arg(&libs)
        .args(["-lcupqc-pk", "-lcupqc-hash", "-o", "device_link.o"]));
    run(Command::new("ar").current_dir(&out).args([
        "crs",
        "liblatrust_cuda.a",
        "bridge.o",
        "device_link.o",
    ]));

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    for dir in [
        out,
        libs,
        toolkit.join("lib64"),
        toolkit.join("targets").join(format!("{target_arch}-linux/lib")),
    ] {
        if dir.is_dir() {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
    }
    // Include nvcc's device registration object when linking the host executable.
    println!("cargo:rustc-link-lib=static:+whole-archive=latrust_cuda");
    for lib in ["cupqc-pk", "cupqc-hash", "cudadevrt"] {
        println!("cargo:rustc-link-lib=static:-bundle={lib}");
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
