use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_windows_cuda_root() -> Option<PathBuf> {
    if let Ok(cuda) = env::var("CUDA_PATH") {
        let p = PathBuf::from(cuda);
        if p.join("bin").join("nvcc.exe").exists() {
            return Some(p);
        }
    }
    let mut roots = vec![PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")];
    if let Ok(lad) = env::var("LOCALAPPDATA") {
        roots.push(PathBuf::from(lad).join("CUDA"));
    }
    for root in roots {
        if let Ok(rd) = std::fs::read_dir(&root) {
            let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            dirs.sort();
            dirs.reverse();
            for d in dirs {
                if d.join("bin").join("nvcc.exe").exists() {
                    return Some(d);
                }
            }
        }
    }
    None
}

fn find_msvc_tool(name: &str) -> Option<PathBuf> {
    let vs_roots = [
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC",
    ];
    for root in vs_roots {
        if let Ok(rd) = std::fs::read_dir(root) {
            let mut vers: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            vers.sort();
            vers.reverse();
            for v in vers {
                let p = v.join("bin").join("Hostx64").join("x64").join(name);
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=kernels/muon_cuda.cu");
    println!("cargo:rerun-if-env-changed=PT_CUDA_ARCH");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    // Default x86_64 build emits a multi-arch fatbin covering Ampere (sm_80/86 BF16),
    // Ada (sm_89 FP8), Hopper (sm_90 FP8), and Blackwell (sm_120 FP8 + PTX forward-compat).
    // Override with e.g. PT_CUDA_ARCH=sm_120 (or comma-separated sm_89,sm_120) for faster local rebuilds.
    let arch_spec = env::var("PT_CUDA_ARCH").unwrap_or_else(|_| {
        if cfg!(target_arch = "aarch64") {
            "sm_121".to_string()
        } else {
            "sm_80,sm_86,sm_89,sm_90,sm_120".to_string()
        }
    });

    let (nvcc, cuda_root_win) = if cfg!(windows) {
        let root = find_windows_cuda_root().expect("Could not find CUDA Toolkit on Windows (set CUDA_PATH)");
        let n = root.join("bin").join("nvcc.exe");
        (n, Some(root))
    } else {
        let n = env::var("NVCC").ok().map(PathBuf::from)
            .or_else(|| env::var("CUDA_HOME").ok().map(|p| PathBuf::from(p).join("bin").join("nvcc")).filter(|p| p.exists()))
            .or_else(|| env::var("CUDA_PATH").ok().map(|p| PathBuf::from(p).join("bin").join("nvcc")).filter(|p| p.exists()))
            .or_else(|| { let p = PathBuf::from("/usr/local/cuda/bin/nvcc"); p.exists().then_some(p) })
            .unwrap_or_else(|| PathBuf::from("nvcc"));
        (n, None)
    };

    let obj = out_dir.join(if cfg!(windows) { "muon_cuda.obj" } else { "muon_cuda.o" });
    let lib = out_dir.join(if cfg!(windows) { "muon_cuda.lib" } else { "libmuon_cuda.a" });

    let mut cmd = Command::new(&nvcc);
    cmd.args(["-O3", "--use_fast_math", "-std=c++17"]);
    let archs: Vec<&str> = arch_spec.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    for (idx, a) in archs.iter().enumerate() {
        let num = a.strip_prefix("sm_").unwrap_or(a);
        let is_last = idx + 1 == archs.len();
        if is_last {
            cmd.arg("-gencode").arg(format!("arch=compute_{num},code=[sm_{num},compute_{num}]"));
        } else {
            cmd.arg("-gencode").arg(format!("arch=compute_{num},code=sm_{num}"));
        }
    }
    cmd.args(["-c", "kernels/muon_cuda.cu", "-o"]).arg(&obj);

    if cfg!(windows) {
        if let Some(cl) = find_msvc_tool("cl.exe") {
            if let Some(dir) = cl.parent() {
                cmd.arg("-ccbin").arg(dir);
            }
        }
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
        let cw = manifest_dir.join("cuda_win").join("nvidia");
        if cw.exists() {
            cmd.arg(format!("-I{}", cw.join("cublas").join("include").display()));
        }
        cmd.arg("-allow-unsupported-compiler");
    } else {
        cmd.args(["-Xcompiler", "-fPIC"]);
    }

    let st = cmd.status().expect("failed to invoke nvcc");
    assert!(st.success(), "nvcc compilation failed for kernels/muon_cuda.cu");

    if cfg!(windows) {
        let lib_exe = find_msvc_tool("lib.exe").unwrap_or_else(|| PathBuf::from("lib.exe"));
        let st2 = Command::new(lib_exe)
            .arg(format!("/OUT:{}", lib.display()))
            .arg(&obj)
            .status()
            .expect("failed to run lib.exe");
        assert!(st2.success(), "lib.exe failed");
    } else {
        let st2 = Command::new("ar")
            .args(["rcs"])
            .arg(&lib)
            .arg(&obj)
            .status()
            .expect("failed to run ar");
        assert!(st2.success(), "ar failed");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=muon_cuda");

    if let Some(root) = cuda_root_win {
        let lib_dir = Path::new(&root).join("lib").join("x64");
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
        let cw_lib = manifest_dir.join("cuda_win").join("lib");
        if cw_lib.exists() {
            println!("cargo:rustc-link-search=native={}", cw_lib.display());
        }
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=cublasLt");
    } else {
        for var in ["CUDA_HOME", "CUDA_PATH"] {
            if let Ok(root) = env::var(var) {
                let lib64 = Path::new(&root).join("lib64");
                if lib64.exists() {
                    println!("cargo:rustc-link-search=native={}", lib64.display());
                }
            }
        }
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=cublasLt");
        println!("cargo:rustc-link-lib=stdc++");
    }
}
