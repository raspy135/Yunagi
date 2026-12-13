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
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let arch = env::var("PT_CUDA_ARCH").unwrap_or_else(|_| {
        if cfg!(target_arch = "aarch64") {
            "sm_121".to_string()
        } else {
            "sm_120".to_string()
        }
    });

    let (nvcc, cuda_root_win) = if cfg!(windows) {
        let root = find_windows_cuda_root().expect("Could not find CUDA Toolkit on Windows");
        let n = root.join("bin").join("nvcc.exe");
        (n, Some(root))
    } else {
        (PathBuf::from(env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".to_string())), None)
    };

    let obj = out_dir.join(if cfg!(windows) { "muon_cuda.obj" } else { "muon_cuda.o" });
    let lib = out_dir.join(if cfg!(windows) { "muon_cuda.lib" } else { "libmuon_cuda.a" });

    let mut cmd = Command::new(&nvcc);
    cmd.args([
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        &format!("-arch={arch}"),
        "-c",
        "kernels/muon_cuda.cu",
        "-o",
    ])
    .arg(&obj);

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
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=cublasLt");
        println!("cargo:rustc-link-lib=stdc++");
    }
}
