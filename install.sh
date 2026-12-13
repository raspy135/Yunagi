#!/usr/bin/env bash
set -euo pipefail

# Yunagi installer (Linux / WSL)
# Usage:
#   ./install.sh                  # multi-arch sm_80,sm_86,sm_89,sm_90,sm_120 fatbin -> ~/.local/bin/yunagi
#   ./install.sh --native         # auto-detect local GPU compute capability via nvidia-smi
#   ./install.sh --arch sm_89     # explicit target (or comma-separated, e.g. sm_89,sm_120)
#   ./install.sh --prefix /usr/local

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
ARCH=""
NATIVE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --native) NATIVE=1; shift ;;
    --arch) ARCH="${2:?missing value for --arch}"; shift 2 ;;
    --prefix) PREFIX="${2:?missing value for --prefix}"; shift 2 ;;
    -h|--help)
      sed -n '3,9p' "$0"
      exit 0
      ;;
    *) echo "[yunagi] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "[yunagi] ERROR: '$1' not found on PATH. $2" >&2
    exit 1
  fi
}

need_cmd cargo "Install Rust via https://rustup.rs"
need_cmd rustc "Install Rust via https://rustup.rs"

if [[ -z "${NVCC:-}" ]]; then
  if [[ -n "${CUDA_HOME:-}" && -x "$CUDA_HOME/bin/nvcc" ]]; then
    export NVCC="$CUDA_HOME/bin/nvcc"
  elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
    export NVCC="/usr/local/cuda/bin/nvcc"
  elif command -v nvcc >/dev/null 2>&1; then
    export NVCC="$(command -v nvcc)"
  else
    echo "[yunagi] ERROR: 'nvcc' not found. Install the NVIDIA CUDA Toolkit (12.x+ for sm_89/90, 12.8+ for sm_120) or set CUDA_HOME/NVCC." >&2
    exit 1
  fi
fi

if [[ "$NATIVE" -eq 1 && -z "$ARCH" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.[:space:]')"
    if [[ -n "$CC" ]]; then
      ARCH="sm_${CC}"
      echo "[yunagi] Detected local GPU compute capability -> ${ARCH}"
    fi
  fi
  if [[ -z "$ARCH" ]]; then
    echo "[yunagi] Warning: could not detect GPU via nvidia-smi; falling back to multi-arch fatbin."
  fi
fi

if [[ -n "$ARCH" ]]; then
  export PT_CUDA_ARCH="$ARCH"
  echo "[yunagi] Building release binary for PT_CUDA_ARCH=${PT_CUDA_ARCH} using ${NVCC}..."
else
  echo "[yunagi] Building release multi-arch fatbin (sm_80,sm_86,sm_89,sm_90,sm_120 + PTX) using ${NVCC}..."
fi

cargo build --manifest-path "$ROOT_DIR/rust-engine/Cargo.toml" --release --bin yunagi

BIN_DIR="$PREFIX/bin"
mkdir -p "$BIN_DIR"
install -m 0755 "$ROOT_DIR/rust-engine/target/release/yunagi" "$BIN_DIR/yunagi"

echo ""
echo "[yunagi] Installed -> $BIN_DIR/yunagi"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "[yunagi] Note: add '$BIN_DIR' to your PATH (e.g. export PATH=\"$BIN_DIR:\$PATH\")" ;;
esac
echo ""
echo "Next steps:"
echo "  yunagi --self-test"
echo "  yunagi --preset 135m --fp8-gemm --sota --synth --steps 5"
