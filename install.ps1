<#
.SYNOPSIS
  Yunagi installer (Windows PowerShell)
.EXAMPLE
  .\install.ps1                    # multi-arch sm_80..sm_120 fatbin -> %USERPROFILE%\.local\bin\yunagi.exe
  .\install.ps1 -Native            # auto-detect local GPU compute capability via nvidia-smi
  .\install.ps1 -Arch sm_120       # explicit CUDA arch (or comma-separated sm_89,sm_120)
#>
param(
    [switch]$Native,
    [string]$Arch = "",
    [string]$Prefix = "$env:USERPROFILE\.local"
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path

foreach ($tool in @("cargo", "rustc")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Error "[yunagi] '$tool' not found on PATH. Install Rust via https://rustup.rs"
        exit 1
    }
}

if ($Native -and [string]::IsNullOrWhiteSpace($Arch)) {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $cc = (nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim().Replace(".", "")
        if ($cc) {
            $Arch = "sm_$cc"
            Write-Host "[yunagi] Detected local GPU compute capability -> $Arch"
        }
    }
    if ([string]::IsNullOrWhiteSpace($Arch)) {
        Write-Warning "[yunagi] Could not detect GPU via nvidia-smi; falling back to multi-arch fatbin."
    }
}

if (-not [string]::IsNullOrWhiteSpace($Arch)) {
    $env:PT_CUDA_ARCH = $Arch
    Write-Host "[yunagi] Building release binary for PT_CUDA_ARCH=$Arch..."
} else {
    Remove-Item Env:\PT_CUDA_ARCH -ErrorAction SilentlyContinue
    Write-Host "[yunagi] Building release multi-arch fatbin (sm_80,sm_86,sm_89,sm_90,sm_120 + PTX)..."
}

cargo build --manifest-path "$RootDir\rust-engine\Cargo.toml" --release --bin yunagi
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$BinDir = Join-Path $Prefix "bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
Copy-Item -Force "$RootDir\rust-engine\target\release\yunagi.exe" "$BinDir\yunagi.exe"

Write-Host ""
Write-Host "[yunagi] Installed -> $BinDir\yunagi.exe"
if ($env:PATH -notlike "*$BinDir*") {
    Write-Host "[yunagi] Note: add '$BinDir' and your CUDA Toolkit 'bin' directory (cudart/cublas/cublasLt DLLs) to PATH."
}
Write-Host ""
Write-Host "Next steps:"
Write-Host "  yunagi.exe --self-test"
Write-Host "  yunagi.exe --preset 135m --fp8-gemm --sota --synth --steps 5"
