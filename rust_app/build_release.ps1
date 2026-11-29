# Build script for OpenSCQ30 5D AI Studio (Native Rust Edition)
# Automatically stages llvm-dlltool + ld.lld from Rust's llvm-tools component
# and uses a space-free junction for CARGO_TARGET_DIR so ld.lld handles spaces cleanly.
$ErrorActionPreference = "Stop"

$RustBin = "$env:USERPROFILE\.rustup\toolchains\stable-x86_64-pc-windows-gnu\lib\rustlib\x86_64-pc-windows-gnu\bin"
$CargoBin = "$env:USERPROFILE\.cargo\bin"
$ToolShim = "$env:LOCALAPPDATA\Temp\rust_llvm_dlltool"
$TargetDir = Join-Path $PSScriptRoot "target"
$TargetJunc = "$env:LOCALAPPDATA\Temp\scq5d_target"

if (-not (Test-Path "$RustBin\llvm-ar.exe")) {
    $env:PATH = "$CargoBin;$env:PATH"
    rustup component add llvm-tools
}

New-Item -ItemType Directory -Force $ToolShim | Out-Null
Copy-Item "$RustBin\llvm-ar.exe" "$ToolShim\dlltool.exe" -Force
New-Item -ItemType Directory -Force $TargetDir | Out-Null
if (Test-Path $TargetJunc) { cmd /c rmdir "$TargetJunc" }
New-Item -ItemType Junction -Path $TargetJunc -Target $TargetDir | Out-Null

$env:PATH = "$ToolShim;$CargoBin;$RustBin;$env:PATH"
$env:CARGO_TARGET_DIR = $TargetJunc
Set-Location $PSScriptRoot
cargo rustc --release -- -C "linker=$RustBin\gcc-ld\ld.lld.exe" -C "linker-flavor=ld"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$ExeSrc = Join-Path $TargetDir "release\openscq30_5d_ai_studio.exe"
$ExeDst = Join-Path (Split-Path $PSScriptRoot -Parent) "OpenSCQ30_5D_AI_Studio.exe"
$ExePrev = Join-Path $PSScriptRoot "OpenSCQ30_5D_AI_Studio.prev.exe"
try {
    Copy-Item $ExeSrc $ExeDst -Force
} catch {
    Remove-Item $ExePrev -Force -ErrorAction SilentlyContinue
    Move-Item $ExeDst $ExePrev -Force
    Copy-Item $ExeSrc $ExeDst -Force
    Write-Host "Moved currently running binary to $ExePrev; restart app to run new build." -ForegroundColor Yellow
}
Write-Host "Built & deployed: $ExeDst ($([math]::Round((Get-Item $ExeDst).Length / 1MB, 2)) MB)" -ForegroundColor Green
