# Build script for OpenSCQ30 5D AI Studio v3.0 (Native Static-CRT MSVC Single-EXE Edition)
# Zero external runtime DLLs (-C target-feature=+crt-static), 100% parity with GitHub Actions!
$ErrorActionPreference = "Stop"

$CargoBin = "$env:USERPROFILE\.cargo\bin"
$TargetDir = Join-Path $PSScriptRoot "target_msvc"
$TargetJunc = "$env:LOCALAPPDATA\Temp\scq5d_target_msvc"

New-Item -ItemType Directory -Force $TargetDir | Out-Null
if (Test-Path $TargetJunc) {
    $item = Get-Item $TargetJunc -Force
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        cmd /c rmdir "$TargetJunc"
    }
}
if (-not (Test-Path $TargetJunc)) {
    New-Item -ItemType Junction -Path $TargetJunc -Target $TargetDir | Out-Null
}

# Locate Visual Studio MSVC compiler/linker + Windows SDK (native or xwin_sdk splat)
$vsBin = Get-ChildItem "${env:ProgramFiles}\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe", "${env:ProgramFiles(x86)}\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
if ($vsBin) {
    $vcBinDir = Split-Path $vsBin.FullName -Parent
    $vcRoot = Split-Path (Split-Path (Split-Path $vcBinDir -Parent) -Parent) -Parent
    $vcInc = Join-Path $vcRoot "include"
    $vcLib = Join-Path $vcRoot "lib\x64"
    $env:PATH = "$vcBinDir;$CargoBin;$env:PATH"

    $sdkRoot = "${env:ProgramFiles(x86)}\Windows Kits\10"
    $sdkVer = Get-ChildItem "$sdkRoot\Lib" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
    $xwinSplat = "$env:LOCALAPPDATA\xwin_sdk\splat"
    if ($sdkVer) {
        $v = $sdkVer.Name
        $env:INCLUDE = "$vcInc;$sdkRoot\Include\$v\ucrt;$sdkRoot\Include\$v\um;$sdkRoot\Include\$v\shared"
        $env:LIB = "$vcLib;$sdkRoot\Lib\$v\ucrt\x64;$sdkRoot\Lib\$v\um\x64"
    } elseif (Test-Path "$xwinSplat\sdk\lib\um\x64") {
        $env:INCLUDE = "$vcInc;$xwinSplat\sdk\include\ucrt;$xwinSplat\sdk\include\um;$xwinSplat\sdk\include\shared"
        $env:LIB = "$vcLib;$xwinSplat\sdk\lib\ucrt\x64;$xwinSplat\sdk\lib\um\x64"
    }
} else {
    $env:PATH = "$CargoBin;$env:PATH"
}

$env:CARGO_TARGET_DIR = $TargetJunc
$env:RUSTFLAGS = "-C target-feature=+crt-static"
Set-Location $PSScriptRoot

cargo +stable-x86_64-pc-windows-msvc build --release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$ExeSrc = Join-Path $TargetJunc "release\openscq30_5d_ai_studio.exe"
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
