# OpenSCQ30 5D AI Studio (v2.5.1 — Pure FP16 4-Stem AI Single-EXE Edition)

[![Build & Release Single-File Windows EXE](https://github.com/khyltarras-art/openscq30-5d-ai-studio/actions/workflows/release.yml/badge.svg)](https://github.com/khyltarras-art/openscq30-5d-ai-studio/actions/workflows/release.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Platform: Windows 10/11 x64](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-00c2ff.svg)](#single-file-quick-start-any-windows-pc)

A **100% standalone, single-file native Rust Windows desktop studio** (`~35 MB`, zero installers, zero Python, zero ONNX Runtime DLLs, zero VC++ Redistributable required) combining:

- **Real-Time Pure-FP16 4-Stem Causal Music AI (`StemgenRT v0.7.0`, `5.8 ms` Latency — Vocals / Bass / Drums / Other)** running natively in **pure Rust 4-row `AVX2+FMA+F16C` (`vcvtph2ps`) + 8-wide AVX2 strictly-bounded Padé `[7/6]` GRU kernels across 3 parallel worker threads** with **`56–61 dB` long-horizon FP32 parity over 8s real songs** (zero 8-bit quantization loss, zero GRU drift, `7.5e-9` exact physical mixture closure)!
- **Universal Cross-Vendor Hardware GPU Vision & 3D Optical Flow (`DXGI + D3D11 Compute Shaders 5.0`)** with live **Auto-Detection & Built-In `🧪 Check My GPU` Diagnostic** for **NVIDIA, AMD Radeon, Intel UHD/Iris/Arc, Qualcomm Adreno**, or **Zero-GPU CPU fallback**
- **Full `107 ms` Non-Uniform Partitioned 7.1.2 HRIR Surround** (works out of the box with **6 built-in zero-dependency 7.1 binaural rooms** AND auto-loads optional HeSuVi `.wav` packs)
- **Directional Upper-Bass Spatializer (`<65 Hz` Tight Mono Punch + `65–160 Hz` Stereo Rumble)**
- **Dedicated `🎯 Ear Calibration` Lab** (Blind Top-6 360° Shootout, Front-vs-Back Pinna Resolver, Ear-Tip Seal / L-R Balance / Clap Lip-Sync Check & Live Zero-Jitter WASAPI Health HUD)
- **Built-in OpenSCQ30 Bluetooth Hardware Control** (Soundcore R50i NC / A3959 + 40+ Soundcore models — while all 5D Spatial Audio, Cinema Studio, 4-Stem AI & Ear Calibration features work on **ANY headphones, earbuds, or IEMs**!)

---

## Single-File Quick Start (Any Windows PC)

**You only need ONE file:** `OpenSCQ30_5D_AI_Studio.exe`!

1. Download **`OpenSCQ30_5D_AI_Studio.exe`** from the [**Latest GitHub Release**](https://github.com/khyltarras-art/openscq30-5d-ai-studio/releases/latest).
2. Copy it anywhere (Desktop, Downloads, USB drive) and double-click it — **no installation, no extra folders, no external DLLs**.
   - All 4 trained neural models (`ai_weights.bin`), 6 built-in 7.1 binaural room HRIR profiles, and the `openscq30-cli.exe` Bluetooth bridge are embedded directly inside the single `.exe`.
3. **Check Your Device's GPU Immediately:**
   - Open **Tab 2 (`🎬 Video Cinema Studio`)** → click **`🧪 Check My GPU`** to detect every hardware GPU on your PC (NVIDIA / AMD / Intel / Qualcomm), compile & verify D3D11 Compute Shader 5.0 + 8-scene Vision AI accuracy, measure real `ms/frame`, and test DXGI Zero-Copy capture.
   - Or run from PowerShell / Command Prompt on any Windows PC:
     ```powershell
     .\OpenSCQ30_5D_AI_Studio.exe --check-gpu
     ```
4. **Optional System-Wide Live Audio Routing:**
   - **File Audition (WAV/MP3/FLAC/OGG/M4A)**, **Ear Calibration Lab**, **GPU Checker**, and **Soundcore Bluetooth Control** work immediately with zero drivers.
   - To process live audio from Chrome, Spotify, YouTube, Netflix, VLC, or games system-wide, install the free [VB-Cable Virtual Audio Device](https://vb-audio.com/Cable/) (and optionally [EqualizerAPO](https://sourceforge.net/projects/equalizerapo/) + [HeSuVi](https://sourceforge.net/projects/hesuvi/) if you want external `.wav` HRIRs — or drop `.wav` files into an optional `hrir/` folder next to the `.exe`).

---

## Key Features (v2.4 Production Release)

### 1. Universal Multi-GPU Vision AI & 3D Optical Flow (`rust_app/src/gpu_vision.rs`)
- Dynamically detects **all real hardware GPUs** on any Windows PC (`NVIDIA`, `AMD Radeon`, `Intel UHD/Iris/Arc`, `Qualcomm Adreno`) while filtering out software/Microsoft Basic Render drivers (`0x1414`) and probing real **D3D11.0 / D3D11.1 Compute Shader 5.0** support.
- Live hot-swappable GPU toggle in **Tab 2** with zero audio interruption:
  - **`Off (Zero-GPU CPU • 0 MB VRAM)`** — unloads D3D11/DXGI resources immediately (`0 MB` VRAM).
  - **`✨ Auto (Best GPU)`** — automatically chooses Low-Power iGPU on dual-GPU laptops, sole dGPU on desktops, or CPU fallback if no D3D11 hardware GPU exists.
  - **Per-GPU Direct Pin Buttons** — click any detected GPU on your machine directly.
- **`🧪 Check My GPU` / `--check-gpu`** — verifies every GPU on the device across 8 real-world cinema scenes (including tough Blue-Lit Indoor Room vs. Real Ocean classification) and reports exact `ms/frame` and DXGI Zero-Copy status.

### 2. Full `107 ms` 7.1.2 Video Cinema Studio (`rust_app/src/video_mode.rs`)
- **Non-Uniform Partitioned 7.1 Convolver (`5,120` taps):** Zero-delay `8 × 256` head + `3 × 1024` staggered tail for flat sub-millisecond CPU with zero extra latency. Works out of the box with **6 built-in zero-dependency 7.1 binaural rooms** and seamlessly upgrades to full `107 ms` `.wav` HRIRs when installed.
- **Causal `5.33 ms` Neural 4-Stem Cinema Router (`Arcane Band-Split` / `StemMaskNet` / `Fast Matrix`):** Exact Princen-Bradley Sine-Window WOLA routes Vocal (`FC`), Sub-LFE (Sub-Harmonic Cinema Bass), Foreground/SFX (3D-steered by GPU Optical Flow), and Ambient/Score (`.2` Atmos Overhead Height Dome `HL/HR` + Dialogue-Ducked 4-Tap Hadamard Velvet Cinema FDN).
- **Auto-Detection Tray Popup:** Detects active playback in Chrome (YouTube, Netflix, Twitch, Disney+, Prime, Crunchyroll, Bilibili, Plex/Jellyfin — excluding YouTube Music), VLC, mpv, MPC-HC, and PotPlayer with a non-focus-stealing bottom-right prompt.

### 3. Live 4-Stem Interactive 3D Neural Mixer (`Tab 1` & `Tab 2`)
- Real-time **`0%–200%`** faders with per-stem **Solo (`S`)** & **Mute (`M`)** for **Vocal**, **Sub-LFE**, **Foreground/SFX**, and **Ambient/Music**.
- **5 Instant Modes:** `Balanced`, `🗣 Voice Boost / Night`, `🎤 Live Karaoke`, `💥 Bass & SFX Cinema`, and `🌌 Pure Atmosphere`.
- **Per-Stem 3D Stage (`Vocal Distance` & `Ambient 3D Width`)**, **Stem-Aware Auto-Dialogue Ducking**, and **`🌙 Cinema Night Mode`** (whisper lift + smooth midnight peak tamer).

### 4. Directional Upper-Bass Spatializer (`<65 Hz` Mono + `65–160 Hz` Stereo Rumble)
- Phase-coherent **LR2 `65 Hz` Elliptical Mono-Maker** keeps deep sub-bass tightly phase-locked mono while a positive-polarity **`65–160 Hz` Directional Upper-Bass** path preserves true left/right rumble for footsteps, engines, and explosions (`45 Hz L−R = +0.3 dB` tight mono vs. `110 Hz L−R = +5.4 dB` directional rumble).

### 5. Dedicated `🎯 Ear Calibration` Lab (`Tab 3`)
- **Blind Top-6 360° HRIR Shootout (`A–F`):** Shuffles top 6 HRIR profiles blindly (installed `.wav`s or the 6 built-in 7.1 rooms), loops a 360° broadband orbit cue with click-free `A–F` switching, and applies your winner to both Tab 1 & Tab 2.
- **Front-vs-Back Pinna Confusion Resolver:** Alternates realistic `FRONT (0°)` vs. `REAR (180°)` voice + footstep cues with live **Pinna Notch Frequency (`6.5–10.5 kHz`)**, **Front/Back Depth**, and **Head-Size ITD (`0.82×–1.20×`)** tuning.
- **Ear-Tip Seal, `-3..+3 dB` L/R Balance, Visual Flash + Audio Clap Lip-Sync Check & Live Zero-Jitter WASAPI Health HUD** (Buffer Fill `ms`, Drift Trims, Underruns, DSP Compute `ms`).

### 6. Pure Win32 System Tray & Global Hotkeys
- `Ctrl+Alt+5` (Toggle 5D/VSS) • `Ctrl+Alt+V` (Toggle Video Cinema Studio) • `Ctrl+Alt+A` (Cycle ANC) • `Ctrl+Alt+G` (Gaming Mode) • `Ctrl+Alt+L` (Lock AI Scene)
- Single-instance guard restores the running window cleanly when re-launched.

---

## Verified Isolated Single-EXE Benchmarks (`v2.5.1`)

Tested by copying **only `OpenSCQ30_5D_AI_Studio.exe`** into an empty directory on Intel Core i5-8300H + Intel UHD Graphics 630 + NVIDIA GeForce GTX 1050 4 GB:

| Pipeline / Hardware Self-Test | Measured Result | Verification / Quality |
| --- | :---: | :---: |
| **`StemgenRT FP16` Real 4-Stem AI (`5.8 ms`, 3× `F16C+AVX2+FMA`)** | **`60.8 dB` Vocals / `59.7 dB` Bass / `56.0 dB` Drums / `49.3 dB` Other** | **Verified over `2,756` continuous hops (`8.0 s` real pop song) • Closure `7.5e-9` • Zero GRU drift • Zero 8-bit quantization** |
| **Real Singing Vocal Isolation (`8.0 s` Pop Track)** | **`-19.7 dB` in Drums • `-29.3 dB` in Bass • `-13.8 dB` in Other** | **`-12.0 dB` Live Karaoke vocal cut • `-36.9 dB` bass rejection in Vocals stem** |
| **`StemMaskNet (24-ERB Eco)` + 5D DSP** | **`1.16–1.89 ms`** / `10.67 ms` | `11–18%` RT budget |
| **`Arcane Band-Split (Eco)` + 5D DSP** | **`2.09–3.24 ms`** / `10.67 ms` | `20–30%` RT budget |
| **Video Cinema 7.1.2 + `Arcane` (`5,120` taps / `107 ms`)** | **`0.58–0.97 ms`** / `5.33 ms` | `11–18%` RT budget |
| **NUPOLS `107 ms` Sample-Exact Convolution** | `max_err = 2.98e-8` | **`[EXACT PASS]` across `5,118` taps** |
| **Directional Upper-Bass Acoustic Check (`#7`)** | **`45 Hz: +0.3 dB` • `110 Hz: +5.4 dB`** | **`[PASS]` Tight Mono Sub + Left Rumble** |
| **`--check-gpu` — NVIDIA GeForce GTX 1050 (dGPU)** | **`0.414 ms/frame`** | **`8/8` (`100%`) D3D11 CS5.0 PASS** |
| **`--check-gpu` — Intel UHD Graphics 630 (iGPU)** | **`1.514 ms/frame`** | **`8/8` (`100%`) D3D11 CS5.0 PASS** |
| **`--check-gpu` — Zero-GPU CPU Fallback** | **`1.193 ms/frame`** | **`8/8` (`100%`) • `0 MB` VRAM** |

---

## Building from Source

### Prerequisites
- Windows 10/11 (x64)
- Rust stable toolchain (`rustup` — works with either `x86_64-pc-windows-msvc` or `x86_64-pc-windows-gnu` + `llvm-tools`)
- *(Optional)* Python 3 + NumPy/PyTorch only if you want to retrain `train_audio_ai.py`

### Compile Single Standalone `.exe`

```powershell
# Option A — MSVC toolchain (static CRT, zero external DLLs):
cd rust_app
$env:RUSTFLAGS = "-C target-feature=+crt-static"
cargo build --release --locked

# Option B — GNU toolchain (automated build script):
powershell -ExecutionPolicy Bypass -File ".\rust_app\build_release.ps1"

# Verify GPU compatibility & full DSP benchmark on your PC:
.\OpenSCQ30_5D_AI_Studio.exe --check-gpu
.\OpenSCQ30_5D_AI_Studio.exe --bench
```

---

## Credits & Licensing

- Licensed under the **GNU General Public License v3.0** ([LICENSE](LICENSE)).
- Real-time causal 4-stem music separation model (`StemgenRT v0.7.0`, software MIT, model weights CC BY-NC-SA 4.0 by Axel Delafosse / [sweetspotsoundsystem/stemgen-rt](https://github.com/sweetspotsoundsystem/stemgen-rt), trained on MUSDB18-HQ & MoisesDB), converted without 8-bit quantization to pure IEEE-754 FP16 (`stemgenrt_f16.bin`) and executed natively via pure-Rust `F16C` + `AVX2+FMA`.
- Embeds the OpenSCQ30 CLI bridge from [oppzippy/OpenSCQ30](https://github.com/oppzippy/OpenSCQ30) (GPL-3.0).
- Inspired by virtual surround architecture from [nnyj/virtual-surround-sound](https://github.com/nnyj/virtual-surround-sound).
