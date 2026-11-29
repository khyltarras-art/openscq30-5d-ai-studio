# OpenSCQ30 5D AI Studio (v3.1.0 — Smart Vision AV-Sync, Micro-CNN & Swiss Monochrome Edition)

[![Build & Release Single-File Windows EXE](https://github.com/khyltarras-art/openscq30-5d-ai-studio/actions/workflows/release.yml/badge.svg)](https://github.com/khyltarras-art/openscq30-5d-ai-studio/actions/workflows/release.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Platform: Windows 10/11 x64](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0D0D0D.svg)](#single-file-quick-start-any-windows-pc)

A **100% standalone, single-file native Rust Windows desktop studio** (`39.36 MB`, static CRT `+crt-static`, zero installers, zero external DLLs, zero Python, zero ONNX Runtime, zero `openscq30-cli.exe` subprocess) combining:

- **v3.1 Smart Vision — Audio-Visual Cross-Correlation + Embedded `267 KB` Micro-CNN Grid Head (`vision_objects.rs` + `gpu_vision.rs`):**
  - **Embedded `VisionGridNet` Micro-CNN (`267.0 KB` FP16):** 5-layer strided Conv2D grid head (`128×72×4 → 16×9×5`) outputting a live semantic heatmap for **Person/Face** (realistic, anime cel-shaded, dark rim-lit), **Vehicle/Action**, **Explosion/Fire** (warm fireballs + cyan/purple plasma blasts), **Crowd**, and **UI/Text** (suppresses false detections on subtitles, health bars, and HUD overlays), executing on **D3D11 Compute Shader 5.0** and **pure-Rust AVX2+FMA CPU** with **`2.08e-5` exact GPU↔CPU parity**.
  - **Audio-Visual Cross-Correlation (`SharedAudioVisionBridge`):** Lock-free real-time feed of separated Vocal & Bass/Drum stem envelopes into `VisionObjectEngine`:
    - **Active Speaker Verification:** Correlates lower-face micro-motion with separated Vocal stem bursts to isolate the talking on-screen speaker (`FL ← FC → FR`), and automatically falls back to Center (`FC`, `VO → FC`) during voiceovers or off-screen narration.
    - **Transient-Gated Impact Routing (`~120 ms` gate):** Requires a real separated Bass/Drum audio transient within `120 ms` before firing localized `65–160 Hz` upper-bass / LFE impact surges—blocking false bass thumps on silent scene cuts or UI flashes.
- **Native In-Process Soundcore Bluetooth (`openscq30-lib` v2.13.0):** Direct Windows RFCOMM control for Soundcore R50i NC / A3959 and **40+ Soundcore headphones/earbuds** built right into the executable (while all 5D Spatial Audio, Cinema Studio, 4-Stem AI, AutoEq, `.sofa` HRTF, and Ear Calibration features work on **ANY headphones, earbuds, or IEMs**).
- **Dual-Engine 4-Stem Separation (`StemgenRT FP16` + `SCNet Studio`) + Offline 5-WAV Stem Exporter:**
  - **`StemgenRT FP16`** (`5.8 ms` causal latency, pure-Rust `F16C + AVX2 + FMA`, `7.5e-9` exact mixture closure) for real-time gaming, movies, and live streaming.
  - **`SCNet Studio`** (`scnet_q8.bin`, `11.2 MB`, pure-Rust AVX2+FMA with **`120.0–123.0 dB` PyTorch parity** across Drums, Bass, Other, and Vocals) for studio-grade live music separation and drag-and-drop / `--export-stems` offline export into 5 lossless 24-bit WAVs (`Vocals`, `Drums`, `Bass`, `Other`, `Karaoke_NoVocals`).
- **Native `.sofa` HRTF Support + Studio Room Externalization + OpenTrack UDP (`:4242`) 6-DOF Head-Tracking:** Pure-Rust `sofar 0.4.0` AES69 loader extracting all 9 exact 7.1.2 speaker positions (`FL, FR, FC, SL, SR, BL, BR, HL, HR`) with fractional ITD, plus lock-free real-time stage rotation via OpenTrack UDP.
- **Built-In AutoEq Catalog (`342` Headphones/IEMs) + `squig.link` / EqualizerAPO `.txt` Importer:** Embedded `56.8 KB` MIT AutoEq database with automatic preamp headroom guard, applied consistently across both Tab 1 (`5D Spatial`) and Tab 2 (`Video Cinema Studio`).
- **Audiophile DSP Reliability Upgrades:** Smart Silence Auto-Sleep (`0%` AI CPU below `-70 dBFS` after `0.5 s`), stateful **16-Tap Blackman-Sinc Resampler** (up to `192 kHz`), click-free parameter & bypass crossfading, volume-matched (`±0.1 dB`) A/B bypass, and automatic `settings.json` persistence with named user profiles.
- **Swiss Monochrome UI & Motion (`swiss_ui.rs`):** Pure White & Black rectilinear Swiss design system (`#F4F4F2` paper, `#FFFFFF` cards, `#0D0D0D` ink, `#D4D4CE` hairlines), custom `1.5 px` geometric vector icons (zero emoji chrome), critically-damped `Spring1D` shared-layout tab bar, Swiss optical viewfinder bounding-box HUD, and `Reduce Motion` accessibility toggle.

---

## Single-File Quick Start (Any Windows PC)

**You only need ONE file:** `OpenSCQ30_5D_AI_Studio.exe`!

1. Download **`OpenSCQ30_5D_AI_Studio.exe`** from the [**Latest GitHub Release**](https://github.com/khyltarras-art/openscq30-5d-ai-studio/releases/latest).
2. Copy it anywhere (Desktop, Downloads, USB drive) and double-click it — **no installation, no extra folders, no external runtime DLLs** (PE import table uses built-in Windows system DLLs only).
   - Embedded inside the single `.exe`: `stemgenrt_f16.bin`, `scnet_q8.bin`, `vision_grid_net.bin` (`267 KB`), `ai_weights.bin`, `autoeq_db.bin` (`342` headphones/IEMs), 6 built-in 7.1 binaural room HRIRs, and native `openscq30-lib` Bluetooth RFCOMM.
3. **CLI Diagnostics & Offline Stem Export:**
   ```powershell
   # Check every hardware GPU (NVIDIA / AMD / Intel / Qualcomm), D3D11 CS5.0 VisionGridNet parity & CPU fallback:
   .\OpenSCQ30_5D_AI_Studio.exe --check-gpu

   # Run full standalone DSP, SCNet, AutoEq, NUPOLS, Vision AV-Sync + Micro-CNN & GPU benchmark:
   .\OpenSCQ30_5D_AI_Studio.exe --bench

   # Export 5 lossless 24-bit WAV stems (Vocals, Drums, Bass, Other, Karaoke_NoVocals) from any MP3/WAV/FLAC/OGG/M4A:
   .\OpenSCQ30_5D_AI_Studio.exe --export-stems "path\to\song.mp3"
   ```
4. **Optional System-Wide Live Audio Routing:**
   - **File Audition**, **Offline 5-WAV Stem Export**, **Ear Calibration Lab**, **GPU Checker**, **AutoEq**, `.sofa` loading, and **Soundcore Bluetooth Control** work immediately with zero drivers.
   - To process live audio system-wide from Chrome, Spotify, YouTube, Netflix, VLC, or games, install the free [VB-Cable Virtual Audio Device](https://vb-audio.com/Cable/) (and optionally drop `.sofa` or HeSuVi `.wav` files directly onto the app window).

---

## Verified Isolated Single-EXE Benchmarks (`v3.1.0`)

Tested by copying **only `OpenSCQ30_5D_AI_Studio.exe` (`39.36 MB`)** into an empty temp directory (Windows 10/11 x64, Intel Core i5-8300H + Intel UHD Graphics 630 + NVIDIA GeForce GTX 1050 4 GB):

| Pipeline / Self-Test | Verified Result | Status |
| --- | :---: | :---: |
| **Standalone PE Import Audit** | **`41,267,712` bytes (`39.36 MB`), built-in Windows system DLLs only** | **`[PASS]` (Zero non-system DLLs)** |
| **v3.1 Vision AV-Sync + Micro-CNN (`267 KB`)** | **`7/7` scenarios (`0.664 ms` tracking) — AV-SPK `+0.59`, VO→FC `-0.05`, IMP hit/gate `0.40/0.00`, UI `-24c`** | **`[PASS]`** |
| **D3D11 GPU vs. AVX2 CPU Micro-CNN Parity** | **GTX 1050: `2.09e-5` max err (`3.32 ms`) • Intel UHD 630: `2.08e-5` max err (`3.50 ms`)** | **`[PASS]` (`8/8` scenes both GPUs)** |
| **`SCNet Studio` Pure-Rust (`11.2 MB`, 4T)** | **PyTorch Parity D/B/O/V = `120.8 / 120.0 / 120.5 / 123.0 dB` • Standalone recon `29.0 dB`** | **`[PASS]`** |
| **`--export-stems` (8 s Stereo MP3 Chorus)** | **5 lossless 24-bit 44.1 kHz WAVs (`2,128,964` bytes each: Bass, Drums, Other, Vocals, Karaoke_NoVocals)** | **`[PASS]`** |
| **`StemgenRT FP16` 4-Stem (`5.8 ms`, 3× `F16C`)** | **`2.228 ms / 2.90 ms` (`76.8%` RT budget) • Exact mixture closure `7.5e-9`** | **`[PASS]`** |
| **AutoEq Embedded Catalog (MIT)** | **`342` verified headphone/IEM profiles + `squig.link` importer** | **`[PASS]`** |
| **NUPOLS `107 ms` Sample-Exact Convolution** | **`max_err = 2.98e-8` across `5,118` taps** | **`[EXACT PASS]`** |
| **Directional Upper-Bass Acoustic Check (`#7`)** | **`45 Hz L-R = +0.3 dB` (tight mono) • `110 Hz L-R = +5.4 dB` (left rumble)** | **`[PASS]`** |
| **`--check-gpu` — Zero-GPU CPU Fallback** | **`11.49 ms/frame` (`GridCNN AVX2 = 10.91 ms`) • `8/8` • `0 MB` VRAM** | **`[PASS]`** |

---

## Building from Source

### Prerequisites
- Windows 10/11 (x64)
- Rust stable MSVC toolchain (`x86_64-pc-windows-msvc`) + Visual Studio Build Tools (or Windows SDK)

### Compile Single Standalone `.exe`

```powershell
# Automated MSVC static-CRT build script:
powershell -ExecutionPolicy Bypass -File ".\rust_app\build_release.ps1"

# Or directly via Cargo:
cd rust_app
$env:RUSTFLAGS = "-C target-feature=+crt-static"
cargo build --release --locked
```

---

## Credits & Licensing

- Licensed under the **GNU General Public License v3.0** ([LICENSE](LICENSE)).
- Native Soundcore Bluetooth protocol powered in-process by [Oppzippy/OpenSCQ30](https://github.com/Oppzippy/OpenSCQ30) (`openscq30-lib` v2.13.0, GPL-3.0).
- Studio 4-stem music separation powered by **SCNet** ([starrytong/SCNet](https://github.com/starrytong/SCNet), MIT), quantized to compact per-channel INT8 + FP16 final decoder (`scnet_q8.bin`) and executed natively in pure-Rust AVX2+FMA.
- Real-time causal `5.8 ms` 4-stem separation model (`StemgenRT v0.7.0`, software MIT, weights CC BY-NC-SA 4.0 by Axel Delafosse / [sweetspotsoundsystem/stemgen-rt](https://github.com/sweetspotsoundsystem/stemgen-rt)), converted to pure IEEE-754 FP16 (`stemgenrt_f16.bin`).
- Embedded headphone/IEM equalization catalog derived from **AutoEq** ([jaakkopasanen/AutoEq](https://github.com/jaakkopasanen/AutoEq), MIT).
- Pure-Rust AES69 `.sofa` HRTF reader powered by [`sofar`](https://crates.io/crates/sofar) (MIT / Apache-2.0).
- Inspired by virtual surround architecture from [nnyj/virtual-surround-sound](https://github.com/nnyj/virtual-surround-sound).
