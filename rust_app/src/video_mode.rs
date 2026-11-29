//! Real-Time Full GPU + AI Cinema Studio (Video Mode v2.2 — Zero-Jitter, Zero-Lag!):
//!
//! 1. Active Video Detector (Chrome YouTube/Netflix/Twitch/etc. + VLC / mpv / MPC-HC / PotPlayer)
//!    combining Win32 Window Titles + Windows Core Audio Active Session Meters (`IAudioSessionManager2`).
//! 2. Toggleable Hardware GPU Vision Engine (`gpu_vision.rs`):
//!    - `Off (Zero-GPU CPU)` / `Intel UHD 630 (Low-Power GPU)` / `NVIDIA GTX 1050 (Max Cinema GPU)`
//!    - Hot-swappable live with ZERO audio interruption; releases 100% VRAM when Off or stopped!
//!    - Zero-Copy DXGI Desktop Duplication + HLSL Compute 2D Optical Flow (L/R pan, 3D Approaching/
//!      Receding Depth Divergence, Top-Third Overhead Elevation) + GPU `VideoSpaceNet` (`24->48->32->7`).
//! 3. Causal 5.33 ms Neural 4-Stem Audio Separator (`Arcane Band-Split` / `StemMaskNet` / `FastMatrix`)
//!    using exact Princen-Bradley Sine-Window WOLA (`512`-pt FFT, `256`-sample = `5.33 ms` hop, 0 allocs).
//! 4. Sample-Exact Full-Length Non-Uniform Partitioned HeSuVi 7.1.2 Convolver (`0..106.7 ms` = `5,120`
//!    taps of `atmos.wav` / `dtshx.wav` / etc., leading silence stripped, ZERO extra latency, staggered
//!    tail across 4 sub-blocks for flat sub-ms CPU + `.2` Atmos Overhead Height pinna stage!).
//! 5. Richness Polish: Dialogue-Ducked 4-Tap Hadamard Velvet Cinema FDN + R50i NC Sub-Harmonic Cinema
//!    Bass + Micro-Detail Lifter + R50i AutoEQ + Bluetooth Soft-Clip Limiter!

use crate::audio_ai::{gelu, parse_weights_bin, SAMPLE_RATE};
use crate::autoeq::{AutoEqBiquadChain, AutoEqProfile};
use crate::gpu_vision::{
    CpuVisionEngine, GpuAccelMode, GpuVisionEngine, VideoSpaceWeights, GPU_H, GPU_W,
};
use crate::head_track::compute_7ch_yaw_rotation_matrix;
use crate::hrtf_vss::{build_preset_hrir_bank, load_hesuvi_wav_hrir, HrirBank, SpatialParams};
use crate::scnet::ScnetLiveEngine;
use crate::sofa_hrtf::load_sofa_hrir;
use crate::stemgen_rt::StemgenRtEngine;
use crate::vision_objects::{AudioDistributionPlan, SharedAudioVisionBridge, VisionObjectEngine};
use num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use windows::core::{Interface, PWSTR};
use windows::Win32::Foundation::{CloseHandle, BOOL, HWND, LPARAM, RECT};
use windows::Win32::Graphics::Gdi::{
    CreateCompatibleBitmap, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC,
    ReleaseDC, SelectObject, SetStretchBltMode, StretchBlt, BITMAPINFO, BITMAPINFOHEADER, BI_RGB,
    COLORONCOLOR, DIB_RGB_COLORS, SRCCOPY,
};
use windows::Win32::Media::Audio::Endpoints::IAudioMeterInformation;
use windows::Win32::Media::Audio::{
    eRender, AudioSessionStateActive, IAudioSessionControl2, IAudioSessionManager2,
    IMMDeviceEnumerator, MMDeviceEnumerator, DEVICE_STATE_ACTIVE,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CLSCTX_ALL, COINIT_MULTITHREADED,
};
use windows::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetSystemMetrics, GetWindowRect, GetWindowTextLengthW, GetWindowTextW,
    GetWindowThreadProcessId, IsIconic, IsWindowVisible, SM_CXSCREEN, SM_CYSCREEN,
};

#[link(name = "user32")]
extern "system" {
    fn PrintWindow(hwnd: *mut std::ffi::c_void, hdc_blt: *mut std::ffi::c_void, n_flags: u32) -> i32;
}

pub const VIDEO_BLOCK_SIZE: usize = 256; // 5.33 ms @ 48 kHz
const HEAD_FFT: usize = 512;
const HEAD_BINS: usize = HEAD_FFT / 2 + 1; // 257
const HEAD_PARTS: usize = 8; // 8 * 256 = 2048 samples (42.67 ms) exact zero-delay head!

const TAIL_BLK: usize = 1024; // 4 * 256
const TAIL_FFT: usize = 2048;
const TAIL_BINS: usize = TAIL_FFT / 2 + 1; // 1025
const TAIL_PARTS: usize = 3; // 3 * 1024 = 3072 samples -> total 5120 taps (106.67 ms = FULL atmos.wav!)

const V_ERB: usize = 24;

pub const PREV_W: usize = 32;
pub const PREV_H: usize = 18;

pub const HESUVI_HRIR_DIR: &str = r"C:\Program Files\EqualizerAPO\config\HeSuVi\hrir";

pub const ENV_NAMES: [&str; 7] = [
    "Indoor / Dialogue",
    "Rain & Storm",
    "Ocean / Water",
    "Forest / Nature",
    "Fire / Action",
    "Night City / Neon",
    "Deep Space / Cave",
];

/// Per-scene 7.1 HeSuVi Virtual Speaker Assignment Matrix:
/// [FL, FR, FC, SL, SR, BL, BR, LFE]
const SCENE_SURROUND_PROFILES: [[f32; 8]; 7] = [
    // 0: Indoor / Dialogue -> Crisp intimate HeSuVi Center + warm fronts, tidy surrounds
    [0.88, 0.88, 1.12, 0.34, 0.34, 0.24, 0.24, 0.54],
    // 1: Rain & Storm -> Full 360-degree immersive canopy wrap
    [0.92, 0.92, 0.88, 1.02, 1.02, 0.98, 0.98, 0.88],
    // 2: Ocean / Water -> Wide coastal horizon & lush lateral spaciousness
    [0.98, 0.98, 0.86, 1.02, 1.02, 0.84, 0.84, 0.86],
    // 3: Forest / Nature -> Open airy outdoor 360 stage
    [0.96, 0.96, 0.88, 0.94, 0.94, 0.84, 0.84, 0.72],
    // 4: Fire / Action -> Explosive cinema fronts + dramatic wrap + heavy LFE
    [1.04, 1.04, 0.96, 0.98, 0.98, 0.94, 0.94, 1.14],
    // 5: Night City / Neon -> Deep urban surround wrap & reflections
    [0.94, 0.94, 0.90, 1.02, 1.02, 0.98, 0.98, 0.92],
    // 6: Deep Space / Cave -> Maximum 360 cavernous envelopment & sub weight
    [0.90, 0.90, 0.88, 1.04, 1.04, 1.12, 1.12, 1.06],
];

/// Per-scene acoustic room-body scale (tighter for close indoor dialogue, full 100% for epic scenes!)
const SCENE_ROOM_SCALE: [f32; 7] = [0.58, 1.00, 0.94, 0.86, 0.92, 0.96, 1.10];

/// Per-scene overhead `.2` Atmos dome drive
const SCENE_HEIGHT_DRIVE: [f32; 7] = [0.24, 1.00, 0.72, 0.84, 0.80, 0.78, 1.05];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoAiEngine {
    StemgenRt,       // Real Pre-Trained Causal 4-Stem Music AI (Drums/Bass/Vocals/Other • 5.8 ms!)
    ScnetStudio,     // Embedded SCNet Studio Mode (9.9 dB Vocal SDR • ~1.5 s Music-Only!)
    ArcaneBandSplit, // Ultra-Light 5.33 ms 4-Subband Complex Separator (Eco)
    StemMaskNet,     // Ultra-Light 5.33 ms 24-ERB Spectral Separator (Eco)
    FastMatrix,      // Ultra-light zero-WOLA time-domain matrix (for A/B comparison)
}

impl VideoAiEngine {
    pub fn label(self) -> &'static str {
        match self {
            Self::StemgenRt => "StemgenRT FP16 (4-Stem AI • 6 ms)",
            Self::ScnetStudio => "SCNet Studio (Max Vocal Isolation • ~1.5 s Music)",
            Self::ArcaneBandSplit => "Arcane Band-Split (Eco)",
            Self::StemMaskNet => "StemMaskNet (24-ERB Eco)",
            Self::FastMatrix => "Fast Matrix (No Audio AI)",
        }
    }
}

/// Built-in zero-external-file 7.1 Binaural Room HRIR profiles (guaranteeing 100% single-.exe portability
/// on any fresh Windows PC without EqualizerAPO/HeSuVi, including 6-way Blind Ear Calibration Shootout!).
pub const BUILTIN_HRIR_PROFILES: [(&str, usize); 6] = [
    ("Built-in: Dolby-Style Cinema 7.1", 1),
    ("Built-in: DTS:X FPS Precision", 2),
    ("Built-in: Waves Nx Studio 3D", 3),
    ("Built-in: OpenAL Pure Binaural", 4),
    ("Built-in: Concert Hall 5D", 5),
    ("Built-in: Kinetic Spatial Room", 6),
];

fn portable_hrir_dir() -> Option<PathBuf> {
    std::env::current_exe().ok()?.parent().map(|d| d.join("hrir"))
}

/// Discover installed HeSuVi `.wav` HRIR files from portable `hrir/` next to the `.exe`
/// AND `C:\Program Files\EqualizerAPO\config\HeSuVi\hrir` (ranked with best cinema profiles first!).
pub fn list_installed_hesuvi_hrirs() -> Vec<String> {
    let mut names = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut scan_dir = |dir: &std::path::Path| {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("wav") || e.eq_ignore_ascii_case("sofa"))
                {
                    if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                        if seen.insert(n.to_lowercase()) {
                            names.push(n.to_string());
                        }
                    }
                }
            }
        }
    };
    if let Some(pdir) = portable_hrir_dir() {
        scan_dir(&pdir);
    }
    scan_dir(std::path::Path::new(HESUVI_HRIR_DIR));
    let priority = ["atmos.wav", "dtshx.wav", "dh++.wav", "cmss_ent.wav", "gsx.wav", "dvs.wav", "oal_dflt.wav"];
    names.sort_by_key(|n| {
        let low = n.to_lowercase();
        let rank = priority.iter().position(|&p| p == low).unwrap_or(99);
        (rank, low)
    });
    names
}

/// Full portable HRIR profile list: installed `.wav` HRIRs (if present) + all 6 zero-dependency Built-in 7.1 profiles!
pub fn list_all_hrir_profiles() -> Vec<String> {
    let mut out = list_installed_hesuvi_hrirs();
    for (name, _) in BUILTIN_HRIR_PROFILES {
        out.push(name.to_string());
    }
    out
}

/// Resolve a Built-in 7.1 HRIR profile, an external HeSuVi `.wav`, OR a native `.sofa` HRTF file seamlessly!
pub fn resolve_hrir_bank(profile_name: &str, head_size: f32) -> HrirBank {
    let hs = head_size.clamp(0.82, 1.20);
    for (bname, preset_idx) in BUILTIN_HRIR_PROFILES {
        if profile_name == bname {
            return build_preset_hrir_bank(preset_idx, hs);
        }
    }
    if profile_name.is_empty() || profile_name == "Built-in Cinema HRTF" {
        return build_preset_hrir_bank(1, hs);
    }
    let load_any = |p: &std::path::Path| -> Result<HrirBank, String> {
        if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("sofa")) {
            load_sofa_hrir(p, hs, 0.35).map(|(b, _)| b)
        } else {
            load_hesuvi_wav_hrir(p, hs)
        }
    };
    let direct = PathBuf::from(profile_name);
    if direct.is_file() {
        if let Ok(bank) = load_any(&direct) {
            return bank;
        }
    }
    if let Some(pdir) = portable_hrir_dir() {
        let p = pdir.join(profile_name);
        if p.is_file() {
            if let Ok(bank) = load_any(&p) {
                return bank;
            }
        }
    }
    let p = PathBuf::from(HESUVI_HRIR_DIR).join(profile_name);
    load_any(&p).unwrap_or_else(|_| build_preset_hrir_bank(1, hs))
}

pub fn default_video_hesuvi_profile() -> String {
    let list = list_installed_hesuvi_hrirs();
    list.into_iter().next().unwrap_or_else(|| BUILTIN_HRIR_PROFILES[0].0.into())
}

#[derive(Clone, Debug)]
pub struct VideoModeParams {
    pub enabled: bool,
    pub auto_detect_popup: bool,
    pub auto_gaming_mode: bool,
    pub gpu_mode: GpuAccelMode,         // Toggleable: Off / Auto / Specific Hardware GPU!
    pub video_ai_engine: VideoAiEngine, // ArcaneBandSplit / StemMaskNet / FastMatrix!
    pub hesuvi_profile: String,         // "atmos.wav", "Built-in: Dolby-Style Cinema 7.1", etc.
    pub surround_strength: f32,         // 0.0 .. 1.0 (default 0.90 — 7.1.2 spread)
    pub room_body_tail: f32,            // 0.0 .. 1.0 (default 0.88 — Full 107 ms Atmos room reflections!)
    pub hall_fdn_fill: f32,             // 0.0 .. 1.0 (default 0.42 — Dialogue-ducked Velvet Cinema Hall!)
    pub height_dome: f32,               // 0.0 .. 1.0 (default 0.68 — .2 Atmos overhead elevation dome!)
    pub sub_harmonic_bass: f32,         // 0.0 .. 1.0 (default 0.58 — Sub-Harmonic Cinema Bass!)
    pub micro_detail_lift: f32,         // 0.0 .. 1.0 (default 0.45 — Quiet cinema detail lift!)
    pub env_mix: f32,                   // 0.0 .. 1.0 (default 0.10 — optional subtle env ambience)
    pub motion_pan: f32,                // 0.0 .. 1.0 (default 0.75 — 3D GPU optical flow steering)
    pub flash_impact: f32,              // 0.0 .. 1.0 (default 0.50 — flash/explosion LFE punch)
    pub dialogue_focus: f32,            // 0.0 .. 1.0 (default 0.78 — Neural Vocal -> HeSuVi FC anchor)
    pub smart_object_audio: bool,       // Real-time visual object tracking -> 7.1.2 smart distribution!
    pub object_strength: f32,           // 0.0 .. 1.0 (default 0.78 — object audio steering strength)
    pub speaker_vocal_tracking: bool,   // Steer vocals smoothly toward on-screen speaker L/C/R!
    pub override_env: Option<usize>,
}

impl Default for VideoModeParams {
    fn default() -> Self {
        Self {
            enabled: false,
            auto_detect_popup: true,
            auto_gaming_mode: true,
            gpu_mode: GpuAccelMode::Auto, // Smart auto-detects best GPU on ANY PC (or CPU fallback)!
            video_ai_engine: VideoAiEngine::StemgenRt,
            hesuvi_profile: default_video_hesuvi_profile(),
            surround_strength: 0.90,
            room_body_tail: 0.88,
            hall_fdn_fill: 0.42,
            height_dome: 0.68,
            sub_harmonic_bass: 0.58,
            micro_detail_lift: 0.45,
            env_mix: 0.10,
            motion_pan: 0.75,
            flash_impact: 0.50,
            dialogue_focus: 0.78,
            smart_object_audio: true,
            object_strength: 0.78,
            speaker_vocal_tracking: true,
            override_env: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DetectedVideo {
    pub hwnd: isize,
    #[allow(dead_code)]
    pub exe_name: String,
    pub app_label: String,
    pub media_title: String,
    pub source_key: String,
    pub is_fullscreen: bool,
}

#[derive(Clone, Debug)]
pub struct VisualFrameState {
    pub active: bool,
    pub drm_fallback: bool,
    pub using_gpu: bool,
    pub using_dxgi: bool,
    pub active_backend: String,
    pub vision_fps: f32,
    pub dominant_env: usize,
    pub env_weights: [f32; 7],
    pub surround_gains: [f32; 8], // Live 7.1 HeSuVi speaker assignment [FL, FR, FC, SL, SR, BL, BR, LFE]
    pub brightness: f32,
    pub dark_ratio: f32,
    pub motion_mag: f32,
    pub motion_lr: f32,
    pub predicted_pan: f32,
    pub flow_depth: f32,      // -1 (receding) .. +1 (approaching)
    pub flow_top_elev: f32,   // 0..1 overhead elevation activity
    pub shimmer_hf: f32,
    pub flash_seq: u32,
    pub flash_strength: f32,
    pub avg_rgb: [u8; 3],
    pub preview_rgb: Vec<[u8; 3]>, // PREV_W * PREV_H
    pub capture_ms: f32,
    pub grid_cnn_ms: f32,
    pub target_app: String,
    pub target_title: String,
    pub object_plan: AudioDistributionPlan,
}

impl Default for VisualFrameState {
    fn default() -> Self {
        Self {
            active: false,
            drm_fallback: false,
            using_gpu: false,
            using_dxgi: false,
            active_backend: "Standby (0 MB VRAM)".into(),
            vision_fps: 0.0,
            dominant_env: 0,
            env_weights: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            surround_gains: SCENE_SURROUND_PROFILES[0],
            brightness: 0.35,
            dark_ratio: 0.15,
            motion_mag: 0.0,
            motion_lr: 0.0,
            predicted_pan: 0.0,
            flow_depth: 0.0,
            flow_top_elev: 0.0,
            shimmer_hf: 0.0,
            flash_seq: 0,
            flash_strength: 0.0,
            avg_rgb: [19, 26, 38],
            preview_rgb: vec![[19, 26, 38]; PREV_W * PREV_H],
            capture_ms: 0.0,
            grid_cnn_ms: 0.0,
            target_app: String::new(),
            target_title: String::new(),
            object_plan: AudioDistributionPlan::default(),
        }
    }
}

// ==============================================================================
// 1. ACTIVE VIDEO DETECTOR (CHROME YOUTUBE / STREAMING + VLC / MEDIA PLAYERS)
// ==============================================================================
fn exe_name_for_pid(pid: u32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut buf = [0u16; 512];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(h, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut len).is_ok();
        let _ = CloseHandle(h);
        if !ok || len == 0 {
            return None;
        }
        let full = String::from_utf16_lossy(&buf[..len as usize]);
        let name = full.rsplit(['\\', '/']).next().unwrap_or(&full).to_lowercase();
        Some(name)
    }
}

fn active_audio_executables() -> HashSet<String> {
    let mut active = HashSet::new();
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let Ok(en) = CoCreateInstance::<_, IMMDeviceEnumerator>(&MMDeviceEnumerator, None, CLSCTX_ALL) else {
            return active;
        };
        let Ok(col) = en.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE) else {
            return active;
        };
        let count = col.GetCount().unwrap_or(0);
        for i in 0..count {
            let Ok(dev) = col.Item(i) else { continue; };
            let Ok(mgr) = dev.Activate::<IAudioSessionManager2>(CLSCTX_ALL, None) else { continue; };
            let Ok(senum) = mgr.GetSessionEnumerator() else { continue; };
            let scount = senum.GetCount().unwrap_or(0);
            for s in 0..scount {
                let Ok(ctrl) = senum.GetSession(s) else { continue; };
                if ctrl.GetState().ok() != Some(AudioSessionStateActive) {
                    continue;
                }
                let peak = ctrl
                    .cast::<IAudioMeterInformation>()
                    .ok()
                    .and_then(|m| m.GetPeakValue().ok())
                    .unwrap_or(0.01);
                if peak < 0.0005 {
                    continue;
                }
                if let Ok(c2) = ctrl.cast::<IAudioSessionControl2>() {
                    if let Ok(pid) = c2.GetProcessId() {
                        if let Some(exe) = exe_name_for_pid(pid) {
                            active.insert(exe);
                        }
                    }
                }
            }
        }
    }
    active
}

fn clean_media_title(raw: &str, suffixes: &[&str]) -> String {
    let mut s = raw.trim().to_string();
    for suf in suffixes {
        if let Some(idx) = s.to_lowercase().rfind(&suf.to_lowercase()) {
            if idx > 0 {
                s = s[..idx].trim().to_string();
            }
        }
    }
    if s.chars().count() > 54 {
        let mut cut: String = s.chars().take(51).collect();
        cut.push_str("...");
        cut
    } else {
        s
    }
}

pub fn detect_active_video() -> Option<DetectedVideo> {
    let audio_exes = active_audio_executables();
    if audio_exes.is_empty() {
        return None;
    }

    struct EnumCtx {
        audio_exes: HashSet<String>,
        screen_w: i32,
        screen_h: i32,
        candidates: Vec<(u8, DetectedVideo)>,
    }

    unsafe extern "system" fn cb(hwnd: HWND, lp: LPARAM) -> BOOL {
        let ctx = &mut *(lp.0 as *mut EnumCtx);
        if !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
            return BOOL(1);
        }
        let n = GetWindowTextLengthW(hwnd);
        if n <= 0 || n > 512 {
            return BOOL(1);
        }
        let mut rect = RECT::default();
        if GetWindowRect(hwnd, &mut rect).is_err() {
            return BOOL(1);
        }
        let w = rect.right - rect.left;
        let h = rect.bottom - rect.top;
        if w < 280 || h < 180 {
            return BOOL(1);
        }

        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        let Some(exe) = exe_name_for_pid(pid) else {
            return BOOL(1);
        };
        if !ctx.audio_exes.contains(&exe) {
            return BOOL(1);
        }

        let mut buf = vec![0u16; (n + 1) as usize];
        let copied = GetWindowTextW(hwnd, &mut buf) as usize;
        let title = String::from_utf16_lossy(&buf[..copied]);
        let low = title.to_lowercase();
        let is_fs = w >= ctx.screen_w - 16 && h >= ctx.screen_h - 16;

        let is_audio_only = [".mp3", ".flac", ".wav", ".ogg", ".m4a", ".aac", ".opus", ".wma"]
            .iter()
            .any(|ext| low.contains(ext));
        let player_match: Option<(&str, u8, bool)> = match exe.as_str() {
            "vlc.exe" => Some(("VLC Media Player", 0, !is_audio_only && low != "vlc media player" && !low.starts_with("vlc media player"))),
            "mpv.exe" => Some(("mpv Player", 0, !is_audio_only && low != "mpv")),
            "mpc-hc64.exe" | "mpc-hc.exe" | "mpc-be64.exe" => Some(("MPC-HC Player", 0, !is_audio_only && (low.contains(" - media player classic") || low.len() > 22))),
            "potplayermini64.exe" | "potplayermini.exe" => Some(("PotPlayer", 0, !is_audio_only && low != "potplayer")),
            "microsoft.media.player.exe" => Some(("Media Player", 1, !is_audio_only)),
            _ => None,
        };
        if let Some((label, prio, playing)) = player_match {
            if playing {
                let media = clean_media_title(
                    &title,
                    &[" - vlc media player", " - media player classic", " - potplayer", " - mpv"],
                );
                let key = format!("{exe}|{media}");
                ctx.candidates.push((
                    prio,
                    DetectedVideo {
                        hwnd: hwnd.0 as isize,
                        exe_name: exe,
                        app_label: label.into(),
                        media_title: if media.is_empty() { title } else { media },
                        source_key: key,
                        is_fullscreen: is_fs,
                    },
                ));
            }
            return BOOL(1);
        }

        let browser_label = match exe.as_str() {
            "chrome.exe" => Some("Chrome"),
            "msedge.exe" => Some("Edge"),
            "brave.exe" => Some("Brave"),
            "firefox.exe" => Some("Firefox"),
            "opera.exe" => Some("Opera"),
            _ => None,
        };
        if let Some(blabel) = browser_label {
            let site_tag: Option<(&str, u8)> = if low.contains(" - youtube")
                && !low.contains("youtube music")
                && !low.starts_with("youtube -")
                && !low.starts_with("youtube studio")
            {
                Some(("YouTube", 1))
            } else if low.contains("netflix") {
                Some(("Netflix", 1))
            } else if low.contains("twitch") {
                Some(("Twitch", 1))
            } else if low.contains("disney+") {
                Some(("Disney+", 1))
            } else if low.contains("prime video") {
                Some(("Prime Video", 1))
            } else if low.contains("crunchyroll") {
                Some(("Crunchyroll", 1))
            } else if low.contains("bilibili") {
                Some(("Bilibili", 1))
            } else if low.contains("vimeo") {
                Some(("Vimeo", 1))
            } else if low.contains("plex") || low.contains("jellyfin") || low.contains("emby") {
                Some(("Media Stream", 1))
            } else if low.contains("hulu") || low.contains("apple tv") || low.contains("kick") || low.contains("dailymotion") || low.contains("rumble") || low.contains("anime") {
                Some(("Video Stream", 2))
            } else if is_fs {
                Some(("Fullscreen Video", 2))
            } else {
                None
            };

            if let Some((site, prio)) = site_tag {
                let media = clean_media_title(
                    &title,
                    &[
                        " - google chrome",
                        " - microsoft\u{200b} edge",
                        " - microsoft edge",
                        " - brave",
                        " - mozilla firefox",
                        " - opera",
                        " - youtube",
                        " - twitch",
                        " - netflix",
                    ],
                );
                let key = format!("{exe}|{site}|{media}");
                ctx.candidates.push((
                    prio,
                    DetectedVideo {
                        hwnd: hwnd.0 as isize,
                        exe_name: exe,
                        app_label: format!("{blabel} ({site})"),
                        media_title: if media.is_empty() { site.into() } else { media },
                        source_key: key,
                        is_fullscreen: is_fs,
                    },
                ));
            }
        }
        BOOL(1)
    }

    unsafe {
        let mut ctx = EnumCtx {
            audio_exes,
            screen_w: GetSystemMetrics(SM_CXSCREEN).max(1280),
            screen_h: GetSystemMetrics(SM_CYSCREEN).max(720),
            candidates: Vec::new(),
        };
        let _ = EnumWindows(Some(cb), LPARAM(&mut ctx as *mut EnumCtx as isize));
        ctx.candidates.sort_by_key(|(prio, d)| (*prio, !d.is_fullscreen));
        ctx.candidates.into_iter().next().map(|(_, d)| d)
    }
}

// ==============================================================================
// 2. TOGGLEABLE GPU + CPU VISION WORKER THREAD (ZERO AUDIO INTERFERENCE!)
// ==============================================================================
pub struct VideoAnalyzerHandle {
    stop: Arc<AtomicBool>,
    target_hwnd: Arc<AtomicIsize>,
    gpu_mode: Arc<AtomicU8>,
    worker: Option<JoinHandle<()>>,
}

impl VideoAnalyzerHandle {
    pub fn start(
        visual_state: Arc<Mutex<VisualFrameState>>,
        av_bridge: Arc<SharedAudioVisionBridge>,
        initial_target: Option<&DetectedVideo>,
        initial_gpu_mode: GpuAccelMode,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let target_hwnd = Arc::new(AtomicIsize::new(initial_target.map(|d| d.hwnd).unwrap_or(0)));
        let gpu_mode = Arc::new(AtomicU8::new(initial_gpu_mode.to_u8()));
        if let Ok(mut st) = visual_state.lock() {
            st.active = true;
            if let Some(d) = initial_target {
                st.target_app = d.app_label.clone();
                st.target_title = d.media_title.clone();
            } else {
                st.target_app = "Active Screen".into();
                st.target_title = "Live Video Viewport".into();
            }
        }

        let stop_c = stop.clone();
        let hwnd_c = target_hwnd.clone();
        let gpu_c = gpu_mode.clone();
        let worker = std::thread::Builder::new()
            .name("Rust-CinemaVisionAI".into())
            .spawn(move || run_vision_ai_loop(visual_state, av_bridge, hwnd_c, gpu_c, stop_c))
            .ok();

        Self { stop, target_hwnd, gpu_mode, worker }
    }

    pub fn update_target(&self, hwnd: isize) {
        self.target_hwnd.store(hwnd, Ordering::Relaxed);
    }

    /// Hot-swap GPU acceleration live (`Off` <-> `Auto` <-> any detected Hardware GPU)!
    pub fn set_gpu_mode(&self, mode: GpuAccelMode) {
        self.gpu_mode.store(mode.to_u8(), Ordering::Relaxed);
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl Drop for VideoAnalyzerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

fn bgra_to_rgba(bgra: &[u8], dst_rgba: &mut [u8]) {
    let n = bgra.len() / 4;
    for i in 0..n {
        dst_rgba[i * 4] = bgra[i * 4 + 2];
        dst_rgba[i * 4 + 1] = bgra[i * 4 + 1];
        dst_rgba[i * 4 + 2] = bgra[i * 4];
        dst_rgba[i * 4 + 3] = 255;
    }
}

fn downsample_preview_from_rgba128(rgba128: &[u8]) -> Vec<[u8; 3]> {
    let mut prev = vec![[0u8; 3]; PREV_W * PREV_H];
    for py in 0..PREV_H {
        let sy = py * 4 + 2;
        for px in 0..PREV_W {
            let sx = px * 4 + 2;
            let idx = (sy * GPU_W + sx) * 4;
            prev[py * PREV_W + px] = [rgba128[idx], rgba128[idx + 1], rgba128[idx + 2]];
        }
    }
    prev
}

fn run_vision_ai_loop(
    visual_state: Arc<Mutex<VisualFrameState>>,
    av_bridge: Arc<SharedAudioVisionBridge>,
    target_hwnd: Arc<AtomicIsize>,
    gpu_mode_atomic: Arc<AtomicU8>,
    stop: Arc<AtomicBool>,
) {
    // Keep Vision AI thread below normal priority so it NEVER preempts real-time audio DSP!
    unsafe {
        let h = windows::Win32::System::Threading::GetCurrentThread();
        let _ = windows::Win32::System::Threading::SetThreadPriority(
            h,
            windows::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
        );
    }
    let weights = VideoSpaceWeights::load();
    let mut cpu_engine = CpuVisionEngine::new(GPU_W, GPU_H, weights.clone());
    let mut gpu_engine: Option<GpuVisionEngine> = None;
    let mut active_gpu_req = GpuAccelMode::Off;
    let mut rgba_scratch = vec![0u8; GPU_W * GPU_H * 4];

    unsafe {
        let screen_dc = GetDC(HWND::default());
        if screen_dc.0.is_null() {
            return;
        }
        let mem_dc = CreateCompatibleDC(screen_dc);
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: GPU_W as i32,
                biHeight: -(GPU_H as i32),
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let Ok(dib) = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0) else {
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(HWND::default(), screen_dc);
            return;
        };
        let old_obj = SelectObject(mem_dc, dib);
        SetStretchBltMode(mem_dc, COLORONCOLOR);

        let mut prev_bright = 0.35f32;
        let mut smooth_env = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut smooth_motion = 0.0f32;
        let mut smooth_lr = 0.0f32;
        let mut prev_lr = 0.0f32;
        let mut lr_vel = 0.0f32;
        let mut smooth_depth = 0.0f32;
        let mut smooth_elev = 0.0f32;
        let mut flash_seq = 0u32;
        let mut last_flash = Instant::now() - Duration::from_secs(5);
        let mut last_tick = Instant::now();
        let mut fps_ema = 0.0f32;
        let mut obj_engine = VisionObjectEngine::new();

        while !stop.load(Ordering::Relaxed) {
            let t0 = Instant::now();

            // 1. Live GPU hot-swap check (releasing GPU immediately when toggled Off -> 0 MB VRAM!)
            let req_mode = GpuAccelMode::from_u8(gpu_mode_atomic.load(Ordering::Relaxed));
            if req_mode != active_gpu_req {
                gpu_engine = None; // Drop old D3D11/DXGI device & free 100% VRAM first!
                active_gpu_req = req_mode;
                if req_mode != GpuAccelMode::Off {
                    if let Ok(eng) = GpuVisionEngine::try_new(req_mode, &weights) {
                        gpu_engine = Some(eng);
                    }
                }
            }

            let sw = GetSystemMetrics(SM_CXSCREEN).max(640);
            let sh = GetSystemMetrics(SM_CYSCREEN).max(480);

            let hwnd_val = target_hwnd.load(Ordering::Relaxed);
            let (mut rx, mut ry, mut rw, mut rh) = (0, 0, sw, sh);
            if hwnd_val != 0 {
                let hw = HWND(hwnd_val as *mut _);
                let mut rc = RECT::default();
                if IsWindowVisible(hw).as_bool() && !IsIconic(hw).as_bool() && GetWindowRect(hw, &mut rc).is_ok() {
                    let w = (rc.right - rc.left).max(160);
                    let h = (rc.bottom - rc.top).max(120);
                    let is_fs = w >= sw - 16 && h >= sh - 16;
                    if is_fs {
                        rx = rc.left.max(0);
                        ry = rc.top.max(0);
                        rw = w.min(sw - rx);
                        rh = h.min(sh - ry);
                    } else {
                        let top_trim = (h as f32 * 0.13) as i32;
                        let bot_trim = (h as f32 * 0.06) as i32;
                        let side_trim = (w as f32 * 0.04) as i32;
                        rx = (rc.left + side_trim).clamp(0, sw - 64);
                        ry = (rc.top + top_trim).clamp(0, sh - 36);
                        rw = (w - side_trim * 2).clamp(64, sw - rx);
                        rh = (h - top_trim - bot_trim).clamp(36, sh - ry);
                    }
                }
            }

            // 2. Capture frame: Prefer Zero-Copy DXGI Desktop Duplication when GPU is ON!
            let mut got_rgba = false;
            let mut used_dxgi = false;
            if let Some(gpu) = gpu_engine.as_mut() {
                if let Some(dx_buf) = gpu.try_capture_dxgi(rx, ry, rw, rh) {
                    rgba_scratch.copy_from_slice(&dx_buf);
                    got_rgba = true;
                    used_dxgi = true;
                }
            }

            // Seamless GDI / PrintWindow fallback (when GPU == Off, screen static, or UAC/occluded)
            if !got_rgba {
                let mut ok = StretchBlt(
                    mem_dc, 0, 0, GPU_W as i32, GPU_H as i32,
                    screen_dc, rx, ry, rw, rh, SRCCOPY,
                )
                .as_bool();

                if !ok && hwnd_val != 0 {
                    let hw = HWND(hwnd_val as *mut _);
                    let mut rc = RECT::default();
                    if GetWindowRect(hw, &mut rc).is_ok() {
                        let ww = (rc.right - rc.left).clamp(64, 3840);
                        let wh = (rc.bottom - rc.top).clamp(36, 2160);
                        let wdc = CreateCompatibleDC(screen_dc);
                        let wbmp = CreateCompatibleBitmap(screen_dc, ww, wh);
                        if !wbmp.0.is_null() {
                            let ow = SelectObject(wdc, wbmp);
                            if PrintWindow(hw.0, wdc.0, 2) != 0 {
                                let top_t = if ww >= sw - 16 { 0 } else { (wh as f32 * 0.13) as i32 };
                                let bot_t = if ww >= sw - 16 { 0 } else { (wh as f32 * 0.06) as i32 };
                                ok = StretchBlt(
                                    mem_dc, 0, 0, GPU_W as i32, GPU_H as i32,
                                    wdc, 0, top_t, ww, (wh - top_t - bot_t).max(36), SRCCOPY,
                                )
                                .as_bool();
                            }
                            SelectObject(wdc, ow);
                            let _ = DeleteObject(wbmp);
                        }
                        let _ = DeleteDC(wdc);
                    }
                }
                if ok && !bits_ptr.is_null() {
                    let bgra = std::slice::from_raw_parts(bits_ptr as *const u8, GPU_W * GPU_H * 4);
                    bgra_to_rgba(bgra, &mut rgba_scratch);
                    got_rgba = true;
                }
            }

            // 3. Execute Neural Vision AI + 3D Optical Flow on GPU (or CPU parity when Off)!
            if got_rgba {
                let (res, using_gpu, backend_label) = if let Some(gpu) = gpu_engine.as_mut() {
                    let r = gpu.process_rgba128(&rgba_scratch, used_dxgi);
                    let cap_tag = if used_dxgi { "DXGI Zero-Copy" } else { "D3D11 Compute" };
                    let lbl = format!("GPU: {} ({cap_tag})", gpu.adapter_name);
                    (r, true, lbl)
                } else {
                    let r = cpu_engine.process_frame(&rgba_scratch, false);
                    (r, false, "CPU Zero-GPU (VideoSpaceNet)".into())
                };

                let drm_fallback = res.brightness < 0.008 && res.motion_mag < 0.005;
                let d_bright = res.brightness - prev_bright;
                prev_bright = 0.50 * prev_bright + 0.50 * res.brightness;
                let mut flash_str = 0.0f32;
                if d_bright > 0.13 && last_flash.elapsed() > Duration::from_millis(320) {
                    flash_seq = flash_seq.wrapping_add(1);
                    flash_str = ((d_bright - 0.10) * 3.5).clamp(0.25, 1.0);
                    last_flash = Instant::now();
                }

                let target_probs = if drm_fallback {
                    [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                } else {
                    res.probs
                };

                let scene_cut = res.motion_mag > 0.55 || d_bright.abs() > 0.18;
                let fast_a = if using_gpu { 0.32 } else { 0.45 };
                for i in 0..7 {
                    let alpha = if scene_cut { 0.56 } else if target_probs[i] > smooth_env[i] { fast_a } else { fast_a * 0.65 };
                    smooth_env[i] = smooth_env[i] * (1.0 - alpha) + target_probs[i] * alpha;
                }
                let s_tot: f32 = smooth_env.iter().sum::<f32>() + 1e-6;
                let mut dom = 0usize;
                for i in 0..7 {
                    smooth_env[i] /= s_tot;
                    if smooth_env[i] > smooth_env[dom] { dom = i; }
                }

                // Predictive 3D Optical Flow Lead (L/R pan + approaching/receding depth + overhead elevation!)
                smooth_motion = 0.65 * smooth_motion + 0.35 * res.motion_mag;
                smooth_lr = 0.58 * smooth_lr + 0.42 * res.flow_lr;
                lr_vel = 0.55 * lr_vel + 0.45 * (smooth_lr - prev_lr);
                prev_lr = smooth_lr;
                let predicted_pan = (smooth_lr + 0.32 * lr_vel).clamp(-1.0, 1.0);
                smooth_depth = 0.68 * smooth_depth + 0.32 * res.flow_depth;
                smooth_elev = 0.68 * smooth_elev + 0.32 * res.flow_top_elev;

                let mut surround_gains = [0.0f32; 8];
                for s in 0..7 {
                    let w = smooth_env[s];
                    for ch in 0..8 {
                        surround_gains[ch] += w * SCENE_SURROUND_PROFILES[s][ch];
                    }
                }

                let preview = downsample_preview_from_rgba128(&rgba_scratch);
                let av_cue = av_bridge.snapshot();
                let obj_plan = if drm_fallback {
                    obj_engine.reset();
                    AudioDistributionPlan::default()
                } else {
                    obj_engine.analyze_rgba128(&rgba_scratch, Some(&res.grid_heatmap), av_cue)
                };
                let dt_s = last_tick.elapsed().as_secs_f32().max(0.01);
                last_tick = Instant::now();
                let inst_fps = (1.0 / dt_s).clamp(1.0, 60.0);
                fps_ema = if fps_ema == 0.0 { inst_fps } else { 0.85 * fps_ema + 0.15 * inst_fps };

                if let Ok(mut st) = visual_state.try_lock() {
                    st.active = true;
                    st.drm_fallback = drm_fallback;
                    st.using_gpu = using_gpu;
                    st.using_dxgi = used_dxgi;
                    st.active_backend = backend_label;
                    st.vision_fps = fps_ema;
                    st.dominant_env = dom;
                    st.env_weights = smooth_env;
                    st.surround_gains = surround_gains;
                    st.brightness = res.brightness;
                    st.dark_ratio = res.dark_ratio;
                    st.motion_mag = smooth_motion;
                    st.motion_lr = smooth_lr;
                    st.predicted_pan = predicted_pan;
                    st.flow_depth = smooth_depth;
                    st.flow_top_elev = smooth_elev;
                    st.shimmer_hf = res.shimmer_hf;
                    if flash_str > 0.0 {
                        st.flash_seq = flash_seq;
                        st.flash_strength = flash_str;
                    }
                    st.avg_rgb = res.avg_rgb;
                    st.preview_rgb = preview;
                    st.capture_ms = if st.capture_ms == 0.0 {
                        res.gpu_ms + obj_plan.analyze_ms
                    } else {
                        0.80 * st.capture_ms + 0.20 * (res.gpu_ms + obj_plan.analyze_ms)
                    };
                    st.grid_cnn_ms = if st.grid_cnn_ms == 0.0 {
                        res.grid_cnn_ms
                    } else {
                        0.80 * st.grid_cnn_ms + 0.20 * res.grid_cnn_ms
                    };
                    st.object_plan = obj_plan;
                }
            }

            // GPU Mode: silky 15 FPS (66 ms cadence, <1% GPU, ~0.05% CPU!)
            // CPU Off Mode: calm 5 FPS (200 ms cadence, <0.15% CPU, 0 MB VRAM!)
            let target_ms = if gpu_engine.is_some() { 66u64 } else { 200u64 };
            let elapsed = t0.elapsed();
            if elapsed < Duration::from_millis(target_ms) {
                let mut rem = Duration::from_millis(target_ms) - elapsed;
                while rem > Duration::from_millis(30) && !stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(30));
                    rem -= Duration::from_millis(30);
                }
                if !stop.load(Ordering::Relaxed) {
                    std::thread::sleep(rem);
                }
            }
        }

        // Explicitly drop GPU context BEFORE exiting thread -> 100% VRAM released!
        drop(gpu_engine);
        if let Ok(mut st) = visual_state.lock() {
            st.active = false;
            st.using_gpu = false;
            st.using_dxgi = false;
            st.active_backend = "Standby (0 MB VRAM)".into();
            st.vision_fps = 0.0;
            st.object_plan = AudioDistributionPlan::default();
        }
        SelectObject(mem_dc, old_obj);
        let _ = DeleteObject(dib);
        let _ = DeleteDC(mem_dc);
        let _ = ReleaseDC(HWND::default(), screen_dc);
    }
}

// ==============================================================================
// 3. CAUSAL 5.33 ms 4-STEM NEURAL AUDIO SEPARATOR (ARCANE BAND-SPLIT / STEMMASKNET)
//    Exact Princen-Bradley Sine-Window WOLA (512-pt FFT, 256-sample hop, 0 allocs!)
// ==============================================================================
struct VideoArcaneSeparator {
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    win: [f32; HEAD_FFT],

    a_erb_sparse: [Vec<(usize, f32)>; V_ERB],
    u_erb_sparse: Vec<Vec<(usize, f32)>>,
    prior_lfe_cap: [f32; HEAD_BINS],
    prior_vocal_band: [f32; HEAD_BINS],
    band_pos: [f32; V_ERB],

    // StemMaskNet (7 -> 28 -> 16 -> 4)
    sm_mean: [f32; 7], sm_std: [f32; 7],
    sm_w1: Vec<f32>, sm_b1: [f32; 28],
    sm_w2: Vec<f32>, sm_b2: [f32; 16],
    sm_w3: Vec<f32>, sm_b3: [f32; 4],

    // Arcane Band-Split (4 sub-bands x 12 -> 24 -> 16 -> 4)
    ar_mean: [[f32; 12]; 4], ar_std: [[f32; 12]; 4],
    ar_w1: [Vec<f32>; 4], ar_b1: [[f32; 24]; 4],
    ar_w2: [Vec<f32>; 4], ar_b2: [[f32; 16]; 4],
    ar_w3: [Vec<f32>; 4], ar_b3: [[f32; 4]; 4],

    // Persistent causal state & WOLA overlap-add tails (ZERO heap alloc per block!)
    prev_in_l: [f32; VIDEO_BLOCK_SIZE],
    prev_in_r: [f32; VIDEO_BLOCK_SIZE],
    ola_voc: [f32; VIDEO_BLOCK_SIZE],
    ola_lfe_l: [f32; VIDEO_BLOCK_SIZE],
    ola_lfe_r: [f32; VIDEO_BLOCK_SIZE],
    ola_fg_l: [f32; VIDEO_BLOCK_SIZE],
    ola_fg_r: [f32; VIDEO_BLOCK_SIZE],
    ola_amb_l: [f32; VIDEO_BLOCK_SIZE],
    ola_amb_r: [f32; VIDEO_BLOCK_SIZE],

    prev_erb_mag: [f32; V_ERB],
    ar_ema_log: [f32; V_ERB],
    ar_ema_flux: [f32; V_ERB],
    ar_has_ema: bool,

    m_vocal: [f32; HEAD_BINS],
    m_lfe: [f32; HEAD_BINS],
    m_fg: [f32; HEAD_BINS],
    m_amb: [f32; HEAD_BINS],

    // Scratch buffers
    td: [f32; HEAD_FFT],
    xl: [Complex32; HEAD_BINS],
    xr: [Complex32; HEAD_BINS],
    spec_tmp: [Complex32; HEAD_BINS],
    out_tmp: [f32; HEAD_FFT],

    pub stem_ema: [f32; 4], // [Vocal, LFE, Foreground, Ambient]
    pub dialogue_presence: f32,
}

impl VideoArcaneSeparator {
    fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(HEAD_FFT);
        let c2r = planner.plan_fft_inverse(HEAD_FFT);

        // Exact Princen-Bradley Sine window: w[n]^2 + w[n+256]^2 == 1.0000000 at every sample!
        let mut win = [0.0f32; HEAD_FFT];
        for n in 0..HEAD_FFT {
            win[n] = (PI * (n as f32 + 0.5) / (HEAD_FFT as f32)).sin();
        }

        // Build 24-band cochlear ERB filterbank directly on 512-pt FFT (257 bins)
        let hz_to_erb = |f: f32| 21.4 * (1.0 + 0.00437 * f).log10();
        let erb_to_hz = |e: f32| (10.0f32.powf(e / 21.4) - 1.0) / 0.00437;
        let e_min = hz_to_erb(25.0);
        let e_max = hz_to_erb(18500.0);
        let mut c_e = [0.0f32; V_ERB + 2];
        let mut c_hz = [0.0f32; V_ERB + 2];
        for i in 0..(V_ERB + 2) {
            c_e[i] = e_min + (e_max - e_min) * (i as f32) / ((V_ERB + 1) as f32);
            c_hz[i] = erb_to_hz(c_e[i]);
        }

        let mut freqs = [0.0f32; HEAD_BINS];
        let mut prior_lfe_cap = [0.0f32; HEAD_BINS];
        let mut prior_vocal_band = [0.0f32; HEAD_BINS];
        for k in 0..HEAD_BINS {
            let f = (k as f32) * (SAMPLE_RATE as f32) / (HEAD_FFT as f32);
            freqs[k] = f;
            prior_lfe_cap[k] = 1.0 / (1.0 + (f / 165.0).powi(6)); // Covers <65 Hz sub + 65-160 Hz directional upper-bass!
            prior_vocal_band[k] = (1.0 / (1.0 + (145.0 / (f + 1.0)).powi(4)))
                * (1.0 / (1.0 + (f / 5400.0).powi(4)));
        }

        let mut fb = [[0.0f32; HEAD_BINS]; V_ERB];
        for b in 0..V_ERB {
            let (lo, mid, hi) = (c_e[b], c_e[b + 1], c_e[b + 2]);
            for k in 0..HEAD_BINS {
                let fe = hz_to_erb(freqs[k]);
                let up = (fe - lo) / (mid - lo).max(1e-6);
                let dn = (hi - fe) / (hi - mid).max(1e-6);
                fb[b][k] = up.min(dn).clamp(0.0, 1.0);
            }
        }
        for k in 0..HEAD_BINS {
            if freqs[k] <= c_hz[1] { fb[0][k] = fb[0][k].max(1.0); }
            if freqs[k] >= c_hz[V_ERB] { fb[V_ERB - 1][k] = fb[V_ERB - 1][k].max(1.0); }
        }

        let mut a_erb_sparse: [Vec<(usize, f32)>; V_ERB] = std::array::from_fn(|_| Vec::new());
        for b in 0..V_ERB {
            let sum: f32 = fb[b].iter().sum::<f32>() + 1e-9;
            for k in 0..HEAD_BINS {
                let v = fb[b][k] / sum;
                if v > 1e-5 { a_erb_sparse[b].push((k, v)); }
            }
        }
        let mut u_erb_sparse = vec![Vec::new(); HEAD_BINS];
        for k in 0..HEAD_BINS {
            let mut sum = 1e-9f32;
            for b in 0..V_ERB { sum += fb[b][k]; }
            for b in 0..V_ERB {
                let v = fb[b][k] / sum;
                if v > 1e-5 { u_erb_sparse[k].push((b, v)); }
            }
        }
        let mut band_pos = [0.0f32; V_ERB];
        for b in 0..V_ERB { band_pos[b] = (b as f32) / ((V_ERB - 1) as f32); }

        // Load trained weights directly from embedded ai_weights.bin!
        let mut w = parse_weights_bin();
        let take = |m: &mut HashMap<String, Vec<f32>>, k: &str, n: usize, def: f32| -> Vec<f32> {
            m.remove(k).filter(|v| v.len() == n).unwrap_or_else(|| vec![def; n])
        };

        let mut sm_mean = [0.0f32; 7]; sm_mean.copy_from_slice(&take(&mut w, "sm_mean", 7, 0.0));
        let mut sm_std = [1.0f32; 7]; sm_std.copy_from_slice(&take(&mut w, "sm_std", 7, 1.0));
        let sm_w1 = take(&mut w, "sm_W1", 7 * 28, 0.0);
        let mut sm_b1 = [0.0f32; 28]; sm_b1.copy_from_slice(&take(&mut w, "sm_b1", 28, 0.0));
        let sm_w2 = take(&mut w, "sm_W2", 28 * 16, 0.0);
        let mut sm_b2 = [0.0f32; 16]; sm_b2.copy_from_slice(&take(&mut w, "sm_b2", 16, 0.0));
        let sm_w3 = take(&mut w, "sm_W3", 16 * 4, 0.0);
        let mut sm_b3 = [0.0f32; 4]; sm_b3.copy_from_slice(&take(&mut w, "sm_b3", 4, 0.0));

        let ar_mean_raw = take(&mut w, "ar_mean", 4 * 12, 0.0);
        let ar_std_raw = take(&mut w, "ar_std", 4 * 12, 1.0);
        let ar_w1_raw = take(&mut w, "ar_W1", 4 * 12 * 24, 0.0);
        let ar_b1_raw = take(&mut w, "ar_b1", 4 * 24, 0.0);
        let ar_w2_raw = take(&mut w, "ar_W2", 4 * 24 * 16, 0.0);
        let ar_b2_raw = take(&mut w, "ar_b2", 4 * 16, 0.0);
        let ar_w3_raw = take(&mut w, "ar_W3", 4 * 16 * 4, 0.0);
        let ar_b3_raw = take(&mut w, "ar_b3", 4 * 4, 0.0);

        let mut ar_mean = [[0.0f32; 12]; 4];
        let mut ar_std = [[1.0f32; 12]; 4];
        let mut ar_w1: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
        let mut ar_b1 = [[0.0f32; 24]; 4];
        let mut ar_w2: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
        let mut ar_b2 = [[0.0f32; 16]; 4];
        let mut ar_w3: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
        let mut ar_b3 = [[0.0f32; 4]; 4];
        for sb in 0..4 {
            ar_mean[sb].copy_from_slice(&ar_mean_raw[sb * 12..(sb + 1) * 12]);
            ar_std[sb].copy_from_slice(&ar_std_raw[sb * 12..(sb + 1) * 12]);
            ar_w1[sb] = ar_w1_raw[sb * 288..(sb + 1) * 288].to_vec();
            ar_b1[sb].copy_from_slice(&ar_b1_raw[sb * 24..(sb + 1) * 24]);
            ar_w2[sb] = ar_w2_raw[sb * 384..(sb + 1) * 384].to_vec();
            ar_b2[sb].copy_from_slice(&ar_b2_raw[sb * 16..(sb + 1) * 16]);
            ar_w3[sb] = ar_w3_raw[sb * 64..(sb + 1) * 64].to_vec();
            ar_b3[sb].copy_from_slice(&ar_b3_raw[sb * 4..(sb + 1) * 4]);
        }

        Self {
            r2c, c2r, win,
            a_erb_sparse, u_erb_sparse, prior_lfe_cap, prior_vocal_band, band_pos,
            sm_mean, sm_std, sm_w1, sm_b1, sm_w2, sm_b2, sm_w3, sm_b3,
            ar_mean, ar_std, ar_w1, ar_b1, ar_w2, ar_b2, ar_w3, ar_b3,
            prev_in_l: [0.0; VIDEO_BLOCK_SIZE],
            prev_in_r: [0.0; VIDEO_BLOCK_SIZE],
            ola_voc: [0.0; VIDEO_BLOCK_SIZE],
            ola_lfe_l: [0.0; VIDEO_BLOCK_SIZE],
            ola_lfe_r: [0.0; VIDEO_BLOCK_SIZE],
            ola_fg_l: [0.0; VIDEO_BLOCK_SIZE],
            ola_fg_r: [0.0; VIDEO_BLOCK_SIZE],
            ola_amb_l: [0.0; VIDEO_BLOCK_SIZE],
            ola_amb_r: [0.0; VIDEO_BLOCK_SIZE],
            prev_erb_mag: [0.0; V_ERB],
            ar_ema_log: [0.0; V_ERB],
            ar_ema_flux: [0.0; V_ERB],
            ar_has_ema: false,
            m_vocal: [0.25; HEAD_BINS],
            m_lfe: [0.10; HEAD_BINS],
            m_fg: [0.40; HEAD_BINS],
            m_amb: [0.25; HEAD_BINS],
            td: [0.0; HEAD_FFT],
            xl: [Complex32::new(0.0, 0.0); HEAD_BINS],
            xr: [Complex32::new(0.0, 0.0); HEAD_BINS],
            spec_tmp: [Complex32::new(0.0, 0.0); HEAD_BINS],
            out_tmp: [0.0; HEAD_FFT],
            stem_ema: [0.0; 4],
            dialogue_presence: 0.0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn separate_block(
        &mut self,
        in_l: &[f32; VIDEO_BLOCK_SIZE],
        in_r: &[f32; VIDEO_BLOCK_SIZE],
        engine: VideoAiEngine,
        voc_m: &mut [f32; VIDEO_BLOCK_SIZE],
        lfe_l: &mut [f32; VIDEO_BLOCK_SIZE],
        lfe_r: &mut [f32; VIDEO_BLOCK_SIZE],
        fg_l: &mut [f32; VIDEO_BLOCK_SIZE],
        fg_r: &mut [f32; VIDEO_BLOCK_SIZE],
        amb_l: &mut [f32; VIDEO_BLOCK_SIZE],
        amb_r: &mut [f32; VIDEO_BLOCK_SIZE],
    ) {
        let eps = 1e-9f32;
        // 1. Causal windowed 512-pt FFT on L & R
        for i in 0..VIDEO_BLOCK_SIZE {
            self.td[i] = self.prev_in_l[i] * self.win[i];
            self.td[VIDEO_BLOCK_SIZE + i] = in_l[i] * self.win[VIDEO_BLOCK_SIZE + i];
        }
        let _ = self.r2c.process(&mut self.td, &mut self.xl);

        for i in 0..VIDEO_BLOCK_SIZE {
            self.td[i] = self.prev_in_r[i] * self.win[i];
            self.td[VIDEO_BLOCK_SIZE + i] = in_r[i] * self.win[VIDEO_BLOCK_SIZE + i];
        }
        let _ = self.r2c.process(&mut self.td, &mut self.xr);

        self.prev_in_l.copy_from_slice(in_l);
        self.prev_in_r.copy_from_slice(in_r);

        // 2. Complex stereo cues across 257 bins -> 24 ERB bands
        let mut pow_tot = [0.0f32; HEAD_BINS];
        let mut coh_re = [0.0f32; HEAD_BINS];
        let mut coh_im = [0.0f32; HEAD_BINS];
        let mut sym_bin = [0.0f32; HEAD_BINS];
        let mut total_pow = eps;
        for k in 0..HEAD_BINS {
            let fl = self.xl[k];
            let fr = self.xr[k];
            let pl = fl.norm_sqr();
            let pr = fr.norm_sqr();
            let ml = pl.sqrt();
            let mr = pr.sqrt();
            let pt = 0.5 * (pl + pr) + eps;
            pow_tot[k] = pt;
            total_pow += pt;
            let cre = fl.re * fr.re + fl.im * fr.im;
            let cim = fl.im * fr.re - fl.re * fr.im;
            let denom = ml * mr + eps;
            coh_re[k] = (cre / denom).clamp(-1.0, 1.0);
            coh_im[k] = (cim / denom).clamp(-1.0, 1.0);
            sym_bin[k] = (2.0 * ml * mr) / (pl + pr + eps);
        }

        let mut erb_pow = [0.0f32; V_ERB];
        let mut erb_coh = [0.0f32; V_ERB];
        let mut erb_coh_im = [0.0f32; V_ERB];
        let mut erb_sym = [0.0f32; V_ERB];
        let mut mean_ep = eps;
        for b in 0..V_ERB {
            let (mut ep, mut ec, mut eci, mut es) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for &(k, wt) in &self.a_erb_sparse[b] {
                ep += wt * pow_tot[k];
                ec += wt * coh_re[k];
                eci += wt * coh_im[k];
                es += wt * sym_bin[k];
            }
            erb_pow[b] = ep;
            erb_coh[b] = ec;
            erb_coh_im[b] = eci;
            erb_sym[b] = es;
            mean_ep += ep;
        }
        mean_ep /= V_ERB as f32;

        let mut erb_log_n = [0.0f32; V_ERB];
        let mut erb_flux = [0.0f32; V_ERB];
        let mut glob_coh = 0.0f32;
        let mut glob_flux = 0.0f32;
        for b in 0..V_ERB {
            let el = (erb_pow[b] / mean_ep + 1e-4).log10();
            erb_log_n[b] = ((el + 2.5) / 4.0).clamp(0.0, 1.0);
            let emag = (erb_pow[b] + eps).sqrt();
            let diff = (emag - self.prev_erb_mag[b]).max(0.0);
            erb_flux[b] = (diff / (emag + self.prev_erb_mag[b] + eps) * 2.5).clamp(0.0, 1.0);
            self.prev_erb_mag[b] = emag;
            if !self.ar_has_ema {
                self.ar_ema_log[b] = erb_log_n[b];
                self.ar_ema_flux[b] = 0.0;
            } else {
                self.ar_ema_log[b] = 0.84 * self.ar_ema_log[b] + 0.16 * erb_log_n[b];
                self.ar_ema_flux[b] = 0.84 * self.ar_ema_flux[b] + 0.16 * erb_flux[b];
            }
            glob_coh += erb_coh[b];
            glob_flux += erb_flux[b];
        }
        self.ar_has_ema = true;
        glob_coh /= V_ERB as f32;
        glob_flux /= V_ERB as f32;

        // 3. Neural 4-Stem Inference (Arcane Band-Split OR StemMaskNet!)
        let mut masks_24 = [[0.0f32; 4]; V_ERB];
        if engine == VideoAiEngine::StemMaskNet {
            for b in 0..V_ERB {
                let raw = [erb_log_n[b], erb_coh[b], erb_sym[b], erb_flux[b], self.band_pos[b], glob_coh, glob_flux];
                let mut x = [0.0f32; 7];
                for j in 0..7 { x[j] = (raw[j] - self.sm_mean[j]) / self.sm_std[j]; }
                let mut h1 = self.sm_b1;
                for j in 0..7 {
                    let xj = x[j]; let row = j * 28;
                    for o in 0..28 { h1[o] += xj * self.sm_w1[row + o]; }
                }
                for v in &mut h1 { *v = gelu(*v); }
                let mut h2 = self.sm_b2;
                for j in 0..28 {
                    let hj = h1[j]; let row = j * 16;
                    for o in 0..16 { h2[o] += hj * self.sm_w2[row + o]; }
                }
                for v in &mut h2 { *v = gelu(*v); }
                let mut out = self.sm_b3;
                for j in 0..16 {
                    let hj = h2[j]; let row = j * 4;
                    for o in 0..4 { out[o] += hj * self.sm_w3[row + o]; }
                }
                let mx = out[0].max(out[1]).max(out[2]).max(out[3]);
                let mut esum = eps;
                for o in 0..4 { out[o] = (out[o] - mx).exp(); esum += out[o]; }
                for o in 0..4 { masks_24[b][o] = out[o] / esum; }
            }
        } else {
            // Arcane Band-Split (Moises-Light 4-Subband Complex Separator!)
            for sb in 0..4 {
                let b_start = sb * 6;
                let mut sb_mean = 0.0f32;
                for loc in 0..6 { sb_mean += erb_log_n[b_start + loc]; }
                sb_mean /= 6.0;
                for loc in 0..6 {
                    let b = b_start + loc;
                    let pe = erb_log_n[b.saturating_sub(1)];
                    let ne = erb_log_n[(b + 1).min(V_ERB - 1)];
                    let contrast = ((erb_log_n[b] - 0.5 * (pe + ne)) * 3.0).clamp(-1.0, 1.0);
                    let raw = [
                        erb_log_n[b], erb_coh[b], erb_coh_im[b], erb_sym[b],
                        erb_flux[b], self.ar_ema_log[b], self.ar_ema_flux[b], contrast,
                        (loc as f32) / 5.0, sb_mean, glob_coh, glob_flux,
                    ];
                    let mut x = [0.0f32; 12];
                    for j in 0..12 { x[j] = (raw[j] - self.ar_mean[sb][j]) / self.ar_std[sb][j]; }
                    let mut h1 = self.ar_b1[sb];
                    for j in 0..12 {
                        let xj = x[j]; let row = j * 24;
                        for o in 0..24 { h1[o] += xj * self.ar_w1[sb][row + o]; }
                    }
                    for v in &mut h1 { *v = gelu(*v); }
                    let mut h2 = self.ar_b2[sb];
                    for j in 0..24 {
                        let hj = h1[j]; let row = j * 16;
                        for o in 0..16 { h2[o] += hj * self.ar_w2[sb][row + o]; }
                    }
                    for v in &mut h2 { *v = gelu(*v); }
                    let mut out = self.ar_b3[sb];
                    for j in 0..16 {
                        let hj = h2[j]; let row = j * 4;
                        for o in 0..4 { out[o] += hj * self.ar_w3[sb][row + o]; }
                    }
                    let mx = out[0].max(out[1]).max(out[2]).max(out[3]);
                    let mut esum = eps;
                    for o in 0..4 { out[o] = (out[o] - mx).exp(); esum += out[o]; }
                    for o in 0..4 { masks_24[b][o] = out[o] / esum; }
                }
            }
        }

        // 4. Upsample 24 ERB masks -> 257 bins + smooth temporal continuity
        let (mut ev, mut el, mut ef, mut ea) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for k in 0..HEAD_BINS {
            let (mut mv, mut ml, mut mf, mut ma) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for &(b, wt) in &self.u_erb_sparse[k] {
                mv += wt * masks_24[b][0];
                ml += wt * masks_24[b][1];
                mf += wt * masks_24[b][2];
                ma += wt * masks_24[b][3];
            }
            ml *= self.prior_lfe_cap[k];
            mv *= self.prior_vocal_band[k] * coh_re[k].max(0.0).clamp(0.12, 1.0);
            let s = mv + ml + mf + ma + eps;
            self.m_vocal[k] = 0.50 * self.m_vocal[k] + 0.50 * (mv / s);
            self.m_lfe[k] = 0.50 * self.m_lfe[k] + 0.50 * (ml / s);
            self.m_fg[k] = 0.50 * self.m_fg[k] + 0.50 * (mf / s);
            self.m_amb[k] = 0.50 * self.m_amb[k] + 0.50 * (ma / s);

            let p = pow_tot[k];
            ev += p * self.m_vocal[k] * self.m_vocal[k];
            el += p * self.m_lfe[k] * self.m_lfe[k];
            ef += p * self.m_fg[k] * self.m_fg[k];
            ea += p * self.m_amb[k] * self.m_amb[k];
        }
        let raw_stems = [
            (ev / total_pow).clamp(0.0, 1.0).sqrt(),
            (el / total_pow).clamp(0.0, 1.0).sqrt(),
            (ef / total_pow).clamp(0.0, 1.0).sqrt(),
            (ea / total_pow).clamp(0.0, 1.0).sqrt(),
        ];
        for i in 0..4 {
            self.stem_ema[i] = 0.84 * self.stem_ema[i] + 0.16 * raw_stems[i];
        }
        self.dialogue_presence = 0.88 * self.dialogue_presence + 0.12 * (raw_stems[0] * 1.45).clamp(0.0, 1.0);

        // 5. Reconstruct 4 clean time-domain stems via exact Sine-Window WOLA (6 fast 512-pt IFFTs!)
        let inv = 1.0 / (HEAD_FFT as f32);
        let run_ifft_ola = |c2r: &Arc<dyn ComplexToReal<f32>>,
                            spec: &mut [Complex32; HEAD_BINS],
                            out_t: &mut [f32; HEAD_FFT],
                            win: &[f32; HEAD_FFT],
                            ola: &mut [f32; VIDEO_BLOCK_SIZE],
                            dst: &mut [f32; VIDEO_BLOCK_SIZE]| {
            spec[0].im = 0.0;
            spec[HEAD_BINS - 1].im = 0.0;
            let _ = c2r.process(spec, out_t);
            for i in 0..VIDEO_BLOCK_SIZE {
                dst[i] = ola[i] + out_t[i] * inv * win[i];
                ola[i] = out_t[VIDEO_BLOCK_SIZE + i] * inv * win[VIDEO_BLOCK_SIZE + i];
            }
        };

        // Vocal mono
        for k in 0..HEAD_BINS {
            self.spec_tmp[k] = (self.xl[k] + self.xr[k]) * (0.5 * self.m_vocal[k]);
        }
        run_ifft_ola(&self.c2r, &mut self.spec_tmp, &mut self.out_tmp, &self.win, &mut self.ola_voc, voc_m);

        // Stereo Sub + Upper-Bass (20-165 Hz) -> split at 65 Hz for Directional Upper-Bass (#7)!
        for k in 0..HEAD_BINS { self.spec_tmp[k] = self.xl[k] * self.m_lfe[k]; }
        run_ifft_ola(&self.c2r, &mut self.spec_tmp, &mut self.out_tmp, &self.win, &mut self.ola_lfe_l, lfe_l);
        for k in 0..HEAD_BINS { self.spec_tmp[k] = self.xr[k] * self.m_lfe[k]; }
        run_ifft_ola(&self.c2r, &mut self.spec_tmp, &mut self.out_tmp, &self.win, &mut self.ola_lfe_r, lfe_r);

        // Foreground stereo (L & R)
        for k in 0..HEAD_BINS { self.spec_tmp[k] = self.xl[k] * self.m_fg[k]; }
        run_ifft_ola(&self.c2r, &mut self.spec_tmp, &mut self.out_tmp, &self.win, &mut self.ola_fg_l, fg_l);
        for k in 0..HEAD_BINS { self.spec_tmp[k] = self.xr[k] * self.m_fg[k]; }
        run_ifft_ola(&self.c2r, &mut self.spec_tmp, &mut self.out_tmp, &self.win, &mut self.ola_fg_r, fg_r);

        // Ambient / Score stereo (L & R)
        for k in 0..HEAD_BINS { self.spec_tmp[k] = self.xl[k] * self.m_amb[k]; }
        run_ifft_ola(&self.c2r, &mut self.spec_tmp, &mut self.out_tmp, &self.win, &mut self.ola_amb_l, amb_l);
        for k in 0..HEAD_BINS { self.spec_tmp[k] = self.xr[k] * self.m_amb[k]; }
        run_ifft_ola(&self.c2r, &mut self.spec_tmp, &mut self.out_tmp, &self.win, &mut self.ola_amb_r, amb_r);
    }
}

// ==============================================================================
// 4. SAMPLE-EXACT FULL-LENGTH NON-UNIFORM HeSuVi 7.1 CONVOLVER (0..106.7 ms!)
//    Head: 8 x 256 (0..42.67 ms, 512-pt FFT, ZERO extra delay!)
//    Tail: 3 x 1024 (42.67..106.67 ms, 2048-pt FFT, STAGGERED across 4 sub-blocks -> FLAT CPU!)
// ==============================================================================
pub(crate) struct FullHesuvi7ChConvolver {
    // Head engine (256-sample blocks -> 0..2047 taps)
    r2c_h: Arc<dyn RealToComplex<f32>>,
    c2r_h: Arc<dyn ComplexToReal<f32>>,
    h_head_l: Vec<[[Complex32; HEAD_BINS]; 7]>, // HEAD_PARTS
    h_head_r: Vec<[[Complex32; HEAD_BINS]; 7]>, // HEAD_PARTS
    fdl_h: Vec<[[Complex32; HEAD_BINS]; 7]>,    // HEAD_PARTS
    prev_h: [[f32; VIDEO_BLOCK_SIZE]; 7],
    ptr_h: usize,
    td_h: [f32; HEAD_FFT],
    yl_h: [Complex32; HEAD_BINS],
    yr_h: [Complex32; HEAD_BINS],
    ol_h: [f32; HEAD_FFT],
    or_h: [f32; HEAD_FFT],

    // Staggered Tail engine (1024-sample blocks -> 2048..5119 taps = FULL 106.7 ms atmos.wav!)
    r2c_t: Arc<dyn RealToComplex<f32>>,
    c2r_t: Arc<dyn ComplexToReal<f32>>,
    h_tail_l: Vec<Vec<[Complex32; TAIL_BINS]>>, // [TAIL_PARTS][7]
    h_tail_r: Vec<Vec<[Complex32; TAIL_BINS]>>, // [TAIL_PARTS][7]
    fdl_t: Vec<Vec<[Complex32; TAIL_BINS]>>,    // [TAIL_PARTS][7]
    ptr_t: usize,
    phase: usize, // 0, 1, 2, 3 within each 1024-sample super-block!
    // Super-block ring: collecting current K, while staggering finished K-1 (which feeds super-block K+1!)
    cur_sb: [[f32; TAIL_BLK]; 7],
    work_sb: [[f32; TAIL_BLK]; 7],
    prev_work_sb: [[f32; TAIL_BLK]; 7],
    active_tail_l: [f32; TAIL_BLK],
    active_tail_r: [f32; TAIL_BLK],
    next_tail_l: [f32; TAIL_BLK],
    next_tail_r: [f32; TAIL_BLK],
    td_t: Vec<f32>,
    yl_t: Vec<Complex32>,
    yr_t: Vec<Complex32>,
    ol_t: Vec<f32>,
    or_t: Vec<f32>,
    has_tail: bool,
    pub loaded_profile: String,
    pub loaded_head_size: f32,
    pub loaded_taps: usize,
}

impl FullHesuvi7ChConvolver {
    pub(crate) fn new(profile_name: &str) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c_h = planner.plan_fft_forward(HEAD_FFT);
        let c2r_h = planner.plan_fft_inverse(HEAD_FFT);
        let r2c_t = planner.plan_fft_forward(TAIL_FFT);
        let c2r_t = planner.plan_fft_inverse(TAIL_FFT);
        let mut c = Self {
            r2c_h,
            c2r_h,
            h_head_l: vec![[[Complex32::new(0.0, 0.0); HEAD_BINS]; 7]; HEAD_PARTS],
            h_head_r: vec![[[Complex32::new(0.0, 0.0); HEAD_BINS]; 7]; HEAD_PARTS],
            fdl_h: vec![[[Complex32::new(0.0, 0.0); HEAD_BINS]; 7]; HEAD_PARTS],
            prev_h: [[0.0; VIDEO_BLOCK_SIZE]; 7],
            ptr_h: 0,
            td_h: [0.0; HEAD_FFT],
            yl_h: [Complex32::new(0.0, 0.0); HEAD_BINS],
            yr_h: [Complex32::new(0.0, 0.0); HEAD_BINS],
            ol_h: [0.0; HEAD_FFT],
            or_h: [0.0; HEAD_FFT],
            r2c_t,
            c2r_t,
            h_tail_l: vec![vec![[Complex32::new(0.0, 0.0); TAIL_BINS]; 7]; TAIL_PARTS],
            h_tail_r: vec![vec![[Complex32::new(0.0, 0.0); TAIL_BINS]; 7]; TAIL_PARTS],
            fdl_t: vec![vec![[Complex32::new(0.0, 0.0); TAIL_BINS]; 7]; TAIL_PARTS],
            ptr_t: 0,
            phase: 0,
            cur_sb: [[0.0; TAIL_BLK]; 7],
            work_sb: [[0.0; TAIL_BLK]; 7],
            prev_work_sb: [[0.0; TAIL_BLK]; 7],
            active_tail_l: [0.0; TAIL_BLK],
            active_tail_r: [0.0; TAIL_BLK],
            next_tail_l: [0.0; TAIL_BLK],
            next_tail_r: [0.0; TAIL_BLK],
            td_t: vec![0.0; TAIL_FFT],
            yl_t: vec![Complex32::new(0.0, 0.0); TAIL_BINS],
            yr_t: vec![Complex32::new(0.0, 0.0); TAIL_BINS],
            ol_t: vec![0.0; TAIL_FFT],
            or_t: vec![0.0; TAIL_FFT],
            has_tail: false,
            loaded_profile: String::new(),
            loaded_head_size: 1.0,
            loaded_taps: 0,
        };
        c.load_profile_with_head(profile_name, 1.0);
        c
    }

    pub(crate) fn load_profile_with_head(&mut self, profile_name: &str, head_size: f32) {
        let hs = head_size.clamp(0.82, 1.20);
        if self.loaded_profile == profile_name
            && !self.loaded_profile.is_empty()
            && (self.loaded_head_size - hs).abs() < 0.015
        {
            return;
        }
        let bank = resolve_hrir_bank(profile_name, hs);
        self.loaded_head_size = hs;
        self.load_from_bank(&bank, profile_name);
    }

    fn load_from_bank(&mut self, bank: &HrirBank, label: &str) {
        // Strip common leading silence across all 7 channels (0 baked-in latency, 100% exact ITD!)
        let mut max_pk = 0.0f32;
        for ch in 0..7 {
            for &v in bank.ch_l[ch].iter().take(256) { max_pk = max_pk.max(v.abs()); }
            for &v in bank.ch_r[ch].iter().take(256) { max_pk = max_pk.max(v.abs()); }
        }
        let thresh = max_pk * 0.025;
        let mut lead = 128usize;
        for ch in 0..7 {
            for (i, &v) in bank.ch_l[ch].iter().take(128).enumerate() {
                if v.abs() >= thresh { lead = lead.min(i); break; }
            }
            for (i, &v) in bank.ch_r[ch].iter().take(128).enumerate() {
                if v.abs() >= thresh { lead = lead.min(i); break; }
            }
        }
        let lead_trim = lead.saturating_sub(2);

        let head_len = HEAD_PARTS * VIDEO_BLOCK_SIZE; // 2048
        let total_max = head_len + TAIL_PARTS * TAIL_BLK; // 5120 (106.67 ms!)
        let raw_len = bank.ch_l[0].len().saturating_sub(lead_trim).min(total_max);
        let eff_len = raw_len.max(512);
        let mut ir_l = vec![vec![0.0f32; total_max]; 7];
        let mut ir_r = vec![vec![0.0f32; total_max]; 7];

        let fade_len = 128usize.min(eff_len / 4);
        for ch in 0..7 {
            let src_l = &bank.ch_l[ch];
            let src_r = &bank.ch_r[ch];
            for i in 0..eff_len {
                let si = i + lead_trim;
                let win = if i >= eff_len - fade_len {
                    let u = (i - (eff_len - fade_len)) as f32 / (fade_len as f32);
                    0.5 * (1.0 + (PI * u).cos())
                } else {
                    1.0
                };
                if si < src_l.len() { ir_l[ch][i] = src_l[si] * win; }
                if si < src_r.len() { ir_r[ch][i] = src_r[si] * win; }
            }
        }

        // Unity-gain normalize on FL + 0.5*FR + 0.5*FC across the full impulse response
        let mut e_sq = 0.0f32;
        for i in 0..eff_len {
            let v = ir_l[0][i] + 0.5 * ir_l[1][i] + 0.5 * ir_l[2][i];
            e_sq += v * v;
        }
        let norm_g = 0.96 / (e_sq.sqrt() + 1e-6);

        // Precompute Head partitions (0..2047 in 8 x 256-sample blocks)
        let mut seg_h = [0.0f32; HEAD_FFT];
        for p in 0..HEAD_PARTS {
            let off = p * VIDEO_BLOCK_SIZE;
            for ch in 0..7 {
                seg_h.fill(0.0);
                for i in 0..VIDEO_BLOCK_SIZE { seg_h[i] = ir_l[ch][off + i] * norm_g; }
                let _ = self.r2c_h.process(&mut seg_h, &mut self.h_head_l[p][ch]);

                seg_h.fill(0.0);
                for i in 0..VIDEO_BLOCK_SIZE { seg_h[i] = ir_r[ch][off + i] * norm_g; }
                let _ = self.r2c_h.process(&mut seg_h, &mut self.h_head_r[p][ch]);
            }
        }

        // Precompute Tail partitions (2048..5119 in 3 x 1024-sample blocks)
        let mut tail_energy = 0.0f32;
        let mut seg_t = vec![0.0f32; TAIL_FFT];
        for p in 0..TAIL_PARTS {
            let off = head_len + p * TAIL_BLK;
            for ch in 0..7 {
                seg_t.fill(0.0);
                for i in 0..TAIL_BLK {
                    let v = ir_l[ch][off + i] * norm_g;
                    tail_energy += v * v;
                    seg_t[i] = v;
                }
                let _ = self.r2c_t.process(&mut seg_t, &mut self.h_tail_l[p][ch]);

                seg_t.fill(0.0);
                for i in 0..TAIL_BLK {
                    let v = ir_r[ch][off + i] * norm_g;
                    tail_energy += v * v;
                    seg_t[i] = v;
                }
                let _ = self.r2c_t.process(&mut seg_t, &mut self.h_tail_r[p][ch]);
            }
        }
        self.has_tail = tail_energy > 1e-7;
        self.loaded_taps = eff_len;
        self.reset_state();
        self.loaded_profile = label.to_string();
    }

    fn reset_state(&mut self) {
        for p in 0..HEAD_PARTS {
            self.fdl_h[p] = [[Complex32::new(0.0, 0.0); HEAD_BINS]; 7];
        }
        for p in 0..TAIL_PARTS {
            for ch in 0..7 {
                self.fdl_t[p][ch].fill(Complex32::new(0.0, 0.0));
            }
        }
        self.prev_h = [[0.0; VIDEO_BLOCK_SIZE]; 7];
        self.cur_sb = [[0.0; TAIL_BLK]; 7];
        self.work_sb = [[0.0; TAIL_BLK]; 7];
        self.prev_work_sb = [[0.0; TAIL_BLK]; 7];
        self.active_tail_l.fill(0.0);
        self.active_tail_r.fill(0.0);
        self.next_tail_l.fill(0.0);
        self.next_tail_r.fill(0.0);
        self.ptr_h = 0;
        self.ptr_t = 0;
        self.phase = 0;
    }

    /// Process 1 block of `256` samples (`5.33 ms`) across all 7 HeSuVi channels:
    /// - Head (`0..42.67 ms`, 8 partitions) always runs at 0-ms extra delay.
    /// - Tail (`42.67..106.67 ms`, 3 x 1024 partitions) runs STAGGERED across `phase = 0,1,2,3`
    ///   so per-block CPU stays completely flat with ZERO periodic jitter spikes!
    /// - `tail_gain` smoothly scales the full cinema room reflection body (`0.0..1.15`)!
    pub(crate) fn process_block(
        &mut self,
        x7: &[[f32; VIDEO_BLOCK_SIZE]; 7],
        tail_gain: f32,
        out_l: &mut [f32; VIDEO_BLOCK_SIZE],
        out_r: &mut [f32; VIDEO_BLOCK_SIZE],
    ) {
        // 1. Head Convolution (0..2047 taps = 0..42.67 ms)
        for ch in 0..7 {
            self.td_h[..VIDEO_BLOCK_SIZE].copy_from_slice(&self.prev_h[ch]);
            self.td_h[VIDEO_BLOCK_SIZE..].copy_from_slice(&x7[ch]);
            self.prev_h[ch].copy_from_slice(&x7[ch]);
            let _ = self.r2c_h.process(&mut self.td_h, &mut self.fdl_h[self.ptr_h][ch]);
        }

        // Partition 0..2 = early direct+pinna (always 1.0); partitions 2..8 = 10.7..42.7 ms early reflections (scaled subtly!)
        let early_g = 0.45 + 0.55 * tail_gain.clamp(0.0, 1.2);
        self.yl_h.fill(Complex32::new(0.0, 0.0));
        self.yr_h.fill(Complex32::new(0.0, 0.0));
        for p in 0..HEAD_PARTS {
            let fi = (self.ptr_h + HEAD_PARTS - p) % HEAD_PARTS;
            let pg = if p < 2 { 1.0 } else { early_g };
            for ch in 0..7 {
                let xc = &self.fdl_h[fi][ch];
                let hlc = &self.h_head_l[p][ch];
                let hrc = &self.h_head_r[p][ch];
                if (pg - 1.0).abs() < 1e-4 {
                    for k in 0..HEAD_BINS {
                        let xv = xc[k];
                        self.yl_h[k] += xv * hlc[k];
                        self.yr_h[k] += xv * hrc[k];
                    }
                } else {
                    for k in 0..HEAD_BINS {
                        let xv = xc[k] * pg;
                        self.yl_h[k] += xv * hlc[k];
                        self.yr_h[k] += xv * hrc[k];
                    }
                }
            }
        }
        self.ptr_h = (self.ptr_h + 1) % HEAD_PARTS;

        self.yl_h[0].im = 0.0;
        self.yl_h[HEAD_BINS - 1].im = 0.0;
        self.yr_h[0].im = 0.0;
        self.yr_h[HEAD_BINS - 1].im = 0.0;
        let _ = self.c2r_h.process(&mut self.yl_h, &mut self.ol_h);
        let _ = self.c2r_h.process(&mut self.yr_h, &mut self.or_h);

        let inv_h = 1.0 / (HEAD_FFT as f32);
        let off = self.phase * VIDEO_BLOCK_SIZE;

        // 2. Append current 256 samples into current 1024-sample super-block
        if self.has_tail {
            for ch in 0..7 {
                self.cur_sb[ch][off..off + VIDEO_BLOCK_SIZE].copy_from_slice(&x7[ch]);
            }

            // 3. Staggered Tail Work (1/4 of work per 5.33 ms block -> ZERO CPU spikes!)
            match self.phase {
                0 => {
                    // Forward 2048-pt FFT of channels 0..4 from completed work_sb
                    for ch in 0..4 {
                        self.td_t[..TAIL_BLK].copy_from_slice(&self.prev_work_sb[ch]);
                        self.td_t[TAIL_BLK..].copy_from_slice(&self.work_sb[ch]);
                        let _ = self.r2c_t.process(&mut self.td_t, &mut self.fdl_t[self.ptr_t][ch]);
                    }
                }
                1 => {
                    // Forward 2048-pt FFT of channels 4..7 from completed work_sb
                    for ch in 4..7 {
                        self.td_t[..TAIL_BLK].copy_from_slice(&self.prev_work_sb[ch]);
                        self.td_t[TAIL_BLK..].copy_from_slice(&self.work_sb[ch]);
                        let _ = self.r2c_t.process(&mut self.td_t, &mut self.fdl_t[self.ptr_t][ch]);
                    }
                }
                2 => {
                    // Complex MAC accumulate across 3 tail partitions x 7 channels
                    self.yl_t.fill(Complex32::new(0.0, 0.0));
                    self.yr_t.fill(Complex32::new(0.0, 0.0));
                    for p in 0..TAIL_PARTS {
                        let fi = (self.ptr_t + TAIL_PARTS - p) % TAIL_PARTS;
                        for ch in 0..7 {
                            let xc = &self.fdl_t[fi][ch];
                            let hlc = &self.h_tail_l[p][ch];
                            let hrc = &self.h_tail_r[p][ch];
                            for k in 0..TAIL_BINS {
                                let xv = xc[k];
                                self.yl_t[k] += xv * hlc[k];
                                self.yr_t[k] += xv * hrc[k];
                            }
                        }
                    }
                    self.ptr_t = (self.ptr_t + 1) % TAIL_PARTS;
                }
                _ => {
                    // Inverse 2048-pt FFT L & R -> prepare next_tail for next super-block!
                    self.yl_t[0].im = 0.0;
                    self.yl_t[TAIL_BINS - 1].im = 0.0;
                    self.yr_t[0].im = 0.0;
                    self.yr_t[TAIL_BINS - 1].im = 0.0;
                    let _ = self.c2r_t.process(&mut self.yl_t, &mut self.ol_t);
                    let _ = self.c2r_t.process(&mut self.yr_t, &mut self.or_t);
                    let inv_t = 1.0 / (TAIL_FFT as f32);
                    for i in 0..TAIL_BLK {
                        self.next_tail_l[i] = self.ol_t[TAIL_BLK + i] * inv_t;
                        self.next_tail_r[i] = self.or_t[TAIL_BLK + i] * inv_t;
                    }
                }
            }

            // Combine sample-exact Head + Tail!
            let tg = tail_gain.clamp(0.0, 1.25);
            for i in 0..VIDEO_BLOCK_SIZE {
                out_l[i] = self.ol_h[VIDEO_BLOCK_SIZE + i] * inv_h + self.active_tail_l[off + i] * tg;
                out_r[i] = self.or_h[VIDEO_BLOCK_SIZE + i] * inv_h + self.active_tail_r[off + i] * tg;
            }

            // Advance phase; at end of super-block (phase 3 -> 0), commit buffers!
            self.phase = (self.phase + 1) & 3;
            if self.phase == 0 {
                self.prev_work_sb = self.work_sb;
                self.work_sb = self.cur_sb;
                self.active_tail_l = self.next_tail_l;
                self.active_tail_r = self.next_tail_r;
            }
        } else {
            for i in 0..VIDEO_BLOCK_SIZE {
                out_l[i] = self.ol_h[VIDEO_BLOCK_SIZE + i] * inv_h;
                out_r[i] = self.or_h[VIDEO_BLOCK_SIZE + i] * inv_h;
            }
            self.phase = (self.phase + 1) & 3;
        }
    }
}

// ==============================================================================
// 5. DIALOGUE-DUCKED 4-TAP HADAMARD VELVET CINEMA FDN + BIQUADS + SUB-HARMONIC
// ==============================================================================
#[derive(Clone, Copy)]
struct Biquad {
    b0: f32, b1: f32, b2: f32, a1: f32, a2: f32,
    z1_l: f32, z2_l: f32, z1_r: f32, z2_r: f32,
}

impl Biquad {
    fn peaking(f0: f32, q: f32, gain_db: f32) -> Self {
        let sr = SAMPLE_RATE as f64;
        let a = 10.0f64.powf(gain_db as f64 / 40.0);
        let w0 = 2.0 * std::f64::consts::PI * (f0 as f64) / sr;
        let alpha = w0.sin() / (2.0 * (q as f64).max(0.1));
        let cw = w0.cos();
        let a0 = 1.0 + alpha / a;
        Self {
            b0: ((1.0 + alpha * a) / a0) as f32,
            b1: ((-2.0 * cw) / a0) as f32,
            b2: ((1.0 - alpha * a) / a0) as f32,
            a1: ((-2.0 * cw) / a0) as f32,
            a2: ((1.0 - alpha / a) / a0) as f32,
            z1_l: 0.0, z2_l: 0.0, z1_r: 0.0, z2_r: 0.0,
        }
    }

    fn high_shelf(f0: f32, gain_db: f32) -> Self {
        let sr = SAMPLE_RATE as f64;
        let a = 10.0f64.powf(gain_db as f64 / 40.0);
        let w0 = 2.0 * std::f64::consts::PI * (f0 as f64) / sr;
        let cw = w0.cos();
        let sw = w0.sin();
        let alpha = sw / 2.0 * 1.41421356;
        let tsa = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cw + tsa;
        Self {
            b0: ((a * ((a + 1.0) + (a - 1.0) * cw + tsa)) / a0) as f32,
            b1: ((-2.0 * a * ((a - 1.0) + (a + 1.0) * cw)) / a0) as f32,
            b2: ((a * ((a + 1.0) + (a - 1.0) * cw - tsa)) / a0) as f32,
            a1: ((2.0 * ((a - 1.0) - (a + 1.0) * cw)) / a0) as f32,
            a2: (((a + 1.0) - (a - 1.0) * cw - tsa) / a0) as f32,
            z1_l: 0.0, z2_l: 0.0, z1_r: 0.0, z2_r: 0.0,
        }
    }

    /// 2nd-order Linkwitz-Riley (Q=0.50 -> exact phase-coherent crossover!) Low-Pass filter
    fn lowpass_lr2(f0: f32) -> Self {
        let sr = SAMPLE_RATE as f64;
        let w0 = 2.0 * std::f64::consts::PI * (f0 as f64) / sr;
        let cw = w0.cos();
        let sw = w0.sin();
        let alpha = sw / (2.0 * 0.5); // Q = 0.5 for LR2
        let a0 = 1.0 + alpha;
        Self {
            b0: (((1.0 - cw) * 0.5) / a0) as f32,
            b1: ((1.0 - cw) / a0) as f32,
            b2: (((1.0 - cw) * 0.5) / a0) as f32,
            a1: ((-2.0 * cw) / a0) as f32,
            a2: ((1.0 - alpha) / a0) as f32,
            z1_l: 0.0, z2_l: 0.0, z1_r: 0.0, z2_r: 0.0,
        }
    }

    /// Standard non-inverted 2nd-order Butterworth High-Pass filter (positive polarity at passband!)
    fn highpass_pos(f0: f32) -> Self {
        let sr = SAMPLE_RATE as f64;
        let w0 = 2.0 * std::f64::consts::PI * (f0 as f64) / sr;
        let cw = w0.cos();
        let sw = w0.sin();
        let alpha = sw / (2.0 * 0.70710678);
        let a0 = 1.0 + alpha;
        Self {
            b0: (((1.0 + cw) * 0.5) / a0) as f32,
            b1: (-(1.0 + cw) / a0) as f32,
            b2: (((1.0 + cw) * 0.5) / a0) as f32,
            a1: ((-2.0 * cw) / a0) as f32,
            a2: ((1.0 - alpha) / a0) as f32,
            z1_l: 0.0, z2_l: 0.0, z1_r: 0.0, z2_r: 0.0,
        }
    }

    /// 2nd-order Linkwitz-Riley (Q=0.50, inverted polarity so LP + HP = exact flat all-pass!) High-Pass filter
    fn highpass_lr2(f0: f32) -> Self {
        let sr = SAMPLE_RATE as f64;
        let w0 = 2.0 * std::f64::consts::PI * (f0 as f64) / sr;
        let cw = w0.cos();
        let sw = w0.sin();
        let alpha = sw / (2.0 * 0.5);
        let a0 = 1.0 + alpha;
        Self {
            b0: (-((1.0 + cw) * 0.5) / a0) as f32,
            b1: ((1.0 + cw) / a0) as f32,
            b2: (-((1.0 + cw) * 0.5) / a0) as f32,
            a1: ((-2.0 * cw) / a0) as f32,
            a2: ((1.0 - alpha) / a0) as f32,
            z1_l: 0.0, z2_l: 0.0, z1_r: 0.0, z2_r: 0.0,
        }
    }

    #[inline(always)]
    fn tick(&mut self, l: f32, r: f32) -> (f32, f32) {
        let yl = self.b0 * l + self.z1_l;
        self.z1_l = self.b1 * l - self.a1 * yl + self.z2_l;
        self.z2_l = self.b2 * l - self.a2 * yl;
        let yr = self.b0 * r + self.z1_r;
        self.z1_r = self.b1 * r - self.a1 * yr + self.z2_r;
        self.z2_r = self.b2 * r - self.a2 * yr;
        (yl, yr)
    }
}

/// 4-Channel Prime-Length Hadamard Velvet Cinema FDN (Zero metallic ringing, lush 360° fill!)
struct CinemaVelvetFdn {
    d0: Vec<f32>, d1: Vec<f32>, d2: Vec<f32>, d3: Vec<f32>,
    p0: usize, p1: usize, p2: usize, p3: usize,
    lp: [f32; 4],
}

impl CinemaVelvetFdn {
    fn new() -> Self {
        Self {
            // Mutually prime cinema reflection delays (~13.1, 17.5, 22.9, 28.7 ms @ 48 kHz)
            d0: vec![0.0; 631],
            d1: vec![0.0; 839],
            d2: vec![0.0; 1097],
            d3: vec![0.0; 1373],
            p0: 0, p1: 0, p2: 0, p3: 0,
            lp: [0.0; 4],
        }
    }

    #[inline(always)]
    fn tick(&mut self, in_l: f32, in_r: f32, decay: f32) -> (f32, f32) {
        let r0 = self.d0[self.p0];
        let r1 = self.d1[self.p1];
        let r2 = self.d2[self.p2];
        let r3 = self.d3[self.p3];

        // Warm 4.2 kHz cinema air-absorption damping per line
        let damp = 0.34f32;
        self.lp[0] += damp * (r0 - self.lp[0]);
        self.lp[1] += damp * (r1 - self.lp[1]);
        self.lp[2] += damp * (r2 - self.lp[2]);
        self.lp[3] += damp * (r3 - self.lp[3]);
        let (x0, x1, x2, x3) = (self.lp[0], self.lp[1], self.lp[2], self.lp[3]);

        // Unitary 4x4 Hadamard matrix (0.5 * H4 -> guaranteed energy-preserving!)
        let h0 = 0.5 * (x0 + x1 + x2 + x3);
        let h1 = 0.5 * (x0 - x1 + x2 - x3);
        let h2 = 0.5 * (x0 + x1 - x2 - x3);
        let h3 = 0.5 * (x0 - x1 - x2 + x3);

        let g = decay.clamp(0.18, 0.72);
        self.d0[self.p0] = in_l * 0.52 + h0 * g;
        self.d1[self.p1] = in_r * 0.52 + h1 * g;
        self.d2[self.p2] = (in_l - in_r) * 0.38 + h2 * g;
        self.d3[self.p3] = (in_l + in_r) * 0.32 + h3 * g;

        self.p0 += 1; if self.p0 >= self.d0.len() { self.p0 = 0; }
        self.p1 += 1; if self.p1 >= self.d1.len() { self.p1 = 0; }
        self.p2 += 1; if self.p2 >= self.d2.len() { self.p2 = 0; }
        self.p3 += 1; if self.p3 >= self.d3.len() { self.p3 = 0; }

        // Decorrelated wide stereo cinema output
        let out_l = 0.58 * (r0 + r2) - 0.24 * r1;
        let out_r = 0.58 * (r1 + r3) - 0.24 * r0;
        (out_l, out_r)
    }
}

#[derive(Clone, Copy, Default)]
struct Svf {
    ic1: f32,
    ic2: f32,
}

impl Svf {
    #[inline(always)]
    fn process(&mut self, x: f32, cutoff_hz: f32, q: f32) -> (f32, f32, f32) {
        let g = (PI * cutoff_hz.clamp(35.0, 16000.0) / SAMPLE_RATE as f32).tan();
        let k = 1.0 / q.max(0.35);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = x - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        (v2, v1, x - k * v1 - v2)
    }
}

struct FastRng(u64);
impl FastRng {
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline(always)]
    fn next_bipolar(&mut self) -> f32 {
        (((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
    #[inline(always)]
    fn next_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

// ==============================================================================
// 6. FULL GPU + AI CINEMA STUDIO DSP ENGINE (7.1.2 HeSuVi + ARCANE + FDN + SUB)
// ==============================================================================
pub struct VideoModeDsp {
    separator: Box<VideoArcaneSeparator>,
    stemgen: Option<Box<StemgenRtEngine>>,
    scnet: Option<Box<ScnetLiveEngine>>,
    hesuvi: Box<FullHesuvi7ChConvolver>,
    fdn: CinemaVelvetFdn,
    discrete_sur_hold: u32,

    // Overhead .2 Atmos Pinna Filters (8.2 kHz notch + 11.8 kHz overhead shelf + short decorr)
    ht_notch: Biquad,
    ht_shelf: Biquad,
    ht_delay_l: [f32; 32],
    ht_delay_r: [f32; 32],
    ht_ptr: usize,

    // v3.0 Dynamic AutoEQ (342+ Catalog + squig.link Import!) + Dialogue Clarity + Personal Pinna Notch
    autoeq_chain: AutoEqBiquadChain,
    smooth_stem_gains: [f32; 4],
    smooth_reverb_sends: [f32; 4],
    wet_mix: f32,
    wet_rms_ema: f32,
    dry_rms_ema: f32,
    ab_match_gain: f32,
    head_yaw_deg: f32,
    head_pitch_deg: f32,
    dlg_eq: Biquad,
    pinna_eq: Biquad,
    pinna_presence_eq: Biquad,
    last_pinna_hz: f32,
    last_pinna_depth: f32,
    // #7: True Phase-Coherent 65 Hz / 160 Hz Directional Upper-Bass Crossover
    // + Mastering-Grade < 65 Hz Elliptical Mono-Maker (0% stereo mud below 65 Hz, full L/R rumble 65-160 Hz!)
    sub_lp65: Biquad,
    ub_hp65: Biquad,
    ub_lp160: Biquad,
    mono_maker_lp: Biquad,
    mono_maker_hp: Biquad,
    lfe_lp1_l: f32,
    lfe_lp2_l: f32,
    lfe_lp1_r: f32,
    lfe_lp2_r: f32,
    sub_harm_dc: f32,
    sub_harm_lp: f32,
    ap_bl: f32,
    ap_br: f32,
    micro_env: f32,
    pub night_lift_db: f32,

    // Optional subtle environmental ambience synth (0 CPU when env_mix <= 0.01!)
    rng_l: FastRng,
    rng_r: FastRng,
    pink_l: [f32; 3],
    pink_r: [f32; 3],
    svf_rain_l: Svf, svf_rain_r: Svf,
    svf_ocean_l: Svf, svf_ocean_r: Svf,
    svf_wind_l: Svf, svf_wind_r: Svf,
    svf_fire_l: Svf, svf_fire_r: Svf,
    svf_city_l: Svf, svf_city_r: Svf,
    drop_env: f32, drop_phase: f32, drop_freq: f32, drop_pan: f32,
    crackle_env: f32, crackle_pan: f32,

    last_flash_seq: u32,
    flash_env: f32,
    flash_phase: f32,
    flash_freq: f32,

    time_s: f64,
    smooth_w: [f32; 7],
    smooth_g: [f32; 8],
    smooth_pan: f32,
    smooth_depth: f32,
    smooth_elev: f32,
    smooth_obj_vocal_pan: f32,
    smooth_obj_intimacy: f32,
    smooth_obj_sfx: [f32; 7],
    smooth_obj_ht: [f32; 2],
    smooth_obj_imp: [f32; 2],
    smooth_obj_amb_spread: f32,
    // v3.1 Audio-Visual Cross-Correlation stem envelope & transient detectors
    av_voc_fast: f32,
    av_voc_slow: f32,
    av_bd_fast: f32,
    av_bd_slow: f32,
    av_last_voc_burst: f32,
    av_last_transient: bool,
    av_last_transient_str: f32,
    audio_rms_ema: f32,
    silence_timer_s: f32,
    gate_gain: f32,
    lim_gain: f32,

    pub radar: [f32; 8],
    pub stem_levels: [f32; 4],
    pub dialogue_duck_pct: f32,
    pub active_room_tail_pct: f32,
    pub peak_l: f32,
    pub peak_r: f32,
}

impl VideoModeDsp {
    pub fn new(initial_profile: &str) -> Self {
        Self {
            separator: Box::new(VideoArcaneSeparator::new()),
            stemgen: None,
            scnet: None,
            hesuvi: Box::new(FullHesuvi7ChConvolver::new(initial_profile)),
            fdn: CinemaVelvetFdn::new(),
            discrete_sur_hold: 0,
            ht_notch: Biquad::peaking(8200.0, 2.2, -5.2),
            ht_shelf: Biquad::high_shelf(11_800.0, 3.0),
            ht_delay_l: [0.0; 32],
            ht_delay_r: [0.0; 32],
            ht_ptr: 0,
            autoeq_chain: AutoEqBiquadChain::new(),
            smooth_stem_gains: [1.0; 4],
            smooth_reverb_sends: [0.15, 0.0, 0.20, 1.0],
            wet_mix: 1.0,
            wet_rms_ema: 0.05,
            dry_rms_ema: 0.05,
            ab_match_gain: 1.0,
            head_yaw_deg: 0.0,
            head_pitch_deg: 0.0,
            dlg_eq: Biquad::peaking(2650.0, 1.0, 2.5),
            pinna_eq: Biquad::peaking(8200.0, 2.4, -1.4),
            pinna_presence_eq: Biquad::peaking(3600.0, 1.5, 0.9),
            last_pinna_hz: 8200.0,
            last_pinna_depth: 0.40,
            sub_lp65: Biquad::lowpass_lr2(65.0),
            ub_hp65: Biquad::highpass_pos(65.0),
            ub_lp160: Biquad::lowpass_lr2(160.0),
            mono_maker_lp: Biquad::lowpass_lr2(65.0),
            mono_maker_hp: Biquad::highpass_lr2(65.0),
            lfe_lp1_l: 0.0,
            lfe_lp2_l: 0.0,
            lfe_lp1_r: 0.0,
            lfe_lp2_r: 0.0,
            sub_harm_dc: 0.0,
            sub_harm_lp: 0.0,
            ap_bl: 0.0,
            ap_br: 0.0,
            micro_env: 0.05,
            night_lift_db: 0.0,
            rng_l: FastRng(0xA5A5_1234_9E37_79B9),
            rng_r: FastRng(0x5A5A_FEDC_6C62_272E),
            pink_l: [0.0; 3],
            pink_r: [0.0; 3],
            svf_rain_l: Svf::default(), svf_rain_r: Svf::default(),
            svf_ocean_l: Svf::default(), svf_ocean_r: Svf::default(),
            svf_wind_l: Svf::default(), svf_wind_r: Svf::default(),
            svf_fire_l: Svf::default(), svf_fire_r: Svf::default(),
            svf_city_l: Svf::default(), svf_city_r: Svf::default(),
            drop_env: 0.0, drop_phase: 0.0, drop_freq: 3200.0, drop_pan: 0.5,
            crackle_env: 0.0, crackle_pan: 0.5,
            last_flash_seq: 0,
            flash_env: 0.0,
            flash_phase: 0.0,
            flash_freq: 56.0,
            time_s: 0.0,
            smooth_w: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            smooth_g: SCENE_SURROUND_PROFILES[0],
            smooth_pan: 0.0,
            smooth_depth: 0.0,
            smooth_elev: 0.0,
            smooth_obj_vocal_pan: 0.0,
            smooth_obj_intimacy: 0.5,
            smooth_obj_sfx: [1.0; 7],
            smooth_obj_ht: [0.0; 2],
            smooth_obj_imp: [0.0; 2],
            smooth_obj_amb_spread: 1.0,
            av_voc_fast: 0.0,
            av_voc_slow: 0.0,
            av_bd_fast: 0.0,
            av_bd_slow: 0.0,
            av_last_voc_burst: 0.0,
            av_last_transient: false,
            av_last_transient_str: 0.0,
            audio_rms_ema: 0.0,
            silence_timer_s: 0.0,
            gate_gain: 0.0,
            lim_gain: 1.0,
            radar: [0.0; 8],
            stem_levels: [0.0; 4],
            dialogue_duck_pct: 0.0,
            active_room_tail_pct: 0.88,
            peak_l: 0.0,
            peak_r: 0.0,
        }
    }

    pub fn loaded_hrir_taps(&self) -> usize {
        self.hesuvi.loaded_taps
    }

    pub fn sync_hesuvi_profile(&mut self, profile_name: &str, head_size: f32) {
        self.hesuvi.load_profile_with_head(profile_name, head_size);
    }

    pub fn set_autoeq_profile(&mut self, prof: &AutoEqProfile) {
        let sig = format!("{}:{}:{:.2}", prof.name, prof.filters.len(), prof.preamp_db);
        if sig != self.autoeq_chain.loaded_signature {
            self.autoeq_chain.load_profile(prof);
        }
    }

    #[inline]
    pub fn set_head_pose(&mut self, yaw_deg: f32, pitch_deg: f32) {
        self.head_yaw_deg = yaw_deg;
        self.head_pitch_deg = pitch_deg;
    }

    pub fn is_sleeping(&self) -> bool {
        self.stemgen.as_ref().is_some_and(|s| s.is_sleeping())
            || self.scnet.as_ref().is_some_and(|s| s.is_sleeping())
    }

    pub fn ab_match_db(&self) -> f32 {
        20.0 * self.ab_match_gain.max(1e-4).log10()
    }

    /// Lock-free publish of separated Vocal & Bass/Drum envelopes + transient onsets to Vision thread!
    #[inline]
    pub fn publish_av_cue(&self, bridge: &SharedAudioVisionBridge) {
        bridge.publish_block(
            self.av_voc_fast,
            self.av_last_voc_burst,
            self.av_bd_fast,
            self.av_last_transient,
            self.av_last_transient_str,
        );
    }

    fn sync_ear_cal(&mut self, pinna_hz: f32, pinna_depth: f32) {
        if (pinna_hz - self.last_pinna_hz).abs() >= 20.0
            || (pinna_depth - self.last_pinna_depth).abs() >= 0.015
        {
            let hz = pinna_hz.clamp(6500.0, 10500.0);
            let dp = pinna_depth.clamp(0.0, 1.0);
            self.pinna_eq = Biquad::peaking(hz, 2.4, -3.5 * dp);
            self.pinna_presence_eq = Biquad::peaking((hz * 0.44).clamp(2400.0, 4400.0), 1.5, 2.2 * dp);
            self.last_pinna_hz = hz;
            self.last_pinna_depth = dp;
        }
    }

    /// Process `VIDEO_BLOCK_SIZE` (256 = 5.33 ms) interleaved samples through:
    /// Causal Arcane 4-Stem AI + Live 4-Stem 3D Mixer (#2A/2B) + Directional Upper-Bass (#7) ->
    /// 3D GPU Flow Router -> Full 107 ms HeSuVi 7.1.2 Convolver -> Personal Pinna & L/R Balance (#5) -> Limiter!
    pub fn process_interleaved(
        &mut self,
        input: &[f32],
        n_ch: usize,
        out_stereo: &mut [f32; VIDEO_BLOCK_SIZE * 2],
        spatial: &SpatialParams,
        vparams: &VideoModeParams,
        vis: &VisualFrameState,
    ) {
        self.sync_hesuvi_profile(&vparams.hesuvi_profile, spatial.head_size);
        self.sync_ear_cal(spatial.ear_cal.pinna_notch_hz, spatial.ear_cal.pinna_depth);

        let (target_w, target_g) = if let Some(ov) = vparams.override_env {
            let mut w = [0.0f32; 7];
            let idx = ov.min(6);
            w[idx] = 1.0;
            (w, SCENE_SURROUND_PROFILES[idx])
        } else {
            (vis.env_weights, vis.surround_gains)
        };

        if vis.flash_seq != self.last_flash_seq {
            self.last_flash_seq = vis.flash_seq;
            if vparams.flash_impact > 0.02 && self.audio_rms_ema > 0.0025 {
                self.flash_env = (vis.flash_strength * vparams.flash_impact).min(1.0);
                self.flash_freq = if target_w[1] > 0.35 { 46.0 } else { 58.0 };
                self.flash_phase = 0.0;
            }
        }

        // Click-free smooth ramps for 5D Wet/Dry & Stem Mixer faders (~18 ms @ 5.33 ms/block!)
        let target_eff_g = spatial.stem_mixer.effective_gains();
        for s in 0..4 {
            self.smooth_stem_gains[s] += (target_eff_g[s] - self.smooth_stem_gains[s]) * 0.30;
            let trv = spatial.stem_mixer.reverb_sends[s].clamp(0.0, 2.0);
            self.smooth_reverb_sends[s] += (trv - self.smooth_reverb_sends[s]) * 0.25;
        }
        let target_wet = if spatial.enabled { 1.0f32 } else { 0.0f32 };
        let prev_wet = self.wet_mix;
        self.wet_mix += (target_wet - self.wet_mix) * 0.32;
        if (target_wet - self.wet_mix).abs() < 0.005 {
            self.wet_mix = target_wet;
        }

        if !spatial.enabled && prev_wet < 1e-4 && self.wet_mix < 1e-4 {
            let ab_g = if spatial.volume_matched_ab { self.ab_match_gain } else { 1.0 };
            for i in 0..VIDEO_BLOCK_SIZE {
                let b = i * n_ch;
                let l = (input[b] * ab_g).clamp(-0.98, 0.98);
                let r = (if n_ch > 1 { input[b + 1] } else { input[b] } * ab_g).clamp(-0.98, 0.98);
                out_stereo[i * 2] = l;
                out_stereo[i * 2 + 1] = r;
            }
            return;
        }

        // Smooth 3D Visual AI controls (click-free per 5.33 ms block!)
        for k in 0..7 {
            self.smooth_w[k] += (target_w[k] - self.smooth_w[k]) * 0.14;
        }
        for c in 0..8 {
            self.smooth_g[c] += (target_g[c] - self.smooth_g[c]) * 0.14;
        }
        let target_pan = vis.predicted_pan * vparams.motion_pan;
        let target_depth = vis.flow_depth * vparams.motion_pan;
        let target_elev = vis.flow_top_elev * vparams.motion_pan;
        self.smooth_pan += (target_pan - self.smooth_pan) * 0.18;
        self.smooth_depth += (target_depth - self.smooth_depth) * 0.16;
        self.smooth_elev += (target_elev - self.smooth_elev) * 0.16;

        // Smooth Real-Time Object Audio Distribution (click-free per 5.33 ms block!)
        let obj_str = if vparams.smart_object_audio {
            vparams.object_strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let op = &vis.object_plan;
        self.smooth_obj_vocal_pan += (op.vocal_pan - self.smooth_obj_vocal_pan) * 0.18;
        self.smooth_obj_intimacy += (op.vocal_intimacy - self.smooth_obj_intimacy) * 0.14;
        for c in 0..7 {
            self.smooth_obj_sfx[c] += (op.sfx_7ch[c] - self.smooth_obj_sfx[c]) * 0.22;
        }
        for s in 0..2 {
            self.smooth_obj_ht[s] += (op.height_lr[s] - self.smooth_obj_ht[s]) * 0.22;
            self.smooth_obj_imp[s] += (op.impact_lr[s] - self.smooth_obj_imp[s]) * 0.34;
        }
        self.smooth_obj_amb_spread += (op.ambient_spread - self.smooth_obj_amb_spread) * 0.14;

        let mut obj_sfx = [1.0f32; 7];
        for c in 0..7 {
            obj_sfx[c] = (1.0 + (self.smooth_obj_sfx[c] - 1.0) * obj_str).clamp(0.55, 1.55);
        }
        let obj_voc_pan = if vparams.speaker_vocal_tracking {
            (self.smooth_obj_vocal_pan * obj_str).clamp(-0.85, 0.85)
        } else {
            0.0
        };
        let obj_ht_l = 1.0 + obj_str * self.smooth_obj_ht[0] * 0.65;
        let obj_ht_r = 1.0 + obj_str * self.smooth_obj_ht[1] * 0.65;
        let obj_imp_l = 1.0 + obj_str * self.smooth_obj_imp[0] * 0.50;
        let obj_imp_r = 1.0 + obj_str * self.smooth_obj_imp[1] * 0.50;

        // Scene-adaptive room-body & overhead scaling
        let mut scene_room = 0.0f32;
        let mut scene_ht = 0.0f32;
        for s in 0..7 {
            scene_room += self.smooth_w[s] * SCENE_ROOM_SCALE[s];
            scene_ht += self.smooth_w[s] * SCENE_HEIGHT_DRIVE[s];
        }

        let sur_str = vparams.surround_strength.clamp(0.0, 1.25);
        let pan_l = (1.0 - 0.26 * self.smooth_pan).clamp(0.62, 1.38);
        let pan_r = (1.0 + 0.26 * self.smooth_pan).clamp(0.62, 1.38);
        // 3D Depth Divergence steering: +approaching boosts Fronts+LFE, -receding wraps toward Sides+Rears!
        let depth_front = (1.0 + 0.22 * self.smooth_depth).clamp(0.76, 1.24);
        let depth_rear = (1.0 - 0.24 * self.smooth_depth).clamp(0.74, 1.28);

        // #2A + #2B: Live 4-Stem Mixer + Stem-Aware Auto-Dialogue Ducking + Cinema Night Mode!
        let sm = &spatial.stem_mixer;
        let eff_g = self.smooth_stem_gains; // Click-free smoothed [Vocal, Sub-LFE, FG/SFX, Ambient/Music]
        let dlg_pres_prev = self.separator.dialogue_presence;
        let auto_duck = 1.0 / (1.0 + sm.auto_dialogue_duck.clamp(0.0, 1.0) * 3.8 * dlg_pres_prev);
        let night_voc_boost = if sm.cinema_night_mode && self.audio_rms_ema > 0.002 {
            let quiet_f = ((0.18 - self.audio_rms_ema) / 0.16).clamp(0.0, 1.0);
            let db = quiet_f * (3.2 + 2.3 * dlg_pres_prev.min(1.0));
            self.night_lift_db = 0.85 * self.night_lift_db + 0.15 * db;
            10.0f32.powf(self.night_lift_db / 20.0)
        } else {
            self.night_lift_db *= 0.85;
            1.0
        };
        let m_voc = eff_g[0] * night_voc_boost;
        let m_lfe = eff_g[1] * (0.45 + 0.55 * auto_duck);
        let m_fg = eff_g[2] * auto_duck * if sm.cinema_night_mode { 1.0 + 0.22 * (night_voc_boost - 1.0) } else { 1.0 };
        let m_amb = eff_g[3] * auto_duck;
        let amb_sp = (0.45 + 0.75 * sm.ambient_spread.clamp(0.0, 1.0))
            * (1.0 + (self.smooth_obj_amb_spread - 1.0) * obj_str * 0.75).clamp(0.75, 1.35);
        let dir_ub = spatial.directional_upper_bass.clamp(0.0, 1.0);

        let g_fl = self.smooth_g[0] * depth_front * obj_sfx[0];
        let g_fr = self.smooth_g[1] * depth_front * obj_sfx[1];
        let g_fc = self.smooth_g[2] * (0.72 + 0.48 * (0.55 * vparams.dialogue_focus + 0.45 * sm.vocal_intimacy));
        let g_sl = self.smooth_g[3] * sur_str * amb_sp * pan_l * (0.94 + 0.12 * depth_rear) * obj_sfx[3];
        let g_sr = self.smooth_g[4] * sur_str * amb_sp * pan_r * (0.94 + 0.12 * depth_rear) * obj_sfx[4];
        let g_bl = self.smooth_g[5] * sur_str * amb_sp * pan_l * depth_rear * obj_sfx[5];
        let g_br = self.smooth_g[6] * sur_str * amb_sp * pan_r * depth_rear * obj_sfx[6];
        let g_lfe = self.smooth_g[7] * (1.0 + 0.18 * self.smooth_depth.max(0.0) + 0.18 * obj_str * self.smooth_obj_imp[0].max(self.smooth_obj_imp[1]));

        // 1. EXTRACT 7.1.2 VIRTUAL CHANNELS (Neural 4-Stem AI OR Native 5.1/7.1 OR Fast Matrix)
        let mut ch7 = [[0.0f32; VIDEO_BLOCK_SIZE]; 7];
        let mut lfe_buf = [0.0f32; VIDEO_BLOCK_SIZE];
        let mut ub_dir_l = [0.0f32; VIDEO_BLOCK_SIZE]; // #7: Direct Near-Field 65-160 Hz Stereo Rumble!
        let mut ub_dir_r = [0.0f32; VIDEO_BLOCK_SIZE];
        let mut ht_in_l = [0.0f32; VIDEO_BLOCK_SIZE];
        let mut ht_in_r = [0.0f32; VIDEO_BLOCK_SIZE];
        let mut fdn_in_l = [0.0f32; VIDEO_BLOCK_SIZE];
        let mut fdn_in_r = [0.0f32; VIDEO_BLOCK_SIZE];
        let mut blk_sq = 0.0f32;

        // Detect whether 6/8ch virtual sinks carry true discrete surround vs stereo audio on FL/FR only!
        let has_discrete_sur = if n_ch >= 6 {
            let mut front_sq = 0.0f32;
            let mut sur_sq = 0.0f32;
            for i in 0..VIDEO_BLOCK_SIZE {
                let b = i * n_ch;
                front_sq += input[b] * input[b] + input[b + 1] * input[b + 1];
                for c in 2..n_ch.min(8) {
                    let v = input[b + c];
                    sur_sq += v * v;
                }
            }
            if sur_sq > 1e-6 && sur_sq > 1e-4 * front_sq {
                self.discrete_sur_hold = 300; // ~1.6 s hold at 5.33 ms/block
            } else {
                self.discrete_sur_hold = self.discrete_sur_hold.saturating_sub(1);
            }
            self.discrete_sur_hold > 0
        } else {
            self.discrete_sur_hold = 0;
            false
        };

        if has_discrete_sur {
            // Native discrete 5.1 / 7.1 cinema stream sculpted by GPU Acoustic-Space AI + 4-Stem Mixer!
            for i in 0..VIDEO_BLOCK_SIZE {
                let b = i * n_ch;
                let (fl, fr, fc, lfe, bl, br) = (
                    input[b], input[b + 1], input[b + 2], input[b + 3], input[b + 4], input[b + 5],
                );
                let (sl, sr) = if n_ch >= 8 { (input[b + 6], input[b + 7]) } else { (0.65 * bl, 0.65 * br) };
                blk_sq += 0.5 * (fl * fl + fr * fr) + 0.5 * fc * fc;
                ch7[0][i] = fl * g_fl * m_fg;
                ch7[1][i] = fr * g_fr * m_fg;
                ch7[2][i] = fc * g_fc * m_voc;
                ch7[3][i] = sl * g_sl * m_amb;
                ch7[4][i] = sr * g_sr * m_amb;
                ch7[5][i] = bl * g_bl * m_amb;
                ch7[6][i] = br * g_br * m_amb;
                lfe_buf[i] = lfe * g_lfe * m_lfe;
                ht_in_l[i] = (0.55 * sl + 0.45 * bl) * m_amb;
                ht_in_r[i] = (0.55 * sr + 0.45 * br) * m_amb;
                fdn_in_l[i] = (0.45 * sl + 0.55 * bl) * m_amb;
                fdn_in_r[i] = (0.45 * sr + 0.55 * br) * m_amb;
            }
            self.separator.dialogue_presence = 0.85 * self.separator.dialogue_presence
                + 0.15 * (ch7[2].iter().map(|v| v * v).sum::<f32>() / (blk_sq + 1e-6)).sqrt().clamp(0.0, 1.0);
        } else if vparams.video_ai_engine != VideoAiEngine::FastMatrix {
            // CAUSAL NEURAL 4-STEM CINEMA ROUTER + DIRECTIONAL UPPER-BASS (#7) + LIVE STEM MIXER (#2A/2B)!
            let mut in_l = [0.0f32; VIDEO_BLOCK_SIZE];
            let mut in_r = [0.0f32; VIDEO_BLOCK_SIZE];
            for i in 0..VIDEO_BLOCK_SIZE {
                let b = i * n_ch;
                let l = input[b];
                let r = if n_ch > 1 { input[b + 1] } else { l };
                in_l[i] = l;
                in_r[i] = r;
                blk_sq += 0.5 * (l * l + r * r);
            }

            let mut voc_m = [0.0f32; VIDEO_BLOCK_SIZE];
            let mut lfe_l = [0.0f32; VIDEO_BLOCK_SIZE];
            let mut lfe_r = [0.0f32; VIDEO_BLOCK_SIZE];
            let mut fg_l = [0.0f32; VIDEO_BLOCK_SIZE];
            let mut fg_r = [0.0f32; VIDEO_BLOCK_SIZE];
            let mut amb_l = [0.0f32; VIDEO_BLOCK_SIZE];
            let mut amb_r = [0.0f32; VIDEO_BLOCK_SIZE];

            let used_stemgen = matches!(
                vparams.video_ai_engine,
                VideoAiEngine::StemgenRt | VideoAiEngine::ScnetStudio
            );
            if used_stemgen {
                let mut voc_l = [0.0f32; VIDEO_BLOCK_SIZE];
                let mut voc_r = [0.0f32; VIDEO_BLOCK_SIZE];
                if vparams.video_ai_engine == VideoAiEngine::ScnetStudio {
                    self.stemgen = None;
                    let sc = self.scnet.get_or_insert_with(|| Box::new(ScnetLiveEngine::new()));
                    sc.process_block_48k(
                        &in_l, &in_r,
                        &mut voc_l, &mut voc_r,
                        &mut lfe_l, &mut lfe_r,
                        &mut fg_l, &mut fg_r,
                        &mut amb_l, &mut amb_r,
                    );
                } else {
                    self.scnet = None;
                    let sg = self.stemgen.get_or_insert_with(|| Box::new(StemgenRtEngine::new()));
                    sg.process_block_48k(
                        &in_l, &in_r,
                        &mut voc_l, &mut voc_r,
                        &mut lfe_l, &mut lfe_r,
                        &mut fg_l, &mut fg_r,
                        &mut amb_l, &mut amb_r,
                    );
                }
                let mut e_v = 0.0f32;
                let mut e_b = 0.0f32;
                let mut e_d = 0.0f32;
                let mut e_o = 0.0f32;
                for i in 0..VIDEO_BLOCK_SIZE {
                    voc_m[i] = 0.5 * (voc_l[i] + voc_r[i]);
                    e_v += 0.5 * (voc_l[i] * voc_l[i] + voc_r[i] * voc_r[i]);
                    e_b += 0.5 * (lfe_l[i] * lfe_l[i] + lfe_r[i] * lfe_r[i]);
                    e_d += 0.5 * (fg_l[i] * fg_l[i] + fg_r[i] * fg_r[i]);
                    e_o += 0.5 * (amb_l[i] * amb_l[i] + amb_r[i] * amb_r[i]);
                }
                let rv = (e_v / VIDEO_BLOCK_SIZE as f32).sqrt();
                let rb = (e_b / VIDEO_BLOCK_SIZE as f32).sqrt();
                let rd = (e_d / VIDEO_BLOCK_SIZE as f32).sqrt();
                let ro = (e_o / VIDEO_BLOCK_SIZE as f32).sqrt();
                let rt = (rv + rb + rd + ro).max(1e-4);
                let cur = [rv / rt, rb / rt, rd / rt, ro / rt];
                for s in 0..4 {
                    self.stem_levels[s] = 0.72 * self.stem_levels[s] + 0.28 * cur[s];
                }
                self.separator.dialogue_presence = 0.80 * self.separator.dialogue_presence + 0.20 * cur[0];
            } else {
                self.stemgen = None;
                self.scnet = None;
                self.separator.separate_block(
                    &in_l, &in_r, vparams.video_ai_engine,
                    &mut voc_m, &mut lfe_l, &mut lfe_r, &mut fg_l, &mut fg_r, &mut amb_l, &mut amb_r,
                );
                self.stem_levels = self.separator.stem_ema;
            }

            let voc_anchor = 0.65 + 0.35 * (0.55 * vparams.dialogue_focus + 0.45 * sm.vocal_intimacy);
            let voc_bleed = (1.0 - voc_anchor) * 0.45;
            let voc_l_send = (voc_bleed + (-obj_voc_pan).max(0.0) * 0.46).clamp(0.0, 0.74);
            let voc_r_send = (voc_bleed + obj_voc_pan.max(0.0) * 0.46).clamp(0.0, 0.74);
            let voc_c_send = (voc_anchor * (1.0 - obj_voc_pan.abs() * 0.28)).clamp(0.50, 1.12);
            let lfe_scale = (0.90 + 0.45 * g_lfe) * m_lfe;

            for i in 0..VIDEO_BLOCK_SIZE {
                let vm = voc_m[i] * m_voc;
                let fl_s = fg_l[i] * m_fg;
                let fr_s = fg_r[i] * m_fg;
                let al = amb_l[i] * m_amb;
                let ar = amb_r[i] * m_amb;
                let fg_side = 0.5 * (fl_s - fr_s);
                let amb_mid = 0.5 * (al + ar);
                let amb_side = 0.5 * (al - ar);

                // #7 Directional Upper-Bass Spatializer (<65 Hz tight mono punch + 65-160 Hz positive-phase stereo rumble!)
                let bl_raw = lfe_l[i] * lfe_scale;
                let br_raw = lfe_r[i] * lfe_scale;
                let (s65_l, s65_r) = self.sub_lp65.tick(bl_raw, br_raw);
                let (ub_src_l, ub_src_r) = if used_stemgen { (bl_raw, br_raw) } else { (in_l[i] * lfe_scale, in_r[i] * lfe_scale) };
                let (bp_h_l, bp_h_r) = self.ub_hp65.tick(ub_src_l, ub_src_r);
                let (ub_l, ub_r) = self.ub_lp160.tick(bp_h_l, bp_h_r);
                let deep_sub = 0.5 * (s65_l + s65_r); // < 65 Hz 100% phase-locked mono!
                let ub_side = 0.5 * (ub_l - ub_r);
                let ub_mono = 0.5 * (ub_l + ub_r);

                // Lush 1st-order all-pass decorrelation on rear ambient/score wrap
                let rear_in_l = al * 0.78 + amb_side * 0.42 + 0.16 * amb_mid;
                let rear_in_r = ar * 0.78 - amb_side * 0.42 + 0.16 * amb_mid;
                let bl_d = -0.64 * rear_in_l + self.ap_bl;
                self.ap_bl = rear_in_l + 0.64 * bl_d;
                let br_d = -0.64 * rear_in_r + self.ap_br;
                self.ap_br = rear_in_r + 0.64 * br_d;

                // Clean neural 7.1 speaker assignment (+ Directional 65-160 Hz Upper-Bass!)
                // 35% through HeSuVi FL/FR/SL/SR for room blend + 65% direct near-field binaural rumble
                // (bypasses 110 Hz head-diffraction washout so left-side explosions physically rumble LEFT!)
                ch7[0][i] = (fl_s * 0.94 + al * 0.46 + vm * voc_l_send + ub_l * 0.34 * dir_ub * obj_imp_l) * g_fl;
                ch7[1][i] = (fr_s * 0.94 + ar * 0.46 + vm * voc_r_send + ub_r * 0.34 * dir_ub * obj_imp_r) * g_fr;
                ch7[2][i] = (vm * voc_c_send * 1.06 + 0.14 * (fl_s + fr_s) * obj_sfx[2]) * g_fc;
                ch7[3][i] = (al * 0.72 + amb_side * 0.48 + fg_side * 0.52 + ub_side * 0.28 * dir_ub) * g_sl;
                ch7[4][i] = (ar * 0.72 - amb_side * 0.48 - fg_side * 0.52 - ub_side * 0.28 * dir_ub) * g_sr;
                ch7[5][i] = (bl_d * 0.86 + fg_side * 0.18) * g_bl;
                ch7[6][i] = (br_d * 0.86 - fg_side * 0.18) * g_br;
                // Tight phase-locked <65 Hz Sub-LFE (+ mono upper-bass remainder when dir_ub < 1.0)
                lfe_buf[i] = deep_sub + ub_mono * (1.0 - dir_ub);
                ub_dir_l[i] = (ub_l * 0.88 + ub_r * 0.12) * 0.82 * dir_ub * obj_imp_l;
                ub_dir_r[i] = (ub_r * 0.88 + ub_l * 0.12) * 0.82 * dir_ub * obj_imp_r;

                // Overhead .2 Atmos & Cinema Hall FDN (with per-stem 0%..200% upper-volume reverb sends!)
                let rv = self.smooth_reverb_sends;
                ht_in_l[i] = (al * 0.80 + bl_d * 0.42) * obj_ht_l;
                ht_in_r[i] = (ar * 0.80 + br_d * 0.42) * obj_ht_r;
                fdn_in_l[i] = vm * (0.45 * rv[0])
                    + ub_l * (0.35 * rv[1])
                    + fl_s * (0.42 * rv[2])
                    + (al * 0.72 + bl_d * 0.48) * rv[3];
                fdn_in_r[i] = vm * (0.45 * rv[0])
                    + ub_r * (0.35 * rv[1])
                    + fr_s * (0.42 * rv[2])
                    + (ar * 0.72 + br_d * 0.48) * rv[3];
            }
        } else {
            // Fast Matrix fallback + Directional Upper-Bass (#7) + Stem Gains!
            let lfe160_a = 0.021f32; // ~160 Hz 2-pole LPF on stereo L/R
            for i in 0..VIDEO_BLOCK_SIZE {
                let b = i * n_ch;
                let l = input[b];
                let r = if n_ch > 1 { input[b + 1] } else { l };
                blk_sq += 0.5 * (l * l + r * r);
                let mid = 0.5 * (l + r);
                let side = 0.5 * (l - r);

                self.lfe_lp1_l += lfe160_a * (l - self.lfe_lp1_l);
                self.lfe_lp2_l += lfe160_a * (self.lfe_lp1_l - self.lfe_lp2_l);
                self.lfe_lp1_r += lfe160_a * (r - self.lfe_lp1_r);
                self.lfe_lp2_r += lfe160_a * (self.lfe_lp1_r - self.lfe_lp2_r);

                let bass_mid = 0.5 * (self.lfe_lp2_l + self.lfe_lp2_r);
                let (s65_l, s65_r) = self.sub_lp65.tick(self.lfe_lp2_l, self.lfe_lp2_r);
                let (ub_l0, ub_r0) = self.ub_hp65.tick(self.lfe_lp2_l, self.lfe_lp2_r);
                let deep_sub = 0.5 * (s65_l + s65_r);
                let ub_l = ub_l0 * m_lfe;
                let ub_r = ub_r0 * m_lfe;
                let ub_side = 0.5 * (ub_l - ub_r);
                let ub_mono = 0.5 * (ub_l + ub_r);

                let mid_hi = mid - bass_mid;
                let ap_in_l = side + 0.28 * mid_hi;
                let ap_in_r = -side + 0.28 * mid_hi;
                let bl_d = -0.62 * ap_in_l + self.ap_bl;
                self.ap_bl = ap_in_l + 0.62 * bl_d;
                let br_d = -0.62 * ap_in_r + self.ap_br;
                self.ap_br = ap_in_r + 0.62 * br_d;

                ch7[0][i] = ((l - self.lfe_lp2_l - mid_hi * 0.28 * vparams.dialogue_focus) * m_fg + ub_l * 0.34 * dir_ub) * g_fl;
                ch7[1][i] = ((r - self.lfe_lp2_r - mid_hi * 0.28 * vparams.dialogue_focus) * m_fg + ub_r * 0.34 * dir_ub) * g_fr;
                ch7[2][i] = mid_hi * 0.62 * g_fc * m_voc;
                ch7[3][i] = ((side * 0.82 + (l - mid) * 0.35) * m_amb + ub_side * 0.28 * dir_ub) * g_sl;
                ch7[4][i] = ((-side * 0.82 + (r - mid) * 0.35) * m_amb - ub_side * 0.28 * dir_ub) * g_sr;
                ch7[5][i] = bl_d * 0.58 * g_bl * m_amb;
                ch7[6][i] = br_d * 0.58 * g_br * m_amb;
                lfe_buf[i] = (deep_sub * m_lfe + ub_mono * (1.0 - dir_ub)) * (0.78 + 0.45 * g_lfe);
                ub_dir_l[i] = (ub_l * 0.88 + ub_r * 0.12) * 0.82 * dir_ub;
                ub_dir_r[i] = (ub_r * 0.88 + ub_l * 0.12) * 0.82 * dir_ub;
                ht_in_l[i] = side * 0.65 * m_amb;
                ht_in_r[i] = -side * 0.65 * m_amb;
                fdn_in_l[i] = bl_d * 0.55 * m_amb;
                fdn_in_r[i] = br_d * 0.55 * m_amb;
            }
            self.stem_levels = [0.0; 4];
        }

        // 2. v3.1 AUDIO-VISUAL STEM ENVELOPE & TRANSIENT DETECTOR (5.33 ms resolution!)
        let mut av_v_sq = 0.0f32;
        let mut av_bd_sq = 0.0f32;
        for i in 0..VIDEO_BLOCK_SIZE {
            av_v_sq += ch7[2][i] * ch7[2][i];
            let lfe_s = lfe_buf[i];
            let fg_s = 0.5 * (ch7[0][i] * ch7[0][i] + ch7[1][i] * ch7[1][i]);
            av_bd_sq += lfe_s * lfe_s * 1.4 + fg_s * 0.65;
        }
        let blk_voc_rms = ((av_v_sq / VIDEO_BLOCK_SIZE as f32).sqrt() * 2.8).clamp(0.0, 1.0);
        let blk_bd_rms = ((av_bd_sq / VIDEO_BLOCK_SIZE as f32).sqrt() * 2.6).clamp(0.0, 1.0);
        let prev_bd = self.av_bd_fast;
        self.av_voc_fast += (blk_voc_rms - self.av_voc_fast) * 0.42;
        self.av_voc_slow += (blk_voc_rms - self.av_voc_slow) * 0.06;
        self.av_bd_fast += (blk_bd_rms - self.av_bd_fast) * 0.48;
        self.av_bd_slow += (blk_bd_rms - self.av_bd_slow) * 0.05;
        self.av_last_voc_burst = ((self.av_voc_fast - self.av_voc_slow * 0.72) * 2.6).clamp(0.0, 1.0);
        let bd_jump = (blk_bd_rms - prev_bd).max(0.0);
        let bd_ratio = blk_bd_rms > self.av_bd_slow * 1.48 + 0.022;
        if (bd_ratio || bd_jump > 0.055) && blk_bd_rms > 0.045 {
            self.av_last_transient = true;
            self.av_last_transient_str = (blk_bd_rms * 1.35 + bd_jump * 2.5).clamp(0.20, 1.0);
        } else {
            self.av_last_transient = false;
            self.av_last_transient_str *= 0.80;
        }

        // 2B. FULL-LENGTH NON-UNIFORM HeSuVi 7.1 CONVOLUTION (0..106.7 ms atmos.wav, 0 ms extra delay!)
        let dlg_pres = self.separator.dialogue_presence;
        let dlg_duck = (1.0 / (1.0 + 2.6 * dlg_pres * vparams.dialogue_focus)) * auto_duck;
        self.dialogue_duck_pct = (1.0 - dlg_duck).clamp(0.0, 1.0);
        let intimacy_tail = (1.0 - (self.smooth_obj_intimacy - 0.5) * 0.24 * obj_str).clamp(0.84, 1.14);
        let eff_tail_gain = (vparams.room_body_tail * scene_room * intimacy_tail * (0.64 + 0.36 * dlg_duck)).clamp(0.0, 1.2);
        self.active_room_tail_pct = eff_tail_gain.clamp(0.0, 1.0);

        // OpenTrack 6-DOF Head-Tracking: Rotate the 7.1 HeSuVi Virtual Speaker Stage live!
        if self.head_yaw_deg.abs() >= 0.25 {
            let rot = compute_7ch_yaw_rotation_matrix(self.head_yaw_deg);
            let mut rot7 = [[0.0f32; VIDEO_BLOCK_SIZE]; 7];
            for dst in 0..7 {
                for src in 0..7 {
                    let g = rot[dst][src];
                    if g > 1e-4 {
                        for i in 0..VIDEO_BLOCK_SIZE {
                            rot7[dst][i] += ch7[src][i] * g;
                        }
                    }
                }
            }
            ch7 = rot7;
        }

        let mut bin_l = [0.0f32; VIDEO_BLOCK_SIZE];
        let mut bin_r = [0.0f32; VIDEO_BLOCK_SIZE];
        self.hesuvi.process_block(&ch7, eff_tail_gain, &mut bin_l, &mut bin_r);

        // 3. OVERHEAD .2 ATMOS DOME + DIALOGUE-DUCKED VELVET FDN + SUB-HARMONIC BASS + MICRO-DETAIL + EQ + LIMITER
        let master_gain = if spatial.output_gain_db.abs() > 0.05 {
            10.0f32.powf(spatial.output_gain_db / 20.0)
        } else {
            1.0
        };
        let obj_ht_boost = obj_str * self.smooth_obj_ht[0].max(self.smooth_obj_ht[1]) * 0.42;
        let ht_gain = (vparams.height_dome * 0.34 * (0.65 * scene_ht + 0.55 * self.smooth_elev + obj_ht_boost)).clamp(0.0, 0.58);
        let fdn_gain = (vparams.hall_fdn_fill * 0.30 * scene_room * dlg_duck).clamp(0.0, 0.45);
        let fdn_decay = (0.34 + 0.28 * scene_room).clamp(0.24, 0.68);
        let sub_warmth = vparams.sub_harmonic_bass.clamp(0.0, 1.0) * 0.42;
        let micro_amt = vparams.micro_detail_lift.clamp(0.0, 1.0);

        let do_env = vparams.env_mix > 0.01 && self.gate_gain > 0.002;
        let env_duck = 1.0 / (1.0 + 4.2 * self.audio_rms_ema);
        let amb_gain = vparams.env_mix * 0.20 * env_duck * self.gate_gain;
        let dt = 1.0 / (SAMPLE_RATE as f64);

        let mut blk_pk_l = 0.0f32;
        let mut blk_pk_r = 0.0f32;

        for i in 0..VIDEO_BLOCK_SIZE {
            // A. Sub-Harmonic Cinema Bass Warmth (phase-coherent 2nd-harmonic chest weight for R50i NC!)
            let raw_sub = lfe_buf[i];
            let sq = raw_sub * raw_sub * raw_sub.signum();
            // Even-harmonic warmth (DC-blocked & LPF at ~190 Hz so vocal mids stay 100% clean!)
            let even_h = raw_sub * raw_sub * 2.2;
            self.sub_harm_dc += 0.004 * (even_h - self.sub_harm_dc);
            let h2_ac = even_h - self.sub_harm_dc;
            self.sub_harm_lp += 0.025 * (h2_ac - self.sub_harm_lp);
            let sub_rich = raw_sub + (self.sub_harm_lp * 0.65 + sq * 0.35) * sub_warmth;
            let lfe_s = if spatial.bass_protect {
                (sub_rich * 1.18).tanh() * 0.86
            } else {
                sub_rich
            };

            // B. Overhead .2 Atmos Pinna Elevation Dome (HL/HR)
            let (mut hl, mut hr) = (0.0f32, 0.0f32);
            if ht_gain > 0.004 {
                let (nl, nr) = self.ht_notch.tick(ht_in_l[i], ht_in_r[i]);
                let (sl, sr) = self.ht_shelf.tick(nl, nr);
                // Short 0.35 ms upper-hemisphere interaural decorrelation
                let p_rd_l = (self.ht_ptr + 32 - 15) & 31;
                let p_rd_r = (self.ht_ptr + 32 - 21) & 31;
                self.ht_delay_l[self.ht_ptr] = sl;
                self.ht_delay_r[self.ht_ptr] = sr;
                hl = (0.72 * sl + 0.28 * self.ht_delay_r[p_rd_r]) * ht_gain;
                hr = (0.72 * sr + 0.28 * self.ht_delay_l[p_rd_l]) * ht_gain;
                self.ht_ptr = (self.ht_ptr + 1) & 31;
            }

            // C. Dialogue-Ducked Velvet Cinema Hall FDN
            let (fl_fdn, fr_fdn) = if fdn_gain > 0.004 {
                let (fl0, fr0) = self.fdn.tick(fdn_in_l[i], fdn_in_r[i], fdn_decay);
                (fl0 * fdn_gain, fr0 * fdn_gain)
            } else {
                (0.0, 0.0)
            };

            let mut l = bin_l[i] + lfe_s + ub_dir_l[i] + hl + fl_fdn;
            let mut r = bin_r[i] + lfe_s + ub_dir_r[i] + hr + fr_fdn;

            // #7 Mastering-Grade < 65 Hz Elliptical Mono-Maker (phase-locks ALL sub < 65 Hz to tight mono
            // while keeping 65-160 Hz directional stereo rumble 100% intact!)
            let (ml_lo, mr_lo) = self.mono_maker_lp.tick(l, r);
            let (ml_hi, mr_hi) = self.mono_maker_hp.tick(l, r);
            let mono_sub = 0.5 * (ml_lo + mr_lo);
            l = mono_sub + ml_hi;
            r = mono_sub + mr_hi;

            // D. Gentle Cinema Micro-Detail Upward Lifter (lifts quiet whispers/rain/footsteps, zero pumping!)
            if micro_amt > 0.02 {
                let lv = 0.5 * (l.abs() + r.abs());
                let coeff = if lv > self.micro_env { 0.006 } else { 0.0005 };
                self.micro_env += coeff * (lv - self.micro_env);
                if self.micro_env > 0.0025 && self.micro_env < 0.22 {
                    let lift = (1.0 + micro_amt * 0.42 * (1.0 - self.micro_env / 0.22)).clamp(1.0, 1.42);
                    l *= lift;
                    r *= lift;
                }
            }

            (l, r) = self.autoeq_chain.process_sample(l, r, spatial.r50i_autoeq);
            if spatial.ear_cal.pinna_depth > 0.02 {
                (l, r) = self.pinna_eq.tick(l, r);
                (l, r) = self.pinna_presence_eq.tick(l, r);
            }
            if vparams.dialogue_focus > 0.25 && (self.smooth_w[0] > 0.30 || dlg_pres > 0.35) {
                let (dl, dr) = self.dlg_eq.tick(l, r);
                let blend = ((self.smooth_w[0].max(dlg_pres)) * vparams.dialogue_focus * 0.48).clamp(0.0, 0.55);
                l = l * (1.0 - blend) + dl * blend;
                r = r * (1.0 - blend) + dr * blend;
            }

            self.time_s += dt;
            let t = self.time_s as f32;

            // E. Optional Subtle 7-Environment Procedural Ambience Bed (default 10%, 0% = pure cinema)
            if do_env {
                let wl = self.rng_l.next_bipolar();
                let wr = self.rng_r.next_bipolar();
                self.pink_l[0] = 0.996 * self.pink_l[0] + wl * 0.032;
                self.pink_l[1] = 0.980 * self.pink_l[1] + wl * 0.038;
                self.pink_l[2] = 0.930 * self.pink_l[2] + wl * 0.060;
                let pl = (self.pink_l[0] + self.pink_l[1] + self.pink_l[2] + wl * 0.09) * 1.15;

                self.pink_r[0] = 0.996 * self.pink_r[0] + wr * 0.032;
                self.pink_r[1] = 0.980 * self.pink_r[1] + wr * 0.038;
                self.pink_r[2] = 0.930 * self.pink_r[2] + wr * 0.060;
                let pr = (self.pink_r[0] + self.pink_r[1] + self.pink_r[2] + wr * 0.09) * 1.15;

                let (mut el, mut er) = (0.0f32, 0.0f32);
                if self.smooth_w[1] > 0.02 {
                    let w = self.smooth_w[1];
                    let (rlp, rbp, _) = self.svf_rain_l.process(pl, 2400.0 + 600.0 * (t * 0.45).sin(), 0.55);
                    let (rrp, rbp_r, _) = self.svf_rain_r.process(pr, 2550.0 + 600.0 * (t * 0.51 + 1.4).sin(), 0.55);
                    if self.drop_env < 0.002 && self.rng_l.next_unit() < 0.0005 {
                        self.drop_env = 0.35 + 0.50 * self.rng_r.next_unit();
                        self.drop_freq = 1900.0 + 3400.0 * self.rng_l.next_unit();
                        self.drop_pan = self.rng_r.next_unit();
                        self.drop_phase = 0.0;
                    }
                    let (mut dl, mut dr) = (0.0, 0.0);
                    if self.drop_env > 0.001 {
                        self.drop_phase += 2.0 * PI * self.drop_freq / (SAMPLE_RATE as f32);
                        let ping = self.drop_phase.sin() * self.drop_env * 0.22;
                        dl = ping * (1.0 - self.drop_pan);
                        dr = ping * self.drop_pan;
                        self.drop_env *= 0.9965;
                    }
                    el += w * (0.34 * rbp + 0.20 * rlp + dl);
                    er += w * (0.34 * rbp_r + 0.20 * rrp + dr);
                }
                if self.smooth_w[2] > 0.02 {
                    let w = self.smooth_w[2];
                    let sw_l = 0.5 + 0.5 * (2.0 * PI * 0.13 * t).sin();
                    let sw_r = 0.5 + 0.5 * (2.0 * PI * 0.16 * t + 1.2).sin();
                    let (olp, _, ohp) = self.svf_ocean_l.process(pl, 240.0 + 1350.0 * sw_l * sw_l, 0.72);
                    let (orp, _, ohp_r) = self.svf_ocean_r.process(pr, 240.0 + 1350.0 * sw_r * sw_r, 0.72);
                    el += w * (0.48 * olp * (0.45 + 0.55 * sw_l) + 0.06 * ohp * sw_l);
                    er += w * (0.48 * orp * (0.45 + 0.55 * sw_r) + 0.06 * ohp_r * sw_r);
                }
                if self.smooth_w[3] > 0.02 {
                    let w = self.smooth_w[3];
                    let g_l = 0.5 + 0.5 * (2.0 * PI * 0.21 * t).sin();
                    let g_r = 0.5 + 0.5 * (2.0 * PI * 0.27 * t + 1.7).sin();
                    let (_, fbp_l, _) = self.svf_wind_l.process(pl, 620.0 + 1450.0 * g_l, 0.85);
                    let (_, fbp_r, _) = self.svf_wind_r.process(pr, 680.0 + 1450.0 * g_r, 0.85);
                    el += w * 0.36 * fbp_l * (0.40 + 0.60 * g_l);
                    er += w * 0.36 * fbp_r * (0.40 + 0.60 * g_r);
                }
                if self.smooth_w[4] > 0.02 {
                    let w = self.smooth_w[4];
                    let (flp, _, _) = self.svf_fire_l.process(pl, 185.0 + 80.0 * (t * 2.1).sin(), 0.7);
                    let (frp, _, _) = self.svf_fire_r.process(pr, 195.0 + 80.0 * (t * 2.4 + 0.9).sin(), 0.7);
                    if self.crackle_env < 0.004 && self.rng_r.next_unit() < 0.0008 {
                        self.crackle_env = 0.45 + 0.55 * self.rng_l.next_unit();
                        self.crackle_pan = self.rng_r.next_unit();
                    }
                    let (mut cl, mut cr) = (0.0, 0.0);
                    if self.crackle_env > 0.002 {
                        let pop = wl * self.crackle_env * 0.55;
                        cl = pop * (1.0 - self.crackle_pan);
                        cr = pop * self.crackle_pan;
                        self.crackle_env *= 0.965;
                    }
                    el += w * (0.42 * flp + cl);
                    er += w * (0.42 * frp + cr);
                }
                if self.smooth_w[5] > 0.02 {
                    let w = self.smooth_w[5];
                    let (clp, cbp, _) = self.svf_city_l.process(pl, 260.0 + 90.0 * (t * 0.19).sin(), 0.65);
                    let (crp, cbp_r, _) = self.svf_city_r.process(pr, 280.0 + 90.0 * (t * 0.23 + 1.1).sin(), 0.65);
                    el += w * (0.28 * clp + 0.10 * cbp);
                    er += w * (0.28 * crp + 0.10 * cbp_r);
                }
                if self.smooth_w[6] > 0.02 {
                    let w = self.smooth_w[6];
                    let breath = 0.65 + 0.35 * (2.0 * PI * 0.11 * t).sin();
                    let dl = 0.14 * (2.0 * PI * 54.0 * t).sin() + 0.08 * (2.0 * PI * 81.2 * t).sin();
                    let dr = 0.14 * (2.0 * PI * 54.3 * t + 0.7).sin() + 0.08 * (2.0 * PI * 80.8 * t).sin();
                    el += w * (dl * breath + 0.14 * pl * 0.45);
                    er += w * (dr * breath + 0.14 * pr * 0.45);
                }
                l += el * amb_gain * pan_l;
                r += er * amb_gain * pan_r;
            }

            if self.flash_env > 0.002 {
                self.flash_phase += 2.0 * PI * self.flash_freq / (SAMPLE_RATE as f32);
                let imp = self.flash_phase.sin() * self.flash_env * 0.24 * self.gate_gain;
                l += imp;
                r += imp;
                self.flash_env *= 0.99945;
            }

            // Master Gain + Personal L/R Ear-Tip Seal Balance (#5C) + Cinema Night Mode Peak Tamer (#2B)!
            let bal_db = spatial.ear_cal.lr_balance_db.clamp(-3.0, 3.0);
            let gain_l = master_gain * if bal_db < 0.0 { 1.0 } else { 10.0f32.powf(-bal_db / 20.0) };
            let gain_r = master_gain * if bal_db > 0.0 { 1.0 } else { 10.0f32.powf(bal_db / 20.0) };
            l *= gain_l;
            r *= gain_r;

            let ceil = if sm.cinema_night_mode { 0.72f32 } else { 0.92f32 };
            let pk = l.abs().max(r.abs());
            if pk > ceil {
                self.lim_gain = self.lim_gain.min(ceil / (pk + 1e-6));
            } else {
                self.lim_gain = (self.lim_gain + 0.00012 * (1.0 - self.lim_gain)).min(1.0);
            }
            l = (l * self.lim_gain * 1.02).tanh() * 0.96;
            r = (r * self.lim_gain * 1.02).tanh() * 0.96;

            out_stereo[i * 2] = l;
            out_stereo[i * 2 + 1] = r;
            blk_pk_l = blk_pk_l.max(l.abs());
            blk_pk_r = blk_pk_r.max(r.abs());
        }

        // Volume-Matched (±0.1 dB) A/B Loudness Tracker + Click-Free Wet/Dry Crossfade!
        let mut dry_sq = 0.0f32;
        let mut wet_sq = 0.0f32;
        for i in 0..VIDEO_BLOCK_SIZE {
            let b = i * n_ch;
            let dl = input[b];
            let dr = if n_ch > 1 { input[b + 1] } else { dl };
            let wl = out_stereo[i * 2];
            let wr = out_stereo[i * 2 + 1];
            dry_sq += 0.5 * (dl * dl + dr * dr);
            wet_sq += 0.5 * (wl * wl + wr * wr);
        }
        let dry_r = (dry_sq / (VIDEO_BLOCK_SIZE as f32)).sqrt();
        let wet_r = (wet_sq / (VIDEO_BLOCK_SIZE as f32)).sqrt();
        if dry_r > 0.002 && wet_r > 0.002 {
            self.dry_rms_ema = 0.96 * self.dry_rms_ema + 0.04 * dry_r;
            self.wet_rms_ema = 0.96 * self.wet_rms_ema + 0.04 * wet_r;
            let target_m = (self.wet_rms_ema / self.dry_rms_ema.max(1e-5)).clamp(0.45, 2.2);
            self.ab_match_gain = 0.94 * self.ab_match_gain + 0.06 * target_m;
        }
        if prev_wet < 0.999 || self.wet_mix < 0.999 {
            let ab_g = if spatial.volume_matched_ab { self.ab_match_gain } else { 1.0 };
            let inv_n = 1.0 / (VIDEO_BLOCK_SIZE as f32);
            for i in 0..VIDEO_BLOCK_SIZE {
                let wm = prev_wet + (self.wet_mix - prev_wet) * ((i as f32) * inv_n);
                let b = i * n_ch;
                let dl = (input[b] * ab_g).clamp(-0.98, 0.98);
                let dr = (if n_ch > 1 { input[b + 1] } else { input[b] } * ab_g).clamp(-0.98, 0.98);
                out_stereo[i * 2] = dl + (out_stereo[i * 2] - dl) * wm;
                out_stereo[i * 2 + 1] = dr + (out_stereo[i * 2 + 1] - dr) * wm;
            }
        }

        // Update pause gate & live 8-point HeSuVi surround radar meters
        let blk_rms = (blk_sq / (VIDEO_BLOCK_SIZE as f32) + 1e-10).sqrt();
        self.audio_rms_ema = 0.86 * self.audio_rms_ema + 0.14 * blk_rms;
        let blk_dur = (VIDEO_BLOCK_SIZE as f32) / (SAMPLE_RATE as f32);
        if blk_rms < 0.0014 { self.silence_timer_s += blk_dur; } else { self.silence_timer_s = 0.0; }
        let target_gate = if self.silence_timer_s > 0.55 { 0.0 } else { 1.0 };
        self.gate_gain += (target_gate - self.gate_gain) * if target_gate > self.gate_gain { 0.18 } else { 0.06 };

        let mut rms7 = [0.0f32; 7];
        for c in 0..7 {
            let s: f32 = ch7[c].iter().map(|&v| v * v).sum();
            rms7[c] = (s / VIDEO_BLOCK_SIZE as f32 + 1e-10).sqrt();
        }
        let raw_radar = [
            rms7[0], rms7[2], rms7[1], rms7[4], rms7[6], rms7[5], rms7[3],
            (0.5 * (rms7[5] + rms7[6]) + ht_gain * 0.6 + self.flash_env * 0.25),
        ];
        for k in 0..8 {
            let vis = ((raw_radar[k] * 18.0).ln_1p() / 2.6).clamp(0.0, 1.0);
            self.radar[k] = 0.72 * self.radar[k] + 0.28 * vis;
        }
        self.peak_l = blk_pk_l.max(self.peak_l * 0.85);
        self.peak_r = blk_pk_r.max(self.peak_r * 0.85);
    }
}

/// Mathematical Sample-Exact Verification of our Non-Uniform Partitioned Full 107 ms HeSuVi Convolver!
/// Verifies Head (`0..2047`) + Staggered Tail (`2048..5119`) matches exact impulse response with < 1e-4 error!
pub fn self_test_nupols_exactness() -> String {
    let mut bank = HrirBank {
        ir_len: 5120,
        ch_l: std::array::from_fn(|_| vec![0.0f32; 5120]),
        ch_r: std::array::from_fn(|_| vec![0.0f32; 5120]),
    };
    // Plant deterministic impulses across head AND all 3 staggered tail partitions!
    let taps = [4usize, 300, 1020, 1800, 2048, 2600, 3072, 4096, 4850];
    for (k, &t) in taps.iter().enumerate() {
        bank.ch_l[0][t] = 0.8 / (1.0 + 0.15 * k as f32);
        bank.ch_r[0][t] = 0.6 / (1.0 + 0.15 * k as f32);
    }
    let mut conv = FullHesuvi7ChConvolver::new("Built-in Cinema HRTF");
    conv.load_from_bank(&bank, "ImpulseVerify");

    // Feed unit impulse at sample 0 into channel 0, run 21 blocks (5376 samples)
    let mut out_full_l = vec![0.0f32; 21 * VIDEO_BLOCK_SIZE];
    for blk in 0..21 {
        let mut x7 = [[0.0f32; VIDEO_BLOCK_SIZE]; 7];
        if blk == 0 { x7[0][0] = 1.0; }
        let mut ol = [0.0f32; VIDEO_BLOCK_SIZE];
        let mut or = [0.0f32; VIDEO_BLOCK_SIZE];
        conv.process_block(&x7, 1.0, &mut ol, &mut or);
        out_full_l[blk * VIDEO_BLOCK_SIZE..(blk + 1) * VIDEO_BLOCK_SIZE].copy_from_slice(&ol);
    }
    // Note: load_from_bank strips lead_trim = 4 - 2 = 2 samples and unity-normalizes
    let scale = out_full_l[2] / bank.ch_l[0][4];
    let mut max_err = 0.0f32;
    for &t in &taps {
        let got = out_full_l[t - 2];
        let exp = bank.ch_l[0][t] * scale;
        max_err = max_err.max((got - exp).abs());
    }
    format!(
        "NUPOLS 107ms SAMPLE-EXACT CHECK        : max_err={max_err:.2e} across {} taps (head+3 staggered tails) {}",
        conv.loaded_taps,
        if max_err < 1e-4 { "[EXACT PASS]" } else { "[WARN]" }
    )
}
