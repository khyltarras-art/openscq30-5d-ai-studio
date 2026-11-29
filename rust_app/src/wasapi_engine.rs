//! Pure Native Windows COM WASAPI Engine (Zero PortAudio / Zero C DLLs!).
//!
//! Includes:
//! - IMMDeviceEnumerator endpoint discovery (CABLE Input, Steam Streaming Speakers, R50i NC)
//! - Native IPolicyConfig::SetDefaultEndpoint auto-router with guaranteed restore on Drop/Stop
//! - Real-Time WASAPI Loopback (with silent keepalive) -> Dual-Neural 5D AI DSP -> Render
//!   (supports both 2ch AND 8ch endpoints like BT Sync Fix R50i NC via GetMixFormat!)
//! - Built-in 7.1 + 5D Positional Sweep & Personal Head-Fit Test
//! - Pure-Rust `symphonia` Audio File Audition Player (WAV / MP3 / FLAC / OGG / M4A)
//! - Native 8-Channel 7.1 APO Peak Verification (IAudioMeterInformation) for Tab 5!

use crate::audio_ai::{BLOCK_SIZE, SAMPLE_RATE};
use crate::autoeq::AutoEqProfile;
use crate::head_track::SharedHeadTrack;
use crate::hrtf_vss::{resample_linear_channel, HrirBank, Spatial5DProcessor, SpatialParams, TelemetrySnapshot};
use crate::video_mode::{FullHesuvi7ChConvolver, VideoModeDsp, VideoModeParams, VisualFrameState, VIDEO_BLOCK_SIZE};
use crate::vision_objects::SharedAudioVisionBridge;
use std::f32::consts::PI;
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use windows::core::{GUID, HRESULT, HSTRING, PCSTR, PCWSTR};
use windows::Win32::Foundation::{FreeLibrary, HANDLE, HMODULE};
use windows::Win32::Media::Audio::Endpoints::{IAudioEndpointVolume, IAudioMeterInformation};
use windows::Win32::Media::Audio::{
    eMultimedia, eRender, IAudioCaptureClient, IAudioClient, IAudioRenderClient,
    IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator, AUDCLNT_SHAREMODE_SHARED,
    AUDCLNT_STREAMFLAGS_LOOPBACK, DEVICE_STATE_ACTIVE, WAVEFORMATEX,
};
use windows::Win32::System::Com::StructuredStorage::PropVariantToStringAlloc;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CLSCTX_ALL, COINIT_MULTITHREADED, STGM_READ,
};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::Win32::System::Threading::{
    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL,
};
use windows::Win32::UI::Shell::PropertiesSystem::PROPERTYKEY;

/// RAII Guard: activates 1 ms Windows multimedia timer resolution (`timeBeginPeriod(1)`) +
/// MMCSS `"Pro Audio"` real-time thread scheduling (`AvSetMmThreadCharacteristicsW`) so
/// Ensures `sleep(1 ms)` actually sleeps 1 ms instead of Windows' default 15.6 ms — eliminating audio jitter!
struct ProAudioThreadGuard {
    winmm: HMODULE,
    end_period: Option<unsafe extern "system" fn(u32) -> u32>,
    avrt: HMODULE,
    avrt_handle: HANDLE,
    revert_avrt: Option<unsafe extern "system" fn(HANDLE) -> i32>,
}

impl ProAudioThreadGuard {
    unsafe fn enter() -> Self {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);

        let mut winmm = HMODULE::default();
        let mut end_period = None;
        let w_dll = HSTRING::from("winmm.dll");
        if let Ok(m) = LoadLibraryW(PCWSTR(w_dll.as_ptr())) {
            winmm = m;
            if let Some(f) = GetProcAddress(m, PCSTR(b"timeBeginPeriod\0".as_ptr())) {
                let begin: unsafe extern "system" fn(u32) -> u32 = std::mem::transmute(f);
                begin(1);
            }
            if let Some(f) = GetProcAddress(m, PCSTR(b"timeEndPeriod\0".as_ptr())) {
                end_period = Some(std::mem::transmute(f));
            }
        }

        let mut avrt = HMODULE::default();
        let mut avrt_handle = HANDLE::default();
        let mut revert_avrt = None;
        let a_dll = HSTRING::from("avrt.dll");
        if let Ok(m) = LoadLibraryW(PCWSTR(a_dll.as_ptr())) {
            avrt = m;
            if let Some(f) = GetProcAddress(m, PCSTR(b"AvSetMmThreadCharacteristicsW\0".as_ptr())) {
                let set_mm: unsafe extern "system" fn(PCWSTR, *mut u32) -> HANDLE = std::mem::transmute(f);
                let task = HSTRING::from("Pro Audio");
                let mut idx = 0u32;
                avrt_handle = set_mm(PCWSTR(task.as_ptr()), &mut idx);
            }
            if let Some(f) = GetProcAddress(m, PCSTR(b"AvRevertMmThreadCharacteristics\0".as_ptr())) {
                revert_avrt = Some(std::mem::transmute(f));
            }
        }

        Self { winmm, end_period, avrt, avrt_handle, revert_avrt }
    }
}

impl Drop for ProAudioThreadGuard {
    fn drop(&mut self) {
        unsafe {
            if let Some(rev) = self.revert_avrt {
                if !self.avrt_handle.0.is_null() {
                    rev(self.avrt_handle);
                }
            }
            if !self.avrt.0.is_null() {
                let _ = FreeLibrary(self.avrt);
            }
            if let Some(end_p) = self.end_period {
                end_p(1);
            }
            if !self.winmm.0.is_null() {
                let _ = FreeLibrary(self.winmm);
            }
        }
    }
}

const PKEY_DEVICE_FRIENDLY_NAME: PROPERTYKEY = PROPERTYKEY {
    fmtid: GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0),
    pid: 14,
};

// ==============================================================================
// NATIVE WINDOWS IPolicyConfig::SetDefaultEndpoint (Zero Admin!)
// ==============================================================================
const CLSID_POLICY_CONFIG: GUID = GUID::from_u128(0x870af99c_171d_4f9e_af0d_e63df40c2bc9);
const IID_POLICY_CONFIG: GUID = GUID::from_u128(0xf8679f50_850a_41cf_9c72_430f290290c8);

#[repr(C)]
struct IPolicyConfigVtbl {
    query_interface: unsafe extern "system" fn(*mut std::ffi::c_void, *const GUID, *mut *mut std::ffi::c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    _pad: [*const std::ffi::c_void; 10], // slots 3..12
    set_default_endpoint: unsafe extern "system" fn(*mut std::ffi::c_void, PCWSTR, i32) -> HRESULT,
}

#[repr(C)]
struct IPolicyConfigRaw {
    vtbl: *const IPolicyConfigVtbl,
}

fn com_init() {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
    }
}

pub fn set_default_playback_endpoint(endpoint_id: &str) -> bool {
    if endpoint_id.is_empty() { return false; }
    com_init();
    unsafe {
        let raw_unk: windows::core::IUnknown = match CoCreateInstance(&CLSID_POLICY_CONFIG, None, CLSCTX_ALL) {
            Ok(u) => u,
            Err(_) => return false,
        };
        let mut pc_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let hr = windows::core::Interface::query(&raw_unk, &IID_POLICY_CONFIG, &mut pc_ptr);
        if hr.is_err() || pc_ptr.is_null() {
            return false;
        }
        let pc = pc_ptr as *mut IPolicyConfigRaw;
        let w = HSTRING::from(endpoint_id);
        let hr0 = ((*(*pc).vtbl).set_default_endpoint)(pc_ptr, PCWSTR(w.as_ptr()), 0); // eConsole
        let hr1 = ((*(*pc).vtbl).set_default_endpoint)(pc_ptr, PCWSTR(w.as_ptr()), 1); // eMultimedia
        ((*(*pc).vtbl).release)(pc_ptr);
        hr0.is_ok() && hr1.is_ok()
    }
}

fn device_friendly_name(dev: &IMMDevice) -> String {
    unsafe {
        if let Ok(store) = dev.OpenPropertyStore(STGM_READ) {
            if let Ok(pv) = store.GetValue(&PKEY_DEVICE_FRIENDLY_NAME) {
                if let Ok(pw) = PropVariantToStringAlloc(&pv) {
                    let s = pw.to_string().unwrap_or_default();
                    CoTaskMemFree(Some(pw.0 as *const _));
                    return s;
                }
            }
        }
    }
    "Unknown Audio Device".into()
}

fn device_id(dev: &IMMDevice) -> String {
    unsafe {
        if let Ok(pw) = dev.GetId() {
            let s = pw.to_string().unwrap_or_default();
            CoTaskMemFree(Some(pw.0 as *const _));
            return s;
        }
    }
    String::new()
}

pub fn get_default_playback_id() -> Option<String> {
    com_init();
    unsafe {
        let en: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).ok()?;
        let dev = en.GetDefaultAudioEndpoint(eRender, eMultimedia).ok()?;
        Some(device_id(&dev))
    }
}

fn ensure_unmuted_full_volume(endpoint_id: &str) {
    com_init();
    unsafe {
        if let Ok(en) = CoCreateInstance::<_, IMMDeviceEnumerator>(&MMDeviceEnumerator, None, CLSCTX_ALL) {
            let w = HSTRING::from(endpoint_id);
            if let Ok(dev) = en.GetDevice(PCWSTR(w.as_ptr())) {
                if let Ok(vol) = dev.Activate::<IAudioEndpointVolume>(CLSCTX_ALL, None) {
                    let _ = vol.SetMute(false, std::ptr::null());
                    if let Ok(cur) = vol.GetMasterVolumeLevelScalar() {
                        if cur < 0.85 {
                            let _ = vol.SetMasterVolumeLevelScalar(1.0, std::ptr::null());
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct AudioEndpoint {
    pub id: String,
    pub name: String,
    pub channels: u16,
    #[allow(dead_code)]
    pub sample_rate: u32,
    pub is_virtual_sink: bool,
}

pub fn list_wasapi_endpoints() -> (Vec<AudioEndpoint>, Vec<AudioEndpoint>) {
    com_init();
    let mut all = Vec::new();
    let virtual_kws = ["cable input", "vb-audio", "steam streaming speakers", "voicemeeter", "virtual", "krisp speaker"];

    unsafe {
        if let Ok(en) = CoCreateInstance::<_, IMMDeviceEnumerator>(&MMDeviceEnumerator, None, CLSCTX_ALL) {
            if let Ok(col) = en.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE) {
                let count = col.GetCount().unwrap_or(0);
                for i in 0..count {
                    if let Ok(dev) = col.Item(i) {
                        let name = device_friendly_name(&dev);
                        let id = device_id(&dev);
                        let mut channels = 2u16;
                        let mut sample_rate = 48000u32;
                        if let Ok(ac) = dev.Activate::<IAudioClient>(CLSCTX_ALL, None) {
                            if let Ok(fmt) = ac.GetMixFormat() {
                                if !fmt.is_null() {
                                    channels = (*fmt).nChannels;
                                    sample_rate = (*fmt).nSamplesPerSec;
                                    CoTaskMemFree(Some(fmt as *const _));
                                }
                            }
                        }
                        let low = name.to_lowercase();
                        let is_virt = virtual_kws.iter().any(|k| low.contains(k));
                        all.push(AudioEndpoint { id, name, channels, sample_rate, is_virtual_sink: is_virt });
                    }
                }
            }
        }
    }

    let mut sinks = all.clone();
    sinks.sort_by_key(|d| {
        let low = d.name.to_lowercase();
        let rank = if low.starts_with("cable input") { 0u8 }
            else if low.contains("steam streaming speakers") { 1 }
            else if low.contains("vb-audio") || d.is_virtual_sink { 2 }
            else { 3 };
        (rank, low)
    });

    let def_id = get_default_playback_id().unwrap_or_default();
    let mut outs = all;
    outs.sort_by_key(|d| {
        let low = d.name.to_lowercase();
        let is_hf = low.contains("hands-free");
        let rank = if low.contains("r50i") && !is_hf {
            0u8
        } else if low.contains("soundcore") && !is_hf {
            1
        } else if !def_id.is_empty() && d.id == def_id && !d.is_virtual_sink && !is_hf {
            2
        } else if !d.is_virtual_sink && !is_hf {
            3
        } else {
            4
        };
        (rank, low)
    });

    (sinks, outs)
}

// ==============================================================================
// SHARED ENGINE STATE & LIVE WASAPI ENGINE
// ==============================================================================
#[derive(Clone, Debug)]
pub enum CalibrationTestKind {
    BlindHesuviShootout(Vec<String>), // #5A: Blind A/B/C/D/E/F live 360° shootout using real 107 ms HeSuVi!
    FrontBackResolver,                // #5B: Alternating FRONT (0°) vs REAR (180°) pinna & head-size resolver!
    SealAndBalance,                   // #5C: 60 Hz ear-tip ANC seal pulse + 1 kHz centered L/R balance check!
    LipSyncClap,                      // #5C: 1 Hz visual flash + acoustic clap lip-sync check!
}

pub struct SharedDspState {
    pub params: Mutex<SpatialParams>,
    pub pending_hrir: Mutex<Option<HrirBank>>,
    pub autoeq_profile: Mutex<AutoEqProfile>,
    pub head_track: Arc<SharedHeadTrack>,
    pub telemetry: Mutex<TelemetrySnapshot>,
    pub video_params: Mutex<VideoModeParams>,
    pub visual_state: Arc<Mutex<VisualFrameState>>,
    pub av_bridge: Arc<SharedAudioVisionBridge>,
    pub test_label: Mutex<String>,
    pub status_text: Mutex<String>,
    pub cal_blind_slot: AtomicUsize,
    pub cal_clap_seq: AtomicU32,
    pub cal_phase_label: Mutex<String>,
}

impl SharedDspState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            params: Mutex::new(SpatialParams::default()),
            pending_hrir: Mutex::new(None),
            autoeq_profile: Mutex::new(AutoEqProfile::default()),
            head_track: SharedHeadTrack::new(),
            telemetry: Mutex::new(TelemetrySnapshot::default()),
            video_params: Mutex::new(VideoModeParams::default()),
            visual_state: Arc::new(Mutex::new(VisualFrameState::default())),
            av_bridge: Arc::new(SharedAudioVisionBridge::new()),
            test_label: Mutex::new(String::new()),
            status_text: Mutex::new("Engine Idle • Pure Native Rust WASAPI Ready".into()),
            cal_blind_slot: AtomicUsize::new(0),
            cal_clap_seq: AtomicU32::new(0),
            cal_phase_label: Mutex::new(String::new()),
        })
    }
}

pub struct LiveAudioEngine {
    pub shared: Arc<SharedDspState>,
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    pub is_live: bool,
    pub is_video_mode: bool,
    pub is_auditioning: bool,
    pub active_out_name: String,
    saved_default_id: Option<String>,
}

impl LiveAudioEngine {
    pub fn new(shared: Arc<SharedDspState>) -> Self {
        Self {
            shared,
            stop_flag: Arc::new(AtomicBool::new(false)),
            worker: None,
            is_live: false,
            is_video_mode: false,
            is_auditioning: false,
            active_out_name: String::new(),
            saved_default_id: None,
        }
    }

    pub fn is_active(&self) -> bool {
        if let Some(h) = &self.worker {
            !h.is_finished()
        } else {
            false
        }
    }

    pub fn poll_finished(&mut self) {
        if let Some(h) = &self.worker {
            if h.is_finished() {
                if let Some(handle) = self.worker.take() {
                    let _ = handle.join();
                }
                self.is_live = false;
                self.is_auditioning = false;
                if let Some(prev) = self.saved_default_id.take() {
                    set_default_playback_endpoint(&prev);
                }
            }
        }
    }

    pub fn stop_all(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        self.shared.av_bridge.set_inactive();
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        if let Some(prev) = self.saved_default_id.take() {
            set_default_playback_endpoint(&prev);
            if let Ok(mut st) = self.shared.status_text.lock() {
                *st = "Stopped (Windows default device restored)".into();
            }
        }
        if let Ok(mut tl) = self.shared.test_label.lock() {
            tl.clear();
        }
        if let Ok(mut pl) = self.shared.cal_phase_label.lock() {
            pl.clear();
        }
        self.is_live = false;
        self.is_video_mode = false;
        self.is_auditioning = false;
        self.active_out_name.clear();
    }

    pub fn start_live(&mut self, sink: &AudioEndpoint, output: &AudioEndpoint, auto_route: bool, low_latency_video: bool) -> Result<String, String> {
        self.stop_all();
        if sink.id == output.id {
            return Err("Capture Sink and Output Headset cannot be the same device (would cause echo/feedback). Pick CABLE Input or Steam Streaming Speakers as Sink, and Soundcore R50i NC as Output.".into());
        }

        if auto_route {
            if let Some(cur) = get_default_playback_id() {
                if cur != sink.id {
                    self.saved_default_id = Some(cur);
                }
            }
            ensure_unmuted_full_volume(&sink.id);
            set_default_playback_endpoint(&sink.id);
            std::thread::sleep(Duration::from_millis(80));
        }

        self.stop_flag.store(false, Ordering::SeqCst);
        let flag = self.stop_flag.clone();
        let shared = self.shared.clone();
        let sink_id = sink.id.clone();
        let out_id = output.id.clone();
        let out_name = output.name.clone();
        let ch_tag = if low_latency_video {
            "VIDEO SYNC (0 ms DSP)"
        } else if sink.channels >= 8 {
            "7.1 (8ch)"
        } else if sink.channels >= 6 {
            "5.1 (6ch)"
        } else {
            "Stereo -> 5D AI"
        };
        let msg = format!("LIVE • {ch_tag} → {out_name}");
        if let Ok(mut st) = shared.status_text.lock() { *st = msg.clone(); }

        let handle = std::thread::Builder::new()
            .name(if low_latency_video { "Rust-VideoSync-WASAPI".into() } else { "Rust-5D-WASAPI".into() })
            .spawn(move || {
                let res = if low_latency_video {
                    run_wasapi_video_sync_loop(&sink_id, &out_id, &shared, &flag)
                } else {
                    run_wasapi_live_loop(&sink_id, &out_id, &shared, &flag)
                };
                if let Err(e) = res {
                    if let Ok(mut st) = shared.status_text.lock() {
                        *st = format!("WASAPI error: {e}");
                    }
                }
            })
            .map_err(|e| e.to_string())?;

        self.worker = Some(handle);
        self.is_live = true;
        self.is_video_mode = low_latency_video;
        self.is_auditioning = false;
        self.active_out_name = output.name.clone();
        Ok(msg)
    }

    pub fn start_calibration_test(
        &mut self,
        output: &AudioEndpoint,
        kind: CalibrationTestKind,
    ) -> Result<String, String> {
        self.stop_all();
        self.stop_flag.store(false, Ordering::SeqCst);
        let flag = self.stop_flag.clone();
        let shared = self.shared.clone();
        let out_id = output.id.clone();
        let label = match &kind {
            CalibrationTestKind::BlindHesuviShootout(_) => "Blind Top-6 HeSuVi 360° Shootout",
            CalibrationTestKind::FrontBackResolver => "Front vs. Back Pinna Resolver",
            CalibrationTestKind::SealAndBalance => "Ear-Tip Seal & L/R Balance Check",
            CalibrationTestKind::LipSyncClap => "Visual + Audio Lip-Sync Clap Check",
        };
        let msg = format!("{label} running on {}", output.name);
        let handle = std::thread::Builder::new()
            .name("Rust-EarCalibration".into())
            .spawn(move || {
                let _ = run_calibration_worker(&out_id, &shared, &flag, kind);
            })
            .map_err(|e| e.to_string())?;
        self.worker = Some(handle);
        self.is_auditioning = true;
        self.active_out_name = output.name.clone();
        Ok(msg)
    }

    pub fn start_channel_sweep(&mut self, output: &AudioEndpoint) -> Result<String, String> {
        self.stop_all();
        self.stop_flag.store(false, Ordering::SeqCst);
        let flag = self.stop_flag.clone();
        let shared = self.shared.clone();
        let out_id = output.id.clone();
        let msg = format!("Running 7.1 + 5D Sweep on {}", output.name);
        let handle = std::thread::Builder::new()
            .name("Rust-71-Sweep".into())
            .spawn(move || {
                let _ = run_sweep_or_fit_worker(&out_id, &shared, &flag, false);
            })
            .map_err(|e| e.to_string())?;
        self.worker = Some(handle);
        self.is_auditioning = true;
        self.active_out_name = output.name.clone();
        Ok(msg)
    }

    pub fn start_head_fit_test(&mut self, output: &AudioEndpoint) -> Result<String, String> {
        self.stop_all();
        self.stop_flag.store(false, Ordering::SeqCst);
        let flag = self.stop_flag.clone();
        let shared = self.shared.clone();
        let out_id = output.id.clone();
        let msg = format!("Testing Personal Head-Size / Pinna Fit on {}", output.name);
        let handle = std::thread::Builder::new()
            .name("Rust-HeadFit".into())
            .spawn(move || {
                let _ = run_sweep_or_fit_worker(&out_id, &shared, &flag, true);
            })
            .map_err(|e| e.to_string())?;
        self.worker = Some(handle);
        self.is_auditioning = true;
        self.active_out_name = output.name.clone();
        Ok(msg)
    }

    pub fn play_audio_file(&mut self, path: PathBuf, output: &AudioEndpoint) -> Result<String, String> {
        self.stop_all();
        self.stop_flag.store(false, Ordering::SeqCst);
        let flag = self.stop_flag.clone();
        let shared = self.shared.clone();
        let out_id = output.id.clone();
        let fname = path.file_name().unwrap_or_default().to_string_lossy().to_string();
        let msg = format!("Auditioning '{fname}' -> {}", output.name);
        let handle = std::thread::Builder::new()
            .name("Rust-FileAudition".into())
            .spawn(move || {
                if let Err(e) = run_file_audition_worker(&path, &out_id, &shared, &flag) {
                    if let Ok(mut st) = shared.status_text.lock() {
                        *st = format!("File audition error: {e}");
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        self.worker = Some(handle);
        self.is_auditioning = true;
        self.active_out_name = output.name.clone();
        Ok(msg)
    }
}

impl Drop for LiveAudioEngine {
    fn drop(&mut self) {
        self.stop_all();
    }
}

// ==============================================================================
// WASAPI STREAM HELPERS
// ==============================================================================
unsafe fn open_render_client(dev: &IMMDevice, buf_ms: i64) -> Result<(IAudioClient, IAudioRenderClient, u16, u32, u32), String> {
    let ac: IAudioClient = dev.Activate(CLSCTX_ALL, None).map_err(|e| format!("Activate render: {e}"))?;
    let fmt_ptr: *mut WAVEFORMATEX = ac.GetMixFormat().map_err(|e| format!("GetMixFormat: {e}"))?;
    let ch = (*fmt_ptr).nChannels;
    let sr = (*fmt_ptr).nSamplesPerSec;
    let hns = buf_ms * 10_000;
    let hr = ac.Initialize(AUDCLNT_SHAREMODE_SHARED, 0, hns, 0, fmt_ptr, None);
    CoTaskMemFree(Some(fmt_ptr as *const _));
    hr.map_err(|e| format!("Init render: {e}"))?;
    let buf_frames = ac.GetBufferSize().map_err(|e| format!("GetBufferSize: {e}"))?;
    let rc: IAudioRenderClient = ac.GetService().map_err(|e| format!("GetService render: {e}"))?;
    Ok((ac, rc, ch, sr, buf_frames))
}

unsafe fn open_loopback_client(dev: &IMMDevice, buf_ms: i64) -> Result<(IAudioClient, IAudioCaptureClient, u16, u32), String> {
    let ac: IAudioClient = dev.Activate(CLSCTX_ALL, None).map_err(|e| format!("Activate loopback: {e}"))?;
    let fmt_ptr: *mut WAVEFORMATEX = ac.GetMixFormat().map_err(|e| format!("GetMixFormat lb: {e}"))?;
    let ch = (*fmt_ptr).nChannels;
    let sr = (*fmt_ptr).nSamplesPerSec;
    let hns = buf_ms * 10_000;
    let hr = ac.Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, hns, 0, fmt_ptr, None);
    CoTaskMemFree(Some(fmt_ptr as *const _));
    hr.map_err(|e| format!("Init loopback: {e}"))?;
    let cc: IAudioCaptureClient = ac.GetService().map_err(|e| format!("GetService cap: {e}"))?;
    Ok((ac, cc, ch, sr))
}

unsafe fn write_stereo_to_render(
    ac: &IAudioClient,
    rc: &IAudioRenderClient,
    out_ch: usize,
    buf_frames: u32,
    stereo_interleaved: &[f32],
    stop: &AtomicBool,
) {
    let total_frames = stereo_interleaved.len() / 2;
    let mut written = 0usize;
    while written < total_frames && !stop.load(Ordering::Relaxed) {
        let pad = ac.GetCurrentPadding().unwrap_or(buf_frames);
        let avail = buf_frames.saturating_sub(pad) as usize;
        if avail == 0 {
            std::thread::sleep(Duration::from_millis(2));
            continue;
        }
        let n = avail.min(total_frames - written);
        if let Ok(ptr) = rc.GetBuffer(n as u32) {
            let dst = std::slice::from_raw_parts_mut(ptr as *mut f32, n * out_ch);
            if out_ch == 2 {
                dst.copy_from_slice(&stereo_interleaved[written * 2..(written + n) * 2]);
            } else {
                dst.fill(0.0);
                for i in 0..n {
                    dst[i * out_ch] = stereo_interleaved[(written + i) * 2];
                    if out_ch > 1 {
                        dst[i * out_ch + 1] = stereo_interleaved[(written + i) * 2 + 1];
                    }
                }
            }
            let _ = rc.ReleaseBuffer(n as u32, 0);
            written += n;
        } else {
            break;
        }
    }
}

/// Ultra-Fast Polyphase 16-Tap Blackman-Windowed Sinc Anti-Aliasing Resampler (`192/96/44.1 kHz <-> 48 kHz`).
/// Precomputes a 256-phase `16 KB` L1-resident LUT ONCE in `new()` -> ZERO `sin/cos` calls on the audio thread!
struct SincResampler {
    ch: usize,
    ratio: f64,                   // in_sr / out_sr
    pos: f64,                     // fractional cursor in `hist` frames
    hist: Vec<f32>,               // interleaved ring history
    table: Box<[[f32; 16]; 256]>, // 256 fractional phases x 16 taps (16 KB, zero runtime trig!)
}

impl SincResampler {
    const TAPS: usize = 16;
    const HALF: isize = 8; // taps cover [-7 .. +8] around floor(pos)
    const PHASES: usize = 256;

    fn new(ch: usize, orig_sr: u32, target_sr: u32) -> Self {
        let ratio = (orig_sr.max(1) as f64) / (target_sr.max(1) as f64);
        let cutoff = if ratio > 1.0 {
            (0.92 / (ratio as f32)).clamp(0.05, 0.96)
        } else {
            0.96f32
        };
        let taps_f = Self::TAPS as f32;
        let mut table = Box::new([[0.0f32; Self::TAPS]; Self::PHASES]);
        for p in 0..Self::PHASES {
            let frac = (p as f32) / (Self::PHASES as f32);
            let mut wsum = 0.0f32;
            for k in 0..Self::TAPS {
                let offset = (k as isize) - (Self::HALF - 1); // -7 .. +8
                let x = (offset as f32) - frac;
                let sinc = if x.abs() < 1e-5 {
                    cutoff
                } else {
                    let px = PI * cutoff * x;
                    px.sin() / (PI * x)
                };
                let u = ((k as f32) + 0.5 - frac) / taps_f;
                let win = if (0.0..=1.0).contains(&u) {
                    0.42 - 0.5 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos()
                } else {
                    0.0
                };
                let w = sinc * win;
                table[p][k] = w;
                wsum += w;
            }
            let inv_sum = if wsum.abs() > 1e-6 { 1.0 / wsum } else { 1.0 };
            for k in 0..Self::TAPS {
                table[p][k] *= inv_sum;
            }
        }
        Self {
            ch: ch.max(1),
            ratio,
            pos: Self::HALF as f64,
            hist: vec![0.0f32; (Self::HALF as usize) * ch.max(1)],
            table,
        }
    }

    fn process_zeros(&mut self, n_in_frames: usize, out: &mut Vec<f32>) {
        if n_in_frames == 0 {
            return;
        }
        let prev_len = self.hist.len();
        self.hist.resize(prev_len + n_in_frames * self.ch, 0.0);
        self.process_internal(out);
    }

    fn process(&mut self, src: &[f32], out: &mut Vec<f32>) {
        if src.is_empty() {
            return;
        }
        self.hist.extend_from_slice(src);
        self.process_internal(out);
    }

    fn process_internal(&mut self, out: &mut Vec<f32>) {
        let ch = self.ch;
        let total_frames = self.hist.len() / ch;
        let max_pos = (total_frames as isize) - Self::HALF;
        if max_pos <= 0 {
            return;
        }
        let max_pos_f = max_pos as f64;

        while self.pos < max_pos_f {
            let base = self.pos.floor() as isize;
            let frac = (self.pos - (base as f64)) as f32;
            let phase = ((frac * (Self::PHASES as f32)).round() as usize).min(Self::PHASES - 1);
            let weights = &self.table[phase];
            let first_frame = (base - (Self::HALF - 1)) as usize;

            if ch == 2 {
                let mut acc_l = 0.0f32;
                let mut acc_r = 0.0f32;
                let base_idx = first_frame * 2;
                for k in 0..Self::TAPS {
                    let w = weights[k];
                    let s_off = base_idx + k * 2;
                    acc_l += self.hist[s_off] * w;
                    acc_r += self.hist[s_off + 1] * w;
                }
                out.push(acc_l);
                out.push(acc_r);
            } else {
                let out_base = out.len();
                out.resize(out_base + ch, 0.0);
                for k in 0..Self::TAPS {
                    let w = weights[k];
                    let s_off = (first_frame + k) * ch;
                    for c in 0..ch {
                        out[out_base + c] += self.hist[s_off + c] * w;
                    }
                }
            }
            self.pos += self.ratio;
        }

        // Discard already-consumed frames while keeping `HALF` frames of left history!
        let keep_start = (self.pos.floor() as isize - Self::HALF).max(0) as usize;
        if keep_start > 0 {
            self.hist.drain(0..keep_start * ch);
            self.pos -= keep_start as f64;
        }
    }
}

fn resample_interleaved(src: &[f32], ch: usize, orig_sr: u32, target_sr: u32) -> Vec<f32> {
    if orig_sr == target_sr || src.is_empty() {
        return src.to_vec();
    }
    let mut rs = SincResampler::new(ch, orig_sr, target_sr);
    let mut out = Vec::with_capacity(((src.len() as f64) * (target_sr as f64) / (orig_sr as f64)).ceil() as usize + ch * 4);
    rs.process(src, &mut out);
    out
}

fn run_wasapi_live_loop(
    sink_id: &str,
    out_id: &str,
    shared: &Arc<SharedDspState>,
    stop: &Arc<AtomicBool>,
) -> Result<(), String> {
    com_init();
    unsafe {
        let _pro_guard = ProAudioThreadGuard::enter();
        let en: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
            .map_err(|e| format!("IMMDeviceEnumerator: {e}"))?;
        let sink_w = HSTRING::from(sink_id);
        let out_w = HSTRING::from(out_id);
        let sink_dev = en.GetDevice(PCWSTR(sink_w.as_ptr())).map_err(|e| format!("GetDevice sink: {e}"))?;
        let out_dev = en.GetDevice(PCWSTR(out_w.as_ptr())).map_err(|e| format!("GetDevice out: {e}"))?;

        // 1. Silent keepalive stream on virtual sink (prevents WASAPI loopback clock stalls!)
        let (ka_ac, ka_rc, ka_ch, _ka_sr, ka_buf) = open_render_client(&sink_dev, 50)?;
        // 2. Loopback capture on virtual sink
        let (lb_ac, lb_cc, cap_ch, cap_sr) = open_loopback_client(&sink_dev, 50)?;
        // 3. Render stream on physical output headset (80 ms ring buffer for rock-solid Bluetooth A2DP!)
        let (out_ac, out_rc, out_ch, out_sr, out_buf) = open_render_client(&out_dev, 80)?;

        // Pre-fill silence on keepalive + 18 ms Bluetooth cushion on output BEFORE Start() -> zero startup clicks!
        if let Ok(p) = ka_rc.GetBuffer(ka_buf) {
            std::ptr::write_bytes(p, 0, (ka_buf as usize) * (ka_ch as usize) * 4);
            let _ = ka_rc.ReleaseBuffer(ka_buf, 0);
        }
        let prime_frames = ((out_sr as usize * 18) / 1000).min(out_buf as usize / 2) as u32;
        if prime_frames > 0 {
            if let Ok(p) = out_rc.GetBuffer(prime_frames) {
                std::ptr::write_bytes(p, 0, (prime_frames as usize) * (out_ch as usize) * 4);
                let _ = out_rc.ReleaseBuffer(prime_frames, 0);
            }
        }
        ka_ac.Start().map_err(|e| format!("ka Start: {e}"))?;
        lb_ac.Start().map_err(|e| format!("lb Start: {e}"))?;
        out_ac.Start().map_err(|e| format!("out Start: {e}"))?;

        let mut proc = Spatial5DProcessor::new();
        let mut cap_rs = SincResampler::new(cap_ch as usize, cap_sr, SAMPLE_RATE as u32);
        let mut out_rs = SincResampler::new(2, SAMPLE_RATE as u32, out_sr);
        let mut out_rs_buf: Vec<f32> = Vec::with_capacity(BLOCK_SIZE * 4);
        let mut drift_buf: Vec<f32> = Vec::with_capacity((BLOCK_SIZE + 4) * 2);
        let mut accum: Vec<f32> = Vec::with_capacity(BLOCK_SIZE * (cap_ch as usize) * 16);
        let mut out_blk = [0.0f32; BLOCK_SIZE * 2];
        let mut tel_div = 0u32;
        let mut underruns = 0u32;
        let mut drift_trims = 0u32;
        let mut buf_fill_ema = 18.0f32;
        let mut started_writing = false;
        let high_pad_frames = ((out_sr as usize * 38) / 1000) as u32; // > 38 ms -> gentle -1 frame trim
        let low_pad_frames = ((out_sr as usize * 12) / 1000) as u32;  // < 12 ms -> gentle +1 frame pad

        while !stop.load(Ordering::Relaxed) {
            // Keep virtual sink clock alive with zero packets
            let ka_pad = ka_ac.GetCurrentPadding().unwrap_or(ka_buf);
            let ka_avail = ka_buf.saturating_sub(ka_pad);
            if ka_avail >= 256 {
                if let Ok(ptr) = ka_rc.GetBuffer(ka_avail) {
                    std::ptr::write_bytes(ptr, 0, (ka_avail as usize) * (ka_ch as usize) * 4);
                    let _ = ka_rc.ReleaseBuffer(ka_avail, 0);
                }
            }

            // Drain all captured loopback packets
            let mut got_packet = false;
            loop {
                let pkt = lb_cc.GetNextPacketSize().unwrap_or(0);
                if pkt == 0 { break; }
                got_packet = true;
                let mut data_ptr: *mut u8 = std::ptr::null_mut();
                let mut num_frames = 0u32;
                let mut flags = 0u32;
                if lb_cc.GetBuffer(&mut data_ptr, &mut num_frames, &mut flags, None, None).is_ok() {
                    let nf = num_frames as usize;
                    let ch = cap_ch as usize;
                    if (flags & 0x2) != 0 || data_ptr.is_null() {
                        // AUDCLNT_BUFFERFLAGS_SILENT: flush cleanly through resampler when cap_sr != 48 kHz!
                        if cap_sr == SAMPLE_RATE as u32 {
                            accum.resize(accum.len() + nf * ch, 0.0);
                        } else {
                            cap_rs.process_zeros(nf, &mut accum);
                        }
                    } else {
                        let slice = std::slice::from_raw_parts(data_ptr as *const f32, nf * ch);
                        if cap_sr == SAMPLE_RATE as u32 {
                            accum.extend_from_slice(slice);
                        } else {
                            cap_rs.process(slice, &mut accum);
                        }
                    }
                    let _ = lb_cc.ReleaseBuffer(num_frames);
                } else {
                    break;
                }
            }

            // Non-blocking parameter, AutoEq, Head-Tracking & HRIR/SOFA sync (audio thread NEVER stalls!)
            let pending_hrir = shared.pending_hrir.try_lock().ok().and_then(|mut g| g.take());
            if let Ok(p) = shared.params.try_lock() {
                proc.sync_params(&p, pending_hrir);
            } else if let Some(bank) = pending_hrir {
                if let Ok(mut g) = shared.pending_hrir.try_lock() {
                    *g = Some(bank);
                }
            }
            if let Ok(aeq) = shared.autoeq_profile.try_lock() {
                proc.set_autoeq_profile(&aeq);
            }
            let (ht_yaw, ht_pitch) = shared.head_track.read_audio_angles();
            proc.set_head_pose(ht_yaw, ht_pitch);

            // Process exact BLOCK_SIZE frames; only drop backlog on extreme OS sleep stalls (> 210 ms)
            let blk_samples = BLOCK_SIZE * (cap_ch as usize);
            if accum.len() > blk_samples * 20 {
                let drop_n = accum.len() - blk_samples * 2;
                accum.drain(0..drop_n);
            }

            while accum.len() >= blk_samples && !stop.load(Ordering::Relaxed) {
                let t0 = Instant::now();
                proc.process_interleaved(&accum[..blk_samples], cap_ch as usize, &mut out_blk);
                let dt_ms = t0.elapsed().as_secs_f32() * 1000.0;
                proc.dsp_ms = 0.85 * proc.dsp_ms + 0.15 * dt_ms;
                accum.drain(0..blk_samples);

                let cur_pad = out_ac.GetCurrentPadding().unwrap_or(0);
                if started_writing && cur_pad == 0 {
                    underruns = underruns.saturating_add(1);
                }
                let fill_ms = (cur_pad as f32) * 1000.0 / (out_sr.max(1) as f32);
                buf_fill_ema = 0.85 * buf_fill_ema + 0.15 * fill_ms;

                // Click-free ±1-sample adaptive drift governor prevents Bluetooth clock-drift tearing!
                drift_buf.clear();
                if cur_pad > high_pad_frames {
                    drift_trims = drift_trims.saturating_add(1);
                    let n = BLOCK_SIZE - 1;
                    let ratio = (BLOCK_SIZE - 1) as f32 / (n - 1) as f32;
                    for j in 0..n {
                        let pos = j as f32 * ratio;
                        let idx = (pos as usize).min(BLOCK_SIZE - 2);
                        let frac = pos - idx as f32;
                        drift_buf.push(out_blk[idx * 2] * (1.0 - frac) + out_blk[(idx + 1) * 2] * frac);
                        drift_buf.push(out_blk[idx * 2 + 1] * (1.0 - frac) + out_blk[(idx + 1) * 2 + 1] * frac);
                    }
                } else if cur_pad < low_pad_frames {
                    drift_trims = drift_trims.saturating_add(1);
                    let n = BLOCK_SIZE + 1;
                    let ratio = (BLOCK_SIZE - 1) as f32 / (n - 1) as f32;
                    for j in 0..n {
                        let pos = j as f32 * ratio;
                        let idx = (pos as usize).min(BLOCK_SIZE - 2);
                        let frac = pos - idx as f32;
                        drift_buf.push(out_blk[idx * 2] * (1.0 - frac) + out_blk[(idx + 1) * 2] * frac);
                        drift_buf.push(out_blk[idx * 2 + 1] * (1.0 - frac) + out_blk[(idx + 1) * 2 + 1] * frac);
                    }
                } else {
                    drift_buf.extend_from_slice(&out_blk);
                }

                if out_sr == SAMPLE_RATE as u32 {
                    write_stereo_to_render(&out_ac, &out_rc, out_ch as usize, out_buf, &drift_buf, stop);
                } else {
                    out_rs_buf.clear();
                    out_rs.process(&drift_buf, &mut out_rs_buf);
                    write_stereo_to_render(&out_ac, &out_rc, out_ch as usize, out_buf, &out_rs_buf, stop);
                }
                started_writing = true;

                tel_div = tel_div.wrapping_add(1);
                if tel_div % 2 == 0 {
                    if let Ok(mut t) = shared.telemetry.try_lock() {
                        let mut snap = proc.snapshot();
                        snap.buf_fill_ms = buf_fill_ema;
                        snap.drift_trims = drift_trims;
                        snap.underruns = underruns;
                        *t = snap;
                    }
                }
            }

            if !got_packet {
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        let _ = lb_ac.Stop();
        let _ = out_ac.Stop();
        let _ = ka_ac.Stop();
    }
    Ok(())
}

/// JITTER-FREE LOW-LATENCY HeSuVi VIDEO SYNC LOOP (`256`-sample = `5.33 ms` frames, real HeSuVi 7.1
/// early binaural HRIR + Predictive Low-CPU Scene Router + MMCSS Pro Audio + 1 ms Win32 Timer +
/// Smooth 1-Sample Drift Governor — ZERO packet drops, ZERO Bluetooth underruns, ZERO lip-sync lag!)
fn run_wasapi_video_sync_loop(
    sink_id: &str,
    out_id: &str,
    shared: &Arc<SharedDspState>,
    stop: &Arc<AtomicBool>,
) -> Result<(), String> {
    com_init();
    unsafe {
        let _pro_guard = ProAudioThreadGuard::enter();
        let en: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
            .map_err(|e| format!("IMMDeviceEnumerator: {e}"))?;
        let sink_w = HSTRING::from(sink_id);
        let out_w = HSTRING::from(out_id);
        let sink_dev = en.GetDevice(PCWSTR(sink_w.as_ptr())).map_err(|e| format!("GetDevice sink: {e}"))?;
        let out_dev = en.GetDevice(PCWSTR(out_w.as_ptr())).map_err(|e| format!("GetDevice out: {e}"))?;

        // Pro-Audio Jitter-Free Buffer Sizing:
        // Large 64 ms render ring prevents ANY Bluetooth A2DP underrun, while our Smooth Drift
        // Governor holds actual fill right at ~18-22 ms (razor-tight lip-sync, zero clicks!).
        let (ka_ac, ka_rc, ka_ch, _ka_sr, ka_buf) = open_render_client(&sink_dev, 50)?;
        let (lb_ac, lb_cc, cap_ch, cap_sr) = open_loopback_client(&sink_dev, 50)?;
        let (out_ac, out_rc, out_ch, out_sr, out_buf) = open_render_client(&out_dev, 64)?;

        if let Ok(p) = ka_rc.GetBuffer(ka_buf) {
            std::ptr::write_bytes(p, 0, (ka_buf as usize) * (ka_ch as usize) * 4);
            let _ = ka_rc.ReleaseBuffer(ka_buf, 0);
        }
        // Pre-prime 16 ms (~768 frames @ 48 kHz) of silence cushion on Bluetooth render BEFORE Start()
        let prime_frames = ((out_sr as usize * 16) / 1000).min(out_buf as usize / 2) as u32;
        if prime_frames > 0 {
            if let Ok(p) = out_rc.GetBuffer(prime_frames) {
                std::ptr::write_bytes(p, 0, (prime_frames as usize) * (out_ch as usize) * 4);
                let _ = out_rc.ReleaseBuffer(prime_frames, 0);
            }
        }

        ka_ac.Start().map_err(|e| format!("ka Start: {e}"))?;
        lb_ac.Start().map_err(|e| format!("lb Start: {e}"))?;
        out_ac.Start().map_err(|e| format!("out Start: {e}"))?;

        let init_profile = shared
            .video_params
            .lock()
            .map(|g| g.hesuvi_profile.clone())
            .unwrap_or_default();
        let mut dsp = VideoModeDsp::new(&init_profile);
        let mut cap_rs = SincResampler::new(cap_ch as usize, cap_sr, SAMPLE_RATE as u32);
        let mut out_rs = SincResampler::new(2, SAMPLE_RATE as u32, out_sr);
        let mut out_rs_buf: Vec<f32> = Vec::with_capacity(VIDEO_BLOCK_SIZE * 4);
        let mut accum: Vec<f32> = Vec::with_capacity(VIDEO_BLOCK_SIZE * (cap_ch as usize) * 12);
        let mut out_blk = [0.0f32; VIDEO_BLOCK_SIZE * 2];
        let mut drift_buf: Vec<f32> = Vec::with_capacity((VIDEO_BLOCK_SIZE + 4) * 2);
        let mut dsp_ms_ema = 0.0f32;
        let mut tel_div = 0u32;
        let mut drift_trims = 0u32;
        let mut underruns = 0u32;
        let mut buf_fill_ema = 16.0f32;
        let mut started_writing = false;

        let mut spatial_cache = SpatialParams::default();
        let mut vparams_cache = VideoModeParams::default();
        let mut vis_cache = VisualFrameState::default();

        // Drift governor thresholds in output frames
        let high_pad_frames = ((out_sr as usize * 30) / 1000) as u32; // > 30 ms -> gentle -1 sample trim
        let low_pad_frames = ((out_sr as usize * 10) / 1000) as u32;  // < 10 ms -> gentle +1 sample pad

        while !stop.load(Ordering::Relaxed) {
            // Keep virtual sink clock alive cleanly
            let ka_pad = ka_ac.GetCurrentPadding().unwrap_or(ka_buf);
            let ka_avail = ka_buf.saturating_sub(ka_pad);
            if ka_avail >= 256 {
                if let Ok(ptr) = ka_rc.GetBuffer(ka_avail) {
                    std::ptr::write_bytes(ptr, 0, (ka_avail as usize) * (ka_ch as usize) * 4);
                    let _ = ka_rc.ReleaseBuffer(ka_avail, 0);
                }
            }

            // Drain ALL ready loopback packets without blocking
            let mut got_packet = false;
            loop {
                let pkt = lb_cc.GetNextPacketSize().unwrap_or(0);
                if pkt == 0 { break; }
                got_packet = true;
                let mut data_ptr: *mut u8 = std::ptr::null_mut();
                let mut num_frames = 0u32;
                let mut flags = 0u32;
                if lb_cc.GetBuffer(&mut data_ptr, &mut num_frames, &mut flags, None, None).is_ok() {
                    let nf = num_frames as usize;
                    let ch = cap_ch as usize;
                    if (flags & 0x2) != 0 || data_ptr.is_null() {
                        if cap_sr == SAMPLE_RATE as u32 {
                            accum.resize(accum.len() + nf * ch, 0.0);
                        } else {
                            cap_rs.process_zeros(nf, &mut accum);
                        }
                    } else {
                        let slice = std::slice::from_raw_parts(data_ptr as *const f32, nf * ch);
                        if cap_sr == SAMPLE_RATE as u32 {
                            accum.extend_from_slice(slice);
                        } else {
                            cap_rs.process(slice, &mut accum);
                        }
                    }
                    let _ = lb_cc.ReleaseBuffer(num_frames);
                } else {
                    break;
                }
            }

            // Non-blocking parameter, AutoEq, OpenTrack Head-Tracking + predictive visual snapshot (audio thread NEVER waits!)
            if let Ok(p) = shared.params.try_lock() { spatial_cache = p.clone(); }
            if let Ok(vp) = shared.video_params.try_lock() { vparams_cache = vp.clone(); }
            if let Ok(vs) = shared.visual_state.try_lock() { vis_cache = vs.clone(); }
            if let Ok(aeq) = shared.autoeq_profile.try_lock() { dsp.set_autoeq_profile(&aeq); }
            let (ht_yaw, ht_pitch) = shared.head_track.read_audio_angles();
            dsp.set_head_pose(ht_yaw, ht_pitch);

            let blk_samples = VIDEO_BLOCK_SIZE * (cap_ch as usize);
            // Only recover from massive OS sleep/hibernate stalls (> 200 ms); NEVER chop normal jitter!
            if accum.len() > blk_samples * 38 {
                let drop_n = accum.len() - blk_samples * 2;
                accum.drain(0..drop_n);
            }

            while accum.len() >= blk_samples && !stop.load(Ordering::Relaxed) {
                let t0 = Instant::now();
                dsp.process_interleaved(
                    &accum[..blk_samples],
                    cap_ch as usize,
                    &mut out_blk,
                    &spatial_cache,
                    &vparams_cache,
                    &vis_cache,
                );
                dsp.publish_av_cue(&shared.av_bridge);
                let dt_ms = t0.elapsed().as_secs_f32() * 1000.0;
                dsp_ms_ema = 0.85 * dsp_ms_ema + 0.15 * dt_ms;
                accum.drain(0..blk_samples);

                // Click-free ±1-sample adaptive drift governor holds steady ~18-24 ms fill (for BOTH 48k AND 44.1k/96k outputs!)
                let cur_pad = out_ac.GetCurrentPadding().unwrap_or(0);
                if started_writing && cur_pad == 0 {
                    underruns = underruns.saturating_add(1);
                }
                let fill_ms = (cur_pad as f32) * 1000.0 / (out_sr.max(1) as f32);
                buf_fill_ema = 0.85 * buf_fill_ema + 0.15 * fill_ms;

                drift_buf.clear();
                if cur_pad > high_pad_frames {
                    drift_trims = drift_trims.saturating_add(1);
                    let n = VIDEO_BLOCK_SIZE - 1;
                    let ratio = (VIDEO_BLOCK_SIZE - 1) as f32 / (n - 1) as f32;
                    for j in 0..n {
                        let pos = j as f32 * ratio;
                        let idx = (pos as usize).min(VIDEO_BLOCK_SIZE - 2);
                        let frac = pos - idx as f32;
                        drift_buf.push(out_blk[idx * 2] * (1.0 - frac) + out_blk[(idx + 1) * 2] * frac);
                        drift_buf.push(out_blk[idx * 2 + 1] * (1.0 - frac) + out_blk[(idx + 1) * 2 + 1] * frac);
                    }
                } else if cur_pad < low_pad_frames {
                    drift_trims = drift_trims.saturating_add(1);
                    let n = VIDEO_BLOCK_SIZE + 1;
                    let ratio = (VIDEO_BLOCK_SIZE - 1) as f32 / (n - 1) as f32;
                    for j in 0..n {
                        let pos = j as f32 * ratio;
                        let idx = (pos as usize).min(VIDEO_BLOCK_SIZE - 2);
                        let frac = pos - idx as f32;
                        drift_buf.push(out_blk[idx * 2] * (1.0 - frac) + out_blk[(idx + 1) * 2] * frac);
                        drift_buf.push(out_blk[idx * 2 + 1] * (1.0 - frac) + out_blk[(idx + 1) * 2 + 1] * frac);
                    }
                } else {
                    drift_buf.extend_from_slice(&out_blk);
                }
                if out_sr == SAMPLE_RATE as u32 {
                    write_stereo_to_render(&out_ac, &out_rc, out_ch as usize, out_buf, &drift_buf, stop);
                } else {
                    out_rs_buf.clear();
                    out_rs.process(&drift_buf, &mut out_rs_buf);
                    write_stereo_to_render(&out_ac, &out_rc, out_ch as usize, out_buf, &out_rs_buf, stop);
                }
                started_writing = true;

                tel_div = tel_div.wrapping_add(1);
                if tel_div % 4 == 0 {
                    if let Ok(mut t) = shared.telemetry.try_lock() {
                        t.radar = dsp.radar;
                        t.peak_l = dsp.peak_l;
                        t.peak_r = dsp.peak_r;
                        t.dsp_ms = dsp_ms_ema;
                        t.video_stems = dsp.stem_levels;
                        t.video_dlg_duck = dsp.dialogue_duck_pct;
                        t.video_room_tail = dsp.active_room_tail_pct;
                        t.video_hrir_taps = dsp.loaded_hrir_taps();
                        t.buf_fill_ms = buf_fill_ema;
                        t.drift_trims = drift_trims;
                        t.underruns = underruns;
                        t.night_lift_db = dsp.night_lift_db;
                        t.ai_sleeping = dsp.is_sleeping();
                        t.ab_match_db = dsp.ab_match_db();
                    }
                }
            }

            if !got_packet {
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        let _ = lb_ac.Stop();
        let _ = out_ac.Stop();
        let _ = ka_ac.Stop();
    }
    Ok(())
}

// ==============================================================================
// BUILT-IN 7.1 + 5D POSITIONAL SWEEP & PERSONAL HEAD-FIT TEST
// ==============================================================================
fn make_localized_burst(dur_s: f32, lfe: bool) -> Vec<f32> {
    let n = (dur_s * SAMPLE_RATE as f32) as usize;
    let mut out = vec![0.0f32; n];
    if lfe {
        for i in 0..n {
            let t = i as f32 / SAMPLE_RATE as f32;
            let env = (PI * (t / dur_s).min(1.0)).sin().powf(1.4);
            out[i] = 0.65 * env * ((2.0 * PI * 55.0 * t).sin() + 0.45 * (2.0 * PI * 82.0 * t).sin());
        }
        return out;
    }
    // Simple warm pink-filtered noise + melodic harmonic chime for clear pinna localization!
    let mut rng = 0x1234_5678_9abc_def1u64;
    let (mut b0, mut b1, mut b2) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..n {
        let t = i as f32 / SAMPLE_RATE as f32;
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        let w = ((rng >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        b0 = 0.997 * b0 + w * 0.029;
        b1 = 0.985 * b1 + w * 0.032;
        b2 = 0.950 * b2 + w * 0.048;
        let pink = (b0 + b1 + b2 + w * 0.08) * 1.4;
        let burst_env = if t < 0.72 { (-((t - 0.32) / 0.22).powi(2)).exp() } else { 0.0 };
        let chime_env = (-t * 5.2).exp() * (1.0 - (-t * 180.0).exp());
        let chime = 0.34 * chime_env * (
            (2.0 * PI * 523.25 * t).sin()
            + 0.45 * (2.0 * PI * 783.99 * t).sin()
            + 0.25 * (2.0 * PI * 1046.5 * t).sin()
        );
        out[i] = (0.38 * pink * burst_env + chime) * 0.75;
    }
    out
}

fn run_sweep_or_fit_worker(
    out_id: &str,
    shared: &Arc<SharedDspState>,
    stop: &Arc<AtomicBool>,
    head_fit_mode: bool,
) -> Result<(), String> {
    com_init();
    unsafe {
        let en: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
            .map_err(|e| format!("IMMDeviceEnumerator: {e}"))?;
        let out_w = HSTRING::from(out_id);
        let out_dev = en.GetDevice(PCWSTR(out_w.as_ptr())).map_err(|e| format!("GetDevice out: {e}"))?;
        let (out_ac, out_rc, out_ch, out_sr, out_buf) = open_render_client(&out_dev, 50)?;
        out_ac.Start().map_err(|e| format!("out Start: {e}"))?;

        let mut proc = Spatial5DProcessor::new();
        let mut out_blk = [0.0f32; BLOCK_SIZE * 2];

        let burst = make_localized_burst(0.85, false);
        let lfe_burst = make_localized_burst(0.85, true);
        let gap = vec![0.0f32; (0.18 * SAMPLE_RATE as f32) as usize];

        let send_blk = |proc: &mut Spatial5DProcessor, x8: &[f32; BLOCK_SIZE * 8], out_blk: &mut [f32; BLOCK_SIZE * 2]| {
            let pending = shared.pending_hrir.lock().ok().and_then(|mut g| g.take());
            if let Ok(p) = shared.params.lock() { proc.sync_params(&p, pending); }
            let t0 = Instant::now();
            proc.process_interleaved(x8, 8, out_blk);
            proc.dsp_ms = t0.elapsed().as_secs_f32() * 1000.0;
            if let Ok(mut t) = shared.telemetry.try_lock() { *t = proc.snapshot(); }
            if out_sr == SAMPLE_RATE as u32 {
                write_stereo_to_render(&out_ac, &out_rc, out_ch as usize, out_buf, out_blk, stop);
            } else {
                let res = resample_interleaved(out_blk, 2, SAMPLE_RATE as u32, out_sr);
                write_stereo_to_render(&out_ac, &out_rc, out_ch as usize, out_buf, &res, stop);
            }
        };

        if head_fit_mode {
            let stages: [(&str, &[usize], bool); 5] = [
                ("Fit Test: FRONT (0°)", &[2], false),
                ("Fit Test: LEFT (-90°)", &[6], false),
                ("Fit Test: RIGHT (+90°)", &[7], false),
                ("Fit Test: BEHIND YOU (±138°)", &[4, 5], false),
                ("Fit Test: OVERHEAD 5D (+42°)", &[], true),
            ];
            let mut sig = burst.clone();
            sig.extend_from_slice(&gap);
            for (lbl, chs, is_height) in stages {
                if stop.load(Ordering::Relaxed) { break; }
                if let Ok(mut tl) = shared.test_label.lock() { *tl = lbl.into(); }
                for b in 0..(sig.len() / BLOCK_SIZE) {
                    if stop.load(Ordering::Relaxed) { break; }
                    let seg = &sig[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
                    if is_height {
                        let pending = shared.pending_hrir.lock().ok().and_then(|mut g| g.take());
                        if let Ok(p) = shared.params.lock() { proc.sync_params(&p, pending); }
                        let mut ch9 = [[0.0f32; BLOCK_SIZE]; 9];
                        for i in 0..BLOCK_SIZE { ch9[7][i] = seg[i] * 0.85; ch9[8][i] = seg[i] * 0.85; }
                        let mut bl = [0.0f32; BLOCK_SIZE];
                        let mut br = [0.0f32; BLOCK_SIZE];
                        proc.convolver.process_block(&ch9, &mut bl, &mut br);
                        proc.update_meters(&bl, &br, &ch9);
                        for i in 0..BLOCK_SIZE { out_blk[i * 2] = bl[i]; out_blk[i * 2 + 1] = br[i]; }
                        if let Ok(mut t) = shared.telemetry.try_lock() { *t = proc.snapshot(); }
                        write_stereo_to_render(&out_ac, &out_rc, out_ch as usize, out_buf, &out_blk, stop);
                    } else {
                        let mut x8 = [0.0f32; BLOCK_SIZE * 8];
                        let sc = if chs.len() > 1 { 0.72 } else { 1.0 };
                        for i in 0..BLOCK_SIZE {
                            for &c in chs { x8[i * 8 + c] = seg[i] * sc; }
                        }
                        send_blk(&mut proc, &x8, &mut out_blk);
                    }
                }
            }
        } else {
            let steps: [(&str, usize, bool); 8] = [
                ("Sweep: Front Left (FL -30°)", 0, false),
                ("Sweep: Front Center (FC 0°)", 2, false),
                ("Sweep: Front Right (FR +30°)", 1, false),
                ("Sweep: Side Right (SR +90°)", 7, false),
                ("Sweep: Rear Right (BR +135°)", 5, false),
                ("Sweep: Rear Left (BL -135°)", 4, false),
                ("Sweep: Side Left (SL -90°)", 6, false),
                ("Sweep: Sub-Bass (LFE 55 Hz)", 3, true),
            ];
            for (lbl, ch_i, is_lfe) in steps {
                if stop.load(Ordering::Relaxed) { break; }
                if let Ok(mut tl) = shared.test_label.lock() { *tl = lbl.into(); }
                let mut sig = if is_lfe { lfe_burst.clone() } else { burst.clone() };
                sig.extend_from_slice(&gap);
                for b in 0..(sig.len() / BLOCK_SIZE) {
                    if stop.load(Ordering::Relaxed) { break; }
                    let mut x8 = [0.0f32; BLOCK_SIZE * 8];
                    for i in 0..BLOCK_SIZE {
                        x8[i * 8 + ch_i] = sig[b * BLOCK_SIZE + i];
                    }
                    send_blk(&mut proc, &x8, &mut out_blk);
                }
            }

            // 360-degree 5D Spherical Orbit sweep
            if !stop.load(Ordering::Relaxed) {
                if let Ok(mut tl) = shared.test_label.lock() { *tl = "Sweep: 360° 5D Spherical Orbit".into(); }
                let n_orb = (3.0 * SAMPLE_RATE as f32) as usize;
                let n_blks = n_orb / BLOCK_SIZE;
                let spk_angles = [-30.0f32, 30.0, 0.0, -135.0, 135.0, -90.0, 90.0];
                let spk_slots = [0usize, 1, 2, 4, 5, 6, 7];
                for b in 0..n_blks {
                    if stop.load(Ordering::Relaxed) { break; }
                    let ang = -180.0 + 360.0 * (b as f32) / (n_blks.max(1) as f32);
                    let mut w = [0.0f32; 7];
                    let mut ws = 1e-6f32;
                    for s in 0..7 {
                        let d = ((spk_angles[s] - ang + 180.0).rem_euclid(360.0) - 180.0).abs();
                        w[s] = (-0.5 * (d / 38.0).powi(2)).exp();
                        ws += w[s];
                    }
                    let mut x8 = [0.0f32; BLOCK_SIZE * 8];
                    for i in 0..BLOCK_SIZE {
                        let t = ((b * BLOCK_SIZE + i) as f32) / SAMPLE_RATE as f32;
                        let env = (PI * t / 3.0).sin().max(0.0).powf(0.35);
                        let tone = (0.35 * (2.0 * PI * 220.0 * t).sin()
                            + 0.25 * (2.0 * PI * 330.0 * t).sin()
                            + 0.18 * (2.0 * PI * 440.0 * t).sin()) * env;
                        for s in 0..7 {
                            x8[i * 8 + spk_slots[s]] = tone * (w[s] / ws);
                        }
                    }
                    send_blk(&mut proc, &x8, &mut out_blk);
                }
            }
        }

        if let Ok(mut tl) = shared.test_label.lock() { tl.clear(); }
        let _ = out_ac.Stop();
    }
    Ok(())
}

// ==============================================================================
// #5A / #5B / #5C INTERACTIVE EAR-FIT, BLIND HeSuVi SHOOTOUT & LIP-SYNC WORKER
// ==============================================================================
struct CalBiquad {
    b0: f32, b1: f32, b2: f32, a1: f32, a2: f32,
    z1_l: f32, z2_l: f32, z1_r: f32, z2_r: f32,
}

impl CalBiquad {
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

fn run_calibration_worker(
    out_id: &str,
    shared: &Arc<SharedDspState>,
    stop: &Arc<AtomicBool>,
    kind: CalibrationTestKind,
) -> Result<(), String> {
    com_init();
    unsafe {
        let _pro_guard = ProAudioThreadGuard::enter();
        let en: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
            .map_err(|e| format!("IMMDeviceEnumerator: {e}"))?;
        let out_w = HSTRING::from(out_id);
        let out_dev = en.GetDevice(PCWSTR(out_w.as_ptr())).map_err(|e| format!("GetDevice out: {e}"))?;
        let (out_ac, out_rc, out_ch, out_sr, out_buf) = open_render_client(&out_dev, 50)?;
        out_ac.Start().map_err(|e| format!("out Start: {e}"))?;

        let mut rng = 0xCAFE_BABE_9E37_79B9u64;
        let mut next_white = || -> f32 {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            (((rng >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };
        let (mut p0, mut p1, mut p2) = (0.0f32, 0.0f32, 0.0f32);
        let mut sample_idx = 0u64;
        let mut out_blk = [0.0f32; VIDEO_BLOCK_SIZE * 2];

        let init_prof = match &kind {
            CalibrationTestKind::BlindHesuviShootout(list) => {
                list.first().cloned().unwrap_or_else(|| "atmos.wav".into())
            }
            _ => shared
                .video_params
                .lock()
                .map(|g| g.hesuvi_profile.clone())
                .unwrap_or_else(|_| "atmos.wav".into()),
        };
        let mut conv = Box::new(FullHesuvi7ChConvolver::new(&init_prof));
        let mut last_pinna_hz = 8200.0f32;
        let mut last_pinna_dp = 0.40f32;
        let mut rear_pinna_eq = CalBiquad::peaking(8200.0, 2.4, -3.5 * 0.40);
        let mut front_pres_eq = CalBiquad::peaking(3600.0, 1.5, 2.2 * 0.40);

        while !stop.load(Ordering::Relaxed) {
            let sp = shared.params.lock().map(|g| g.clone()).unwrap_or_default();
            let bal_db = sp.ear_cal.lr_balance_db.clamp(-3.0, 3.0);
            let bal_l = if bal_db < 0.0 { 1.0 } else { 10.0f32.powf(-bal_db / 20.0) };
            let bal_r = if bal_db > 0.0 { 1.0 } else { 10.0f32.powf(bal_db / 20.0) };

            if (sp.ear_cal.pinna_notch_hz - last_pinna_hz).abs() >= 20.0
                || (sp.ear_cal.pinna_depth - last_pinna_dp).abs() >= 0.015
            {
                let hz = sp.ear_cal.pinna_notch_hz.clamp(6500.0, 10500.0);
                let dp = sp.ear_cal.pinna_depth.clamp(0.0, 1.0);
                rear_pinna_eq = CalBiquad::peaking(hz, 2.4, -5.5 * dp);
                front_pres_eq = CalBiquad::peaking((hz * 0.44).clamp(2400.0, 4400.0), 1.5, 2.8 * dp);
                last_pinna_hz = hz;
                last_pinna_dp = dp;
            }

            match &kind {
                CalibrationTestKind::BlindHesuviShootout(profiles) => {
                    let slot = shared.cal_blind_slot.load(Ordering::Relaxed).min(profiles.len().saturating_sub(1));
                    if let Some(pname) = profiles.get(slot) {
                        conv.load_profile_with_head(pname, sp.head_size);
                    }
                    let slot_ch = (b'A' + (slot as u8)) as char;
                    let ang_deg = ((sample_idx as f32 / SAMPLE_RATE as f32) * 60.0) % 360.0;
                    let signed_ang = if ang_deg > 180.0 { ang_deg - 360.0 } else { ang_deg };
                    let pos_lbl = if signed_ang.abs() < 35.0 {
                        "FRONT"
                    } else if signed_ang.abs() > 135.0 {
                        "REAR"
                    } else if signed_ang < 0.0 {
                        "LEFT"
                    } else {
                        "RIGHT"
                    };
                    if let Ok(mut pl) = shared.cal_phase_label.try_lock() {
                        *pl = format!("Blind Profile {slot_ch}  •  Orbiting {pos_lbl} ({signed_ang:+.0}°)");
                    }

                    // Smoothly distribute rich broadband voice+footstep cue across 7 HeSuVi speakers!
                    // [0:FL(-30), 1:FR(+30), 2:FC(0), 3:SL(-90), 4:SR(+90), 5:BL(-135), 6:BR(+135)]
                    let spk_ang = [-30.0f32, 30.0, 0.0, -90.0, 90.0, -135.0, 135.0];
                    let mut w = [0.0f32; 7];
                    let mut ws = 1e-6f32;
                    for s in 0..7 {
                        let d = ((spk_ang[s] - signed_ang + 180.0).rem_euclid(360.0) - 180.0).abs();
                        w[s] = (-0.5 * (d / 36.0).powi(2)).exp();
                        ws += w[s];
                    }
                    let mut ch7 = [[0.0f32; VIDEO_BLOCK_SIZE]; 7];
                    for i in 0..VIDEO_BLOCK_SIZE {
                        let t = (sample_idx + i as u64) as f32 / SAMPLE_RATE as f32;
                        let wh = next_white();
                        p0 = 0.996 * p0 + wh * 0.032;
                        p1 = 0.980 * p1 + wh * 0.038;
                        p2 = 0.930 * p2 + wh * 0.060;
                        let pink = (p0 + p1 + p2 + wh * 0.14) * 1.1;
                        let beat = (t * 2.4) % 1.0;
                        let tap = (-beat * 26.0).exp() * (0.45 * pink + 0.35 * (2.0 * PI * 420.0 * t).sin());
                        let hum = 0.20 * (2.0 * PI * 220.0 * t).sin() + 0.12 * (2.0 * PI * 660.0 * t).sin();
                        let src = (tap + 0.16 * pink + hum * (0.5 + 0.5 * (2.0 * PI * 1.2 * t).sin())) * 0.65;
                        for s in 0..7 {
                            ch7[s][i] = src * (w[s] / ws);
                        }
                    }
                    let mut bl = [0.0f32; VIDEO_BLOCK_SIZE];
                    let mut br = [0.0f32; VIDEO_BLOCK_SIZE];
                    conv.process_block(&ch7, 0.90, &mut bl, &mut br);
                    for i in 0..VIDEO_BLOCK_SIZE {
                        let (l, r) = (bl[i] * bal_l, br[i] * bal_r);
                        out_blk[i * 2] = l.clamp(-0.95, 0.95);
                        out_blk[i * 2 + 1] = r.clamp(-0.95, 0.95);
                    }
                }
                CalibrationTestKind::FrontBackResolver => {
                    let vp_prof = shared
                        .video_params
                        .lock()
                        .map(|g| g.hesuvi_profile.clone())
                        .unwrap_or_else(|_| "atmos.wav".into());
                    conv.load_profile_with_head(&vp_prof, sp.head_size);

                    // 3.4s cycle: 0.0..1.4s FRONT (0°), 1.4..1.7s gap, 1.7..3.1s REAR (180°), 3.1..3.4s gap
                    let cyc = ((sample_idx as f32) / SAMPLE_RATE as f32) % 3.4;
                    let is_front = cyc < 1.4;
                    let is_rear = (1.7..3.1).contains(&cyc);
                    if let Ok(mut pl) = shared.cal_phase_label.try_lock() {
                        *pl = if is_front {
                            "FRONT (0° — Dead Ahead)".into()
                        } else if is_rear {
                            "REAR (180° — Directly Behind)".into()
                        } else {
                            "...".into()
                        };
                    }

                    let mut ch7 = [[0.0f32; VIDEO_BLOCK_SIZE]; 7];
                    for i in 0..VIDEO_BLOCK_SIZE {
                        let t = (sample_idx + i as u64) as f32 / SAMPLE_RATE as f32;
                        let loc = t % 3.4;
                        let active_t = if loc < 1.4 {
                            Some((loc, true))
                        } else if (1.7..3.1).contains(&loc) {
                            Some((loc - 1.7, false))
                        } else {
                            None
                        };
                        if let Some((u, front)) = active_t {
                            let wh = next_white();
                            p0 = 0.996 * p0 + wh * 0.032;
                            p1 = 0.980 * p1 + wh * 0.038;
                            p2 = 0.930 * p2 + wh * 0.060;
                            let broad = (p0 + p1 + p2 + wh * 0.28) * 1.15;
                            // Realistic double-footstep + broadband speech burst (rich 6-11 kHz pinna cues!)
                            let s1 = (-((u - 0.16) / 0.07).powi(2)).exp();
                            let s2 = (-((u - 0.56) / 0.07).powi(2)).exp();
                            let s3 = (-((u - 0.98) / 0.14).powi(2)).exp();
                            let voice = (2.0 * PI * 185.0 * t).sin()
                                + 0.65 * (2.0 * PI * 555.0 * t).sin()
                                + 0.40 * (2.0 * PI * 1480.0 * t).sin();
                            let cue = (0.48 * broad * (s1 + s2 + 0.85 * s3) + 0.24 * voice * s3) * 0.72;
                            if front {
                                ch7[2][i] = cue; // FC dead-ahead
                            } else {
                                ch7[5][i] = cue * 0.74; // BL + BR dead-behind
                                ch7[6][i] = cue * 0.74;
                            }
                        }
                    }
                    let mut bl = [0.0f32; VIDEO_BLOCK_SIZE];
                    let mut br = [0.0f32; VIDEO_BLOCK_SIZE];
                    conv.process_block(&ch7, 0.78, &mut bl, &mut br);
                    for i in 0..VIDEO_BLOCK_SIZE {
                        let (mut l, mut r) = (bl[i], br[i]);
                        if sp.ear_cal.pinna_depth > 0.02 {
                            if is_rear {
                                (l, r) = rear_pinna_eq.tick(l, r);
                            } else if is_front {
                                (l, r) = front_pres_eq.tick(l, r);
                            }
                        }
                        out_blk[i * 2] = (l * bal_l).clamp(-0.95, 0.95);
                        out_blk[i * 2 + 1] = (r * bal_r).clamp(-0.95, 0.95);
                    }
                }
                CalibrationTestKind::SealAndBalance => {
                    // 6.6s cycle: 0..2.2s LEFT, 2.2..4.4s RIGHT, 4.4..6.6s BOTH CENTERED
                    let cyc = ((sample_idx as f32) / SAMPLE_RATE as f32) % 6.6;
                    let phase = if cyc < 2.2 { 0 } else if cyc < 4.4 { 1 } else { 2 };
                    if let Ok(mut pl) = shared.cal_phase_label.try_lock() {
                        *pl = match phase {
                            0 => "LEFT BUD: 60 Hz Seal Pulse + 1 kHz Voice".into(),
                            1 => "RIGHT BUD: 60 Hz Seal Pulse + 1 kHz Voice".into(),
                            _ => "BOTH CENTERED: Adjust L/R Balance to Dead Center".into(),
                        };
                    }
                    for i in 0..VIDEO_BLOCK_SIZE {
                        let t = (sample_idx + i as u64) as f32 / SAMPLE_RATE as f32;
                        let u = (t % 6.6) - (phase as f32) * 2.2;
                        let env = (PI * (u / 2.0).clamp(0.0, 1.0)).sin().powf(0.45);
                        let sub60 = 0.42 * (2.0 * PI * 60.0 * t).sin() * (0.5 + 0.5 * (2.0 * PI * 2.0 * t).sin());
                        let mid1k = 0.22 * (2.0 * PI * 1000.0 * t).sin() * (0.5 + 0.5 * (2.0 * PI * 1.5 * t).sin());
                        let sig = (sub60 + mid1k) * env;
                        let (l, r) = match phase {
                            0 => (sig * bal_l, 0.0),
                            1 => (0.0, sig * bal_r),
                            _ => (sig * bal_l * 0.78, sig * bal_r * 0.78),
                        };
                        out_blk[i * 2] = l;
                        out_blk[i * 2 + 1] = r;
                    }
                }
                CalibrationTestKind::LipSyncClap => {
                    // 1.0 Hz sharp studio clap impulse aligned with atomic visual flash!
                    let period = SAMPLE_RATE as u64;
                    let pos_start = sample_idx % period;
                    if pos_start < VIDEO_BLOCK_SIZE as u64 {
                        shared.cal_clap_seq.fetch_add(1, Ordering::Relaxed);
                        if let Ok(mut pl) = shared.cal_phase_label.try_lock() {
                            *pl = "CLAP! (Verify Flash Matches Audio Snap)".into();
                        }
                    } else if pos_start > (SAMPLE_RATE as u64 / 4) && pos_start < (SAMPLE_RATE as u64 / 4) + VIDEO_BLOCK_SIZE as u64 {
                        if let Ok(mut pl) = shared.cal_phase_label.try_lock() {
                            *pl = "Listening...".into();
                        }
                    }
                    for i in 0..VIDEO_BLOCK_SIZE {
                        let p = (sample_idx + i as u64) % period;
                        let s = if p < 2400 {
                            let u = p as f32 / SAMPLE_RATE as f32;
                            let wh = next_white();
                            let snap = (-u * 135.0).exp() * (0.68 * wh + 0.42 * (2.0 * PI * 1650.0 * u).sin());
                            snap * 0.85
                        } else {
                            0.0
                        };
                        out_blk[i * 2] = s * bal_l;
                        out_blk[i * 2 + 1] = s * bal_r;
                    }
                }
            }

            sample_idx = sample_idx.wrapping_add(VIDEO_BLOCK_SIZE as u64);
            let cur_pad = out_ac.GetCurrentPadding().unwrap_or(0);
            let fill_ms = (cur_pad as f32) * 1000.0 / (out_sr.max(1) as f32);
            if let Ok(mut t) = shared.telemetry.try_lock() {
                t.buf_fill_ms = 0.80 * t.buf_fill_ms + 0.20 * fill_ms;
            }
            if out_sr == SAMPLE_RATE as u32 {
                write_stereo_to_render(&out_ac, &out_rc, out_ch as usize, out_buf, &out_blk, stop);
            } else {
                let res = resample_interleaved(&out_blk, 2, SAMPLE_RATE as u32, out_sr);
                write_stereo_to_render(&out_ac, &out_rc, out_ch as usize, out_buf, &res, stop);
            }
        }

        if let Ok(mut pl) = shared.cal_phase_label.lock() { pl.clear(); }
        let _ = out_ac.Stop();
    }
    Ok(())
}

// ==============================================================================
// PURE-RUST SYMPHONIA AUDIO FILE AUDITION PLAYER (WAV/MP3/FLAC/OGG/M4A)
// ==============================================================================
fn decode_audio_file_to_48k_stereo(path: &PathBuf) -> Result<Vec<f32>, String> {
    let file = File::open(path).map_err(|e| format!("Open audio file: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| format!("Unsupported audio format: {e}"))?;
    let mut format = probed.format;
    let track = format.default_track().ok_or("No audio track found")?.clone();
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Decoder init failed: {e}"))?;

    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut src_sr = track.codec_params.sample_rate.unwrap_or(48000);

    loop {
        let pkt = match format.next_packet() {
            Ok(p) => p,
            Err(_) => break,
        };
        if pkt.track_id() != track.id { continue; }
        if let Ok(decoded) = decoder.decode(&pkt) {
            let spec = *decoded.spec();
            src_sr = spec.rate;
            let ch = spec.channels.count().max(1);
            let mut sbuf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
            sbuf.copy_interleaved_ref(decoded);
            let samples = sbuf.samples();
            for frame in samples.chunks_exact(ch) {
                left.push(frame[0]);
                right.push(if ch > 1 { frame[1] } else { frame[0] });
            }
        }
    }

    if left.is_empty() { return Err("Decoded 0 samples from audio file".into()); }
    if src_sr != SAMPLE_RATE as u32 {
        left = resample_linear_channel(&left, src_sr, SAMPLE_RATE as u32);
        right = resample_linear_channel(&right, src_sr, SAMPLE_RATE as u32);
    }
    let mut interleaved = Vec::with_capacity(left.len() * 2);
    for i in 0..left.len() {
        interleaved.push(left[i]);
        interleaved.push(right[i]);
    }
    Ok(interleaved)
}

fn run_file_audition_worker(
    path: &PathBuf,
    out_id: &str,
    shared: &Arc<SharedDspState>,
    stop: &Arc<AtomicBool>,
) -> Result<(), String> {
    let fname = path.file_name().unwrap_or_default().to_string_lossy().to_string();
    if let Ok(mut tl) = shared.test_label.lock() { *tl = format!("Decoding: {fname}..."); }
    let data = decode_audio_file_to_48k_stereo(path)?;
    if let Ok(mut tl) = shared.test_label.lock() { *tl = format!("Auditioning: {fname}"); }

    com_init();
    unsafe {
        let en: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
            .map_err(|e| format!("IMMDeviceEnumerator: {e}"))?;
        let out_w = HSTRING::from(out_id);
        let out_dev = en.GetDevice(PCWSTR(out_w.as_ptr())).map_err(|e| format!("GetDevice out: {e}"))?;
        let (out_ac, out_rc, out_ch, out_sr, out_buf) = open_render_client(&out_dev, 50)?;
        out_ac.Start().map_err(|e| format!("out Start: {e}"))?;

        let mut proc = Spatial5DProcessor::new();
        let mut out_blk = [0.0f32; BLOCK_SIZE * 2];
        let blk_samps = BLOCK_SIZE * 2;

        for b in 0..(data.len() / blk_samps) {
            if stop.load(Ordering::Relaxed) { break; }
            let pending = shared.pending_hrir.lock().ok().and_then(|mut g| g.take());
            if let Ok(p) = shared.params.lock() { proc.sync_params(&p, pending); }
            let t0 = Instant::now();
            proc.process_interleaved(&data[b * blk_samps..(b + 1) * blk_samps], 2, &mut out_blk);
            proc.dsp_ms = 0.85 * proc.dsp_ms + 0.15 * (t0.elapsed().as_secs_f32() * 1000.0);
            if b % 2 == 0 {
                if let Ok(mut t) = shared.telemetry.try_lock() { *t = proc.snapshot(); }
            }
            if out_sr == SAMPLE_RATE as u32 {
                write_stereo_to_render(&out_ac, &out_rc, out_ch as usize, out_buf, &out_blk, stop);
            } else {
                let res = resample_interleaved(&out_blk, 2, SAMPLE_RATE as u32, out_sr);
                write_stereo_to_render(&out_ac, &out_rc, out_ch as usize, out_buf, &res, stop);
            }
        }
        if let Ok(mut tl) = shared.test_label.lock() { tl.clear(); }
        let _ = out_ac.Stop();
    }
    Ok(())
}

// ==============================================================================
// TAB 5: NATIVE 8-CHANNEL 7.1 APO PEAK VERIFICATION (IAudioMeterInformation!)
// ==============================================================================
pub fn run_native_71_channel_check(preferred_headset: &str) -> Result<String, String> {
    com_init();
    let pref_low = preferred_headset.to_lowercase();
    unsafe {
        let en: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
            .map_err(|e| format!("IMMDeviceEnumerator: {e}"))?;
        let col = en.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)
            .map_err(|e| format!("EnumAudioEndpoints: {e}"))?;
        let count = col.GetCount().unwrap_or(0);
        let mut target: Option<(IMMDevice, String)> = None;
        for i in 0..count {
            if let Ok(dev) = col.Item(i) {
                let name = device_friendly_name(&dev);
                let low = name.to_lowercase();
                if low.contains(&pref_low) && !low.contains("hands-free") {
                    target = Some((dev, name));
                    break;
                }
            }
        }
        let (dev, name) = target.ok_or_else(|| format!("No active '{preferred_headset}' endpoint found. Connect Bluetooth first."))?;
        let meter = dev.Activate::<IAudioMeterInformation>(CLSCTX_ALL, None).ok();
        let (ac, rc, ch, sr, buf_frames) = open_render_client(&dev, 50)?;
        if ch < 8 {
            return Err(format!(
                "Endpoint '{name}' currently exposes {ch} channels (expected 8 for 7.1 Native APO).\nEnable BT Sync Fix (Admin) while connected to refresh 7.1 mix format."
            ));
        }

        ac.Start().map_err(|e| format!("Start 8ch test: {e}"))?;
        let ch_names = ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"];
        let mut peaks = [0.0f32; 8];
        let n_frames = (sr as f32 * 0.28) as usize;
        let gap_frames = (sr as f32 * 0.08) as usize;
        let n_ch = ch as usize;

        for ch_i in 0..8 {
            let freq = if ch_i == 3 { 75.0f32 } else { 440.0f32 };
            let mut written = 0usize;
            let mut max_pk = 0.0f32;
            while written < n_frames {
                let pad = ac.GetCurrentPadding().unwrap_or(buf_frames);
                let avail = buf_frames.saturating_sub(pad) as usize;
                if avail == 0 {
                    std::thread::sleep(Duration::from_millis(3));
                    if let Some(m) = &meter {
                        if let Ok(pk) = m.GetPeakValue() { max_pk = max_pk.max(pk); }
                    }
                    continue;
                }
                let n = avail.min(n_frames - written);
                if let Ok(ptr) = rc.GetBuffer(n as u32) {
                    let dst = std::slice::from_raw_parts_mut(ptr as *mut f32, n * n_ch);
                    dst.fill(0.0);
                    for j in 0..n {
                        let idx = written + j;
                        let t = idx as f32 / sr as f32;
                        let env = (PI * idx as f32 / n_frames as f32).sin().powf(0.35);
                        dst[j * n_ch + ch_i] = 0.32 * env * (2.0 * PI * freq * t).sin();
                    }
                    let _ = rc.ReleaseBuffer(n as u32, 0);
                    written += n;
                }
                if let Some(m) = &meter {
                    if let Ok(pk) = m.GetPeakValue() { max_pk = max_pk.max(pk); }
                }
            }
            // Brief silence gap while catching trailing peak
            let mut g_w = 0usize;
            while g_w < gap_frames {
                let pad = ac.GetCurrentPadding().unwrap_or(buf_frames);
                let avail = buf_frames.saturating_sub(pad) as usize;
                if avail == 0 { std::thread::sleep(Duration::from_millis(3)); continue; }
                let n = avail.min(gap_frames - g_w);
                if let Ok(ptr) = rc.GetBuffer(n as u32) {
                    std::ptr::write_bytes(ptr, 0, n * n_ch * 4);
                    let _ = rc.ReleaseBuffer(n as u32, 0);
                    g_w += n;
                }
                if let Some(m) = &meter {
                    if let Ok(pk) = m.GetPeakValue() { max_pk = max_pk.max(pk); }
                }
            }
            peaks[ch_i] = max_pk;
        }
        let _ = ac.Stop();

        let c_sur = peaks[2].min(peaks[4]).min(peaks[5]).min(peaks[6]).min(peaks[7]);
        let lfe_pk = peaks[3];
        let verdict = if meter.is_none() {
            "8-channel 7.1 tones played cleanly (endpoint peak meter unavailable)."
        } else if c_sur > 0.005 && lfe_pk > 0.005 {
            "[VERIFIED] HeSuVi 7.1 APO convolution is ACTIVE on all 8 channels (including LFE)!"
        } else if c_sur > 0.005 {
            "[INFO] Fallback 7.1->2.0 downmix active (LFE=0). Open HeSuVi & ensure Virtualization is ON."
        } else {
            "[WARN] Center/Surrounds silent — check HeSuVi Virtualization ON/OFF switch."
        };
        let row: String = ch_names.iter().enumerate().map(|(i, n)| format!("{n}={:.3}", peaks[i])).collect::<Vec<_>>().join("  ");
        Ok(format!("Endpoint: {name} ({ch}ch @ {sr} Hz)\nPeaks: {row}\nResult: {verdict}"))
    }
}
