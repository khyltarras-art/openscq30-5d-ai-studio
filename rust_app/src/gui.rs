//! Swiss Monochrome Acoustic Studio GUI (`egui` + SIMD CPU `softbuffer`).
//!
//! Synthesizes:
//! - Swiss International Style (`PAPER` #F4F4F2, `WHITE` #FFFFFF, `INK` #0D0D0D, `RULE` #D4D4CE, tabular numerals)
//! - Hallmark craft discipline (zero emojis as structural chrome, crisp 1px rules, zero card-in-card nesting)
//! - Apple HIG clarity & Reduce Motion accessibility compliance
//! - 60 FPS spring-damped UI motion (shared sliding-pill tab indicator, `ease-out-quint` transitions,
//!   animated rectilinear switches, peak-hold spectrum bars, and interactive radar telemetry)

use crate::audio_ai::{SeparatorEngine, SCENE_NAMES};
use crate::autoeq::{
    autoeq_catalog, find_autoeq_by_name, load_squiglink_peq_file, search_autoeq, AutoEqProfile,
};
use crate::gpu_vision::{
    enumerate_gpu_adapters, run_full_gpu_diagnostic, GpuAccelMode, GpuAdapterInfo, GpuCheckReport,
};
use crate::head_track::{HeadTrackConfig, HeadTrackReceiver};
use crate::hrtf_vss::{load_hesuvi_wav_hrir, SpatialParams, TelemetrySnapshot, VSS_PRESETS};
use crate::openscq30::{
    DeviceSnapshot, OpenScq30Bridge, PairedDevice, ScannedBtDevice, BUTTON_ACTIONS,
    BUTTON_GESTURES, OFFICIAL_EQ_PRESETS, R50I_SPATIAL_EQ_CURVES,
};
use crate::scnet::{start_export_file_to_4_stems_wav, StemExportJob};
use crate::settings::{
    load_settings, save_settings, NamedUserProfile, PersistentAppSettings, SavedSpatialSettings,
    SavedVideoSettings,
};
use crate::sofa_hrtf::load_sofa_hrir;
use crate::swiss_ui::{
    ease_out_quint, install_swiss_fonts_and_visuals, lerp_color, paint_icon, section_heading,
    swiss_bar, swiss_button, swiss_card_frame, swiss_pill, swiss_slider_row, swiss_toggle,
    Spring1D, SwissIcon, INK, INK_20, INK_45, INK_70, INK_HOVER, PAPER, RULE, R_CTRL, SURFACE_2,
    WHITE,
};
use crate::video_mode::{
    detect_active_video, list_all_hrir_profiles, resolve_hrir_bank, DetectedVideo, VideoAiEngine,
    VideoAnalyzerHandle, VideoModeParams, VisualFrameState, ENV_NAMES, PREV_H, PREV_W,
};
use crate::vision_objects::ObjectKind;
use crate::vss_apo::{
    download_vss_release, inspect_vss_stack, open_url, run_elevated_vss_script,
    toggle_native_vss_apo, VssStackStatus, EAPO_URL, HESUVI_URL, VBCABLE_URL, VSS_REPO_URL,
};
use crate::wasapi_engine::{
    list_wasapi_endpoints, run_native_71_channel_check, AudioEndpoint, CalibrationTestKind,
    LiveAudioEngine, SharedDspState,
};
use crate::win_tray::{
    is_autostart_enabled, set_autostart, trim_working_set, SystemEvent, TrayAndHotkeys, TrayState,
};

use crossbeam_channel::{unbounded, Receiver, Sender};
use egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

const EQ_LABELS: [&str; 8] = ["100", "200", "400", "800", "1.6k", "3.2k", "6.4k", "12.8k"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Spatial5d = 0,
    VideoSync = 1,
    EarCal = 2,
    SoundAnc = 3,
    HardwareEq = 4,
    ControlsTray = 5,
    VssApo = 6,
}

impl Tab {
    const ALL: [(Tab, SwissIcon, &'static str); 7] = [
        (Tab::Spatial5d, SwissIcon::Waves3D, "5D Surround"),
        (Tab::VideoSync, SwissIcon::FilmFrame, "Video Sync"),
        (Tab::EarCal, SwissIcon::Crosshair, "Ear Calibration"),
        (Tab::SoundAnc, SwissIcon::Headphones, "ANC & Sound"),
        (Tab::HardwareEq, SwissIcon::Sliders, "Hardware EQ"),
        (Tab::ControlsTray, SwissIcon::CpuChip, "Devices & System"),
        (Tab::VssApo, SwissIcon::GridApo, "VSS APO"),
    ];
}

enum BgResult {
    PairedInit(Vec<PairedDevice>, Option<PairedDevice>, Option<DeviceSnapshot>),
    HwSnapshot(DeviceSnapshot),
    HwWriteDone(Result<String, String>, bool),
    BtScan(Vec<ScannedBtDevice>),
    VssAction(Result<String, String>),
    ChannelCheck(Result<String, String>),
    AudioDevices(Vec<AudioEndpoint>, Vec<AudioEndpoint>),
    VideoCheck(Option<DetectedVideo>),
    GpuAdapters(Vec<GpuAdapterInfo>),
    GpuDiagnostic(GpuCheckReport),
}

pub struct StudioApp {
    tab: Tab,
    shared_dsp: Arc<SharedDspState>,
    engine: LiveAudioEngine,
    params: SpatialParams,
    telemetry: TelemetrySnapshot,
    spec_peaks: [f32; 24],

    // UI Spring Motion State
    tab_spring_x: Spring1D,
    tab_spring_w: Spring1D,
    tab_rects: [Rect; 7],
    tab_rects_ready: bool,
    tab_reveal_since: Instant,
    last_motion_frame: Instant,
    motion_active: bool,
    reduced_motion: bool,

    // Audio devices
    sinks: Vec<AudioEndpoint>,
    outputs: Vec<AudioEndpoint>,
    sel_sink_idx: usize,
    sel_out_idx: usize,
    auto_route: bool,

    // Hardware state (OpenSCQ30 native Rust Bluetooth)
    bridge: Option<Arc<OpenScq30Bridge>>,
    paired_devices: Vec<PairedDevice>,
    active_dev_idx: usize,
    hw_snap: DeviceSnapshot,
    hw_eq_db: [f32; 8],
    hw_official_eq: String,
    custom_eq_name: String,
    hw_manual_anc: i32,
    hw_adapt_sens: i32,
    hw_ambient_mode: String,
    hw_anc_mode: String,
    hw_multiscene: String,
    hw_wind_supp: bool,
    hw_surround: bool,
    hw_gaming: bool,
    hw_touch_tone: bool,
    hw_low_batt: bool,
    hw_auto_off: String,
    hw_dual_conn: bool,
    hw_buttons: [String; 8],
    hw_cyc_nc: bool,
    hw_cyc_tr: bool,
    hw_cyc_no: bool,

    // Debounced BT writes
    pending_hw: HashMap<String, String>,
    pending_hw_deadline: Option<Instant>,

    // Device manager & BT scan
    scanned_bt: Vec<ScannedBtDevice>,
    pair_mac: String,
    pair_model: String,

    // Tab 7 VSS Native APO
    vss_status: VssStackStatus,
    vss_action_msg: String,
    vss_action_ok: bool,
    ch_check_running: bool,
    ch_check_report: String,
    ch_check_ok: bool,

    // Tray, Hotkeys, Window state
    tray: TrayAndHotkeys,
    min_to_tray: bool,
    autostart: bool,
    auto_pause_bt: bool,
    paused_for_disconnect: bool,
    pub is_hidden: bool,
    pub want_visible: Option<bool>,
    pub want_quit: bool,

    // Battery notifications & Conflict Guard
    batt_l_pct: Option<i32>,
    batt_r_pct: Option<i32>,
    low_batt_notified: bool,
    conflict_dismissed: String,

    // Async channel & periodic watch timer
    bg_tx: Sender<BgResult>,
    bg_rx: Receiver<BgResult>,
    wake: Arc<dyn Fn() + Send + Sync>,
    last_watch: Instant,
    footer_msg: String,

    // Video Sync Mode
    video_params: VideoModeParams,
    gpu_adapters: Vec<GpuAdapterInfo>,
    gpu_check_running: bool,
    gpu_check_report: Option<GpuCheckReport>,
    installed_hesuvi: Vec<String>,
    visual_snap: VisualFrameState,
    video_analyzer: Option<VideoAnalyzerHandle>,
    detected_video: Option<DetectedVideo>,
    prompted_video_key: String,
    video_auto_started_engine: bool,
    last_video_poll: Instant,

    // Ear Calibration
    blind_profiles: Vec<String>,
    blind_slot: usize,
    blind_revealed: bool,
    blind_seed: u64,
    last_clap_seq: u32,
    clap_flash_until: Instant,
    cal_phase_text: String,

    // v3.0 Features: AutoEq, Head-Tracking, SCNet WAV Export, Persistent Profiles
    autoeq_profile: AutoEqProfile,
    custom_autoeq: Option<AutoEqProfile>,
    autoeq_search: String,
    head_track_cfg: HeadTrackConfig,
    head_tracker: HeadTrackReceiver,
    stem_export_job: Option<Arc<StemExportJob>>,
    saved_profiles: Vec<NamedUserProfile>,
    new_profile_name: String,
    settings_save_deadline: Option<Instant>,
    show_upper_stem_reverb: bool,
    vss_toggling: bool,
}

impl StudioApp {
    pub fn new(ctx: &egui::Context, start_minimized: bool, wake: Arc<dyn Fn() + Send + Sync>) -> Self {
        install_swiss_fonts_and_visuals(ctx);

        let shared_dsp = SharedDspState::new();
        let head_tracker = HeadTrackReceiver::new(shared_dsp.head_track.clone());
        let engine = LiveAudioEngine::new(shared_dsp.clone());
        let (bg_tx, bg_rx) = unbounded();
        let bridge = OpenScq30Bridge::new().ok().map(Arc::new);
        let (sinks, outputs) = list_wasapi_endpoints();
        let vss_status = inspect_vss_stack("R50i");
        let tray = TrayAndHotkeys::start(wake.clone());

        let mut app = Self {
            tab: Tab::Spatial5d,
            shared_dsp,
            engine,
            params: SpatialParams::default(),
            telemetry: TelemetrySnapshot::default(),
            spec_peaks: [0.0; 24],
            tab_spring_x: Spring1D::default(),
            tab_spring_w: Spring1D::default(),
            tab_rects: [Rect::NOTHING; 7],
            tab_rects_ready: false,
            tab_reveal_since: Instant::now() - Duration::from_secs(1),
            last_motion_frame: Instant::now(),
            motion_active: false,
            reduced_motion: false,
            sinks,
            outputs,
            sel_sink_idx: 0,
            sel_out_idx: 0,
            auto_route: true,
            bridge,
            paired_devices: Vec::new(),
            active_dev_idx: 0,
            hw_snap: DeviceSnapshot::default(),
            hw_eq_db: [0.0; 8],
            hw_official_eq: "SoundcoreSignature".into(),
            custom_eq_name: String::new(),
            hw_manual_anc: 5,
            hw_adapt_sens: 5,
            hw_ambient_mode: "NoiseCanceling".into(),
            hw_anc_mode: "MultiScene".into(),
            hw_multiscene: "Transport".into(),
            hw_wind_supp: false,
            hw_surround: false,
            hw_gaming: false,
            hw_touch_tone: true,
            hw_low_batt: true,
            hw_auto_off: "disabled".into(),
            hw_dual_conn: true,
            hw_buttons: std::array::from_fn(|_| "Disabled".into()),
            hw_cyc_nc: true,
            hw_cyc_tr: true,
            hw_cyc_no: true,
            pending_hw: HashMap::new(),
            pending_hw_deadline: None,
            scanned_bt: Vec::new(),
            pair_mac: String::new(),
            pair_model: "SoundcoreA3959".into(),
            vss_status,
            vss_action_msg: String::new(),
            vss_action_ok: true,
            ch_check_running: false,
            ch_check_report: "Sweeps discrete signals across FL, FR, FC, LFE, BL, BR, SL, SR and measures live WASAPI peaks.".into(),
            ch_check_ok: true,
            tray,
            min_to_tray: true,
            autostart: is_autostart_enabled(),
            auto_pause_bt: true,
            paused_for_disconnect: false,
            is_hidden: start_minimized,
            want_visible: None,
            want_quit: false,
            batt_l_pct: None,
            batt_r_pct: None,
            low_batt_notified: false,
            conflict_dismissed: String::new(),
            bg_tx,
            bg_rx,
            wake,
            last_watch: Instant::now(),
            footer_msg: "Ready — Native Bluetooth, .sofa HRTF, AutoEq 342 & Dual-Engine Stem AI".into(),
            video_params: VideoModeParams::default(),
            gpu_adapters: Vec::new(),
            gpu_check_running: false,
            gpu_check_report: None,
            installed_hesuvi: list_all_hrir_profiles(),
            visual_snap: VisualFrameState::default(),
            video_analyzer: None,
            detected_video: None,
            prompted_video_key: String::new(),
            video_auto_started_engine: false,
            last_video_poll: Instant::now() - Duration::from_secs(1),
            blind_profiles: Vec::new(),
            blind_slot: 0,
            blind_revealed: false,
            blind_seed: 0x517C_C1B7_2722_0A95,
            last_clap_seq: 0,
            clap_flash_until: Instant::now() - Duration::from_secs(1),
            cal_phase_text: String::new(),
            autoeq_profile: AutoEqProfile::default(),
            custom_autoeq: None,
            autoeq_search: String::new(),
            head_track_cfg: HeadTrackConfig::default(),
            head_tracker,
            stem_export_job: None,
            saved_profiles: Vec::new(),
            new_profile_name: String::new(),
            settings_save_deadline: None,
            show_upper_stem_reverb: true,
            vss_toggling: false,
        };
        app.restore_persistent_settings();
        app.reshuffle_blind_hesuvi();
        app.spawn_hw_init();
        app.spawn_bg(|| BgResult::GpuAdapters(enumerate_gpu_adapters()));
        app
    }

    fn trigger_native_vss_apo_toggle(&mut self, enable: bool) {
        if self.vss_toggling {
            return;
        }
        let guid = self.vss_status.headset_guid.clone();
        if guid.is_empty() {
            let msg = "No headset GUID found — connect Bluetooth headset and click Re-Check in VSS APO tab.".to_string();
            self.vss_action_ok = false;
            self.vss_action_msg = msg.clone();
            self.footer_msg = msg;
            return;
        }
        if enable && self.engine.is_live {
            // Prevent double-HRTF when enabling Native Windows VSS APO!
            self.toggle_live_engine();
        }
        self.vss_toggling = true;
        let msg = if enable {
            "Enabling Native VSS APO (approve UAC prompt)…".to_string()
        } else {
            "Disabling Native VSS APO (approve UAC prompt)…".to_string()
        };
        self.vss_action_msg = msg.clone();
        self.footer_msg = msg;
        self.spawn_bg(move || BgResult::VssAction(toggle_native_vss_apo(&guid, enable)));
    }

    fn switch_tab(&mut self, next: Tab) {
        if self.tab != next {
            self.tab = next;
            self.tab_reveal_since = Instant::now();
            self.motion_active = true;
        }
    }

    fn restore_persistent_settings(&mut self) {
        if let Some(cfg) = load_settings() {
            cfg.spatial.apply_to(&mut self.params);
            cfg.video.apply_to(&mut self.video_params);
            self.auto_route = cfg.auto_route;
            self.reduced_motion = cfg.reduced_motion;
            self.head_track_cfg = cfg.head_track;
            self.saved_profiles = cfg.saved_profiles;
            self.custom_autoeq = cfg.custom_autoeq.clone();
            if let Some(custom) = cfg.custom_autoeq.filter(|c| c.name == cfg.autoeq_name) {
                self.autoeq_profile = custom;
            } else if !cfg.autoeq_name.is_empty() {
                if let Some(found) = find_autoeq_by_name(&cfg.autoeq_name) {
                    self.autoeq_profile = found;
                }
            }
            if let Some(path_str) = self.params.custom_hrir_path.clone() {
                let p = std::path::PathBuf::from(&path_str);
                if p.is_file() {
                    let _ = self.load_custom_hrir_or_sofa(&p);
                }
            }
            self.head_tracker.sync(&self.head_track_cfg);
        }
        self.sync_params_to_dsp_inner();
    }

    fn build_persistent_settings(&self) -> PersistentAppSettings {
        PersistentAppSettings {
            version: 3,
            spatial: SavedSpatialSettings::from_params(&self.params),
            video: SavedVideoSettings::from_params(&self.video_params),
            autoeq_name: self.autoeq_profile.name.clone(),
            custom_autoeq: self.custom_autoeq.clone(),
            head_track: self.head_track_cfg.clone(),
            auto_route: self.auto_route,
            reduced_motion: self.reduced_motion,
            saved_profiles: self.saved_profiles.clone(),
        }
    }

    fn persist_settings_now(&mut self) {
        self.settings_save_deadline = None;
        let _ = save_settings(&self.build_persistent_settings());
    }

    fn load_custom_hrir_or_sofa(&mut self, path: &std::path::Path) -> Result<String, String> {
        let is_sofa = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("sofa"));
        let (bank, msg) = if is_sofa {
            let (b, info) = load_sofa_hrir(path, self.params.head_size, self.params.sofa_room_ext)?;
            let m = format!(
                "Loaded .sofa HRTF: {} ({} taps, ITD={}, Room Ext {:.0}%)",
                info.name,
                info.filter_len,
                if info.has_delays { "exact" } else { "embedded" },
                self.params.sofa_room_ext * 100.0
            );
            (b, m)
        } else {
            let b = load_hesuvi_wav_hrir(path, self.params.head_size)?;
            let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
            (b, format!("Loaded HeSuVi HRIR: {name}"))
        };
        let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
        self.params.custom_hrir_name = Some(name);
        self.params.custom_hrir_path = Some(path.to_string_lossy().to_string());
        if let Ok(mut g) = self.shared_dsp.pending_hrir.lock() {
            *g = Some(bank);
        }
        Ok(msg)
    }

    fn spawn_bg<F: FnOnce() -> BgResult + Send + 'static>(&self, f: F) {
        let tx = self.bg_tx.clone();
        let wake = self.wake.clone();
        std::thread::spawn(move || {
            let _ = tx.send(f());
            (wake)();
        });
    }

    fn sync_params_to_dsp_inner(&self) {
        if let Ok(mut p) = self.shared_dsp.params.lock() {
            *p = self.params.clone();
        }
        if let Ok(mut vp) = self.shared_dsp.video_params.lock() {
            *vp = self.video_params.clone();
        }
        if let Ok(mut aeq) = self.shared_dsp.autoeq_profile.lock() {
            *aeq = self.autoeq_profile.clone();
        }
    }

    fn sync_params_to_dsp(&mut self) {
        self.sync_params_to_dsp_inner();
        self.settings_save_deadline = Some(Instant::now() + Duration::from_millis(800));
    }

    fn spawn_hw_init(&mut self) {
        let Some(br) = self.bridge.clone() else {
            self.footer_msg = "Native Soundcore Bluetooth session unavailable".into();
            return;
        };
        self.spawn_bg(move || {
            let mut devs = br.list_paired_devices();
            if devs.is_empty() {
                for b in OpenScq30Bridge::scan_windows_bluetooth() {
                    if b.suggested_model == "SoundcoreA3959" {
                        let _ = br.add_paired_device(&b.mac, "SoundcoreA3959", false);
                        devs = br.list_paired_devices();
                        break;
                    }
                }
            }
            let chosen = devs
                .iter()
                .find(|d| d.model == "SoundcoreA3959" && !d.is_demo)
                .or_else(|| devs.first())
                .cloned();
            let snap = chosen.as_ref().map(|d| br.fetch_full_snapshot(d));
            BgResult::PairedInit(devs, chosen, snap)
        });
    }

    fn spawn_hw_refresh(&mut self) {
        let (Some(br), Some(dev)) = (self.bridge.clone(), self.paired_devices.get(self.active_dev_idx).cloned()) else {
            self.spawn_hw_init();
            return;
        };
        self.footer_msg = format!("Syncing hardware with {} ({})…", dev.model, dev.mac_address);
        self.spawn_bg(move || BgResult::HwSnapshot(br.fetch_full_snapshot(&dev)));
    }

    fn queue_hw_write(&mut self, key: &str, val: &str) {
        self.pending_hw.insert(key.to_string(), val.to_string());
        if val == "true" || val == "false" {
            self.hw_snap.values.insert(key.to_string(), serde_json::Value::Bool(val == "true"));
        }
        self.pending_hw_deadline = Some(Instant::now() + Duration::from_millis(320));
    }

    fn flush_debounced_hw(&mut self) {
        let Some(dl) = self.pending_hw_deadline else { return; };
        if Instant::now() < dl { return; }
        self.pending_hw_deadline = None;
        if self.pending_hw.is_empty() { return; }
        let batch: Vec<(String, String)> = self.pending_hw.drain().collect();
        self.send_hw_batch(batch, false);
    }

    fn send_hw_batch(&mut self, batch: Vec<(String, String)>, refresh_after: bool) {
        let (Some(br), Some(dev)) = (self.bridge.clone(), self.paired_devices.get(self.active_dev_idx).cloned()) else {
            return;
        };
        let summary = batch.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", ");
        self.footer_msg = format!("Writing Bluetooth setting: {summary}…");
        self.spawn_bg(move || {
            let res = br.set_settings(&dev.mac_address, &batch).map(|_| summary);
            BgResult::HwWriteDone(res, refresh_after)
        });
    }

    fn apply_hw_snapshot(&mut self, snap: DeviceSnapshot) {
        self.hw_snap = snap;
        if !self.hw_snap.connected { return; }

        let (_tl, pl, chg_l) = self.hw_snap.parse_battery("Left", "isChargingLeft");
        let (_tr, pr, chg_r) = self.hw_snap.parse_battery("Right", "isChargingRight");
        self.batt_l_pct = pl;
        self.batt_r_pct = pr;

        let is_low = (pl.is_some_and(|p| p <= 20) && !chg_l) || (pr.is_some_and(|p| p <= 20) && !chg_r);
        if is_low && !self.low_batt_notified && !self.hw_snap.is_demo {
            self.low_batt_notified = true;
            self.tray.notify(
                "Soundcore R50i NC — Low Battery",
                &format!(
                    "Left: {}%  Right: {}%",
                    pl.map(|x| x.to_string()).unwrap_or_else(|| "--".into()),
                    pr.map(|x| x.to_string()).unwrap_or_else(|| "--".into())
                ),
            );
        } else if !is_low {
            self.low_batt_notified = false;
        }

        if let Some(s) = self.hw_snap.get_str("ambientSoundMode") { self.hw_ambient_mode = s; }
        if let Some(s) = self.hw_snap.get_str("noiseCancelingMode") { self.hw_anc_mode = s; }
        if let Some(s) = self.hw_snap.get_str("multiSceneNoiseCanceling") { self.hw_multiscene = s; }
        self.hw_manual_anc = self.hw_snap.get_i32("manualNoiseCanceling", 5);
        self.hw_adapt_sens = self.hw_snap.get_i32("adaptiveNoiseCancelingSensitivityLevel", 5);
        self.hw_wind_supp = self.hw_snap.get_bool("windNoiseSuppression");
        self.hw_surround = self.hw_snap.get_bool("surroundSound");
        self.hw_gaming = self.hw_snap.get_bool("gamingMode");
        self.hw_touch_tone = self.hw_snap.get_bool("touchTone");
        self.hw_low_batt = self.hw_snap.get_bool("lowBatteryPrompt");
        if let Some(s) = self.hw_snap.get_str("autoPowerOff") { self.hw_auto_off = s; }
        self.hw_dual_conn = self.hw_snap.get_bool("dualConnections");
        if let Some(eq) = self.hw_snap.get_eq_db() { self.hw_eq_db = eq; }
        if let Some(p) = self.hw_snap.get_str("presetEqualizerProfile") { self.hw_official_eq = p; }
        for (i, (sid, _)) in BUTTON_GESTURES.iter().enumerate() {
            self.hw_buttons[i] = self.hw_snap.get_str(sid).unwrap_or_else(|| "Disabled".into());
        }
        self.hw_cyc_nc = self.hw_snap.get_bool("noiseCancelingModeInCycle");
        self.hw_cyc_tr = self.hw_snap.get_bool("transparencyModeInCycle");
        self.hw_cyc_no = self.hw_snap.get_bool("normalModeInCycle");
        self.footer_msg = format!("Synced {} ({}).", self.hw_snap.model, self.hw_snap.mac_address);
    }

    fn toggle_live_engine(&mut self) {
        if self.engine.is_live {
            self.engine.stop_all();
            self.video_analyzer = None;
            self.video_params.enabled = false;
            self.video_auto_started_engine = false;
            self.paused_for_disconnect = false;
            self.footer_msg = "Engine stopped — Windows default audio restored.".into();
            return;
        }
        let (Some(sink), Some(out)) = (self.sinks.get(self.sel_sink_idx).cloned(), self.outputs.get(self.sel_out_idx).cloned()) else {
            self.footer_msg = "Select a capture sink and output headset.".into();
            return;
        };
        self.sync_params_to_dsp();
        match self.engine.start_live(&sink, &out, self.auto_route, self.video_params.enabled) {
            Ok(m) => {
                self.paused_for_disconnect = false;
                self.footer_msg = m;
            }
            Err(e) => {
                self.footer_msg = format!("Audio Engine Error: {e}");
                if let Ok(mut st) = self.shared_dsp.status_text.lock() { *st = format!("Error: {e}"); }
            }
        }
    }

    fn enable_video_mode(&mut self, target: Option<DetectedVideo>) {
        self.tray.hide_video_prompt();
        let was_live = self.engine.is_live && !self.engine.is_video_mode;
        self.video_auto_started_engine = !was_live;
        self.video_params.enabled = true;
        self.params.enabled = true;
        if let Some(t) = target.as_ref() {
            self.prompted_video_key = t.source_key.clone();
            self.detected_video = Some(t.clone());
        }
        let active_target = target.or_else(|| self.detected_video.clone());
        self.sync_params_to_dsp();

        self.video_analyzer = Some(VideoAnalyzerHandle::start(
            self.shared_dsp.visual_state.clone(),
            self.shared_dsp.av_bridge.clone(),
            active_target.as_ref(),
            self.video_params.gpu_mode,
        ));

        let (Some(sink), Some(out)) = (self.sinks.get(self.sel_sink_idx).cloned(), self.outputs.get(self.sel_out_idx).cloned()) else {
            self.footer_msg = "Video analyzer started (select Sink & Output headset).".into();
            return;
        };
        match self.engine.start_live(&sink, &out, self.auto_route, true) {
            Ok(_) => {
                self.paused_for_disconnect = false;
                let src = active_target
                    .as_ref()
                    .map(|d| format!("{} — {}", d.app_label, d.media_title))
                    .unwrap_or_else(|| "Active Screen".into());
                self.footer_msg = format!("Video Sync Live (5.3 ms Cinema 7.1.2) — {src}");
                if self.video_params.auto_gaming_mode && self.hw_snap.connected && !self.hw_gaming {
                    self.hw_gaming = true;
                    self.queue_hw_write("gamingMode", "true");
                }
            }
            Err(e) => {
                self.video_analyzer = None;
                self.video_params.enabled = false;
                self.footer_msg = format!("Video Sync Error: {e}");
            }
        }
    }

    fn disable_video_mode(&mut self) {
        self.video_analyzer = None;
        self.video_params.enabled = false;
        self.sync_params_to_dsp();
        if self.engine.is_live {
            if self.video_auto_started_engine {
                self.engine.stop_all();
                self.video_auto_started_engine = false;
                self.footer_msg = "Video Sync OFF — Windows default audio restored.".into();
            } else if let (Some(sink), Some(out)) = (self.sinks.get(self.sel_sink_idx).cloned(), self.outputs.get(self.sel_out_idx).cloned()) {
                let _ = self.engine.start_live(&sink, &out, self.auto_route, false);
                self.footer_msg = "Video Sync OFF — switched to 5D Surround.".into();
            }
        } else {
            self.footer_msg = "Video Sync OFF.".into();
        }
    }

    fn toggle_video_mode(&mut self) {
        if self.video_params.enabled {
            self.disable_video_mode();
        } else {
            let cur = self.detected_video.clone();
            self.enable_video_mode(cur);
        }
    }

    fn reshuffle_blind_hesuvi(&mut self) {
        let mut top: Vec<String> = self.installed_hesuvi.iter().take(6).cloned().collect();
        if top.is_empty() {
            top = vec!["Built-in: Dolby-Style Cinema 7.1".into()];
        }
        let mut rng = self.blind_seed ^ (std::time::SystemTime::now().elapsed().map(|d| d.subsec_nanos() as u64).unwrap_or(17));
        for i in (1..top.len()).rev() {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            let j = (rng as usize) % (i + 1);
            top.swap(i, j);
        }
        self.blind_profiles = top;
        self.blind_slot = 0;
        self.blind_revealed = false;
        self.shared_dsp.cal_blind_slot.store(0, Ordering::Relaxed);
    }

    fn apply_winning_hesuvi(&mut self, profile_name: &str) {
        self.video_params.hesuvi_profile = profile_name.to_string();
        let bank = resolve_hrir_bank(profile_name, self.params.head_size);
        self.params.custom_hrir_name = Some(profile_name.to_string());
        if let Ok(mut g) = self.shared_dsp.pending_hrir.lock() {
            *g = Some(bank);
        }
        self.sync_params_to_dsp();
        self.footer_msg = format!("Applied HRTF '{profile_name}' across 5D Surround & Video Sync.");
    }

    fn sync_r50i_for_pc_5d(&mut self) {
        let eq_csv = R50I_SPATIAL_EQ_CURVES[0].1.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
        self.hw_gaming = true;
        self.hw_surround = false;
        self.send_hw_batch(
            vec![
                ("gamingMode".into(), "true".into()),
                ("surroundSound".into(), "false".into()),
                ("volumeAdjustments".into(), eq_csv),
            ],
            true,
        );
    }

    pub fn handle_close_requested(&mut self) -> bool {
        self.persist_settings_now();
        if self.min_to_tray && !self.want_quit {
            self.is_hidden = true;
            self.want_visible = Some(false);
            trim_working_set();
            self.tray.notify("Minimized to System Tray", "OpenSCQ30 5D AI Studio stays active in background.");
            false
        } else {
            self.head_tracker.stop();
            self.engine.stop_all();
            self.tray.stop();
            true
        }
    }

    pub fn shutdown(&mut self) {
        self.persist_settings_now();
        self.head_tracker.stop();
        self.video_analyzer = None;
        self.engine.stop_all();
        self.tray.stop();
    }

    pub fn next_wake_delay(&self) -> Duration {
        let mut delay = Duration::from_secs(12)
            .saturating_sub(self.last_watch.elapsed())
            .max(Duration::from_millis(500));
        if self.video_params.auto_detect_popup || self.video_params.enabled {
            let v_wait = Duration::from_millis(2500)
                .saturating_sub(self.last_video_poll.elapsed())
                .max(Duration::from_millis(250));
            delay = delay.min(v_wait);
        }
        if let Some(dl) = self.pending_hw_deadline {
            delay = delay.min(dl.saturating_duration_since(Instant::now()).max(Duration::from_millis(10)));
        }
        if !self.is_hidden && self.motion_active {
            delay = delay.min(Duration::from_millis(16)); // 60 FPS smooth springs!
        } else if (self.engine.is_active() || self.video_params.enabled) && !self.is_hidden {
            delay = delay.min(Duration::from_millis(33));
        }
        delay
    }

    pub fn process_events_and_timers(&mut self) -> bool {
        let mut changed = false;

        while let Ok(res) = self.bg_rx.try_recv() {
            changed = true;
            match res {
                BgResult::PairedInit(devs, chosen, snap) => {
                    self.paired_devices = devs;
                    if let Some(c) = chosen {
                        if let Some(idx) = self.paired_devices.iter().position(|d| d.mac_address == c.mac_address) {
                            self.active_dev_idx = idx;
                        }
                    }
                    if let Some(s) = snap { self.apply_hw_snapshot(s); }
                }
                BgResult::HwSnapshot(s) => self.apply_hw_snapshot(s),
                BgResult::HwWriteDone(r, refresh) => {
                    match r {
                        Ok(s) => {
                            self.footer_msg = format!("Bluetooth synced: {s}");
                            if refresh { self.spawn_hw_refresh(); }
                        }
                        Err(e) => self.footer_msg = format!("Bluetooth write error: {e}"),
                    }
                }
                BgResult::BtScan(list) => {
                    if let Some(first) = list.first() {
                        self.pair_mac = first.mac.clone();
                    }
                    self.scanned_bt = list;
                }
                BgResult::VssAction(r) => {
                    self.vss_toggling = false;
                    match r {
                        Ok(m) => {
                            self.vss_action_ok = true;
                            self.footer_msg = m.clone();
                            self.vss_action_msg = m;
                        }
                        Err(e) => {
                            self.vss_action_ok = false;
                            self.footer_msg = format!("VSS APO: {e}");
                            self.vss_action_msg = e;
                        }
                    }
                    self.vss_status = inspect_vss_stack("R50i");
                }
                BgResult::ChannelCheck(r) => {
                    self.ch_check_running = false;
                    match r {
                        Ok(m) => { self.ch_check_ok = true; self.ch_check_report = m; }
                        Err(e) => { self.ch_check_ok = false; self.ch_check_report = e; }
                    }
                }
                BgResult::AudioDevices(sinks, outs) => {
                    let prev_sink = self.sinks.get(self.sel_sink_idx).map(|d| d.id.clone());
                    let prev_out = self.outputs.get(self.sel_out_idx).map(|d| d.id.clone());
                    self.sinks = sinks;
                    self.outputs = outs;
                    self.sel_sink_idx = prev_sink.and_then(|id| self.sinks.iter().position(|d| d.id == id)).unwrap_or(0);
                    self.sel_out_idx = prev_out.and_then(|id| self.outputs.iter().position(|d| d.id == id)).unwrap_or(0);

                    let r50i_out = self.outputs.iter().find(|o| {
                        let l = o.name.to_lowercase();
                        l.contains("r50i") && !l.contains("hands-free")
                    }).cloned();

                    if self.auto_pause_bt {
                        if self.engine.is_live && self.engine.active_out_name.to_lowercase().contains("r50i") && r50i_out.is_none() {
                            self.engine.stop_all();
                            self.paused_for_disconnect = true;
                            if let Ok(mut st) = self.shared_dsp.status_text.lock() {
                                *st = "Auto-paused (headset disconnected — waiting to reconnect)".into();
                            }
                        } else if self.paused_for_disconnect {
                            if let (Some(r50), Some(sink)) = (r50i_out.as_ref(), self.sinks.get(self.sel_sink_idx).cloned()) {
                                self.sync_params_to_dsp();
                                if self.engine.start_live(&sink, r50, self.auto_route, self.video_params.enabled).is_ok() {
                                    self.paused_for_disconnect = false;
                                    self.tray.notify("R50i NC Reconnected", "Resumed Live 5D Surround.");
                                }
                            }
                        }
                    }
                    if !self.hw_snap.connected && r50i_out.is_some() {
                        self.spawn_hw_refresh();
                    }
                }
                BgResult::VideoCheck(found) => {
                    match found {
                        Some(vid) => {
                            if let Some(an) = &self.video_analyzer {
                                an.update_target(vid.hwnd);
                                if let Ok(mut vs) = self.shared_dsp.visual_state.try_lock() {
                                    vs.target_app = vid.app_label.clone();
                                    vs.target_title = vid.media_title.clone();
                                }
                            }
                            let is_new = vid.source_key != self.prompted_video_key;
                            self.detected_video = Some(vid.clone());
                            if is_new && self.video_params.auto_detect_popup && !self.video_params.enabled {
                                self.prompted_video_key = vid.source_key.clone();
                                self.tray.show_video_prompt(&vid.app_label, &vid.media_title);
                            }
                        }
                        None => {
                            if self.detected_video.is_some() {
                                self.detected_video = None;
                                if !self.video_params.enabled {
                                    self.prompted_video_key.clear();
                                    self.tray.hide_video_prompt();
                                }
                            }
                        }
                    }
                }
                BgResult::GpuAdapters(list) => {
                    let any_compute = list.iter().any(|a| a.supports_compute);
                    if !any_compute && self.video_params.gpu_mode != GpuAccelMode::Off {
                        self.video_params.gpu_mode = GpuAccelMode::Off;
                        self.sync_params_to_dsp();
                    }
                    self.gpu_adapters = list;
                }
                BgResult::GpuDiagnostic(rep) => {
                    self.gpu_check_running = false;
                    self.gpu_adapters = rep.adapters.clone();
                    self.footer_msg = rep.summary_line.clone();
                    self.gpu_check_report = Some(rep);
                }
            }
        }

        while let Ok(ev) = self.tray.rx.try_recv() {
            changed = true;
            match ev {
                SystemEvent::ShowWindow => {
                    self.is_hidden = false;
                    self.want_visible = Some(true);
                }
                SystemEvent::Toggle5d => {
                    self.params.enabled = !self.params.enabled;
                    self.sync_params_to_dsp();
                    self.footer_msg = if self.params.enabled { "5D Surround: Enabled".into() } else { "5D Surround: Bypass".into() };
                }
                SystemEvent::ToggleLive => self.toggle_live_engine(),
                SystemEvent::ToggleVideoMode => self.toggle_video_mode(),
                SystemEvent::AcceptVideoPrompt => {
                    let cur = self.detected_video.clone();
                    self.enable_video_mode(cur);
                }
                SystemEvent::DismissVideoPrompt => {
                    if let Some(d) = &self.detected_video {
                        self.prompted_video_key = d.source_key.clone();
                    }
                    self.footer_msg = "Video prompt dismissed.".into();
                }
                SystemEvent::CycleAnc => {
                    self.hw_ambient_mode = match self.hw_ambient_mode.as_str() {
                        "NoiseCanceling" => "Transparency".into(),
                        "Transparency" => "Normal".into(),
                        _ => "NoiseCanceling".into(),
                    };
                    let v = self.hw_ambient_mode.clone();
                    self.queue_hw_write("ambientSoundMode", &v);
                }
                SystemEvent::ToggleGaming => {
                    self.hw_gaming = !self.hw_gaming;
                    let v = if self.hw_gaming { "true" } else { "false" };
                    self.queue_hw_write("gamingMode", v);
                }
                SystemEvent::ToggleLockScene => {
                    self.params.scene_locked = !self.params.scene_locked;
                    self.sync_params_to_dsp();
                    self.footer_msg = if self.params.scene_locked { "AI Scene: Locked".into() } else { "AI Scene: Auto".into() };
                }
                SystemEvent::QuitApp => {
                    self.shutdown();
                    self.want_quit = true;
                }
            }
        }

        self.flush_debounced_hw();
        if let Some(dl) = self.settings_save_deadline {
            if Instant::now() >= dl {
                self.persist_settings_now();
            }
        }
        self.engine.poll_finished();

        if self.engine.is_active() {
            if let Ok(t) = self.shared_dsp.telemetry.try_lock() {
                self.telemetry = t.clone();
            }
            let cseq = self.shared_dsp.cal_clap_seq.load(Ordering::Relaxed);
            if cseq != self.last_clap_seq {
                self.last_clap_seq = cseq;
                self.clap_flash_until = Instant::now() + Duration::from_millis(145);
            }
            if let Ok(pl) = self.shared_dsp.cal_phase_label.try_lock() {
                self.cal_phase_text = pl.clone();
            }
            changed = true;
        } else if !self.cal_phase_text.is_empty() {
            self.cal_phase_text.clear();
        }
        if self.video_params.enabled {
            if let Ok(vs) = self.shared_dsp.visual_state.try_lock() {
                self.visual_snap = vs.clone();
            }
            changed = true;
        }

        let low_b = self.batt_l_pct.is_some_and(|p| p <= 20) || self.batt_r_pct.is_some_and(|p| p <= 20);
        let t_state = if low_b {
            TrayState::LowBatt
        } else if self.video_params.enabled && self.engine.is_live {
            TrayState::VideoSync
        } else if self.engine.is_live && self.params.enabled {
            if self.params.ai_adaptive { TrayState::LiveAi } else { TrayState::Live5d }
        } else {
            TrayState::Idle
        };
        let batt = match (self.batt_l_pct, self.batt_r_pct) {
            (Some(l), Some(r)) => format!("L:{l}% R:{r}%"),
            _ => "Standby".into(),
        };
        let mode = if self.video_params.enabled && self.engine.is_live {
            let env_i = self.video_params.override_env.unwrap_or(self.visual_snap.dominant_env);
            format!("Video ({})", ENV_NAMES[env_i.min(6)])
        } else if self.engine.is_live && self.params.enabled {
            format!("5D ({})", SCENE_NAMES[self.telemetry.ai.scene_idx])
        } else {
            "Idle".into()
        };
        self.tray.update_status(t_state, &format!("OpenSCQ30 5D AI | {mode} | {batt}"));

        if (self.video_params.auto_detect_popup || self.video_params.enabled)
            && self.last_video_poll.elapsed() >= Duration::from_millis(2500)
        {
            self.last_video_poll = Instant::now();
            self.spawn_bg(|| BgResult::VideoCheck(detect_active_video()));
        }

        if self.last_watch.elapsed() >= Duration::from_secs(12) {
            self.last_watch = Instant::now();
            self.spawn_bg(|| {
                let (s, o) = list_wasapi_endpoints();
                BgResult::AudioDevices(s, o)
            });
        }
        changed
    }

    pub fn draw_ui(&mut self, ctx: &egui::Context) {
        self.process_events_and_timers();
        let active_audio = self.engine.is_active();
        if self.is_hidden {
            return;
        }

        let dt = self.last_motion_frame.elapsed().as_secs_f32();
        self.last_motion_frame = Instant::now();

        // Universal Drag-and-Drop: Audio -> SCNet 4-Stem WAV | .sofa -> HRTF | .txt -> squig.link AutoEQ
        let dropped: Vec<std::path::PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        for path in dropped {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
            if ext == "sofa" {
                match self.load_custom_hrir_or_sofa(&path) {
                    Ok(m) => {
                        self.video_params.hesuvi_profile = path.to_string_lossy().to_string();
                        self.footer_msg = m;
                        self.sync_params_to_dsp();
                    }
                    Err(e) => self.footer_msg = format!("SOFA error: {e}"),
                }
            } else if ext == "txt" {
                match load_squiglink_peq_file(&path) {
                    Ok(prof) => {
                        self.footer_msg = format!("Imported AutoEq: {} ({} filters)", prof.name, prof.filters.len());
                        self.custom_autoeq = Some(prof.clone());
                        self.autoeq_profile = prof;
                        self.params.r50i_autoeq = true;
                        self.sync_params_to_dsp();
                    }
                    Err(e) => self.footer_msg = format!("AutoEq error: {e}"),
                }
            } else if matches!(ext.as_str(), "mp3" | "wav" | "flac" | "ogg" | "m4a") {
                self.stem_export_job = Some(start_export_file_to_4_stems_wav(path.clone()));
                self.footer_msg = format!("Exporting 5 WAV stems for '{}'…", path.file_name().unwrap_or_default().to_string_lossy());
            }
        }

        // 1. SWISS TOP HEADER SHEET (White sheet + 1px Ink/Rule border)
        egui::TopBottomPanel::top("swiss_header")
            .frame(
                egui::Frame::NONE
                    .fill(WHITE)
                    .stroke(Stroke::new(1.0_f32, RULE))
                    .inner_margin(egui::Margin::symmetric(18, 12)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("OPENSCQ30").size(16.0).strong().color(INK));
                            ui.label(RichText::new("5D AI STUDIO").size(16.0).color(INK_70));
                            egui::Frame::NONE
                                .fill(INK)
                                .corner_radius(R_CTRL)
                                .inner_margin(egui::Margin::symmetric(5, 1))
                                .show(ui, |ui| {
                                    ui.label(RichText::new("v3.1.2").monospace().size(9.8).color(WHITE));
                                });
                            if active_audio && self.telemetry.ai_sleeping {
                                ui.add_space(6.0);
                                egui::Frame::NONE
                                    .fill(SURFACE_2)
                                    .stroke(Stroke::new(1.0_f32, INK))
                                    .corner_radius(R_CTRL)
                                    .inner_margin(egui::Margin::symmetric(6, 1))
                                    .show(ui, |ui| {
                                        ui.label(RichText::new("0% CPU SLEEP").monospace().size(9.5).color(INK));
                                    });
                            }
                        });
                        if self.hw_snap.connected {
                            let name = if self.hw_snap.model == "SoundcoreA3959" { "Soundcore R50i NC (A3959)" } else { &self.hw_snap.model };
                            let tag = if self.hw_snap.is_demo { " — Demo" } else { " — Connected" };
                            ui.label(RichText::new(format!("{name} ({}){tag}", self.hw_snap.mac_address)).size(11.0).color(INK_70));
                        } else if !self.hw_snap.mac_address.is_empty() {
                            ui.label(RichText::new(format!("Waiting for Bluetooth ({})", self.hw_snap.mac_address)).size(11.0).color(INK_45));
                        } else {
                            ui.label(RichText::new("Universal Spatial Audio — Works with any headphones + Soundcore Bluetooth").size(11.0).color(INK_70));
                        }
                    });

                    ui.add_space(16.0);
                    // Hardware Telemetry Box (Battery & FW)
                    egui::Frame::NONE
                        .fill(PAPER)
                        .stroke(Stroke::new(1.0_f32, RULE))
                        .corner_radius(R_CTRL)
                        .inner_margin(egui::Margin::symmetric(10, 5))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let (tl, _pl, _) = self.hw_snap.parse_battery("Left", "isChargingLeft");
                                let (tr, _pr, _) = self.hw_snap.parse_battery("Right", "isChargingRight");
                                let fw = self.hw_snap.get_str("firmwareVersionLeft").unwrap_or_else(|| "--".into());
                                ui.label(RichText::new(format!("{tl}   {tr}   FW {fw}")).monospace().size(10.5).color(INK));
                            });
                        });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Primary 5D / VSS Solid Ink Inversion Button
                        let lbl_5d = if self.params.enabled { "5D / VSS: ON" } else { "5D / VSS: OFF" };
                        if swiss_button(ui, lbl_5d, Some(SwissIcon::Waves3D), self.params.enabled, Vec2::new(108.0, 32.0)).clicked() {
                            self.params.enabled = !self.params.enabled;
                            self.sync_params_to_dsp();
                        }

                        // Volume-Matched A/B Bypass
                        let ab_on = self.params.volume_matched_ab;
                        let ab_lbl = if ab_on && active_audio {
                            format!("A/B {:+.1} dB", self.telemetry.ab_match_db)
                        } else if ab_on {
                            "A/B Match".into()
                        } else {
                            "A/B Raw".into()
                        };
                        if swiss_button(ui, &ab_lbl, None, false, Vec2::new(78.0, 32.0))
                            .on_hover_text("Click-free equal-loudness (±0.1 dB) A/B bypass")
                            .clicked()
                        {
                            self.params.volume_matched_ab = !self.params.volume_matched_ab;
                            self.sync_params_to_dsp();
                        }

                        // Video Sync Toggle
                        let v_lbl = if self.video_params.enabled { "Video: ON" } else { "Video Sync" };
                        if swiss_button(ui, v_lbl, Some(SwissIcon::FilmFrame), self.video_params.enabled, Vec2::new(98.0, 32.0)).clicked() {
                            self.toggle_video_mode();
                        }

                        // Refresh BT + Audio Devices
                        if swiss_button(ui, "Refresh", Some(SwissIcon::Refresh), false, Vec2::new(78.0, 32.0)).clicked() {
                            self.spawn_hw_refresh();
                            self.spawn_bg(|| {
                                let (s, o) = list_wasapi_endpoints();
                                BgResult::AudioDevices(s, o)
                            });
                        }

                        // Sync R50i NC for 5D
                        if swiss_button(ui, "Sync R50i", Some(SwissIcon::Bluetooth), false, Vec2::new(84.0, 32.0)).clicked() {
                            self.sync_r50i_for_pc_5d();
                        }
                    });
                });
            });

        // 2. HARDWARE CONFLICT GUARD BANNER
        self.render_conflict_banner(ctx, active_audio);

        // 3. SWISS NAVIGATION BAR WITH SHARED-LAYOUT SPRING SLIDING PILL
        let mut spring_still_moving = false;
        egui::TopBottomPanel::top("swiss_nav")
            .frame(
                egui::Frame::NONE
                    .fill(PAPER)
                    .stroke(Stroke::new(1.0_f32, RULE))
                    .inner_margin(egui::Margin::symmetric(18, 8)),
            )
            .show(ctx, |ui| {
                let sel_idx = self.tab as usize;
                // Advance spring physics BEFORE painting sliding pill behind labels
                if self.tab_rects_ready {
                    let target_r = self.tab_rects[sel_idx];
                    let mx = self.tab_spring_x.step(target_r.min.x, dt, 460.0, 34.0, self.reduced_motion);
                    let mw = self.tab_spring_w.step(target_r.width(), dt, 460.0, 34.0, self.reduced_motion);
                    spring_still_moving = mx || mw;

                    let pill_r = Rect::from_min_size(
                        Pos2::new(self.tab_spring_x.pos, target_r.min.y),
                        Vec2::new(self.tab_spring_w.pos.max(20.0), target_r.height()),
                    );
                    ui.painter().rect_filled(pill_r, R_CTRL as f32, INK);
                }

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    for (idx, (t, icon, lbl)) in Tab::ALL.iter().enumerate() {
                        let sel = self.tab == *t;
                        let font = FontId::proportional(11.4);
                        let galley = ui.painter().layout_no_wrap(lbl.to_string(), font.clone(), INK);
                        let w = galley.size().x + 42.0;
                        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 30.0), Sense::click());
                        self.tab_rects[idx] = rect;

                        if resp.clicked() {
                            self.switch_tab(*t);
                        }

                        // Subtle border on hover or Video-Active indicator when VideoSync tab isn't selected
                        let hov_t = ctx.animate_bool_with_time(resp.id.with("th"), resp.hovered() && !sel, 0.12);
                        if !sel {
                            if hov_t > 0.02 {
                                ui.painter().rect_filled(rect, R_CTRL as f32, lerp_color(PAPER, SURFACE_2, hov_t));
                            }
                            if *t == Tab::VideoSync && self.video_params.enabled {
                                ui.painter().rect_stroke(rect, R_CTRL as f32, Stroke::new(1.0_f32, INK), egui::StrokeKind::Inside);
                            }
                        } else if !self.tab_rects_ready {
                            ui.painter().rect_filled(rect, R_CTRL as f32, INK);
                        }

                        let act_t = ctx.animate_bool_with_time(resp.id.with("ta"), sel, if self.reduced_motion { 0.0 } else { 0.14 });
                        let fg = lerp_color(INK_70, WHITE, act_t);
                        let num_fg = lerp_color(INK_45, Color32::from_rgb(185, 185, 185), act_t);
                        paint_icon(ui.painter(), Pos2::new(rect.left() + 13.0, rect.center().y), 12.0, *icon, fg);
                        ui.painter().text(
                            Pos2::new(rect.left() + 24.0, rect.center().y),
                            Align2::LEFT_CENTER,
                            *lbl,
                            font,
                            fg,
                        );
                        // Small active dot if VideoSync running
                        if *t == Tab::VideoSync && self.video_params.enabled {
                            ui.painter().circle_filled(Pos2::new(rect.right() - 7.0, rect.top() + 7.0), 2.5, num_fg);
                        }
                    }
                    self.tab_rects_ready = true;
                });
            });

        // 4. SWISS FOOTER STATUS STRIP
        egui::TopBottomPanel::bottom("swiss_footer")
            .frame(
                egui::Frame::NONE
                    .fill(WHITE)
                    .stroke(Stroke::new(1.0_f32, RULE))
                    .inner_margin(egui::Margin::symmetric(18, 6)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&self.footer_msg).size(10.8).color(INK_70));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let ms = if active_audio { self.telemetry.dsp_ms } else { 0.0 };
                        let buf_ms = if active_audio { self.telemetry.buf_fill_ms } else { 0.0 };
                        let und = if active_audio { self.telemetry.underruns } else { 0 };
                        let trims = if active_audio { self.telemetry.drift_trims } else { 0 };
                        if self.engine.is_video_mode && active_audio {
                            let c_ms = self.visual_snap.capture_ms;
                            let v_tag = if self.visual_snap.using_gpu { "GPU" } else { "CPU" };
                            let fps = self.visual_snap.vision_fps;
                            ui.label(
                                RichText::new(format!(
                                    "CINEMA 7.1.2  {ms:.2}/5.3 ms   {v_tag} {c_ms:.2} ms @{fps:.0} fps   BUF {buf_ms:.1} ms   DROP {und}   TRIM {trims}"
                                ))
                                .monospace()
                                .size(10.0)
                                .color(INK),
                            );
                        } else if active_audio {
                            ui.label(
                                RichText::new(format!(
                                    "DSP {ms:.2}/10.7 ms   BUF {buf_ms:.1} ms   DROP {und}"
                                ))
                                .monospace()
                                .size(10.0)
                                .color(INK),
                            );
                        } else {
                            ui.label(RichText::new("AUDIO IDLE — 0 DROPS").monospace().size(10.0).color(INK_45));
                        }
                    });
                });
            });

        // 5. MAIN SWISS PANEL WITH EASE-OUT-QUINT TAB REVEAL
        let reveal_elapsed = self.tab_reveal_since.elapsed().as_secs_f32();
        let reveal_dur = if self.reduced_motion { 0.0 } else { 0.22 };
        let reveal_t = if reveal_elapsed < reveal_dur {
            ease_out_quint(reveal_elapsed / reveal_dur)
        } else {
            1.0
        };
        let settle_px = (1.0 - reveal_t) * 6.0;
        self.motion_active = spring_still_moving || reveal_t < 0.999;

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(PAPER).inner_margin(egui::Margin::symmetric(18, 12)))
            .show(ctx, |ui| {
                if settle_px > 0.1 {
                    ui.add_space(settle_px);
                }
                match self.tab {
                    Tab::Spatial5d => self.ui_tab_5d(ui, active_audio),
                    Tab::VideoSync => self.ui_tab_video_sync(ui),
                    Tab::EarCal => self.ui_tab_ear_calibration(ui, active_audio),
                    Tab::SoundAnc => self.ui_tab_anc(ui),
                    Tab::HardwareEq => self.ui_tab_eq(ui),
                    Tab::ControlsTray => self.ui_tab_controls(ui),
                    Tab::VssApo => self.ui_tab_vss_apo(ui),
                }
            });

        if self.motion_active || active_audio {
            ctx.request_repaint();
        }
    }
}

impl StudioApp {
    fn render_conflict_banner(&mut self, ctx: &egui::Context, active_audio: bool) {
        let live = self.engine.is_live && self.params.enabled;
        let scene = SCENE_NAMES[self.telemetry.ai.scene_idx];
        let conflict = if live && self.hw_snap.connected && self.hw_surround {
            Some(("bud_sur", "Hardware Conflict: R50i NC On-Bud 3D Surround is active alongside PC 5D DSP.", "Disable On-Bud 3D"))
        } else if live && self.vss_status.bt_sync_fix_active && self.engine.active_out_name.to_lowercase().contains("r50i") {
            Some(("bt_apo", "Notice: Native VSS APO is active on R50i NC while Live Engine is running.", "Stop Live Engine"))
        } else if live && active_audio && !self.telemetry.ai.is_silent && self.hw_snap.connected && scene == "FPS Gaming" && !self.hw_gaming {
            Some(("fps_gam", "FPS Gaming Audio Detected: Headset Low-Latency Gaming Mode is OFF.", "Enable Gaming Mode"))
        } else {
            None
        };

        if let Some((key, msg, btn_lbl)) = conflict {
            if self.conflict_dismissed == key { return; }
            egui::TopBottomPanel::top("swiss_conflict_banner")
                .frame(egui::Frame::NONE.fill(INK).inner_margin(egui::Margin::symmetric(18, 7)))
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(msg).strong().size(11.0).color(WHITE));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new(RichText::new("Dismiss").size(10.5).color(WHITE)).fill(INK_HOVER)).clicked() {
                                self.conflict_dismissed = key.into();
                            }
                            if ui.add(egui::Button::new(RichText::new(btn_lbl).strong().size(10.5).color(INK)).fill(WHITE)).clicked() {
                                match key {
                                    "bud_sur" => { self.hw_surround = false; self.queue_hw_write("surroundSound", "false"); }
                                    "fps_gam" => { self.hw_gaming = true; self.queue_hw_write("gamingMode", "true"); }
                                    "bt_apo" => self.toggle_live_engine(),
                                    _ => {}
                                }
                            }
                        });
                    });
                });
        }
    }

    // ------------------------------------------------------------------
    // TAB 1: 5D AI SURROUND STUDIO
    // ------------------------------------------------------------------
    fn ui_tab_5d(&mut self, ui: &mut egui::Ui, active_audio: bool) {
        let total_w = ui.available_width();
        let left_w = (total_w * 0.37).clamp(355.0, 445.0);

        ui.horizontal_top(|ui| {
            // LEFT COLUMN: Routing, Polar Radar + 24-Band Spectrum, Test Bench + Stem Splitter, Profiles
            ui.allocate_ui_with_layout(Vec2::new(left_w, ui.available_height()), egui::Layout::top_down(egui::Align::LEFT), |ui| {
                egui::ScrollArea::vertical().id_salt("tab1_left").show(ui, |ui| {
                    // 01 Routing
                    swiss_card_frame().show(ui, |ui| {
                        section_heading(ui, "01", "WASAPI Audio Engine");
                        ui.label(RichText::new("Virtual Capture Sink (Loopback)").size(10.5).color(INK_70));
                        let cur_sink = self.sinks.get(self.sel_sink_idx).map(|d| format!("{} ({}ch)", d.name, d.channels)).unwrap_or_else(|| "None".into());
                        egui::ComboBox::from_id_salt("cb_sink").selected_text(cur_sink).width(ui.available_width()).show_ui(ui, |ui| {
                            for (i, d) in self.sinks.iter().enumerate() {
                                ui.selectable_value(&mut self.sel_sink_idx, i, format!("{} ({}ch)", d.name, d.channels));
                            }
                        });

                        ui.add_space(6.0);
                        ui.label(RichText::new("Output Headset (Binaural Render)").size(10.5).color(INK_70));
                        let cur_out = self.outputs.get(self.sel_out_idx).map(|d| d.name.clone()).unwrap_or_else(|| "None".into());
                        egui::ComboBox::from_id_salt("cb_out").selected_text(cur_out).width(ui.available_width()).show_ui(ui, |ui| {
                            for (i, d) in self.outputs.iter().enumerate() {
                                ui.selectable_value(&mut self.sel_out_idx, i, &d.name);
                            }
                        });

                        ui.add_space(6.0);
                        swiss_toggle(ui, &mut self.auto_route, "Auto-route Windows Default Audio");
                        ui.add_space(4.0);
                        let mut vss_on = self.vss_status.bt_sync_fix_active;
                        let vss_lbl = if self.vss_toggling {
                            "Native VSS APO (Applying…)"
                        } else if self.vss_status.headset_guid.is_empty() {
                            "Native VSS APO (No Headset GUID)"
                        } else if vss_on {
                            "Native VSS APO (Active)"
                        } else {
                            "Native VSS APO (Off)"
                        };
                        if swiss_toggle(ui, &mut vss_on, vss_lbl) {
                            self.trigger_native_vss_apo_toggle(vss_on);
                        }
                        ui.add_space(8.0);

                        let (lbl, icon, is_pri) = if self.engine.is_live {
                            ("Stop Live 5D Engine", SwissIcon::Stop, false)
                        } else {
                            ("Start Live 5D Engine", SwissIcon::Play, true)
                        };
                        if swiss_button(ui, lbl, Some(icon), is_pri, Vec2::new(ui.available_width(), 36.0)).clicked() {
                            self.toggle_live_engine();
                        }

                        ui.add_space(5.0);
                        let st_txt = self.shared_dsp.status_text.lock().map(|g| g.clone()).unwrap_or_default();
                        ui.label(RichText::new(st_txt).monospace().size(10.2).color(if self.engine.is_live { INK } else { INK_45 }));
                        if !self.sinks.iter().any(|s| s.is_virtual_sink) {
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("Virtual cable missing for system-wide routing.").size(10.0).color(INK_70));
                                if swiss_pill(ui, "Get VB-Cable", false, 20.0).clicked() {
                                    open_url(VBCABLE_URL);
                                }
                            });
                        }
                    });

                    ui.add_space(10.0);

                    // 02 Swiss 360° Polar Radar & 24-Band Acoustic Spectrum
                    swiss_card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            section_heading(ui, "02", "Spatial Field & 24-Band Spectrum");
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let ms = if active_audio { self.telemetry.dsp_ms } else { 0.0 };
                                ui.label(RichText::new(format!("{ms:.2} ms")).monospace().size(10.5).color(INK));
                            });
                        });
                        let test_lbl = self.shared_dsp.test_label.lock().map(|g| g.clone()).unwrap_or_default();
                        self.draw_spatial_radar(ui, active_audio, &test_lbl);
                        ui.add_space(6.0);
                        self.draw_spectrum_24(ui, active_audio && !self.telemetry.ai.is_silent);
                        ui.add_space(6.0);
                        for (tag, pk) in [("L", if active_audio { self.telemetry.peak_l } else { 0.0 }), ("R", if active_audio { self.telemetry.peak_r } else { 0.0 })] {
                            ui.horizontal(|ui| {
                                ui.add_sized([16.0, 10.0], egui::Label::new(RichText::new(tag).monospace().size(10.0).color(INK_70)));
                                swiss_bar(ui, pk, 6.0, format!("pk_{tag}"));
                            });
                        }
                    });

                    ui.add_space(10.0);

                    // 03 A/B Test Bench & Embedded SCNet Studio WAV Stem Splitter
                    swiss_card_frame().show(ui, |ui| {
                        section_heading(ui, "03", "Test Bench & Studio Stem Splitter");
                        ui.horizontal(|ui| {
                            let w = (ui.available_width() - 6.0) * 0.5;
                            if swiss_button(ui, "7.1 + 5D Sweep", Some(SwissIcon::Volume), false, Vec2::new(w, 28.0)).clicked() {
                                if let Some(out) = self.outputs.get(self.sel_out_idx).cloned() {
                                    self.sync_params_to_dsp();
                                    if let Ok(m) = self.engine.start_channel_sweep(&out) { self.footer_msg = m; }
                                }
                            }
                            if swiss_button(ui, "Head-Fit Test", Some(SwissIcon::Headphones), false, Vec2::new(w, 28.0)).clicked() {
                                if let Some(out) = self.outputs.get(self.sel_out_idx).cloned() {
                                    self.sync_params_to_dsp();
                                    if let Ok(m) = self.engine.start_head_fit_test(&out) { self.footer_msg = m; }
                                }
                            }
                        });
                        ui.add_space(5.0);
                        ui.horizontal(|ui| {
                            if swiss_button(ui, "Audition File (WAV/MP3/FLAC)", Some(SwissIcon::Play), false, Vec2::new(ui.available_width() - 72.0, 28.0)).clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("Audio", &["wav", "mp3", "flac", "ogg", "m4a"])
                                    .pick_file()
                                {
                                    if let Some(out) = self.outputs.get(self.sel_out_idx).cloned() {
                                        self.sync_params_to_dsp();
                                        match self.engine.play_audio_file(path, &out) {
                                            Ok(m) => self.footer_msg = m,
                                            Err(e) => self.footer_msg = format!("Audition error: {e}"),
                                        }
                                    }
                                }
                            }
                            if swiss_button(ui, "Stop", Some(SwissIcon::Stop), false, Vec2::new(66.0, 28.0)).clicked() {
                                self.engine.stop_all();
                                self.footer_msg = "Audition stopped.".into();
                            }
                        });

                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(6.0);
                        ui.label(RichText::new("SCNet Studio Export — 9.9 dB Vocal SDR").size(10.5).color(INK_70));
                        let job_running = self.stem_export_job.as_ref().is_some_and(|j| !j.finished.load(Ordering::Relaxed));
                        ui.horizontal(|ui| {
                            if !job_running {
                                if swiss_button(ui, "Split Song → 4 Stems + Karaoke WAV", Some(SwissIcon::Scissors), true, Vec2::new(ui.available_width(), 28.0)).clicked() {
                                    if let Some(path) = rfd::FileDialog::new()
                                        .add_filter("Audio Files", &["mp3", "wav", "flac", "ogg", "m4a"])
                                        .pick_file()
                                    {
                                        self.stem_export_job = Some(start_export_file_to_4_stems_wav(path.clone()));
                                        self.footer_msg = format!("Splitting '{}' into 5 lossless WAV stems…", path.file_name().unwrap_or_default().to_string_lossy());
                                    }
                                }
                            } else {
                                if swiss_button(ui, "Exporting Stems…", Some(SwissIcon::Scissors), false, Vec2::new(ui.available_width() - 72.0, 28.0)).clicked() {}
                                if swiss_button(ui, "Cancel", Some(SwissIcon::Close), true, Vec2::new(66.0, 28.0)).clicked() {
                                    if let Some(j) = &self.stem_export_job { j.cancel.store(true, Ordering::Relaxed); }
                                }
                            }
                        });
                        if let Some(j) = &self.stem_export_job {
                            let prog = j.progress();
                            let st = j.status.lock().map(|g| g.clone()).unwrap_or_default();
                            ui.add_space(4.0);
                            swiss_bar(ui, prog, 8.0, "scnet_export_prog");
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(st).monospace().size(9.8).color(INK));
                                if !job_running {
                                    if let Some(dir) = j.out_dir.lock().ok().and_then(|g| g.clone()) {
                                        if swiss_pill(ui, "Open Folder", false, 20.0).clicked() {
                                            let _ = std::process::Command::new("explorer").arg(&dir).spawn();
                                        }
                                    }
                                }
                            });
                        } else {
                            ui.add_space(3.0);
                            ui.label(RichText::new("Drag & drop audio, .sofa HRTF, or squig.link .txt anywhere.").size(9.8).color(INK_45));
                        }
                    });

                    ui.add_space(10.0);

                    // 04 Persistent Named Profiles
                    swiss_card_frame().show(ui, |ui| {
                        section_heading(ui, "04", "Saved Profiles");
                        ui.horizontal(|ui| {
                            ui.add(egui::TextEdit::singleline(&mut self.new_profile_name).hint_text("Profile name…").desired_width(ui.available_width() - 64.0));
                            if swiss_button(ui, "Save", None, true, Vec2::new(56.0, 24.0)).clicked() {
                                let nm = self.new_profile_name.trim().to_string();
                                if !nm.is_empty() {
                                    let prof = NamedUserProfile {
                                        name: nm.clone(),
                                        spatial: SavedSpatialSettings::from_params(&self.params),
                                        video: SavedVideoSettings::from_params(&self.video_params),
                                        autoeq_name: self.autoeq_profile.name.clone(),
                                        custom_autoeq: self.custom_autoeq.clone(),
                                        head_track: self.head_track_cfg.clone(),
                                    };
                                    if let Some(ex) = self.saved_profiles.iter_mut().find(|p| p.name.eq_ignore_ascii_case(&nm)) {
                                        *ex = prof;
                                    } else {
                                        self.saved_profiles.push(prof);
                                    }
                                    self.new_profile_name.clear();
                                    self.persist_settings_now();
                                    self.footer_msg = format!("Saved profile '{nm}'.");
                                }
                            }
                        });
                        if !self.saved_profiles.is_empty() {
                            ui.add_space(6.0);
                            let mut load_idx = None;
                            let mut del_idx = None;
                            ui.horizontal_wrapped(|ui| {
                                for (i, p) in self.saved_profiles.iter().enumerate() {
                                    if swiss_pill(ui, &p.name, false, 22.0).clicked() {
                                        load_idx = Some(i);
                                    }
                                    if ui.add(egui::Button::new(RichText::new("×").size(10.5).color(INK_45)).frame(false)).clicked() {
                                        del_idx = Some(i);
                                    }
                                }
                            });
                            if let Some(idx) = load_idx {
                                let p = self.saved_profiles[idx].clone();
                                p.spatial.apply_to(&mut self.params);
                                p.video.apply_to(&mut self.video_params);
                                self.head_track_cfg = p.head_track;
                                self.head_tracker.sync(&self.head_track_cfg);
                                if let Some(c) = p.custom_autoeq.filter(|c| c.name == p.autoeq_name) {
                                    self.autoeq_profile = c;
                                } else if let Some(found) = find_autoeq_by_name(&p.autoeq_name) {
                                    self.autoeq_profile = found;
                                }
                                if let Some(path_s) = self.params.custom_hrir_path.clone() {
                                    let pb = std::path::PathBuf::from(path_s);
                                    if pb.is_file() {
                                        let _ = self.load_custom_hrir_or_sofa(&pb);
                                    }
                                }
                                self.sync_params_to_dsp();
                                self.footer_msg = format!("Loaded profile '{}'.", p.name);
                            }
                            if let Some(idx) = del_idx {
                                let nm = self.saved_profiles.remove(idx).name;
                                self.persist_settings_now();
                                self.footer_msg = format!("Deleted profile '{nm}'.");
                            }
                        }
                    });
                });
            });

            ui.add_space(10.0);

            // RIGHT COLUMN: Presets & .sofa, Dual-Neural AI, 5D Refinements, 4-Stem Mixer, AutoEq 342 & Head-Tracking
            ui.allocate_ui_with_layout(Vec2::new(ui.available_width(), ui.available_height()), egui::Layout::top_down(egui::Align::LEFT), |ui| {
                egui::ScrollArea::vertical().id_salt("tab1_right").show(ui, |ui| {
                    let mut dirty = false;

                    // 05 Virtual Surround Presets + Native .sofa Loader
                    swiss_card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            section_heading(ui, "05", "Virtual Surround & .sofa HRTF");
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if swiss_button(ui, "Load .sofa / .wav", Some(SwissIcon::Folder), false, Vec2::new(118.0, 24.0)).clicked() {
                                    let mut dlg = rfd::FileDialog::new().add_filter("SOFA HRTF & HeSuVi WAV", &["sofa", "wav"]);
                                    let hesuvi_dir = std::path::Path::new(r"C:\Program Files\EqualizerAPO\config\HeSuVi\hrir");
                                    if hesuvi_dir.is_dir() { dlg = dlg.set_directory(hesuvi_dir); }
                                    if let Some(path) = dlg.pick_file() {
                                        match self.load_custom_hrir_or_sofa(&path) {
                                            Ok(m) => { dirty = true; self.footer_msg = m; }
                                            Err(e) => self.footer_msg = format!("HRTF error: {e}"),
                                        }
                                    }
                                }
                            });
                        });

                        let sel_txt = self.params.custom_hrir_name.clone().unwrap_or_else(|| VSS_PRESETS[self.params.preset_idx].name.to_string());
                        egui::ComboBox::from_id_salt("cb_preset").selected_text(sel_txt).width(ui.available_width()).show_ui(ui, |ui| {
                            for (i, pr) in VSS_PRESETS.iter().enumerate() {
                                if ui.selectable_label(self.params.preset_idx == i && self.params.custom_hrir_name.is_none(), pr.name).clicked() {
                                    self.params.apply_preset_defaults(i);
                                    self.params.custom_hrir_path = None;
                                    dirty = true;
                                }
                            }
                        });

                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            for (i, pr) in VSS_PRESETS.iter().enumerate() {
                                let sel = self.params.preset_idx == i && self.params.custom_hrir_name.is_none();
                                if swiss_pill(ui, pr.short_name, sel, 22.0).clicked() {
                                    self.params.apply_preset_defaults(i);
                                    self.params.custom_hrir_path = None;
                                    dirty = true;
                                }
                            }
                        });
                        if self.params.custom_hrir_name.as_deref().is_some_and(|n| n.to_lowercase().ends_with(".sofa")) {
                            ui.add_space(6.0);
                            let txt = format!("{:.0}%", self.params.sofa_room_ext * 100.0);
                            if swiss_slider_row(ui, "SOFA Studio Room Externalization", &mut self.params.sofa_room_ext, 0.0..=1.0, &txt, 210.0) {
                                if let Some(p_s) = self.params.custom_hrir_path.clone() {
                                    let _ = self.load_custom_hrir_or_sofa(std::path::Path::new(&p_s));
                                }
                                dirty = true;
                            }
                        }
                        ui.add_space(4.0);
                        let desc = if let Some(cn) = &self.params.custom_hrir_name {
                            if cn.to_lowercase().ends_with(".sofa") {
                                format!("Native .sofa active: {cn} — exact 9ch 7.1.2 positions + fractional ITD.")
                            } else {
                                format!("Custom HeSuVi HRIR active: {cn}")
                            }
                        } else {
                            VSS_PRESETS[self.params.preset_idx].desc.to_string()
                        };
                        ui.label(RichText::new(desc).size(10.8).color(INK_70));
                    });

                    ui.add_space(10.0);

                    // 06 Dual-Neural Audio AI & Separator Engine Switcher
                    swiss_card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            section_heading(ui, "06", "Dual-Neural Audio AI");
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if swiss_toggle(ui, &mut self.params.scene_locked, "Lock Scene") { dirty = true; }
                                ui.add_space(10.0);
                                if swiss_toggle(ui, &mut self.params.ai_adaptive, "Auto-Adaptive") { dirty = true; }
                            });
                        });

                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Engine:").size(10.8).color(INK_70));
                            for (eng, lbl) in [
                                (SeparatorEngine::StemgenRt, "StemgenRT FP16 (6 ms)"),
                                (SeparatorEngine::ScnetStudio, "SCNet Studio (1.5 s Music)"),
                                (SeparatorEngine::ArcaneBandSplit, "Arcane (Eco)"),
                                (SeparatorEngine::StemMaskNet, "StemMaskNet"),
                            ] {
                                let sel = self.params.separator_engine == eng;
                                if swiss_pill(ui, lbl, sel, 22.0).clicked() {
                                    self.params.separator_engine = eng;
                                    self.footer_msg = format!("Separator Engine → {}", eng.label());
                                    dirty = true;
                                }
                            }
                        });
                        ui.add_space(5.0);

                        let ai = &self.telemetry.ai;
                        let live_sig = active_audio && !ai.is_silent;
                        ui.label(
                            RichText::new(format!(
                                "LUFS {:+.1} dB   LOUDNESS +{}%   DE-HARSH -{:.1} dB   TRANSIENTS {}%",
                                if live_sig { ai.loudness_dbfs } else { -48.0 },
                                if live_sig { self.telemetry.loudness_boost_pct } else { 0 },
                                if live_sig { ai.sibilance_reduction_db } else { 0.0 },
                                if live_sig { (ai.transient_activity * 100.0).round() as i32 } else { 0 },
                            ))
                            .monospace()
                            .size(10.0)
                            .color(INK_70),
                        );
                        ui.add_space(6.0);

                        ui.columns(2, |cols| {
                            let sc_lbl = if live_sig {
                                format!("Scene — {}", SCENE_NAMES[ai.scene_idx])
                            } else {
                                "Scene — Waiting for signal…".into()
                            };
                            cols[0].label(RichText::new(sc_lbl).strong().size(11.0).color(INK));
                            cols[0].add_space(4.0);
                            for (i, sname) in SCENE_NAMES.iter().enumerate() {
                                let p = if live_sig { ai.scene_probs[i] } else { 0.0 };
                                cols[0].horizontal(|ui| {
                                    ui.add_sized([74.0, 14.0], egui::Label::new(RichText::new(*sname).size(10.2).color(INK_70)));
                                    swiss_bar(ui, p, 8.0, format!("sc_{i}"));
                                });
                            }

                            cols[1].label(RichText::new(self.params.separator_engine.label()).strong().size(11.0).color(INK));
                            cols[1].add_space(4.0);
                            for (idx, (lbl, val)) in [
                                ("Vocals → Center", ai.stem_vocal),
                                ("Bass → Sub-LFE", ai.stem_lfe),
                                ("Drums → Punch", ai.stem_foreground),
                                ("Other → 360°/5D", ai.stem_ambient),
                            ]
                            .iter()
                            .enumerate()
                            {
                                let v = if live_sig { (*val * 1.4).clamp(0.0, 1.0) } else { 0.0 };
                                cols[1].horizontal(|ui| {
                                    ui.add_sized([104.0, 14.0], egui::Label::new(RichText::new(*lbl).size(10.2).color(INK_70)));
                                    swiss_bar(ui, v, 8.0, format!("st1_{idx}"));
                                });
                            }
                        });
                    });

                    ui.add_space(10.0);

                    // 07 Spatial & Acoustic Refinements
                    swiss_card_frame().show(ui, |ui| {
                        section_heading(ui, "07", "Spatial & Acoustic Refinements");
                        egui::Grid::new("swiss_ai_toggles").num_columns(3).spacing([18.0, 6.0]).show(ui, |ui| {
                            if swiss_toggle(ui, &mut self.params.anti_smear, "Anti-Smear Transients") { dirty = true; }
                            if swiss_toggle(ui, &mut self.params.micro_motion, "Micro-Motion (±1.5°)") { dirty = true; }
                            if swiss_toggle(ui, &mut self.params.adaptive_loudness, "Loudness AI (LUFS)") { dirty = true; }
                            ui.end_row();
                            if swiss_toggle(ui, &mut self.params.sibilance_guard, "BT Sibilance Guard") { dirty = true; }
                            if swiss_toggle(ui, &mut self.params.bass_protect, "Sub-Bass Protect") { dirty = true; }
                            if swiss_toggle(ui, &mut self.params.r50i_autoeq, "AutoEQ Active") { dirty = true; }
                            ui.end_row();
                        });

                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(6.0);
                        ui.columns(2, |cols| {
                            let mut row = |ui: &mut egui::Ui, lbl: &str, v: &mut f32, r: std::ops::RangeInclusive<f32>, fmt: &str| {
                                let txt = match fmt {
                                    "pct" => format!("{:.0}%", *v * 100.0),
                                    "dlg" => format!("+{:.1} dB", *v * 6.0),
                                    "head" => format!("{:.2}x", *v),
                                    "hz" => format!("{:.2} Hz", *v),
                                    _ => format!("{:+.1} dB", *v),
                                };
                                if swiss_slider_row(ui, lbl, v, r, &txt, 148.0) {
                                    dirty = true;
                                }
                            };

                            row(&mut cols[0], "5D Immersion", &mut self.params.immersion, 0.0..=1.0, "pct");
                            row(&mut cols[0], "Externalization", &mut self.params.externalization, 0.0..=1.0, "pct");
                            row(&mut cols[0], "Vocal Center Lock", &mut self.params.vocal_lock, 0.0..=1.0, "pct");
                            row(&mut cols[0], "Sub-Bass / LFE Punch", &mut self.params.lfe_punch, 0.0..=1.0, "pct");
                            row(&mut cols[0], "Dir Upper-Bass (65–160)", &mut self.params.directional_upper_bass, 0.0..=1.0, "pct");
                            row(&mut cols[0], "Presence / Footsteps", &mut self.params.presence, 0.0..=1.0, "pct");
                            row(&mut cols[0], "Orbit Depth", &mut self.params.orbit_depth, 0.0..=1.0, "pct");

                            row(&mut cols[1], "5D Height", &mut self.params.height_5d, 0.0..=1.0, "pct");
                            row(&mut cols[1], "Soundstage Width", &mut self.params.width, 0.5..=2.0, "pct");
                            row(&mut cols[1], "Dialogue Enhancer", &mut self.params.dialogue_boost, 0.0..=1.0, "dlg");
                            row(&mut cols[1], "Room Acoustics", &mut self.params.room_size, 0.0..=1.0, "pct");
                            row(&mut cols[1], "Head-Size ITD", &mut self.params.head_size, 0.82..=1.20, "head");
                            row(&mut cols[1], "Orbit Speed", &mut self.params.orbit_speed, 0.04..=0.50, "hz");
                            row(&mut cols[1], "Output Gain", &mut self.params.output_gain_db, -12.0..=6.0, "db");
                        });
                    });

                    ui.add_space(10.0);
                    // 08 Live 4-Stem Interactive Neural Mixer
                    if self.draw_stem_mixer_card(ui, active_audio, false) {
                        dirty = true;
                    }

                    ui.add_space(10.0);

                    // 09 AutoEq 342 Catalog + squig.link + OpenTrack UDP Head-Tracking
                    swiss_card_frame().show(ui, |ui| {
                        let cat = autoeq_catalog();
                        ui.horizontal(|ui| {
                            section_heading(ui, "09", &format!("AutoEq ({} Models) & Head-Tracking", cat.len()));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if swiss_button(ui, "Import squig.link .txt", Some(SwissIcon::Folder), false, Vec2::new(138.0, 24.0)).clicked() {
                                    if let Some(path) = rfd::FileDialog::new().add_filter("Parametric EQ (.txt)", &["txt"]).pick_file() {
                                        match load_squiglink_peq_file(&path) {
                                            Ok(prof) => {
                                                self.footer_msg = format!("Imported EQ: {} ({} bands)", prof.name, prof.filters.len());
                                                self.custom_autoeq = Some(prof.clone());
                                                self.autoeq_profile = prof;
                                                self.params.r50i_autoeq = true;
                                                dirty = true;
                                            }
                                            Err(e) => self.footer_msg = format!("AutoEq parse error: {e}"),
                                        }
                                    }
                                }
                                ui.add_space(8.0);
                                if swiss_toggle(ui, &mut self.params.r50i_autoeq, "Enable AutoEQ") { dirty = true; }
                            });
                        });
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.autoeq_search)
                                    .hint_text("Search model (R50i, Sony XM4, Moondrop, HD600…)")
                                    .desired_width(240.0),
                            );
                            let hits = search_autoeq(&self.autoeq_search, 60);
                            egui::ComboBox::from_id_salt("cb_autoeq_catalog")
                                .selected_text(&self.autoeq_profile.name)
                                .width(ui.available_width())
                                .show_ui(ui, |ui| {
                                    if let Some(c) = self.custom_autoeq.clone() {
                                        if ui.selectable_label(self.autoeq_profile.name == c.name, format!("[Custom] {}", c.name)).clicked() {
                                            self.autoeq_profile = c;
                                            self.params.r50i_autoeq = true;
                                            dirty = true;
                                        }
                                    }
                                    for idx in hits {
                                        let p = &cat[idx];
                                        let lbl = format!("{}  ({})", p.name, p.source);
                                        if ui.selectable_label(self.autoeq_profile.name == p.name, lbl).clicked() {
                                            self.autoeq_profile = p.clone();
                                            self.params.r50i_autoeq = true;
                                            dirty = true;
                                            self.footer_msg = format!("AutoEq → {} (Preamp {:.1} dB)", p.name, p.safe_preamp_db());
                                        }
                                    }
                                });
                        });
                        ui.add_space(3.0);
                        ui.label(
                            RichText::new(format!(
                                "Target: {} ({})   {} filters   Headroom Preamp {:.1} dB",
                                self.autoeq_profile.name,
                                self.autoeq_profile.source,
                                self.autoeq_profile.filters.len(),
                                self.autoeq_profile.safe_preamp_db(),
                            ))
                            .monospace()
                            .size(9.8)
                            .color(INK_70),
                        );

                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(6.0);

                        let pose = self.shared_dsp.head_track.snapshot();
                        let mut ht_changed = false;
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("OpenTrack UDP 6-DOF Head-Tracking").strong().size(11.2).color(INK));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if swiss_pill(ui, "Recenter 0°", false, 22.0).clicked() {
                                    self.shared_dsp.head_track.recenter();
                                    self.footer_msg = "Head-Tracking recentered to 0°.".into();
                                }
                                ui.add_space(8.0);
                                if swiss_toggle(ui, &mut self.head_track_cfg.enabled, "Enable UDP") {
                                    ht_changed = true;
                                }
                            });
                        });
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Port:").size(10.5).color(INK_70));
                            if ui.add(egui::DragValue::new(&mut self.head_track_cfg.port).range(1024..=65535)).changed() {
                                ht_changed = true;
                            }
                            ui.add_space(10.0);
                            if swiss_toggle(ui, &mut self.head_track_cfg.invert_yaw, "Invert Yaw") {
                                ht_changed = true;
                            }
                            ui.add_space(10.0);
                            let txt = format!("{:.0}%", self.head_track_cfg.strength * 100.0);
                            if swiss_slider_row(ui, "Strength", &mut self.head_track_cfg.strength, 0.25..=1.5, &txt, 58.0) {
                                ht_changed = true;
                            }
                        });
                        if ht_changed {
                            self.head_tracker.sync(&self.head_track_cfg);
                            dirty = true;
                        }
                        let pose_txt = if pose.receiving {
                            format!(
                                "LIVE UDP :{}   Yaw {:+.1}°   Pitch {:+.1}°   Roll {:+.1}°   ({} pkts)",
                                self.head_track_cfg.port, pose.yaw_deg, pose.pitch_deg, pose.roll_deg, pose.packet_count
                            )
                        } else if self.head_track_cfg.enabled {
                            format!("{} — Start OpenTrack or SmoothTrack pointing to UDP port {}", self.head_tracker.status, self.head_track_cfg.port)
                        } else {
                            "Idle (0% CPU) — Rotates the 7.1.2 / .sofa virtual room in real time.".into()
                        };
                        ui.label(RichText::new(pose_txt).monospace().size(9.8).color(if pose.receiving { INK } else { INK_45 }));
                    });

                    if dirty {
                        self.sync_params_to_dsp();
                    }
                });
            });
        });
    }

    fn draw_spatial_radar(&self, ui: &mut egui::Ui, active: bool, test_label: &str) {
        let size = 196.0f32;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), size), Sense::hover());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, R_CTRL as f32, PAPER);
        p.rect_stroke(rect, R_CTRL as f32, Stroke::new(1.0_f32, RULE), egui::StrokeKind::Inside);

        let center = rect.center();
        let max_r = size * 0.37;
        let polar = |deg: f32, r: f32| -> Pos2 {
            let rad = (deg - 90.0).to_radians();
            Pos2::new(center.x + r * rad.cos(), center.y + r * rad.sin())
        };

        for f in [0.33f32, 0.66, 1.0] {
            p.circle_stroke(center, max_r * f, Stroke::new(1.0_f32, RULE));
        }
        p.line_segment([Pos2::new(center.x - max_r, center.y), Pos2::new(center.x + max_r, center.y)], Stroke::new(1.0_f32, RULE));
        p.line_segment([Pos2::new(center.x, center.y - max_r), Pos2::new(center.x, center.y + max_r)], Stroke::new(1.0_f32, RULE));

        let enabled = self.params.enabled;
        let radar = if active { self.telemetry.radar } else { [0.0; 8] };

        if enabled && radar[7] > 0.02 {
            p.circle_stroke(center, max_r * (1.03 + 0.08 * radar[7]), Stroke::new(1.2 + 1.8 * radar[7], INK_70));
        }

        let spks: [(&str, f32); 7] = [("FL", -30.0), ("FC", 0.0), ("FR", 30.0), ("SR", 90.0), ("BR", 135.0), ("BL", -135.0), ("SL", -90.0)];
        let pts: Vec<Pos2> = spks
            .iter()
            .enumerate()
            .map(|(i, &(_, ang))| polar(ang, max_r * (0.18 + 0.80 * if enabled { radar[i] } else { 0.08 })))
            .collect();

        p.add(egui::Shape::convex_polygon(
            pts,
            if enabled { Color32::from_rgba_unmultiplied(13, 13, 13, 28) } else { Color32::from_rgba_unmultiplied(13, 13, 13, 10) },
            Stroke::new(if enabled { 1.8_f32 } else { 1.0_f32 }, if enabled { INK } else { INK_45 }),
        ));

        for (i, &(name, ang)) in spks.iter().enumerate() {
            let v = if enabled { radar[i] } else { 0.0 };
            p.circle_filled(polar(ang, max_r * 0.96), 2.5 + 2.8 * v, if enabled && v > 0.15 { INK } else { INK_20 });
            p.text(polar(ang, max_r * 1.15), Align2::CENTER_CENTER, name, FontId::monospace(9.0), if v > 0.25 { INK } else { INK_45 });
        }

        // Listener chevron (rotates with live OpenTrack yaw when enabled!)
        let (ht_yaw, _) = self.shared_dsp.head_track.read_audio_angles();
        let nose = polar(ht_yaw, 13.0);
        let tip_l = polar(ht_yaw - 28.0, 9.5);
        let tip_r = polar(ht_yaw + 28.0, 9.5);
        p.circle(center, 8.5, WHITE, Stroke::new(1.8_f32, if enabled { INK } else { INK_45 }));
        p.add(egui::Shape::convex_polygon(vec![tip_l, tip_r, nose], if enabled { INK } else { INK_45 }, Stroke::NONE));

        if enabled && active && self.telemetry.orbit_active {
            let op = polar(self.telemetry.orbit_angle_deg, max_r * (0.55 + 0.35 * self.telemetry.orbit_elev_norm));
            p.circle(op, 4.5, INK, Stroke::new(1.5_f32, WHITE));
        }

        let footer = if !test_label.is_empty() { test_label } else if enabled { "5D SPATIAL FIELD ACTIVE" } else { "BYPASS STEREO" };
        p.text(Pos2::new(center.x, rect.bottom() - 8.0), Align2::CENTER_CENTER, footer, FontId::monospace(9.0), if enabled { INK } else { INK_45 });
    }

    fn draw_spectrum_24(&mut self, ui: &mut egui::Ui, active: bool) {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 64.0), Sense::hover());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, R_CTRL as f32, PAPER);
        p.rect_stroke(rect, R_CTRL as f32, Stroke::new(1.0_f32, RULE), egui::StrokeKind::Inside);

        let pad_x = 6.0;
        let pad_bot = 14.0;
        let usable_w = rect.width() - 2.0 * pad_x;
        let usable_h = rect.height() - pad_bot - 6.0;
        let step = usable_w / 24.0;
        let bw = (step - 2.0).max(3.0);

        for i in 0..24 {
            let v = if active { self.telemetry.ai.spectrum_24[i].clamp(0.0, 1.0) } else { 0.0 };
            self.spec_peaks[i] = v.max(self.spec_peaks[i] * 0.90);
            let x0 = rect.left() + pad_x + (i as f32) * step;
            let y_base = rect.bottom() - pad_bot;
            let bh = (usable_h * v).max(1.5);
            let bar_col = if !active { INK_20 } else if i < 6 { INK } else { Color32::from_rgb(38, 38, 36) };
            p.rect_filled(Rect::from_min_max(Pos2::new(x0, y_base - bh), Pos2::new(x0 + bw, y_base)), 0.0, bar_col);
            if active && self.spec_peaks[i] > 0.04 {
                let py = y_base - usable_h * self.spec_peaks[i];
                p.line_segment([Pos2::new(x0, py), Pos2::new(x0 + bw, py)], Stroke::new(1.5_f32, INK_45));
            }
        }
        for (lbl, f) in [("60", 0.04), ("300", 0.24), ("1.5k", 0.50), ("5k", 0.74), ("15k", 0.94)] {
            p.text(Pos2::new(rect.left() + pad_x + usable_w * f, rect.bottom() - 6.0), Align2::CENTER_CENTER, lbl, FontId::monospace(8.5), INK_45);
        }
    }

    // ------------------------------------------------------------------
    // TAB 4: ANC & HARDWARE SOUND
    // ------------------------------------------------------------------
    fn ui_tab_anc(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            swiss_card_frame().show(ui, |ui| {
                section_heading(ui, "01", "Ambient Sound & Noise Canceling");
                ui.horizontal(|ui| {
                    let bw = (ui.available_width() - 16.0) / 3.0;
                    for (val, lbl) in [("NoiseCanceling", "Noise Canceling"), ("Transparency", "Transparency"), ("Normal", "Normal")] {
                        let sel = self.hw_ambient_mode == val;
                        if swiss_button(ui, lbl, None, sel, Vec2::new(bw, 36.0)).clicked() {
                            self.hw_ambient_mode = val.into();
                            self.queue_hw_write("ambientSoundMode", val);
                        }
                    }
                });
                ui.add_space(12.0);

                ui.columns(2, |cols| {
                    cols[0].label(RichText::new("Noise Canceling Profile").strong().size(11.0).color(INK));
                    cols[0].add_space(6.0);
                    cols[0].horizontal_wrapped(|ui| {
                        for (val, lbl) in [("Manual", "Manual"), ("Adaptive", "Adaptive"), ("MultiScene", "Multi-Scene")] {
                            if swiss_pill(ui, lbl, self.hw_anc_mode == val, 24.0).clicked() {
                                self.hw_anc_mode = val.into();
                                self.queue_hw_write("noiseCancelingMode", val);
                            }
                        }
                    });
                    cols[0].add_space(8.0);
                    cols[0].label(RichText::new("Environment").size(10.5).color(INK_70));
                    cols[0].horizontal_wrapped(|ui| {
                        for val in ["Transport", "Outdoor", "Indoor"] {
                            if swiss_pill(ui, val, self.hw_multiscene == val, 24.0).clicked() {
                                self.hw_multiscene = val.into();
                                self.queue_hw_write("multiSceneNoiseCanceling", val);
                            }
                        }
                    });

                    let mut man_f = self.hw_manual_anc as f32;
                    let man_txt = format!("{}", self.hw_manual_anc);
                    if swiss_slider_row(&mut cols[1], "Manual ANC Strength", &mut man_f, 1.0..=5.0, &man_txt, 140.0) {
                        let n = man_f.round() as i32;
                        if n != self.hw_manual_anc {
                            self.hw_manual_anc = n;
                            self.queue_hw_write("manualNoiseCanceling", &n.to_string());
                        }
                    }
                    let mut adp_f = self.hw_adapt_sens as f32;
                    let adp_txt = format!("{}", self.hw_adapt_sens);
                    if swiss_slider_row(&mut cols[1], "Adaptive Sensitivity", &mut adp_f, 0.0..=10.0, &adp_txt, 140.0) {
                        let n = adp_f.round() as i32;
                        if n != self.hw_adapt_sens {
                            self.hw_adapt_sens = n;
                            self.queue_hw_write("adaptiveNoiseCancelingSensitivityLevel", &n.to_string());
                        }
                    }
                    cols[1].add_space(6.0);
                    cols[1].horizontal(|ui| {
                        if swiss_toggle(ui, &mut self.hw_wind_supp, "Wind Noise Suppression") {
                            let v = if self.hw_wind_supp { "true" } else { "false" };
                            self.queue_hw_write("windNoiseSuppression", v);
                        }
                        let ad = self.hw_snap.get_str("adaptiveNoiseCanceling").unwrap_or_else(|| "--".into());
                        let wd = self.hw_snap.get_str("windNoiseDetected").unwrap_or_else(|| "--".into());
                        ui.add_space(8.0);
                        ui.label(RichText::new(format!("Adaptive: {ad}   Wind: {wd}")).monospace().size(10.0).color(INK_45));
                    });
                });
            });

            ui.add_space(10.0);

            swiss_card_frame().show(ui, |ui| {
                section_heading(ui, "02", "Hardware Features & Bluetooth Latency");
                ui.columns(2, |cols| {
                    if swiss_toggle(&mut cols[0], &mut self.hw_surround, "On-Bud 3D Surround (Headset DSP)") {
                        let v = if self.hw_surround { "true" } else { "false" };
                        self.queue_hw_write("surroundSound", v);
                    }
                    cols[0].label(RichText::new("Keep OFF when PC 5D AI or VSS APO is active.").size(10.5).color(INK_70));

                    if swiss_toggle(&mut cols[1], &mut self.hw_gaming, "Low-Latency Gaming Mode") {
                        let v = if self.hw_gaming { "true" } else { "false" };
                        self.queue_hw_write("gamingMode", v);
                    }
                    cols[1].label(RichText::new("Recommended ON for gaming and video sync (Ctrl+Alt+G).").size(10.5).color(INK_70));
                });
                ui.add_space(10.0);
                ui.separator();
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    if swiss_toggle(ui, &mut self.hw_touch_tone, "Touch Tone") {
                        let v = if self.hw_touch_tone { "true" } else { "false" };
                        self.queue_hw_write("touchTone", v);
                    }
                    ui.add_space(16.0);
                    if swiss_toggle(ui, &mut self.hw_low_batt, "Low Battery Prompt") {
                        let v = if self.hw_low_batt { "true" } else { "false" };
                        self.queue_hw_write("lowBatteryPrompt", v);
                    }
                    ui.add_space(20.0);
                    ui.label(RichText::new("Auto Power Off:").size(11.0).color(INK_70));
                    egui::ComboBox::from_id_salt("cb_auto_off").selected_text(&self.hw_auto_off).show_ui(ui, |ui| {
                        for opt in ["disabled", "10m", "20m", "30m", "60m"] {
                            if ui.selectable_label(self.hw_auto_off == opt, opt).clicked() {
                                self.hw_auto_off = opt.into();
                                self.queue_hw_write("autoPowerOff", opt);
                            }
                        }
                    });
                });
            });
        });
    }

    // ------------------------------------------------------------------
    // TAB 5: HARDWARE 8-BAND EQUALIZER
    // ------------------------------------------------------------------
    fn ui_tab_eq(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            swiss_card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    section_heading(ui, "01", "8-Band Hardware Equalizer");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if swiss_button(ui, "Apply Curve to Headset", None, true, Vec2::new(150.0, 28.0)).clicked() {
                            let csv = self.hw_eq_db.iter().map(|d| (d * 10.0).round() as i32).map(|x| x.to_string()).collect::<Vec<_>>().join(",");
                            self.queue_hw_write("volumeAdjustments", &csv);
                        }
                    });
                });
                ui.add_space(6.0);

                let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 126.0), Sense::hover());
                let p = ui.painter_at(rect);
                p.rect_filled(rect, R_CTRL as f32, PAPER);
                p.rect_stroke(rect, R_CTRL as f32, Stroke::new(1.0_f32, RULE), egui::StrokeKind::Inside);
                let pad_x = 36.0;
                let pad_y = 14.0;
                let uw = rect.width() - 2.0 * pad_x;
                let uh = rect.height() - 2.0 * pad_y;
                let db_y = |db: f32| rect.top() + pad_y + uh * (1.0 - ((db + 12.0) / 25.4).clamp(0.0, 1.0));
                for db in [-12.0f32, -6.0, 0.0, 6.0, 12.0] {
                    let y = db_y(db);
                    p.line_segment(
                        [Pos2::new(rect.left() + pad_x, y), Pos2::new(rect.right() - pad_x, y)],
                        Stroke::new(if db == 0.0 { 1.4_f32 } else { 1.0_f32 }, if db == 0.0 { INK_45 } else { RULE }),
                    );
                    p.text(Pos2::new(rect.left() + 16.0, y), Align2::CENTER_CENTER, format!("{db:+.0}"), FontId::monospace(9.0), INK_45);
                }
                let pts: Vec<Pos2> = (0..8).map(|i| Pos2::new(rect.left() + pad_x + uw * (i as f32) / 7.0, db_y(self.hw_eq_db[i]))).collect();
                for w in pts.windows(2) {
                    p.line_segment([w[0], w[1]], Stroke::new(2.2_f32, INK));
                }
                for (i, pt) in pts.iter().enumerate() {
                    p.circle(*pt, 4.2, WHITE, Stroke::new(1.8_f32, INK));
                    p.text(Pos2::new(pt.x, rect.bottom() - 7.0), Align2::CENTER_CENTER, EQ_LABELS[i], FontId::monospace(9.0), INK_70);
                }

                ui.add_space(12.0);
                ui.columns(8, |cols| {
                    for i in 0..8 {
                        cols[i].vertical_centered(|ui| {
                            ui.label(RichText::new(format!("{:+.1}", self.hw_eq_db[i])).monospace().size(10.5).color(INK));
                            ui.add(egui::Slider::new(&mut self.hw_eq_db[i], -12.0..=13.4).vertical().show_value(false));
                            ui.label(RichText::new(format!("{} Hz", EQ_LABELS[i])).monospace().size(9.5).color(INK_70));
                        });
                    }
                });
            });

            ui.add_space(10.0);

            swiss_card_frame().show(ui, |ui| {
                section_heading(ui, "02", "1-Click Hardware EQ Profiles");
                ui.horizontal_wrapped(|ui| {
                    for (name, tenths) in R50I_SPATIAL_EQ_CURVES {
                        if swiss_pill(ui, name, false, 24.0).clicked() {
                            for i in 0..8 { self.hw_eq_db[i] = tenths[i] as f32 / 10.0; }
                            let csv = tenths.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
                            self.queue_hw_write("volumeAdjustments", &csv);
                        }
                    }
                });
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Official Preset:").size(11.0).color(INK_70));
                    egui::ComboBox::from_id_salt("cb_off_eq").selected_text(&self.hw_official_eq).show_ui(ui, |ui| {
                        for p in OFFICIAL_EQ_PRESETS {
                            if ui.selectable_label(self.hw_official_eq == p, p).clicked() {
                                self.hw_official_eq = p.into();
                                self.send_hw_batch(vec![("presetEqualizerProfile".into(), p.into())], true);
                            }
                        }
                    });
                    ui.add_space(16.0);
                    ui.label(RichText::new("Save Custom:").size(11.0).color(INK_70));
                    ui.add(egui::TextEdit::singleline(&mut self.custom_eq_name).hint_text("My5DSpatial").desired_width(140.0));
                    if swiss_button(ui, "Save", None, true, Vec2::new(58.0, 24.0)).clicked() && !self.custom_eq_name.trim().is_empty() {
                        let nm = format!("+{}", self.custom_eq_name.trim());
                        self.send_hw_batch(vec![("customEqualizerProfile".into(), nm)], true);
                    }
                });
            });
        });
    }

    // ------------------------------------------------------------------
    // TAB 6: DEVICES, TRAY, HOTKEYS & ACCESSIBILITY
    // ------------------------------------------------------------------
    fn ui_tab_controls(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            swiss_card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    section_heading(ui, "01", "System Tray, Hotkeys & Motion");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if swiss_button(ui, "Quit Completely", Some(SwissIcon::Close), true, Vec2::new(124.0, 26.0)).clicked() {
                            self.shutdown();
                            self.want_quit = true;
                        }
                    });
                });
                ui.horizontal_wrapped(|ui| {
                    swiss_toggle(ui, &mut self.min_to_tray, "Minimize to Tray");
                    ui.add_space(14.0);
                    if swiss_toggle(ui, &mut self.autostart, "Launch with Windows") {
                        if set_autostart(self.autostart) {
                            self.footer_msg = format!("Auto-Start: {}", if self.autostart { "Enabled" } else { "Disabled" });
                        }
                    }
                    ui.add_space(14.0);
                    swiss_toggle(ui, &mut self.auto_pause_bt, "Auto-Pause on BT Disconnect");
                    ui.add_space(14.0);
                    if swiss_toggle(ui, &mut self.reduced_motion, "Reduce UI Motion") {
                        self.persist_settings_now();
                    }
                });
                ui.add_space(6.0);
                ui.label(
                    RichText::new("Global Hotkeys:  Ctrl+Alt+5 (5D Bypass)   Ctrl+Alt+V (Video Sync)   Ctrl+Alt+A (ANC)   Ctrl+Alt+G (Gaming)   Ctrl+Alt+L (Lock Scene)")
                        .monospace()
                        .size(10.0)
                        .color(INK_70),
                );
            });

            ui.add_space(10.0);

            swiss_card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    section_heading(ui, "02", "Headset Touch Gestures");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if swiss_pill(ui, "Reset Defaults", false, 22.0).clicked() {
                            self.send_hw_batch(vec![("resetButtonsToDefault".into(), String::new())], true);
                        }
                    });
                });
                egui::Grid::new("btn_ctrl_grid").num_columns(4).spacing([14.0, 6.0]).show(ui, |ui| {
                    for row in 0..4 {
                        for side in 0..2 {
                            let idx = row * 2 + side;
                            let (sid, lbl) = BUTTON_GESTURES[idx];
                            ui.label(RichText::new(lbl).size(11.0).color(INK_70));
                            egui::ComboBox::from_id_salt(format!("cb_btn_{idx}")).selected_text(&self.hw_buttons[idx]).width(145.0).show_ui(ui, |ui| {
                                for act in BUTTON_ACTIONS {
                                    if ui.selectable_label(self.hw_buttons[idx] == act, act).clicked() {
                                        self.hw_buttons[idx] = act.into();
                                        let v = if act == "Disabled" { "" } else { act };
                                        self.queue_hw_write(sid, v);
                                    }
                                }
                            });
                        }
                        ui.end_row();
                    }
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Ambient Cycle:").size(10.8).color(INK_70));
                    if swiss_toggle(ui, &mut self.hw_cyc_nc, "Noise Canceling") { let v = self.hw_cyc_nc.to_string(); self.queue_hw_write("noiseCancelingModeInCycle", &v); }
                    ui.add_space(10.0);
                    if swiss_toggle(ui, &mut self.hw_cyc_tr, "Transparency") { let v = self.hw_cyc_tr.to_string(); self.queue_hw_write("transparencyModeInCycle", &v); }
                    ui.add_space(10.0);
                    if swiss_toggle(ui, &mut self.hw_cyc_no, "Normal") { let v = self.hw_cyc_no.to_string(); self.queue_hw_write("normalModeInCycle", &v); }
                });
            });

            ui.add_space(10.0);

            swiss_card_frame().show(ui, |ui| {
                section_heading(ui, "03", "Multipoint & OpenSCQ30 Native Devices (40+ Soundcore Models)");
                if swiss_toggle(ui, &mut self.hw_dual_conn, "Dual Connections (Multipoint Bluetooth)") {
                    let v = self.hw_dual_conn.to_string();
                    self.queue_hw_write("dualConnections", &v);
                }
                let ser = self.hw_snap.get_str("serialNumber").unwrap_or_else(|| "--".into());
                let fwl = self.hw_snap.get_str("firmwareVersionLeft").unwrap_or_else(|| "--".into());
                let fwr = self.hw_snap.get_str("firmwareVersionRight").unwrap_or_else(|| "--".into());
                let tws = self.hw_snap.get_str("twsStatus").unwrap_or_else(|| "--".into());
                let host = self.hw_snap.get_str("hostDevice").unwrap_or_else(|| "--".into());
                ui.add_space(4.0);
                ui.label(RichText::new(format!("Serial: {ser}   Firmware: {fwl}/{fwr}   TWS: {tws}   Host: {host}")).monospace().size(10.2).color(INK_70));

                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Active Device:").size(11.0).color(INK_70));
                    let cur_dev = self.paired_devices.get(self.active_dev_idx)
                        .map(|d| format!("{} ({}){}", d.model, d.mac_address, if d.is_demo { " [DEMO]" } else { "" }))
                        .unwrap_or_else(|| "None".into());
                    let dev_labels: Vec<String> = self.paired_devices.iter()
                        .map(|d| format!("{} ({}){}", d.model, d.mac_address, if d.is_demo { " [DEMO]" } else { "" }))
                        .collect();
                    let mut switched_dev = false;
                    egui::ComboBox::from_id_salt("cb_paired").selected_text(cur_dev).width(260.0).show_ui(ui, |ui| {
                        for (i, lbl) in dev_labels.iter().enumerate() {
                            if ui.selectable_label(self.active_dev_idx == i, lbl).clicked() {
                                self.active_dev_idx = i;
                                switched_dev = true;
                            }
                        }
                    });
                    if switched_dev {
                        self.spawn_hw_refresh();
                    }
                    if swiss_button(ui, "Scan Bluetooth", Some(SwissIcon::Search), false, Vec2::new(112.0, 24.0)).clicked() {
                        self.spawn_bg(|| BgResult::BtScan(OpenScq30Bridge::scan_windows_bluetooth()));
                    }
                    if swiss_pill(ui, "Add Demo", false, 24.0).clicked() {
                        if let Some(br) = self.bridge.clone() {
                            let _ = br.add_paired_device("00:00:00:00:39:59", "SoundcoreA3959", true);
                            self.spawn_hw_init();
                        }
                    }
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.pair_mac).hint_text("MAC (XX:XX:XX:XX:XX:XX)").desired_width(180.0));
                    ui.add(egui::TextEdit::singleline(&mut self.pair_model).hint_text("SoundcoreA3959").desired_width(150.0));
                    if swiss_button(ui, "Pair Device", None, true, Vec2::new(88.0, 24.0)).clicked() && !self.pair_mac.trim().is_empty() {
                        if let Some(br) = self.bridge.clone() {
                            let _ = br.add_paired_device(self.pair_mac.trim(), self.pair_model.trim(), false);
                            self.spawn_hw_init();
                        }
                    }
                });
                for d in &self.scanned_bt {
                    ui.label(RichText::new(format!("{}   {}   {}   {}", d.name, d.mac, d.status, d.suggested_model)).monospace().size(10.0).color(INK_70));
                }
            });
        });
    }

    // ------------------------------------------------------------------
    // TAB 7: VSS NATIVE APO
    // ------------------------------------------------------------------
    fn ui_tab_vss_apo(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            swiss_card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    section_heading(ui, "01", "VSS Native APO Stack (nnyj/virtual-surround-sound)");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if swiss_button(ui, "Re-Check", Some(SwissIcon::Refresh), false, Vec2::new(84.0, 24.0)).clicked() {
                            self.vss_status = inspect_vss_stack("R50i");
                        }
                        ui.add_space(10.0);
                        let mut vss_on = self.vss_status.bt_sync_fix_active;
                        let t_lbl = if self.vss_toggling {
                            "Applying UAC…"
                        } else if vss_on {
                            "Native VSS APO: ON"
                        } else {
                            "Native VSS APO: OFF"
                        };
                        if swiss_toggle(ui, &mut vss_on, t_lbl) {
                            self.trigger_native_vss_apo_toggle(vss_on);
                        }
                    });
                });
                let s = &self.vss_status;
                let badge = |ok: bool, yes: &str, no: &str| if ok { format!("[OK] {yes}") } else { format!("[--] {no}") };
                let diag = format!(
                    "Target Headset       : {}\n\
                     Headset Endpoint GUID: {}\n\
                     VB-Cable (7.1 Input) : {}\n\
                     Equalizer APO        : {}\n\
                     HeSuVi HRIR Pack     : {}\n\
                     vss_apo.dll (v0.5)   : {}\n\
                     Local VSS Package    : {}\n\
                     R50i NC BT Sync Fix  : {}",
                    if s.headset_name.is_empty() { "Soundcore R50i NC (connect Bluetooth)" } else { &s.headset_name },
                    if s.headset_guid.is_empty() { "Not detected" } else { &s.headset_guid },
                    badge(s.vb_cable_installed, &format!("Installed ({})", s.vb_cable_guid), "Not Installed"),
                    badge(s.eapo_installed, "Installed", "Not Installed"),
                    badge(s.hesuvi_installed, "Installed", "Not Installed"),
                    badge(s.vss_apo_registered, if s.vss_dll_path.is_empty() { "Registered" } else { &s.vss_dll_path }, "Not Registered"),
                    badge(s.local_vss_downloaded, &s.local_vss_dir, "Not Downloaded"),
                    badge(s.bt_sync_fix_active, "Active (Native 7.1 APO on R50i NC)", "Inactive"),
                );
                ui.label(RichText::new(diag).monospace().size(10.8).color(INK));
            });

            ui.add_space(10.0);

            swiss_card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    section_heading(ui, "02", "8-Channel 7.1 Peak Verification");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let lbl = if self.ch_check_running { "Testing 8 Channels…" } else { "Run 8-Channel Check" };
                        if swiss_button(ui, lbl, Some(SwissIcon::Play), true, Vec2::new(146.0, 26.0)).clicked() && !self.ch_check_running {
                            self.ch_check_running = true;
                            self.ch_check_report = "Sweeping FL -> FR -> FC -> LFE -> BL -> BR -> SL -> SR…".into();
                            self.spawn_bg(|| BgResult::ChannelCheck(run_native_71_channel_check("R50i")));
                        }
                    });
                });
                ui.label(RichText::new(&self.ch_check_report).monospace().size(10.2).color(if self.ch_check_ok { INK } else { INK_70 }));
            });

            ui.add_space(10.0);

            swiss_card_frame().show(ui, |ui| {
                section_heading(ui, "03", "Setup & Bluetooth Sync Fix Controls");
                ui.horizontal_wrapped(|ui| {
                    for (lbl, url) in [("VB-Cable", VBCABLE_URL), ("Equalizer APO", EAPO_URL), ("HeSuVi", HESUVI_URL), ("VSS Repository", VSS_REPO_URL)] {
                        if swiss_pill(ui, lbl, false, 24.0).clicked() { open_url(url); }
                    }
                });
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    if swiss_button(ui, "Download vss_apo.dll v0.5", None, false, Vec2::new(150.0, 26.0)).clicked() {
                        self.vss_action_msg = "Downloading official v0.5 release…".into();
                        self.spawn_bg(|| BgResult::VssAction(download_vss_release()));
                    }
                    if swiss_button(ui, "Install VSS APO (Admin)", None, false, Vec2::new(150.0, 26.0)).clicked() {
                        self.spawn_bg(|| BgResult::VssAction(run_elevated_vss_script(r"apo\install.ps1", "")));
                    }
                    let guid = self.vss_status.headset_guid.clone();
                    if swiss_button(ui, "Enable BT Sync Fix (Admin)", None, true, Vec2::new(165.0, 26.0)).clicked() && !guid.is_empty() {
                        let g = guid.clone();
                        self.spawn_bg(move || BgResult::VssAction(run_elevated_vss_script(r"apo\install.ps1", &format!("-endpoint '{g}'"))));
                    }
                    if swiss_button(ui, "Disable BT Sync Fix", None, false, Vec2::new(136.0, 26.0)).clicked() && !guid.is_empty() {
                        let g = guid.clone();
                        self.spawn_bg(move || BgResult::VssAction(run_elevated_vss_script(r"apo\install.ps1", &format!("-endpoint '{g}' -remove"))));
                    }
                });
                if !self.vss_action_msg.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new(&self.vss_action_msg).size(10.8).color(INK));
                }
            });
        });
    }

    // ------------------------------------------------------------------
    // TAB 2: VIDEO SYNC CINEMA STUDIO
    // ------------------------------------------------------------------
    fn ui_tab_video_sync(&mut self, ui: &mut egui::Ui) {
        let gpu_list = self.gpu_adapters.clone();

        egui::ScrollArea::vertical().show(ui, |ui| {
            swiss_card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        section_heading(ui, "01", "Video Sync Cinema Studio — 7.1.2 Non-Uniform + Optical Flow");
                        ui.label(
                            RichText::new("Zero-jitter MMCSS audio with 107 ms 7.1.2 HRTF, 4-stem separation, and optional GPU optical flow.")
                                .size(11.0)
                                .color(INK_70),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let on = self.video_params.enabled;
                        let lbl = if on { "Stop Video Sync" } else { "Start Video Sync" };
                        let ic = if on { SwissIcon::Stop } else { SwissIcon::Play };
                        if swiss_button(ui, lbl, Some(ic), !on, Vec2::new(142.0, 34.0)).clicked() {
                            self.toggle_video_mode();
                        }
                        if swiss_button(ui, "Test Tray Prompt", None, false, Vec2::new(112.0, 34.0)).clicked() {
                            let (app, tit) = self.detected_video.as_ref()
                                .map(|d| (d.app_label.clone(), d.media_title.clone()))
                                .unwrap_or_else(|| ("Chrome (YouTube)".into(), "Preview — Cinema Calibration".into()));
                            self.tray.show_video_prompt(&app, &tit);
                            self.footer_msg = "Displayed tray prompt (bottom-right).".into();
                        }
                    });
                });

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(8.0);

                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("GPU Vision:").strong().size(10.8).color(INK));
                    let mut choices: Vec<(GpuAccelMode, String, bool)> = vec![
                        (GpuAccelMode::Off, "Off (CPU Only)".into(), true),
                    ];
                    if gpu_list.iter().any(|g| g.supports_compute) {
                        choices.push((GpuAccelMode::Auto, "Auto (Best GPU)".into(), true));
                    }
                    for g in &gpu_list {
                        let vram = if g.vram_mb >= 256 { format!(" ({} MB)", g.vram_mb) } else { String::new() };
                        choices.push((GpuAccelMode::Adapter(g.index), format!("{}{vram}", g.name), g.supports_compute));
                    }

                    let mut gpu_changed = false;
                    let mut chosen_label = String::new();
                    for (mode, lbl, enabled) in choices {
                        let sel = self.video_params.gpu_mode == mode;
                        if enabled && swiss_pill(ui, &lbl, sel, 22.0).clicked() && !sel {
                            self.video_params.gpu_mode = mode;
                            chosen_label = lbl;
                            gpu_changed = true;
                        }
                    }

                    let chk_lbl = if self.gpu_check_running { "Checking GPU…" } else { "Check My GPU" };
                    if swiss_button(ui, chk_lbl, Some(SwissIcon::Bolt), false, Vec2::new(108.0, 22.0)).clicked() && !self.gpu_check_running {
                        self.gpu_check_running = true;
                        self.footer_msg = "Running D3D11 Compute Shader verification…".into();
                        self.spawn_bg(|| BgResult::GpuDiagnostic(run_full_gpu_diagnostic()));
                    }

                    if gpu_changed {
                        if let Some(an) = &self.video_analyzer {
                            an.set_gpu_mode(self.video_params.gpu_mode);
                        }
                        self.sync_params_to_dsp();
                        self.footer_msg = format!("GPU Vision → {chosen_label}");
                    }
                });

                if let Some(rep) = &self.gpu_check_report {
                    ui.add_space(5.0);
                    ui.label(RichText::new(&rep.summary_line).strong().size(10.5).color(INK));
                    ui.label(RichText::new(&rep.details).monospace().size(9.8).color(INK_70));
                }

                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("HRTF:").strong().size(10.8).color(INK));
                    let mut h_changed = false;
                    let sel_h_lbl = std::path::Path::new(&self.video_params.hesuvi_profile)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&self.video_params.hesuvi_profile)
                        .to_string();
                    egui::ComboBox::from_id_salt("cb_video_hesuvi").selected_text(sel_h_lbl).width(155.0).show_ui(ui, |ui| {
                        for name in &self.installed_hesuvi {
                            if ui.selectable_label(&self.video_params.hesuvi_profile == name, name).clicked() {
                                self.video_params.hesuvi_profile = name.clone();
                                h_changed = true;
                            }
                        }
                    });
                    if swiss_button(ui, ".sofa/.wav", Some(SwissIcon::Folder), false, Vec2::new(82.0, 22.0)).clicked() {
                        if let Some(p) = rfd::FileDialog::new().add_filter("SOFA & HeSuVi WAV", &["sofa", "wav"]).pick_file() {
                            self.video_params.hesuvi_profile = p.to_string_lossy().to_string();
                            h_changed = true;
                        }
                    }
                    if h_changed {
                        self.sync_params_to_dsp();
                        self.footer_msg = format!("Video HRTF → {}", self.video_params.hesuvi_profile);
                    }

                    ui.add_space(10.0);
                    ui.label(RichText::new("Audio AI:").strong().size(10.8).color(INK));
                    let mut eng_ch = false;
                    for (eng, short_lbl) in [
                        (VideoAiEngine::StemgenRt, "StemgenRT (6 ms)"),
                        (VideoAiEngine::ScnetStudio, "SCNet Studio"),
                        (VideoAiEngine::ArcaneBandSplit, "Arcane"),
                        (VideoAiEngine::StemMaskNet, "StemMaskNet"),
                        (VideoAiEngine::FastMatrix, "Matrix"),
                    ] {
                        let sel = self.video_params.video_ai_engine == eng;
                        if swiss_pill(ui, short_lbl, sel, 22.0).clicked() && !sel {
                            self.video_params.video_ai_engine = eng;
                            eng_ch = true;
                        }
                    }
                    if eng_ch {
                        self.sync_params_to_dsp();
                        self.footer_msg = format!("Video Audio AI → {}", self.video_params.video_ai_engine.label());
                    }

                    ui.add_space(10.0);
                    if swiss_toggle(ui, &mut self.video_params.auto_detect_popup, "Auto-detect Players") { self.sync_params_to_dsp(); }
                    ui.add_space(6.0);
                    if swiss_toggle(ui, &mut self.video_params.auto_gaming_mode, "Auto Gaming Mode") { self.sync_params_to_dsp(); }
                });

                ui.add_space(5.0);
                let det_text = if let Some(d) = &self.detected_video {
                    format!("Active Window: {} — \"{}\"{}", d.app_label, d.media_title, if d.is_fullscreen { " [FULLSCREEN]" } else { "" })
                } else {
                    "Watcher ready — play YouTube, Netflix, VLC, or mpv to trigger prompt.".into()
                };
                ui.label(RichText::new(det_text).monospace().size(10.0).color(if self.detected_video.is_some() { INK } else { INK_45 }));
            });

            ui.add_space(10.0);

            ui.columns(2, |cols| {
                // LEFT: Live Cinema Vision Monitor + Telemetry
                swiss_card_frame().show(&mut cols[0], |ui| {
                    let env_idx = self.video_params.override_env.unwrap_or(self.visual_snap.dominant_env).min(6);
                    ui.horizontal(|ui| {
                        section_heading(ui, "02", "Cinema Vision & 3D Flow");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let badge = if self.video_params.enabled {
                                format!(
                                    "{}  {:.2} ms (CNN {:.2} ms) @ {:.0} fps",
                                    ENV_NAMES[env_idx],
                                    self.visual_snap.capture_ms,
                                    self.visual_snap.grid_cnn_ms,
                                    self.visual_snap.vision_fps
                                )
                            } else {
                                "Standby — 0% CPU".into()
                            };
                            ui.label(RichText::new(badge).monospace().size(10.2).color(if self.video_params.enabled { INK } else { INK_45 }));
                        });
                    });
                    ui.label(RichText::new(format!("Backend: {}", self.visual_snap.active_backend)).monospace().size(9.8).color(INK_70));
                    ui.add_space(6.0);

                    let avail_w = ui.available_width().max(260.0);
                    let prev_h = (avail_w * (PREV_H as f32 / PREV_W as f32)).clamp(112.0, 180.0);
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, prev_h), Sense::hover());
                    let p = ui.painter_at(rect);
                    p.rect_filled(rect, R_CTRL as f32, INK);

                    if self.video_params.enabled && self.visual_snap.preview_rgb.len() == PREV_W * PREV_H {
                        let cw = rect.width() / PREV_W as f32;
                        let ch = rect.height() / PREV_H as f32;
                        for y in 0..PREV_H {
                            for x in 0..PREV_W {
                                let rgb = self.visual_snap.preview_rgb[y * PREV_W + x];
                                // Pure Swiss monochrome luminance preview!
                                let lum = ((0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32).round() as u8).clamp(8, 250);
                                let r = Rect::from_min_size(Pos2::new(rect.left() + x as f32 * cw, rect.top() + y as f32 * ch), Vec2::new(cw + 0.6, ch + 0.6));
                                p.rect_filled(r, 0.0, Color32::from_rgb(lum, lum, lum));
                            }
                        }
                        if self.visual_snap.drm_fallback {
                            p.text(rect.center(), Align2::CENTER_CENTER, "DRM PROTECTED SURFACE — CLEAN DSP ACTIVE", FontId::monospace(10.5), WHITE);
                        } else if self.video_params.smart_object_audio {
                            // Swiss Optical Viewfinder: crisp corner-bracket bounding boxes + velocity vectors!
                            let plan = &self.visual_snap.object_plan;
                            for obj in &plan.objects {
                                let bx0 = rect.left() + obj.x0 * rect.width();
                                let by0 = rect.top() + obj.y0 * rect.height();
                                let bx1 = rect.left() + obj.x1 * rect.width();
                                let by1 = rect.top() + obj.y1 * rect.height();
                                let bw = (bx1 - bx0).max(8.0);
                                let bh = (by1 - by0).max(8.0);
                                let arm = (bw.min(bh) * 0.28).clamp(5.0, 14.0);
                                let dark_st = Stroke::new(2.6_f32, Color32::from_rgba_unmultiplied(13, 13, 13, 195));
                                let wht_st = Stroke::new(
                                    if obj.is_active_speaker {
                                        2.3_f32
                                    } else if obj.impact_gated {
                                        0.9_f32
                                    } else if matches!(obj.kind, ObjectKind::Impact | ObjectKind::Speaker) {
                                        1.6_f32
                                    } else {
                                        1.2_f32
                                    },
                                    if obj.impact_gated {
                                        Color32::from_rgba_unmultiplied(220, 220, 220, 145)
                                    } else {
                                        WHITE
                                    },
                                );

                                // 4 rectilinear Swiss corner brackets
                                let corners = [
                                    ([Pos2::new(bx0, by0 + arm), Pos2::new(bx0, by0)], [Pos2::new(bx0, by0), Pos2::new(bx0 + arm, by0)]),
                                    ([Pos2::new(bx1 - arm, by0), Pos2::new(bx1, by0)], [Pos2::new(bx1, by0), Pos2::new(bx1, by0 + arm)]),
                                    ([Pos2::new(bx0, by1 - arm), Pos2::new(bx0, by1)], [Pos2::new(bx0, by1), Pos2::new(bx0 + arm, by1)]),
                                    ([Pos2::new(bx1 - arm, by1), Pos2::new(bx1, by1)], [Pos2::new(bx1, by1), Pos2::new(bx1, by1 - arm)]),
                                ];
                                for (s1, s2) in corners {
                                    p.line_segment(s1, dark_st);
                                    p.line_segment(s2, dark_st);
                                    p.line_segment(s1, wht_st);
                                    p.line_segment(s2, wht_st);
                                }

                                // Centroid reticle + predicted motion trajectory vector
                                let cpt = Pos2::new(rect.left() + obj.cx * rect.width(), rect.top() + obj.cy * rect.height());
                                p.circle_filled(cpt, 2.2, WHITE);
                                let v_mag = (obj.vx * obj.vx + obj.vy * obj.vy).sqrt();
                                if v_mag > 0.012 {
                                    let tip = Pos2::new(
                                        (cpt.x + obj.vx * rect.width() * 2.8).clamp(rect.left() + 2.0, rect.right() - 2.0),
                                        (cpt.y + obj.vy * rect.height() * 2.8).clamp(rect.top() + 2.0, rect.bottom() - 2.0),
                                    );
                                    p.line_segment([cpt, tip], dark_st);
                                    p.line_segment([cpt, tip], Stroke::new(1.3_f32, WHITE));
                                }

                                // High-contrast monospace tag pill (shows AV-verified SPK*, gated IMP, etc.)
                                let tag = if obj.is_active_speaker {
                                    format!("SPK* {:.0}%", obj.av_sync_score * 100.0)
                                } else if obj.impact_gated {
                                    "IMP WAIT".to_string()
                                } else {
                                    format!("{} {:.0}%", obj.kind.short_tag(), obj.confidence * 100.0)
                                };
                                let tag_w = (tag.len() as f32 * 5.6 + 6.0).max(34.0);
                                let tag_y = if by0 - 13.0 >= rect.top() + 1.0 { by0 - 13.0 } else { by0 + 1.0 };
                                let tag_r = Rect::from_min_size(
                                    Pos2::new(bx0.clamp(rect.left() + 1.0, (rect.right() - tag_w - 1.0).max(rect.left() + 1.0)), tag_y),
                                    Vec2::new(tag_w, 12.0),
                                );
                                p.rect_filled(tag_r, 1.0, Color32::from_rgba_unmultiplied(13, 13, 13, 225));
                                p.text(tag_r.center(), Align2::CENTER_CENTER, tag, FontId::monospace(8.5), WHITE);
                            }

                            // Bottom-edge vocal anchor reticle (FL <- FC -> FR + Voiceover fallback indicator!)
                            if self.video_params.speaker_vocal_tracking {
                                let vx_px = rect.center().x + plan.vocal_pan * (rect.width() * 0.42);
                                let tick_y = rect.bottom() - 5.0;
                                p.line_segment(
                                    [Pos2::new(rect.left() + 10.0, tick_y), Pos2::new(rect.right() - 10.0, tick_y)],
                                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 90)),
                                );
                                p.circle_filled(Pos2::new(vx_px, tick_y), 3.2, WHITE);
                                if plan.voiceover_fallback {
                                    let vr = Rect::from_center_size(Pos2::new(rect.center().x, tick_y - 10.0), Vec2::new(48.0, 12.0));
                                    p.rect_filled(vr, 1.0, Color32::from_rgba_unmultiplied(13, 13, 13, 225));
                                    p.text(vr.center(), Align2::CENTER_CENTER, "VO → FC", FontId::monospace(8.2), WHITE);
                                }
                            }
                        }
                    } else {
                        p.text(rect.center(), Align2::CENTER_CENTER, "VIDEO MONITOR STANDBY\nSTART VIDEO SYNC TO ENGAGE OPTICAL FLOW", FontId::monospace(10.5), INK_45);
                    }
                    p.rect_stroke(rect, R_CTRL as f32, Stroke::new(1.0_f32, INK), egui::StrokeKind::Inside);

                    ui.add_space(6.0);
                    let vs = &self.visual_snap;
                    let op = &vs.object_plan;
                    ui.label(
                        RichText::new(format!(
                            "PAN {:+.2}   DEPTH {:+.2}   OVERHEAD {:.0}%   MOTION {:.0}%",
                            vs.predicted_pan, vs.flow_depth, vs.flow_top_elev * 100.0, vs.motion_mag * 100.0,
                        ))
                        .monospace()
                        .size(9.8)
                        .color(INK),
                    );
                    ui.label(
                        RichText::new(format!(
                            "OBJ [{}]  {}  ({:.2} ms)",
                            op.objects.len(),
                            op.summary,
                            op.analyze_ms,
                        ))
                        .monospace()
                        .size(9.3)
                        .color(if op.objects.is_empty() { INK_45 } else { INK }),
                    );

                    ui.add_space(5.0);
                    // Compact live 7.1.2 Smart Object Distribution Strip (FL FR FC SL SR BL BR HL HR)
                    let dist_vals: [(&str, f32); 9] = [
                        ("FL", (vs.surround_gains[0] * op.sfx_7ch[0] * 0.65).clamp(0.0, 1.0)),
                        ("FR", (vs.surround_gains[1] * op.sfx_7ch[1] * 0.65).clamp(0.0, 1.0)),
                        ("FC", (vs.surround_gains[2] * 0.72).clamp(0.0, 1.0)),
                        ("SL", (vs.surround_gains[3] * op.sfx_7ch[3] * 0.68).clamp(0.0, 1.0)),
                        ("SR", (vs.surround_gains[4] * op.sfx_7ch[4] * 0.68).clamp(0.0, 1.0)),
                        ("BL", (vs.surround_gains[5] * op.sfx_7ch[5] * 0.68).clamp(0.0, 1.0)),
                        ("BR", (vs.surround_gains[6] * op.sfx_7ch[6] * 0.68).clamp(0.0, 1.0)),
                        ("HL", ((0.25 + op.height_lr[0] * 0.65) * self.video_params.height_dome).clamp(0.0, 1.0)),
                        ("HR", ((0.25 + op.height_lr[1] * 0.65) * self.video_params.height_dome).clamp(0.0, 1.0)),
                    ];
                    ui.columns(9, |dcols| {
                        for (di, (ch_lbl, v)) in dist_vals.iter().enumerate() {
                            dcols[di].vertical_centered(|ui| {
                                let (br, _) = ui.allocate_exact_size(Vec2::new(14.0, 22.0), Sense::hover());
                                let bp = ui.painter_at(br);
                                bp.rect_filled(br, 1.0, SURFACE_2);
                                let fh = (br.height() * if self.video_params.enabled { *v } else { 0.08 }).clamp(1.0, br.height());
                                bp.rect_filled(
                                    Rect::from_min_max(Pos2::new(br.left(), br.bottom() - fh), br.max),
                                    1.0,
                                    if self.video_params.enabled { INK } else { INK_20 },
                                );
                                ui.label(RichText::new(*ch_lbl).monospace().size(8.2).color(INK_70));
                            });
                        }
                    });

                    ui.add_space(8.0);
                    let stems = self.telemetry.video_stems;
                    for (idx, (lbl, val)) in [
                        ("Vocal → FC", stems[0]),
                        ("Bass → Sub-LFE", stems[1]),
                        ("Drums → 3D Pan", stems[2]),
                        ("Other → 360°", stems[3]),
                    ]
                    .iter()
                    .enumerate()
                    {
                        ui.horizontal(|ui| {
                            ui.add_sized([112.0, 14.0], egui::Label::new(RichText::new(*lbl).size(10.0).color(INK_70)));
                            swiss_bar(ui, *val, 7.0, format!("vs_{idx}"));
                        });
                    }

                    ui.add_space(6.0);
                    let taps = self.telemetry.video_hrir_taps;
                    let g = vs.surround_gains;
                    ui.label(
                        RichText::new(format!(
                            "HRIR {} taps ({:.1} ms)   Room {:.0}%   Duck -{:.0}%",
                            if taps > 0 { taps } else { 5120 },
                            if taps > 0 { taps as f32 / 48.0 } else { 106.7 },
                            self.telemetry.video_room_tail * 100.0,
                            self.telemetry.video_dlg_duck * 100.0,
                        ))
                        .monospace()
                        .size(9.5)
                        .color(INK),
                    );
                    ui.label(
                        RichText::new(format!(
                            "7.1  FL {:.0}  FR {:.0}  FC {:.0}  SL {:.0}  SR {:.0}  BL {:.0}  BR {:.0}  LFE {:.0}",
                            g[0]*100.0, g[1]*100.0, g[2]*100.0, g[3]*100.0, g[4]*100.0, g[5]*100.0, g[6]*100.0, g[7]*100.0
                        ))
                        .monospace()
                        .size(9.2)
                        .color(INK_45),
                    );
                });

                // RIGHT: Acoustic Environment Router & Cinema Tuning Sliders
                swiss_card_frame().show(&mut cols[1], |ui| {
                    ui.horizontal(|ui| {
                        section_heading(ui, "03", "VideoSpaceNet Router");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let is_auto = self.video_params.override_env.is_none();
                            if swiss_pill(ui, if is_auto { "Auto Neural AI" } else { "Reset to Auto" }, is_auto, 22.0).clicked() {
                                self.video_params.override_env = None;
                                self.sync_params_to_dsp();
                            }
                        });
                    });

                    let mut v_changed = false;
                    for i in 0..7 {
                        let locked = self.video_params.override_env == Some(i);
                        let prob = if locked { 1.0 } else if self.video_params.override_env.is_some() { 0.0 } else { self.visual_snap.env_weights[i] };
                        ui.horizontal(|ui| {
                            if swiss_pill(ui, ENV_NAMES[i], locked, 20.0).clicked() {
                                self.video_params.override_env = if locked { None } else { Some(i) };
                                v_changed = true;
                            }
                            swiss_bar(ui, prob, 8.0, format!("env_{i}"));
                        });
                        ui.add_space(2.0);
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Smart Object Vision").strong().size(11.0).color(INK));
                        ui.add_space(6.0);
                        if swiss_toggle(ui, &mut self.video_params.smart_object_audio, "Object 7.1.2 Routing") {
                            v_changed = true;
                        }
                        ui.add_space(6.0);
                        if swiss_toggle(ui, &mut self.video_params.speaker_vocal_tracking, "Speaker Vocal Pan") {
                            v_changed = true;
                        }
                    });
                    let obj_txt = format!("{:.0}%", self.video_params.object_strength * 100.0);
                    if swiss_slider_row(ui, "Object Audio Distribution", &mut self.video_params.object_strength, 0.0..=1.0, &obj_txt, 178.0) {
                        v_changed = true;
                    }
                    ui.add_space(4.0);
                    ui.label(RichText::new("Cinema Acoustics Tuning").strong().size(11.0).color(INK));
                    ui.add_space(3.0);

                    let mut v_row = |lbl: &str, v: &mut f32| {
                        let txt = format!("{:.0}%", *v * 100.0);
                        if swiss_slider_row(ui, lbl, v, 0.0..=1.0, &txt, 178.0) {
                            v_changed = true;
                        }
                    };
                    v_row("7.1.2 Surround Spread", &mut self.video_params.surround_strength);
                    v_row("Room Body Tail (107 ms)", &mut self.video_params.room_body_tail);
                    v_row("Velvet Cinema Hall FDN", &mut self.video_params.hall_fdn_fill);
                    v_row("Overhead Height Dome", &mut self.video_params.height_dome);
                    v_row("Sub-Harmonic Cinema Bass", &mut self.video_params.sub_harmonic_bass);
                    v_row("Directional Upper-Bass", &mut self.params.directional_upper_bass);
                    v_row("Dialogue Center Anchor", &mut self.video_params.dialogue_focus);
                    v_row("3D Visual Motion Pan", &mut self.video_params.motion_pan);
                    v_row("Micro-Detail Lift", &mut self.video_params.micro_detail_lift);
                    v_row("Env Ambience Mix", &mut self.video_params.env_mix);
                    v_row("Flash Sub-Impact", &mut self.video_params.flash_impact);

                    if v_changed {
                        self.sync_params_to_dsp();
                    }
                });
            });

            ui.add_space(10.0);
            if self.draw_stem_mixer_card(ui, self.engine.is_active(), true) {
                self.sync_params_to_dsp();
            }
        });
    }

    // ------------------------------------------------------------------
    // LIVE 4-STEM INTERACTIVE NEURAL MIXER CARD
    // ------------------------------------------------------------------
    fn draw_stem_mixer_card(&mut self, ui: &mut egui::Ui, active_audio: bool, video_context: bool) -> bool {
        let mut dirty = false;
        swiss_card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                section_heading(ui, "08", "Live 4-Stem Neural Mixer");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let lift_tag = if self.params.stem_mixer.cinema_night_mode && active_audio && self.telemetry.night_lift_db > 0.1 {
                        format!("Night Mode (+{:.1} dB)", self.telemetry.night_lift_db)
                    } else {
                        "Cinema Night Mode".into()
                    };
                    if swiss_toggle(ui, &mut self.params.stem_mixer.cinema_night_mode, &lift_tag) {
                        dirty = true;
                    }
                    ui.add_space(8.0);
                    if swiss_pill(ui, "Upper Stem Reverb", self.show_upper_stem_reverb, 22.0).clicked() {
                        self.show_upper_stem_reverb = !self.show_upper_stem_reverb;
                    }
                });
            });

            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Presets:").size(10.5).color(INK_70));
                for (idx, lbl) in [
                    (0, "Balanced"),
                    (1, "Voice / Night"),
                    (2, "Live Karaoke"),
                    (3, "Bass & SFX"),
                    (4, "Pure Atmosphere"),
                ] {
                    if swiss_pill(ui, lbl, false, 22.0).clicked() {
                        self.params.stem_mixer.apply_quick_preset(idx);
                        dirty = true;
                        self.footer_msg = format!("Stem Mixer → {lbl}");
                    }
                }
            });

            // UPPER VOLUME REVERB CONSOLE (0%..200% Aux Reverb Send per Stem!)
            if self.show_upper_stem_reverb {
                ui.add_space(8.0);
                egui::Frame::NONE
                    .fill(PAPER)
                    .stroke(Stroke::new(1.0_f32, RULE))
                    .corner_radius(egui::CornerRadius::same(R_CTRL))
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("UPPER STEM REVERB SEND (0% – 200%)").strong().monospace().size(9.5).color(INK));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if swiss_pill(ui, "Concert +", false, 18.0).clicked() {
                                    self.params.stem_mixer.reverb_sends = [0.65, 0.15, 0.75, 1.55];
                                    dirty = true;
                                }
                                if swiss_pill(ui, "Natural", false, 18.0).clicked() {
                                    self.params.stem_mixer.reverb_sends = [0.15, 0.0, 0.20, 1.0];
                                    dirty = true;
                                }
                                if swiss_pill(ui, "All Dry", false, 18.0).clicked() {
                                    self.params.stem_mixer.reverb_sends = [0.0, 0.0, 0.0, 0.0];
                                    dirty = true;
                                }
                            });
                        });
                        ui.add_space(6.0);
                        let rev_names = ["VOCAL REV", "BASS REV", "DRUMS REV", "MUSIC REV"];
                        ui.columns(4, |rcols| {
                            for i in 0..4 {
                                rcols[i].vertical(|ui| {
                                    let val = self.params.stem_mixer.reverb_sends[i];
                                    let pct = (val * 100.0).round() as i32;
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(rev_names[i]).monospace().size(9.2).color(INK_70));
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            ui.label(
                                                RichText::new(format!("{pct}%"))
                                                    .strong()
                                                    .monospace()
                                                    .size(9.8)
                                                    .color(if pct > 100 { INK } else if pct == 0 { INK_45 } else { INK_70 }),
                                            );
                                        });
                                    });
                                    // Crisp visual upper-volume indicator bar (0..200% with 100% unity hairline!)
                                    let (bar_r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 5.0), Sense::hover());
                                    let bp = ui.painter_at(bar_r);
                                    bp.rect_filled(bar_r, 1.0, SURFACE_2);
                                    let fill_w = (bar_r.width() * (val / 2.0).clamp(0.0, 1.0)).max(0.0);
                                    if fill_w > 0.5 {
                                        bp.rect_filled(
                                            Rect::from_min_size(bar_r.min, Vec2::new(fill_w, bar_r.height())),
                                            1.0,
                                            INK,
                                        );
                                    }
                                    let mid_x = bar_r.left() + bar_r.width() * 0.5;
                                    bp.line_segment(
                                        [Pos2::new(mid_x, bar_r.top()), Pos2::new(mid_x, bar_r.bottom())],
                                        Stroke::new(1.0_f32, WHITE),
                                    );
                                    ui.add_space(2.0);
                                    let sl = egui::Slider::new(&mut self.params.stem_mixer.reverb_sends[i], 0.0..=2.0)
                                        .show_value(false);
                                    if ui.add_sized([ui.available_width(), 16.0], sl).changed() {
                                        dirty = true;
                                    }
                                });
                            }
                        });
                    });
            }

            ui.add_space(8.0);
            let live_stems = if video_context {
                self.telemetry.video_stems
            } else {
                let ai = &self.telemetry.ai;
                [ai.stem_vocal, ai.stem_lfe, ai.stem_foreground, ai.stem_ambient]
            };
            let eff = self.params.stem_mixer.effective_gains();
            let labels = ["Vocal / Dialogue", "Bass / Sub-LFE", "Drums / SFX", "Music / Other"];
            for (i, name) in labels.iter().enumerate() {
                let muted = self.params.stem_mixer.mute[i];
                let solo = self.params.stem_mixer.solo[i];
                let is_cut = eff[i] <= 0.001;
                ui.horizontal(|ui| {
                    if swiss_pill(ui, "S", solo, 22.0).clicked() {
                        self.params.stem_mixer.solo[i] = !self.params.stem_mixer.solo[i];
                        dirty = true;
                    }
                    if swiss_pill(ui, "M", muted, 22.0).clicked() {
                        self.params.stem_mixer.mute[i] = !self.params.stem_mixer.mute[i];
                        dirty = true;
                    }
                    ui.add_sized([114.0, 18.0], egui::Label::new(RichText::new(*name).size(10.8).color(if is_cut { INK_45 } else { INK })));

                    let pct_txt = if is_cut { "MUTE".into() } else { format!("{:.0}%", self.params.stem_mixer.gains[i] * 100.0) };
                    ui.allocate_ui(Vec2::new(ui.available_width() * 0.62, 18.0), |ui| {
                        if swiss_slider_row(ui, "", &mut self.params.stem_mixer.gains[i], 0.0..=2.0, &pct_txt, 0.0) {
                            dirty = true;
                        }
                    });
                    let lvl = if active_audio && !is_cut { (live_stems[i] * 1.4).clamp(0.0, 1.0) } else { 0.0 };
                    swiss_bar(ui, lvl, 7.0, format!("mix_{i}_{video_context}"));
                });
            }

            ui.add_space(6.0);
            ui.columns(3, |cols| {
                let txt0 = format!("{:.0}%", self.params.stem_mixer.vocal_intimacy * 100.0);
                if swiss_slider_row(&mut cols[0], "Vocal Distance", &mut self.params.stem_mixer.vocal_intimacy, 0.0..=1.0, &txt0, 94.0) {
                    dirty = true;
                }
                let txt1 = format!("{:.0}%", self.params.stem_mixer.ambient_spread * 100.0);
                if swiss_slider_row(&mut cols[1], "Ambient Width", &mut self.params.stem_mixer.ambient_spread, 0.0..=1.0, &txt1, 92.0) {
                    dirty = true;
                }
                let txt2 = format!("{:.0}%", self.params.stem_mixer.auto_dialogue_duck * 100.0);
                if swiss_slider_row(&mut cols[2], "Auto-Dlg Duck", &mut self.params.stem_mixer.auto_dialogue_duck, 0.0..=1.0, &txt2, 88.0) {
                    dirty = true;
                }
            });
        });
        dirty
    }

    // ------------------------------------------------------------------
    // TAB 3: EAR CALIBRATION LAB
    // ------------------------------------------------------------------
    fn ui_tab_ear_calibration(&mut self, ui: &mut egui::Ui, active_audio: bool) {
        let mut cal_dirty = false;
        egui::ScrollArea::vertical().show(ui, |ui| {
            swiss_card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        section_heading(ui, "01", "Blind Top-6 HRTF Shootout (A–F)");
                        ui.label(
                            RichText::new("Switch blindly between installed .sofa / .wav profiles on a 360° orbit cue.")
                                .size(11.0)
                                .color(INK_70),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if swiss_button(ui, "Stop", Some(SwissIcon::Stop), false, Vec2::new(72.0, 30.0)).clicked() {
                            self.engine.stop_all();
                            self.footer_msg = "Calibration test stopped.".into();
                        }
                        if swiss_button(ui, "Start 360° Shootout", Some(SwissIcon::Play), true, Vec2::new(146.0, 30.0)).clicked() {
                            if let Some(out) = self.outputs.get(self.sel_out_idx).cloned() {
                                self.sync_params_to_dsp();
                                self.shared_dsp.cal_blind_slot.store(self.blind_slot, Ordering::Relaxed);
                                match self.engine.start_calibration_test(
                                    &out,
                                    CalibrationTestKind::BlindHesuviShootout(self.blind_profiles.clone()),
                                ) {
                                    Ok(m) => self.footer_msg = m,
                                    Err(e) => self.footer_msg = format!("Calibration error: {e}"),
                                }
                            }
                        }
                        if swiss_button(ui, "Re-Shuffle", Some(SwissIcon::Refresh), false, Vec2::new(88.0, 30.0)).clicked() {
                            self.reshuffle_blind_hesuvi();
                            self.footer_msg = "Re-shuffled HRTF profiles blindly.".into();
                        }
                    });
                });

                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    let count = self.blind_profiles.len();
                    for i in 0..count {
                        let ch = (b'A' + (i as u8)) as char;
                        let sel = self.blind_slot == i;
                        let lbl = if self.blind_revealed { format!("{ch}: {}", self.blind_profiles[i]) } else { format!("Profile {ch}") };
                        if swiss_button(ui, &lbl, None, sel, Vec2::new(124.0, 32.0)).clicked() {
                            self.blind_slot = i;
                            self.shared_dsp.cal_blind_slot.store(i, Ordering::Relaxed);
                        }
                    }
                });

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let cur_ch = (b'A' + (self.blind_slot as u8)) as char;
                    if swiss_button(ui, &format!("Reveal & Apply Profile {cur_ch}"), Some(SwissIcon::Check), true, Vec2::new(190.0, 28.0)).clicked() {
                        self.blind_revealed = true;
                        if let Some(win) = self.blind_profiles.get(self.blind_slot).cloned() {
                            self.apply_winning_hesuvi(&win);
                        }
                    }
                    ui.add_space(12.0);
                    let phase_s = if !self.cal_phase_text.is_empty() { self.cal_phase_text.as_str() } else { "Start 360° Shootout and compare A–F." };
                    ui.label(RichText::new(phase_s).monospace().size(10.5).color(if active_audio { INK } else { INK_45 }));
                });
            });

            ui.add_space(10.0);

            ui.columns(2, |cols| {
                swiss_card_frame().show(&mut cols[0], |ui| {
                    ui.horizontal(|ui| {
                        section_heading(ui, "02", "Front vs. Back Pinna Resolver");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if swiss_button(ui, "Front ↔ Rear Test", Some(SwissIcon::Play), true, Vec2::new(132.0, 26.0)).clicked() {
                                if let Some(out) = self.outputs.get(self.sel_out_idx).cloned() {
                                    self.sync_params_to_dsp();
                                    if let Ok(m) = self.engine.start_calibration_test(&out, CalibrationTestKind::FrontBackResolver) {
                                        self.footer_msg = m;
                                    }
                                }
                            }
                        });
                    });
                    ui.label(RichText::new("Sweep Pinna Notch & Head Size until 0° Front vs 180° Rear separates clearly.").size(10.5).color(INK_70));
                    ui.add_space(8.0);

                    let is_front = self.cal_phase_text.starts_with("FRONT");
                    let is_rear = self.cal_phase_text.starts_with("REAR");
                    ui.horizontal(|ui| {
                        let bw = (ui.available_width() - 8.0) * 0.5;
                        for (lbl, lit) in [("FRONT (0° Ahead)", is_front), ("REAR (180° Behind)", is_rear)] {
                            egui::Frame::NONE
                                .fill(if lit { INK } else { PAPER })
                                .stroke(Stroke::new(1.0_f32, if lit { INK } else { RULE }))
                                .corner_radius(R_CTRL)
                                .inner_margin(egui::Margin::symmetric(8, 10))
                                .show(ui, |ui| {
                                    ui.set_min_width(bw - 16.0);
                                    ui.centered_and_justified(|ui| {
                                        ui.label(RichText::new(lbl).strong().size(11.0).color(if lit { WHITE } else { INK_45 }));
                                    });
                                });
                        }
                    });

                    ui.add_space(10.0);
                    let f_txt = format!("{:.0} Hz", self.params.ear_cal.pinna_notch_hz);
                    if swiss_slider_row(ui, "Pinna Notch Freq", &mut self.params.ear_cal.pinna_notch_hz, 6500.0..=10500.0, &f_txt, 148.0) { cal_dirty = true; }
                    let d_txt = format!("{:.0}%", self.params.ear_cal.pinna_depth * 100.0);
                    if swiss_slider_row(ui, "Pinna Depth", &mut self.params.ear_cal.pinna_depth, 0.0..=1.0, &d_txt, 148.0) { cal_dirty = true; }
                    let h_txt = format!("{:.2}x", self.params.head_size);
                    if swiss_slider_row(ui, "Head-Size ITD Scale", &mut self.params.head_size, 0.82..=1.20, &h_txt, 148.0) { cal_dirty = true; }
                });

                swiss_card_frame().show(&mut cols[1], |ui| {
                    section_heading(ui, "03", "Ear-Tip Seal, Balance & Lip-Sync");
                    ui.horizontal(|ui| {
                        let w = (ui.available_width() - 8.0) * 0.5;
                        if swiss_button(ui, "Seal & Balance", Some(SwissIcon::Headphones), false, Vec2::new(w, 28.0)).clicked() {
                            if let Some(out) = self.outputs.get(self.sel_out_idx).cloned() {
                                self.sync_params_to_dsp();
                                if let Ok(m) = self.engine.start_calibration_test(&out, CalibrationTestKind::SealAndBalance) {
                                    self.footer_msg = m;
                                }
                            }
                        }
                        if swiss_button(ui, "Lip-Sync Clap", Some(SwissIcon::Bolt), false, Vec2::new(w, 28.0)).clicked() {
                            if let Some(out) = self.outputs.get(self.sel_out_idx).cloned() {
                                self.sync_params_to_dsp();
                                if let Ok(m) = self.engine.start_calibration_test(&out, CalibrationTestKind::LipSyncClap) {
                                    self.footer_msg = m;
                                }
                            }
                        }
                    });
                    ui.add_space(8.0);
                    let flashing = Instant::now() < self.clap_flash_until;
                    egui::Frame::NONE
                        .fill(if flashing { INK } else { PAPER })
                        .stroke(Stroke::new(1.0_f32, if flashing { INK } else { RULE }))
                        .corner_radius(R_CTRL)
                        .inner_margin(egui::Margin::symmetric(10, 12))
                        .show(ui, |ui| {
                            ui.centered_and_justified(|ui| {
                                let txt = if flashing { "CLAP FLASH — SNAP FIRED" } else if !self.cal_phase_text.is_empty() { self.cal_phase_text.as_str() } else { "Lip-Sync & Seal Cue Monitor (Idle)" };
                                ui.label(RichText::new(txt).monospace().strong().size(11.0).color(if flashing { WHITE } else { INK_70 }));
                            });
                        });
                    ui.add_space(8.0);
                    let b = self.params.ear_cal.lr_balance_db;
                    let side_s = if b.abs() < 0.05 { "Center".into() } else if b < 0.0 { format!("L +{:.1} dB", -b) } else { format!("R +{:.1} dB", b) };
                    ui.horizontal(|ui| {
                        ui.allocate_ui(Vec2::new(ui.available_width() - 56.0, 18.0), |ui| {
                            if swiss_slider_row(ui, "L / R Balance", &mut self.params.ear_cal.lr_balance_db, -3.0..=3.0, &side_s, 110.0) {
                                cal_dirty = true;
                            }
                        });
                        if swiss_pill(ui, "Reset", false, 20.0).clicked() {
                            self.params.ear_cal.lr_balance_db = 0.0;
                            cal_dirty = true;
                        }
                    });
                });
            });

            ui.add_space(10.0);

            swiss_card_frame().show(ui, |ui| {
                section_heading(ui, "04", "Live WASAPI & Sync Telemetry");
                ui.columns(5, |cols| {
                    let metric = |ui: &mut egui::Ui, title: &str, val: String| {
                        egui::Frame::NONE
                            .fill(PAPER)
                            .stroke(Stroke::new(1.0_f32, RULE))
                            .corner_radius(R_CTRL)
                            .inner_margin(egui::Margin::same(10))
                            .show(ui, |ui| {
                                ui.label(RichText::new(title).size(10.0).color(INK_70));
                                ui.add_space(2.0);
                                ui.label(RichText::new(val).monospace().strong().size(14.0).color(INK));
                            });
                    };
                    let buf_ms = if active_audio { self.telemetry.buf_fill_ms } else { 0.0 };
                    let und = if active_audio { self.telemetry.underruns } else { 0 };
                    let trims = if active_audio { self.telemetry.drift_trims } else { 0 };
                    let dsp_ms = if active_audio { self.telemetry.dsp_ms } else { 0.0 };
                    let pk_db = if active_audio {
                        let pk = self.telemetry.peak_l.max(self.telemetry.peak_r).max(1e-5);
                        format!("{:+.1} dBFS", 20.0 * pk.log10())
                    } else {
                        "-inf dBFS".into()
                    };
                    metric(&mut cols[0], "WASAPI Buffer", format!("{buf_ms:.1} ms"));
                    metric(&mut cols[1], "Underruns", format!("{und}"));
                    metric(&mut cols[2], "Drift Trims", format!("{trims}"));
                    metric(&mut cols[3], "DSP Block", format!("{dsp_ms:.2} ms"));
                    metric(&mut cols[4], "Output Peak", pk_db);
                });
            });
        });

        if cal_dirty {
            self.sync_params_to_dsp();
        }
    }
}
