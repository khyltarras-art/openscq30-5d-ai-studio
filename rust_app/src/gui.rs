//! Ultra-Lightweight Zero-GPU Midnight Acoustic Studio GUI (egui + SIMD CPU softbuffer).

use crate::audio_ai::{SeparatorEngine, SCENE_NAMES};
use crate::gpu_vision::{
    enumerate_gpu_adapters, run_full_gpu_diagnostic, GpuAccelMode, GpuAdapterInfo, GpuCheckReport,
};
use crate::hrtf_vss::{load_hesuvi_wav_hrir, SpatialParams, TelemetrySnapshot, VSS_PRESETS};
use crate::openscq30::{
    DeviceSnapshot, OpenScq30Bridge, PairedDevice, ScannedBtDevice, BUTTON_ACTIONS,
    BUTTON_GESTURES, OFFICIAL_EQ_PRESETS, R50I_SPATIAL_EQ_CURVES,
};
use crate::video_mode::{
    detect_active_video, list_all_hrir_profiles, resolve_hrir_bank, DetectedVideo, VideoAiEngine,
    VideoAnalyzerHandle, VideoModeParams, VisualFrameState, ENV_ICONS, ENV_NAMES, PREV_H, PREV_W,
};
use crate::vss_apo::{
    download_vss_release, inspect_vss_stack, open_url, run_elevated_vss_script, VssStackStatus,
    EAPO_URL, HESUVI_URL, VBCABLE_URL, VSS_REPO_URL,
};
use crate::wasapi_engine::{
    list_wasapi_endpoints, run_native_71_channel_check, AudioEndpoint, CalibrationTestKind,
    LiveAudioEngine, SharedDspState,
};
use crate::win_tray::{
    is_autostart_enabled, set_autostart, trim_working_set, SystemEvent, TrayAndHotkeys, TrayState,
};

use crossbeam_channel::{unbounded, Receiver, Sender};
use egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, Vec2,
};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

const BG_DARK: Color32 = Color32::from_rgb(11, 15, 23);
const BG_CARD: Color32 = Color32::from_rgb(19, 26, 38);
const BG_PANEL: Color32 = Color32::from_rgb(26, 35, 51);
const BORDER: Color32 = Color32::from_rgb(38, 51, 72);
const CYAN: Color32 = Color32::from_rgb(0, 194, 255);
const BLUE: Color32 = Color32::from_rgb(37, 99, 235);
const VIOLET: Color32 = Color32::from_rgb(139, 92, 246);
const GREEN: Color32 = Color32::from_rgb(16, 185, 129);
const AMBER: Color32 = Color32::from_rgb(245, 158, 11);
const RED: Color32 = Color32::from_rgb(239, 68, 68);
const TEXT_PRI: Color32 = Color32::from_rgb(241, 245, 249);
const TEXT_MUT: Color32 = Color32::from_rgb(148, 163, 184);
const TEXT_DIM: Color32 = Color32::from_rgb(100, 116, 139);

const EQ_LABELS: [&str; 8] = ["100", "200", "400", "800", "1.6k", "3.2k", "6.4k", "12.8k"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Spatial5d,
    VideoSync,
    EarCal,
    SoundAnc,
    HardwareEq,
    ControlsTray,
    VssApo,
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

    // Audio devices
    sinks: Vec<AudioEndpoint>,
    outputs: Vec<AudioEndpoint>,
    sel_sink_idx: usize,
    sel_out_idx: usize,
    auto_route: bool,

    // Hardware state (OpenSCQ30)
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

    // Debounced BT writes (#5)
    pending_hw: HashMap<String, String>,
    pending_hw_deadline: Option<Instant>,

    // Device manager & BT scan
    scanned_bt: Vec<ScannedBtDevice>,
    pair_mac: String,
    pair_model: String,

    // Tab 5 VSS Native APO
    vss_status: VssStackStatus,
    vss_action_msg: String,
    vss_action_ok: bool,
    ch_check_running: bool,
    ch_check_report: String,
    ch_check_ok: bool,

    // Tray, Hotkeys, Window state (#3)
    tray: TrayAndHotkeys,
    min_to_tray: bool,
    autostart: bool,
    auto_pause_bt: bool,
    paused_for_disconnect: bool,
    pub is_hidden: bool,
    pub want_visible: Option<bool>,
    pub want_quit: bool,

    // Battery notifications & Conflict Guard (#5)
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

    // Real-Time Full GPU + AI Cinema Studio (Video Mode v2.4)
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

    // #5A / #5B / #5C Interactive Ear-Fit, Blind HeSuVi Shootout & Lip-Sync Lab
    blind_profiles: Vec<String>,
    blind_slot: usize,
    blind_revealed: bool,
    blind_seed: u64,
    last_clap_seq: u32,
    clap_flash_until: Instant,
    cal_phase_text: String,
}

impl StudioApp {
    pub fn new(ctx: &egui::Context, start_minimized: bool, wake: Arc<dyn Fn() + Send + Sync>) -> Self {
        // Apply sleek Midnight Acoustic Studio theme once
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = BG_DARK;
        visuals.window_fill = BG_CARD;
        visuals.extreme_bg_color = Color32::from_rgb(8, 11, 18);
        visuals.faint_bg_color = BG_PANEL;
        visuals.widgets.noninteractive.bg_fill = BG_CARD;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
        visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRI);
        visuals.widgets.inactive.bg_fill = BG_PANEL;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
        visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRI);
        visuals.widgets.hovered.bg_fill = Color32::from_rgb(35, 48, 70);
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, CYAN);
        visuals.widgets.active.bg_fill = BLUE;
        visuals.selection.bg_fill = BLUE;
        visuals.selection.stroke = Stroke::new(1.0_f32, CYAN);
        ctx.set_visuals(visuals);

        let shared_dsp = SharedDspState::new();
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
            ch_check_report: "Plays discrete tones to FL, FR, FC, LFE, BL, BR, SL, SR on Headphones (soundcore R50i NC) and measures real WASAPI endpoint peaks.".into(),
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
            footer_msg: "Ready • Native Rust 5D AI Studio (Zero-GPU Ultra-Light • Ctrl+Alt+5 / V / A / G / L)".into(),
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
        };
        app.reshuffle_blind_hesuvi();
        app.spawn_hw_init();
        app.spawn_bg(|| BgResult::GpuAdapters(enumerate_gpu_adapters()));
        app
    }

    fn spawn_bg<F: FnOnce() -> BgResult + Send + 'static>(&self, f: F) {
        let tx = self.bg_tx.clone();
        let wake = self.wake.clone();
        std::thread::spawn(move || {
            let _ = tx.send(f());
            (wake)();
        });
    }

    fn sync_params_to_dsp(&self) {
        if let Ok(mut p) = self.shared_dsp.params.lock() {
            *p = self.params.clone();
        }
        if let Ok(mut vp) = self.shared_dsp.video_params.lock() {
            *vp = self.video_params.clone();
        }
    }

    fn spawn_hw_init(&mut self) {
        let Some(br) = self.bridge.clone() else {
            self.footer_msg = "openscq30-cli.exe unavailable".into();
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
        self.footer_msg = format!("Syncing hardware with {} ({})...", dev.model, dev.mac_address);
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
        self.footer_msg = format!("Sending to R50i NC: {summary}...");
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
                    "Left: {}%  |  Right: {}% — charge soon!",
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
        self.footer_msg = format!("Synced {} ({}) cleanly.", self.hw_snap.model, self.hw_snap.mac_address);
    }

    fn toggle_live_engine(&mut self) {
        if self.engine.is_live {
            self.engine.stop_all();
            self.video_analyzer = None;
            self.video_params.enabled = false;
            self.video_auto_started_engine = false;
            self.paused_for_disconnect = false;
            self.footer_msg = "Live 5D / VSS Engine stopped — Windows default audio restored.".into();
            return;
        }
        let (Some(sink), Some(out)) = (self.sinks.get(self.sel_sink_idx).cloned(), self.outputs.get(self.sel_out_idx).cloned()) else {
            self.footer_msg = "Missing capture sink or output headset.".into();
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

        // Start toggleable GPU / CPU Vision AI analyzer thread
        self.video_analyzer = Some(VideoAnalyzerHandle::start(
            self.shared_dsp.visual_state.clone(),
            active_target.as_ref(),
            self.video_params.gpu_mode,
        ));

        // Start (or switch into) ultra-low-latency 0 ms-DSP WASAPI Video Sync engine!
        let (Some(sink), Some(out)) = (self.sinks.get(self.sel_sink_idx).cloned(), self.outputs.get(self.sel_out_idx).cloned()) else {
            self.footer_msg = "Video analyzer started (select Sink & R50i NC Output to route audio).".into();
            return;
        };
        match self.engine.start_live(&sink, &out, self.auto_route, true) {
            Ok(_) => {
                self.paused_for_disconnect = false;
                let src = active_target
                    .as_ref()
                    .map(|d| format!("{} — {}", d.app_label, d.media_title))
                    .unwrap_or_else(|| "Active Screen".into());
                self.footer_msg = format!("🎬 VIDEO SYNC LIVE (0 ms DSP) • {src}");
                // Auto-enable R50i NC hardware Low-Latency Gaming Mode for tightest BT lip-sync!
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
                self.footer_msg = "Video Sync Mode OFF — Windows default audio restored.".into();
            } else if let (Some(sink), Some(out)) = (self.sinks.get(self.sel_sink_idx).cloned(), self.outputs.get(self.sel_out_idx).cloned()) {
                let _ = self.engine.start_live(&sink, &out, self.auto_route, false);
                self.footer_msg = "Video Sync Mode OFF — returned to Dual-Neural 5D AI Surround.".into();
            }
        } else {
            self.footer_msg = "Video Sync Mode OFF.".into();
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
        let mut top: Vec<String> = self
            .installed_hesuvi
            .iter()
            .take(6)
            .cloned()
            .collect();
        if top.is_empty() {
            top = list_all_hrir_profiles().into_iter().take(6).collect();
        }
        // Deterministic Xorshift Fisher-Yates shuffle so A..F are truly blind!
        let mut rng = self.blind_seed ^ (Instant::now().elapsed().as_nanos() as u64).wrapping_mul(0x9E37_79B9);
        self.blind_seed = self.blind_seed.wrapping_add(0xD1B5_4A32_D192_ED03);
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
        self.footer_msg = format!("Applied winning HRIR profile '{profile_name}' to BOTH 5D AI & Video Cinema Mode!");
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
        if self.min_to_tray && !self.want_quit {
            self.is_hidden = true;
            self.want_visible = Some(false);
            trim_working_set();
            self.tray.notify("Minimized to System Tray", "OpenSCQ30 5D AI Studio keeps running cleanly in the background.");
            false
        } else {
            self.engine.stop_all();
            self.tray.stop();
            true
        }
    }

    pub fn shutdown(&mut self) {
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
        if (self.engine.is_active() || self.video_params.enabled) && !self.is_hidden {
            delay = delay.min(Duration::from_millis(33)); // Smooth 30 FPS Radar, Spectrum & Video Preview
        }
        delay
    }

    pub fn process_events_and_timers(&mut self) -> bool {
        let mut changed = false;

        // Poll background results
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
                            self.footer_msg = format!("Updated R50i NC: {s}");
                            if refresh { self.spawn_hw_refresh(); }
                        }
                        Err(e) => self.footer_msg = format!("Hardware write error: {e}"),
                    }
                }
                BgResult::BtScan(list) => {
                    if let Some(first) = list.first() {
                        self.pair_mac = first.mac.clone();
                    }
                    self.scanned_bt = list;
                }
                BgResult::VssAction(r) => {
                    match r {
                        Ok(m) => { self.vss_action_ok = true; self.vss_action_msg = m; }
                        Err(e) => { self.vss_action_ok = false; self.vss_action_msg = e; }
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

                    // Auto-Pause / Auto-Resume on R50i NC Disconnect/Reconnect (#3)
                    let r50i_out = self.outputs.iter().find(|o| {
                        let l = o.name.to_lowercase();
                        l.contains("r50i") && !l.contains("hands-free")
                    }).cloned();

                    if self.auto_pause_bt {
                        if self.engine.is_live && self.engine.active_out_name.to_lowercase().contains("r50i") && r50i_out.is_none() {
                            self.engine.stop_all();
                            self.paused_for_disconnect = true;
                            if let Ok(mut st) = self.shared_dsp.status_text.lock() {
                                *st = "Auto-Paused (R50i NC disconnected — waiting to resume)".into();
                            }
                        } else if self.paused_for_disconnect {
                            if let (Some(r50), Some(sink)) = (r50i_out.as_ref(), self.sinks.get(self.sel_sink_idx).cloned()) {
                                self.sync_params_to_dsp();
                                if self.engine.start_live(&sink, r50, self.auto_route, self.video_params.enabled).is_ok() {
                                    self.paused_for_disconnect = false;
                                    self.tray.notify("R50i NC Reconnected", "Resumed Live 5D AI Surround automatically.");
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
                                // Reset prompted key once playback stops so next video prompts again cleanly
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

        // Poll System Tray & Global Win32 Hotkey events!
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
                    self.footer_msg = if self.params.enabled { "5D / VSS: ENABLED (Hotkey)".into() } else { "5D / VSS: BYPASS OFF (Hotkey)".into() };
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
                    self.footer_msg = "Video Mode prompt dismissed for current video.".into();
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
                    self.footer_msg = if self.params.scene_locked { "AI Scene: LOCKED".into() } else { "AI Scene: UNLOCKED (Auto)".into() };
                }
                SystemEvent::QuitApp => {
                    self.video_analyzer = None;
                    self.engine.stop_all();
                    self.tray.stop();
                    self.want_quit = true;
                }
            }
        }

        // Flush debounced Bluetooth writes
        self.flush_debounced_hw();
        self.engine.poll_finished();

        // Snapshot latest DSP, Video Visual & Ear Calibration telemetry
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

        // Update dynamic Tray Icon & live tooltip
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
            (Some(l), Some(r)) => format!("R50i L:{l}% R:{r}%"),
            _ => "R50i NC".into(),
        };
        let mode = if self.video_params.enabled && self.engine.is_live {
            let env_i = self.video_params.override_env.unwrap_or(self.visual_snap.dominant_env);
            format!("VIDEO SYNC ({})", ENV_NAMES[env_i.min(6)])
        } else if self.engine.is_live && self.params.enabled {
            format!("5D ON ({})", SCENE_NAMES[self.telemetry.ai.scene_idx])
        } else {
            "Idle".into()
        };
        self.tray.update_status(t_state, &format!("OpenSCQ30 5D AI • {mode} • {batt}"));

        // Periodic 2.5s lightweight Chrome YouTube / VLC active video detection
        if (self.video_params.auto_detect_popup || self.video_params.enabled)
            && self.last_video_poll.elapsed() >= Duration::from_millis(2500)
        {
            self.last_video_poll = Instant::now();
            self.spawn_bg(|| BgResult::VideoCheck(detect_active_video()));
        }

        // Periodic 12s Bluetooth hot-plug watch (background thread so GUI never stutters!)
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

        // 1. TOP HEADER BAR
        egui::TopBottomPanel::top("header")
            .frame(egui::Frame::NONE.fill(BG_CARD).inner_margin(egui::Margin::symmetric(16, 10)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("OPENSCQ30").size(17.0).strong().color(TEXT_PRI));
                            ui.label(RichText::new("5D AI STUDIO").size(17.0).strong().color(CYAN));
                            ui.label(RichText::new("RUST v2.5").size(11.0).strong().color(VIOLET));
                        });
                        if self.hw_snap.connected {
                            let name = if self.hw_snap.model == "SoundcoreA3959" { "Soundcore R50i NC (A3959)" } else { &self.hw_snap.model };
                            let tag = if self.hw_snap.is_demo { " [DEMO]" } else { " • Connected" };
                            ui.label(RichText::new(format!("{name} ({}){tag}", self.hw_snap.mac_address)).size(11.5).color(GREEN));
                        } else if !self.hw_snap.mac_address.is_empty() {
                            ui.label(RichText::new(format!("Offline ({}) — waiting for Bluetooth", self.hw_snap.mac_address)).size(11.5).color(AMBER));
                        } else {
                            ui.label(RichText::new("Universal Spatial Audio Ready (Works with ANY Headphones + Soundcore BT)").size(11.2).color(TEXT_MUT));
                        }
                    });

                    ui.add_space(16.0);
                    // Battery & Firmware Pill
                    egui::Frame::NONE
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0, BORDER))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(egui::Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let (tl, pl, _) = self.hw_snap.parse_battery("Left", "isChargingLeft");
                                let (tr, pr, _) = self.hw_snap.parse_battery("Right", "isChargingRight");
                                let col_b = |p: Option<i32>| match p {
                                    Some(x) if x <= 20 => RED,
                                    Some(x) if x <= 45 => AMBER,
                                    Some(_) => GREEN,
                                    None => TEXT_MUT,
                                };
                                ui.label(RichText::new(tl).strong().color(col_b(pl)));
                                ui.separator();
                                ui.label(RichText::new(tr).strong().color(col_b(pr)));
                                ui.separator();
                                let fw = self.hw_snap.get_str("firmwareVersionLeft").unwrap_or_else(|| "--".into());
                                ui.label(RichText::new(format!("FW {fw}")).size(11.0).color(TEXT_MUT));
                            });
                        });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Master 5D / VSS ON-OFF Toggle
                        let btn_col = if self.params.enabled { CYAN } else { BG_PANEL };
                        let txt_col = if self.params.enabled { BG_DARK } else { TEXT_MUT };
                        let lbl = if self.params.enabled { "5D / VSS: ON" } else { "5D / VSS: OFF" };
                        if ui.add(egui::Button::new(RichText::new(lbl).strong().color(txt_col)).fill(btn_col).min_size(Vec2::new(106.0, 32.0))).clicked() {
                            self.params.enabled = !self.params.enabled;
                            self.sync_params_to_dsp();
                        }

                        // Quick Zero-Lag Video Sync Mode Toggle!
                        let v_on = self.video_params.enabled;
                        let v_col = if v_on { GREEN } else { BG_PANEL };
                        let v_txt = if v_on { BG_DARK } else { TEXT_PRI };
                        let v_lbl = if v_on { "🎬 Video Sync: ON" } else { "🎬 Video Sync" };
                        if ui.add(
                            egui::Button::new(RichText::new(v_lbl).strong().color(v_txt))
                                .fill(v_col)
                                .stroke(Stroke::new(1.0_f32, if v_on { GREEN } else { BORDER }))
                                .min_size(Vec2::new(124.0, 32.0)),
                        ).clicked() {
                            self.toggle_video_mode();
                        }

                        if ui.add(egui::Button::new("↻ Refresh").min_size(Vec2::new(72.0, 32.0))).clicked() {
                            self.spawn_hw_refresh();
                            self.spawn_bg(|| {
                                let (s, o) = list_wasapi_endpoints();
                                BgResult::AudioDevices(s, o)
                            });
                        }

                        if ui.add(
                            egui::Button::new(RichText::new("⚡ Sync R50i NC").strong().color(AMBER))
                                .fill(Color32::from_rgb(30, 41, 59))
                                .stroke(Stroke::new(1.0_f32, AMBER))
                                .min_size(Vec2::new(126.0, 32.0)),
                        ).clicked() {
                            self.sync_r50i_for_pc_5d();
                        }
                    });
                });
            });

        // 2. SMART HARDWARE CONFLICT GUARD BANNER (#5)
        self.render_conflict_banner(ctx, active_audio);

        // 3. TAB STRIP
        egui::TopBottomPanel::top("tab_bar")
            .frame(egui::Frame::NONE.fill(BG_DARK).inner_margin(egui::Margin::symmetric(14, 6)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    for (t, lbl) in [
                        (Tab::Spatial5d, "🎧 5D AI Surround"),
                        (Tab::VideoSync, "🎬 Video Sync Mode"),
                        (Tab::EarCal, "🎯 Ear Calibration"),
                        (Tab::SoundAnc, "🔇 R50i NC & ANC"),
                        (Tab::HardwareEq, "🎚 8-Band EQ"),
                        (Tab::ControlsTray, "⚙ Tray & Devices"),
                        (Tab::VssApo, "🛰 VSS Native APO"),
                    ] {
                        let sel = self.tab == t;
                        let accent = if t == Tab::VideoSync && self.video_params.enabled { GREEN } else { BLUE };
                        let btn = egui::Button::new(RichText::new(lbl).strong().color(if sel { Color32::WHITE } else { TEXT_MUT }))
                            .fill(if sel { accent } else { BG_CARD })
                            .stroke(Stroke::new(1.0_f32, if sel { CYAN } else if t == Tab::VideoSync && self.video_params.enabled { GREEN } else { BORDER }))
                            .min_size(Vec2::new(0.0, 32.0));
                        if ui.add(btn).clicked() {
                            self.tab = t;
                        }
                    }
                });
            });

        // 4. FOOTER STATUS BAR
        egui::TopBottomPanel::bottom("footer")
            .frame(egui::Frame::NONE.fill(BG_CARD).inner_margin(egui::Margin::symmetric(14, 5)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&self.footer_msg).size(11.0).color(TEXT_MUT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let ms = if active_audio { self.telemetry.dsp_ms } else { 0.0 };
                        let buf_ms = if active_audio { self.telemetry.buf_fill_ms } else { 0.0 };
                        let und = if active_audio { self.telemetry.underruns } else { 0 };
                        let trims = if active_audio { self.telemetry.drift_trims } else { 0 };
                        if self.engine.is_video_mode && active_audio {
                            let c_ms = self.visual_snap.capture_ms;
                            let v_tag = if self.visual_snap.using_gpu { "GPU" } else { "CPU" };
                            let fps = self.visual_snap.vision_fps;
                            let h_col = if und == 0 { GREEN } else { AMBER };
                            ui.label(
                                RichText::new(format!(
                                    "Cinema 7.1.2: {ms:.2} ms/5.3ms • {v_tag}: {c_ms:.2} ms@{fps:.0}fps • Buf {buf_ms:.1} ms | {und} drops | {trims} trims"
                                ))
                                .monospace()
                                .size(10.4)
                                .color(h_col),
                            );
                        } else if active_audio {
                            let col = if und == 0 && ms < 2.5 { GREEN } else if ms < 5.0 { CYAN } else { AMBER };
                            ui.label(
                                RichText::new(format!(
                                    "Rust DSP: {ms:.2} ms/10.7ms • Buf {buf_ms:.1} ms | {und} underruns"
                                ))
                                .monospace()
                                .size(10.5)
                                .color(col),
                            );
                        } else {
                            ui.label(RichText::new("Audio Engine Idle • 0 drops").monospace().size(10.5).color(TEXT_DIM));
                        }
                    });
                });
            });

        // 5. MAIN TAB CONTENT
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(BG_DARK).inner_margin(egui::Margin::symmetric(14, 6)))
            .show(ctx, |ui| match self.tab {
                Tab::Spatial5d => self.ui_tab_5d(ui, active_audio),
                Tab::VideoSync => self.ui_tab_video_sync(ui),
                Tab::EarCal => self.ui_tab_ear_calibration(ui, active_audio),
                Tab::SoundAnc => self.ui_tab_anc(ui),
                Tab::HardwareEq => self.ui_tab_eq(ui),
                Tab::ControlsTray => self.ui_tab_controls(ui),
                Tab::VssApo => self.ui_tab_vss_apo(ui),
            });
    }
}

fn card_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(egui::Margin::same(12))
}

impl StudioApp {
    fn render_conflict_banner(&mut self, ctx: &egui::Context, active_audio: bool) {
        let live = self.engine.is_live && self.params.enabled;
        let scene = SCENE_NAMES[self.telemetry.ai.scene_idx];
        let conflict = if live && self.hw_snap.connected && self.hw_surround {
            Some(("bud_sur", "⚠ Conflict: R50i NC On-Bud 3D Surround is ON while PC 5D Engine is active (double spatialization).", "Turn Off On-Bud Surround"))
        } else if live && self.vss_status.bt_sync_fix_active && self.engine.active_out_name.to_lowercase().contains("r50i") {
            Some(("bt_apo", "⚠ Notice: Native VSS APO (BT Sync Fix) is active on R50i NC AND Tab 1 Live Engine is running (disable one to avoid double HRTF).", "Stop Tab 1 Engine"))
        } else if live && active_audio && !self.telemetry.ai.is_silent && self.hw_snap.connected && scene == "FPS Gaming" && !self.hw_gaming {
            Some(("fps_gam", "🎮 Audio AI detected FPS Gaming — R50i NC Low-Latency Gaming Mode is OFF.", "Enable Gaming Mode"))
        } else {
            None
        };

        if let Some((key, msg, btn_lbl)) = conflict {
            if self.conflict_dismissed == key { return; }
            egui::TopBottomPanel::top("conflict_banner")
                .frame(egui::Frame::NONE.fill(Color32::from_rgb(42, 31, 11)).inner_margin(egui::Margin::symmetric(16, 6)))
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(msg).strong().size(11.5).color(Color32::from_rgb(252, 211, 77)));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("✕").clicked() {
                                self.conflict_dismissed = key.into();
                            }
                            if ui.add(egui::Button::new(RichText::new(btn_lbl).strong().color(BG_DARK)).fill(AMBER)).clicked() {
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
    // TAB 1: 5D AI & VIRTUAL SURROUND
    // ------------------------------------------------------------------
    fn ui_tab_5d(&mut self, ui: &mut egui::Ui, active_audio: bool) {
        let total_w = ui.available_width();
        let left_w = (total_w * 0.37).clamp(350.0, 440.0);

        ui.horizontal_top(|ui| {
            // LEFT COLUMN: Routing + 5D Radar + 24-Band Spectrum + Test Bench
            ui.allocate_ui_with_layout(Vec2::new(left_w, ui.available_height()), egui::Layout::top_down(egui::Align::LEFT), |ui| {
                egui::ScrollArea::vertical().id_salt("tab1_left").show(ui, |ui| {
                    // Card 1A: Routing
                    card_frame().show(ui, |ui| {
                        ui.label(RichText::new("REAL-TIME WASAPI AUDIO ENGINE").strong().size(12.0).color(CYAN));
                        ui.add_space(6.0);

                        ui.label(RichText::new("Virtual Capture Sink (Loopback):").size(11.0).color(TEXT_MUT));
                        let cur_sink = self.sinks.get(self.sel_sink_idx).map(|d| format!("{} ({}ch)", d.name, d.channels)).unwrap_or_else(|| "None".into());
                        egui::ComboBox::from_id_salt("cb_sink").selected_text(cur_sink).width(ui.available_width()).show_ui(ui, |ui| {
                            for (i, d) in self.sinks.iter().enumerate() {
                                ui.selectable_value(&mut self.sel_sink_idx, i, format!("{} ({}ch)", d.name, d.channels));
                            }
                        });

                        ui.add_space(4.0);
                        ui.label(RichText::new("Output Headset (Binaural Render):").size(11.0).color(TEXT_MUT));
                        let cur_out = self.outputs.get(self.sel_out_idx).map(|d| d.name.clone()).unwrap_or_else(|| "None".into());
                        egui::ComboBox::from_id_salt("cb_out").selected_text(cur_out).width(ui.available_width()).show_ui(ui, |ui| {
                            for (i, d) in self.outputs.iter().enumerate() {
                                ui.selectable_value(&mut self.sel_out_idx, i, &d.name);
                            }
                        });

                        ui.add_space(4.0);
                        ui.checkbox(&mut self.auto_route, "Auto-route Windows Default Audio (restores R50i NC on Stop)");
                        ui.add_space(6.0);

                        let (btn_txt, btn_col) = if self.engine.is_live {
                            ("■  STOP LIVE 5D / VSS ENGINE", RED)
                        } else {
                            ("▶  START LIVE 5D / VSS ENGINE", GREEN)
                        };
                        if ui.add(egui::Button::new(RichText::new(btn_txt).strong().size(13.0).color(Color32::WHITE)).fill(btn_col).min_size(Vec2::new(ui.available_width(), 38.0))).clicked() {
                            self.toggle_live_engine();
                        }

                        ui.add_space(4.0);
                        let st_txt = self.shared_dsp.status_text.lock().map(|g| g.clone()).unwrap_or_default();
                        ui.label(RichText::new(st_txt).size(11.0).color(if self.engine.is_live { GREEN } else { TEXT_MUT }));
                        if !self.sinks.iter().any(|s| s.is_virtual_sink) {
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new("Tip: No Virtual Audio Cable detected on this PC. File Audition & Ear Calibration work immediately; for live system-wide audio:")
                                        .size(10.0)
                                        .color(AMBER),
                                );
                                if ui.small_button("Get Free VB-Cable").clicked() {
                                    open_url(VBCABLE_URL);
                                }
                            });
                        }
                    });

                    ui.add_space(8.0);

                    // Card 1B: GPU 360° 5D Spatial Radar + 24-Band FFT Spectrum
                    card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("LIVE 5D RADAR & 24-BAND SPECTRUM").strong().size(11.5).color(CYAN));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let ms = if active_audio { self.telemetry.dsp_ms } else { 0.0 };
                                ui.label(RichText::new(format!("{ms:.2} ms")).monospace().size(11.0).color(GREEN));
                            });
                        });
                        ui.add_space(4.0);
                        let test_lbl = self.shared_dsp.test_label.lock().map(|g| g.clone()).unwrap_or_default();
                        self.draw_spatial_radar(ui, active_audio, &test_lbl);
                        ui.add_space(4.0);
                        self.draw_spectrum_24(ui, active_audio && !self.telemetry.ai.is_silent);
                        ui.add_space(6.0);
                        for (tag, pk) in [("L", if active_audio { self.telemetry.peak_l } else { 0.0 }), ("R", if active_audio { self.telemetry.peak_r } else { 0.0 })] {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(tag).monospace().size(10.5).color(TEXT_MUT));
                                ui.add(egui::ProgressBar::new(pk.clamp(0.0, 1.0)).desired_height(7.0).fill(CYAN));
                            });
                        }
                    });

                    ui.add_space(8.0);

                    // Card 1C: Instant A/B Test Bench
                    card_frame().show(ui, |ui| {
                        ui.label(RichText::new("INSTANT A/B TEST BENCH (DIRECT TO R50i NC)").strong().size(11.0).color(AMBER));
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            let w = (ui.available_width() - 6.0) * 0.5;
                            if ui.add(egui::Button::new("🔊 7.1 + 5D Sweep").min_size(Vec2::new(w, 30.0))).clicked() {
                                if let Some(out) = self.outputs.get(self.sel_out_idx).cloned() {
                                    self.sync_params_to_dsp();
                                    if let Ok(m) = self.engine.start_channel_sweep(&out) { self.footer_msg = m; }
                                }
                            }
                            if ui.add(egui::Button::new("🎧 Head-Fit Test").min_size(Vec2::new(w, 30.0))).clicked() {
                                if let Some(out) = self.outputs.get(self.sel_out_idx).cloned() {
                                    self.sync_params_to_dsp();
                                    if let Ok(m) = self.engine.start_head_fit_test(&out) { self.footer_msg = m; }
                                }
                            }
                        });
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            if ui.add(egui::Button::new("🎵 Audition Audio File (WAV/MP3/FLAC)").min_size(Vec2::new(ui.available_width() - 68.0, 30.0))).clicked() {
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
                            if ui.add(egui::Button::new(RichText::new("■ Stop").color(Color32::from_rgb(252, 165, 165))).fill(Color32::from_rgb(59, 29, 36)).min_size(Vec2::new(62.0, 30.0))).clicked() {
                                self.engine.stop_all();
                                self.footer_msg = "Audition stopped.".into();
                            }
                        });
                    });
                });
            });

            ui.add_space(8.0);

            // RIGHT COLUMN: Presets + Dual-Neural Audio AI v2 + Deep 5D Controls
            ui.allocate_ui_with_layout(Vec2::new(ui.available_width(), ui.available_height()), egui::Layout::top_down(egui::Align::LEFT), |ui| {
                egui::ScrollArea::vertical().id_salt("tab1_right").show(ui, |ui| {
                    let mut dirty = false;

                    // Card 2A: Virtual Surround Emulation Presets
                    card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("VIRTUAL SURROUND EMULATION PRESETS").strong().size(12.0).color(CYAN));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button("📂 Load HeSuVi .wav HRIR").clicked() {
                                    let mut dlg = rfd::FileDialog::new().add_filter("HeSuVi HRIR WAV", &["wav"]);
                                    let hesuvi_dir = std::path::Path::new(r"C:\Program Files\EqualizerAPO\config\HeSuVi\hrir");
                                    if hesuvi_dir.is_dir() { dlg = dlg.set_directory(hesuvi_dir); }
                                    if let Some(path) = dlg.pick_file() {
                                        match load_hesuvi_wav_hrir(&path, self.params.head_size) {
                                            Ok(bank) => {
                                                let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
                                                self.params.custom_hrir_name = Some(name.clone());
                                                if let Ok(mut g) = self.shared_dsp.pending_hrir.lock() { *g = Some(bank); }
                                                dirty = true;
                                                self.footer_msg = format!("Loaded custom HeSuVi HRIR: {name}");
                                            }
                                            Err(e) => self.footer_msg = format!("HRIR error: {e}"),
                                        }
                                    }
                                }
                            });
                        });
                        ui.add_space(6.0);

                        let sel_txt = self.params.custom_hrir_name.clone().unwrap_or_else(|| VSS_PRESETS[self.params.preset_idx].name.to_string());
                        egui::ComboBox::from_id_salt("cb_preset").selected_text(sel_txt).width(ui.available_width()).show_ui(ui, |ui| {
                            for (i, pr) in VSS_PRESETS.iter().enumerate() {
                                if ui.selectable_label(self.params.preset_idx == i && self.params.custom_hrir_name.is_none(), pr.name).clicked() {
                                    self.params.apply_preset_defaults(i);
                                    dirty = true;
                                }
                            }
                        });

                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            for (i, pr) in VSS_PRESETS.iter().enumerate() {
                                let sel = self.params.preset_idx == i && self.params.custom_hrir_name.is_none();
                                if ui.add(egui::Button::new(pr.short_name).fill(if sel { BLUE } else { BG_PANEL })).clicked() {
                                    self.params.apply_preset_defaults(i);
                                    dirty = true;
                                }
                            }
                        });
                        ui.add_space(4.0);
                        let desc = if let Some(cn) = &self.params.custom_hrir_name {
                            format!("Custom HeSuVi HRIR active: {cn} (Partitioned UPOLS FFT Convolution)")
                        } else {
                            VSS_PRESETS[self.params.preset_idx].desc.to_string()
                        };
                        ui.label(RichText::new(desc).size(11.0).color(TEXT_MUT));
                    });

                    ui.add_space(8.0);

                    // Card 2B: Dual-Neural Audio AI v2 Dashboard (Switchable Engine!)
                    card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!("DUAL-NEURAL AUDIO AI  •  {}", self.params.separator_engine.label()))
                                    .strong()
                                    .size(11.5)
                                    .color(VIOLET),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.checkbox(&mut self.params.scene_locked, "🔒 Lock Scene").changed() { dirty = true; }
                                if ui.checkbox(&mut self.params.ai_adaptive, "Auto-Adaptive").changed() { dirty = true; }
                            });
                        });

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Separator Engine:").strong().size(11.0).color(TEXT_MUT));
                            for (eng, lbl) in [
                                (SeparatorEngine::StemgenRt, "🏆 StemgenRT FP16 (4-Stem AI • 6 ms)"),
                                (SeparatorEngine::ArcaneBandSplit, "⚡ Arcane (Eco)"),
                                (SeparatorEngine::StemMaskNet, "🎛 StemMaskNet (Eco)"),
                            ] {
                                let sel = self.params.separator_engine == eng;
                                if ui.add(
                                    egui::Button::new(RichText::new(lbl).size(10.5).strong().color(if sel { BG_DARK } else { TEXT_PRI }))
                                        .fill(if sel { CYAN } else { BG_PANEL }),
                                ).clicked() {
                                    self.params.separator_engine = eng;
                                    self.footer_msg = format!("Switched Live Separator Engine → {}", eng.label());
                                    dirty = true;
                                }
                            }
                        });
                        ui.add_space(4.0);

                        let ai = &self.telemetry.ai;
                        let live_sig = active_audio && !ai.is_silent;
                        ui.label(
                            RichText::new(format!(
                                "LUFS: {:+.1} dB   •   Loudness AI: +{}%   •   BT De-Harsh: -{:.1} dB   •   Transients: {}%",
                                if live_sig { ai.loudness_dbfs } else { -48.0 },
                                if live_sig { self.telemetry.loudness_boost_pct } else { 0 },
                                if live_sig { ai.sibilance_reduction_db } else { 0.0 },
                                if live_sig { (ai.transient_activity * 100.0).round() as i32 } else { 0 },
                            ))
                            .monospace()
                            .size(10.5)
                            .color(TEXT_MUT),
                        );
                        ui.add_space(6.0);

                        ui.columns(2, |cols| {
                            egui::Frame::NONE.fill(BG_PANEL).corner_radius(CornerRadius::same(8)).inner_margin(8.0).show(&mut cols[0], |ui| {
                                let sc_lbl = if live_sig {
                                    let tag = if ai.scene_locked { "🔒 Locked" } else if self.params.ai_adaptive { "Auto" } else { "Monitor" };
                                    format!("Scene: {} ({tag})", SCENE_NAMES[ai.scene_idx])
                                } else {
                                    "Scene: Waiting for audio...".into()
                                };
                                ui.label(RichText::new(sc_lbl).strong().size(11.5).color(if live_sig { CYAN } else { TEXT_MUT }));
                                ui.add_space(4.0);
                                for (i, sname) in SCENE_NAMES.iter().enumerate() {
                                    let p = if live_sig { ai.scene_probs[i] } else { 0.0 };
                                    ui.horizontal(|ui| {
                                        ui.add_sized([68.0, 14.0], egui::Label::new(RichText::new(*sname).size(10.5).color(TEXT_MUT)));
                                        ui.add(egui::ProgressBar::new(p).desired_height(8.0).fill(VIOLET).text(format!("{:.0}%", p * 100.0)));
                                    });
                                }
                            });

                            egui::Frame::NONE.fill(BG_PANEL).corner_radius(CornerRadius::same(8)).inner_margin(8.0).show(&mut cols[1], |ui| {
                                ui.label(RichText::new(self.params.separator_engine.label()).strong().size(11.5).color(TEXT_PRI));
                                ui.add_space(4.0);
                                let stems = [
                                    ("Vocals → Center", ai.stem_vocal, GREEN),
                                    ("Bass → LFE / Sub", ai.stem_lfe, AMBER),
                                    ("Drums → Punch/Side", ai.stem_foreground, CYAN),
                                    ("Other → 360° / 5D", ai.stem_ambient, VIOLET),
                                ];
                                for (lbl, val, col) in stems {
                                    let v = if live_sig { (val * 1.4).clamp(0.0, 1.0) } else { 0.0 };
                                    ui.horizontal(|ui| {
                                        ui.add_sized([110.0, 14.0], egui::Label::new(RichText::new(lbl).size(10.5).color(TEXT_MUT)));
                                        ui.add(egui::ProgressBar::new(v).desired_height(9.0).fill(col));
                                    });
                                }
                            });
                        });
                    });

                    ui.add_space(8.0);

                    // Card 2C: Deep Audio AI & 5D Refinements
                    card_frame().show(ui, |ui| {
                        ui.label(RichText::new("5D SPATIAL & AUDIO AI REFINEMENTS").strong().size(12.0).color(CYAN));
                        ui.add_space(6.0);

                        egui::Frame::NONE.fill(BG_PANEL).corner_radius(CornerRadius::same(8)).inner_margin(8.0).show(ui, |ui| {
                            egui::Grid::new("ai_toggles_grid").num_columns(3).spacing([14.0, 6.0]).show(ui, |ui| {
                                if ui.checkbox(&mut self.params.anti_smear, "⚡ Anti-Smear Transients").changed() { dirty = true; }
                                if ui.checkbox(&mut self.params.micro_motion, "🧭 Micro-Motion (±1.5°)").changed() { dirty = true; }
                                if ui.checkbox(&mut self.params.adaptive_loudness, "🔊 Loudness AI (LUFS)").changed() { dirty = true; }
                                ui.end_row();
                                if ui.checkbox(&mut self.params.sibilance_guard, "🛡 BT Sibilance Guard").changed() { dirty = true; }
                                if ui.checkbox(&mut self.params.bass_protect, "🔈 R50i Bass Protect").changed() { dirty = true; }
                                if ui.checkbox(&mut self.params.r50i_autoeq, "🎯 R50i HRTF AutoEQ").changed() { dirty = true; }
                                ui.end_row();
                            });
                        });

                        ui.add_space(8.0);
                        ui.columns(2, |cols| {
                            let mut sl = |ui: &mut egui::Ui, label: &str, val: &mut f32, range: std::ops::RangeInclusive<f32>, fmt: &str| {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(label).size(11.0).color(TEXT_PRI));
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        let txt = match fmt {
                                            "pct" => format!("{:.0}%", *val * 100.0),
                                            "dlg" => format!("+{:.1} dB", *val * 6.0),
                                            "head" => {
                                                let t = if *val < 0.94 { "Small" } else if *val > 1.07 { "Large" } else { "Med" };
                                                format!("{:.2}x ({t})", *val)
                                            }
                                            "hz" => format!("{:.2} Hz", *val),
                                            _ => format!("{:+.1} dB", *val),
                                        };
                                        ui.label(RichText::new(txt).monospace().size(11.0).color(CYAN));
                                    });
                                });
                                if ui.add(egui::Slider::new(val, range).show_value(false)).changed() {
                                    dirty = true;
                                }
                                ui.add_space(3.0);
                            };

                            sl(&mut cols[0], "5D Surround Immersion", &mut self.params.immersion, 0.0..=1.0, "pct");
                            sl(&mut cols[0], "Out-of-Head Externalization", &mut self.params.externalization, 0.0..=1.0, "pct");
                            sl(&mut cols[0], "AI Vocal Center Lock", &mut self.params.vocal_lock, 0.0..=1.0, "pct");
                            sl(&mut cols[0], "Sub-Bass / LFE Punch", &mut self.params.lfe_punch, 0.0..=1.0, "pct");
                            sl(&mut cols[0], "Directional Upper-Bass (65–160Hz)", &mut self.params.directional_upper_bass, 0.0..=1.0, "pct");
                            sl(&mut cols[0], "Presence / Footsteps", &mut self.params.presence, 0.0..=1.0, "pct");
                            sl(&mut cols[0], "5D Kinetic Orbit Depth", &mut self.params.orbit_depth, 0.0..=1.0, "pct");
                            sl(&mut cols[0], "Master Output Gain", &mut self.params.output_gain_db, -12.0..=6.0, "db");

                            sl(&mut cols[1], "5D Height / Elevation", &mut self.params.height_5d, 0.0..=1.0, "pct");
                            sl(&mut cols[1], "Soundstage Width", &mut self.params.width, 0.5..=2.0, "pct");
                            sl(&mut cols[1], "AI Dialogue Enhancer", &mut self.params.dialogue_boost, 0.0..=1.0, "dlg");
                            sl(&mut cols[1], "3D Room Acoustics", &mut self.params.room_size, 0.0..=1.0, "pct");
                            sl(&mut cols[1], "Personal Head-Size / Pinna Fit", &mut self.params.head_size, 0.82..=1.20, "head");
                            sl(&mut cols[1], "5D Orbit Speed", &mut self.params.orbit_speed, 0.04..=0.50, "hz");
                        });
                    });

                    ui.add_space(8.0);
                    // Card 2D: Live 4-Stem Interactive Neural Mixer (#2 + 2A + 2B)
                    if self.draw_stem_mixer_card(ui, active_audio, false) {
                        dirty = true;
                    }

                    if dirty {
                        self.sync_params_to_dsp();
                    }
                });
            });
        });
    }

    fn draw_spatial_radar(&self, ui: &mut egui::Ui, active: bool, test_label: &str) {
        let size = 200.0f32;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), size), Sense::hover());
        let painter = ui.painter_at(rect);
        let center = rect.center();
        let max_r = size * 0.39;

        let polar = |deg: f32, r: f32| -> Pos2 {
            let rad = (deg - 90.0).to_radians();
            Pos2::new(center.x + r * rad.cos(), center.y + r * rad.sin())
        };

        for f in [0.33f32, 0.66, 1.0] {
            painter.circle_stroke(center, max_r * f, Stroke::new(1.0, Color32::from_rgb(31, 43, 62)));
        }
        painter.line_segment([Pos2::new(center.x - max_r, center.y), Pos2::new(center.x + max_r, center.y)], Stroke::new(1.0, Color32::from_rgb(25, 36, 54)));
        painter.line_segment([Pos2::new(center.x, center.y - max_r), Pos2::new(center.x, center.y + max_r)], Stroke::new(1.0, Color32::from_rgb(25, 36, 54)));

        let enabled = self.params.enabled;
        let radar = if active { self.telemetry.radar } else { [0.0; 8] };

        if enabled && radar[7] > 0.02 {
            painter.circle_stroke(center, max_r * (1.03 + 0.08 * radar[7]), Stroke::new(1.5 + 2.5 * radar[7], VIOLET));
        }

        let spks: [(&str, f32); 7] = [("FL", -30.0), ("FC", 0.0), ("FR", 30.0), ("SR", 90.0), ("BR", 135.0), ("BL", -135.0), ("SL", -90.0)];
        let pts: Vec<Pos2> = spks.iter().enumerate().map(|(i, &(_, ang))| {
            let v = if enabled { radar[i] } else { 0.08 };
            polar(ang, max_r * (0.20 + 0.78 * v))
        }).collect();

        painter.add(egui::Shape::convex_polygon(
            pts.clone(),
            if enabled { Color32::from_rgba_unmultiplied(0, 194, 255, 38) } else { Color32::from_rgba_unmultiplied(51, 65, 85, 35) },
            Stroke::new(if enabled { 2.0 } else { 1.0 }, if enabled { CYAN } else { Color32::from_rgb(51, 65, 85) }),
        ));

        for (i, &(name, ang)) in spks.iter().enumerate() {
            let v = if enabled { radar[i] } else { 0.0 };
            painter.circle_filled(polar(ang, max_r * 0.96), 3.0 + 3.2 * v, if enabled && v > 0.15 { CYAN } else { TEXT_DIM });
            painter.text(polar(ang, max_r * 1.15), Align2::CENTER_CENTER, name, FontId::proportional(9.5), if v > 0.25 { TEXT_PRI } else { TEXT_DIM });
        }

        painter.circle(center, 9.0, Color32::from_rgb(30, 41, 59), Stroke::new(2.0, if enabled { CYAN } else { TEXT_DIM }));
        painter.add(egui::Shape::convex_polygon(
            vec![Pos2::new(center.x - 4.0, center.y - 9.0), Pos2::new(center.x + 4.0, center.y - 9.0), Pos2::new(center.x, center.y - 14.0)],
            if enabled { CYAN } else { TEXT_DIM },
            Stroke::NONE,
        ));

        if enabled && active && self.telemetry.orbit_active {
            let op = polar(self.telemetry.orbit_angle_deg, max_r * (0.55 + 0.35 * self.telemetry.orbit_elev_norm));
            painter.circle(op, 5.5, VIOLET, Stroke::new(1.5, Color32::WHITE));
        }

        let footer = if !test_label.is_empty() { test_label } else if enabled { "5D SPATIAL FIELD ACTIVE" } else { "BYPASS / DIRECT STEREO" };
        let fcol = if !test_label.is_empty() { AMBER } else if enabled { CYAN } else { TEXT_DIM };
        painter.text(Pos2::new(center.x, rect.bottom() - 8.0), Align2::CENTER_CENTER, footer, FontId::proportional(9.5), fcol);
    }

    fn draw_spectrum_24(&mut self, ui: &mut egui::Ui, active: bool) {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 64.0), Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(6), BG_DARK);

        let pad_x = 6.0;
        let pad_bot = 14.0;
        let usable_w = rect.width() - 2.0 * pad_x;
        let usable_h = rect.height() - pad_bot - 6.0;
        let step = usable_w / 24.0;
        let bw = (step - 2.5).max(3.0);

        for i in 0..24 {
            let v = if active { self.telemetry.ai.spectrum_24[i].clamp(0.0, 1.0) } else { 0.0 };
            self.spec_peaks[i] = v.max(self.spec_peaks[i] * 0.90);
            let x0 = rect.left() + pad_x + (i as f32) * step;
            let y_base = rect.bottom() - pad_bot;
            let bh = (usable_h * v).max(2.0);
            let col = if !active {
                Color32::from_rgb(51, 65, 85)
            } else if i < 5 {
                AMBER
            } else if i < 16 {
                CYAN
            } else {
                VIOLET
            };
            painter.rect_filled(Rect::from_min_max(Pos2::new(x0, y_base - bh), Pos2::new(x0 + bw, y_base)), CornerRadius::same(1), col);
            if active && self.spec_peaks[i] > 0.04 {
                let py = y_base - usable_h * self.spec_peaks[i];
                painter.line_segment([Pos2::new(x0, py), Pos2::new(x0 + bw, py)], Stroke::new(1.5, Color32::from_rgb(226, 232, 240)));
            }
        }
        for (lbl, f) in [("60Hz", 0.04), ("300Hz", 0.24), ("1.5k", 0.50), ("5k", 0.74), ("15k", 0.94)] {
            painter.text(Pos2::new(rect.left() + pad_x + usable_w * f, rect.bottom() - 6.0), Align2::CENTER_CENTER, lbl, FontId::proportional(8.5), TEXT_DIM);
        }
    }

    // ------------------------------------------------------------------
    // TAB 2: R50i NC SOUND & ANC
    // ------------------------------------------------------------------
    fn ui_tab_anc(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            card_frame().show(ui, |ui| {
                ui.label(RichText::new("AMBIENT SOUND & NOISE CANCELING (R50i NC HARDWARE)").strong().size(13.0).color(CYAN));
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let bw = (ui.available_width() - 16.0) / 3.0;
                    for (val, lbl) in [("NoiseCanceling", "Noise Canceling"), ("Transparency", "Transparency"), ("Normal", "Normal")] {
                        let sel = self.hw_ambient_mode == val;
                        if ui.add(egui::Button::new(RichText::new(lbl).strong().size(13.0).color(Color32::WHITE)).fill(if sel { BLUE } else { BG_PANEL }).min_size(Vec2::new(bw, 38.0))).clicked() {
                            self.hw_ambient_mode = val.into();
                            self.queue_hw_write("ambientSoundMode", val);
                        }
                    }
                });
                ui.add_space(10.0);

                ui.columns(2, |cols| {
                    egui::Frame::NONE.fill(BG_PANEL).corner_radius(CornerRadius::same(8)).inner_margin(10.0).show(&mut cols[0], |ui| {
                        ui.label(RichText::new("Noise Canceling Mode").strong());
                        ui.horizontal(|ui| {
                            for (val, lbl) in [("Manual", "Manual"), ("Adaptive", "Adaptive"), ("MultiScene", "Multi-Scene")] {
                                if ui.selectable_label(self.hw_anc_mode == val, lbl).clicked() {
                                    self.hw_anc_mode = val.into();
                                    self.queue_hw_write("noiseCancelingMode", val);
                                }
                            }
                        });
                        ui.add_space(8.0);
                        ui.label(RichText::new("Multi-Scene Environment:").size(11.0).color(TEXT_MUT));
                        ui.horizontal(|ui| {
                            for val in ["Transport", "Outdoor", "Indoor"] {
                                if ui.selectable_label(self.hw_multiscene == val, val).clicked() {
                                    self.hw_multiscene = val.into();
                                    self.queue_hw_write("multiSceneNoiseCanceling", val);
                                }
                            }
                        });
                    });

                    egui::Frame::NONE.fill(BG_PANEL).corner_radius(CornerRadius::same(8)).inner_margin(10.0).show(&mut cols[1], |ui| {
                        if ui.add(egui::Slider::new(&mut self.hw_manual_anc, 1..=5).text("Manual ANC Strength")).changed() {
                            let v = self.hw_manual_anc.to_string();
                            self.queue_hw_write("manualNoiseCanceling", &v);
                        }
                        if ui.add(egui::Slider::new(&mut self.hw_adapt_sens, 0..=10).text("Adaptive Sensitivity")).changed() {
                            let v = self.hw_adapt_sens.to_string();
                            self.queue_hw_write("adaptiveNoiseCancelingSensitivityLevel", &v);
                        }
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            if ui.checkbox(&mut self.hw_wind_supp, "Wind Noise Suppression").changed() {
                                let v = if self.hw_wind_supp { "true" } else { "false" };
                                self.queue_hw_write("windNoiseSuppression", v);
                            }
                            let ad = self.hw_snap.get_str("adaptiveNoiseCanceling").unwrap_or_else(|| "--".into());
                            let wd = self.hw_snap.get_str("windNoiseDetected").unwrap_or_else(|| "--".into());
                            ui.label(RichText::new(format!("Adaptive: {ad} | Wind: {wd}")).size(10.5).color(TEXT_MUT));
                        });
                    });
                });
            });

            ui.add_space(10.0);

            card_frame().show(ui, |ui| {
                ui.label(RichText::new("R50i NC HARDWARE FEATURES & LATENCY").strong().size(13.0).color(CYAN));
                ui.add_space(8.0);
                ui.columns(2, |cols| {
                    egui::Frame::NONE.fill(BG_PANEL).corner_radius(CornerRadius::same(8)).inner_margin(10.0).show(&mut cols[0], |ui| {
                        if ui.checkbox(&mut self.hw_surround, RichText::new("On-Bud 3D Surround Sound (R50i NC DSP)").strong()).changed() {
                            let v = if self.hw_surround { "true" } else { "false" };
                            self.queue_hw_write("surroundSound", v);
                        }
                        ui.label(RichText::new("Keep OFF when using PC 5D AI or Native VSS APO so HRTF cues aren't double-processed.").size(10.5).color(TEXT_MUT));
                    });
                    egui::Frame::NONE.fill(BG_PANEL).corner_radius(CornerRadius::same(8)).inner_margin(10.0).show(&mut cols[1], |ui| {
                        if ui.checkbox(&mut self.hw_gaming, RichText::new("Gaming Mode (Low-Latency Bluetooth)").strong()).changed() {
                            let v = if self.hw_gaming { "true" } else { "false" };
                            self.queue_hw_write("gamingMode", v);
                        }
                        ui.label(RichText::new("Recommended ON for games & live PC 5D Surround (Hotkey: Ctrl+Alt+G).").size(10.5).color(TEXT_MUT));
                    });
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut self.hw_touch_tone, "Touch Tone").changed() {
                        let v = if self.hw_touch_tone { "true" } else { "false" };
                        self.queue_hw_write("touchTone", v);
                    }
                    ui.add_space(12.0);
                    if ui.checkbox(&mut self.hw_low_batt, "Low Battery Prompt").changed() {
                        let v = if self.hw_low_batt { "true" } else { "false" };
                        self.queue_hw_write("lowBatteryPrompt", v);
                    }
                    ui.add_space(16.0);
                    ui.label("Auto Power Off:");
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
    // TAB 3: HARDWARE 8-BAND EQUALIZER
    // ------------------------------------------------------------------
    fn ui_tab_eq(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("SOUNDCORE R50i NC — 8-BAND HARDWARE EQUALIZER").strong().size(13.0).color(CYAN));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(RichText::new("Apply Curve to R50i NC").strong().color(Color32::WHITE)).fill(BLUE)).clicked() {
                            let csv = self.hw_eq_db.iter().map(|d| (d * 10.0).round() as i32).map(|x| x.to_string()).collect::<Vec<_>>().join(",");
                            self.queue_hw_write("volumeAdjustments", &csv);
                        }
                    });
                });
                ui.add_space(6.0);

                // GPU Frequency Response Curve
                let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 120.0), Sense::hover());
                let p = ui.painter_at(rect);
                p.rect_filled(rect, CornerRadius::same(8), BG_DARK);
                let pad_x = 34.0;
                let pad_y = 14.0;
                let uw = rect.width() - 2.0 * pad_x;
                let uh = rect.height() - 2.0 * pad_y;
                let db_y = |db: f32| rect.top() + pad_y + uh * (1.0 - ((db + 12.0) / 25.4).clamp(0.0, 1.0));
                for db in [-12.0f32, -6.0, 0.0, 6.0, 12.0] {
                    let y = db_y(db);
                    p.line_segment([Pos2::new(rect.left() + pad_x, y), Pos2::new(rect.right() - pad_x, y)], Stroke::new(if db == 0.0 { 1.4 } else { 1.0 }, if db == 0.0 { Color32::from_rgb(51, 65, 85) } else { Color32::from_rgb(24, 34, 51) }));
                    p.text(Pos2::new(rect.left() + 14.0, y), Align2::CENTER_CENTER, format!("{db:+.0}"), FontId::proportional(9.0), TEXT_DIM);
                }
                let pts: Vec<Pos2> = (0..8).map(|i| Pos2::new(rect.left() + pad_x + uw * (i as f32) / 7.0, db_y(self.hw_eq_db[i]))).collect();
                for w in pts.windows(2) {
                    p.line_segment([w[0], w[1]], Stroke::new(2.5, CYAN));
                }
                for (i, pt) in pts.iter().enumerate() {
                    p.circle(*pt, 4.0, CYAN, Stroke::new(1.0, Color32::WHITE));
                    p.text(Pos2::new(pt.x, rect.bottom() - 7.0), Align2::CENTER_CENTER, EQ_LABELS[i], FontId::proportional(9.0), TEXT_MUT);
                }

                ui.add_space(10.0);
                ui.columns(8, |cols| {
                    for i in 0..8 {
                        cols[i].vertical_centered(|ui| {
                            ui.label(RichText::new(format!("{:+.1} dB", self.hw_eq_db[i])).monospace().size(10.5).color(CYAN));
                            ui.add(egui::Slider::new(&mut self.hw_eq_db[i], -12.0..=13.4).vertical().show_value(false));
                            ui.label(RichText::new(format!("{} Hz", EQ_LABELS[i])).size(10.0).color(TEXT_MUT));
                        });
                    }
                });
            });

            ui.add_space(10.0);

            card_frame().show(ui, |ui| {
                ui.label(RichText::new("5D / SPATIAL HARDWARE EQ PROFILES (1-CLICK APPLY)").strong().size(12.0).color(VIOLET));
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    for (name, tenths) in R50I_SPATIAL_EQ_CURVES {
                        if ui.button(name).clicked() {
                            for i in 0..8 { self.hw_eq_db[i] = tenths[i] as f32 / 10.0; }
                            let csv = tenths.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
                            self.queue_hw_write("volumeAdjustments", &csv);
                        }
                    }
                });
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.label("Official Soundcore Preset:");
                    egui::ComboBox::from_id_salt("cb_off_eq").selected_text(&self.hw_official_eq).show_ui(ui, |ui| {
                        for p in OFFICIAL_EQ_PRESETS {
                            if ui.selectable_label(self.hw_official_eq == p, p).clicked() {
                                self.hw_official_eq = p.into();
                                self.send_hw_batch(vec![("presetEqualizerProfile".into(), p.into())], true);
                            }
                        }
                    });
                    ui.add_space(16.0);
                    ui.label("Save Custom:");
                    ui.add(egui::TextEdit::singleline(&mut self.custom_eq_name).hint_text("My5DSpatial").desired_width(140.0));
                    if ui.add(egui::Button::new("Save").fill(GREEN)).clicked() && !self.custom_eq_name.trim().is_empty() {
                        let nm = format!("+{}", self.custom_eq_name.trim());
                        self.send_hw_batch(vec![("customEqualizerProfile".into(), nm)], true);
                    }
                });
            });
        });
    }

    // ------------------------------------------------------------------
    // TAB 4: CONTROLS, TRAY, HOTKEYS & DEVICE MANAGER
    // ------------------------------------------------------------------
    fn ui_tab_controls(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            // System Tray, Global Hotkeys & Auto-Start (#3)
            card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("SYSTEM TRAY, GLOBAL HOTKEYS & STARTUP").strong().size(12.0).color(VIOLET));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(RichText::new("Quit Completely").strong().color(Color32::from_rgb(252, 165, 165))).fill(Color32::from_rgb(59, 29, 36))).clicked() {
                            self.engine.stop_all();
                            self.tray.stop();
                            self.want_quit = true;
                        }
                    });
                });
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.min_to_tray, "Minimize to System Tray on Close (X)");
                    ui.add_space(12.0);
                    if ui.checkbox(&mut self.autostart, "Start Minimized with Windows").changed() {
                        if set_autostart(self.autostart) {
                            self.footer_msg = format!("Auto-Start with Windows: {}", if self.autostart { "ENABLED" } else { "DISABLED" });
                        }
                    }
                    ui.add_space(12.0);
                    ui.checkbox(&mut self.auto_pause_bt, "Auto-Pause/Resume on R50i NC Disconnect");
                });
                ui.add_space(4.0);
                ui.label(RichText::new("Global Hotkeys:  Ctrl+Alt+5 = 5D/VSS  |  Ctrl+Alt+V = Video Sync  |  Ctrl+Alt+A = Cycle ANC  |  Ctrl+Alt+G = Gaming  |  Ctrl+Alt+L = Lock AI").monospace().size(10.5).color(CYAN));
            });

            ui.add_space(10.0);

            // Touch Controls
            card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("TOUCH BUTTON CONTROLS (R50i NC)").strong().size(12.0).color(CYAN));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Reset Buttons to Default").clicked() {
                            self.send_hw_batch(vec![("resetButtonsToDefault".into(), String::new())], true);
                        }
                    });
                });
                ui.add_space(6.0);
                egui::Grid::new("btn_ctrl_grid").num_columns(4).spacing([12.0, 6.0]).show(ui, |ui| {
                    for row in 0..4 {
                        for side in 0..2 {
                            let idx = row * 2 + side;
                            let (sid, lbl) = BUTTON_GESTURES[idx];
                            ui.label(lbl);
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
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Ambient Cycle:").strong().color(TEXT_MUT));
                    if ui.checkbox(&mut self.hw_cyc_nc, "Noise Canceling").changed() { let v = self.hw_cyc_nc.to_string(); self.queue_hw_write("noiseCancelingModeInCycle", &v); }
                    if ui.checkbox(&mut self.hw_cyc_tr, "Transparency").changed() { let v = self.hw_cyc_tr.to_string(); self.queue_hw_write("transparencyModeInCycle", &v); }
                    if ui.checkbox(&mut self.hw_cyc_no, "Normal").changed() { let v = self.hw_cyc_no.to_string(); self.queue_hw_write("normalModeInCycle", &v); }
                });
            });

            ui.add_space(10.0);

            // Multipoint & Device Manager
            card_frame().show(ui, |ui| {
                ui.label(RichText::new("MULTIPOINT, TELEMETRY & OPENSCQ30 DEVICES").strong().size(12.0).color(CYAN));
                ui.add_space(4.0);
                if ui.checkbox(&mut self.hw_dual_conn, "Dual Connections (Multipoint Bluetooth)").changed() {
                    let v = self.hw_dual_conn.to_string();
                    self.queue_hw_write("dualConnections", &v);
                }
                let ser = self.hw_snap.get_str("serialNumber").unwrap_or_else(|| "--".into());
                let fwl = self.hw_snap.get_str("firmwareVersionLeft").unwrap_or_else(|| "--".into());
                let fwr = self.hw_snap.get_str("firmwareVersionRight").unwrap_or_else(|| "--".into());
                let tws = self.hw_snap.get_str("twsStatus").unwrap_or_else(|| "--".into());
                let host = self.hw_snap.get_str("hostDevice").unwrap_or_else(|| "--".into());
                ui.label(RichText::new(format!("Serial: {ser}   |   Firmware L/R: {fwl} / {fwr}   |   TWS: {tws}   |   Host: {host}")).monospace().size(10.5).color(TEXT_MUT));

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label("Active Device:");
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
                    if ui.button("🔍 Scan Windows Bluetooth").clicked() {
                        self.spawn_bg(|| BgResult::BtScan(OpenScq30Bridge::scan_windows_bluetooth()));
                    }
                    if ui.button("Add R50i NC Demo").clicked() {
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
                    if ui.add(egui::Button::new("+ Pair Device").fill(BLUE)).clicked() && !self.pair_mac.trim().is_empty() {
                        if let Some(br) = self.bridge.clone() {
                            let _ = br.add_paired_device(self.pair_mac.trim(), self.pair_model.trim(), false);
                            self.spawn_hw_init();
                        }
                    }
                });
                for d in &self.scanned_bt {
                    ui.label(RichText::new(format!("• {}  |  MAC: {}  |  Status: {}  {}", d.name, d.mac, d.status, d.suggested_model)).monospace().size(10.0).color(TEXT_MUT));
                }
            });
        });
    }

    // ------------------------------------------------------------------
    // TAB 5: VSS NATIVE APO + 8-CHANNEL 7.1 PEAK VERIFICATION (#5)
    // ------------------------------------------------------------------
    fn ui_tab_vss_apo(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("VSS NATIVE APO STACK DIAGNOSTICS (nnyj/virtual-surround-sound)").strong().size(12.0).color(CYAN));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("↻ Re-Check Stack").clicked() {
                            self.vss_status = inspect_vss_stack("R50i");
                        }
                    });
                });
                ui.add_space(6.0);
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
                    badge(s.eapo_installed, "INSTALLED", "Not Installed"),
                    badge(s.hesuvi_installed, "INSTALLED", "Not Installed"),
                    badge(s.vss_apo_registered, if s.vss_dll_path.is_empty() { "Registered" } else { &s.vss_dll_path }, "Not Registered"),
                    badge(s.local_vss_downloaded, &s.local_vss_dir, "Not Downloaded"),
                    badge(s.bt_sync_fix_active, "ACTIVE (Native 7.1 APO on R50i NC!)", "Inactive"),
                );
                ui.label(RichText::new(diag).monospace().size(11.0).color(TEXT_PRI));
            });

            ui.add_space(10.0);

            // Native 8-Channel 7.1 Peak Check
            card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("NATIVE 7.1 APO CHANNEL VERIFICATION (R50i NC)").strong().size(12.0).color(GREEN));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let lbl = if self.ch_check_running { "Testing 8 Channels..." } else { "🧪 Run 8-Channel 7.1 Check" };
                        if ui.add_enabled(!self.ch_check_running, egui::Button::new(RichText::new(lbl).strong().color(Color32::WHITE)).fill(GREEN)).clicked() {
                            self.ch_check_running = true;
                            self.ch_check_report = "Sweeping FL -> FR -> FC -> LFE -> BL -> BR -> SL -> SR on Soundcore R50i NC...".into();
                            self.spawn_bg(|| BgResult::ChannelCheck(run_native_71_channel_check("R50i")));
                        }
                    });
                });
                ui.add_space(6.0);
                ui.label(RichText::new(&self.ch_check_report).monospace().size(10.5).color(if self.ch_check_ok { GREEN } else { RED }));
            });

            ui.add_space(10.0);

            card_frame().show(ui, |ui| {
                ui.label(RichText::new("SETUP & BLUETOOTH SYNC FIX CONTROLS").strong().size(12.0).color(VIOLET));
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    for (lbl, url) in [("VB-Cable", VBCABLE_URL), ("Equalizer APO", EAPO_URL), ("HeSuVi", HESUVI_URL), ("nnyj/virtual-surround-sound GitHub", VSS_REPO_URL)] {
                        if ui.button(lbl).clicked() { open_url(url); }
                    }
                });
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    if ui.add(egui::Button::new("⬇ Download vss_apo.dll v0.5").fill(BLUE)).clicked() {
                        self.vss_action_msg = "Downloading official v0.5 release...".into();
                        self.spawn_bg(|| BgResult::VssAction(download_vss_release()));
                    }
                    if ui.button("🛡 Install VSS APO (Admin)").clicked() {
                        self.spawn_bg(|| BgResult::VssAction(run_elevated_vss_script(r"apo\install.ps1", "")));
                    }
                    let guid = self.vss_status.headset_guid.clone();
                    if ui.add(egui::Button::new("🎧 Enable BT Sync Fix (Admin)").fill(GREEN)).clicked() && !guid.is_empty() {
                        let g = guid.clone();
                        self.spawn_bg(move || BgResult::VssAction(run_elevated_vss_script(r"apo\install.ps1", &format!("-endpoint '{g}'"))));
                    }
                    if ui.add(egui::Button::new("Disable BT Sync Fix").fill(Color32::from_rgb(59, 29, 36))).clicked() && !guid.is_empty() {
                        let g = guid.clone();
                        self.spawn_bg(move || BgResult::VssAction(run_elevated_vss_script(r"apo\install.ps1", &format!("-endpoint '{g}' -remove"))));
                    }
                });
                if !self.vss_action_msg.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new(&self.vss_action_msg).size(11.0).color(if self.vss_action_ok { GREEN } else { RED }));
                }
            });
        });
    }

    // ------------------------------------------------------------------
    // TAB 2: FULL GPU + AI CINEMA STUDIO (7.1.2 HeSuVi + ARCANE + GPU FLOW)
    // ------------------------------------------------------------------
    fn ui_tab_video_sync(&mut self, ui: &mut egui::Ui) {
        let gpu_list = self.gpu_adapters.clone();

        egui::ScrollArea::vertical().show(ui, |ui| {
            // 1. HERO ACTIVATION, UNIVERSAL GPU TOGGLE BAR & AUDIO AI ENGINE CARD
            card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(RichText::new("🎬 FULL GPU + AI CINEMA STUDIO • 7.1.2 HeSuVi (107 ms) + ARCANE AI").strong().size(13.0).color(GREEN));
                        ui.label(
                            RichText::new("Zero-jitter MMCSS Pro Audio + Full 107 ms Non-Uniform 7.1.2 HRIR + Causal 4-Stem Arcane AI + Universal DXGI/D3D11 GPU Vision & 3D Optical Flow.")
                                .size(11.0)
                                .color(TEXT_MUT),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let on = self.video_params.enabled;
                        let lbl = if on { "■ STOP VIDEO SYNC" } else { "▶ START VIDEO SYNC" };
                        let fill = if on { RED } else { GREEN };
                        if ui.add(egui::Button::new(RichText::new(lbl).strong().color(Color32::WHITE)).fill(fill).min_size(Vec2::new(160.0, 36.0))).clicked() {
                            self.toggle_video_mode();
                        }
                        if ui.add(egui::Button::new("🔔 Test Tray Popup").min_size(Vec2::new(124.0, 36.0))).clicked() {
                            let (app, tit) = self.detected_video.as_ref()
                                .map(|d| (d.app_label.clone(), d.media_title.clone()))
                                .unwrap_or_else(|| ("Chrome (YouTube)".into(), "Preview — Interstellar Docking Scene 4K".into()));
                            self.tray.show_video_prompt(&app, &tit);
                            self.footer_msg = "Displayed Windows Tray-Corner Video Mode popup (bottom-right).".into();
                        }
                    });
                });

                ui.add_space(8.0);
                // UNIVERSAL MULTI-VENDOR HARDWARE GPU BAR + LIVE "CHECK MY GPU" DIAGNOSTIC
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("🖥 GPU Vision AI:").strong().size(11.0).color(CYAN));

                            let mut choices: Vec<(GpuAccelMode, String, Color32, bool)> = vec![
                                (GpuAccelMode::Off, "Off (Zero-GPU CPU • 0 MB VRAM)".into(), AMBER, true),
                            ];
                            let any_compute = gpu_list.iter().any(|g| g.supports_compute);
                            if any_compute {
                                choices.push((GpuAccelMode::Auto, "✨ Auto (Best GPU)".into(), GREEN, true));
                            }
                            for g in &gpu_list {
                                let icon = if g.is_discrete { "🚀" } else { "⚡" };
                                let col = if g.is_discrete { VIOLET } else { CYAN };
                                let vram_tag = if g.vram_mb >= 256 {
                                    format!(" ({} MB • {})", g.vram_mb, g.feature_level)
                                } else {
                                    format!(" ({})", g.feature_level)
                                };
                                choices.push((
                                    GpuAccelMode::Adapter(g.index),
                                    format!("{icon} {}{vram_tag}", g.name),
                                    col,
                                    g.supports_compute,
                                ));
                            }

                            let mut gpu_changed = false;
                            let mut chosen_label = String::new();
                            for (mode, lbl, col, enabled) in choices {
                                let sel = self.video_params.gpu_mode == mode;
                                let btn = egui::Button::new(
                                    RichText::new(&lbl)
                                        .size(10.6)
                                        .strong()
                                        .color(if !enabled { TEXT_DIM } else if sel { BG_DARK } else { TEXT_PRI }),
                                )
                                .fill(if sel { col } else { BG_CARD })
                                .stroke(Stroke::new(1.0_f32, if sel { col } else { BORDER }))
                                .min_size(Vec2::new(0.0, 24.0));
                                if ui.add_enabled(enabled, btn).clicked() && !sel {
                                    self.video_params.gpu_mode = mode;
                                    chosen_label = lbl;
                                    gpu_changed = true;
                                }
                            }
                            if gpu_list.is_empty() {
                                ui.label(RichText::new("(No D3D11 hardware GPU detected — Zero-GPU CPU active)").size(10.3).color(AMBER));
                            }

                            let chk_lbl = if self.gpu_check_running { "⏳ Checking GPU..." } else { "🧪 Check My GPU" };
                            if ui
                                .add_enabled(
                                    !self.gpu_check_running,
                                    egui::Button::new(RichText::new(chk_lbl).size(10.6).strong().color(TEXT_PRI))
                                        .fill(BLUE)
                                        .min_size(Vec2::new(0.0, 24.0)),
                                )
                                .clicked()
                            {
                                self.gpu_check_running = true;
                                self.footer_msg = "Running D3D11 Compute Shader 5.0 + 8-Scene Cinema Vision GPU verification on this PC...".into();
                                self.spawn_bg(|| BgResult::GpuDiagnostic(run_full_gpu_diagnostic()));
                            }

                            if gpu_changed {
                                if let Some(an) = &self.video_analyzer {
                                    an.set_gpu_mode(self.video_params.gpu_mode);
                                }
                                self.sync_params_to_dsp();
                                self.footer_msg = format!(
                                    "Video Vision GPU hot-switched → {chosen_label} (zero audio interruption)."
                                );
                            }
                        });

                        if let Some(rep) = &self.gpu_check_report {
                            ui.add_space(5.0);
                            ui.label(
                                RichText::new(&rep.summary_line)
                                    .strong()
                                    .size(10.8)
                                    .color(if rep.has_working_gpu { GREEN } else { AMBER }),
                            );
                            ui.label(
                                RichText::new(&rep.details)
                                    .monospace()
                                    .size(9.8)
                                    .color(TEXT_MUT),
                            );
                        }
                    });

                ui.add_space(7.0);
                // HeSuVi Profile + Video Audio AI Engine Switcher + Checkboxes
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("HeSuVi 7.1.2 HRIR:").strong().size(11.0).color(CYAN));
                    let mut h_changed = false;
                    egui::ComboBox::from_id_salt("cb_video_hesuvi")
                        .selected_text(&self.video_params.hesuvi_profile)
                        .width(145.0)
                        .show_ui(ui, |ui| {
                            for name in &self.installed_hesuvi {
                                if ui.selectable_label(&self.video_params.hesuvi_profile == name, name).clicked() {
                                    self.video_params.hesuvi_profile = name.clone();
                                    h_changed = true;
                                }
                            }
                        });
                    if h_changed {
                        self.sync_params_to_dsp();
                        self.footer_msg = format!("Video Cinema HeSuVi HRIR → {}", self.video_params.hesuvi_profile);
                    }

                    ui.add_space(10.0);
                    ui.label(RichText::new("Audio AI:").strong().size(11.0).color(VIOLET));
                    let mut eng_ch = false;
                    for (eng, short_lbl) in [
                        (VideoAiEngine::StemgenRt, "🏆 StemgenRT FP16 (4-Stem • 6ms)"),
                        (VideoAiEngine::ArcaneBandSplit, "⚡ Arcane (Eco)"),
                        (VideoAiEngine::StemMaskNet, "🎛 StemMaskNet"),
                        (VideoAiEngine::FastMatrix, "Fast Matrix"),
                    ] {
                        let sel = self.video_params.video_ai_engine == eng;
                        if ui.add(
                            egui::Button::new(RichText::new(short_lbl).size(10.5).strong().color(if sel { BG_DARK } else { TEXT_PRI }))
                                .fill(if sel { GREEN } else { BG_PANEL })
                                .min_size(Vec2::new(0.0, 22.0)),
                        ).clicked() && !sel {
                            self.video_params.video_ai_engine = eng;
                            eng_ch = true;
                        }
                    }
                    if eng_ch {
                        self.sync_params_to_dsp();
                        self.footer_msg = format!("Video Audio AI Engine → {}", self.video_params.video_ai_engine.label());
                    }

                    ui.add_space(10.0);
                    if ui.checkbox(&mut self.video_params.auto_detect_popup, "Auto-detect Chrome & VLC").changed() {
                        self.sync_params_to_dsp();
                    }
                    if ui.checkbox(&mut self.video_params.auto_gaming_mode, "Auto R50i Gaming Mode").changed() {
                        self.sync_params_to_dsp();
                    }
                });

                ui.add_space(5.0);
                let det_text = if let Some(d) = &self.detected_video {
                    format!(
                        "Detected Playing Video:  {}  —  \"{}\"{}",
                        d.app_label,
                        d.media_title,
                        if d.is_fullscreen { "  [FULLSCREEN]" } else { "" }
                    )
                } else {
                    "Watcher Active:  Play YouTube / Netflix / Twitch in Chrome or open a video in VLC / mpv / MPC-HC to trigger the tray prompt.".into()
                };
                ui.label(RichText::new(det_text).monospace().size(10.2).color(if self.detected_video.is_some() { CYAN } else { TEXT_DIM }));
            });

            ui.add_space(10.0);

            // 2. TWO-COLUMN LIVE GPU VISION + 4-STEM TELEMETRY  |  VIDEOSPACENET + CINEMA FULLNESS SLIDERS
            ui.columns(2, |cols| {
                // LEFT COLUMN: Live GPU/CPU Vision Monitor + 3D Optical Flow + Live 4-Stem Cinema Telemetry
                card_frame().show(&mut cols[0], |ui| {
                    let env_idx = self.video_params.override_env.unwrap_or(self.visual_snap.dominant_env).min(6);
                    ui.horizontal(|ui| {
                        let title = if self.visual_snap.using_gpu {
                            "LIVE GPU VISION & 3D FLOW"
                        } else {
                            "LIVE CINEMA VISION (ZERO-GPU)"
                        };
                        ui.label(RichText::new(title).strong().size(12.0).color(if self.visual_snap.using_gpu { GREEN } else { CYAN }));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let badge = if self.video_params.enabled {
                                format!(
                                    "{} {}  ({:.2} ms @ {:.0} FPS)",
                                    ENV_ICONS[env_idx], ENV_NAMES[env_idx], self.visual_snap.capture_ms, self.visual_snap.vision_fps
                                )
                            } else {
                                "Standby (0% CPU • 0 MB VRAM)".into()
                            };
                            ui.label(RichText::new(badge).strong().size(10.5).color(if self.video_params.enabled { GREEN } else { TEXT_DIM }));
                        });
                    });
                    ui.label(
                        RichText::new(format!("Active Vision Backend: {}", self.visual_snap.active_backend))
                            .monospace()
                            .size(10.0)
                            .color(if self.visual_snap.using_gpu { VIOLET } else { TEXT_MUT }),
                    );
                    ui.add_space(4.0);

                    // Live 32x18 downsampled video viewport preview
                    let avail_w = ui.available_width().max(260.0);
                    let prev_h = (avail_w * (PREV_H as f32 / PREV_W as f32)).clamp(112.0, 185.0);
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, prev_h), Sense::hover());
                    let p = ui.painter_at(rect);
                    p.rect_filled(rect, 6.0, Color32::from_rgb(8, 11, 18));

                    if self.video_params.enabled && self.visual_snap.preview_rgb.len() == PREV_W * PREV_H {
                        let cw = rect.width() / PREV_W as f32;
                        let ch = rect.height() / PREV_H as f32;
                        for y in 0..PREV_H {
                            for x in 0..PREV_W {
                                let rgb = self.visual_snap.preview_rgb[y * PREV_W + x];
                                let r = Rect::from_min_size(
                                    Pos2::new(rect.left() + x as f32 * cw, rect.top() + y as f32 * ch),
                                    Vec2::new(cw + 0.6, ch + 0.6),
                                );
                                p.rect_filled(r, 0.0, Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
                            }
                        }
                        if self.visual_snap.drm_fallback {
                            p.text(rect.center(), Align2::CENTER_CENTER, "DRM Overlay — Clean Cinema Studio Active", FontId::proportional(11.5), AMBER);
                        }
                    } else {
                        p.text(
                            rect.center(),
                            Align2::CENTER_CENTER,
                            "Start Video Sync to activate Full 107 ms HeSuVi 7.1.2 +\nArcane 4-Stem AI + Toggleable GPU 3D Optical Flow",
                            FontId::proportional(11.0),
                            TEXT_DIM,
                        );
                    }
                    p.rect_stroke(rect, 6.0, Stroke::new(1.0_f32, if self.video_params.enabled { GREEN } else { BORDER }), egui::StrokeKind::Inside);

                    ui.add_space(6.0);
                    // 3D Optical Flow Metrics Strip
                    let vs = &self.visual_snap;
                    let avg_c = Color32::from_rgb(vs.avg_rgb[0], vs.avg_rgb[1], vs.avg_rgb[2]);
                    ui.horizontal(|ui| {
                        let (sw_r, _) = ui.allocate_exact_size(Vec2::new(15.0, 15.0), Sense::hover());
                        ui.painter().rect_filled(sw_r, 3.0, avg_c);
                        ui.label(
                            RichText::new(format!(
                                "Pan {:+.2}  |  3D Depth {:+.2}  |  Overhead {:.0}%  |  Motion {:.0}%",
                                vs.predicted_pan,
                                vs.flow_depth,
                                vs.flow_top_elev * 100.0,
                                vs.motion_mag * 100.0,
                            ))
                            .monospace()
                            .size(9.8)
                            .color(TEXT_PRI),
                        );
                    });

                    // Live Neural 4-Stem Cinema Separation Energy Bars
                    ui.add_space(6.0);
                    ui.label(RichText::new("LIVE 4-STEM CINEMA ROUTING (ARCANE / STEMMASKNET)").strong().size(10.5).color(VIOLET));
                    let stems = self.telemetry.video_stems;
                    for (lbl, val, col) in [
                        ("Vocal → FC", stems[0], GREEN),
                        ("Sub-LFE → Bass", stems[1], AMBER),
                        ("SFX / FG → 3D Pan", stems[2], CYAN),
                        ("Ambient → 360°/Height", stems[3], VIOLET),
                    ] {
                        ui.horizontal(|ui| {
                            ui.add_sized([132.0, 13.0], egui::Label::new(RichText::new(lbl).size(9.8).color(TEXT_MUT)));
                            let bw = (ui.available_width() - 38.0).max(50.0);
                            let (br, _) = ui.allocate_exact_size(Vec2::new(bw, 9.0), Sense::hover());
                            let bp = ui.painter_at(br);
                            bp.rect_filled(br, 3.0, BG_DARK);
                            bp.rect_filled(Rect::from_min_size(br.min, Vec2::new((br.width() * val.clamp(0.0, 1.0)).max(2.0), br.height())), 3.0, col);
                            ui.label(RichText::new(format!("{:.0}%", val * 100.0)).monospace().size(9.5).color(TEXT_MUT));
                        });
                    }

                    ui.add_space(5.0);
                    let taps = self.telemetry.video_hrir_taps;
                    let taps_ms = taps as f32 / 48.0;
                    ui.label(
                        RichText::new(format!(
                            "Full HeSuVi: {} taps ({:.1} ms)  |  Room Body {:.0}%  |  Dialogue Duck -{:.0}%",
                            if taps > 0 { taps } else { 5120 },
                            if taps > 0 { taps_ms } else { 106.7 },
                            self.telemetry.video_room_tail * 100.0,
                            self.telemetry.video_dlg_duck * 100.0,
                        ))
                        .monospace()
                        .size(9.6)
                        .color(CYAN),
                    );

                    let g = vs.surround_gains;
                    ui.label(
                        RichText::new(format!(
                            "7.1 Map: FL {:.0}% FR {:.0}% FC {:.0}% SL {:.0}% SR {:.0}% BL {:.0}% BR {:.0}% LFE {:.0}%",
                            g[0]*100.0, g[1]*100.0, g[2]*100.0, g[3]*100.0, g[4]*100.0, g[5]*100.0, g[6]*100.0, g[7]*100.0
                        ))
                        .monospace()
                        .size(9.4)
                        .color(TEXT_MUT),
                    );

                    ui.add_space(4.0);
                    egui::Frame::NONE
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0_f32, BORDER))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(egui::Margin::same(7))
                        .show(ui, |ui| {
                            ui.label(RichText::new("ZERO-JITTER HYBRID ARCHITECTURE").strong().size(10.0).color(AMBER));
                            ui.label(
                                RichText::new("• Audio stays lock-free on MMCSS Pro Audio CPU (staggered 107 ms NUPOLS + ±1-sample drift governor = 0 jitter).\n\
                                               • GPU runs async DXGI + D3D11 Optical Flow + VideoSpaceNet and releases 100% VRAM the instant you toggle Off.")
                                    .size(9.6)
                                    .color(TEXT_MUT),
                            );
                        });
                });

                // RIGHT COLUMN: VideoSpaceNet Acoustic Router + Cinema Fullness Tuning Sliders
                card_frame().show(&mut cols[1], |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("VIDEOSPACENET ACOUSTIC ROUTER").strong().size(12.0).color(VIOLET));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let is_auto = self.video_params.override_env.is_none();
                            if ui.add(
                                egui::Button::new(RichText::new(if is_auto { "✓ Auto Neural AI" } else { "Return to Auto AI" }).size(10.5).color(if is_auto { BG_DARK } else { TEXT_PRI }))
                                    .fill(if is_auto { CYAN } else { BG_PANEL }),
                            ).clicked() {
                                self.video_params.override_env = None;
                                self.sync_params_to_dsp();
                            }
                        });
                    });
                    ui.add_space(5.0);

                    let mut v_changed = false;
                    for i in 0..7 {
                        let locked = self.video_params.override_env == Some(i);
                        let prob = if locked { 1.0 } else if self.video_params.override_env.is_some() { 0.0 } else { self.visual_snap.env_weights[i] };
                        ui.horizontal(|ui| {
                            let btn_lbl = format!("{} {}", ENV_ICONS[i], ENV_NAMES[i]);
                            if ui.add(
                                egui::Button::new(RichText::new(btn_lbl).size(10.2).color(if locked { BG_DARK } else { TEXT_PRI }))
                                    .fill(if locked { GREEN } else { BG_PANEL })
                                    .min_size(Vec2::new(142.0, 20.0)),
                            ).clicked() {
                                self.video_params.override_env = if locked { None } else { Some(i) };
                                v_changed = true;
                            }

                            let bw = (ui.available_width() - 40.0).max(56.0);
                            let (bar_r, _) = ui.allocate_exact_size(Vec2::new(bw, 10.5), Sense::hover());
                            let bp = ui.painter_at(bar_r);
                            bp.rect_filled(bar_r, 4.0, BG_DARK);
                            let fill_w = (bar_r.width() * prob.clamp(0.0, 1.0)).max(2.0);
                            let fill_r = Rect::from_min_size(bar_r.min, Vec2::new(fill_w, bar_r.height()));
                            let bar_col = if locked { GREEN } else if prob > 0.35 { CYAN } else { VIOLET };
                            bp.rect_filled(fill_r, 4.0, bar_col);

                            ui.label(RichText::new(format!("{:.0}%", prob * 100.0)).monospace().size(9.8).color(TEXT_MUT));
                        });
                        ui.add_space(1.5);
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(5.0);
                    ui.label(RichText::new("7.1.2 CINEMA RICHNESS & IMMERSION TUNING").strong().size(11.0).color(CYAN));
                    ui.add_space(3.0);

                    let add_slider = |ui: &mut egui::Ui, lbl: &str, val: &mut f32| -> bool {
                        let mut ch = false;
                        ui.horizontal(|ui| {
                            ui.add_sized([186.0, 16.0], egui::Label::new(RichText::new(lbl).size(10.5).color(TEXT_PRI)));
                            if ui.add(egui::Slider::new(val, 0.0..=1.0).show_value(false)).changed() {
                                ch = true;
                            }
                            ui.label(RichText::new(format!("{:.0}%", *val * 100.0)).monospace().size(10.0).color(CYAN));
                        });
                        ch
                    };

                    if add_slider(ui, "HeSuVi 7.1.2 Surround Spread", &mut self.video_params.surround_strength) { v_changed = true; }
                    if add_slider(ui, "Full Atmos Room Body (107 ms)", &mut self.video_params.room_body_tail) { v_changed = true; }
                    if add_slider(ui, "Velvet Cinema Hall (Dlg-Ducked)", &mut self.video_params.hall_fdn_fill) { v_changed = true; }
                    if add_slider(ui, "Overhead Height Dome (.2 Atmos)", &mut self.video_params.height_dome) { v_changed = true; }
                    if add_slider(ui, "Sub-Harmonic Cinema Bass", &mut self.video_params.sub_harmonic_bass) { v_changed = true; }
                    if add_slider(ui, "Directional Upper-Bass (65–160Hz)", &mut self.params.directional_upper_bass) { v_changed = true; }
                    if add_slider(ui, "Dialogue Center Anchor (FC)", &mut self.video_params.dialogue_focus) { v_changed = true; }
                    if add_slider(ui, "3D Visual Motion & Depth Pan", &mut self.video_params.motion_pan) { v_changed = true; }
                    if add_slider(ui, "Micro-Detail Surround Lift", &mut self.video_params.micro_detail_lift) { v_changed = true; }
                    if add_slider(ui, "Env Ambience (0%=Pure Cinema)", &mut self.video_params.env_mix) { v_changed = true; }
                    if add_slider(ui, "Flash / Explosion Sub-Impact", &mut self.video_params.flash_impact) { v_changed = true; }

                    if v_changed {
                        self.sync_params_to_dsp();
                    }
                });
            });

            ui.add_space(10.0);
            // Live 4-Stem Interactive Neural Mixer (#2 + 2A + 2B) — synced live with Video Cinema Mode!
            if self.draw_stem_mixer_card(ui, self.engine.is_active(), true) {
                self.sync_params_to_dsp();
            }
        });
    }

    // ------------------------------------------------------------------
    // #2 + 2A + 2B: LIVE 4-STEM INTERACTIVE NEURAL MIXER CARD
    // ------------------------------------------------------------------
    fn draw_stem_mixer_card(&mut self, ui: &mut egui::Ui, active_audio: bool, video_context: bool) -> bool {
        let mut dirty = false;
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("🎛 LIVE 4-STEM NEURAL MIXER • SOLO/MUTE + 3D STAGE + NIGHT MODE")
                        .strong()
                        .size(11.5)
                        .color(VIOLET),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let lift_tag = if self.params.stem_mixer.cinema_night_mode && active_audio && self.telemetry.night_lift_db > 0.1 {
                        format!("🌙 Night Mode (+{:.1} dB)", self.telemetry.night_lift_db)
                    } else {
                        "🌙 Cinema Night Mode".into()
                    };
                    if ui.checkbox(&mut self.params.stem_mixer.cinema_night_mode, RichText::new(lift_tag).strong().color(AMBER)).changed() {
                        dirty = true;
                    }
                });
            });

            ui.add_space(5.0);
            // 1-Click Quick Mixer Modes
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Quick Modes:").size(10.5).color(TEXT_MUT));
                for (idx, lbl) in [
                    (0, "⚖ Balanced"),
                    (1, "🎙 Voice Boost / Night"),
                    (2, "🎤 Live Karaoke"),
                    (3, "💥 Bass & SFX Cinema"),
                    (4, "🌌 Pure Atmosphere"),
                ] {
                    if ui.add(egui::Button::new(RichText::new(lbl).size(10.2)).fill(BG_PANEL).min_size(Vec2::new(0.0, 22.0))).clicked() {
                        self.params.stem_mixer.apply_quick_preset(idx);
                        dirty = true;
                        self.footer_msg = format!("Stem Mixer Mode → {lbl}");
                    }
                }
            });

            ui.add_space(6.0);
            let live_stems = if video_context {
                self.telemetry.video_stems
            } else {
                let ai = &self.telemetry.ai;
                [ai.stem_vocal, ai.stem_lfe, ai.stem_foreground, ai.stem_ambient]
            };
            let eff = self.params.stem_mixer.effective_gains();
            let labels = [
                ("🎤 Vocal / Dialogue", GREEN),
                ("🔊 Bass / Sub-LFE", AMBER),
                ("🥁 Drums / SFX", CYAN),
                ("🌌 Music / Other", VIOLET),
            ];
            for i in 0..4 {
                let (name, col) = labels[i];
                let muted = self.params.stem_mixer.mute[i];
                let solo = self.params.stem_mixer.solo[i];
                let is_cut = eff[i] <= 0.001;
                ui.horizontal(|ui| {
                    // Solo (S) & Mute (M) buttons
                    if ui.add(
                        egui::Button::new(RichText::new("S").strong().size(10.0).color(if solo { BG_DARK } else { TEXT_PRI }))
                            .fill(if solo { AMBER } else { BG_PANEL })
                            .min_size(Vec2::new(22.0, 20.0)),
                    ).clicked() {
                        self.params.stem_mixer.solo[i] = !self.params.stem_mixer.solo[i];
                        dirty = true;
                    }
                    if ui.add(
                        egui::Button::new(RichText::new("M").strong().size(10.0).color(if muted { Color32::WHITE } else { TEXT_PRI }))
                            .fill(if muted { RED } else { BG_PANEL })
                            .min_size(Vec2::new(22.0, 20.0)),
                    ).clicked() {
                        self.params.stem_mixer.mute[i] = !self.params.stem_mixer.mute[i];
                        dirty = true;
                    }

                    ui.add_sized(
                        [116.0, 18.0],
                        egui::Label::new(RichText::new(name).size(10.6).color(if is_cut { TEXT_DIM } else { col })),
                    );

                    // Live 0% .. 200% Stem Fader
                    if ui.add(egui::Slider::new(&mut self.params.stem_mixer.gains[i], 0.0..=2.0).show_value(false)).changed() {
                        dirty = true;
                    }
                    let pct_txt = if is_cut {
                        "MUTE".into()
                    } else {
                        format!("{:.0}%", self.params.stem_mixer.gains[i] * 100.0)
                    };
                    ui.add_sized([42.0, 16.0], egui::Label::new(RichText::new(pct_txt).monospace().size(10.0).color(if is_cut { RED } else { TEXT_PRI })));

                    // Live Stem Activity Mini-Bar
                    let bar_w = ui.available_width().max(36.0);
                    let (br, _) = ui.allocate_exact_size(Vec2::new(bar_w, 8.0), Sense::hover());
                    let bp = ui.painter_at(br);
                    bp.rect_filled(br, 3.0, BG_DARK);
                    let lvl = if active_audio && !is_cut { (live_stems[i] * 1.4).clamp(0.0, 1.0) } else { 0.0 };
                    bp.rect_filled(Rect::from_min_size(br.min, Vec2::new((br.width() * lvl).max(2.0), br.height())), 3.0, if is_cut { TEXT_DIM } else { col });
                });
            }

            ui.add_space(6.0);
            ui.columns(3, |cols| {
                cols[0].horizontal(|ui| {
                    ui.label(RichText::new("Vocal Distance:").size(10.2).color(TEXT_MUT));
                    if ui.add(egui::Slider::new(&mut self.params.stem_mixer.vocal_intimacy, 0.0..=1.0).show_value(false)).changed() {
                        dirty = true;
                    }
                    ui.label(RichText::new(format!("{:.0}%", self.params.stem_mixer.vocal_intimacy * 100.0)).monospace().size(9.8).color(GREEN));
                });
                cols[1].horizontal(|ui| {
                    ui.label(RichText::new("Ambient 3D Width:").size(10.2).color(TEXT_MUT));
                    if ui.add(egui::Slider::new(&mut self.params.stem_mixer.ambient_spread, 0.0..=1.0).show_value(false)).changed() {
                        dirty = true;
                    }
                    ui.label(RichText::new(format!("{:.0}%", self.params.stem_mixer.ambient_spread * 100.0)).monospace().size(9.8).color(VIOLET));
                });
                cols[2].horizontal(|ui| {
                    ui.label(RichText::new("Auto-Dlg Duck:").size(10.2).color(TEXT_MUT));
                    if ui.add(egui::Slider::new(&mut self.params.stem_mixer.auto_dialogue_duck, 0.0..=1.0).show_value(false)).changed() {
                        dirty = true;
                    }
                    ui.label(RichText::new(format!("{:.0}%", self.params.stem_mixer.auto_dialogue_duck * 100.0)).monospace().size(9.8).color(AMBER));
                });
            });
        });
        dirty
    }

    // ------------------------------------------------------------------
    // TAB 3: INTERACTIVE EAR-FIT, BLIND HeSuVi SHOOTOUT & LIP-SYNC LAB (#5A/#5B/#5C)
    // ------------------------------------------------------------------
    fn ui_tab_ear_calibration(&mut self, ui: &mut egui::Ui, active_audio: bool) {
        let mut cal_dirty = false;
        egui::ScrollArea::vertical().show(ui, |ui| {
            // CARD 1 (#5A): BLIND TOP-6 HeSuVi 360° SHOOTOUT
            card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(RichText::new("🏆 BLIND TOP-6 HeSuVi SHOOTOUT (A / B / C / D / E / F)").strong().size(13.0).color(CYAN));
                        ui.label(
                            RichText::new("Switch blindly between your top 6 installed 107 ms HeSuVi .wav profiles during a live 360° orbit cue — pick what truly sounds outside your head!")
                                .size(11.0)
                                .color(TEXT_MUT),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(RichText::new("■ Stop Test").strong().color(Color32::WHITE)).fill(RED).min_size(Vec2::new(96.0, 32.0))).clicked() {
                            self.engine.stop_all();
                            self.footer_msg = "Calibration test stopped.".into();
                        }
                        if ui.add(egui::Button::new(RichText::new("▶ Start 360° Shootout").strong().color(BG_DARK)).fill(GREEN).min_size(Vec2::new(158.0, 32.0))).clicked() {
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
                        if ui.add(egui::Button::new("🔀 Re-Shuffle").min_size(Vec2::new(92.0, 32.0))).clicked() {
                            self.reshuffle_blind_hesuvi();
                            self.footer_msg = "Re-shuffled top 6 installed HeSuVi profiles blindly.".into();
                        }
                    });
                });

                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    let count = self.blind_profiles.len();
                    for i in 0..count {
                        let ch = (b'A' + (i as u8)) as char;
                        let sel = self.blind_slot == i;
                        let lbl = if self.blind_revealed {
                            format!("{ch}: {}", self.blind_profiles[i])
                        } else {
                            format!("🎧 Blind Profile {ch}")
                        };
                        if ui.add(
                            egui::Button::new(RichText::new(lbl).strong().size(11.5).color(if sel { BG_DARK } else { TEXT_PRI }))
                                .fill(if sel { CYAN } else { BG_PANEL })
                                .stroke(Stroke::new(1.0_f32, if sel { CYAN } else { BORDER }))
                                .min_size(Vec2::new(132.0, 34.0)),
                        ).clicked() {
                            self.blind_slot = i;
                            self.shared_dsp.cal_blind_slot.store(i, Ordering::Relaxed);
                        }
                    }
                });

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let cur_ch = (b'A' + (self.blind_slot as u8)) as char;
                    if ui.add(
                        egui::Button::new(RichText::new(format!("🏆 Reveal & Apply Profile {cur_ch} to 5D + Video Mode")).strong().color(Color32::WHITE))
                            .fill(VIOLET)
                            .min_size(Vec2::new(0.0, 30.0)),
                    ).clicked() {
                        self.blind_revealed = true;
                        if let Some(win) = self.blind_profiles.get(self.blind_slot).cloned() {
                            self.apply_winning_hesuvi(&win);
                        }
                    }
                    ui.add_space(10.0);
                    let phase_s = if !self.cal_phase_text.is_empty() {
                        self.cal_phase_text.as_str()
                    } else {
                        "Click 'Start 360° Shootout', listen on R50i NC, and tap A–F live!"
                    };
                    ui.label(RichText::new(phase_s).monospace().size(11.0).color(if active_audio { GREEN } else { TEXT_MUT }));
                });
            });

            ui.add_space(10.0);

            // TWO-COLUMN ROW: #5B FRONT-VS-BACK PINNA RESOLVER  |  #5C SEAL, L/R BALANCE & VISUAL CLAP LIP-SYNC
            ui.columns(2, |cols| {
                // LEFT: #5B FRONT-VS-BACK CONFUSION RESOLVER
                card_frame().show(&mut cols[0], |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("🎯 FRONT vs. BACK PINNA RESOLVER (#5B)").strong().size(12.0).color(CYAN));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new(RichText::new("▶ Front ↔ Rear Test").strong().color(BG_DARK)).fill(CYAN)).clicked() {
                                if let Some(out) = self.outputs.get(self.sel_out_idx).cloned() {
                                    self.sync_params_to_dsp();
                                    if let Ok(m) = self.engine.start_calibration_test(&out, CalibrationTestKind::FrontBackResolver) {
                                        self.footer_msg = m;
                                    }
                                }
                            }
                        });
                    });
                    ui.label(
                        RichText::new("Alternates a realistic voice + footstep Dead Ahead (0°) vs. Directly Behind (180°). Sweep Pinna Notch & Head Size until front/back snaps cleanly!")
                            .size(10.5)
                            .color(TEXT_MUT),
                    );
                    ui.add_space(6.0);

                    // Live Glowing FRONT vs REAR Cue Banner
                    let is_front = self.cal_phase_text.starts_with("FRONT");
                    let is_rear = self.cal_phase_text.starts_with("REAR");
                    ui.horizontal(|ui| {
                        let bw = (ui.available_width() - 8.0) * 0.5;
                        for (lbl, lit, col) in [
                            ("⬆ FRONT (0° — Dead Ahead)", is_front, GREEN),
                            ("⬇ REAR (180° — Behind Skull)", is_rear, VIOLET),
                        ] {
                            egui::Frame::NONE
                                .fill(if lit { col } else { BG_PANEL })
                                .stroke(Stroke::new(1.0_f32, if lit { col } else { BORDER }))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(egui::Margin::symmetric(8, 10))
                                .show(ui, |ui| {
                                    ui.set_min_width(bw - 16.0);
                                    ui.centered_and_justified(|ui| {
                                        ui.label(RichText::new(lbl).strong().size(11.0).color(if lit { BG_DARK } else { TEXT_DIM }));
                                    });
                                });
                        }
                    });

                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        ui.add_sized([185.0, 18.0], egui::Label::new(RichText::new("Personal Pinna Notch Freq").size(11.0)));
                        if ui.add(egui::Slider::new(&mut self.params.ear_cal.pinna_notch_hz, 6500.0..=10500.0).show_value(false)).changed() {
                            cal_dirty = true;
                        }
                        ui.label(RichText::new(format!("{:.0} Hz", self.params.ear_cal.pinna_notch_hz)).monospace().size(10.5).color(CYAN));
                    });
                    ui.horizontal(|ui| {
                        ui.add_sized([185.0, 18.0], egui::Label::new(RichText::new("Pinna Front/Back Depth").size(11.0)));
                        if ui.add(egui::Slider::new(&mut self.params.ear_cal.pinna_depth, 0.0..=1.0).show_value(false)).changed() {
                            cal_dirty = true;
                        }
                        ui.label(RichText::new(format!("{:.0}%", self.params.ear_cal.pinna_depth * 100.0)).monospace().size(10.5).color(CYAN));
                    });
                    ui.horizontal(|ui| {
                        ui.add_sized([185.0, 18.0], egui::Label::new(RichText::new("Head-Size ITD Scale").size(11.0)));
                        if ui.add(egui::Slider::new(&mut self.params.head_size, 0.82..=1.20).show_value(false)).changed() {
                            cal_dirty = true;
                        }
                        ui.label(RichText::new(format!("{:.2}x", self.params.head_size)).monospace().size(10.5).color(CYAN));
                    });
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("Applied automatically across BOTH Tab 1 (5D Surround) and Tab 2 (Full 107 ms Video Cinema)!")
                            .size(10.0)
                            .color(GREEN),
                    );
                });

                // RIGHT: #5C R50i NC EAR-TIP SEAL, L/R BALANCE & VISUAL CLAP LIP-SYNC CHECK
                card_frame().show(&mut cols[1], |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("🔊 R50i NC SEAL, L/R BALANCE & LIP-SYNC (#5C)").strong().size(12.0).color(AMBER));
                    });
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let w = (ui.available_width() - 8.0) * 0.5;
                        if ui.add(egui::Button::new("🎧 5s Seal & Balance Check").fill(BG_PANEL).min_size(Vec2::new(w, 30.0))).clicked() {
                            if let Some(out) = self.outputs.get(self.sel_out_idx).cloned() {
                                self.sync_params_to_dsp();
                                if let Ok(m) = self.engine.start_calibration_test(&out, CalibrationTestKind::SealAndBalance) {
                                    self.footer_msg = m;
                                }
                            }
                        }
                        if ui.add(egui::Button::new("⚡ Visual + Audio Clap Sync").fill(BG_PANEL).min_size(Vec2::new(w, 30.0))).clicked() {
                            if let Some(out) = self.outputs.get(self.sel_out_idx).cloned() {
                                self.sync_params_to_dsp();
                                if let Ok(m) = self.engine.start_calibration_test(&out, CalibrationTestKind::LipSyncClap) {
                                    self.footer_msg = m;
                                }
                            }
                        }
                    });

                    ui.add_space(8.0);
                    // Visual Clap Flash Box
                    let flashing = Instant::now() < self.clap_flash_until;
                    egui::Frame::NONE
                        .fill(if flashing { GREEN } else { BG_PANEL })
                        .stroke(Stroke::new(1.5_f32, if flashing { Color32::WHITE } else { BORDER }))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(egui::Margin::symmetric(10, 12))
                        .show(ui, |ui| {
                            ui.centered_and_justified(|ui| {
                                let txt = if flashing {
                                    "⚡ CLAP FLASH! ⚡  (Audio Snap Fired)"
                                } else if !self.cal_phase_text.is_empty() {
                                    self.cal_phase_text.as_str()
                                } else {
                                    "Visual Lip-Sync & Seal Cue Monitor (Idle)"
                                };
                                ui.label(RichText::new(txt).strong().size(12.0).color(if flashing { BG_DARK } else { TEXT_MUT }));
                            });
                        });

                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.add_sized([152.0, 18.0], egui::Label::new(RichText::new("L / R Ear-Tip Balance").size(11.0)));
                        if ui.add(egui::Slider::new(&mut self.params.ear_cal.lr_balance_db, -3.0..=3.0).show_value(false)).changed() {
                            cal_dirty = true;
                        }
                        let b = self.params.ear_cal.lr_balance_db;
                        let side_s = if b.abs() < 0.05 { "Center".into() } else if b < 0.0 { format!("L +{:.1}dB", -b) } else { format!("R +{:.1}dB", b) };
                        ui.label(RichText::new(side_s).monospace().size(10.5).color(CYAN));
                        if ui.small_button("Reset").clicked() {
                            self.params.ear_cal.lr_balance_db = 0.0;
                            cal_dirty = true;
                        }
                    });
                    if !self.hw_gaming && self.hw_snap.connected {
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Tip: R50i Gaming Mode is OFF — enable for tightest lip-sync:").size(10.0).color(AMBER));
                            if ui.small_button("Enable Gaming Mode").clicked() {
                                self.hw_gaming = true;
                                self.queue_hw_write("gamingMode", "true");
                            }
                        });
                    }
                });
            });

            ui.add_space(10.0);

            // CARD 4 (#5C): LIVE ZERO-JITTER WASAPI HEALTH HUD
            card_frame().show(ui, |ui| {
                ui.label(RichText::new("🩺 LIVE ZERO-JITTER WASAPI & SYNC HEALTH HUD").strong().size(12.0).color(GREEN));
                ui.add_space(6.0);
                ui.columns(5, |cols| {
                    let metric = |ui: &mut egui::Ui, title: &str, val: String, col: Color32| {
                        egui::Frame::NONE
                            .fill(BG_PANEL)
                            .stroke(Stroke::new(1.0_f32, BORDER))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(egui::Margin::same(8))
                            .show(ui, |ui| {
                                ui.label(RichText::new(title).size(10.0).color(TEXT_MUT));
                                ui.label(RichText::new(val).monospace().strong().size(14.0).color(col));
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
                        "-∞ dBFS".into()
                    };
                    metric(&mut cols[0], "WASAPI Buffer Fill", format!("{buf_ms:.1} ms"), if buf_ms >= 10.0 && buf_ms <= 32.0 { GREEN } else { CYAN });
                    metric(&mut cols[1], "Audio Underruns", format!("{und}"), if und == 0 { GREEN } else { RED });
                    metric(&mut cols[2], "±1-Sample Drift Trims", format!("{trims}"), CYAN);
                    metric(&mut cols[3], "DSP Block Compute", format!("{dsp_ms:.2} ms"), if dsp_ms < 2.0 { GREEN } else { AMBER });
                    metric(&mut cols[4], "Live Output Peak", pk_db, VIOLET);
                });
            });
        });

        if cal_dirty {
            self.sync_params_to_dsp();
        }
    }
}
