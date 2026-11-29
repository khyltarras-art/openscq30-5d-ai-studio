//! Persistent Auto-Save Settings & Named User Profiles (`settings.json`).
//!
//! Saves/restores ALL user preferences automatically on change & exit:
//! - Selected AutoEq headphone profile + custom imported `squig.link` EQ
//! - Active `.sofa` / HeSuVi HRIR path + room externalization + Personal Ear Calibration
//! - 5D Surround preset, sliders, Stem Mixer faders/Solo/Mute, Separator Engine, GPU toggle
//! - Volume-Matched A/B Bypass toggle & OpenTrack Head-Tracking settings
//! - User-created Named Profiles (1-click Save / Load / Delete!)
//!
//! Portable-friendly: if `openscq30_settings.json` exists next to the `.exe`, reads/writes
//! there; otherwise uses `%LOCALAPPDATA%\OpenSCQ30_5D_AI\settings.json`.

use crate::audio_ai::SeparatorEngine;
use crate::autoeq::AutoEqProfile;
use crate::gpu_vision::GpuAccelMode;
use crate::head_track::HeadTrackConfig;
use crate::hrtf_vss::{EarCalibrationParams, SpatialParams, StemMixerParams};
use crate::video_mode::{VideoAiEngine, VideoModeParams};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SavedSpatialSettings {
    pub enabled: bool,
    pub separator_engine: String,
    pub preset_idx: usize,
    pub custom_hrir_path: Option<String>,
    pub custom_hrir_name: Option<String>,
    pub sofa_room_ext: f32,
    pub ai_adaptive: bool,
    pub scene_locked: bool,
    pub immersion: f32,
    pub height_5d: f32,
    pub width: f32,
    pub vocal_lock: f32,
    pub dialogue_boost: f32,
    pub lfe_punch: f32,
    pub directional_upper_bass: f32,
    pub room_size: f32,
    pub orbit_depth: f32,
    pub orbit_speed: f32,
    pub presence: f32,
    pub externalization: f32,
    pub head_size: f32,
    pub anti_smear: bool,
    pub micro_motion: bool,
    pub adaptive_loudness: bool,
    pub sibilance_guard: bool,
    pub bass_protect: bool,
    pub r50i_autoeq: bool,
    pub volume_matched_ab: bool,
    pub output_gain_db: f32,
    pub stem_gains: [f32; 4],
    pub stem_reverb_sends: [f32; 4],
    pub stem_mute: [bool; 4],
    pub stem_solo: [bool; 4],
    pub vocal_intimacy: f32,
    pub ambient_spread: f32,
    pub auto_dialogue_duck: f32,
    pub cinema_night_mode: bool,
    pub pinna_notch_hz: f32,
    pub pinna_depth: f32,
    pub lr_balance_db: f32,
}

impl Default for SavedSpatialSettings {
    fn default() -> Self {
        Self::from_params(&SpatialParams::default())
    }
}

impl SavedSpatialSettings {
    pub fn from_params(p: &SpatialParams) -> Self {
        Self {
            enabled: p.enabled,
            separator_engine: separator_to_str(p.separator_engine).into(),
            preset_idx: p.preset_idx,
            custom_hrir_path: p.custom_hrir_path.clone(),
            custom_hrir_name: p.custom_hrir_name.clone(),
            sofa_room_ext: p.sofa_room_ext,
            ai_adaptive: p.ai_adaptive,
            scene_locked: p.scene_locked,
            immersion: p.immersion,
            height_5d: p.height_5d,
            width: p.width,
            vocal_lock: p.vocal_lock,
            dialogue_boost: p.dialogue_boost,
            lfe_punch: p.lfe_punch,
            directional_upper_bass: p.directional_upper_bass,
            room_size: p.room_size,
            orbit_depth: p.orbit_depth,
            orbit_speed: p.orbit_speed,
            presence: p.presence,
            externalization: p.externalization,
            head_size: p.head_size,
            anti_smear: p.anti_smear,
            micro_motion: p.micro_motion,
            adaptive_loudness: p.adaptive_loudness,
            sibilance_guard: p.sibilance_guard,
            bass_protect: p.bass_protect,
            r50i_autoeq: p.r50i_autoeq,
            volume_matched_ab: p.volume_matched_ab,
            output_gain_db: p.output_gain_db,
            stem_gains: p.stem_mixer.gains,
            stem_reverb_sends: p.stem_mixer.reverb_sends,
            stem_mute: p.stem_mixer.mute,
            stem_solo: p.stem_mixer.solo,
            vocal_intimacy: p.stem_mixer.vocal_intimacy,
            ambient_spread: p.stem_mixer.ambient_spread,
            auto_dialogue_duck: p.stem_mixer.auto_dialogue_duck,
            cinema_night_mode: p.stem_mixer.cinema_night_mode,
            pinna_notch_hz: p.ear_cal.pinna_notch_hz,
            pinna_depth: p.ear_cal.pinna_depth,
            lr_balance_db: p.ear_cal.lr_balance_db,
        }
    }

    pub fn apply_to(&self, p: &mut SpatialParams) {
        p.enabled = self.enabled;
        p.separator_engine = str_to_separator(&self.separator_engine);
        p.preset_idx = self.preset_idx.min(6);
        p.custom_hrir_path = self.custom_hrir_path.clone();
        p.custom_hrir_name = self.custom_hrir_name.clone();
        p.sofa_room_ext = self.sofa_room_ext.clamp(0.0, 1.0);
        p.ai_adaptive = self.ai_adaptive;
        p.scene_locked = self.scene_locked;
        p.immersion = self.immersion.clamp(0.0, 1.0);
        p.height_5d = self.height_5d.clamp(0.0, 1.0);
        p.width = self.width.clamp(0.8, 2.0);
        p.vocal_lock = self.vocal_lock.clamp(0.0, 1.0);
        p.dialogue_boost = self.dialogue_boost.clamp(0.0, 1.0);
        p.lfe_punch = self.lfe_punch.clamp(0.0, 1.0);
        p.directional_upper_bass = self.directional_upper_bass.clamp(0.0, 1.0);
        p.room_size = self.room_size.clamp(0.0, 1.0);
        p.orbit_depth = self.orbit_depth.clamp(0.0, 1.0);
        p.orbit_speed = self.orbit_speed.clamp(0.02, 0.8);
        p.presence = self.presence.clamp(0.0, 1.0);
        p.externalization = self.externalization.clamp(0.0, 1.0);
        p.head_size = self.head_size.clamp(0.82, 1.20);
        p.anti_smear = self.anti_smear;
        p.micro_motion = self.micro_motion;
        p.adaptive_loudness = self.adaptive_loudness;
        p.sibilance_guard = self.sibilance_guard;
        p.bass_protect = self.bass_protect;
        p.r50i_autoeq = self.r50i_autoeq;
        p.volume_matched_ab = self.volume_matched_ab;
        p.output_gain_db = self.output_gain_db.clamp(-12.0, 6.0);
        p.stem_mixer = StemMixerParams {
            gains: self.stem_gains,
            reverb_sends: self.stem_reverb_sends.map(|v| v.clamp(0.0, 2.0)),
            mute: self.stem_mute,
            solo: self.stem_solo,
            vocal_intimacy: self.vocal_intimacy.clamp(0.0, 1.0),
            ambient_spread: self.ambient_spread.clamp(0.0, 1.0),
            auto_dialogue_duck: self.auto_dialogue_duck.clamp(0.0, 1.0),
            cinema_night_mode: self.cinema_night_mode,
        };
        p.ear_cal = EarCalibrationParams {
            pinna_notch_hz: self.pinna_notch_hz.clamp(6500.0, 10500.0),
            pinna_depth: self.pinna_depth.clamp(0.0, 1.0),
            lr_balance_db: self.lr_balance_db.clamp(-3.0, 3.0),
        };
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SavedVideoSettings {
    pub auto_detect_popup: bool,
    pub auto_gaming_mode: bool,
    pub gpu_mode: String,
    pub video_ai_engine: String,
    pub hesuvi_profile: String,
    pub surround_strength: f32,
    pub room_body_tail: f32,
    pub hall_fdn_fill: f32,
    pub height_dome: f32,
    pub sub_harmonic_bass: f32,
    pub micro_detail_lift: f32,
    pub env_mix: f32,
    pub motion_pan: f32,
    pub flash_impact: f32,
    pub dialogue_focus: f32,
    pub smart_object_audio: bool,
    pub object_strength: f32,
    pub speaker_vocal_tracking: bool,
}

impl Default for SavedVideoSettings {
    fn default() -> Self {
        Self::from_params(&VideoModeParams::default())
    }
}

impl SavedVideoSettings {
    pub fn from_params(v: &VideoModeParams) -> Self {
        Self {
            auto_detect_popup: v.auto_detect_popup,
            auto_gaming_mode: v.auto_gaming_mode,
            gpu_mode: gpu_mode_to_str(&v.gpu_mode),
            video_ai_engine: video_ai_to_str(v.video_ai_engine).into(),
            hesuvi_profile: v.hesuvi_profile.clone(),
            surround_strength: v.surround_strength,
            room_body_tail: v.room_body_tail,
            hall_fdn_fill: v.hall_fdn_fill,
            height_dome: v.height_dome,
            sub_harmonic_bass: v.sub_harmonic_bass,
            micro_detail_lift: v.micro_detail_lift,
            env_mix: v.env_mix,
            motion_pan: v.motion_pan,
            flash_impact: v.flash_impact,
            dialogue_focus: v.dialogue_focus,
            smart_object_audio: v.smart_object_audio,
            object_strength: v.object_strength,
            speaker_vocal_tracking: v.speaker_vocal_tracking,
        }
    }

    pub fn apply_to(&self, v: &mut VideoModeParams) {
        v.auto_detect_popup = self.auto_detect_popup;
        v.auto_gaming_mode = self.auto_gaming_mode;
        v.gpu_mode = str_to_gpu_mode(&self.gpu_mode);
        v.video_ai_engine = str_to_video_ai(&self.video_ai_engine);
        if !self.hesuvi_profile.is_empty() {
            v.hesuvi_profile = self.hesuvi_profile.clone();
        }
        v.surround_strength = self.surround_strength.clamp(0.0, 1.0);
        v.room_body_tail = self.room_body_tail.clamp(0.0, 1.0);
        v.hall_fdn_fill = self.hall_fdn_fill.clamp(0.0, 1.0);
        v.height_dome = self.height_dome.clamp(0.0, 1.0);
        v.sub_harmonic_bass = self.sub_harmonic_bass.clamp(0.0, 1.0);
        v.micro_detail_lift = self.micro_detail_lift.clamp(0.0, 1.0);
        v.env_mix = self.env_mix.clamp(0.0, 1.0);
        v.motion_pan = self.motion_pan.clamp(0.0, 1.0);
        v.flash_impact = self.flash_impact.clamp(0.0, 1.0);
        v.dialogue_focus = self.dialogue_focus.clamp(0.0, 1.0);
        v.smart_object_audio = self.smart_object_audio;
        v.object_strength = self.object_strength.clamp(0.0, 1.0);
        v.speaker_vocal_tracking = self.speaker_vocal_tracking;
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NamedUserProfile {
    pub name: String,
    pub spatial: SavedSpatialSettings,
    pub video: SavedVideoSettings,
    pub autoeq_name: String,
    pub custom_autoeq: Option<AutoEqProfile>,
    pub head_track: HeadTrackConfig,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PersistentAppSettings {
    pub version: u32,
    pub spatial: SavedSpatialSettings,
    pub video: SavedVideoSettings,
    pub autoeq_name: String,
    pub custom_autoeq: Option<AutoEqProfile>,
    pub head_track: HeadTrackConfig,
    pub auto_route: bool,
    pub reduced_motion: bool,
    pub saved_profiles: Vec<NamedUserProfile>,
}

fn separator_to_str(e: SeparatorEngine) -> &'static str {
    match e {
        SeparatorEngine::StemgenRt => "StemgenRt",
        SeparatorEngine::ScnetStudio => "ScnetStudio",
        SeparatorEngine::ArcaneBandSplit => "ArcaneBandSplit",
        SeparatorEngine::StemMaskNet => "StemMaskNet",
    }
}

fn str_to_separator(s: &str) -> SeparatorEngine {
    match s {
        "ScnetStudio" => SeparatorEngine::ScnetStudio,
        "ArcaneBandSplit" => SeparatorEngine::ArcaneBandSplit,
        "StemMaskNet" => SeparatorEngine::StemMaskNet,
        _ => SeparatorEngine::StemgenRt,
    }
}

fn video_ai_to_str(e: VideoAiEngine) -> &'static str {
    match e {
        VideoAiEngine::StemgenRt => "StemgenRt",
        VideoAiEngine::ScnetStudio => "ScnetStudio",
        VideoAiEngine::ArcaneBandSplit => "ArcaneBandSplit",
        VideoAiEngine::StemMaskNet => "StemMaskNet",
        VideoAiEngine::FastMatrix => "FastMatrix",
    }
}

fn str_to_video_ai(s: &str) -> VideoAiEngine {
    match s {
        "ScnetStudio" => VideoAiEngine::ScnetStudio,
        "ArcaneBandSplit" => VideoAiEngine::ArcaneBandSplit,
        "StemMaskNet" => VideoAiEngine::StemMaskNet,
        "FastMatrix" => VideoAiEngine::FastMatrix,
        _ => VideoAiEngine::StemgenRt,
    }
}

fn gpu_mode_to_str(m: &GpuAccelMode) -> String {
    match m {
        GpuAccelMode::Off => "Off".into(),
        GpuAccelMode::Auto => "Auto".into(),
        GpuAccelMode::Adapter(i) => format!("Adapter:{i}"),
    }
}

fn str_to_gpu_mode(s: &str) -> GpuAccelMode {
    if s == "Off" {
        GpuAccelMode::Off
    } else if let Some(rest) = s.strip_prefix("Adapter:") {
        rest.parse::<u32>().map(GpuAccelMode::Adapter).unwrap_or(GpuAccelMode::Auto)
    } else {
        GpuAccelMode::Auto
    }
}

pub fn settings_file_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let portable = dir.join("openscq30_settings.json");
            if portable.exists() {
                return portable;
            }
        }
    }
    let base = std::env::var("LOCALAPPDATA")
        .or_else(|_| std::env::var("APPDATA"))
        .unwrap_or_else(|_| ".".into());
    let dir = PathBuf::from(base).join("OpenSCQ30_5D_AI");
    let _ = std::fs::create_dir_all(&dir);
    dir.join("settings.json")
}

pub fn load_settings() -> Option<PersistentAppSettings> {
    let path = settings_file_path();
    let txt = std::fs::read_to_string(path).ok()?;
    serde_json::from_str::<PersistentAppSettings>(&txt).ok()
}

pub fn save_settings(cfg: &PersistentAppSettings) -> Result<(), String> {
    let path = settings_file_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let json = serde_json::to_string_pretty(cfg).map_err(|e| format!("Serialize error: {e}"))?;
    std::fs::write(&path, json).map_err(|e| format!("Write error: {e}"))
}
