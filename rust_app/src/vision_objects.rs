//! v3.1 Smart Real-Time Multi-Object Visual Analyzer & Audio-Visual 7.1.2 Distributor
//!
//! Combines three tightly synchronized signals at sub-millisecond speed:
//! 1. **Embedded Micro-CNN `16x9x5` Semantic Heatmap (`VisionGridNet`, ~267 KB FP16):**
//!    Runs on D3D11 Compute Shader 5.0 (<0.5 ms GPU) or pure-Rust AVX2+FMA CPU with exact parity,
//!    classifying `Person/Face` (incl. anime & dark rim-lit), `Vehicle/Action`, `Explosion/Fire`
//!    (incl. plasma/energy), `Crowd`, and `UI/Text` (suppresses false subtitle/HUD detections!).
//! 2. **Audio-Visual Cross-Correlation (`SharedAudioVisionBridge`, zero-lock atomic):**
//!    - **Active Speaker Verification**: Correlates each speaker's lower-face micro-motion against
//!      real-time separated Vocal stem bursts to isolate the talking speaker and fall back cleanly
//!      to Center (`FC`) during off-screen voiceovers / narration!
//!    - **Transient-Gated Impact Routing (~120 ms window)**: Requires a real separated Bass/Drum
//!      audio transient within ~120 ms before firing localized 65-160 Hz upper-bass / LFE surges,
//!      eliminating false bass thumps on silent scene cuts or UI flashes!
//! 3. **Camera-Pan-Compensated 16x9 Optical Flow & Persistent Multi-Frame Tracker:**
//!    Tracks up to 6 objects smoothly across frames and produces a complete 7.1.2 audio distribution plan.

use crate::gpu_vision::{GridHeatmap, VisionGridWeights, GPU_H, GPU_W};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

pub const GRID_W: usize = 16; // 128 / 8
pub const GRID_H: usize = 9;  // 72 / 8
pub const MAX_TRACKED_OBJECTS: usize = 6;
const AV_HIST_LEN: usize = 12;
pub const IMPACT_TRANSIENT_GATE_MS: u32 = 120;

/// Snapshot of real-time separated audio stem envelopes & transient timing fed from DSP -> Vision.
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioVisualCue {
    /// True when live audio DSP is actively feeding stem envelopes.
    pub audio_active: bool,
    /// Separated Vocal stem smoothed RMS envelope (`0.0 .. 1.0`).
    pub vocal_env: f32,
    /// Instantaneous Vocal syllable onset / burst activity (`0.0 .. 1.0`).
    pub vocal_burst: f32,
    /// Combined separated Bass + Drums/SFX RMS envelope (`0.0 .. 1.0`).
    pub bass_drum_env: f32,
    /// Strength of the most recent Bass/Drum transient onset (`0.0 .. 1.0`).
    pub transient_strength: f32,
    /// Milliseconds elapsed since the most recent Bass/Drum transient onset.
    pub ms_since_transient: u32,
}

/// Lock-free atomic real-time Audio -> Vision telemetry bridge (0 mutexes on audio thread!).
pub struct SharedAudioVisionBridge {
    epoch: Instant,
    audio_active: AtomicBool,
    vocal_env_bits: AtomicU32,
    vocal_burst_bits: AtomicU32,
    bass_drum_bits: AtomicU32,
    transient_str_bits: AtomicU32,
    transient_ms: AtomicU64,
    last_audio_ms: AtomicU64,
}

impl SharedAudioVisionBridge {
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            audio_active: AtomicBool::new(false),
            vocal_env_bits: AtomicU32::new(0),
            vocal_burst_bits: AtomicU32::new(0),
            bass_drum_bits: AtomicU32::new(0),
            transient_str_bits: AtomicU32::new(0),
            transient_ms: AtomicU64::new(0),
            last_audio_ms: AtomicU64::new(0),
        }
    }

    #[inline]
    fn now_ms(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }

    /// Called by real-time audio DSP every 5.33 ms block — 100% lock-free, wait-free!
    #[inline]
    pub fn publish_block(
        &self,
        vocal_env: f32,
        vocal_burst: f32,
        bass_drum_env: f32,
        is_transient: bool,
        transient_strength: f32,
    ) {
        let now = self.now_ms();
        self.audio_active.store(true, Ordering::Relaxed);
        self.vocal_env_bits.store(vocal_env.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.vocal_burst_bits.store(vocal_burst.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.bass_drum_bits.store(bass_drum_env.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.last_audio_ms.store(now, Ordering::Relaxed);
        if is_transient {
            self.transient_str_bits
                .store(transient_strength.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
            self.transient_ms.store(now, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn set_inactive(&self) {
        self.audio_active.store(false, Ordering::Relaxed);
    }

    /// Called by the Vision thread every frame (15 FPS GPU / 5 FPS CPU).
    pub fn snapshot(&self) -> AudioVisualCue {
        let now = self.now_ms();
        let last_a = self.last_audio_ms.load(Ordering::Relaxed);
        let active = self.audio_active.load(Ordering::Relaxed) && now.saturating_sub(last_a) < 600;
        if !active {
            return AudioVisualCue::default();
        }
        let t_ms = self.transient_ms.load(Ordering::Relaxed);
        let since = if t_ms == 0 {
            u32::MAX
        } else {
            now.saturating_sub(t_ms).min(u32::MAX as u64) as u32
        };
        AudioVisualCue {
            audio_active: true,
            vocal_env: f32::from_bits(self.vocal_env_bits.load(Ordering::Relaxed)),
            vocal_burst: f32::from_bits(self.vocal_burst_bits.load(Ordering::Relaxed)),
            bass_drum_env: f32::from_bits(self.bass_drum_bits.load(Ordering::Relaxed)),
            transient_strength: f32::from_bits(self.transient_str_bits.load(Ordering::Relaxed)),
            ms_since_transient: since,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectKind {
    Speaker,
    Action,
    Impact,
    Overhead,
    Crowd,
    AmbientEnv,
}

impl ObjectKind {
    pub fn short_tag(self) -> &'static str {
        match self {
            Self::Speaker => "SPK",
            Self::Action => "ACT",
            Self::Impact => "IMP",
            Self::Overhead => "OVH",
            Self::Crowd => "CRD",
            Self::AmbientEnv => "ENV",
        }
    }

    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            Self::Speaker => "Speaker",
            Self::Action => "Vehicle / Action",
            Self::Impact => "Impact",
            Self::Overhead => "Overhead",
            Self::Crowd => "Crowd",
            Self::AmbientEnv => "Environment",
        }
    }
}

/// One real-time tracked visual object in normalized screen coordinates `[0.0 .. 1.0]`.
#[derive(Clone, Copy, Debug)]
pub struct TrackedObject {
    pub id: u32,
    pub kind: ObjectKind,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub cx: f32,         // 0.0 (left) .. 1.0 (right)
    pub cy: f32,         // 0.0 (top) .. 1.0 (bottom)
    pub vx: f32,         // normalized screen units/frame (-1..+1)
    pub vy: f32,
    pub depth_vel: f32,  // +approaching (box growing), -receding (box shrinking)
    pub confidence: f32, // 0.0 .. 1.0
    pub area: f32,       // 0.0 .. 1.0 fraction of screen
    /// Audio-Visual cross-correlation score (`-1.0 .. +1.0`) for Speaker mouth <-> vocal sync!
    pub av_sync_score: f32,
    /// True when verified as the currently speaking person via mouth<->vocal cross-correlation!
    pub is_active_speaker: bool,
    /// True when an Impact object was suppressed because no Bass/Drum audio onset fired within 120 ms!
    pub impact_gated: bool,
    pub age: u16,
    pub missed: u8,
}

impl TrackedObject {
    #[inline]
    pub fn pan_x(&self) -> f32 {
        (self.cx * 2.0 - 1.0).clamp(-1.0, 1.0)
    }
}

/// Complete real-time smart audio distribution plan derived from Micro-CNN + AV cross-correlation.
#[derive(Clone, Debug)]
pub struct AudioDistributionPlan {
    pub objects: Vec<TrackedObject>,
    /// Smooth dialogue horizontal pan `-1.0` (FL) .. `0.0` (FC) .. `+1.0` (FR).
    pub vocal_pan: f32,
    /// `0.0` (distant wide-shot) .. `1.0` (close-up intimate speaker).
    pub vocal_intimacy: f32,
    /// Per-speaker foreground/SFX distribution multipliers `[FL, FR, FC, SL, SR, BL, BR]`.
    pub sfx_7ch: [f32; 7],
    /// Directional `.2` Atmos overhead height multipliers `[HL, HR]` (`0.0 .. 1.6`).
    pub height_lr: [f32; 2],
    /// Transient-gated directional explosion/impact upper-bass & LFE bias `[L, R]` (`0.0 .. 1.0`).
    pub impact_lr: [f32; 2],
    /// Adaptive ambient surround spread multiplier (`0.75 .. 1.40`).
    pub ambient_spread: f32,
    /// True when vocals are active but no on-screen speaker matches mouth motion (voiceover -> FC!).
    pub voiceover_fallback: bool,
    /// Number of tracked speakers verified talking by AV sync.
    pub verified_speaker_id: Option<u32>,
    /// Number of UI/Text grid cells suppressed by the Micro-CNN.
    pub ui_suppressed_cells: u16,
    /// Number of silent visual flashes blocked by the 120 ms transient gate.
    pub impact_gated_count: u8,
    /// Crowd density (`0.0 .. 1.0`) from Micro-CNN channel 3.
    #[allow(dead_code)]
    pub crowd_density: f32,
    #[allow(dead_code)]
    pub stage_width: f32,
    /// Compact technical Swiss HUD summary line.
    pub summary: String,
    /// CPU time spent in object tracking + AV fusion (`ms`).
    pub analyze_ms: f32,
}

impl Default for AudioDistributionPlan {
    fn default() -> Self {
        Self {
            objects: Vec::new(),
            vocal_pan: 0.0,
            vocal_intimacy: 0.5,
            sfx_7ch: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            height_lr: [0.0, 0.0],
            impact_lr: [0.0, 0.0],
            ambient_spread: 1.0,
            voiceover_fallback: false,
            verified_speaker_id: None,
            ui_suppressed_cells: 0,
            impact_gated_count: 0,
            crowd_density: 0.0,
            stage_width: 0.5,
            summary: "STANDBY".into(),
            analyze_ms: 0.0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct CellFeat {
    luma: f32,
    dluma: f32,
    motion: f32,
    vx: f32,
    vy: f32,
    edge: f32,
    skin: f32,
    fire_bright: f32,
    env_chroma: f32,
    // Class activation scores per cell (fused Micro-CNN + physical optical flow)
    s_speaker: f32,
    s_action: f32,
    s_impact: f32,
    s_overhead: f32,
    s_crowd: f32,
    s_env: f32,
}

#[derive(Clone, Copy)]
struct RawDet {
    kind: ObjectKind,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    cx: f32,
    cy: f32,
    vx: f32,
    vy: f32,
    score: f32,
    area: f32,
}

#[derive(Clone, Debug)]
struct SpeakerAvHist {
    mouth: [f32; AV_HIST_LEN],
    vocal: [f32; AV_HIST_LEN],
    len: usize,
    ptr: usize,
    vocal_active_frames: u32,
}

impl Default for SpeakerAvHist {
    fn default() -> Self {
        Self {
            mouth: [0.0; AV_HIST_LEN],
            vocal: [0.0; AV_HIST_LEN],
            len: 0,
            ptr: 0,
            vocal_active_frames: 0,
        }
    }
}

impl SpeakerAvHist {
    fn push(&mut self, mouth_mot: f32, vocal_burst: f32, vocal_present: bool) {
        self.mouth[self.ptr] = mouth_mot;
        self.vocal[self.ptr] = vocal_burst;
        self.ptr = (self.ptr + 1) % AV_HIST_LEN;
        if self.len < AV_HIST_LEN {
            self.len += 1;
        }
        if vocal_present {
            self.vocal_active_frames = self.vocal_active_frames.saturating_add(1);
        } else {
            self.vocal_active_frames = self.vocal_active_frames.saturating_sub(1);
        }
    }

    /// Computes combined zero-mean Pearson correlation + energy co-activity score in `[-1.0 .. +1.0]`.
    fn correlation_score(&self) -> f32 {
        if self.len < 3 {
            return 0.0;
        }
        let n = self.len as f32;
        let mut m_mean = 0.0f32;
        let mut v_mean = 0.0f32;
        let mut m_max = 0.0f32;
        let mut v_max = 0.0f32;
        let mut co_act = 0.0f32;
        for i in 0..self.len {
            let m = self.mouth[i];
            let v = self.vocal[i];
            m_mean += m;
            v_mean += v;
            m_max = m_max.max(m);
            v_max = v_max.max(v);
            co_act += m * v;
        }
        m_mean /= n;
        v_mean /= n;

        // If mouth is completely static (e.g., still photo / non-talking listener / voiceover), return 0!
        if m_max < 0.014 || v_max < 0.04 {
            return 0.0;
        }

        let mut cov = 0.0f32;
        let mut var_m = 0.0f32;
        let mut var_v = 0.0f32;
        for i in 0..self.len {
            let dm = self.mouth[i] - m_mean;
            let dv = self.vocal[i] - v_mean;
            cov += dm * dv;
            var_m += dm * dm;
            var_v += dv * dv;
        }
        let pearson = if var_m > 1e-7 && var_v > 1e-7 {
            (cov / (var_m.sqrt() * var_v.sqrt())).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        // Weight correlation by real lower-face motion amplitude so tiny noise never scores high
        let amp_gate = ((m_max - 0.012) / 0.06).clamp(0.0, 1.0);
        let co_norm = (co_act / (n * 0.045)).clamp(0.0, 1.0);
        (0.68 * pearson.max(0.0) + 0.32 * co_norm) * amp_gate
    }
}

pub struct VisionObjectEngine {
    prev_luma: Vec<f32>,
    has_prev: bool,
    tracks: Vec<TrackedObject>,
    av_hist: HashMap<u32, SpeakerAvHist>,
    next_id: u32,
    // Smoothed distribution outputs (prevents audio pumping or sudden jumps)
    sm_vocal_pan: f32,
    sm_vocal_intimacy: f32,
    sm_sfx_7ch: [f32; 7],
    sm_height_lr: [f32; 2],
    sm_impact_lr: [f32; 2],
    sm_ambient_spread: f32,
    sm_stage_width: f32,
    vo_hold_frames: u16,
}

impl VisionObjectEngine {
    pub fn new() -> Self {
        Self {
            prev_luma: vec![0.0f32; GPU_W * GPU_H],
            has_prev: false,
            tracks: Vec::with_capacity(MAX_TRACKED_OBJECTS),
            av_hist: HashMap::new(),
            next_id: 1,
            sm_vocal_pan: 0.0,
            sm_vocal_intimacy: 0.5,
            sm_sfx_7ch: [1.0; 7],
            sm_height_lr: [0.0; 2],
            sm_impact_lr: [0.0; 2],
            sm_ambient_spread: 1.0,
            sm_stage_width: 0.5,
            vo_hold_frames: 0,
        }
    }

    pub fn reset(&mut self) {
        self.has_prev = false;
        self.tracks.clear();
        self.av_hist.clear();
        self.sm_vocal_pan = 0.0;
        self.sm_vocal_intimacy = 0.5;
        self.sm_sfx_7ch = [1.0; 7];
        self.sm_height_lr = [0.0; 2];
        self.sm_impact_lr = [0.0; 2];
        self.sm_ambient_spread = 1.0;
        self.sm_stage_width = 0.5;
        self.vo_hold_frames = 0;
    }

    /// Analyze a live `128x72` RGBA8 frame fused with the Micro-CNN `16x9x5` heatmap + real-time Audio cue!
    pub fn analyze_rgba128(
        &mut self,
        rgba: &[u8],
        grid: Option<&GridHeatmap>,
        cue: AudioVisualCue,
    ) -> AudioDistributionPlan {
        let t0 = Instant::now();
        if rgba.len() < GPU_W * GPU_H * 4 {
            return AudioDistributionPlan::default();
        }

        // 1. Compute luma & per-pixel temporal motion map (used for mouth micro-motion & cells!)
        let mut luma = vec![0.0f32; GPU_W * GPU_H];
        let mut pix_mot = vec![0.0f32; GPU_W * GPU_H];
        for i in 0..(GPU_W * GPU_H) {
            let r = rgba[i * 4] as f32 * (1.0 / 255.0);
            let g = rgba[i * 4 + 1] as f32 * (1.0 / 255.0);
            let b = rgba[i * 4 + 2] as f32 * (1.0 / 255.0);
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            luma[i] = lum;
            if self.has_prev {
                pix_mot[i] = (lum - self.prev_luma[i]).abs();
            }
        }

        // 2. Populate 16x9 spatial cell grid (each cell = 8x8 pixels)
        let mut cells = [CellFeat::default(); GRID_W * GRID_H];
        let mut all_mot = Vec::with_capacity(GRID_W * GRID_H);
        let mut all_vx = Vec::with_capacity(GRID_W * GRID_H);
        let mut all_vy = Vec::with_capacity(GRID_W * GRID_H);

        for cy in 0..GRID_H {
            for cx in 0..GRID_W {
                let mut sum_l = 0.0f32;
                let mut sum_dl = 0.0f32;
                let mut sum_mot = 0.0f32;
                let mut sum_vx = 0.0f32;
                let mut sum_vy = 0.0f32;
                let mut sum_edge = 0.0f32;
                let mut sum_skin = 0.0f32;
                let mut sum_fire = 0.0f32;
                let mut sum_env = 0.0f32;

                let y_start = cy * 8;
                let x_start = cx * 8;
                for py in y_start..(y_start + 8) {
                    let ym = py.saturating_sub(1);
                    let yp = (py + 1).min(GPU_H - 1);
                    for px in x_start..(x_start + 8) {
                        let xm = px.saturating_sub(1);
                        let xp = (px + 1).min(GPU_W - 1);
                        let idx = py * GPU_W + px;
                        let r = rgba[idx * 4] as f32 * (1.0 / 255.0);
                        let g = rgba[idx * 4 + 1] as f32 * (1.0 / 255.0);
                        let b = rgba[idx * 4 + 2] as f32 * (1.0 / 255.0);
                        let lum = luma[idx];
                        sum_l += lum;

                        let gx = 0.5 * (luma[py * GPU_W + xp] - luma[py * GPU_W + xm]);
                        let gy = 0.5 * (luma[yp * GPU_W + px] - luma[ym * GPU_W + px]);
                        sum_edge += (gx * gx + gy * gy).sqrt();

                        // Dual YCbCr skin-tone cue (supplemented by Micro-CNN for anime/dark faces!)
                        let cb = 0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b;
                        let cr = 0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b;
                        if lum > 0.14
                            && lum < 0.94
                            && (0.29..=0.51).contains(&cb)
                            && (0.52..=0.69).contains(&cr)
                            && r > g * 1.04
                            && r > b * 1.10
                        {
                            sum_skin += 1.0;
                        }

                        let mx = r.max(g).max(b);
                        let mn = r.min(g).min(b);
                        let sat = if mx > 1e-4 { (mx - mn) / mx } else { 0.0 };
                        let warm_burst = r > 0.72 && g > 0.28 && b < 0.45 && sat > 0.45;
                        let white_flash = lum > 0.86 && sat < 0.25;
                        if warm_burst || white_flash {
                            sum_fire += if warm_burst { 1.0 } else { 0.65 };
                        }

                        let water_or_green = (b > r * 1.25 && b > 0.28 && sat > 0.26)
                            || (g > r * 1.18 && g > b * 1.15 && sat > 0.22 && lum > 0.14);
                        if water_or_green {
                            sum_env += 1.0;
                        }

                        if self.has_prev {
                            let it = lum - self.prev_luma[idx];
                            let mot = pix_mot[idx];
                            sum_dl += it;
                            sum_mot += mot;
                            let g2 = gx * gx + gy * gy + 0.010;
                            let w_m = ((mot - 0.018) / 0.05).clamp(0.0, 1.0);
                            sum_vx += (-it * gx / g2).clamp(-1.5, 1.5) * w_m;
                            sum_vy += (-it * gy / g2).clamp(-1.5, 1.5) * w_m;
                        }
                    }
                }

                let inv64 = 1.0 / 64.0;
                let c = &mut cells[cy * GRID_W + cx];
                c.luma = sum_l * inv64;
                c.dluma = sum_dl * inv64;
                c.motion = sum_mot * inv64;
                c.vx = sum_vx * inv64;
                c.vy = sum_vy * inv64;
                c.edge = (sum_edge * inv64 * 4.5).clamp(0.0, 1.0);
                c.skin = sum_skin * inv64;
                c.fire_bright = sum_fire * inv64;
                c.env_chroma = sum_env * inv64;

                all_mot.push(c.motion);
                all_vx.push(c.vx);
                all_vy.push(c.vy);
            }
        }

        // 3. Camera-pan compensation + Micro-CNN 16x9 semantic fusion + UI/Text suppression!
        let med_mot = median_of(&mut all_mot);
        let med_vx = median_of(&mut all_vx);
        let med_vy = median_of(&mut all_vy);

        let mut ui_suppressed_cells = 0u16;
        let mut crowd_sum = 0.0f32;

        for cy in 0..GRID_H {
            for cx in 0..GRID_W {
                let c = &mut cells[cy * GRID_W + cx];
                let rel_mot = (c.motion - med_mot * 0.85).max(0.0);
                let rel_vx = c.vx - med_vx;
                let rel_vy = c.vy - med_vy;
                let rel_flow = (rel_vx * rel_vx + rel_vy * rel_vy).sqrt();

                let (cnn_person, cnn_veh, cnn_expl, cnn_crowd, cnn_ui) = if let Some(hm) = grid {
                    (
                        hm[0][cy][cx],
                        hm[1][cy][cx],
                        hm[2][cy][cx],
                        hm[3][cy][cx],
                        hm[4][cy][cx],
                    )
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0)
                };

                // UI/Text Suppression Gate (subtitles, HUD health bars, minimaps, static overlays!)
                let ui_suppress = if cnn_ui > 0.45 {
                    ui_suppressed_cells += 1;
                    (1.0 - ((cnn_ui - 0.45) / 0.40).clamp(0.0, 0.92)).max(0.08)
                } else {
                    1.0
                };

                crowd_sum += cnn_crowd;

                // Speaker / Person (CNN handles anime & dark rim-lit faces; skin reinforces live video!)
                let vertical_ok = if cy < 8 { 1.0 } else { 0.45 };
                let heur_spk = if c.skin > 0.22 {
                    ((c.skin * 1.10 + c.edge * 0.22 + (c.motion * 3.5).clamp(0.0, 0.30)) * vertical_ok)
                        .clamp(0.0, 1.0)
                } else {
                    0.0
                };
                c.s_speaker = if grid.is_some() {
                    (cnn_person * 0.78 + heur_spk * 0.42).min(1.0) * ui_suppress
                } else {
                    heur_spk
                };
                if c.s_speaker < 0.28 {
                    c.s_speaker = 0.0;
                }

                // Impact / Explosion (CNN catches both fireballs AND cyan/purple anime plasma blasts!)
                let flash_spike = (c.dluma - 0.08).max(0.0) * 3.8;
                let hot_fire = if c.fire_bright > 0.30 {
                    c.fire_bright * (0.55 + (c.motion * 4.5).min(0.65) + c.edge * 0.25)
                } else {
                    0.0
                };
                let heur_imp = (flash_spike + hot_fire).clamp(0.0, 1.0);
                c.s_impact = if grid.is_some() {
                    (cnn_expl * 0.85 + heur_imp * 0.55).min(1.0) * ui_suppress
                } else {
                    heur_imp
                };

                // Overhead (top third moving objects / jets / helicopters / canopy)
                c.s_overhead = if cy < 3 {
                    let top_act = rel_mot * 7.5 + rel_flow * 0.9 + cnn_veh * 0.45;
                    if top_act > 0.24 {
                        (top_act * ui_suppress).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                // Vehicle / Action (CNN catches dark/non-human vehicles & robots + camera-compensated flow!)
                let heur_act = rel_mot * 7.2 + rel_flow * 1.15 + if rel_mot > 0.035 { c.edge * 0.25 } else { 0.0 };
                let act_raw = if grid.is_some() {
                    (cnn_veh * 0.80 + heur_act * 0.60).min(1.0) * ui_suppress
                } else {
                    heur_act
                };
                c.s_action = if act_raw > 0.28 && c.s_impact < 0.65 {
                    act_raw.clamp(0.0, 1.0)
                } else {
                    0.0
                };

                // Crowd (concert / stadium / street / anime audience)
                c.s_crowd = if cnn_crowd > 0.42 {
                    (cnn_crowd * ui_suppress).clamp(0.0, 1.0)
                } else {
                    0.0
                };

                // AmbientEnv (wide water/foliage regions)
                c.s_env = if c.env_chroma > 0.45 && c.s_speaker < 0.28 && c.s_impact < 0.30 && ui_suppress > 0.5 {
                    c.env_chroma
                } else {
                    0.0
                };
            }
        }

        let crowd_density = (crowd_sum / (GRID_W * GRID_H) as f32 * 2.2).clamp(0.0, 1.0);

        // 4. Connected-component blob extraction per acoustic class
        let mut raw_dets = Vec::with_capacity(14);
        extract_blobs(&cells, ObjectKind::Impact, 0.44, 1, 0.03, med_vx, med_vy, &mut raw_dets);
        extract_blobs(&cells, ObjectKind::Speaker, 0.36, 2, 0.02, med_vx, med_vy, &mut raw_dets);
        extract_blobs(&cells, ObjectKind::Overhead, 0.32, 1, 0.02, med_vx, med_vy, &mut raw_dets);
        extract_blobs(&cells, ObjectKind::Action, 0.36, 2, 0.02, med_vx, med_vy, &mut raw_dets);
        extract_blobs(&cells, ObjectKind::Crowd, 0.48, 4, 0.0, med_vx, med_vy, &mut raw_dets);
        extract_blobs(&cells, ObjectKind::AmbientEnv, 0.52, 8, 0.0, med_vx, med_vy, &mut raw_dets);

        raw_dets.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        let mut filtered: Vec<RawDet> = Vec::with_capacity(MAX_TRACKED_OBJECTS);
        for d in raw_dets {
            let dup = filtered.iter().any(|ex| {
                let iou = box_iou(ex.x0, ex.y0, ex.x1, ex.y1, d.x0, d.y0, d.x1, d.y1);
                (ex.kind == d.kind && iou > 0.22)
                    || (d.kind == ObjectKind::Action
                        && matches!(ex.kind, ObjectKind::Impact | ObjectKind::Overhead)
                        && iou > 0.42)
            });
            if !dup && filtered.len() < MAX_TRACKED_OBJECTS {
                filtered.push(d);
            }
        }

        // 5. Persistent multi-frame object tracking
        self.update_tracks(&filtered);

        // 6. Audio-Visual Cross-Correlation: update lower-face micro-motion <-> vocal bursts per Speaker!
        if self.has_prev {
            self.update_speaker_av_correlation(&pix_mot, med_mot, cue);
        }

        self.prev_luma = luma;
        self.has_prev = true;

        // 7. Synthesize Smart 7.1.2 Audio Distribution Plan (with Active Speaker Verification & 120 ms Impact Gate!)
        let mut plan = self.build_audio_distribution_plan(cue, ui_suppressed_cells, crowd_density);
        plan.analyze_ms = t0.elapsed().as_secs_f32() * 1000.0;
        plan
    }

    fn update_tracks(&mut self, dets: &[RawDet]) {
        let mut used_det = vec![false; dets.len()];

        for tr in &mut self.tracks {
            let mut best_i = None;
            let mut best_cost = f32::INFINITY;
            for (i, d) in dets.iter().enumerate() {
                if used_det[i] || d.kind != tr.kind {
                    continue;
                }
                let dist = ((d.cx - tr.cx).powi(2) + (d.cy - tr.cy).powi(2)).sqrt();
                let iou = box_iou(tr.x0, tr.y0, tr.x1, tr.y1, d.x0, d.y0, d.x1, d.y1);
                if dist < 0.34 || iou > 0.12 {
                    let cost = dist - 0.35 * iou;
                    if cost < best_cost {
                        best_cost = cost;
                        best_i = Some(i);
                    }
                }
            }

            if let Some(i) = best_i {
                used_det[i] = true;
                let d = dets[i];
                let a = 0.42f32;
                let new_vx = d.cx - tr.cx;
                let new_vy = d.cy - tr.cy;
                let prev_r = tr.area.max(1e-4).sqrt();
                let cur_r = d.area.max(1e-4).sqrt();
                let dz = ((cur_r - prev_r) * 14.0).clamp(-1.0, 1.0);

                tr.x0 += (d.x0 - tr.x0) * a;
                tr.y0 += (d.y0 - tr.y0) * a;
                tr.x1 += (d.x1 - tr.x1) * a;
                tr.y1 += (d.y1 - tr.y1) * a;
                tr.cx += (d.cx - tr.cx) * a;
                tr.cy += (d.cy - tr.cy) * a;
                tr.vx = tr.vx * 0.55 + (0.65 * new_vx + 0.35 * d.vx * 0.15) * 0.45;
                tr.vy = tr.vy * 0.55 + (0.65 * new_vy + 0.35 * d.vy * 0.15) * 0.45;
                tr.depth_vel = tr.depth_vel * 0.65 + dz * 0.35;
                tr.area = tr.area * 0.60 + d.area * 0.40;
                tr.confidence = (tr.confidence * 0.55 + d.score * 0.45).clamp(0.0, 1.0);
                tr.age = tr.age.saturating_add(1);
                tr.missed = 0;
            } else {
                tr.missed = tr.missed.saturating_add(1);
                tr.confidence *= 0.72;
                tr.vx *= 0.75;
                tr.vy *= 0.75;
                tr.depth_vel *= 0.75;
            }
        }

        self.tracks.retain(|t| t.missed <= 3 && t.confidence > 0.16);
        let live_ids: Vec<u32> = self.tracks.iter().map(|t| t.id).collect();
        self.av_hist.retain(|id, _| live_ids.contains(id));

        for (i, d) in dets.iter().enumerate() {
            if !used_det[i] && self.tracks.len() < MAX_TRACKED_OBJECTS {
                let id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1).max(1);
                self.tracks.push(TrackedObject {
                    id,
                    kind: d.kind,
                    x0: d.x0,
                    y0: d.y0,
                    x1: d.x1,
                    y1: d.y1,
                    cx: d.cx,
                    cy: d.cy,
                    vx: d.vx * 0.10,
                    vy: d.vy * 0.10,
                    depth_vel: 0.0,
                    confidence: d.score,
                    area: d.area,
                    av_sync_score: 0.0,
                    is_active_speaker: false,
                    impact_gated: false,
                    age: 1,
                    missed: 0,
                });
            }
        }

        self.tracks.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    /// Measure lower-face micro-motion for every tracked Speaker and cross-correlate against Vocal bursts!
    fn update_speaker_av_correlation(&mut self, pix_mot: &[f32], med_mot: f32, cue: AudioVisualCue) {
        let vocal_present = cue.audio_active && (cue.vocal_env > 0.03 || cue.vocal_burst > 0.06);
        let v_sig = if cue.audio_active {
            (cue.vocal_burst * 0.75 + cue.vocal_env * 0.35).clamp(0.0, 1.0)
        } else {
            0.0
        };

        for tr in &mut self.tracks {
            if tr.kind != ObjectKind::Speaker {
                tr.av_sync_score = 0.0;
                tr.is_active_speaker = false;
                continue;
            }
            // Lower-face / mouth ROI: horizontal middle [22%..78%], vertical lower-middle [45%..85%]
            let bw = (tr.x1 - tr.x0).max(0.04);
            let bh = (tr.y1 - tr.y0).max(0.06);
            let mx0 = ((tr.x0 + bw * 0.22) * GPU_W as f32).floor().clamp(0.0, (GPU_W - 1) as f32) as usize;
            let mx1 = ((tr.x0 + bw * 0.78) * GPU_W as f32).ceil().clamp((mx0 + 1) as f32, GPU_W as f32) as usize;
            let my0 = ((tr.y0 + bh * 0.45) * GPU_H as f32).floor().clamp(0.0, (GPU_H - 1) as f32) as usize;
            let my1 = ((tr.y0 + bh * 0.85) * GPU_H as f32).ceil().clamp((my0 + 1) as f32, GPU_H as f32) as usize;

            let mut m_sum = 0.0f32;
            let mut m_cnt = 0u32;
            for py in my0..my1 {
                let row = py * GPU_W;
                for px in mx0..mx1 {
                    m_sum += pix_mot[row + px];
                    m_cnt += 1;
                }
            }
            // Subtract global background median motion + box translation leak so only true mouth micro-motion remains!
            let box_trans = (tr.vx * tr.vx + tr.vy * tr.vy).sqrt() * 0.35;
            let mouth_mot = if m_cnt > 0 {
                (m_sum / m_cnt as f32 - med_mot * 0.85 - box_trans).max(0.0)
            } else {
                0.0
            };

            let hist = self.av_hist.entry(tr.id).or_default();
            if cue.audio_active {
                hist.push(mouth_mot, v_sig, vocal_present);
                tr.av_sync_score = hist.correlation_score();
            } else {
                tr.av_sync_score = 0.0;
            }
        }
    }

    fn build_audio_distribution_plan(
        &mut self,
        cue: AudioVisualCue,
        ui_suppressed_cells: u16,
        crowd_density: f32,
    ) -> AudioDistributionPlan {
        // 1. Active Speaker Verification (Audio-Visual Cross-Correlation!)
        let audio_vocal_active = cue.audio_active && (cue.vocal_env > 0.03 || cue.vocal_burst > 0.06);
        let mut best_spk_idx: Option<usize> = None;
        let mut best_av = 0.0f32;
        let mut max_vocal_frames = 0u32;
        let mut spk_count = 0usize;

        for (i, obj) in self.tracks.iter_mut().enumerate() {
            obj.is_active_speaker = false;
            obj.impact_gated = false;
            if obj.kind == ObjectKind::Speaker {
                spk_count += 1;
                let vf = self.av_hist.get(&obj.id).map(|h| h.vocal_active_frames).unwrap_or(0);
                max_vocal_frames = max_vocal_frames.max(vf);
                if obj.av_sync_score > best_av {
                    best_av = obj.av_sync_score;
                    best_spk_idx = Some(i);
                }
            }
        }

        let mut verified_speaker_id = None;
        let mut voiceover_fallback = false;
        if audio_vocal_active && spk_count > 0 {
            if best_av >= 0.22 {
                if let Some(bi) = best_spk_idx {
                    self.tracks[bi].is_active_speaker = true;
                    verified_speaker_id = Some(self.tracks[bi].id);
                    self.vo_hold_frames = 0;
                }
            } else if max_vocal_frames >= 4 && best_av < 0.14 {
                // Sustained speech with ZERO lower-face correlation -> Voiceover / Off-Screen Narrator -> FC!
                voiceover_fallback = true;
                self.vo_hold_frames = 8;
            } else if self.vo_hold_frames > 0 {
                voiceover_fallback = true;
                self.vo_hold_frames = self.vo_hold_frames.saturating_sub(1);
            }
        } else if !audio_vocal_active {
            self.vo_hold_frames = self.vo_hold_frames.saturating_sub(1);
        }

        // 2. Transient-Gated Impact Routing (~120 ms Bass/Drum audio onset window!)
        let audio_allows_impact = !cue.audio_active
            || (cue.ms_since_transient <= IMPACT_TRANSIENT_GATE_MS && cue.transient_strength >= 0.16)
            || (cue.bass_drum_env >= 0.26 && cue.ms_since_transient <= 180);

        let mut spk_w_sum = 0.0f32;
        let mut spk_pan_num = 0.0f32;
        let mut spk_max_area = 0.0f32;
        let mut sfx_acc = [0.0f32; 7];
        let mut sfx_w_sum = 0.0f32;
        let mut ovh_l = 0.0f32;
        let mut ovh_r = 0.0f32;
        let mut imp_l = 0.0f32;
        let mut imp_r = 0.0f32;
        let mut impact_gated_count = 0u8;
        let mut env_area = 0.0f32;
        let mut min_x = 1.0f32;
        let mut max_x = 0.0f32;
        let mut fg_count = 0usize;

        for obj in &mut self.tracks {
            let w = obj.confidence * (0.45 + 0.55 * (obj.area * 3.5).clamp(0.15, 1.0));
            let pred_x = (obj.pan_x() + obj.vx * 2.2).clamp(-1.0, 1.0);

            match obj.kind {
                ObjectKind::Speaker => {
                    fg_count += 1;
                    min_x = min_x.min(obj.cx);
                    max_x = max_x.max(obj.cx);
                    spk_max_area = spk_max_area.max(obj.area);

                    if voiceover_fallback {
                        // Voiceover active -> do NOT pull vocals off-center!
                    } else if verified_speaker_id.is_some() {
                        // Active speaker verified -> heavily prioritize the talking speaker!
                        if obj.is_active_speaker {
                            let av_w = w * (1.2 + obj.av_sync_score * 2.0);
                            spk_w_sum += av_w;
                            spk_pan_num += pred_x * av_w;
                        }
                    } else {
                        // Visual-only fallback (no audio active yet or warming up <4 frames)
                        spk_w_sum += w;
                        spk_pan_num += pred_x * w;
                    }
                }
                ObjectKind::Action => {
                    fg_count += 1;
                    min_x = min_x.min(obj.cx);
                    max_x = max_x.max(obj.cx);
                    let vbap = vbap_7ch_from_object(pred_x, obj.cy, obj.depth_vel, obj.area);
                    for c in 0..7 {
                        sfx_acc[c] += vbap[c] * w;
                    }
                    sfx_w_sum += w;
                    if obj.cy < 0.36 {
                        let top_f = ((0.36 - obj.cy) / 0.36) * w * 0.55;
                        let r_share = (pred_x * 0.5 + 0.5).clamp(0.0, 1.0);
                        ovh_l += top_f * (1.0 - r_share);
                        ovh_r += top_f * r_share;
                    }
                }
                ObjectKind::Impact => {
                    fg_count += 1;
                    min_x = min_x.min(obj.cx);
                    max_x = max_x.max(obj.cx);
                    if audio_allows_impact {
                        let audio_scale = if cue.audio_active {
                            (0.55 + 0.55 * cue.transient_strength.max(cue.bass_drum_env)).clamp(0.45, 1.15)
                        } else {
                            1.0
                        };
                        let iw = obj.confidence
                            * (0.65 + 0.70 * obj.area.sqrt().clamp(0.15, 0.8))
                            * audio_scale;
                        let r_share = (pred_x * 0.5 + 0.5).clamp(0.0, 1.0);
                        imp_l += iw * (1.0 - r_share);
                        imp_r += iw * r_share;
                        let vbap = vbap_7ch_from_object(pred_x, obj.cy, 0.45, obj.area);
                        for c in 0..7 {
                            sfx_acc[c] += vbap[c] * iw * 1.25;
                        }
                        sfx_w_sum += iw * 1.25;
                        if obj.cy < 0.40 {
                            ovh_l += iw * 0.65 * (1.0 - r_share);
                            ovh_r += iw * 0.65 * r_share;
                        }
                    } else {
                        // Silent flash / visual cut with NO audio Bass/Drum onset in 120 ms -> GATED!
                        obj.impact_gated = true;
                        impact_gated_count = impact_gated_count.saturating_add(1);
                    }
                }
                ObjectKind::Overhead => {
                    fg_count += 1;
                    let r_share = (pred_x * 0.5 + 0.5).clamp(0.0, 1.0);
                    let ow = obj.confidence * (0.75 + 0.55 * (1.0 - obj.cy).clamp(0.0, 1.0));
                    ovh_l += ow * (1.0 - r_share);
                    ovh_r += ow * r_share;
                    sfx_acc[3] += ow * (1.0 - r_share) * 0.60;
                    sfx_acc[4] += ow * r_share * 0.60;
                    sfx_w_sum += ow * 0.45;
                }
                ObjectKind::Crowd => {
                    env_area = (env_area + obj.area * 1.15).clamp(0.0, 1.0);
                    min_x = min_x.min(obj.x0);
                    max_x = max_x.max(obj.x1);
                }
                ObjectKind::AmbientEnv => {
                    env_area = (env_area + obj.area).clamp(0.0, 1.0);
                }
            }
        }

        let target_vocal_pan = if voiceover_fallback {
            0.0 // Voiceover locks cleanly back to FC!
        } else if spk_w_sum > 0.08 {
            (spk_pan_num / spk_w_sum).clamp(-0.85, 0.85)
        } else {
            0.0
        };
        let target_vocal_intimacy = if voiceover_fallback {
            0.78 // Crisp close narrator intimacy in FC
        } else if spk_count > 0 {
            ((spk_max_area - 0.02) / 0.22).clamp(0.0, 1.0) * 0.72 + 0.22
        } else {
            0.50
        };

        let mut target_sfx = [1.0f32; 7];
        if sfx_w_sum > 0.08 {
            let norm = 1.0 / sfx_w_sum;
            for c in 0..7 {
                let steered = (sfx_acc[c] * norm * 1.65).clamp(0.50, 1.55);
                target_sfx[c] = (0.45 + 0.55 * steered).clamp(0.58, 1.48);
            }
        }

        let target_height = [
            (ovh_l * 1.45).clamp(0.0, 1.50),
            (ovh_r * 1.45).clamp(0.0, 1.50),
        ];
        let target_impact = [imp_l.clamp(0.0, 1.0), imp_r.clamp(0.0, 1.0)];

        let span = if fg_count >= 2 && max_x > min_x {
            (max_x - min_x).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let target_width = (0.35 + 0.55 * span + 0.25 * env_area + 0.30 * crowd_density).clamp(0.25, 1.0);
        let target_ambient_spread =
            if spk_count == 1 && spk_max_area > 0.18 && env_area < 0.15 && crowd_density < 0.15 {
                0.80
            } else {
                (0.95 + 0.32 * env_area + 0.20 * span + 0.28 * crowd_density).clamp(0.78, 1.40)
            };

        // Smooth temporal interpolation (faster snap back to FC on voiceover, fast attack on verified impacts)
        let vp_a = if voiceover_fallback { 0.42 } else { 0.28 };
        self.sm_vocal_pan += (target_vocal_pan - self.sm_vocal_pan) * vp_a;
        self.sm_vocal_intimacy += (target_vocal_intimacy - self.sm_vocal_intimacy) * 0.18;
        for c in 0..7 {
            self.sm_sfx_7ch[c] += (target_sfx[c] - self.sm_sfx_7ch[c]) * 0.28;
        }
        for s in 0..2 {
            let ah = if target_height[s] > self.sm_height_lr[s] { 0.36 } else { 0.18 };
            self.sm_height_lr[s] += (target_height[s] - self.sm_height_lr[s]) * ah;
            let ai = if target_impact[s] > self.sm_impact_lr[s] { 0.58 } else { 0.30 };
            self.sm_impact_lr[s] += (target_impact[s] - self.sm_impact_lr[s]) * ai;
        }
        self.sm_ambient_spread += (target_ambient_spread - self.sm_ambient_spread) * 0.16;
        self.sm_stage_width += (target_width - self.sm_stage_width) * 0.18;

        // Build clean Swiss technical summary line
        let mut parts: Vec<String> = Vec::new();
        if voiceover_fallback {
            parts.push("VO → FC".into());
        } else if verified_speaker_id.is_some() {
            let dir = if self.sm_vocal_pan < -0.12 {
                format!("L {:+.0}°", self.sm_vocal_pan * 38.0)
            } else if self.sm_vocal_pan > 0.12 {
                format!("R {:+.0}°", self.sm_vocal_pan * 38.0)
            } else {
                "FC".into()
            };
            parts.push(format!("AV-SPK {dir} ({:.0}%)", best_av * 100.0));
        } else if spk_count > 0 {
            let dir = if self.sm_vocal_pan < -0.14 {
                format!("L {:+.0}°", self.sm_vocal_pan * 38.0)
            } else if self.sm_vocal_pan > 0.14 {
                format!("R {:+.0}°", self.sm_vocal_pan * 38.0)
            } else {
                "CTR".into()
            };
            parts.push(format!("SPK {dir}"));
        }
        if self.sm_impact_lr[0].max(self.sm_impact_lr[1]) > 0.20 {
            let side = if self.sm_impact_lr[0] > self.sm_impact_lr[1] * 1.25 {
                "L"
            } else if self.sm_impact_lr[1] > self.sm_impact_lr[0] * 1.25 {
                "R"
            } else {
                "L+R"
            };
            parts.push(format!("IMP {side} [TRG]"));
        } else if impact_gated_count > 0 {
            parts.push("IMP GATED".into());
        }
        if self.sm_height_lr[0].max(self.sm_height_lr[1]) > 0.20 {
            parts.push(format!(
                "OVH {:.0}/{:.0}%",
                (self.sm_height_lr[0] * 100.0).min(150.0),
                (self.sm_height_lr[1] * 100.0).min(150.0)
            ));
        }
        let act_n = self.tracks.iter().filter(|t| t.kind == ObjectKind::Action).count();
        if act_n > 0 {
            parts.push(format!("VEH/ACT ×{act_n}"));
        }
        if crowd_density > 0.18 {
            parts.push(format!("CROWD {:.0}%", crowd_density * 100.0));
        }
        if ui_suppressed_cells > 0 {
            parts.push(format!("UI -{ui_suppressed_cells}c"));
        }
        let summary = if parts.is_empty() {
            "BALANCED STAGE · NO ISOLATED OBJECTS".into()
        } else {
            parts.join("  ·  ")
        };

        AudioDistributionPlan {
            objects: self.tracks.clone(),
            vocal_pan: self.sm_vocal_pan,
            vocal_intimacy: self.sm_vocal_intimacy,
            sfx_7ch: self.sm_sfx_7ch,
            height_lr: self.sm_height_lr,
            impact_lr: self.sm_impact_lr,
            ambient_spread: self.sm_ambient_spread,
            voiceover_fallback,
            verified_speaker_id,
            ui_suppressed_cells,
            impact_gated_count,
            crowd_density,
            stage_width: self.sm_stage_width,
            summary,
            analyze_ms: 0.0,
        }
    }
}

fn vbap_7ch_from_object(pan_x: f32, cy: f32, depth_vel: f32, area: f32) -> [f32; 7] {
    let px = pan_x.clamp(-1.0, 1.0);
    let r = (px * 0.5 + 0.5).clamp(0.0, 1.0);
    let l = 1.0 - r;
    let center_f = (1.0 - px.abs()).powf(1.3);
    let edge_f = px.abs().powf(1.2);
    let close_f = (area.sqrt() * 1.4 + depth_vel * 0.35 + (cy - 0.35) * 0.20).clamp(0.15, 1.0);
    let rear_f = (1.0 - close_f * 0.72).clamp(0.18, 0.92);

    [
        (l * (0.70 + 0.45 * close_f)).clamp(0.15, 1.45),
        (r * (0.70 + 0.45 * close_f)).clamp(0.15, 1.45),
        (center_f * (0.65 + 0.45 * close_f)).clamp(0.12, 1.35),
        (l * (0.35 + 0.85 * edge_f + 0.20 * rear_f)).clamp(0.12, 1.50),
        (r * (0.35 + 0.85 * edge_f + 0.20 * rear_f)).clamp(0.12, 1.50),
        (l * (0.20 + 0.65 * rear_f)).clamp(0.10, 1.25),
        (r * (0.20 + 0.65 * rear_f)).clamp(0.10, 1.25),
    ]
}

fn cell_score(c: &CellFeat, kind: ObjectKind) -> f32 {
    match kind {
        ObjectKind::Speaker => c.s_speaker,
        ObjectKind::Action => c.s_action,
        ObjectKind::Impact => c.s_impact,
        ObjectKind::Overhead => c.s_overhead,
        ObjectKind::Crowd => c.s_crowd,
        ObjectKind::AmbientEnv => c.s_env,
    }
}

fn extract_blobs(
    cells: &[CellFeat; GRID_W * GRID_H],
    kind: ObjectKind,
    thresh: f32,
    min_cells: usize,
    pad: f32,
    med_vx: f32,
    med_vy: f32,
    out: &mut Vec<RawDet>,
) {
    let mut visited = [false; GRID_W * GRID_H];
    let mut stack = Vec::with_capacity(32);

    for sy in 0..GRID_H {
        for sx in 0..GRID_W {
            let s_idx = sy * GRID_W + sx;
            if visited[s_idx] || cell_score(&cells[s_idx], kind) < thresh {
                continue;
            }
            visited[s_idx] = true;
            stack.clear();
            stack.push((sx, sy));

            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut cnt = 0usize;
            let mut w_sum = 0.0f32;
            let mut cx_num = 0.0f32;
            let mut cy_num = 0.0f32;
            let mut vx_sum = 0.0f32;
            let mut vy_sum = 0.0f32;
            let mut max_sc = 0.0f32;

            while let Some((x, y)) = stack.pop() {
                let c = &cells[y * GRID_W + x];
                let sc = cell_score(c, kind);
                cnt += 1;
                w_sum += sc;
                max_sc = max_sc.max(sc);
                cx_num += ((x as f32 + 0.5) / GRID_W as f32) * sc;
                cy_num += ((y as f32 + 0.5) / GRID_H as f32) * sc;
                vx_sum += (c.vx - med_vx) * sc;
                vy_sum += (c.vy - med_vy) * sc;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);

                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx >= 0 && nx < GRID_W as i32 && ny >= 0 && ny < GRID_H as i32 {
                            let ni = (ny as usize) * GRID_W + (nx as usize);
                            if !visited[ni] && cell_score(&cells[ni], kind) >= thresh * 0.72 {
                                visited[ni] = true;
                                stack.push((nx as usize, ny as usize));
                            }
                        }
                    }
                }
            }

            if cnt >= min_cells && w_sum > 1e-4 {
                let x0 = (min_x as f32 / GRID_W as f32 - pad).clamp(0.0, 0.98);
                let y0 = (min_y as f32 / GRID_H as f32 - pad).clamp(0.0, 0.98);
                let x1 = ((max_x + 1) as f32 / GRID_W as f32 + pad).clamp(x0 + 0.04, 1.0);
                let y1 = ((max_y + 1) as f32 / GRID_H as f32 + pad).clamp(y0 + 0.04, 1.0);
                let mean_sc = w_sum / cnt as f32;
                let area = cnt as f32 / (GRID_W * GRID_H) as f32;
                let score = (0.55 * mean_sc + 0.45 * max_sc).clamp(0.0, 1.0);

                out.push(RawDet {
                    kind,
                    x0,
                    y0,
                    x1,
                    y1,
                    cx: (cx_num / w_sum).clamp(0.0, 1.0),
                    cy: (cy_num / w_sum).clamp(0.0, 1.0),
                    vx: (vx_sum / w_sum).clamp(-1.5, 1.5),
                    vy: (vy_sum / w_sum).clamp(-1.5, 1.5),
                    score,
                    area,
                });
            }
        }
    }
}

fn box_iou(ax0: f32, ay0: f32, ax1: f32, ay1: f32, bx0: f32, by0: f32, bx1: f32, by1: f32) -> f32 {
    let ix0 = ax0.max(bx0);
    let iy0 = ay0.max(by0);
    let ix1 = ax1.min(bx1);
    let iy1 = ay1.min(by1);
    let iw = (ix1 - ix0).max(0.0);
    let ih = (iy1 - iy0).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let a = (ax1 - ax0).max(0.0) * (ay1 - ay0).max(0.0);
    let b = (bx1 - bx0).max(0.0) * (by1 - by0).max(0.0);
    inter / (a + b - inter + 1e-6)
}

fn median_of(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[v.len() / 2]
}

/// Comprehensive v3.1 `--bench` self-test verifying:
/// 1. Dual-Speaker AV Cross-Correlation (picks talking Right speaker over silent Left speaker!)
/// 2. Voiceover Fallback to FC (static on-screen speaker + vocal bursts -> centers to FC!)
/// 3. Transient-Gated Impact PASS (explosion + Bass/Drum onset 40 ms ago -> fires localized R surge!)
/// 4. Transient-Gated Impact BLOCKED (silent bright flash 500 ms after transient -> 0.0 surge!)
/// 5. Micro-CNN Anime/Dark Scene + UI/Text Subtitle Suppression (`ch4` blocks false boxes!)
/// 6. Top-Left Overhead directional `.2` Atmos (`HL > HR`)
/// 7. Right-side moving Vehicle/Action (`FR + SR > FL + SL`)
pub fn self_test_vision_objects() -> String {
    let make_rgba = |f: &dyn Fn(usize, usize) -> (u8, u8, u8)| -> Vec<u8> {
        let mut buf = vec![0u8; GPU_W * GPU_H * 4];
        for y in 0..GPU_H {
            for x in 0..GPU_W {
                let (r, g, b) = f(x, y);
                let i = (y * GPU_W + x) * 4;
                buf[i] = r;
                buf[i + 1] = g;
                buf[i + 2] = b;
                buf[i + 3] = 255;
            }
        }
        buf
    };

    let run_cnn = |curr: &[u8], prev: Option<&[u8]>, buf_a: &mut [f32], buf_b: &mut [f32]| -> GridHeatmap {
        let mut x0 = vec![0.0f32; GPU_W * GPU_H * 4];
        for i in 0..(GPU_W * GPU_H) {
            let r = curr[i * 4] as f32 / 255.0;
            let g = curr[i * 4 + 1] as f32 / 255.0;
            let b = curr[i * 4 + 2] as f32 / 255.0;
            let l0 = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let mot = if let Some(p) = prev {
                let pr = p[i * 4] as f32 / 255.0;
                let pg = p[i * 4 + 1] as f32 / 255.0;
                let pb = p[i * 4 + 2] as f32 / 255.0;
                (l0 - (0.2126 * pr + 0.7152 * pg + 0.0722 * pb)).abs()
            } else {
                0.0
            };
            x0[i * 4] = r;
            x0[i * 4 + 1] = g;
            x0[i * 4 + 2] = b;
            x0[i * 4 + 3] = mot;
        }
        VisionGridWeights::global().infer_cpu(&x0, buf_a, buf_b)
    };

    let mut buf_a = vec![0.0f32; 36 * 64 * 24];
    let mut buf_b = vec![0.0f32; 18 * 32 * 48];
    let mut pass = 0u32;
    let mut tot_ms = 0.0f32;
    let mut runs = 0u32;

    // 1. Dual-Speaker AV Sync: Left speaker static, Right speaker mouth modulates in sync with Vocal bursts!
    let mut eng = VisionObjectEngine::new();
    let two_spk = |mouth_r_open: bool| -> Vec<u8> {
        make_rgba(&|x, y| {
            let in_l = (12..40).contains(&x) && (14..52).contains(&y);
            let in_r = (88..116).contains(&x) && (14..52).contains(&y);
            if in_l {
                if (22..30).contains(&x) && (36..42).contains(&y) { (125, 76, 62) } else { (216, 166, 132) }
            } else if in_r {
                let mouth = (96..108).contains(&x) && (34..44).contains(&y);
                if mouth {
                    if mouth_r_open { (58, 28, 26) } else { (216, 166, 132) }
                } else {
                    (216, 166, 132)
                }
            } else {
                (22, 26, 34)
            }
        })
    };
    let f_closed = two_spk(false);
    let f_open = two_spk(true);
    let mut plan_av = AudioDistributionPlan::default();
    let mut prev_f: Option<&[u8]> = None;
    for step in 0..10 {
        let talking = step % 2 == 1;
        let cur = if talking { &f_open } else { &f_closed };
        let hm = run_cnn(cur, prev_f, &mut buf_a, &mut buf_b);
        let cue = AudioVisualCue {
            audio_active: true,
            vocal_env: if talking { 0.45 } else { 0.06 },
            vocal_burst: if talking { 0.72 } else { 0.02 },
            bass_drum_env: 0.05,
            transient_strength: 0.0,
            ms_since_transient: 800,
        };
        plan_av = eng.analyze_rgba128(cur, Some(&hm), cue);
        prev_f = Some(cur);
        tot_ms += plan_av.analyze_ms;
        runs += 1;
    }
    if plan_av.vocal_pan > 0.20 && plan_av.verified_speaker_id.is_some() && !plan_av.voiceover_fallback {
        pass += 1;
    }

    // 2. Voiceover Fallback: Left speaker completely static while vocal bursts play -> must return to FC!
    eng.reset();
    let static_l = make_rgba(&|x, y| {
        if (12..42).contains(&x) && (14..52).contains(&y) { (214, 164, 132) } else { (24, 28, 34) }
    });
    let hm_vo = run_cnn(&static_l, Some(&static_l), &mut buf_a, &mut buf_b);
    let mut plan_vo = AudioDistributionPlan::default();
    for step in 0..8 {
        let cue = AudioVisualCue {
            audio_active: true,
            vocal_env: 0.42,
            vocal_burst: if step % 2 == 1 { 0.68 } else { 0.05 },
            bass_drum_env: 0.05,
            transient_strength: 0.0,
            ms_since_transient: 900,
        };
        plan_vo = eng.analyze_rgba128(&static_l, Some(&hm_vo), cue);
        tot_ms += plan_vo.analyze_ms;
        runs += 1;
    }
    if plan_vo.voiceover_fallback && plan_vo.vocal_pan.abs() < 0.14 {
        pass += 1;
    }

    // 3. Transient-Gated Impact PASS (explosion + Bass/Drum onset 40 ms ago)
    eng.reset();
    let dark_bg = make_rgba(&|_, _| (16, 18, 22));
    let expl_r = make_rgba(&|x, y| {
        if (86..120).contains(&x) && (18..54).contains(&y) { (254, 172, 36) } else { (16, 18, 22) }
    });
    let hm_bg = run_cnn(&dark_bg, None, &mut buf_a, &mut buf_b);
    let hm_ex = run_cnn(&expl_r, Some(&dark_bg), &mut buf_a, &mut buf_b);
    let cue_hit = AudioVisualCue {
        audio_active: true,
        vocal_env: 0.02,
        vocal_burst: 0.0,
        bass_drum_env: 0.55,
        transient_strength: 0.78,
        ms_since_transient: 40,
    };
    let _ = eng.analyze_rgba128(&dark_bg, Some(&hm_bg), cue_hit);
    let plan_hit = eng.analyze_rgba128(&expl_r, Some(&hm_ex), cue_hit);
    tot_ms += plan_hit.analyze_ms;
    runs += 1;
    if plan_hit.impact_lr[1] > 0.25 && plan_hit.impact_lr[1] > plan_hit.impact_lr[0] + 0.15 {
        pass += 1;
    }

    // 4. Transient-Gated Impact BLOCKED (silent white/bright flash 500 ms after last transient -> 0.0 surge!)
    eng.reset();
    let cue_silent = AudioVisualCue {
        audio_active: true,
        vocal_env: 0.02,
        vocal_burst: 0.0,
        bass_drum_env: 0.02,
        transient_strength: 0.02,
        ms_since_transient: 500,
    };
    let _ = eng.analyze_rgba128(&dark_bg, Some(&hm_bg), cue_silent);
    let plan_blk = eng.analyze_rgba128(&expl_r, Some(&hm_ex), cue_silent);
    tot_ms += plan_blk.analyze_ms;
    runs += 1;
    if plan_blk.impact_lr[1] < 0.05 && plan_blk.impact_gated_count > 0 {
        pass += 1;
    }

    // 5. Micro-CNN UI/Text Subtitle Suppression check!
    eng.reset();
    let sub_frame = make_rgba(&|x, y| {
        if (58..66).contains(&y) && (18..110).contains(&x) {
            if x % 2 == 0 { (245, 245, 245) } else { (16, 16, 18) }
        } else {
            (28, 32, 40)
        }
    });
    let hm_sub = run_cnn(&sub_frame, Some(&sub_frame), &mut buf_a, &mut buf_b);
    let plan_sub = eng.analyze_rgba128(&sub_frame, Some(&hm_sub), AudioVisualCue::default());
    tot_ms += plan_sub.analyze_ms;
    runs += 1;
    if plan_sub.ui_suppressed_cells > 0 {
        pass += 1;
    }

    // 6. Top-Left Overhead flying object -> Atmos HL > HR
    eng.reset();
    let ovh_a = make_rgba(&|x, y| {
        if (10..34).contains(&x) && (2..16).contains(&y) { (225, 228, 232) } else { (18, 20, 24) }
    });
    let ovh_b = make_rgba(&|x, y| {
        if (16..40).contains(&x) && (2..16).contains(&y) { (230, 232, 236) } else { (18, 20, 24) }
    });
    let mut plan_ovh = AudioDistributionPlan::default();
    let mut po_prev: Option<&[u8]> = None;
    for step in 0..5 {
        let cur = if step % 2 == 0 { &ovh_a } else { &ovh_b };
        let hm = run_cnn(cur, po_prev, &mut buf_a, &mut buf_b);
        plan_ovh = eng.analyze_rgba128(cur, Some(&hm), AudioVisualCue::default());
        po_prev = Some(cur);
        tot_ms += plan_ovh.analyze_ms;
        runs += 1;
    }
    if plan_ovh.height_lr[0] > plan_ovh.height_lr[1] + 0.15 {
        pass += 1;
    }

    // 7. Right-side moving dark vehicle/action -> SFX FR+SR > FL+SL
    eng.reset();
    let act_a = make_rgba(&|x, y| {
        if (86..114).contains(&x) && (28..48).contains(&y) { (190, 198, 208) } else { (20, 22, 26) }
    });
    let act_b = make_rgba(&|x, y| {
        if (92..120).contains(&x) && (28..48).contains(&y) { (196, 204, 214) } else { (20, 22, 26) }
    });
    let mut plan_act = AudioDistributionPlan::default();
    let mut pa_prev: Option<&[u8]> = None;
    for step in 0..5 {
        let cur = if step % 2 == 0 { &act_a } else { &act_b };
        let hm = run_cnn(cur, pa_prev, &mut buf_a, &mut buf_b);
        plan_act = eng.analyze_rgba128(cur, Some(&hm), AudioVisualCue::default());
        pa_prev = Some(cur);
        tot_ms += plan_act.analyze_ms;
        runs += 1;
    }
    let right_sfx = plan_act.sfx_7ch[1] + plan_act.sfx_7ch[4];
    let left_sfx = plan_act.sfx_7ch[0] + plan_act.sfx_7ch[3];
    if right_sfx > left_sfx + 0.15 {
        pass += 1;
    }

    let avg_ms = tot_ms / (runs.max(1) as f32);
    format!(
        "VISION v3.1 AV-SYNC + MICRO-CNN        : {pass}/7 PASS ({avg_ms:.3} ms track) | AV-SPK pan={:+.2} | VO→FC={:+.2} | IMP hit/gate={:.2}/{:.2} | UI -{}c {}",
        plan_av.vocal_pan,
        plan_vo.vocal_pan,
        plan_hit.impact_lr[1],
        plan_blk.impact_lr[1],
        plan_sub.ui_suppressed_cells,
        if pass == 7 { "[PASS]" } else { "[CHECK]" }
    )
}
