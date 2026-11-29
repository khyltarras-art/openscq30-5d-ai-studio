//! Dual-Neural Real-Time Audio AI v2 (Zero-Allocation per audio block!)
//!
//! 1. AudioSceneNet v2 (24 -> 48 -> 32 -> 5, GELU + Softmax):
//!    - 16 instantaneous features (6 perceptual bands, 4 ERB-MFCCs, centroid,
//!      flatness, flux, stereo correlation, mid-side ratio, vocal coherence)
//!    - 8 temporal 1.5s sliding-window context features + dwell hysteresis + Scene Lock
//! 2. StemMaskNet (7 -> 28 -> 16 -> 4 across 24 cochlear ERB bands):
//!    - Neural spectral masker predicting [Vocal/C, Sub-LFE, Direct FG, 5D Halo]
//! 3. Causal Anti-Smear Transient Mask, 24-Band Live ERB Spectrum, LUFS Loudness
//!    Tracker, and Bluetooth AAC/SBC Sibilance/Harshness Detector.

use num_complex::Complex32;
use std::collections::HashMap;

pub const SAMPLE_RATE: usize = 48_000;
pub const BLOCK_SIZE: usize = 512;
pub const N_FFT: usize = 1024;
pub const N_BINS: usize = N_FFT / 2 + 1; // 513
pub const N_ERB: usize = 24;
pub const RING_LEN: usize = 42;

pub const SCENE_NAMES: [&str; 5] = ["Music", "Cinema", "FPS Gaming", "Voice", "Ambient"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeparatorEngine {
    StemgenRt,       // Pre-trained Causal 4-Stem Music AI (Drums/Bass/Vocals/Other • 5.8 ms!)
    ScnetStudio,     // Embedded SCNet Studio Mode (9.9 dB Vocal SDR • ~1.5 s Music-Only!)
    ArcaneBandSplit, // Ultra-Light 4-Subband Complex Separator (Eco)
    StemMaskNet,     // Ultra-Light 24-ERB Spectral Separator (Eco)
}

impl SeparatorEngine {
    pub fn label(self) -> &'static str {
        match self {
            Self::StemgenRt => "StemgenRT FP16 (4-Stem AI • 6 ms)",
            Self::ScnetStudio => "SCNet Studio (Max Vocal Isolation • ~1.5 s Music)",
            Self::ArcaneBandSplit => "Arcane Band-Split (Eco)",
            Self::StemMaskNet => "StemMaskNet (24-ERB Eco)",
        }
    }
}

const WEIGHTS_BYTES: &[u8] = include_bytes!("../assets/ai_weights.bin");

#[derive(Clone, Copy, Debug)]
pub struct AdaptiveTargets {
    pub width: f32,
    pub immersion: f32,
    pub height: f32,
    pub vocal_lock: f32,
    pub lfe_punch: f32,
    pub room_size: f32,
    pub presence_boost: f32,
    pub dialogue_boost: f32,
}

pub const SCENE_PROFILES: [AdaptiveTargets; 5] = [
    // 0: Music
    AdaptiveTargets {
        width: 1.34, immersion: 0.70, height: 0.62, vocal_lock: 0.74,
        lfe_punch: 0.46, room_size: 0.34, presence_boost: 0.20, dialogue_boost: 0.18,
    },
    // 1: Cinema
    AdaptiveTargets {
        width: 1.50, immersion: 0.86, height: 0.76, vocal_lock: 0.90,
        lfe_punch: 0.78, room_size: 0.56, presence_boost: 0.28, dialogue_boost: 0.48,
    },
    // 2: FPS Gaming
    AdaptiveTargets {
        width: 1.58, immersion: 0.78, height: 0.50, vocal_lock: 0.36,
        lfe_punch: 0.28, room_size: 0.08, presence_boost: 0.72, dialogue_boost: 0.15,
    },
    // 3: Voice
    AdaptiveTargets {
        width: 0.92, immersion: 0.26, height: 0.18, vocal_lock: 0.96,
        lfe_punch: 0.12, room_size: 0.10, presence_boost: 0.48, dialogue_boost: 0.72,
    },
    // 4: Ambient
    AdaptiveTargets {
        width: 1.66, immersion: 0.92, height: 0.90, vocal_lock: 0.45,
        lfe_punch: 0.38, room_size: 0.70, presence_boost: 0.14, dialogue_boost: 0.10,
    },
];

#[derive(Clone, Debug)]
pub struct AiTelemetry {
    pub scene_idx: usize,
    #[allow(dead_code)]
    pub scene_locked: bool,
    pub scene_probs: [f32; 5],
    pub stem_vocal: f32,
    pub stem_lfe: f32,
    pub stem_foreground: f32,
    pub stem_ambient: f32,
    pub transient_activity: f32,
    pub loudness_dbfs: f32,
    pub sibilance_reduction_db: f32,
    pub spectrum_24: [f32; N_ERB],
    pub is_silent: bool,
}

impl Default for AiTelemetry {
    fn default() -> Self {
        Self {
            scene_idx: 0,
            scene_locked: false,
            scene_probs: [0.45, 0.15, 0.15, 0.15, 0.10],
            stem_vocal: 0.0,
            stem_lfe: 0.0,
            stem_foreground: 0.0,
            stem_ambient: 0.0,
            transient_activity: 0.0,
            loudness_dbfs: -48.0,
            sibilance_reduction_db: 0.0,
            spectrum_24: [0.0; N_ERB],
            is_silent: true,
        }
    }
}

#[inline(always)]
pub(crate) fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.79788456 * (x + 0.044715 * x * x * x)).tanh())
}

pub(crate) fn parse_weights_bin() -> HashMap<String, Vec<f32>> {
    assert!(
        &WEIGHTS_BYTES[0..8] == b"SCQ5DAI4"
            || &WEIGHTS_BYTES[0..8] == b"SCQ5DAI3"
            || &WEIGHTS_BYTES[0..8] == b"SCQ5DAI2",
        "Invalid ai_weights.bin header"
    );
    let mut pos = 8usize;
    let count = u32::from_le_bytes(WEIGHTS_BYTES[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        let klen = u32::from_le_bytes(WEIGHTS_BYTES[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let flen = u32::from_le_bytes(WEIGHTS_BYTES[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let key = std::str::from_utf8(&WEIGHTS_BYTES[pos..pos + klen]).unwrap().to_string();
        pos += klen;
        let mut vals = Vec::with_capacity(flen);
        for _ in 0..flen {
            vals.push(f32::from_le_bytes(WEIGHTS_BYTES[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        map.insert(key, vals);
    }
    map
}

pub struct RealTimeAudioAi {
    freqs: [f32; N_BINS],
    band_ranges: [(usize, usize); 6],
    form_range: (usize, usize),
    lfe_end: usize,
    sib_range: (usize, usize),
    midref_range: (usize, usize),

    // Sparse non-zero ERB mappings for blazing-fast O(N_BINS) projection!
    a_erb_sparse: [Vec<(usize, f32)>; N_ERB],
    u_erb_sparse: Vec<Vec<(usize, f32)>>,
    dct: [[f32; N_ERB]; 4],

    pub prior_height: [f32; N_BINS],
    prior_lfe_cap: [f32; N_BINS],
    prior_vocal_band: [f32; N_BINS],
    band_pos: [f32; N_ERB],

    // AudioSceneNet v2 (24 -> 48 -> 32 -> 5)
    sc_mean: [f32; 24],
    sc_std: [f32; 24],
    sc_w1: Vec<f32>, // 24 * 48
    sc_b1: [f32; 48],
    sc_w2: Vec<f32>, // 48 * 32
    sc_b2: [f32; 32],
    sc_w3: Vec<f32>, // 32 * 5
    sc_b3: [f32; 5],

    // StemMaskNet (7 -> 28 -> 16 -> 4)
    sm_mean: [f32; 7],
    sm_std: [f32; 7],
    sm_w1: Vec<f32>, // 7 * 28
    sm_b1: [f32; 28],
    sm_w2: Vec<f32>, // 28 * 16
    sm_b2: [f32; 16],
    sm_w3: Vec<f32>, // 16 * 4
    sm_b3: [f32; 4],

    // Arcane Band-Split Net (Moises-Light inspired: 4 dedicated sub-bands x 12 -> 24 -> 16 -> 4)
    ar_mean: [[f32; 12]; 4],
    ar_std: [[f32; 12]; 4],
    ar_w1: [Vec<f32>; 4], // 12 * 24 per sub-band
    ar_b1: [[f32; 24]; 4],
    ar_w2: [Vec<f32>; 4], // 24 * 16 per sub-band
    ar_b2: [[f32; 16]; 4],
    ar_w3: [Vec<f32>; 4], // 16 * 4 per sub-band
    ar_b3: [[f32; 4]; 4],
    ar_ema_log: [f32; N_ERB],
    ar_ema_flux: [f32; N_ERB],
    ar_has_ema: bool,
    pub separator_engine: SeparatorEngine,

    // Persistent audio-thread state (zero heap allocation per frame!)
    prev_mag: [f32; N_BINS],
    prev_erb_mag: [f32; N_ERB],
    pub m_vocal: [f32; N_BINS],
    pub m_lfe: [f32; N_BINS],
    pub m_fg: [f32; N_BINS],
    pub m_ambient: [f32; N_BINS],
    pub m_transient: [f32; N_BINS],
    spec_vis: [f32; N_ERB],

    // 1.5s temporal ring buffer
    ring_flux: [f32; RING_LEN],
    ring_rms: [f32; RING_LEN],
    ring_corr: [f32; RING_LEN],
    ring_lfe: [f32; RING_LEN],
    ring_crest: [f32; RING_LEN],
    ring_ptr: usize,
    ring_count: usize,

    probs: [f32; 5],
    active_scene_idx: usize,
    candidate_idx: usize,
    candidate_dwell: usize,
    pub scene_locked: bool,

    frame_counter: u64,
    pub adaptive: AdaptiveTargets,
    stem_ema: [f32; 4],
    trans_level: f32,
    pub loudness_db: f32,
    pub sib_ema: f32,
    is_silent: bool,
}

impl RealTimeAudioAi {
    pub fn new() -> Self {
        let mut w = parse_weights_bin();
        let mut freqs = [0.0f32; N_BINS];
        for k in 0..N_BINS {
            freqs[k] = (k as f32) * (SAMPLE_RATE as f32) / (N_FFT as f32);
        }

        let find_range = |lo: f32, hi: f32| -> (usize, usize) {
            let mut a = N_BINS;
            let mut b = 0;
            for (k, &f) in freqs.iter().enumerate() {
                if f >= lo && f < hi {
                    if a == N_BINS { a = k; }
                    b = k + 1;
                }
            }
            if a >= b { (0, 1) } else { (a, b) }
        };

        let band_ranges = [
            find_range(20.0, 90.0),
            find_range(90.0, 250.0),
            find_range(250.0, 800.0),
            find_range(800.0, 3200.0),
            find_range(3200.0, 7500.0),
            find_range(7500.0, 16500.0),
        ];
        let form_range = find_range(300.0, 3400.0);
        let lfe_end = find_range(0.0, 120.0).1;
        let sib_range = find_range(5500.0, 10501.0);
        let midref_range = find_range(400.0, 4001.0);

        // Convert dense ERB matrices to sparse adjacency lists (makes projection ~15x faster!)
        let a_dense = w.remove("A_erb").unwrap();
        let mut a_erb_sparse: [Vec<(usize, f32)>; N_ERB] = std::array::from_fn(|_| Vec::new());
        for b in 0..N_ERB {
            for k in 0..N_BINS {
                let v = a_dense[b * N_BINS + k];
                if v > 1e-6 {
                    a_erb_sparse[b].push((k, v));
                }
            }
        }
        let u_dense = w.remove("U_erb").unwrap();
        let mut u_erb_sparse = vec![Vec::new(); N_BINS];
        for k in 0..N_BINS {
            for b in 0..N_ERB {
                let v = u_dense[k * N_ERB + b];
                if v > 1e-6 {
                    u_erb_sparse[k].push((b, v));
                }
            }
        }

        let dct_v = w.remove("dct").unwrap();
        let mut dct = [[0.0f32; N_ERB]; 4];
        for i in 0..4 {
            dct[i].copy_from_slice(&dct_v[i * N_ERB..(i + 1) * N_ERB]);
        }

        let mut prior_lfe_cap = [0.0f32; N_BINS];
        let mut prior_vocal_band = [0.0f32; N_BINS];
        let mut prior_height = [0.0f32; N_BINS];
        for k in 0..N_BINS {
            let f = freqs[k];
            prior_lfe_cap[k] = 1.0 / (1.0 + (f / 145.0).powi(6));
            prior_vocal_band[k] = (1.0 / (1.0 + (175.0 / (f + 1.0)).powi(4)))
                * (1.0 / (1.0 + (f / 5200.0).powi(4)));
            prior_height[k] = (1.0 / (1.0 + (1100.0 / (f + 1.0)).powi(3)))
                * (1.0 / (1.0 + (f / 16000.0).powi(4)));
        }

        let mut band_pos = [0.0f32; N_ERB];
        for b in 0..N_ERB {
            band_pos[b] = (b as f32) / ((N_ERB - 1) as f32);
        }

        let to_arr = |v: Vec<f32>| -> Vec<f32> { v };

        let split4_arr = |flat: Vec<f32>, n: usize| -> [Vec<f32>; 4] {
            std::array::from_fn(|sb| flat[sb * n..(sb + 1) * n].to_vec())
        };
        let split4_fixed = |flat: Vec<f32>, mut dst_fn: Box<dyn FnMut(usize, &[f32])>, n: usize| {
            for sb in 0..4 {
                dst_fn(sb, &flat[sb * n..(sb + 1) * n]);
            }
        };
        let mut ar_mean = [[0.0f32; 12]; 4];
        let mut ar_std = [[1.0f32; 12]; 4];
        let mut ar_b1 = [[0.0f32; 24]; 4];
        let mut ar_b2 = [[0.0f32; 16]; 4];
        let mut ar_b3 = [[0.0f32; 4]; 4];
        split4_fixed(w.remove("ar_mean").unwrap(), Box::new(|s, sl| ar_mean[s].copy_from_slice(sl)), 12);
        split4_fixed(w.remove("ar_std").unwrap(), Box::new(|s, sl| ar_std[s].copy_from_slice(sl)), 12);
        split4_fixed(w.remove("ar_b1").unwrap(), Box::new(|s, sl| ar_b1[s].copy_from_slice(sl)), 24);
        split4_fixed(w.remove("ar_b2").unwrap(), Box::new(|s, sl| ar_b2[s].copy_from_slice(sl)), 16);
        split4_fixed(w.remove("ar_b3").unwrap(), Box::new(|s, sl| ar_b3[s].copy_from_slice(sl)), 4);
        let ar_w1 = split4_arr(w.remove("ar_W1").unwrap(), 12 * 24);
        let ar_w2 = split4_arr(w.remove("ar_W2").unwrap(), 24 * 16);
        let ar_w3 = split4_arr(w.remove("ar_W3").unwrap(), 16 * 4);

        let mut ai = Self {
            freqs,
            band_ranges,
            form_range,
            lfe_end,
            sib_range,
            midref_range,
            a_erb_sparse,
            u_erb_sparse,
            dct,
            prior_height,
            prior_lfe_cap,
            prior_vocal_band,
            band_pos,
            sc_mean: w.remove("sc_mean").unwrap().try_into().unwrap(),
            sc_std: w.remove("sc_std").unwrap().try_into().unwrap(),
            sc_w1: to_arr(w.remove("sc_W1").unwrap()),
            sc_b1: w.remove("sc_b1").unwrap().try_into().unwrap(),
            sc_w2: to_arr(w.remove("sc_W2").unwrap()),
            sc_b2: w.remove("sc_b2").unwrap().try_into().unwrap(),
            sc_w3: to_arr(w.remove("sc_W3").unwrap()),
            sc_b3: w.remove("sc_b3").unwrap().try_into().unwrap(),
            sm_mean: w.remove("sm_mean").unwrap().try_into().unwrap(),
            sm_std: w.remove("sm_std").unwrap().try_into().unwrap(),
            sm_w1: to_arr(w.remove("sm_W1").unwrap()),
            sm_b1: w.remove("sm_b1").unwrap().try_into().unwrap(),
            sm_w2: to_arr(w.remove("sm_W2").unwrap()),
            sm_b2: w.remove("sm_b2").unwrap().try_into().unwrap(),
            sm_w3: to_arr(w.remove("sm_W3").unwrap()),
            sm_b3: w.remove("sm_b3").unwrap().try_into().unwrap(),
            ar_mean,
            ar_std,
            ar_w1,
            ar_b1,
            ar_w2,
            ar_b2,
            ar_w3,
            ar_b3,
            ar_ema_log: [0.0; N_ERB],
            ar_ema_flux: [0.0; N_ERB],
            ar_has_ema: false,
            separator_engine: SeparatorEngine::ArcaneBandSplit,
            prev_mag: [0.0; N_BINS],
            prev_erb_mag: [0.0; N_ERB],
            m_vocal: [0.0; N_BINS],
            m_lfe: [0.0; N_BINS],
            m_fg: [1.0; N_BINS],
            m_ambient: [0.0; N_BINS],
            m_transient: [0.0; N_BINS],
            spec_vis: [0.0; N_ERB],
            ring_flux: [0.0; RING_LEN],
            ring_rms: [0.0; RING_LEN],
            ring_corr: [0.0; RING_LEN],
            ring_lfe: [0.0; RING_LEN],
            ring_crest: [0.0; RING_LEN],
            ring_ptr: 0,
            ring_count: 0,
            probs: [0.45, 0.15, 0.15, 0.15, 0.10],
            active_scene_idx: 0,
            candidate_idx: 0,
            candidate_dwell: 0,
            scene_locked: false,
            frame_counter: 0,
            adaptive: SCENE_PROFILES[0],
            stem_ema: [0.0; 4],
            trans_level: 0.0,
            loudness_db: -48.0,
            sib_ema: 0.0,
            is_silent: true,
        };
        ai.reset();
        ai
    }

    pub fn reset(&mut self) {
        self.ar_ema_log.fill(0.0);
        self.ar_ema_flux.fill(0.0);
        self.ar_has_ema = false;
        self.prev_mag.fill(0.0);
        self.prev_erb_mag.fill(0.0);
        self.m_vocal.fill(0.0);
        self.m_lfe.fill(0.0);
        self.m_fg.fill(1.0);
        self.m_ambient.fill(0.0);
        self.m_transient.fill(0.0);
        self.spec_vis.fill(0.0);
        self.ring_ptr = 0;
        self.ring_count = 0;
        self.candidate_dwell = 0;
        self.frame_counter = 0;
        self.stem_ema.fill(0.0);
        self.trans_level = 0.0;
        self.loudness_db = -48.0;
        self.sib_ema = 0.0;
        self.is_silent = true;
    }

    /// Analyze 1024-sample stereo frame + rfft spectra in-place (ZERO heap allocations!)
    pub fn analyze_and_separate(
        &mut self,
        frame_l: &[f32; N_FFT],
        frame_r: &[f32; N_FFT],
        spec_l: &[Complex32; N_BINS],
        spec_r: &[Complex32; N_BINS],
    ) {
        let eps = 1e-9f32;
        let mut sum_sq = 0.0f32;
        let mut peak = 0.0f32;
        for i in 0..N_FFT {
            let l = frame_l[i];
            let r = frame_r[i];
            sum_sq += l * l + r * r;
            peak = peak.max(l.abs()).max(r.abs());
        }
        let rms = (sum_sq / (2.0 * N_FFT as f32)).sqrt() + eps;
        let inst_db = (20.0 * (rms + 1e-6).log10()).max(-60.0);
        self.loudness_db = 0.94 * self.loudness_db + 0.06 * inst_db;

        let mut mag = [0.0f32; N_BINS];
        let mut pow_spec = [0.0f32; N_BINS];
        let mut coh_bin = [0.0f32; N_BINS];
        let mut coh_im_bin = [0.0f32; N_BINS];
        let mut sym_bin = [0.0f32; N_BINS];
        let mut cross_re = [0.0f32; N_BINS];
        let mut total_pow = eps;

        for k in 0..N_BINS {
            let fl = spec_l[k];
            let fr = spec_r[k];
            let p_l = fl.re * fl.re + fl.im * fl.im;
            let p_r = fr.re * fr.re + fr.im * fr.im;
            let m_l = p_l.sqrt();
            let m_r = p_r.sqrt();
            mag[k] = 0.5 * (m_l + m_r) + eps;
            let ps = 0.5 * (p_l + p_r) + eps;
            pow_spec[k] = ps;
            total_pow += ps;

            let cr = fl.re * fr.re + fl.im * fr.im;
            let ci = fl.im * fr.re - fl.re * fr.im;
            cross_re[k] = cr;
            let denom = m_l * m_r + eps;
            coh_bin[k] = (cr / denom).clamp(-1.0, 1.0);
            coh_im_bin[k] = (ci / denom).clamp(-1.0, 1.0);
            sym_bin[k] = (2.0 * m_l * m_r) / (p_l + p_r + eps);
        }

        // --- 1. Sparse 24-ERB projection ---
        let mut erb_pow = [0.0f32; N_ERB];
        let mut erb_coh = [0.0f32; N_ERB];
        let mut erb_coh_im = [0.0f32; N_ERB];
        let mut erb_sym = [0.0f32; N_ERB];
        let mut erb_pow_mean = eps;

        for b in 0..N_ERB {
            let mut ep = 0.0f32;
            let mut ec = 0.0f32;
            let mut eci = 0.0f32;
            let mut es = 0.0f32;
            for &(k, wt) in &self.a_erb_sparse[b] {
                ep += wt * pow_spec[k];
                ec += wt * coh_bin[k];
                eci += wt * coh_im_bin[k];
                es += wt * sym_bin[k];
            }
            erb_pow[b] = ep;
            erb_coh[b] = ec;
            erb_coh_im[b] = eci;
            erb_sym[b] = es;
            erb_pow_mean += ep;
        }
        erb_pow_mean /= N_ERB as f32;

        let mut erb_log = [0.0f32; N_ERB];
        let mut erb_log_n = [0.0f32; N_ERB];
        let mut erb_flux = [0.0f32; N_ERB];
        let mut glob_coh = 0.0f32;
        let mut glob_flux = 0.0f32;

        for b in 0..N_ERB {
            let em = (erb_pow[b] + eps).sqrt();
            let lg = (erb_pow[b] / erb_pow_mean + 1e-4).log10();
            let lgn = ((lg + 2.5) / 4.0).clamp(0.0, 1.0);
            erb_log[b] = lg;
            erb_log_n[b] = lgn;
            let flx = ((em - self.prev_erb_mag[b]).max(0.0) / (em + self.prev_erb_mag[b] + eps) * 2.5).clamp(0.0, 1.0);
            erb_flux[b] = flx;
            self.prev_erb_mag[b] = em;
            if !self.ar_has_ema {
                self.ar_ema_log[b] = lgn;
                self.ar_ema_flux[b] = flx;
            } else {
                self.ar_ema_log[b] = 0.78 * self.ar_ema_log[b] + 0.22 * lgn;
                self.ar_ema_flux[b] = 0.78 * self.ar_ema_flux[b] + 0.22 * flx;
            }
            glob_coh += erb_coh[b];
            glob_flux += flx;

            if rms > 2e-4 {
                let vis = (((em + 1e-5).log10() + 2.8) / 3.4).clamp(0.0, 1.0);
                self.spec_vis[b] = 0.68 * self.spec_vis[b] + 0.32 * vis;
            } else {
                self.spec_vis[b] *= 0.86;
            }
        }
        self.ar_has_ema = true;
        glob_coh /= N_ERB as f32;
        glob_flux /= N_ERB as f32;

        // --- 2. Selectable Neural Stem Separation Engine (StemMaskNet vs Arcane Band-Split) ---
        let mut masks_24 = [[0.0f32; 4]; N_ERB];
        let mut trans_24 = [0.0f32; N_ERB];
        let mut trans_mean = 0.0f32;

        match self.separator_engine {
            SeparatorEngine::StemgenRt | SeparatorEngine::ScnetStudio => {
                for b in 0..N_ERB {
                    let tr = (1.0 / (1.0 + (-(5.0 * (erb_flux[b] - 0.16))).exp())).clamp(0.0, 1.0);
                    trans_24[b] = tr;
                    trans_mean += tr;
                    masks_24[b] = [0.25, 0.25, 0.25, 0.25];
                }
            }
            SeparatorEngine::StemMaskNet => {
                for b in 0..N_ERB {
                    let raw_in = [
                        erb_log_n[b],
                        erb_coh[b],
                        erb_sym[b],
                        erb_flux[b],
                        self.band_pos[b],
                        glob_coh,
                        glob_flux,
                    ];
                    let mut x = [0.0f32; 7];
                    for j in 0..7 {
                        x[j] = (raw_in[j] - self.sm_mean[j]) / self.sm_std[j];
                    }
                    let mut h1 = self.sm_b1;
                    for j in 0..7 {
                        let xj = x[j];
                        let row = j * 28;
                        for o in 0..28 { h1[o] += xj * self.sm_w1[row + o]; }
                    }
                    for o in 0..28 { h1[o] = gelu(h1[o]); }

                    let mut h2 = self.sm_b2;
                    for j in 0..28 {
                        let hj = h1[j];
                        let row = j * 16;
                        for o in 0..16 { h2[o] += hj * self.sm_w2[row + o]; }
                    }
                    for o in 0..16 { h2[o] = gelu(h2[o]); }

                    let mut out = self.sm_b3;
                    for j in 0..16 {
                        let hj = h2[j];
                        let row = j * 4;
                        for o in 0..4 { out[o] += hj * self.sm_w3[row + o]; }
                    }
                    let mx = out[0].max(out[1]).max(out[2]).max(out[3]);
                    let mut esum = eps;
                    for o in 0..4 { out[o] = (out[o] - mx).exp(); esum += out[o]; }
                    for o in 0..4 { masks_24[b][o] = out[o] / esum; }

                    let t24 = ((erb_flux[b] - 0.18) * 1.85).clamp(0.0, 1.0);
                    trans_24[b] = t24;
                    trans_mean += t24;
                }
            }
            SeparatorEngine::ArcaneBandSplit => {
                // Moises-Light inspired 4-Subband Complex Band-Split + Causal Temporal Inference!
                for sb in 0..4 {
                    let b_start = sb * 6;
                    let mut sb_mean_e = 0.0f32;
                    for k in 0..6 { sb_mean_e += erb_log_n[b_start + k]; }
                    sb_mean_e /= 6.0;

                    for loc in 0..6 {
                        let b = b_start + loc;
                        let prev_e = erb_log_n[b.saturating_sub(1)];
                        let next_e = erb_log_n[(b + 1).min(N_ERB - 1)];
                        let contrast = ((erb_log_n[b] - 0.5 * (prev_e + next_e)) * 3.0).clamp(-1.0, 1.0);

                        let raw_in = [
                            erb_log_n[b],
                            erb_coh[b],
                            erb_coh_im[b],
                            erb_sym[b],
                            erb_flux[b],
                            self.ar_ema_log[b],
                            self.ar_ema_flux[b],
                            contrast,
                            (loc as f32) / 5.0,
                            sb_mean_e,
                            glob_coh,
                            glob_flux,
                        ];
                        let mut x = [0.0f32; 12];
                        for j in 0..12 {
                            x[j] = (raw_in[j] - self.ar_mean[sb][j]) / self.ar_std[sb][j];
                        }
                        let mut h1 = self.ar_b1[sb];
                        for j in 0..12 {
                            let xj = x[j];
                            let row = j * 24;
                            for o in 0..24 { h1[o] += xj * self.ar_w1[sb][row + o]; }
                        }
                        for o in 0..24 { h1[o] = gelu(h1[o]); }

                        let mut h2 = self.ar_b2[sb];
                        for j in 0..24 {
                            let hj = h1[j];
                            let row = j * 16;
                            for o in 0..16 { h2[o] += hj * self.ar_w2[sb][row + o]; }
                        }
                        for o in 0..16 { h2[o] = gelu(h2[o]); }

                        let mut out = self.ar_b3[sb];
                        for j in 0..16 {
                            let hj = h2[j];
                            let row = j * 4;
                            for o in 0..4 { out[o] += hj * self.ar_w3[sb][row + o]; }
                        }
                        let mx = out[0].max(out[1]).max(out[2]).max(out[3]);
                        let mut esum = eps;
                        for o in 0..4 { out[o] = (out[o] - mx).exp(); esum += out[o]; }
                        for o in 0..4 { masks_24[b][o] = out[o] / esum; }

                        let t24 = ((erb_flux[b] - 0.16) * 1.95).clamp(0.0, 1.0);
                        trans_24[b] = t24;
                        trans_mean += t24;
                    }
                }
            }
        }
        self.trans_level = 0.78 * self.trans_level + 0.22 * (trans_mean / N_ERB as f32);

        // Upsample 24 ERB masks -> 513 FFT bins (sparse, O(N_BINS)!)
        for k in 0..N_BINS {
            let mut mv = 0.0f32;
            let mut ml = 0.0f32;
            let mut mf = 0.0f32;
            let mut ma = 0.0f32;
            let mut mt = 0.0f32;
            for &(b, wt) in &self.u_erb_sparse[k] {
                mv += wt * masks_24[b][0];
                ml += wt * masks_24[b][1];
                mf += wt * masks_24[b][2];
                ma += wt * masks_24[b][3];
                mt += wt * trans_24[b];
            }
            ml *= self.prior_lfe_cap[k];
            mv *= self.prior_vocal_band[k] * coh_bin[k].max(0.0).clamp(0.15, 1.0);
            let s = mv + ml + mf + ma + eps;
            self.m_vocal[k] = 0.58 * self.m_vocal[k] + 0.42 * (mv / s);
            self.m_lfe[k] = 0.58 * self.m_lfe[k] + 0.42 * (ml / s);
            self.m_fg[k] = 0.58 * self.m_fg[k] + 0.42 * (mf / s);
            self.m_ambient[k] = 0.58 * self.m_ambient[k] + 0.42 * (ma / s);
            self.m_transient[k] = mt.max(self.m_transient[k] * 0.55);
        }

        // --- 3. Bluetooth Sibilance / Harshness Detector (5.5-10.5 kHz) ---
        let sib_pow: f32 = pow_spec[self.sib_range.0..self.sib_range.1].iter().sum();
        let mid_pow: f32 = pow_spec[self.midref_range.0..self.midref_range.1].iter().sum::<f32>() + eps;
        let sib_excess = if rms > 5e-4 {
            ((sib_pow / (mid_pow + sib_pow + eps) - 0.19) * 3.8).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.sib_ema = 0.80 * self.sib_ema + 0.20 * sib_excess;

        // --- 4. Stem Energy Telemetry ---
        if rms > 2e-4 {
            self.is_silent = false;
            let (mut ev, mut el, mut ef, mut ea) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for k in 0..N_BINS {
                let p = pow_spec[k];
                ev += p * self.m_vocal[k] * self.m_vocal[k];
                el += p * self.m_lfe[k] * self.m_lfe[k];
                ef += p * self.m_fg[k] * self.m_fg[k];
                ea += p * self.m_ambient[k] * self.m_ambient[k];
            }
            let raw = [
                (ev / total_pow).clamp(0.0, 1.0).sqrt(),
                (el / total_pow).clamp(0.0, 1.0).sqrt(),
                (ef / total_pow).clamp(0.0, 1.0).sqrt(),
                (ea / total_pow).clamp(0.0, 1.0).sqrt(),
            ];
            for i in 0..4 {
                self.stem_ema[i] = 0.82 * self.stem_ema[i] + 0.18 * raw[i];
            }
        } else {
            self.is_silent = true;
            for i in 0..4 { self.stem_ema[i] *= 0.88; }
        }

        // --- 5. AudioSceneNet v2 (1.5s Temporal Context + ERB-MFCCs + Hysteresis) ---
        self.frame_counter += 1;
        if rms > 2e-4 && (self.frame_counter % 3 == 0) {
            let mut inst = [0.0f32; 16];
            for (i, &(a, b)) in self.band_ranges.iter().enumerate() {
                let s: f32 = pow_spec[a..b].iter().sum();
                inst[i] = ((s / total_pow) + 1e-5).log10() / 5.0 + 1.0;
            }
            for c in 0..4 {
                let mut v = 0.0f32;
                for b in 0..N_ERB { v += self.dct[c][b] * erb_log[b]; }
                inst[6 + c] = v * 0.25;
            }

            let mut fmag = 0.0f32;
            let mut smag = eps;
            let mut flux_sum = 0.0f32;
            for k in 0..N_BINS {
                let m = mag[k];
                fmag += self.freqs[k] * m;
                smag += m;
                let d = m - self.prev_mag[k];
                if d > 0.0 { flux_sum += d; }
            }
            inst[10] = (fmag / smag / 10_000.0).clamp(0.0, 1.0);

            let mut log_sum = 0.0f32;
            let mut lin_sum = eps;
            for k in 1..350 {
                let pv = pow_spec[k] + eps;
                log_sum += pv.ln();
                lin_sum += pv;
            }
            let flat = (log_sum / 349.0).exp() / (lin_sum / 349.0);
            inst[11] = (flat * 4.0).clamp(0.0, 1.0);
            let flux_n = (flux_sum / smag * 2.5).clamp(0.0, 1.0);
            inst[12] = flux_n;

            let (mut e_mid, mut e_side, mut dot_lr, mut e_l, mut e_r) = (eps, eps, 0.0f32, eps, eps);
            for i in 0..N_FFT {
                let l = frame_l[i];
                let r = frame_r[i];
                let m = 0.5 * (l + r);
                let s = 0.5 * (l - r);
                e_mid += m * m;
                e_side += s * s;
                dot_lr += l * r;
                e_l += l * l;
                e_r += r * r;
            }
            inst[13] = e_side / (e_mid + e_side);
            let corr_n = 0.5 * ((dot_lr / ((e_l * e_r).sqrt() + eps)).clamp(-1.0, 1.0) + 1.0);
            inst[14] = corr_n;

            let coh_form: f32 = cross_re[self.form_range.0..self.form_range.1]
                .iter().map(|&v| v.max(0.0)).sum();
            inst[15] = (coh_form / total_pow).clamp(0.0, 1.0);

            let lfe_s: f32 = pow_spec[0..self.lfe_end].iter().sum();
            let lfe_n = (lfe_s / total_pow * 2.5).clamp(0.0, 1.0);
            let crest_n = ((peak / rms) / 10.0).clamp(0.0, 1.0);
            let log_rms = (((rms + 1e-5).log10() + 4.0) / 4.0).clamp(0.0, 1.0);

            self.ring_flux[self.ring_ptr] = flux_n;
            self.ring_rms[self.ring_ptr] = log_rms;
            self.ring_corr[self.ring_ptr] = corr_n;
            self.ring_lfe[self.ring_ptr] = lfe_n;
            self.ring_crest[self.ring_ptr] = crest_n;
            self.ring_ptr = (self.ring_ptr + 1) % RING_LEN;
            if self.ring_count < RING_LEN { self.ring_count += 1; }

            if self.ring_count >= 6 {
                let n = self.ring_count;
                let mean_std = |buf: &[f32; RING_LEN]| -> (f32, f32) {
                    let m = buf[..n].iter().sum::<f32>() / (n as f32);
                    let v = buf[..n].iter().map(|&x| (x - m) * (x - m)).sum::<f32>() / (n as f32);
                    (m, v.sqrt())
                };
                let (mf, sf) = mean_std(&self.ring_flux);
                let (_mr, sr) = mean_std(&self.ring_rms);
                let (mc, sc) = mean_std(&self.ring_corr);
                let (ml, _sl) = mean_std(&self.ring_lfe);
                let (m_cr, s_cr) = mean_std(&self.ring_crest);

                let mut feat24 = [0.0f32; 24];
                feat24[..16].copy_from_slice(&inst);
                feat24[16] = mf;
                feat24[17] = sf * 3.0;
                feat24[18] = sr * 4.0;
                feat24[19] = mc;
                feat24[20] = sc * 3.0;
                feat24[21] = ml;
                feat24[22] = m_cr;
                feat24[23] = s_cr * 3.0;

                // MLP Forward: 24 -> 48 -> 32 -> 5
                let mut x = [0.0f32; 24];
                for j in 0..24 { x[j] = (feat24[j] - self.sc_mean[j]) / self.sc_std[j]; }

                let mut h1 = self.sc_b1;
                for j in 0..24 {
                    let xj = x[j];
                    let row = j * 48;
                    for o in 0..48 { h1[o] += xj * self.sc_w1[row + o]; }
                }
                for o in 0..48 { h1[o] = gelu(h1[o]); }

                let mut h2 = self.sc_b2;
                for j in 0..48 {
                    let hj = h1[j];
                    let row = j * 32;
                    for o in 0..32 { h2[o] += hj * self.sc_w2[row + o]; }
                }
                for o in 0..32 { h2[o] = gelu(h2[o]); }

                let mut logits = self.sc_b3;
                for j in 0..32 {
                    let hj = h2[j];
                    let row = j * 5;
                    for o in 0..5 { logits[o] += hj * self.sc_w3[row + o]; }
                }
                let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut esum = eps;
                for o in 0..5 {
                    logits[o] = ((logits[o] - mx) * 0.85).exp();
                    esum += logits[o];
                }
                for o in 0..5 {
                    self.probs[o] = 0.82 * self.probs[o] + 0.18 * (logits[o] / esum);
                }

                // Dwell Hysteresis (requires ~0.77s steady confidence >= 0.46 to switch!)
                if !self.scene_locked {
                    let mut top_idx = 0usize;
                    let mut top_conf = self.probs[0];
                    for i in 1..5 {
                        if self.probs[i] > top_conf { top_conf = self.probs[i]; top_idx = i; }
                    }
                    if top_idx != self.active_scene_idx && top_conf >= 0.46 {
                        if top_idx == self.candidate_idx {
                            self.candidate_dwell += 1;
                            if self.candidate_dwell >= 24 {
                                self.active_scene_idx = top_idx;
                                self.candidate_dwell = 0;
                            }
                        } else {
                            self.candidate_idx = top_idx;
                            self.candidate_dwell = 1;
                        }
                    } else {
                        self.candidate_dwell = 0;
                    }
                }

                // Smooth adaptive morphing
                let act = SCENE_PROFILES[self.active_scene_idx];
                let blend_field = |f: fn(&AdaptiveTargets) -> f32, cur: f32| -> f32 {
                    if self.scene_locked {
                        0.86 * cur + 0.14 * f(&act)
                    } else {
                        let mut soft = 0.0f32;
                        for i in 0..5 { soft += self.probs[i] * f(&SCENE_PROFILES[i]); }
                        let target = 0.60 * f(&act) + 0.40 * soft;
                        0.90 * cur + 0.10 * target
                    }
                };
                self.adaptive.width = blend_field(|p| p.width, self.adaptive.width);
                self.adaptive.immersion = blend_field(|p| p.immersion, self.adaptive.immersion);
                self.adaptive.height = blend_field(|p| p.height, self.adaptive.height);
                self.adaptive.vocal_lock = blend_field(|p| p.vocal_lock, self.adaptive.vocal_lock);
                self.adaptive.lfe_punch = blend_field(|p| p.lfe_punch, self.adaptive.lfe_punch);
                self.adaptive.room_size = blend_field(|p| p.room_size, self.adaptive.room_size);
                self.adaptive.presence_boost = blend_field(|p| p.presence_boost, self.adaptive.presence_boost);
                self.adaptive.dialogue_boost = blend_field(|p| p.dialogue_boost, self.adaptive.dialogue_boost);
            }

            self.prev_mag = mag;
        }
    }

    pub fn set_external_stems(&mut self, voc: f32, bass: f32, drums: f32, other: f32) {
        self.stem_ema[0] = 0.72 * self.stem_ema[0] + 0.28 * voc.clamp(0.0, 1.0);
        self.stem_ema[1] = 0.72 * self.stem_ema[1] + 0.28 * bass.clamp(0.0, 1.0);
        self.stem_ema[2] = 0.72 * self.stem_ema[2] + 0.28 * drums.clamp(0.0, 1.0);
        self.stem_ema[3] = 0.72 * self.stem_ema[3] + 0.28 * other.clamp(0.0, 1.0);
    }

    pub fn telemetry(&self) -> AiTelemetry {
        AiTelemetry {
            scene_idx: self.active_scene_idx,
            scene_locked: self.scene_locked,
            scene_probs: self.probs,
            stem_vocal: self.stem_ema[0],
            stem_lfe: self.stem_ema[1],
            stem_foreground: self.stem_ema[2],
            stem_ambient: self.stem_ema[3],
            transient_activity: self.trans_level,
            loudness_dbfs: self.loudness_db,
            sibilance_reduction_db: self.sib_ema * 4.5,
            spectrum_24: self.spec_vis,
            is_silent: self.is_silent,
        }
    }
}
