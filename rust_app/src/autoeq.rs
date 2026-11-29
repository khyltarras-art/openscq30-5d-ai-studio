//! Built-In AutoEq Catalog (342+ Headphones & IEMs from jaakkopasanen/AutoEq, MIT)
//! + Custom `squig.link` / EqualizerAPO Parametric `.txt` Importer + Preamp Headroom Guard.
//!
//! Works across BOTH:
//! - Tab 1 (`hrtf_vss.rs`): exact frequency-domain magnitude response (`eval_freq_response_bins`)
//!   folded directly into the zero-overhead UPOLS HRIR filter bank!
//! - Tab 2 (`video_mode.rs`): real-time cascaded stereo RBJ biquads (`AutoEqBiquadChain`) with
//!   click-free crossfading and automatic `preamp_db` headroom compensation!

use crate::audio_ai::SAMPLE_RATE;
use std::f32::consts::PI;
use std::path::Path;
use std::sync::OnceLock;

const AUTOEQ_DB_BYTES: &[u8] = include_bytes!("../assets/autoeq_db.bin");

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PeqFilterKind {
    Peaking,   // PK (0)
    LowShelf,  // LSC / LS (1)
    HighShelf, // HSC / HS (2)
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct PeqBand {
    pub kind: PeqFilterKind,
    pub freq_hz: f32,
    pub q: f32,
    pub gain_db: f32,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AutoEqProfile {
    pub name: String,
    pub source: String,
    pub preamp_db: f32,
    pub filters: Vec<PeqBand>,
}

impl Default for AutoEqProfile {
    fn default() -> Self {
        autoeq_catalog()
            .first()
            .cloned()
            .unwrap_or_else(|| Self {
                name: "Soundcore R50i NC / P30i (Studio HRTF Flat)".into(),
                source: "OpenSCQ30 Measured".into(),
                preamp_db: -2.2,
                filters: vec![
                    PeqBand { kind: PeqFilterKind::Peaking, freq_hz: 115.0, q: 0.9, gain_db: -2.8 },
                    PeqBand { kind: PeqFilterKind::Peaking, freq_hz: 280.0, q: 1.0, gain_db: -1.2 },
                    PeqBand { kind: PeqFilterKind::Peaking, freq_hz: 3100.0, q: 1.2, gain_db: 2.0 },
                    PeqBand { kind: PeqFilterKind::Peaking, freq_hz: 8800.0, q: 1.8, gain_db: 1.8 },
                ],
            })
    }
}

/// Normalized RBJ Biquad coefficients (`a0 = 1.0`).
#[derive(Clone, Copy, Debug)]
pub struct BiquadCoeffs {
    pub b0: f32,
    pub b1: f32,
    pub b2: f32,
    pub a1: f32,
    pub a2: f32,
}

impl BiquadCoeffs {
    pub const IDENTITY: Self = Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0 };

    pub fn from_band(band: PeqBand, fs: f32) -> Self {
        let fc = band.freq_hz.clamp(15.0, fs * 0.46);
        let q = band.q.clamp(0.1, 25.0);
        let gain_db = band.gain_db.clamp(-24.0, 24.0);
        if gain_db.abs() < 0.01 {
            return Self::IDENTITY;
        }
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let cos_w = w0.cos();
        let sin_w = w0.sin();
        let alpha = sin_w / (2.0 * q);

        let (b0, b1, b2, a0, a1, a2) = match band.kind {
            PeqFilterKind::Peaking => (
                1.0 + alpha * a,
                -2.0 * cos_w,
                1.0 - alpha * a,
                1.0 + alpha / a,
                -2.0 * cos_w,
                1.0 - alpha / a,
            ),
            PeqFilterKind::LowShelf => {
                let two_sa = 2.0 * a.sqrt() * alpha;
                (
                    a * ((a + 1.0) - (a - 1.0) * cos_w + two_sa),
                    2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w),
                    a * ((a + 1.0) - (a - 1.0) * cos_w - two_sa),
                    (a + 1.0) + (a - 1.0) * cos_w + two_sa,
                    -2.0 * ((a - 1.0) + (a + 1.0) * cos_w),
                    (a + 1.0) + (a - 1.0) * cos_w - two_sa,
                )
            }
            PeqFilterKind::HighShelf => {
                let two_sa = 2.0 * a.sqrt() * alpha;
                (
                    a * ((a + 1.0) + (a - 1.0) * cos_w + two_sa),
                    -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w),
                    a * ((a + 1.0) + (a - 1.0) * cos_w - two_sa),
                    (a + 1.0) - (a - 1.0) * cos_w + two_sa,
                    2.0 * ((a - 1.0) - (a + 1.0) * cos_w),
                    (a + 1.0) - (a - 1.0) * cos_w - two_sa,
                )
            }
        };
        let inv_a0 = 1.0 / a0.max(1e-12);
        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
        }
    }

    /// Exact digital magnitude response `|H(e^{j w})|` at angular frequency `w = 2*pi*f/fs`.
    #[inline]
    pub fn mag_at_omega(&self, w: f32) -> f32 {
        let cw1 = w.cos();
        let sw1 = -w.sin();
        let cw2 = (2.0 * w).cos();
        let sw2 = -(2.0 * w).sin();
        let nr = self.b0 + self.b1 * cw1 + self.b2 * cw2;
        let ni = self.b1 * sw1 + self.b2 * sw2;
        let dr = 1.0 + self.a1 * cw1 + self.a2 * cw2;
        let di = self.a1 * sw1 + self.a2 * sw2;
        let num = nr * nr + ni * ni;
        let den = (dr * dr + di * di).max(1e-24);
        (num / den).sqrt()
    }
}

impl AutoEqProfile {
    /// Compute safe headroom-guarded preamp in dB: honors declared `preamp_db` AND guarantees
    /// peak gain across 20 Hz..20 kHz never exceeds `+0.5 dB` (zero digital clipping!).
    pub fn safe_preamp_db(&self) -> f32 {
        let fs = SAMPLE_RATE as f32;
        let coeffs: Vec<BiquadCoeffs> = self.filters.iter().map(|&b| BiquadCoeffs::from_band(b, fs)).collect();
        let mut peak_mag = 1.0f32;
        for i in 0..128 {
            // Log-spaced probe from 20 Hz to 20 kHz
            let f = 20.0 * (1000.0f32).powf(i as f32 / 127.0);
            let w = 2.0 * PI * f / fs;
            let mut m = 1.0f32;
            for c in &coeffs {
                m *= c.mag_at_omega(w);
            }
            if m > peak_mag {
                peak_mag = m;
            }
        }
        let auto_preamp = -(20.0 * peak_mag.log10()).max(0.0);
        self.preamp_db.min(auto_preamp).clamp(-18.0, 0.0)
    }

    /// Evaluate linear magnitude gain across `n_bins` FFT bins (`0 .. fs/2`) for zero-overhead
    /// frequency-domain folding inside `hrtf_vss.rs` (includes safe headroom preamp!).
    pub fn eval_fft_bins(&self, n_bins: usize, fs: f32) -> Vec<f32> {
        let coeffs: Vec<BiquadCoeffs> = self.filters.iter().map(|&b| BiquadCoeffs::from_band(b, fs)).collect();
        let preamp_lin = 10.0f32.powf(self.safe_preamp_db() / 20.0);
        let n_fft = ((n_bins - 1) * 2).max(2) as f32;
        let mut out = vec![preamp_lin; n_bins];
        for k in 0..n_bins {
            let f = (k as f32) * fs / n_fft;
            let w = 2.0 * PI * f / fs;
            let mut m = preamp_lin;
            for c in &coeffs {
                m *= c.mag_at_omega(w);
            }
            out[k] = m.clamp(0.12, 3.0);
        }
        out
    }

    /// EqualizerAPO / `squig.link` export text preview.
    #[allow(dead_code)]
    pub fn to_apo_text(&self) -> String {
        let mut s = format!("# {} ({})\nPreamp: {:.1} dB\n", self.name, self.source, self.safe_preamp_db());
        for (i, b) in self.filters.iter().enumerate() {
            let k = match b.kind {
                PeqFilterKind::Peaking => "PK",
                PeqFilterKind::LowShelf => "LSC",
                PeqFilterKind::HighShelf => "HSC",
            };
            s.push_str(&format!(
                "Filter {}: ON {} Fc {:.0} Hz Gain {:+.1} dB Q {:.2}\n",
                i + 1, k, b.freq_hz, b.gain_db, b.q
            ));
        }
        s
    }
}

/// Real-time stereo cascaded Transposed Direct Form II biquad chain (up to 12 bands, zero allocs!).
#[derive(Clone, Debug)]
pub struct AutoEqBiquadChain {
    n_bands: usize,
    coeffs: [BiquadCoeffs; 12],
    z1_l: [f32; 12],
    z2_l: [f32; 12],
    z1_r: [f32; 12],
    z2_r: [f32; 12],
    preamp_lin: f32,
    mix_smooth: f32,
    pub loaded_signature: String,
}

impl AutoEqBiquadChain {
    pub fn new() -> Self {
        let mut s = Self {
            n_bands: 0,
            coeffs: [BiquadCoeffs::IDENTITY; 12],
            z1_l: [0.0; 12],
            z2_l: [0.0; 12],
            z1_r: [0.0; 12],
            z2_r: [0.0; 12],
            preamp_lin: 1.0,
            mix_smooth: 0.0,
            loaded_signature: String::new(),
        };
        s.load_profile(&AutoEqProfile::default());
        s
    }

    pub fn load_profile(&mut self, prof: &AutoEqProfile) {
        let fs = SAMPLE_RATE as f32;
        let n = prof.filters.len().min(12);
        self.n_bands = n;
        for i in 0..n {
            self.coeffs[i] = BiquadCoeffs::from_band(prof.filters[i], fs);
        }
        for i in n..12 {
            self.coeffs[i] = BiquadCoeffs::IDENTITY;
        }
        self.preamp_lin = 10.0f32.powf(prof.safe_preamp_db() / 20.0);
        self.loaded_signature = format!("{}:{}:{:.2}", prof.name, n, prof.preamp_db);
    }

    #[allow(dead_code)]
    pub fn reset_state(&mut self) {
        self.z1_l = [0.0; 12];
        self.z2_l = [0.0; 12];
        self.z1_r = [0.0; 12];
        self.z2_r = [0.0; 12];
    }

    /// Click-free stereo sample processing with smooth ~15 ms enable/bypass crossfade!
    #[inline]
    pub fn process_sample(&mut self, l: f32, r: f32, enabled: bool) -> (f32, f32) {
        let target = if enabled && self.n_bands > 0 { 1.0f32 } else { 0.0f32 };
        // ~15 ms exponential ramp @ 48 kHz
        self.mix_smooth += (target - self.mix_smooth) * 0.004;
        if self.mix_smooth < 1e-4 && target == 0.0 {
            return (l, r);
        }
        let mut xl = l * self.preamp_lin;
        let mut xr = r * self.preamp_lin;
        for i in 0..self.n_bands {
            let c = self.coeffs[i];
            let yl = c.b0 * xl + self.z1_l[i];
            self.z1_l[i] = c.b1 * xl - c.a1 * yl + self.z2_l[i];
            self.z2_l[i] = c.b2 * xl - c.a2 * yl;
            xl = yl;

            let yr = c.b0 * xr + self.z1_r[i];
            self.z1_r[i] = c.b1 * xr - c.a1 * yr + self.z2_r[i];
            self.z2_r[i] = c.b2 * xr - c.a2 * yr;
            xr = yr;
        }
        let m = self.mix_smooth;
        (l + (xl - l) * m, r + (xr - r) * m)
    }
}

/// Parse the embedded `AEQDB001` binary catalog once and cache in memory (`~55 KB`, 342 profiles!).
pub fn autoeq_catalog() -> &'static [AutoEqProfile] {
    static CATALOG: OnceLock<Vec<AutoEqProfile>> = OnceLock::new();
    CATALOG.get_or_init(|| parse_autoeq_db(AUTOEQ_DB_BYTES))
}

fn parse_autoeq_db(bytes: &[u8]) -> Vec<AutoEqProfile> {
    if bytes.len() < 12 || &bytes[0..8] != b"AEQDB001" {
        return vec![AutoEqProfile::default()];
    }
    let mut off = 8usize;
    let count = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as usize;
    off += 4;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if off + 9 > bytes.len() { break; }
        let nlen = u16::from_le_bytes([bytes[off], bytes[off + 1]]) as usize;
        let slen = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]) as usize;
        let preamp_db = f32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
        let nf = bytes[off + 8] as usize;
        off += 9;
        if off + nlen + slen + nf * 13 > bytes.len() { break; }
        let name = String::from_utf8_lossy(&bytes[off..off + nlen]).into_owned();
        off += nlen;
        let source = String::from_utf8_lossy(&bytes[off..off + slen]).into_owned();
        off += slen;
        let mut filters = Vec::with_capacity(nf);
        for _ in 0..nf {
            let k = bytes[off];
            let freq_hz = f32::from_le_bytes([bytes[off + 1], bytes[off + 2], bytes[off + 3], bytes[off + 4]]);
            let q = f32::from_le_bytes([bytes[off + 5], bytes[off + 6], bytes[off + 7], bytes[off + 8]]);
            let gain_db = f32::from_le_bytes([bytes[off + 9], bytes[off + 10], bytes[off + 11], bytes[off + 12]]);
            off += 13;
            let kind = match k {
                1 => PeqFilterKind::LowShelf,
                2 => PeqFilterKind::HighShelf,
                _ => PeqFilterKind::Peaking,
            };
            filters.push(PeqBand { kind, freq_hz, q, gain_db });
        }
        out.push(AutoEqProfile { name, source, preamp_db, filters });
    }
    if out.is_empty() {
        out.push(AutoEqProfile::default());
    }
    out
}

/// Find a profile by exact name (or fuzzy substring fallback).
pub fn find_autoeq_by_name(name: &str) -> Option<AutoEqProfile> {
    let cat = autoeq_catalog();
    if let Some(p) = cat.iter().find(|p| p.name.eq_ignore_ascii_case(name)) {
        return Some(p.clone());
    }
    let low = name.to_lowercase();
    cat.iter().find(|p| p.name.to_lowercase().contains(&low)).cloned()
}

/// Search catalog with space-separated multi-token fuzzy matching (e.g. `"sony xm4"`, `"moondrop chu"`).
pub fn search_autoeq(query: &str, max_results: usize) -> Vec<usize> {
    let cat = autoeq_catalog();
    let tokens: Vec<String> = query
        .split_whitespace()
        .map(|s| s.to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        return (0..cat.len().min(max_results)).collect();
    }
    let mut hits = Vec::new();
    for (idx, p) in cat.iter().enumerate() {
        let hay = format!("{} {}", p.name.to_lowercase(), p.source.to_lowercase());
        if tokens.iter().all(|t| hay.contains(t.as_str())) {
            hits.push(idx);
            if hits.len() >= max_results {
                break;
            }
        }
    }
    hits
}

/// Parse an EqualizerAPO / `squig.link` / AutoEq `ParametricEQ.txt` file or pasted string!
/// Supports:
/// - `Preamp: -6.2 dB`
/// - `Filter 1: ON PK Fc 105 Hz Gain 3.4 dB Q 0.70`
/// - `Filter 2: ON LSC Fc 105 Hz Gain 2.0 dB Q 0.71` (or `LS`, `LSQ`)
/// - `Filter 3: ON HSC Fc 10000 Hz Gain -1.5 dB Q 0.71` (or `HS`, `HSQ`)
pub fn parse_squiglink_peq_text(text: &str, profile_name: &str) -> Result<AutoEqProfile, String> {
    let mut preamp_db = 0.0f32;
    let mut has_preamp = false;
    let mut filters = Vec::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let low = line.to_lowercase();
        if low.starts_with("preamp:") {
            let rest = line[7..].trim();
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(v) = tok.trim_end_matches("dB").trim_end_matches("db").parse::<f32>() {
                    preamp_db = v.clamp(-24.0, 6.0);
                    has_preamp = true;
                }
            }
            continue;
        }
        if low.starts_with("filter") {
            let toks: Vec<&str> = line.split_whitespace().collect();
            // Find ON token
            let Some(on_pos) = toks.iter().position(|t| t.eq_ignore_ascii_case("ON")) else {
                continue;
            };
            if on_pos + 1 >= toks.len() { continue; }
            let kind_tok = toks[on_pos + 1].to_uppercase();
            let kind = match kind_tok.as_str() {
                "PK" | "PEQ" | "PEAKING" => PeqFilterKind::Peaking,
                "LSC" | "LS" | "LSQ" | "LOWSHELF" => PeqFilterKind::LowShelf,
                "HSC" | "HS" | "HSQ" | "HIGHSHELF" => PeqFilterKind::HighShelf,
                _ => continue,
            };
            let mut freq_hz = None;
            let mut gain_db = None;
            let mut q = None;
            let mut i = on_pos + 2;
            while i + 1 < toks.len() {
                let k = toks[i].to_lowercase();
                let v_str = toks[i + 1]
                    .trim_end_matches("Hz")
                    .trim_end_matches("hz")
                    .trim_end_matches("dB")
                    .trim_end_matches("db");
                if k == "fc" {
                    if let Ok(v) = v_str.parse::<f32>() { freq_hz = Some(v); }
                    i += 2;
                } else if k == "gain" {
                    if let Ok(v) = v_str.parse::<f32>() { gain_db = Some(v); }
                    i += 2;
                } else if k == "q" {
                    if let Ok(v) = v_str.parse::<f32>() { q = Some(v); }
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if let (Some(f), Some(g)) = (freq_hz, gain_db) {
                let qv = q.unwrap_or(0.71).clamp(0.1, 25.0);
                if (15.0..=22000.0).contains(&f) && g.abs() >= 0.02 {
                    filters.push(PeqBand {
                        kind,
                        freq_hz: f,
                        q: qv,
                        gain_db: g.clamp(-24.0, 24.0),
                    });
                }
            }
        }
    }

    if filters.is_empty() {
        return Err("No valid EqualizerAPO / squig.link filters found (expected 'Filter N: ON PK Fc ... Hz Gain ... dB Q ...')".into());
    }
    if filters.len() > 12 {
        filters.truncate(12);
    }
    let mut prof = AutoEqProfile {
        name: if profile_name.trim().is_empty() { "Custom Imported EQ".into() } else { profile_name.trim().to_string() },
        source: "squig.link / Custom Import".into(),
        preamp_db,
        filters,
    };
    if !has_preamp {
        prof.preamp_db = prof.safe_preamp_db();
    }
    Ok(prof)
}

pub fn load_squiglink_peq_file(path: &Path) -> Result<AutoEqProfile, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("Failed to read EQ file: {e}"))?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported EQ")
        .replace(" ParametricEQ", "");
    parse_squiglink_peq_text(&text, &stem)
}
