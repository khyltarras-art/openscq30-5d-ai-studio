//! Pure-Rust Native `.sofa` (AES69-2015 HRTF) Loader & Personalized Room Externalizer.
//!
//! Uses pure-Rust `sofar 0.4.0` (MIT/Apache-2.0 — ZERO C/HDF5/zlib DLLs!) to load ANY
//! standard `.sofa` HRTF dataset:
//! - **MIT KEMAR** (`mit_kemar_normal_pinna.sofa`)
//! - **SADIE II / BBC** (`D1_48K_24bit_256tap_FIR_SOFA.sofa`, `KU100`, `H3`–`H20`)
//! - **Mesh2HRTF / HUTUBS / ARI / CIPIC / SONICOM** personalized ear scans!
//!
//! Samples all **9 exact 7.1.2 Dolby Atmos / VSS speaker coordinates** including true
//! measured elevated height (`HL -48° / +42°`, `HR +48° / +42°`), applies exact
//! fractional-sample ITD (`ldelay` / `rdelay` scaled by user `head_size`), normalizes
//! loudness to match HeSuVi/Built-in banks seamlessly, and optionally blends acoustic
//! studio room early reflections (`room_ext`) so anechoic `.sofa` measurements sound
//! vividly externalized outside the head!

use crate::audio_ai::SAMPLE_RATE;
use crate::hrtf_vss::{HrirBank, VIRTUAL_SPEAKERS};
use sofar::reader::{Filter, OpenOptions};
use std::f32::consts::PI;
use std::path::Path;

/// Info summary returned when inspecting/loading a `.sofa` file.
#[derive(Clone, Debug)]
pub struct SofaInfo {
    pub name: String,
    pub filter_len: usize,
    pub has_delays: bool,
}

/// Shift an IR by fractional sample delay `delay_samp >= 0.0` using a 9-tap Hann-windowed sinc kernel.
fn apply_fractional_delay(src: &[f32], delay_samp: f32, out_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_len];
    let d = delay_samp.max(0.0);
    let d_int = d.floor() as isize;
    let frac = d - (d_int as f32);

    if frac < 1e-4 {
        let shift = d_int as usize;
        for (i, &s) in src.iter().enumerate() {
            if i + shift < out_len {
                out[i + shift] = s;
            }
        }
        return out;
    }

    // 9-tap Hann-windowed sinc interpolation kernel
    const HALF: isize = 4;
    let mut k = [0.0f32; 9];
    let mut ksum = 0.0f32;
    for j in -HALF..=HALF {
        let x = (j as f32) - frac;
        let sinc = if x.abs() < 1e-5 {
            1.0
        } else {
            let px = PI * x;
            px.sin() / px
        };
        let w = 0.5 + 0.5 * (PI * (j as f32) / ((HALF + 1) as f32)).cos();
        let val = sinc * w;
        k[(j + HALF) as usize] = val;
        ksum += val;
    }
    if ksum.abs() > 1e-6 {
        for v in &mut k {
            *v /= ksum;
        }
    }

    for n in 0..out_len {
        let center = (n as isize) - d_int;
        let mut acc = 0.0f32;
        for j in -HALF..=HALF {
            let idx = center - j;
            if idx >= 0 && (idx as usize) < src.len() {
                acc += src[idx as usize] * k[(j + HALF) as usize];
            }
        }
        out[n] = acc;
    }
    out
}

/// Optional natural studio room early-reflection externalizer for anechoic `.sofa` HRIRs.
/// Adds 8 decorrelated, low-passed studio wall/ceiling/floor reflections (`2.5..24 ms`)
/// so anechoic head-scan HRIRs sound like real speakers in a treated room instead of in-head!
fn blend_room_externalization(h_l: &mut [f32], h_r: &mut [f32], room_ext: f32, seed: u64) {
    let ext = room_ext.clamp(0.0, 1.0);
    if ext < 0.01 {
        return;
    }
    let len = h_l.len().min(h_r.len());
    if len < 256 {
        return;
    }
    let sr = SAMPLE_RATE as f32;
    // Reference peak energy of direct sound so reflection level scales consistently across datasets
    let direct_rms = (h_l.iter().take(256).map(|&v| v * v).sum::<f32>()
        + h_r.iter().take(256).map(|&v| v * v).sum::<f32>())
    .sqrt()
    .max(1e-4);

    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) | 1;
    let mut next_f = || -> f32 {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / ((1u32 << 24) as f32)
    };

    let delays_ms = [2.6f32, 4.1, 6.0, 8.3, 11.2, 14.5, 18.4, 23.0];
    for (idx, &d_ms) in delays_ms.iter().enumerate() {
        let base = ((d_ms * sr / 1000.0).round() as usize).saturating_add(16);
        if base + 8 >= len {
            continue;
        }
        let decay = ext * direct_rms * 0.22 * 0.72f32.powi(idx as i32);
        let sign_l = if next_f() > 0.45 { 1.0f32 } else { -1.0f32 };
        let sign_r = if next_f() > 0.45 { 1.0f32 } else { -1.0f32 };
        let jit = 5 + ((next_f() * 14.0) as usize);
        // Warm low-passed 5-tap reflection kernel (absorbs harsh metallic highs)
        let k = [0.10, 0.24, 0.32, 0.24, 0.10];
        for (j, &kv) in k.iter().enumerate() {
            if base + j < len {
                h_l[base + j] += sign_l * decay * kv;
            }
        }
        let d_r = if idx % 2 == 0 {
            base + jit
        } else {
            base.saturating_sub(jit)
        };
        if d_r >= 16 && d_r + 5 < len {
            for (j, &kv) in k.iter().enumerate() {
                h_r[d_r + j] += sign_r * decay * kv;
            }
        }
    }

    // Smooth 48-sample fadeout tail to guarantee zero truncation clicks
    let fade = 48.min(len);
    for i in 0..fade {
        let g = 1.0 - (i as f32) / (fade as f32);
        h_l[len - fade + i] *= g;
        h_r[len - fade + i] *= g;
    }
}

/// Load ANY `.sofa` file via pure-Rust `sofar`, resample to `48,000 Hz`, sample all **9 exact
/// 7.1.2 speaker positions** (`FL, FR, FC, SL, SR, BL, BR, HL, HR`), apply fractional ITD scaled
/// by `head_size`, and optionally add studio `room_ext` (0.0 = pure anechoic, 0.35 = natural room).
pub fn load_sofa_hrir(path: &Path, head_size: f32, room_ext: f32) -> Result<(HrirBank, SofaInfo), String> {
    let sofa = OpenOptions::new()
        .sample_rate(SAMPLE_RATE as f32)
        .normalized(true)
        .open(path)
        .map_err(|e| format!("SOFA open failed: {e}"))?;

    let filt_len = sofa.filter_len();
    if filt_len == 0 {
        return Err("SOFA file has 0 filter taps".into());
    }

    let hs = head_size.clamp(0.80, 1.25);
    let ext = room_ext.clamp(0.0, 1.0);
    // Allow room for fractional ITD + optional 32 ms room externalization tail (up to 5120 taps)
    let min_ext_len = if ext > 0.01 { 1536 } else { 512 };
    let target_len = (filt_len + 96).max(min_ext_len).min(5120);

    let mut ch_l: [Vec<f32>; 9] = std::array::from_fn(|_| vec![0.0; target_len]);
    let mut ch_r: [Vec<f32>; 9] = std::array::from_fn(|_| vec![0.0; target_len]);
    let mut filter = Filter::new(filt_len);
    let mut any_delay = false;

    for (idx, &(_name, azim_deg, elev_deg)) in VIRTUAL_SPEAKERS.iter().enumerate() {
        // AES69 SOFA Cartesian: +X front, +Y left, +Z up (distance 1.5 m typical measurement sphere).
        // Our VIRTUAL_SPEAKERS use negative azimuth = LEFT (FL = -30°), positive = RIGHT (FR = +30°).
        let az = (azim_deg as f32).to_radians();
        let el = (elev_deg as f32).to_radians();
        let r = 1.5f32;
        let x = r * el.cos() * az.cos();
        let y = -r * el.cos() * az.sin();
        let z = r * el.sin();

        sofa.filter(x, y, z, &mut filter);

        // Preserve relative ITD (`ldelay` vs `rdelay`) while stripping common bulk propagation delay,
        // and scale relative ITD smoothly by user's `head_size`!
        let min_d = filter.ldelay.min(filter.rdelay);
        let rel_l_s = (filter.ldelay - min_d).max(0.0) * hs;
        let rel_r_s = (filter.rdelay - min_d).max(0.0) * hs;
        if filter.ldelay > 1e-6 || filter.rdelay > 1e-6 {
            any_delay = true;
        }
        let d_l = rel_l_s * (SAMPLE_RATE as f32);
        let d_r = rel_r_s * (SAMPLE_RATE as f32);

        let mut hl = apply_fractional_delay(&filter.left, d_l, target_len);
        let mut hr = apply_fractional_delay(&filter.right, d_r, target_len);

        // Strip any shared leading silence across both ears while keeping exact relative ITD!
        let mut lead = 0usize;
        let peak = hl
            .iter()
            .chain(hr.iter())
            .fold(0.0f32, |m, &v| m.max(v.abs()));
        let thresh = peak * 1e-3;
        while lead + 128 < target_len && hl[lead].abs() < thresh && hr[lead].abs() < thresh {
            lead += 1;
        }
        if lead > 4 {
            let trim = lead - 4;
            hl.rotate_left(trim);
            hr.rotate_left(trim);
            for i in (target_len - trim)..target_len {
                hl[i] = 0.0;
                hr[i] = 0.0;
            }
        }

        if ext > 0.01 {
            blend_room_externalization(&mut hl, &mut hr, ext, (idx as u64 + 1) * 7919);
        }

        ch_l[idx] = hl;
        ch_r[idx] = hr;
    }

    // Loudness normalization matching `build_preset_hrir_bank` & `load_hesuvi_wav_hrir`
    let mut energy_sq = 0.0f32;
    for i in 0..target_len {
        let ref_l = ch_l[0][i] + 0.5 * ch_l[1][i] + 0.5 * ch_l[2][i];
        energy_sq += ref_l * ref_l;
    }
    let scale = 0.95 / (energy_sq.sqrt() + 1e-6);
    for c in 0..9 {
        for v in &mut ch_l[c] { *v *= scale; }
        for v in &mut ch_r[c] { *v *= scale; }
    }

    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("custom.sofa")
        .to_string();

    Ok((
        HrirBank { ch_l, ch_r, ir_len: target_len },
        SofaInfo { name, filter_len: filt_len, has_delays: any_delay },
    ))
}
