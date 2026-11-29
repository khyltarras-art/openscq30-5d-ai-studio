"""
Train both real-time neural models for OpenSCQ30 5D AI Studio v2:

1. AudioSceneNet v2 (24 -> 48 -> 32 -> 5, GELU + Softmax)
   - Uses 16 instantaneous features (6 perceptual bands, 4 ERB-MFCCs, centroid,
     flatness, flux, correlation, mid-side ratio, vocal formant coherence)
     PLUS 8 temporal 1.5-second sliding-window context features (flux mean/std,
     energy dynamics mean/std, correlation mean/std, LFE ratio, crest factor).
   - Classifies live audio into [Music, Cinema, FPS Gaming, Voice, Ambient].

2. StemMaskNet (7 -> 28 -> 16 -> 4, GELU + Softmax per ERB band, batched 24x7)
   - Real-time 24-ERB-band Neural Spectral Stem Masking network trained directly
     on synthetic multi-stem mixtures with ground-truth Ideal Ratio Masks (IRM)
     for: [Vocal/Dialogue, Sub-LFE, Direct Foreground/Transients, Diffuse 5D Halo].

Outputs compact float32 weights to src/audio_ai_weights.npz (~24 KB total).
"""

from __future__ import annotations

import os
import numpy as np

SAMPLE_RATE = 48000
N_FFT = 1024
HOP = 512
N_BINS = N_FFT // 2 + 1
N_ERB = 24
SCENE_NAMES = ["Music", "Cinema", "FPS Gaming", "Voice", "Ambient"]


def build_erb_filterbanks(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_erb: int = N_ERB):
    """Build smooth 24-band cochlear ERB analysis (24, 513) and synthesis (513, 24) matrices."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr).astype(np.float32)

    def hz_to_erb(f):
        return 21.4 * np.log10(1.0 + 0.00437 * f)

    def erb_to_hz(e):
        return (10.0 ** (e / 21.4) - 1.0) / 0.00437

    e_min = hz_to_erb(25.0)
    e_max = hz_to_erb(min(18500.0, sr * 0.48))
    centers_e = np.linspace(e_min, e_max, n_erb + 2)
    centers_hz = erb_to_hz(centers_e)

    # Triangular overlapping ERB filters on ERB scale
    f_erb = hz_to_erb(freqs)
    fb = np.zeros((n_erb, len(freqs)), dtype=np.float32)
    for b in range(n_erb):
        lo, mid, hi = centers_e[b], centers_e[b + 1], centers_e[b + 2]
        up = (f_erb - lo) / max(mid - lo, 1e-6)
        dn = (hi - f_erb) / max(hi - mid, 1e-6)
        fb[b] = np.clip(np.minimum(up, dn), 0.0, 1.0)

    # Extend edge bands smoothly to DC and Nyquist so all bins are covered
    fb[0, freqs <= centers_hz[1]] = np.maximum(fb[0, freqs <= centers_hz[1]], 1.0)
    fb[-1, freqs >= centers_hz[-2]] = np.maximum(fb[-1, freqs >= centers_hz[-2]], 1.0)

    # Analysis matrix: rows normalized to sum to 1 (band average)
    A = fb / (np.sum(fb, axis=1, keepdims=True) + 1e-9)
    # Synthesis/Upsampling matrix (513, 24): rows normalized so smooth interpolation sums to 1
    U = fb.T / (np.sum(fb.T, axis=1, keepdims=True) + 1e-9)

    # 4-coeff DCT basis over 24 ERB bands for lightweight MFCCs (skip DC coeff 0)
    n = np.arange(n_erb, dtype=np.float32)
    dct = np.zeros((4, n_erb), dtype=np.float32)
    for k in range(1, 5):
        dct[k - 1] = np.cos(np.pi * k * (n + 0.5) / n_erb) * np.sqrt(2.0 / n_erb)

    return A.astype(np.float32), U.astype(np.float32), dct.astype(np.float32), centers_hz[1:-1].astype(np.float32)


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.79788456 * (x + 0.044715 * (x * x * x))))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    c = 0.79788456
    u = c * (x + 0.044715 * (x * x * x))
    th = np.tanh(u)
    sech2 = 1.0 - th * th
    du = c * (1.0 + 3.0 * 0.044715 * (x * x))
    return 0.5 * (1.0 + th) + 0.5 * x * sech2 * du


def softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return e / (np.sum(e, axis=-1, keepdims=True) + 1e-9)


# ==============================================================================
# PART 1: SCENE SYNTHESIZERS & 24-DIM TEMPORAL FEATURE EXTRACTOR
# ==============================================================================
def _synth_music(rng: np.random.Generator, n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    bpm = rng.uniform(80, 150)
    beat_hz = bpm / 60.0
    root = rng.uniform(95, 280)
    L = np.zeros(n, dtype=np.float32)
    R = np.zeros(n, dtype=np.float32)

    for r in [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]:
        amp = rng.uniform(0.06, 0.22) / np.sqrt(r)
        pan = rng.uniform(0.12, 0.88)
        det = rng.uniform(-1.8, 1.8)
        sig = amp * np.sin(2 * np.pi * (root * r + det) * t + rng.uniform(0, 6.28))
        L += sig * (1.0 - pan)
        R += sig * pan

    beat_phase = (t * beat_hz) % 1.0
    kick_env = np.exp(-beat_phase * rng.uniform(11, 24))
    kick = rng.uniform(0.35, 0.78) * kick_env * np.sin(2 * np.pi * (50 + 85 * np.exp(-beat_phase * 32)) * t)
    L += kick
    R += kick

    # Snare + hi-hat rhythmic texture
    hat_phase = ((t * beat_hz * 2.0) + 0.5) % 1.0
    hat_env = np.exp(-hat_phase * rng.uniform(22, 48))
    noise = rng.standard_normal(n).astype(np.float32)
    hat = rng.uniform(0.06, 0.20) * hat_env * (noise - np.roll(noise, 1))
    L += hat * rng.uniform(0.4, 0.85)
    R += hat * rng.uniform(0.4, 0.85)

    # Centered vocal melody with vibrato
    vf = rng.uniform(190, 540) * (1.0 + 0.035 * np.sin(2 * np.pi * 5.3 * t))
    voc = rng.uniform(0.15, 0.42) * (
        np.sin(2 * np.pi * vf * t)
        + 0.65 * np.sin(2 * np.pi * 2 * vf * t)
        + 0.35 * np.sin(2 * np.pi * 3 * vf * t)
    )
    L += voc
    R += voc
    st = np.stack([L, R], axis=1)
    return st / (np.max(np.abs(st)) + 1e-6) * rng.uniform(0.25, 0.92)


def _synth_cinema(rng: np.random.Generator, n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    L = np.zeros(n, dtype=np.float32)
    R = np.zeros(n, dtype=np.float32)

    rumble = rng.standard_normal(n).astype(np.float32)
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    sub = np.fft.irfft(
        np.fft.rfft(rumble) / (1.0 + (freqs / rng.uniform(50, 115)) ** 4), n=n
    ).astype(np.float32)
    sub /= np.std(sub) + 1e-6

    # Dramatic explosion / LFE swell with high dynamic variance
    imp_env = np.zeros(n, dtype=np.float32)
    for _ in range(rng.integers(1, 4)):
        pos = rng.integers(0, max(1, n - 6000))
        decay = rng.uniform(1.6, 5.5)
        tt = np.arange(n - pos, dtype=np.float32) / SAMPLE_RATE
        imp_env[pos:] += np.exp(-tt * decay)

    boom = rng.uniform(0.55, 1.15) * (0.15 + imp_env) * sub
    L += boom
    R += boom

    # Wide cinema orchestral bed + intermittent dialogue
    f0 = rng.uniform(110, 240)
    padL = 0.22 * np.sin(2 * np.pi * f0 * t) + 0.14 * np.sin(2 * np.pi * f0 * 1.5 * t + 1.1)
    padR = 0.22 * np.sin(2 * np.pi * (f0 + 1.9) * t + 0.8) + 0.14 * np.sin(2 * np.pi * f0 * 1.25 * t)
    L += padL * rng.uniform(0.18, 0.55)
    R += padR * rng.uniform(0.18, 0.55)

    if rng.random() > 0.3:
        df = rng.uniform(130, 240)
        dlg = 0.28 * (np.sin(2 * np.pi * df * t) + 0.55 * np.sin(2 * np.pi * 4.2 * df * t))
        dlg *= (np.sin(2 * np.pi * rng.uniform(1.2, 3.2) * t) > 0.1).astype(np.float32)
        L += dlg
        R += dlg

    debris = rng.standard_normal(n).astype(np.float32) * imp_env * rng.uniform(0.14, 0.38)
    L += debris * rng.uniform(0.35, 1.0)
    R += np.roll(debris, rng.integers(25, 420)) * rng.uniform(0.35, 1.0)
    st = np.stack([L, R], axis=1)
    return st / (np.max(np.abs(st)) + 1e-6) * rng.uniform(0.25, 0.92)


def _synth_gaming(rng: np.random.Generator, n: int) -> np.ndarray:
    L = rng.standard_normal(n).astype(np.float32) * rng.uniform(0.008, 0.035)
    R = rng.standard_normal(n).astype(np.float32) * rng.uniform(0.008, 0.035)
    freqs = np.fft.rfftfreq(4096, 1.0 / SAMPLE_RATE)

    # Sparse sharp high-mid directional events (footsteps, gunshots, reloads)
    for _ in range(rng.integers(6, 20)):
        pos = rng.integers(0, max(1, n - 4096))
        ev_len = min(4096, n - pos)
        raw = rng.standard_normal(4096).astype(np.float32)
        fc = rng.uniform(1200, 7800)
        bw = rng.uniform(700, 3400)
        ev = np.fft.irfft(np.fft.rfft(raw) * np.exp(-0.5 * ((freqs - fc) / bw) ** 2), n=4096).astype(np.float32)
        env = np.exp(-np.arange(4096, dtype=np.float32) / rng.uniform(140, 820))
        ev = ev * env * rng.uniform(0.7, 2.0)
        pan = rng.choice([rng.uniform(0.0, 0.22), rng.uniform(0.78, 1.0)])
        delay = int(rng.integers(6, 34))
        ev_d = np.roll(ev, delay)
        if pan < 0.5:
            L[pos : pos + ev_len] += ev[:ev_len]
            R[pos : pos + ev_len] += ev_d[:ev_len] * (pan * 1.4)
        else:
            R[pos : pos + ev_len] += ev[:ev_len]
            L[pos : pos + ev_len] += ev_d[:ev_len] * ((1.0 - pan) * 1.4)

    st = np.stack([L, R], axis=1)
    return st / (np.max(np.abs(st)) + 1e-6) * rng.uniform(0.25, 0.92)


def _synth_voice(rng: np.random.Generator, n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    f0 = rng.uniform(90, 260) * (1.0 + 0.14 * np.sin(2 * np.pi * rng.uniform(0.7, 2.6) * t))
    phase = np.cumsum(2 * np.pi * f0 / SAMPLE_RATE)
    glottal = np.zeros(n, dtype=np.float32)
    for h in range(1, 16):
        glottal += (1.0 / (h ** 0.85)) * np.sin(h * phase)

    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    f1 = rng.uniform(400, 780)
    f2 = rng.uniform(1100, 2350)
    f3 = rng.uniform(2500, 3400)
    formant = (
        1.25 * np.exp(-0.5 * ((freqs - f1) / 145.0) ** 2)
        + 0.90 * np.exp(-0.5 * ((freqs - f2) / 230.0) ** 2)
        + 0.45 * np.exp(-0.5 * ((freqs - f3) / 310.0) ** 2)
    ) * ((freqs >= 85.0) & (freqs <= 5600.0))
    voice = np.fft.irfft(np.fft.rfft(glottal) * formant, n=n).astype(np.float32)

    syl_rate = rng.uniform(2.2, 5.5)
    env = 0.5 + 0.5 * np.sin(2 * np.pi * syl_rate * t + rng.uniform(0, 6.28))
    # Natural speech pauses
    pause_mask = (np.sin(2 * np.pi * rng.uniform(0.35, 0.8) * t + rng.uniform(0, 6.28)) > -0.35).astype(np.float32)
    voice *= np.where(env > 0.25, env, 0.04) * pause_mask

    L = voice + rng.standard_normal(n).astype(np.float32) * 0.003
    R = voice * rng.uniform(0.92, 1.08) + rng.standard_normal(n).astype(np.float32) * 0.003
    st = np.stack([L, R], axis=1)
    return st / (np.max(np.abs(st)) + 1e-6) * rng.uniform(0.25, 0.92)


def _synth_ambient(rng: np.random.Generator, n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    L = np.zeros(n, dtype=np.float32)
    R = np.zeros(n, dtype=np.float32)

    base = rng.uniform(85, 250)
    for k in [1.0, 1.5, 2.0, 2.25, 3.0, 4.0]:
        fL = base * k + rng.uniform(-1.3, 1.3)
        fR = base * k + rng.uniform(-1.3, 1.3)
        amp = rng.uniform(0.09, 0.28) / (k ** 0.5)
        lfoL = 0.65 + 0.35 * np.sin(2 * np.pi * rng.uniform(0.08, 0.45) * t + rng.uniform(0, 6.28))
        lfoR = 0.65 + 0.35 * np.sin(2 * np.pi * rng.uniform(0.08, 0.45) * t + rng.uniform(0, 6.28))
        L += amp * lfoL * np.sin(2 * np.pi * fL * t + rng.uniform(0, 6.28))
        R += amp * lfoR * np.sin(2 * np.pi * fR * t + rng.uniform(0, 6.28))

    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    air_mask = np.exp(-0.5 * ((freqs - rng.uniform(2200, 9500)) / 3600.0) ** 2)
    nL = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * air_mask, n=n).astype(np.float32)
    nR = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * air_mask, n=n).astype(np.float32)
    L += nL / (np.std(nL) + 1e-6) * rng.uniform(0.08, 0.24)
    R += nR / (np.std(nR) + 1e-6) * rng.uniform(0.08, 0.24)
    st = np.stack([L, R], axis=1)
    return st / (np.max(np.abs(st)) + 1e-6) * rng.uniform(0.25, 0.92)


def extract_v2_scene_features(stereo: np.ndarray, A_erb: np.ndarray, dct: np.ndarray) -> np.ndarray:
    """Extract 24-dim feature vectors (16 instant + 8 1.5s temporal context) matching live inference."""
    win = np.hanning(N_FFT).astype(np.float32)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SAMPLE_RATE).astype(np.float32)
    band_masks = [
        (freqs >= 20) & (freqs < 90),
        (freqs >= 90) & (freqs < 250),
        (freqs >= 250) & (freqs < 800),
        (freqs >= 800) & (freqs < 3200),
        (freqs >= 3200) & (freqs < 7500),
        (freqs >= 7500) & (freqs < 16500),
    ]
    b_form = (freqs >= 300) & (freqs < 3400)
    b_lfe = freqs < 120.0
    eps = 1e-9

    prev_mag = None
    ring_size = 42  # ~1.35s at 3-hop AI cadence
    hist_flux = []
    hist_rms = []
    hist_corr = []
    hist_lfe = []
    hist_crest = []

    out_vecs = []
    step_idx = 0
    for start in range(0, stereo.shape[0] - N_FFT, HOP):
        step_idx += 1
        if step_idx % 3 != 0:
            continue
        frame = stereo[start : start + N_FFT]
        rms = float(np.sqrt(np.mean(frame * frame)) + eps)
        if rms < 1e-4:
            continue

        FL = np.fft.rfft(frame[:, 0] * win)
        FR = np.fft.rfft(frame[:, 1] * win)
        magL = np.abs(FL).astype(np.float32)
        magR = np.abs(FR).astype(np.float32)
        mag = 0.5 * (magL + magR) + eps
        pow_spec = mag * mag
        total_pow = float(np.sum(pow_spec)) + eps

        # 1-6: 6 perceptual band ratios
        inst = []
        for m in band_masks:
            ratio = float(np.sum(pow_spec[m])) / total_pow
            inst.append(np.log10(ratio + 1e-5) / 5.0 + 1.0)

        # 7-10: 4 ERB-MFCC coefficients (normalized spectral shape!)
        erb_e = A_erb @ pow_spec
        erb_log = np.log10(erb_e / (np.mean(erb_e) + eps) + 1e-4)
        mfccs = (dct @ erb_log) * 0.25
        inst.extend(mfccs.tolist())

        # 11: Spectral centroid
        centroid = float(np.sum(freqs * mag) / (np.sum(mag) + eps))
        inst.append(float(np.clip(centroid / 10000.0, 0.0, 1.0)))

        # 12: Spectral flatness
        valid = pow_spec[1:350] + eps
        flat = float(np.exp(np.mean(np.log(valid))) / (np.mean(valid) + eps))
        inst.append(float(np.clip(flat * 4.0, 0.0, 1.0)))

        # 13: Spectral flux
        if prev_mag is None:
            flux_n = 0.0
        else:
            diff = np.maximum(mag - prev_mag, 0.0)
            flux_n = float(np.clip(np.sum(diff) / (np.sum(mag) + eps) * 2.5, 0.0, 1.0))
        prev_mag = mag
        inst.append(flux_n)

        # 14: Mid-side ratio
        mono = 0.5 * (frame[:, 0] + frame[:, 1])
        side = 0.5 * (frame[:, 0] - frame[:, 1])
        e_mid = float(np.mean(mono * mono)) + eps
        e_side = float(np.mean(side * side)) + eps
        inst.append(e_side / (e_mid + e_side))

        # 15: Stereo correlation
        num = float(np.mean(frame[:, 0] * frame[:, 1]))
        den = float(np.sqrt(np.mean(frame[:, 0] ** 2) * np.mean(frame[:, 1] ** 2)) + eps)
        corr_n = 0.5 * (float(np.clip(num / den, -1.0, 1.0)) + 1.0)
        inst.append(corr_n)

        # 16: Vocal formant coherence
        cross = np.real(FL * np.conj(FR))
        coh_form = float(np.clip(np.sum(np.maximum(cross[b_form], 0.0)) / total_pow, 0.0, 1.0))
        inst.append(coh_form)

        # Track temporal context ring buffer
        lfe_n = float(np.clip(np.sum(pow_spec[b_lfe]) / total_pow * 2.5, 0.0, 1.0))
        crest_n = float(np.clip((np.max(np.abs(frame)) / rms) / 10.0, 0.0, 1.0))
        log_rms = float(np.clip((np.log10(rms + 1e-5) + 4.0) / 4.0, 0.0, 1.0))

        hist_flux.append(flux_n)
        hist_rms.append(log_rms)
        hist_corr.append(corr_n)
        hist_lfe.append(lfe_n)
        hist_crest.append(crest_n)
        if len(hist_flux) > ring_size:
            hist_flux.pop(0); hist_rms.pop(0); hist_corr.pop(0); hist_lfe.pop(0); hist_crest.pop(0)

        # 17-24: 8 temporal 1.5s context features
        ctx = [
            float(np.mean(hist_flux)),
            float(np.std(hist_flux)) * 3.0,
            float(np.std(hist_rms)) * 4.0,
            float(np.mean(hist_corr)),
            float(np.std(hist_corr)) * 3.0,
            float(np.mean(hist_lfe)),
            float(np.mean(hist_crest)),
            float(np.std(hist_crest)) * 3.0,
        ]
        if len(hist_flux) >= 12:
            out_vecs.append(inst + ctx)

    if not out_vecs:
        return np.zeros((1, 24), dtype=np.float32)
    return np.asarray(out_vecs, dtype=np.float32)


def train_scene_net_v2(A_erb: np.ndarray, dct: np.ndarray):
    print("[1/2] Generating AudioSceneNet v2 temporal dataset (24-dim)...")
    rng = np.random.default_rng(2026)
    gens = [_synth_music, _synth_cinema, _synth_gaming, _synth_voice, _synth_ambient]
    X_list, y_list = [], []
    clip_len = int(SAMPLE_RATE * 2.4)  # 2.4s clips so 1.5s temporal window fills fully!

    for cls_idx, gen in enumerate(gens):
        for _ in range(36):
            audio = gen(rng, clip_len)
            fv = extract_v2_scene_features(audio, A_erb, dct)
            X_list.append(fv[::2])
            y_list.append(np.full(len(fv[::2]), cls_idx, dtype=np.int64))

    X = np.vstack(X_list).astype(np.float32)
    y = np.concatenate(y_list)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    n_val = int(len(X) * 0.2)
    X_val, y_val = X[:n_val], y[:n_val]
    X_tr, y_tr = X[n_val:], y[n_val:]

    mean = X_tr.mean(axis=0).astype(np.float32)
    std = (X_tr.std(axis=0) + 1e-5).astype(np.float32)
    X_tr_n = (X_tr - mean) / std
    X_val_n = (X_val - mean) / std

    d_in, d_h1, d_h2, d_out = 24, 48, 32, 5
    W1 = (rng.standard_normal((d_in, d_h1)) * np.sqrt(2.0 / d_in)).astype(np.float32)
    b1 = np.zeros(d_h1, dtype=np.float32)
    W2 = (rng.standard_normal((d_h1, d_h2)) * np.sqrt(2.0 / d_h1)).astype(np.float32)
    b2 = np.zeros(d_h2, dtype=np.float32)
    W3 = (rng.standard_normal((d_h2, d_out)) * np.sqrt(2.0 / d_h2)).astype(np.float32)
    b3 = np.zeros(d_out, dtype=np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    m_a = [np.zeros_like(p) for p in params]
    v_a = [np.zeros_like(p) for p in params]
    step = 0
    lr, wd, bs = 3e-3, 1.5e-4, 128

    for ep in range(45):
        p_idx = rng.permutation(len(X_tr_n))
        for i in range(0, len(X_tr_n), bs):
            idx = p_idx[i : i + bs]
            xb, yb = X_tr_n[idx], y_tr[idx]
            z1 = xb @ W1 + b1
            a1 = gelu(z1)
            z2 = a1 @ W2 + b2
            a2 = gelu(z2)
            probs = softmax(a2 @ W3 + b3)

            dl = probs.copy()
            dl[np.arange(len(xb)), yb] -= 1.0
            dl /= len(xb)

            gW3 = a2.T @ dl + wd * W3
            gb3 = dl.sum(axis=0)
            dz2 = (dl @ W3.T) * gelu_grad(z2)
            gW2 = a1.T @ dz2 + wd * W2
            gb2 = dz2.sum(axis=0)
            dz1 = (dz2 @ W2.T) * gelu_grad(z1)
            gW1 = xb.T @ dz1 + wd * W1
            gb1 = dz1.sum(axis=0)

            step += 1
            for k, g in enumerate([gW1, gb1, gW2, gb2, gW3, gb3]):
                m_a[k] = 0.9 * m_a[k] + 0.1 * g
                v_a[k] = 0.999 * v_a[k] + 0.001 * (g * g)
                params[k] -= lr * (m_a[k] / (1 - 0.9 ** step)) / (np.sqrt(v_a[k] / (1 - 0.999 ** step)) + 1e-8)

        if (ep + 1) % 15 == 0:
            pv = softmax(gelu(gelu(X_val_n @ W1 + b1) @ W2 + b2) @ W3 + b3)
            acc = float(np.mean(np.argmax(pv, axis=1) == y_val)) * 100.0
            print(f"  SceneNet v2 Epoch {ep+1:2d}/45 | val_acc={acc:.2f}%")

    return {"sc_mean": mean, "sc_std": std, "sc_W1": W1, "sc_b1": b1, "sc_W2": W2, "sc_b2": b2, "sc_W3": W3, "sc_b3": b3}


# ==============================================================================
# PART 2: STEMMASKNET — REAL-TIME 24-ERB NEURAL STEM MASKING NETWORK
# ==============================================================================
def _synth_4stems(rng: np.random.Generator, n: int):
    """Generate 4 ground-truth stereo stems: Vocal(C), Sub-LFE, Direct Inst/Drums, Diffuse Halo."""
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)

    # Stem 0: Centered vocal/dialogue (220 - 4200 Hz, coherent L=R)
    f0 = rng.uniform(130, 340) * (1.0 + 0.04 * np.sin(2 * np.pi * rng.uniform(3.5, 6.0) * t))
    ph = np.cumsum(2 * np.pi * f0 / SAMPLE_RATE)
    v_raw = sum((1.0 / h) * np.sin(h * ph) for h in range(1, 10))
    f1, f2 = rng.uniform(450, 850), rng.uniform(1300, 2600)
    v_flt = (np.exp(-0.5 * ((freqs - f1) / 220) ** 2) + 0.8 * np.exp(-0.5 * ((freqs - f2) / 380) ** 2)) * (
        (freqs >= 180) & (freqs <= 4600)
    )
    voc_m = np.fft.irfft(np.fft.rfft(v_raw) * v_flt, n=n).astype(np.float32)
    voc_m /= np.std(voc_m) + 1e-6
    voc_m *= rng.uniform(0.0, 0.9) * (0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(1.5, 4.0) * t))
    s_voc = np.stack([voc_m, voc_m * rng.uniform(0.94, 1.06)], axis=1)

    # Stem 1: Sub-Bass / LFE (< 125 Hz, coherent kick + bass)
    bass_f = rng.uniform(42, 95)
    b_sig = (
        np.sin(2 * np.pi * bass_f * t)
        + 0.45 * np.sin(2 * np.pi * bass_f * 1.5 * t)
    ) * (0.4 + 0.6 * np.exp(-((t * rng.uniform(1.5, 3.0)) % 1.0) * 8.0))
    b_sig = np.fft.irfft(np.fft.rfft(b_sig) / (1.0 + (freqs / 120.0) ** 6), n=n).astype(np.float32)
    b_sig /= np.std(b_sig) + 1e-6
    b_sig *= rng.uniform(0.15, 0.95)
    s_lfe = np.stack([b_sig, b_sig], axis=1)

    # Stem 2: Direct Foreground Instruments & Transients (panned L/R, crisp flux!)
    fgL = np.zeros(n, dtype=np.float32)
    fgR = np.zeros(n, dtype=np.float32)
    # Panned harmonic instruments
    for _ in range(3):
        fi = rng.uniform(220, 2800)
        pan = rng.choice([rng.uniform(0.05, 0.30), rng.uniform(0.70, 0.95)])
        tone = (np.sin(2 * np.pi * fi * t) + 0.5 * np.sin(2 * np.pi * 2 * fi * t)) * rng.uniform(0.2, 0.5)
        fgL += tone * (1.0 - pan)
        fgR += tone * pan
    # Crisp percussive transients (snares / hihats / footsteps)
    for _ in range(rng.integers(3, 9)):
        pos = rng.integers(0, max(1, n - 2048))
        raw = rng.standard_normal(2048).astype(np.float32) * np.exp(-np.arange(2048) / rng.uniform(150, 500))
        pan = rng.uniform(0.1, 0.9)
        fgL[pos : pos + 2048] += raw * (1.0 - pan) * 1.4
        fgR[pos : pos + 2048] += raw * pan * 1.4
    s_fg = np.stack([fgL, fgR], axis=1)
    s_fg /= np.std(s_fg) + 1e-6
    s_fg *= rng.uniform(0.25, 0.9)

    # Stem 3: Diffuse / Decorrelated 5D Ambient Halo (independent L/R phase, lush stereo width!)
    amb_mask = ((freqs >= 220) & (freqs <= 15000)).astype(np.float32) / np.sqrt(np.maximum(freqs, 220.0))
    nL = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * amb_mask, n=n).astype(np.float32)
    nR = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * amb_mask, n=n).astype(np.float32)
    # Anti-phase decorrelated stereo pads
    p_f = rng.uniform(240, 880)
    pad = np.sin(2 * np.pi * p_f * t) + 0.6 * np.sin(2 * np.pi * p_f * 1.5 * t)
    s_amb = np.stack([nL * 0.5 + pad * 0.25, nR * 0.5 - pad * 0.25], axis=1)
    s_amb /= np.std(s_amb) + 1e-6
    s_amb *= rng.uniform(0.15, 0.75)

    return s_voc.astype(np.float32), s_lfe.astype(np.float32), s_fg.astype(np.float32), s_amb.astype(np.float32)


def train_stem_mask_net(A_erb: np.ndarray):
    print("[2/2] Generating StemMaskNet 24-ERB ground-truth IRM dataset...")
    rng = np.random.default_rng(777)
    win = np.hanning(N_FFT).astype(np.float32)
    band_pos = (np.arange(N_ERB, dtype=np.float32) / (N_ERB - 1.0)).astype(np.float32)
    eps = 1e-9

    X_rows = []
    Y_rows = []
    clip_len = int(SAMPLE_RATE * 1.2)

    for _ in range(90):
        s_voc, s_lfe, s_fg, s_amb = _synth_4stems(rng, clip_len)
        mix = s_voc + s_lfe + s_fg + s_amb
        prev_erb = None

        for start in range(0, clip_len - N_FFT, HOP * 2):
            f_mix = mix[start : start + N_FFT]
            if float(np.sqrt(np.mean(f_mix * f_mix))) < 1e-4:
                continue

            FL = np.fft.rfft(f_mix[:, 0] * win)
            FR = np.fft.rfft(f_mix[:, 1] * win)
            mL = np.abs(FL).astype(np.float32)
            mR = np.abs(FR).astype(np.float32)
            powL = mL * mL
            powR = mR * mR
            pow_tot = 0.5 * (powL + powR) + eps

            cross_re = np.real(FL * np.conj(FR)).astype(np.float32)
            coh_bin = np.clip(cross_re / (mL * mR + eps), -1.0, 1.0)
            sym_bin = (2.0 * mL * mR) / (powL + powR + eps)

            # Aggregate 5 cues onto 24 ERB bands
            erb_pow = A_erb @ pow_tot
            erb_log = np.log10(erb_pow / (np.mean(erb_pow) + eps) + 1e-4)
            erb_log_n = np.clip((erb_log + 2.5) / 4.0, 0.0, 1.0)
            erb_coh = A_erb @ coh_bin
            erb_sym = A_erb @ sym_bin

            erb_mag = np.sqrt(erb_pow + eps)
            if prev_erb is None:
                erb_flux = np.zeros(N_ERB, dtype=np.float32)
            else:
                erb_flux = np.clip(np.maximum(erb_mag - prev_erb, 0.0) / (erb_mag + prev_erb + eps) * 2.5, 0.0, 1.0)
            prev_erb = erb_mag

            # 2 global context scalars broadcast across all 24 bands
            glob_coh = float(np.mean(erb_coh))
            glob_flux = float(np.mean(erb_flux))

            feat_24x7 = np.stack(
                [
                    erb_log_n,
                    erb_coh,
                    erb_sym,
                    erb_flux,
                    band_pos,
                    np.full(N_ERB, glob_coh, dtype=np.float32),
                    np.full(N_ERB, glob_flux, dtype=np.float32),
                ],
                axis=1,
            )  # (24, 7)

            # Compute Ground-Truth Ideal Ratio Masks (IRM) across the 4 stems on 24 ERB bands!
            stems = (s_voc, s_lfe, s_fg, s_amb)
            e_stems = np.zeros((N_ERB, 4), dtype=np.float32)
            for k, st in enumerate(stems):
                fs = st[start : start + N_FFT]
                p0 = np.abs(np.fft.rfft(fs[:, 0] * win)) ** 2
                p1 = np.abs(np.fft.rfft(fs[:, 1] * win)) ** 2
                e_stems[:, k] = A_erb @ (0.5 * (p0 + p1))
            irm = e_stems / (np.sum(e_stems, axis=1, keepdims=True) + eps)

            X_rows.append(feat_24x7)
            Y_rows.append(irm)

    X = np.vstack(X_rows).astype(np.float32)  # (N_samples, 7)
    Y = np.vstack(Y_rows).astype(np.float32)  # (N_samples, 4)
    perm = rng.permutation(len(X))
    X, Y = X[perm], Y[perm]

    n_val = int(len(X) * 0.15)
    X_val, Y_val = X[:n_val], Y[:n_val]
    X_tr, Y_tr = X[n_val:], Y[n_val:]

    mean = X_tr.mean(axis=0).astype(np.float32)
    std = (X_tr.std(axis=0) + 1e-5).astype(np.float32)
    X_tr_n = (X_tr - mean) / std
    X_val_n = (X_val - mean) / std

    d_in, d_h1, d_h2, d_out = 7, 28, 16, 4
    W1 = (rng.standard_normal((d_in, d_h1)) * np.sqrt(2.0 / d_in)).astype(np.float32)
    b1 = np.zeros(d_h1, dtype=np.float32)
    W2 = (rng.standard_normal((d_h1, d_h2)) * np.sqrt(2.0 / d_h1)).astype(np.float32)
    b2 = np.zeros(d_h2, dtype=np.float32)
    W3 = (rng.standard_normal((d_h2, d_out)) * np.sqrt(2.0 / d_h2)).astype(np.float32)
    b3 = np.zeros(d_out, dtype=np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    m_a = [np.zeros_like(p) for p in params]
    v_a = [np.zeros_like(p) for p in params]
    step = 0
    lr, wd, bs = 4e-3, 1e-4, 512

    for ep in range(30):
        p_idx = rng.permutation(len(X_tr_n))
        for i in range(0, len(X_tr_n), bs):
            idx = p_idx[i : i + bs]
            xb, yb = X_tr_n[idx], Y_tr[idx]
            z1 = xb @ W1 + b1
            a1 = gelu(z1)
            z2 = a1 @ W2 + b2
            a2 = gelu(z2)
            probs = softmax(a2 @ W3 + b3)

            # Soft cross-entropy gradient for continuous IRM targets: (probs - yb) / bs
            dl = (probs - yb) / len(xb)

            gW3 = a2.T @ dl + wd * W3
            gb3 = dl.sum(axis=0)
            dz2 = (dl @ W3.T) * gelu_grad(z2)
            gW2 = a1.T @ dz2 + wd * W2
            gb2 = dz2.sum(axis=0)
            dz1 = (dz2 @ W2.T) * gelu_grad(z1)
            gW1 = xb.T @ dz1 + wd * W1
            gb1 = dz1.sum(axis=0)

            step += 1
            for k, g in enumerate([gW1, gb1, gW2, gb2, gW3, gb3]):
                m_a[k] = 0.9 * m_a[k] + 0.1 * g
                v_a[k] = 0.999 * v_a[k] + 0.001 * (g * g)
                params[k] -= lr * (m_a[k] / (1 - 0.9 ** step)) / (np.sqrt(v_a[k] / (1 - 0.999 ** step)) + 1e-8)

        if (ep + 1) % 10 == 0:
            pv = softmax(gelu(gelu(X_val_n @ W1 + b1) @ W2 + b2) @ W3 + b3)
            mae = float(np.mean(np.abs(pv - Y_val)))
            print(f"  StemMaskNet Epoch {ep+1:2d}/30 | val_IRM_MAE={mae:.4f}")

    return {"sm_mean": mean, "sm_std": std, "sm_W1": W1, "sm_b1": b1, "sm_W2": W2, "sm_b2": b2, "sm_W3": W3, "sm_b3": b3}


def train_arcane_bandsplit_net(A_erb: np.ndarray):
    """
    Train Arcane Band-Split Net (inspired by Music.AI Moises-Light WASPAA 2025):
    - Splits 24 ERB bands into 4 dedicated perceptual sub-bands (6 ERB bands each),
      giving each sub-band its own specialized group weights:
        Band 0: Sub-Bass / Kick / LFE (ERB 0..6)
        Band 1: Vocal Fundamental / Warmth (ERB 6..12)
        Band 2: Vocal Formants / Presence / Snare (ERB 12..18)
        Band 3: Hi-Hats / Sibilance / 5D Air Halo (ERB 18..24)
    - Uses 12 complex + causal-temporal + spectral-contrast features (0 ms lookahead!)
      to predict crisp 4-stem Ideal Ratio Masks [Vocal, Sub-LFE, Foreground/Drums, Diffuse Halo].
    """
    print("[3/3] Generating Arcane Band-Split (Moises-Light) 4-Subband dataset...")
    rng = np.random.default_rng(2025)
    win = np.hanning(N_FFT).astype(np.float32)
    eps = 1e-9
    local_pos = np.tile(np.linspace(0.0, 1.0, 6, dtype=np.float32), 4)

    X_bands = [[], [], [], []]
    Y_bands = [[], [], [], []]
    clip_len = int(SAMPLE_RATE * 1.35)

    for _ in range(110):
        s_voc, s_lfe, s_fg, s_amb = _synth_4stems(rng, clip_len)
        mix = s_voc + s_lfe + s_fg + s_amb
        prev_erb = None
        ema_log = np.zeros(N_ERB, dtype=np.float32)
        ema_flux = np.zeros(N_ERB, dtype=np.float32)

        for start in range(0, clip_len - N_FFT, HOP * 2):
            f_mix = mix[start : start + N_FFT]
            if float(np.sqrt(np.mean(f_mix * f_mix))) < 1e-4:
                continue

            FL = np.fft.rfft(f_mix[:, 0] * win)
            FR = np.fft.rfft(f_mix[:, 1] * win)
            mL = np.abs(FL).astype(np.float32)
            mR = np.abs(FR).astype(np.float32)
            powL = mL * mL
            powR = mR * mR
            pow_tot = 0.5 * (powL + powR) + eps

            cross = FL * np.conj(FR)
            coh_re = np.clip(np.real(cross).astype(np.float32) / (mL * mR + eps), -1.0, 1.0)
            coh_im = np.clip(np.imag(cross).astype(np.float32) / (mL * mR + eps), -1.0, 1.0)
            sym_bin = (2.0 * mL * mR) / (powL + powR + eps)

            erb_pow = A_erb @ pow_tot
            erb_log = np.log10(erb_pow / (np.mean(erb_pow) + eps) + 1e-4)
            erb_log_n = np.clip((erb_log + 2.5) / 4.0, 0.0, 1.0)
            erb_coh_re = A_erb @ coh_re
            erb_coh_im = A_erb @ coh_im
            erb_sym = A_erb @ sym_bin

            erb_mag = np.sqrt(erb_pow + eps)
            if prev_erb is None:
                erb_flux = np.zeros(N_ERB, dtype=np.float32)
                ema_log = erb_log_n.copy()
                ema_flux = np.zeros(N_ERB, dtype=np.float32)
            else:
                erb_flux = np.clip(np.maximum(erb_mag - prev_erb, 0.0) / (erb_mag + prev_erb + eps) * 2.5, 0.0, 1.0)
                ema_log = 0.78 * ema_log + 0.22 * erb_log_n
                ema_flux = 0.78 * ema_flux + 0.22 * erb_flux
            prev_erb = erb_mag

            # Local spectral peak/contrast (harmonic peaks vs smooth diffuse noise!)
            padded = np.pad(erb_log_n, (1, 1), mode="edge")
            spec_contrast = np.clip((erb_log_n - 0.5 * (padded[:-2] + padded[2:])) * 3.0, -1.0, 1.0)

            glob_coh = float(np.mean(erb_coh_re))
            glob_flux = float(np.mean(erb_flux))

            # Ground-truth IRM on 24 ERB bands
            stems = (s_voc, s_lfe, s_fg, s_amb)
            e_stems = np.zeros((N_ERB, 4), dtype=np.float32)
            for k, st in enumerate(stems):
                fs = st[start : start + N_FFT]
                p0 = np.abs(np.fft.rfft(fs[:, 0] * win)) ** 2
                p1 = np.abs(np.fft.rfft(fs[:, 1] * win)) ** 2
                e_stems[:, k] = A_erb @ (0.5 * (p0 + p1))
            irm = e_stems / (np.sum(e_stems, axis=1, keepdims=True) + eps)

            for sb in range(4):
                sl = slice(sb * 6, (sb + 1) * 6)
                sb_mean_e = float(np.mean(erb_log_n[sl]))
                feat_6x12 = np.stack(
                    [
                        erb_log_n[sl],
                        erb_coh_re[sl],
                        erb_coh_im[sl],
                        erb_sym[sl],
                        erb_flux[sl],
                        ema_log[sl],
                        ema_flux[sl],
                        spec_contrast[sl],
                        local_pos[sl],
                        np.full(6, sb_mean_e, dtype=np.float32),
                        np.full(6, glob_coh, dtype=np.float32),
                        np.full(6, glob_flux, dtype=np.float32),
                    ],
                    axis=1,
                )
                X_bands[sb].append(feat_6x12)
                Y_bands[sb].append(irm[sl])

    d_in, d_h1, d_h2, d_out = 12, 24, 16, 4
    ar_mean = np.zeros((4, d_in), dtype=np.float32)
    ar_std = np.ones((4, d_in), dtype=np.float32)
    ar_W1 = np.zeros((4, d_in, d_h1), dtype=np.float32)
    ar_b1 = np.zeros((4, d_h1), dtype=np.float32)
    ar_W2 = np.zeros((4, d_h1, d_h2), dtype=np.float32)
    ar_b2 = np.zeros((4, d_h2), dtype=np.float32)
    ar_W3 = np.zeros((4, d_h2, d_out), dtype=np.float32)
    ar_b3 = np.zeros((4, d_out), dtype=np.float32)

    maes = []
    for sb in range(4):
        X = np.vstack(X_bands[sb]).astype(np.float32)
        Y = np.vstack(Y_bands[sb]).astype(np.float32)
        perm = rng.permutation(len(X))
        X, Y = X[perm], Y[perm]
        nv = int(len(X) * 0.15)
        Xv, Yv = X[:nv], Y[:nv]
        Xt, Yt = X[nv:], Y[nv:]

        mean = Xt.mean(axis=0).astype(np.float32)
        std = (Xt.std(axis=0) + 1e-5).astype(np.float32)
        Xt_n = (Xt - mean) / std
        Xv_n = (Xv - mean) / std

        W1 = (rng.standard_normal((d_in, d_h1)) * np.sqrt(2.0 / d_in)).astype(np.float32)
        b1 = np.zeros(d_h1, dtype=np.float32)
        W2 = (rng.standard_normal((d_h1, d_h2)) * np.sqrt(2.0 / d_h1)).astype(np.float32)
        b2 = np.zeros(d_h2, dtype=np.float32)
        W3 = (rng.standard_normal((d_h2, d_out)) * np.sqrt(2.0 / d_h2)).astype(np.float32)
        b3 = np.zeros(d_out, dtype=np.float32)

        params = [W1, b1, W2, b2, W3, b3]
        m_a = [np.zeros_like(p) for p in params]
        v_a = [np.zeros_like(p) for p in params]
        step = 0
        lr, wd, bs = 4e-3, 1e-4, 256

        for _ep in range(36):
            p_idx = rng.permutation(len(Xt_n))
            for i in range(0, len(Xt_n), bs):
                idx = p_idx[i : i + bs]
                xb, yb = Xt_n[idx], Yt[idx]
                z1 = xb @ W1 + b1
                a1 = gelu(z1)
                z2 = a1 @ W2 + b2
                a2 = gelu(z2)
                probs = softmax(a2 @ W3 + b3)

                dl = (probs - yb) / len(xb)
                gW3 = a2.T @ dl + wd * W3
                gb3 = dl.sum(axis=0)
                dz2 = (dl @ W3.T) * gelu_grad(z2)
                gW2 = a1.T @ dz2 + wd * W2
                gb2 = dz2.sum(axis=0)
                dz1 = (dz2 @ W2.T) * gelu_grad(z1)
                gW1 = xb.T @ dz1 + wd * W1
                gb1 = dz1.sum(axis=0)

                step += 1
                for k, g in enumerate([gW1, gb1, gW2, gb2, gW3, gb3]):
                    m_a[k] = 0.9 * m_a[k] + 0.1 * g
                    v_a[k] = 0.999 * v_a[k] + 0.001 * (g * g)
                    params[k] -= lr * (m_a[k] / (1 - 0.9 ** step)) / (np.sqrt(v_a[k] / (1 - 0.999 ** step)) + 1e-8)

        pv = softmax(gelu(gelu(Xv_n @ W1 + b1) @ W2 + b2) @ W3 + b3)
        mae = float(np.mean(np.abs(pv - Yv)))
        maes.append(mae)
        print(f"  Arcane Sub-Band {sb}/3 | val_IRM_MAE={mae:.4f}")

        ar_mean[sb] = mean
        ar_std[sb] = std
        ar_W1[sb] = W1
        ar_b1[sb] = b1
        ar_W2[sb] = W2
        ar_b2[sb] = b2
        ar_W3[sb] = W3
        ar_b3[sb] = b3

    print(f"  Arcane Band-Split Overall Mean val_IRM_MAE={float(np.mean(maes)):.4f}")
    return {
        "ar_mean": ar_mean,
        "ar_std": ar_std,
        "ar_W1": ar_W1,
        "ar_b1": ar_b1,
        "ar_W2": ar_W2,
        "ar_b2": ar_b2,
        "ar_W3": ar_W3,
        "ar_b3": ar_b3,
    }


def train_video_space_net():
    """
    Train VideoSpaceNet (24 -> 48 -> 32 -> 7, GELU + Softmax):
    Acoustic-Space & Scene Geometry Neural Network for GPU + CPU Video Mode!
    Classifies 24 spatial/color/edge/optical-flow features into 7 cinema acoustic spaces:
      0: Indoor / Dialogue (including blue-lit rooms, bright offices, warm studios!)
      1: Rain & Storm      (cool overcast + vertical rain streaks + high HF shimmer + top flow)
      2: Ocean / Water     (blue water + horizontal wave edges + open sky top)
      3: Forest / Nature   (rich foliage greens + organic textures + outdoor daylight)
      4: Fire / Action     (warm flame/explosion hues + dynamic contrast + optical flow/depth)
      5: Night City / Neon (dark urban frame + vertical architecture + high-sat neon accents)
      6: Deep Space / Cave (very dark frame + low neon/fire + sparse pinpoint stars/echo)
    """
    print("[4/4] Generating VideoSpaceNet (24 -> 48 -> 32 -> 7) acoustic-space dataset...")
    rng = np.random.default_rng(202611)
    n_per_class = 720
    X_list = []
    y_list = []

    def sample_vec(cls: int) -> np.ndarray:
        u = rng.uniform
        f = np.zeros(24, dtype=np.float32)
        if cls == 0:
            # Indoor / Dialogue (3 sub-types: warm/neutral room, bright office, BLUE-LIT indoor studio!)
            sub = rng.choice([0, 0, 1, 2])
            if sub == 2:
                # Blue-lit indoor room / cool LED streamer setup -> MUST stay Indoor, NOT Ocean!
                top_l = u(0.20, 0.55); mid_l = u(0.28, 0.65); bot_l = u(0.18, 0.50)
                f[4], f[5], f[6] = u(0.22, 0.48), u(0.28, 0.52), u(0.38, 0.72)
                water_b = u(0.10, 0.36); sky_t = u(0.0, 0.14); skin = u(0.18, 0.65)
                eh = u(0.14, 0.42); ev = u(0.24, 0.58)
            elif sub == 1:
                top_l = u(0.45, 0.85); mid_l = u(0.42, 0.82); bot_l = u(0.35, 0.75)
                f[4], f[5], f[6] = u(0.45, 0.82), u(0.42, 0.80), u(0.38, 0.76)
                water_b = u(0.0, 0.12); sky_t = u(0.0, 0.12); skin = u(0.12, 0.58)
                eh = u(0.15, 0.45); ev = u(0.22, 0.55)
            else:
                top_l = u(0.22, 0.62); mid_l = u(0.28, 0.68); bot_l = u(0.20, 0.58)
                f[4], f[5], f[6] = u(0.32, 0.68), u(0.26, 0.58), u(0.20, 0.48)
                water_b = u(0.0, 0.10); sky_t = u(0.0, 0.08); skin = u(0.22, 0.75)
                eh = u(0.12, 0.38); ev = u(0.18, 0.52)
            f[0], f[1], f[2] = top_l, mid_l, bot_l
            f[3] = u(0.15, 0.55)
            f[7] = u(0.02, 0.34)
            f[8] = sky_t
            f[9] = water_b
            f[10] = u(0.0, 0.10)
            f[11] = u(0.0, 0.12)
            f[12] = u(0.0, 0.04)
            f[13] = u(0.02, 0.28)
            f[14] = skin
            f[15], f[16] = eh, ev
            f[17] = ev / (eh + ev + 0.02)
            f[18] = u(0.50, 0.88)
            f[19] = u(0.0, 0.22)
            f[20] = u(0.0, 0.30)
            f[21] = u(0.0, 0.25)
            f[22] = u(0.0, 0.20)
            f[23] = u(0.10, 0.40)
        elif cls == 1:
            # Rain & Storm
            f[0], f[1], f[2] = u(0.14, 0.48), u(0.12, 0.45), u(0.10, 0.38)
            f[3] = u(0.12, 0.52)
            f[4], f[5], f[6] = u(0.18, 0.42), u(0.22, 0.46), u(0.26, 0.54)
            f[7] = u(0.15, 0.58)
            f[8] = u(0.0, 0.20)
            f[9] = u(0.0, 0.24)
            f[10] = u(0.0, 0.18)
            f[11] = u(0.0, 0.06)
            f[12] = u(0.0, 0.03)
            f[13] = u(0.40, 0.96)
            f[14] = u(0.0, 0.14)
            eh = u(0.10, 0.35); ev = u(0.24, 0.68)
            f[15], f[16], f[17] = eh, ev, ev / (eh + ev + 0.02)
            f[18] = u(0.32, 0.62)
            f[19] = u(0.32, 0.95)
            f[20] = u(0.18, 0.80)
            f[21] = u(0.05, 0.45)
            f[22] = u(0.05, 0.40)
            f[23] = u(0.32, 0.82)
        elif cls == 2:
            # Ocean / Water
            f[0], f[1], f[2] = u(0.34, 0.82), u(0.22, 0.62), u(0.16, 0.52)
            f[3] = u(0.18, 0.58)
            f[4], f[5], f[6] = u(0.08, 0.35), u(0.30, 0.64), u(0.52, 0.92)
            f[7] = u(0.0, 0.22)
            f[8] = u(0.28, 0.95)
            f[9] = u(0.38, 0.96)
            f[10] = u(0.0, 0.16)
            f[11] = u(0.0, 0.08)
            f[12] = u(0.0, 0.06)
            f[13] = u(0.0, 0.26)
            f[14] = u(0.0, 0.12)
            eh = u(0.22, 0.65); ev = u(0.08, 0.34)
            f[15], f[16], f[17] = eh, ev, ev / (eh + ev + 0.02)
            f[18] = u(0.30, 0.60)
            f[19] = u(0.12, 0.68)
            f[20] = u(0.08, 0.58)
            f[21] = u(0.05, 0.55)
            f[22] = u(0.02, 0.35)
            f[23] = u(0.12, 0.45)
        elif cls == 3:
            # Forest / Nature
            f[0], f[1], f[2] = u(0.30, 0.78), u(0.22, 0.60), u(0.16, 0.48)
            f[3] = u(0.22, 0.68)
            f[4], f[5], f[6] = u(0.14, 0.40), u(0.36, 0.72), u(0.14, 0.45)
            f[7] = u(0.02, 0.28)
            f[8] = u(0.08, 0.75)
            f[9] = u(0.0, 0.24)
            f[10] = u(0.32, 0.96)
            f[11] = u(0.0, 0.10)
            f[12] = u(0.0, 0.03)
            f[13] = u(0.0, 0.18)
            f[14] = u(0.0, 0.16)
            eh = u(0.22, 0.60); ev = u(0.22, 0.60)
            f[15], f[16], f[17] = eh, ev, ev / (eh + ev + 0.02)
            f[18] = u(0.32, 0.62)
            f[19] = u(0.08, 0.52)
            f[20] = u(0.05, 0.45)
            f[21] = u(0.02, 0.42)
            f[22] = u(0.02, 0.30)
            f[23] = u(0.22, 0.58)
        elif cls == 4:
            # Fire / Action
            f[0], f[1], f[2] = u(0.22, 0.75), u(0.30, 0.85), u(0.24, 0.78)
            f[3] = u(0.32, 0.88)
            f[4], f[5], f[6] = u(0.55, 0.96), u(0.22, 0.56), u(0.04, 0.25)
            f[7] = u(0.04, 0.45)
            f[8] = u(0.0, 0.12)
            f[9] = u(0.0, 0.08)
            f[10] = u(0.0, 0.10)
            f[11] = u(0.26, 0.96)
            f[12] = u(0.0, 0.08)
            f[13] = u(0.0, 0.12)
            f[14] = u(0.0, 0.25)
            eh = u(0.20, 0.68); ev = u(0.20, 0.68)
            f[15], f[16], f[17] = eh, ev, ev / (eh + ev + 0.02)
            f[18] = u(0.45, 0.86)
            f[19] = u(0.25, 0.96)
            f[20] = u(0.25, 0.98)
            f[21] = u(0.10, 0.90)
            f[22] = u(0.12, 0.92)
            f[23] = u(0.20, 0.72)
        elif cls == 5:
            # Night City / Neon
            f[0], f[1], f[2] = u(0.05, 0.26), u(0.08, 0.34), u(0.08, 0.34)
            f[3] = u(0.26, 0.82)
            f[4], f[5], f[6] = u(0.10, 0.38), u(0.08, 0.36), u(0.16, 0.48)
            f[7] = u(0.36, 0.85)
            f[8] = u(0.0, 0.08)
            f[9] = u(0.0, 0.22)
            f[10] = u(0.0, 0.08)
            f[11] = u(0.0, 0.18)
            f[12] = u(0.05, 0.55)
            f[13] = u(0.0, 0.16)
            f[14] = u(0.0, 0.14)
            eh = u(0.16, 0.48); ev = u(0.28, 0.76)
            f[15], f[16], f[17] = eh, ev, ev / (eh + ev + 0.02)
            f[18] = u(0.38, 0.72)
            f[19] = u(0.08, 0.55)
            f[20] = u(0.08, 0.65)
            f[21] = u(0.05, 0.60)
            f[22] = u(0.04, 0.50)
            f[23] = u(0.15, 0.50)
        else:
            # Deep Space / Cave
            f[0], f[1], f[2] = u(0.01, 0.16), u(0.01, 0.18), u(0.01, 0.16)
            f[3] = u(0.04, 0.38)
            f[4], f[5], f[6] = u(0.02, 0.16), u(0.02, 0.16), u(0.03, 0.22)
            f[7] = u(0.56, 0.99)
            f[8] = u(0.0, 0.04)
            f[9] = u(0.0, 0.08)
            f[10] = u(0.0, 0.05)
            f[11] = u(0.0, 0.05)
            f[12] = u(0.0, 0.025)
            f[13] = u(0.0, 0.18)
            f[14] = u(0.0, 0.06)
            eh = u(0.02, 0.24); ev = u(0.02, 0.24)
            f[15], f[16], f[17] = eh, ev, ev / (eh + ev + 0.02)
            f[18] = u(0.35, 0.65)
            f[19] = u(0.0, 0.22)
            f[20] = u(0.0, 0.32)
            f[21] = u(0.0, 0.28)
            f[22] = u(0.0, 0.35)
            f[23] = u(0.18, 0.60)
        # Add realistic sensor/compression jitter
        f = np.clip(f + rng.normal(0.0, 0.018, size=24).astype(np.float32), 0.0, 1.0)
        return f

    for cls in range(7):
        for _ in range(n_per_class):
            X_list.append(sample_vec(cls))
            y_list.append(cls)

    X = np.vstack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    n_val = int(len(X) * 0.18)
    Xv, yv = X[:n_val], y[:n_val]
    Xt, yt = X[n_val:], y[n_val:]

    mean = Xt.mean(axis=0).astype(np.float32)
    std = (Xt.std(axis=0) + 1e-5).astype(np.float32)
    Xt_n = (Xt - mean) / std
    Xv_n = (Xv - mean) / std

    d_in, d_h1, d_h2, d_out = 24, 48, 32, 7
    W1 = (rng.standard_normal((d_in, d_h1)) * np.sqrt(2.0 / d_in)).astype(np.float32)
    b1 = np.zeros(d_h1, dtype=np.float32)
    W2 = (rng.standard_normal((d_h1, d_h2)) * np.sqrt(2.0 / d_h1)).astype(np.float32)
    b2 = np.zeros(d_h2, dtype=np.float32)
    W3 = (rng.standard_normal((d_h2, d_out)) * np.sqrt(2.0 / d_h2)).astype(np.float32)
    b3 = np.zeros(d_out, dtype=np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    m_a = [np.zeros_like(p) for p in params]
    v_a = [np.zeros_like(p) for p in params]
    step = 0
    lr, wd, bs = 3.5e-3, 1.5e-4, 128

    for ep in range(45):
        p_idx = rng.permutation(len(Xt_n))
        for i in range(0, len(Xt_n), bs):
            idx = p_idx[i : i + bs]
            xb, yb = Xt_n[idx], yt[idx]
            z1 = xb @ W1 + b1
            a1 = gelu(z1)
            z2 = a1 @ W2 + b2
            a2 = gelu(z2)
            probs = softmax(a2 @ W3 + b3)

            dl = probs.copy()
            dl[np.arange(len(xb)), yb] -= 1.0
            dl /= len(xb)

            gW3 = a2.T @ dl + wd * W3
            gb3 = dl.sum(axis=0)
            dz2 = (dl @ W3.T) * gelu_grad(z2)
            gW2 = a1.T @ dz2 + wd * W2
            gb2 = dz2.sum(axis=0)
            dz1 = (dz2 @ W2.T) * gelu_grad(z1)
            gW1 = xb.T @ dz1 + wd * W1
            gb1 = dz1.sum(axis=0)

            step += 1
            for k, g in enumerate([gW1, gb1, gW2, gb2, gW3, gb3]):
                m_a[k] = 0.9 * m_a[k] + 0.1 * g
                v_a[k] = 0.999 * v_a[k] + 0.001 * (g * g)
                params[k] -= lr * (m_a[k] / (1 - 0.9 ** step)) / (np.sqrt(v_a[k] / (1 - 0.999 ** step)) + 1e-8)

        if (ep + 1) % 15 == 0:
            pv = softmax(gelu(gelu(Xv_n @ W1 + b1) @ W2 + b2) @ W3 + b3)
            acc = float(np.mean(np.argmax(pv, axis=1) == yv)) * 100.0
            print(f"  VideoSpaceNet Epoch {ep+1:2d}/45 | val_acc={acc:.2f}%")

    return {
        "vs_mean": mean,
        "vs_std": std,
        "vs_W1": W1,
        "vs_b1": b1,
        "vs_W2": W2,
        "vs_b2": b2,
        "vs_W3": W3,
        "vs_b3": b3,
    }


def export_rust_weights_bin(npz_dict: dict, bin_path: str):
    import struct
    os.makedirs(os.path.dirname(bin_path), exist_ok=True)
    keys = sorted(npz_dict.keys())
    with open(bin_path, "wb") as f:
        f.write(b"SCQ5DAI4")
        f.write(struct.pack("<I", len(keys)))
        for k in keys:
            arr = np.asarray(npz_dict[k], dtype="<f4").ravel()
            kb = k.encode("utf-8")
            f.write(struct.pack("<II", len(kb), len(arr)))
            f.write(kb)
            f.write(arr.tobytes())
    print(f"Exported Rust binary weights to {bin_path} ({os.path.getsize(bin_path):,} bytes)")


def main():
    A_erb, U_erb, dct, centers_hz = build_erb_filterbanks()
    sc_weights = train_scene_net_v2(A_erb, dct)
    sm_weights = train_stem_mask_net(A_erb)
    ar_weights = train_arcane_bandsplit_net(A_erb)
    vs_weights = train_video_space_net()

    all_w = {
        "A_erb": A_erb,
        "U_erb": U_erb,
        "dct": dct,
        "erb_centers_hz": centers_hz,
        **sc_weights,
        **sm_weights,
        **ar_weights,
        **vs_weights,
    }
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(here, "src", "audio_ai_weights.npz")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, **all_w)
    print(f"\nSaved AudioSceneNet v2 + StemMaskNet + Arcane Band-Split + VideoSpaceNet to {out_path} ({os.path.getsize(out_path):,} bytes)")

    rust_bin = os.path.join(here, "rust_app", "assets", "ai_weights.bin")
    export_rust_weights_bin(all_w, rust_bin)


if __name__ == "__main__":
    main()
