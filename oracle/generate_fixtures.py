#!/usr/bin/env python3
"""Generate synthetic acoustic test cases and Praat (parselmouth) golden fixtures.

The fixtures produced here serve as the offline ground-truth oracle for
`crates/dsp-core` regression tests (`cargo test`). Runtime delivery uses pure
Rust -> WASM with zero Python dependency.
"""

from __future__ import annotations

import json
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.signal import lfilter

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "fixtures"
AUDIO_DIR = FIXTURES_DIR / "audio"


@dataclass
class CaseSpec:
    name: str
    sample_rate: int
    duration_s: float
    description: str
    max_formant_hz: float
    pitch_floor_hz: float
    pitch_ceiling_hz: float
    ground_truth: dict
    generator: Callable[[int, float], np.ndarray]


def resonator_sos(freq_hz: float, bw_hz: float, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Second-order all-pole formant resonator normalized to unity DC gain."""
    r = math.exp(-math.pi * bw_hz / fs)
    theta = 2.0 * math.pi * freq_hz / fs
    a = np.array([1.0, -2.0 * r * math.cos(theta), r * r], dtype=np.float64)
    b = np.array([1.0 - 2.0 * r * math.cos(theta) + r * r], dtype=np.float64)
    return b, a


def synthesize_glottal_source(
    fs: int,
    duration_s: float,
    f0_fn: Callable[[np.ndarray], np.ndarray],
    open_quotient: float = 0.65,
    spectral_tilt_hz: float = 1200.0,
    aspiration_snr_db: float = 28.0,
    voiced_mask_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a realistic glottal excitation + lip radiation signal.

    Uses a smooth Rosenberg glottal pulse (first derivative = glottal flow
    derivative, second-order lip radiation balance approximated by a mild
    high-frequency tilt pole) plus configurable aspiration noise so healthy
    vowels have realistic HNR (~18-26 dB) and breathy vowels drop below 12 dB.
    """
    rng = np.random.default_rng(seed)
    n = int(round(fs * duration_s))
    t = np.arange(n, dtype=np.float64) / fs
    f0 = f0_fn(t)

    # Accumulate instantaneous phase in [0, 1)
    phase = np.cumsum(f0 / fs) % 1.0

    # Rosenberg glottal pulse with smooth return phase
    tp = open_quotient * 0.70
    tn = open_quotient * 0.30
    flow = np.zeros(n, dtype=np.float64)
    open_mask = phase < tp
    close_mask = (phase >= tp) & (phase < tp + tn)
    flow[open_mask] = 0.5 * (1.0 - np.cos(math.pi * phase[open_mask] / tp))
    flow[close_mask] = np.cos(0.5 * math.pi * (phase[close_mask] - tp) / tn)

    # Lip radiation (+6 dB/oct) on glottal flow -> glottal derivative (~ -6 dB/oct overall)
    source = np.diff(flow, prepend=flow[0]) * fs
    # Add mild extra differentiation + tilt pole to model breathier vs pressed closure
    # Higher spectral_tilt_hz => flatter spectrum (heavier weight); lower => steeper (lighter weight)
    alpha_tilt = math.exp(-2.0 * math.pi * spectral_tilt_hz / fs)
    source = lfilter([1.0 - alpha_tilt], [1.0, -alpha_tilt], source)
    # Remove any sub-50 Hz DC drift from integration
    alpha_dc = math.exp(-2.0 * math.pi * 40.0 / fs)
    source = lfilter([1.0, -1.0], [1.0, -alpha_dc], source)

    # Smooth fade-in / fade-out envelope (20 ms)
    fade_n = min(int(0.02 * fs), n // 4)
    env = np.ones(n, dtype=np.float64)
    if fade_n > 0:
        ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(fade_n) / fade_n))
        env[:fade_n] = ramp
        env[-fade_n:] = ramp[::-1]

    if voiced_mask_fn is not None:
        env = env * voiced_mask_fn(t)

    source = source * env

    if aspiration_snr_db is not None:
        sig_rms = np.sqrt(np.mean(source**2) + 1e-18)
        noise = rng.standard_normal(n)
        noise = lfilter([1.0, -0.7], [1.0, -0.3], noise)
        noise_rms = np.sqrt(np.mean(noise**2) + 1e-18)
        target_noise_rms = sig_rms * (10.0 ** (-aspiration_snr_db / 20.0))
        source = source + noise * (target_noise_rms / noise_rms) * env

    return source


def apply_static_formants(
    source: np.ndarray,
    fs: int,
    formants: list[tuple[float, float]],
) -> np.ndarray:
    """Cascade of 2nd-order formant resonators plus lip radiation."""
    y = source.copy()
    for freq, bw in formants:
        b, a = resonator_sos(freq, bw, fs)
        y = lfilter(b, a, y)
    # Normalize peak to 0.85
    peak = np.max(np.abs(y))
    if peak > 0:
        y = 0.85 * y / peak
    return y


def apply_time_varying_formants(
    source: np.ndarray,
    fs: int,
    formant_traj: list[tuple[Callable[[np.ndarray], np.ndarray], float]],
) -> np.ndarray:
    """Sample-by-sample time-varying cascade resonator for dynamic vowel glide."""
    n = len(source)
    t = np.arange(n, dtype=np.float64) / fs
    y = source.copy()
    for freq_fn, bw in formant_traj:
        freqs = freq_fn(t)
        r = math.exp(-math.pi * bw / fs)
        r2 = r * r
        out = np.zeros(n, dtype=np.float64)
        y1 = 0.0
        y2 = 0.0
        for i in range(n):
            c = 2.0 * r * math.cos(2.0 * math.pi * freqs[i] / fs)
            gain = 1.0 - c + r2
            val = gain * y[i] + c * y1 - r2 * y2
            out[i] = val
            y2 = y1
            y1 = val
        y = out
    peak = np.max(np.abs(y))
    if peak > 0:
        y = 0.85 * y / peak
    return y


def formant_boost_db(freq_hz: float, f_i: float, b_i: float, fs: float) -> float:
    """Iseli, Shue & Alwan (2007) single-formant amplitude boost in dB relative to DC."""
    r = math.exp(-math.pi * b_i / fs)
    omega = 2.0 * math.pi * freq_hz / fs
    omega_i = 2.0 * math.pi * f_i / fs
    num = (1.0 - 2.0 * r * math.cos(omega_i) + r * r) ** 2
    den = (1.0 - 2.0 * r * math.cos(omega + omega_i) + r * r) * (
        1.0 - 2.0 * r * math.cos(omega - omega_i) + r * r
    )
    return 10.0 * math.log10(max(num, 1e-18) / max(den, 1e-18))


def extract_spectral_tilt_at_time(
    samples: np.ndarray,
    fs: int,
    center_t: float,
    f0: float,
    formants_fb: list[tuple[float, float]],
) -> dict[str, float | None]:
    """Compute H1-H2, H1*-H2*, H1-A3, H1*-A3* using a windowed zero-padded FFT."""
    win_dur = max(0.032, min(0.045, 4.0 / max(f0, 75.0)))
    win_n = int(round(win_dur * fs))
    if win_n % 2 == 1:
        win_n += 1
    center_idx = int(round(center_t * fs))
    start = center_idx - win_n // 2
    end = start + win_n
    if start < 0 or end > len(samples):
        return {
            "h1_h2_db": None,
            "h1_h2_corrected_db": None,
            "h1_a3_db": None,
            "h1_a3_corrected_db": None,
        }

    frame = samples[start:end].astype(np.float64)
    frame = frame - np.mean(frame)
    window = np.hanning(win_n)
    windowed = frame * window

    nfft = 1
    while nfft < max(8192, win_n * 4):
        nfft *= 2
    spec = np.abs(np.fft.rfft(windowed, n=nfft))
    spec_db = 20.0 * np.log10(np.maximum(spec, 1e-12))
    bin_hz = fs / nfft

    def peak_db(target_hz: float, tol_hz: float) -> tuple[float, float] | None:
        lo = max(1, int(math.floor((target_hz - tol_hz) / bin_hz)))
        hi = min(len(spec_db) - 2, int(math.ceil((target_hz + tol_hz) / bin_hz)))
        if lo > hi:
            return None
        idx = lo + int(np.argmax(spec_db[lo : hi + 1]))
        # Parabolic refinement
        y0, y1, y2 = spec_db[idx - 1], spec_db[idx], spec_db[idx + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = max(-0.5, min(0.5, delta))
        peak_val = y1 - 0.25 * (y0 - y2) * delta
        peak_freq = (idx + delta) * bin_hz
        return peak_freq, peak_val

    h1_res = peak_db(f0, max(12.0, 0.10 * f0))
    h2_res = peak_db(2.0 * f0, max(12.0, 0.10 * f0))
    if h1_res is None or h2_res is None:
        return {
            "h1_h2_db": None,
            "h1_h2_corrected_db": None,
            "h1_a3_db": None,
            "h1_a3_corrected_db": None,
        }
    f_h1, h1 = h1_res
    f_h2, h2 = h2_res
    h1_h2 = h1 - h2

    h1_h2_corr = None
    h1_a3 = None
    h1_a3_corr = None

    if len(formants_fb) >= 2:
        (f1, b1), (f2, b2) = formants_fb[0], formants_fb[1]
        h1_star = h1 - formant_boost_db(f_h1, f1, b1, fs) - formant_boost_db(f_h1, f2, b2, fs)
        h2_star = h2 - formant_boost_db(f_h2, f1, b1, fs) - formant_boost_db(f_h2, f2, b2, fs)
        h1_h2_corr = h1_star - h2_star

        if len(formants_fb) >= 3:
            f3, b3 = formants_fb[2]
            a3_res = peak_db(f3, max(0.15 * f3, 1.5 * f0))
            if a3_res is not None:
                f_a3, a3 = a3_res
                h1_a3 = h1 - a3
                a3_star = (
                    a3
                    - formant_boost_db(f_a3, f1, b1, fs)
                    - formant_boost_db(f_a3, f2, b2, fs)
                    - formant_boost_db(f_a3, f3, b3, fs)
                )
                h1_a3_corr = h1_star - a3_star

    return {
        "h1_h2_db": h1_h2,
        "h1_h2_corrected_db": h1_h2_corr,
        "h1_a3_db": h1_a3,
        "h1_a3_corrected_db": h1_a3_corr,
    }


def delta_f_reby(f_list: list[float]) -> float | None:
    """Reby & McComb (2003) regression formant dispersion ΔF."""
    if len(f_list) < 3:
        return None
    n = min(len(f_list), 4)
    num = 0.0
    den = 0.0
    for idx in range(n):
        k = (2 * (idx + 1) - 1) / 2.0
        num += k * f_list[idx]
        den += k * k
    return num / den


def write_wav_pcm16(path: Path, samples: np.ndarray, fs: int) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(pcm.tobytes())


def read_wav_pcm16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        fs = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    return pcm, fs


def analyze_with_praat(spec: CaseSpec, wav_path: Path) -> dict:
    """Run Praat (parselmouth) analysis on the exact PCM16 WAV file."""
    samples, fs = read_wav_pcm16(wav_path)
    snd = parselmouth.Sound(str(wav_path))

    time_step = 0.01
    pitch = snd.to_pitch_ac(
        time_step=time_step,
        pitch_floor=spec.pitch_floor_hz,
        max_number_of_candidates=15,
        very_accurate=False,
        silence_threshold=0.03,
        voicing_threshold=0.45,
        octave_cost=0.01,
        octave_jump_cost=0.35,
        voiced_unvoiced_cost=0.14,
        pitch_ceiling=spec.pitch_ceiling_hz,
    )

    harmonicity = snd.to_harmonicity_ac(
        time_step=time_step,
        minimum_pitch=spec.pitch_floor_hz,
        silence_threshold=0.03,
        periods_per_window=4.5,
    )

    formant = snd.to_formant_burg(
        time_step=time_step,
        max_number_of_formants=5.0,
        maximum_formant=spec.max_formant_hz,
        window_length=0.025,
        pre_emphasis_from=50.0,
    )

    frames = []
    xs = pitch.xs()
    for t in xs:
        f0 = float(pitch.get_value_at_time(t))
        if not math.isfinite(f0) or f0 <= 0.0:
            f0_val = None
        else:
            f0_val = f0

        hnr = float(harmonicity.get_value(t))
        hnr_val = hnr if math.isfinite(hnr) and hnr > -150.0 else None

        raw_fb_pairs = []
        for idx in range(1, 6):
            fi = float(call(formant, "Get value at time", idx, t, "Hertz", "Linear"))
            bi = float(call(formant, "Get bandwidth at time", idx, t, "Hertz", "Linear"))
            if math.isfinite(fi) and fi > 0.0 and math.isfinite(bi) and bi > 0.0:
                raw_fb_pairs.append((fi, bi))

        # Screen out spurious ultra-wide glottal-slope poles (B >= 700 Hz), keeping
        # true vocal-tract resonances for F1..F4, ΔF, and Iseli formant correction.
        fb_pairs = [(f, b) for (f, b) in raw_fb_pairs if b < 700.0][:4]
        f_vals = [fb_pairs[i][0] if i < len(fb_pairs) else None for i in range(4)]
        b_vals = [fb_pairs[i][1] if i < len(fb_pairs) else None for i in range(4)]

        valid_fs = [v for v in f_vals if v is not None]
        df_val = delta_f_reby(valid_fs)

        if f0_val is not None:
            tilt = extract_spectral_tilt_at_time(samples, fs, t, f0_val, fb_pairs)
        else:
            tilt = {
                "h1_h2_db": None,
                "h1_h2_corrected_db": None,
                "h1_a3_db": None,
                "h1_a3_corrected_db": None,
            }

        frames.append(
            {
                "time_s": round(float(t), 6),
                "f0_hz": round(f0_val, 3) if f0_val is not None else None,
                "hnr_db": round(hnr_val, 3) if hnr_val is not None else None,
                "f1_hz": round(f_vals[0], 2) if f_vals[0] is not None else None,
                "f2_hz": round(f_vals[1], 2) if f_vals[1] is not None else None,
                "f3_hz": round(f_vals[2], 2) if f_vals[2] is not None else None,
                "f4_hz": round(f_vals[3], 2) if f_vals[3] is not None else None,
                "b1_hz": round(b_vals[0], 2) if b_vals[0] is not None else None,
                "b2_hz": round(b_vals[1], 2) if b_vals[1] is not None else None,
                "b3_hz": round(b_vals[2], 2) if b_vals[2] is not None else None,
                "b4_hz": round(b_vals[3], 2) if b_vals[3] is not None else None,
                "delta_f_hz": round(df_val, 2) if df_val is not None else None,
                "h1_h2_db": round(tilt["h1_h2_db"], 3) if tilt["h1_h2_db"] is not None else None,
                "h1_h2_corrected_db": (
                    round(tilt["h1_h2_corrected_db"], 3)
                    if tilt["h1_h2_corrected_db"] is not None
                    else None
                ),
                "h1_a3_db": round(tilt["h1_a3_db"], 3) if tilt["h1_a3_db"] is not None else None,
                "h1_a3_corrected_db": (
                    round(tilt["h1_a3_corrected_db"], 3)
                    if tilt["h1_a3_corrected_db"] is not None
                    else None
                ),
            }
        )

    def median_of(key: str, voiced_only: bool = True) -> float | None:
        vals = [
            fr[key]
            for fr in frames
            if fr[key] is not None and (not voiced_only or fr["f0_hz"] is not None)
        ]
        if not vals:
            return None
        return round(float(np.median(vals)), 3)

    voiced_f0s = [fr["f0_hz"] for fr in frames if fr["f0_hz"] is not None]
    intonation_span_st = None
    if len(voiced_f0s) >= 3:
        p10, p90 = np.percentile(voiced_f0s, [10, 90])
        if p10 > 0:
            intonation_span_st = round(float(12.0 * math.log2(p90 / p10)), 3)

    summary = {
        "voiced_frame_count": len(voiced_f0s),
        "total_frame_count": len(frames),
        "f0_median_hz": median_of("f0_hz"),
        "intonation_span_st": intonation_span_st,
        "hnr_median_db": median_of("hnr_db"),
        "f1_median_hz": median_of("f1_hz"),
        "f2_median_hz": median_of("f2_hz"),
        "f3_median_hz": median_of("f3_hz"),
        "f4_median_hz": median_of("f4_hz"),
        "delta_f_median_hz": median_of("delta_f_hz"),
        "h1_h2_median_db": median_of("h1_h2_db"),
        "h1_h2_corrected_median_db": median_of("h1_h2_corrected_db"),
        "h1_a3_median_db": median_of("h1_a3_db"),
        "h1_a3_corrected_median_db": median_of("h1_a3_corrected_db"),
    }

    return {
        "name": spec.name,
        "wav_file": f"audio/{wav_path.name}",
        "sample_rate": fs,
        "duration_s": spec.duration_s,
        "description": spec.description,
        "config": {
            "time_step_s": time_step,
            "pitch_floor_hz": spec.pitch_floor_hz,
            "pitch_ceiling_hz": spec.pitch_ceiling_hz,
            "max_formant_hz": spec.max_formant_hz,
        },
        "ground_truth": spec.ground_truth,
        "praat_summary": summary,
        "praat_frames": frames,
    }


def build_cases() -> list[CaseSpec]:
    return [
        CaseSpec(
            name="fem_vowel_a_195hz",
            sample_rate=48000,
            duration_s=0.60,
            description="Female-typical sustained /a/ at 195 Hz, light vocal weight",
            max_formant_hz=5500.0,
            pitch_floor_hz=75.0,
            pitch_ceiling_hz=600.0,
            ground_truth={
                "f0_hz": 195.0,
                "formants_hz": [850.0, 1220.0, 2810.0, 3850.0],
                "delta_f_hz": round(delta_f_reby([850.0, 1220.0, 2810.0, 3850.0]), 2),
                "weight_profile": "light",
            },
            generator=lambda fs, dur: apply_static_formants(
                synthesize_glottal_source(
                    fs,
                    dur,
                    lambda t: np.full_like(t, 195.0),
                    open_quotient=0.72,
                    spectral_tilt_hz=1100.0,
                    aspiration_snr_db=26.0,
                    seed=101,
                ),
                fs,
                [(850.0, 80.0), (1220.0, 95.0), (2810.0, 130.0), (3850.0, 170.0), (4950.0, 220.0)],
            ),
        ),
        CaseSpec(
            name="fem_vowel_i_210hz",
            sample_rate=48000,
            duration_s=0.60,
            description="Female-typical sustained /i/ at 210 Hz (low F1 near H2, tests H1*-H2*)",
            max_formant_hz=5500.0,
            pitch_floor_hz=75.0,
            pitch_ceiling_hz=600.0,
            ground_truth={
                "f0_hz": 210.0,
                "formants_hz": [310.0, 2790.0, 3310.0, 4150.0],
                "delta_f_hz": round(delta_f_reby([310.0, 2790.0, 3310.0, 4150.0]), 2),
                "weight_profile": "light",
            },
            generator=lambda fs, dur: apply_static_formants(
                synthesize_glottal_source(
                    fs,
                    dur,
                    lambda t: np.full_like(t, 210.0),
                    open_quotient=0.72,
                    spectral_tilt_hz=1200.0,
                    aspiration_snr_db=26.0,
                    seed=102,
                ),
                fs,
                [(310.0, 60.0), (2790.0, 110.0), (3310.0, 140.0), (4150.0, 180.0), (5050.0, 220.0)],
            ),
        ),
        CaseSpec(
            name="fem_vowel_u_180hz",
            sample_rate=48000,
            duration_s=0.60,
            description="Female-typical sustained /u/ at 180 Hz (close F1/F2)",
            max_formant_hz=5500.0,
            pitch_floor_hz=75.0,
            pitch_ceiling_hz=600.0,
            ground_truth={
                "f0_hz": 180.0,
                "formants_hz": [370.0, 950.0, 2670.0, 3750.0],
                "delta_f_hz": round(delta_f_reby([370.0, 950.0, 2670.0, 3750.0]), 2),
                "weight_profile": "light",
            },
            generator=lambda fs, dur: apply_static_formants(
                synthesize_glottal_source(
                    fs,
                    dur,
                    lambda t: np.full_like(t, 180.0),
                    open_quotient=0.68,
                    spectral_tilt_hz=1200.0,
                    aspiration_snr_db=26.0,
                    seed=103,
                ),
                fs,
                [(370.0, 65.0), (950.0, 85.0), (2670.0, 125.0), (3750.0, 165.0), (4850.0, 210.0)],
            ),
        ),
        CaseSpec(
            name="masc_vowel_a_115hz",
            sample_rate=48000,
            duration_s=0.60,
            description="Baseline male-typical /a/ at 115 Hz, heavier vocal weight",
            max_formant_hz=5500.0,
            pitch_floor_hz=75.0,
            pitch_ceiling_hz=600.0,
            ground_truth={
                "f0_hz": 115.0,
                "formants_hz": [710.0, 1100.0, 2450.0, 3400.0],
                "delta_f_hz": round(delta_f_reby([710.0, 1100.0, 2450.0, 3400.0]), 2),
                "weight_profile": "heavy",
            },
            generator=lambda fs, dur: apply_static_formants(
                synthesize_glottal_source(
                    fs,
                    dur,
                    lambda t: np.full_like(t, 115.0),
                    open_quotient=0.38,
                    spectral_tilt_hz=3800.0,
                    aspiration_snr_db=28.0,
                    seed=104,
                ),
                fs,
                [(710.0, 75.0), (1100.0, 90.0), (2450.0, 120.0), (3400.0, 150.0), (4450.0, 200.0)],
            ),
        ),
        CaseSpec(
            name="fem_intonation_contour",
            sample_rate=48000,
            duration_s=1.00,
            description="Dynamic phrase: pitch contour 165->235->175 Hz, vowel glide /a/->/e/, brief pause",
            max_formant_hz=5500.0,
            pitch_floor_hz=75.0,
            pitch_ceiling_hz=600.0,
            ground_truth={
                "f0_range_hz": [165.0, 235.0],
                "has_unvoiced_pause": True,
            },
            generator=lambda fs, dur: apply_time_varying_formants(
                synthesize_glottal_source(
                    fs,
                    dur,
                    lambda t: 165.0 + 70.0 * np.sin(math.pi * t / dur) ** 2,
                    open_quotient=0.70,
                    spectral_tilt_hz=1200.0,
                    aspiration_snr_db=25.0,
                    voiced_mask_fn=lambda t: np.where((t > 0.45) & (t < 0.58), 0.0, 1.0),
                    seed=105,
                ),
                fs,
                [
                    (lambda t: 820.0 - 280.0 * (t / dur), 80.0),
                    (lambda t: 1250.0 + 950.0 * (t / dur), 100.0),
                    (lambda t: 2800.0 + 180.0 * (t / dur), 130.0),
                    (lambda t: 3850.0 + 120.0 * (t / dur), 170.0),
                    (lambda t: np.full_like(t, 4950.0), 220.0),
                ],
            ),
        ),
        CaseSpec(
            name="breathy_low_hnr_guardrail",
            sample_rate=48000,
            duration_s=0.60,
            description="Breathy female-range voice at 200 Hz with heavy aspiration noise (HNR guardrail)",
            max_formant_hz=5500.0,
            pitch_floor_hz=75.0,
            pitch_ceiling_hz=600.0,
            ground_truth={
                "f0_hz": 200.0,
                "expected_guardrail": "breathy",
            },
            generator=lambda fs, dur: apply_static_formants(
                synthesize_glottal_source(
                    fs,
                    dur,
                    lambda t: np.full_like(t, 200.0),
                    open_quotient=0.78,
                    spectral_tilt_hz=900.0,
                    aspiration_snr_db=-3.0,
                    seed=106,
                ),
                fs,
                [(780.0, 85.0), (1450.0, 100.0), (2850.0, 140.0), (3900.0, 180.0), (4950.0, 220.0)],
            ),
        ),
        CaseSpec(
            name="fem_vowel_e_175hz_16k",
            sample_rate=16000,
            duration_s=0.60,
            description="16 kHz female-typical /e/ at 175 Hz (tests non-48kHz resampling)",
            max_formant_hz=5500.0,
            pitch_floor_hz=75.0,
            pitch_ceiling_hz=600.0,
            ground_truth={
                "f0_hz": 175.0,
                "formants_hz": [530.0, 2200.0, 2950.0, 3950.0],
                "delta_f_hz": round(delta_f_reby([530.0, 2200.0, 2950.0, 3950.0]), 2),
                "weight_profile": "light",
            },
            generator=lambda fs, dur: apply_static_formants(
                synthesize_glottal_source(
                    fs,
                    dur,
                    lambda t: np.full_like(t, 175.0),
                    open_quotient=0.68,
                    spectral_tilt_hz=1200.0,
                    aspiration_snr_db=26.0,
                    seed=107,
                ),
                fs,
                [(530.0, 70.0), (2200.0, 100.0), (2950.0, 130.0), (3950.0, 175.0), (4950.0, 220.0)],
            ),
        ),
        CaseSpec(
            name="fem_high_260hz_bright",
            sample_rate=48000,
            duration_s=0.60,
            description="Bright higher-pitched female voice at 260 Hz (verifies no octave halving)",
            max_formant_hz=5500.0,
            pitch_floor_hz=75.0,
            pitch_ceiling_hz=600.0,
            ground_truth={
                "f0_hz": 260.0,
                "formants_hz": [620.0, 2350.0, 3150.0, 4200.0],
                "delta_f_hz": round(delta_f_reby([620.0, 2350.0, 3150.0, 4200.0]), 2),
                "weight_profile": "light",
            },
            generator=lambda fs, dur: apply_static_formants(
                synthesize_glottal_source(
                    fs,
                    dur,
                    lambda t: np.full_like(t, 260.0),
                    open_quotient=0.75,
                    spectral_tilt_hz=1000.0,
                    aspiration_snr_db=25.0,
                    seed=108,
                ),
                fs,
                [(620.0, 75.0), (2350.0, 105.0), (3150.0, 140.0), (4200.0, 180.0), (5050.0, 220.0)],
            ),
        ),
    ]


def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    results = []

    for spec in cases:
        samples = spec.generator(spec.sample_rate, spec.duration_s)
        wav_path = AUDIO_DIR / f"{spec.name}.wav"
        write_wav_pcm16(wav_path, samples, spec.sample_rate)
        entry = analyze_with_praat(spec, wav_path)
        results.append(entry)
        s = entry["praat_summary"]
        print(
            f"[oracle] {spec.name:28s} | "
            f"f0={s['f0_median_hz']} Hz | "
            f"F1..F4=({s['f1_median_hz']}, {s['f2_median_hz']}, {s['f3_median_hz']}, {s['f4_median_hz']}) | "
            f"ΔF={s['delta_f_median_hz']} Hz | "
            f"H1-H2={s['h1_h2_median_db']} (corr={s['h1_h2_corrected_median_db']}) dB | "
            f"H1-A3={s['h1_a3_median_db']} dB | "
            f"HNR={s['hnr_median_db']} dB"
        )

    out_path = FIXTURES_DIR / "oracle.json"
    out_path.write_text(
        json.dumps(
            {
                "generator": "oracle/generate_fixtures.py",
                "parselmouth_version": parselmouth.__version__,
                "praat_version": parselmouth.PRAAT_VERSION,
                "cases": results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nWrote {len(results)} golden cases to {out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
