//! Vocal Weight & Spectral Tilt estimator: `H1 - H2`, `H1* - H2*`, `H1 - A3`, `H1* - A3*`.
//!
//! Uses a pitch-adaptive Hanning window with zero-padded FFT + parabolic peak interpolation,
//! and applies the Iseli, Shue & Alwan (2007) formant amplitude correction to remove
//! vowel-induced formant boosts from `H1`, `H2`, and `A3`.

use std::f64::consts::PI;

use crate::formant::FormantPole;
use crate::math::{Complex, fft_in_place, hanning_window};

#[derive(Debug, Clone, Copy, Default)]
pub struct SpectralWeightMetrics {
    pub h1_h2_db: Option<f64>,
    pub h1_h2_corrected_db: Option<f64>,
    pub h1_a3_db: Option<f64>,
    pub h1_a3_corrected_db: Option<f64>,
}

/// Iseli, Shue & Alwan (2007) single-formant amplitude boost (dB) at `freq_hz`
/// relative to DC gain.
#[inline]
pub fn formant_boost_db(freq_hz: f64, pole: FormantPole, sample_rate: f64) -> f64 {
    let r = (-PI * pole.bandwidth_hz / sample_rate).exp();
    let r2 = r * r;
    let omega = 2.0 * PI * freq_hz / sample_rate;
    let omega_i = 2.0 * PI * pole.freq_hz / sample_rate;
    let num_base = 1.0 - 2.0 * r * omega_i.cos() + r2;
    let num = num_base * num_base;
    let den = (1.0 - 2.0 * r * (omega + omega_i).cos() + r2)
        * (1.0 - 2.0 * r * (omega - omega_i).cos() + r2);
    10.0 * (num.max(1e-18) / den.max(1e-18)).log10()
}

/// Find the highest parabolic-interpolated spectral peak (freq_hz, mag_db) within
/// `[target_hz - tol_hz, target_hz + tol_hz]`.
fn find_peak_db(spec_db: &[f64], bin_hz: f64, target_hz: f64, tol_hz: f64) -> Option<(f64, f64)> {
    if spec_db.len() < 4 || bin_hz <= 0.0 {
        return None;
    }
    let lo = (((target_hz - tol_hz) / bin_hz).floor() as isize).max(1) as usize;
    let hi = (((target_hz + tol_hz) / bin_hz).ceil() as isize)
        .min((spec_db.len() as isize) - 2) as usize;
    if lo > hi {
        return None;
    }

    let mut best_idx = lo;
    let mut best_val = spec_db[lo];
    for (idx, &v) in spec_db.iter().enumerate().take(hi + 1).skip(lo + 1) {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }

    let y0 = spec_db[best_idx - 1];
    let y1 = spec_db[best_idx];
    let y2 = spec_db[best_idx + 1];
    let denom = y0 - 2.0 * y1 + y2;
    let delta = if denom.abs() > 1e-12 {
        (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let peak_val = y1 - 0.25 * (y0 - y2) * delta;
    let peak_freq = ((best_idx as f64) + delta) * bin_hz;
    Some((peak_freq, peak_val))
}

/// Compute `H1-H2`, `H1*-H2*`, `H1-A3`, `H1*-A3*` around `center_idx` for a voiced frame.
pub fn compute_spectral_weight(
    samples: &[f64],
    sample_rate: f64,
    center_idx: isize,
    f0_hz: f64,
    formants: &[Option<FormantPole>; 4],
) -> SpectralWeightMetrics {
    if !f0_hz.is_finite() || f0_hz <= 20.0 || samples.is_empty() {
        return SpectralWeightMetrics::default();
    }

    let win_dur = (4.0 / f0_hz.max(75.0)).clamp(0.032, 0.045);
    let mut win_n = (win_dur * sample_rate).round() as usize;
    if win_n % 2 == 1 {
        win_n += 1;
    }
    let start = center_idx - (win_n as isize) / 2;
    let end = start + (win_n as isize);
    if start < 0 || (end as usize) > samples.len() || win_n < 16 {
        return SpectralWeightMetrics::default();
    }

    let slice = &samples[start as usize..end as usize];
    let mean = slice.iter().sum::<f64>() / (win_n as f64);
    let window = hanning_window(win_n);

    let nfft = (win_n * 4).max(8192).next_power_of_two();
    let mut buf = vec![Complex::zero(); nfft];
    for i in 0..win_n {
        buf[i].re = (slice[i] - mean) * window[i];
    }
    fft_in_place(&mut buf, false);

    let half = nfft / 2 + 1;
    let mut spec_db = Vec::with_capacity(half);
    for c in buf.iter().take(half) {
        let mag = c.abs().max(1e-12);
        spec_db.push(20.0 * mag.log10());
    }
    let bin_hz = sample_rate / (nfft as f64);

    let tol_h = (0.10 * f0_hz).max(12.0);
    let Some((f_h1, h1)) = find_peak_db(&spec_db, bin_hz, f0_hz, tol_h) else {
        return SpectralWeightMetrics::default();
    };
    let Some((f_h2, h2)) = find_peak_db(&spec_db, bin_hz, 2.0 * f0_hz, tol_h) else {
        return SpectralWeightMetrics::default();
    };

    let h1_h2_db = Some(h1 - h2);
    let mut h1_h2_corrected_db = None;
    let mut h1_a3_db = None;
    let mut h1_a3_corrected_db = None;

    if let (Some(p1), Some(p2)) = (formants[0], formants[1]) {
        let h1_star =
            h1 - formant_boost_db(f_h1, p1, sample_rate) - formant_boost_db(f_h1, p2, sample_rate);
        let h2_star =
            h2 - formant_boost_db(f_h2, p1, sample_rate) - formant_boost_db(f_h2, p2, sample_rate);
        h1_h2_corrected_db = Some(h1_star - h2_star);

        if let Some(p3) = formants[2] {
            let tol_a3 = (0.15 * p3.freq_hz).max(1.5 * f0_hz);
            if let Some((f_a3, a3)) = find_peak_db(&spec_db, bin_hz, p3.freq_hz, tol_a3) {
                h1_a3_db = Some(h1 - a3);
                let a3_star = a3
                    - formant_boost_db(f_a3, p1, sample_rate)
                    - formant_boost_db(f_a3, p2, sample_rate)
                    - formant_boost_db(f_a3, p3, sample_rate);
                h1_a3_corrected_db = Some(h1_star - a3_star);
            }
        }
    }

    SpectralWeightMetrics {
        h1_h2_db,
        h1_h2_corrected_db,
        h1_a3_db,
        h1_a3_corrected_db,
    }
}
