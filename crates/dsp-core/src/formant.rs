//! Praat-equivalent Burg LPC formant estimator (`F1..F4` + bandwidths `B1..B4` + `ΔF`).
//!
//! Pipeline:
//! 1. Bandlimited resample to `2 * max_formant_hz` (typically 11 kHz for female voices)
//! 2. 50 Hz first-order pre-emphasis
//! 3. Praat Gaussian window (`physical_duration = 2 * window_length_s`)
//! 4. Burg lattice LPC (`order = round(2 * num_formants)`)
//! 5. Complex polynomial root finding via Aberth-Ehrlich iteration
//! 6. Safety-margin & bandwidth screening (`B < max_bandwidth_hz`) + optional continuity tracking
//! 7. Reby & McComb (2003) regression formant dispersion `ΔF`

use std::f64::consts::PI;

use crate::math::{Complex, praat_gaussian_window};
use crate::resample::{resample_bandlimited, resample_window_at};

#[derive(Debug, Clone, Copy)]
pub struct FormantConfig {
    pub max_formant_hz: f64,
    pub num_formants: f64,
    pub window_length_s: f64,
    pub pre_emphasis_from_hz: f64,
    pub safety_margin_hz: f64,
    /// Upper bandwidth cutoff to reject broad glottal-slope LPC poles.
    pub max_bandwidth_hz: f64,
}

impl Default for FormantConfig {
    fn default() -> Self {
        Self {
            max_formant_hz: 5500.0,
            num_formants: 5.0,
            window_length_s: 0.025,
            pre_emphasis_from_hz: 50.0,
            safety_margin_hz: 50.0,
            max_bandwidth_hz: 950.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FormantPole {
    pub freq_hz: f64,
    pub bandwidth_hz: f64,
}

#[derive(Debug, Clone, Default)]
pub struct FormantFrame {
    /// Raw Praat-style Burg poles within `(safety_margin, max_formant - safety_margin)`.
    pub raw_poles: Vec<FormantPole>,
    /// Bandwidth-screened vocal-tract formants `[F1, F2, F3, F4]`.
    pub formants: [Option<FormantPole>; 4],
    /// Reby & McComb (2003) regression formant dispersion `ΔF` (Hz).
    pub delta_f_hz: Option<f64>,
}

/// Apply Praat-style first-order pre-emphasis: `y[n] = x[n] - exp(-2*pi*f/sr) * x[n-1]`.
pub fn apply_pre_emphasis(signal: &[f64], sample_rate: f64, from_hz: f64) -> Vec<f64> {
    if signal.is_empty() || from_hz <= 0.0 {
        return signal.to_vec();
    }
    let alpha = (-2.0 * PI * from_hz / sample_rate).exp();
    let mut out = Vec::with_capacity(signal.len());
    out.push(signal[0]);
    for i in 1..signal.len() {
        out.push(signal[i] - alpha * signal[i - 1]);
    }
    out
}

/// Burg lattice LPC solver returning monic polynomial coefficients `[1.0, a_1, ..., a_order]`
/// for `A(z) = 1 + a_1 z^-1 + ... + a_p z^-p`.
///
/// Guarantees all roots lie strictly inside the unit circle.
pub fn burg_lpc(frame: &[f64], order: usize) -> Option<Vec<f64>> {
    let n = frame.len();
    if n <= order + 1 || order == 0 {
        return None;
    }

    let mut energy = 0.0;
    for &x in frame {
        energy += x * x;
    }
    if energy <= 1e-24 || !energy.is_finite() {
        return None;
    }

    let mut a = vec![0.0_f64; order + 1];
    a[0] = 1.0;
    let mut a_prev = vec![0.0_f64; order + 1];

    let mut b1 = frame.to_vec();
    let mut b2 = frame.to_vec();

    for m in 1..=order {
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..(n - m) {
            let f = b2[i + 1];
            let b = b1[i];
            num += f * b;
            den += f * f + b * b;
        }
        if den <= 1e-24 || !den.is_finite() {
            break;
        }
        let mu = (-2.0 * num / den).clamp(-0.99999999, 0.99999999);

        a_prev[..=m].copy_from_slice(&a[..=m]);
        a[m] = mu;
        for k in 1..m {
            a[k] = a_prev[k] + mu * a_prev[m - k];
        }

        // Update forward (b2) and backward (b1) prediction errors in place
        for i in 0..(n - m) {
            let b_old = b1[i];
            let f_old = b2[i + 1];
            b1[i] = b_old + mu * f_old;
            b2[i] = f_old + mu * b_old;
        }
    }

    Some(a)
}

/// Evaluate monic polynomial `P(z) = c[0]*z^p + c[1]*z^(p-1) + ... + c[p]` and its derivative
/// using Horner's scheme.
#[inline]
fn eval_poly_and_deriv(coeffs: &[f64], z: Complex) -> (Complex, Complex) {
    let mut p = Complex::new(coeffs[0], 0.0);
    let mut dp = Complex::zero();
    for &c in &coeffs[1..] {
        dp = dp.mul(z).add(p);
        p = p.mul(z).add(Complex::new(c, 0.0));
    }
    (p, dp)
}

/// Find all complex roots of `c[0]*z^p + c[1]*z^(p-1) + ... + c[p] = 0` via
/// Aberth-Ehrlich simultaneous cubic-convergence iteration.
pub fn find_poly_roots_aberth(coeffs: &[f64]) -> Vec<Complex> {
    if coeffs.len() <= 1 {
        return Vec::new();
    }
    let degree = coeffs.len() - 1;
    let lead = coeffs[0];
    if lead.abs() < 1e-24 {
        return Vec::new();
    }

    let mut norm = Vec::with_capacity(coeffs.len());
    for &c in coeffs {
        norm.push(c / lead);
    }

    // Asymmetric circle initialization inside the unit circle
    let mut roots: Vec<Complex> = (0..degree)
        .map(|k| {
            let theta = 2.0 * PI * (k as f64) / (degree as f64) + 0.1379;
            let r = 0.85 + 0.05 * ((k as f64) * 1.7).sin();
            Complex::from_polar(r, theta)
        })
        .collect();

    for _iter in 0..96 {
        let mut max_step = 0.0_f64;
        for k in 0..degree {
            let zk = roots[k];
            let (p, dp) = eval_poly_and_deriv(&norm, zk);
            if p.abs() < 1e-14 {
                continue;
            }
            if dp.norm_sq() < 1e-28 {
                // Tiny perturbation to escape a saddle point
                roots[k] = zk.add(Complex::new(1e-5, 1e-5));
                continue;
            }
            let newton = p.div(dp);
            let mut sum = Complex::zero();
            for j in 0..degree {
                if j == k {
                    continue;
                }
                let diff = zk.sub(roots[j]);
                if diff.norm_sq() > 1e-28 {
                    sum = sum.add(Complex::new(1.0, 0.0).div(diff));
                }
            }
            let denom = Complex::new(1.0, 0.0).sub(newton.mul(sum));
            let step = if denom.norm_sq() > 1e-28 {
                newton.div(denom)
            } else {
                newton
            };
            roots[k] = zk.sub(step);
            let step_mag = step.abs();
            if step_mag > max_step {
                max_step = step_mag;
            }
        }
        if max_step < 1e-12 {
            break;
        }
    }

    roots
}

/// Convert LPC coefficients into sorted positive-frequency formant poles.
pub fn poles_from_lpc(coeffs: &[f64], sample_rate: f64, cfg: &FormantConfig) -> Vec<FormantPole> {
    let roots = find_poly_roots_aberth(coeffs);
    let mut poles = Vec::new();
    let max_f = (cfg.max_formant_hz - cfg.safety_margin_hz).min(0.5 * sample_rate - cfg.safety_margin_hz);
    let min_f = cfg.safety_margin_hz;

    for z in roots {
        // Keep strictly upper half-plane conjugate poles (positive non-DC/non-Nyquist frequencies)
        if z.im <= 1e-10 {
            continue;
        }
        let mut r = z.abs();
        if r <= 1e-12 {
            continue;
        }
        if r >= 1.0 {
            r = 1.0 / r;
        }
        let freq = z.arg() * sample_rate / (2.0 * PI);
        let bw = -r.ln() * sample_rate / PI;
        if freq > min_f && freq < max_f && bw > 0.0 && bw.is_finite() {
            poles.push(FormantPole {
                freq_hz: freq,
                bandwidth_hz: bw,
            });
        }
    }

    poles.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
    poles
}

/// Reby & McComb (2003) regression formant dispersion `ΔF` (Hz).
pub fn compute_delta_f(formants: &[Option<FormantPole>; 4]) -> Option<f64> {
    let mut num = 0.0;
    let mut den = 0.0;
    let mut count = 0usize;
    for (idx, pole_opt) in formants.iter().enumerate() {
        if let Some(pole) = pole_opt {
            let k = (2 * (idx + 1) - 1) as f64 / 2.0;
            num += k * pole.freq_hz;
            den += k * k;
            count += 1;
        }
    }
    if count < 3 || den <= 0.0 {
        None
    } else {
        Some(num / den)
    }
}

/// Assign sorted candidate poles monotonically to physiological formant slots `[F1, F2, F3, F4]`
/// using a Praat `Track`-style reference + bandwidth cost.
///
/// Prevents upward slot-shifting (e.g., `F5` sliding into `F4` or `F3` sliding into `F2`)
/// when a real microphone frame drops a weak low/mid formant, keeping `ΔF` unbiased.
pub fn assign_formant_slots(
    raw_poles: &[FormantPole],
    cfg: &FormantConfig,
    prev_formants: Option<[f64; 4]>,
) -> [Option<FormantPole>; 4] {
    let narrow: Vec<FormantPole> = raw_poles
        .iter()
        .copied()
        .filter(|p| p.bandwidth_hz < cfg.max_bandwidth_hz)
        .collect();

    let candidates: Vec<FormantPole> = if narrow.len() >= 3 {
        narrow
    } else {
        raw_poles
            .iter()
            .copied()
            .filter(|p| p.bandwidth_hz < cfg.max_bandwidth_hz * 1.45)
            .collect()
    };

    if candidates.is_empty() {
        return [None; 4];
    }

    // Scale physiological bounds gently with max_formant_hz (5500 Hz = 1.0, 5000 Hz ≈ 0.91)
    let scale = (cfg.max_formant_hz / 5500.0).clamp(0.82, 1.15);
    let bands: [(f64, f64, f64, f64); 4] = [
        // (min_hz, max_hz, ref_hz, sigma_hz)
        (160.0, 1180.0 * scale, 550.0 * scale, 260.0 * scale),
        (640.0 * scale, 3150.0 * scale, 1750.0 * scale, 750.0 * scale),
        (1700.0 * scale, 3700.0 * scale, 2750.0 * scale, 460.0 * scale),
        (2850.0 * scale, 4650.0 * scale, 3850.0 * scale, 460.0 * scale),
    ];
    let miss_cost = 6.5_f64;

    let m = candidates.len().min(7);
    let mut best_cost = f64::INFINITY;
    let mut best_assign: [Option<FormantPole>; 4] = [None; 4];

    fn search(
        slot: usize,
        start_idx: usize,
        m: usize,
        candidates: &[FormantPole],
        bands: &[(f64, f64, f64, f64); 4],
        prev_formants: Option<[f64; 4]>,
        miss_cost: f64,
        cur_cost: f64,
        cur_assign: &mut [Option<FormantPole>; 4],
        best_cost: &mut f64,
        best_assign: &mut [Option<FormantPole>; 4],
    ) {
        if cur_cost >= *best_cost {
            return;
        }
        if slot == 4 {
            *best_cost = cur_cost;
            *best_assign = *cur_assign;
            return;
        }

        let (min_f, max_f, ref_f, sigma_f) = bands[slot];

        // Option 1: assign one of the remaining poles that fits this slot's physiological band
        for idx in start_idx..m {
            let p = candidates[idx];
            if p.freq_hz < min_f || p.freq_hz > max_f {
                continue;
            }
            let z_ref = (p.freq_hz - ref_f) / sigma_f;
            let bw_pen = 0.85 * (p.bandwidth_hz / 400.0).powi(2);
            let cont_pen = if let Some(prev) = prev_formants {
                let z_prev = (p.freq_hz - prev[slot]) / sigma_f;
                0.45 * z_prev * z_prev
            } else {
                0.0
            };
            let step_cost = z_ref * z_ref + bw_pen + cont_pen;
            cur_assign[slot] = Some(p);
            search(
                slot + 1,
                idx + 1,
                m,
                candidates,
                bands,
                prev_formants,
                miss_cost,
                cur_cost + step_cost,
                cur_assign,
                best_cost,
                best_assign,
            );
        }

        // Option 2: leave this slot unassigned (prevents a higher formant from shifting down)
        cur_assign[slot] = None;
        search(
            slot + 1,
            start_idx,
            m,
            candidates,
            bands,
            prev_formants,
            miss_cost,
            cur_cost + miss_cost,
            cur_assign,
            best_cost,
            best_assign,
        );
    }

    let mut cur = [None; 4];
    search(
        0,
        0,
        m,
        &candidates,
        &bands,
        prev_formants,
        miss_cost,
        0.0,
        &mut cur,
        &mut best_cost,
        &mut best_assign,
    );

    best_assign
}

/// Analyze a single already-resampled, pre-emphasized frame slice of length `window.len()`.
fn analyze_resampled_window(
    slice: &[f64],
    window: &[f64],
    resampled_sr: f64,
    cfg: &FormantConfig,
    prev_formants: Option<[f64; 4]>,
) -> FormantFrame {
    let order = (2.0 * cfg.num_formants).round().max(2.0) as usize;
    let n = slice.len().min(window.len());
    if n <= order + 2 {
        return FormantFrame::default();
    }

    let mean = slice[..n].iter().sum::<f64>() / (n as f64);
    let mut windowed = Vec::with_capacity(n);
    for i in 0..n {
        windowed.push((slice[i] - mean) * window[i]);
    }

    let Some(lpc) = burg_lpc(&windowed, order) else {
        return FormantFrame::default();
    };

    let raw_poles = poles_from_lpc(&lpc, resampled_sr, cfg);
    let formants = assign_formant_slots(&raw_poles, cfg, prev_formants);
    let delta_f_hz = compute_delta_f(&formants);

    FormantFrame {
        raw_poles,
        formants,
        delta_f_hz,
    }
}

/// Batch Praat-equivalent Burg formant extraction for a full utterance.
///
/// Resamples and pre-emphasizes the utterance once, then runs Gaussian-windowed
/// Burg LPC at each requested `frame_times_s`.
pub fn analyze_formants_batch(
    samples: &[f64],
    sample_rate: f64,
    frame_times_s: &[f64],
    cfg: &FormantConfig,
) -> Vec<FormantFrame> {
    if samples.is_empty() || frame_times_s.is_empty() {
        return Vec::new();
    }

    let target_sr = 2.0 * cfg.max_formant_hz;
    let (resampled, eff_sr) = resample_bandlimited(samples, sample_rate, target_sr);
    let pre = apply_pre_emphasis(&resampled, eff_sr, cfg.pre_emphasis_from_hz);

    let mut win_len = (2.0 * cfg.window_length_s * eff_sr).round() as usize;
    if win_len % 2 == 1 {
        win_len += 1;
    }
    win_len = win_len.max(32);
    let window = praat_gaussian_window(win_len);

    let mut frames = Vec::with_capacity(frame_times_s.len());
    let mut prev: Option<[f64; 4]> = None;
    for &t in frame_times_s {
        let center = (t * eff_sr).round() as isize;
        let start = center - (win_len as isize) / 2;
        let end = start + (win_len as isize);
        let fr = if start < 0 || (end as usize) > pre.len() {
            // Pad edges with zeros when a frame sits near the start/end boundary
            let mut padded = vec![0.0; win_len];
            for i in 0..win_len {
                let idx = start + (i as isize);
                if idx >= 0 && (idx as usize) < pre.len() {
                    padded[i] = pre[idx as usize];
                }
            }
            analyze_resampled_window(&padded, &window, eff_sr, cfg, prev)
        } else {
            analyze_resampled_window(&pre[start as usize..end as usize], &window, eff_sr, cfg, prev)
        };
        if let (Some(f1), Some(f2), Some(f3), Some(f4)) = (
            fr.formants[0],
            fr.formants[1],
            fr.formants[2],
            fr.formants[3],
        ) {
            prev = Some([f1.freq_hz, f2.freq_hz, f3.freq_hz, f4.freq_hz]);
        }
        frames.push(fr);
    }

    frames
}

/// Analyze a single frame centered at `center_time_s` for streaming `AudioWorklet` use.
pub fn analyze_formant_frame_streaming(
    samples: &[f64],
    sample_rate: f64,
    center_time_s: f64,
    cfg: &FormantConfig,
    prev_formants: Option<[f64; 4]>,
) -> FormantFrame {
    let target_sr = 2.0 * cfg.max_formant_hz;
    let eff_sr = sample_rate.min(target_sr);
    let mut win_len = (2.0 * cfg.window_length_s * eff_sr).round() as usize;
    if win_len % 2 == 1 {
        win_len += 1;
    }
    win_len = win_len.max(32);

    // Resample 1 extra sample before window for exact pre-emphasis initialization
    let (resampled, actual_sr) =
        resample_window_at(samples, sample_rate, center_time_s, win_len + 1, target_sr);
    if resampled.len() <= 2 {
        return FormantFrame::default();
    }
    let pre_all = apply_pre_emphasis(&resampled, actual_sr, cfg.pre_emphasis_from_hz);
    let pre = &pre_all[1..];
    let window = praat_gaussian_window(pre.len());
    analyze_resampled_window(pre, &window, actual_sr, cfg, prev_formants)
}
