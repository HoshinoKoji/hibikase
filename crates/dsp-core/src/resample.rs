//! Bandlimited windowed-sinc resampler for Praat-style formant preprocessing.
//!
//! Downsamples arbitrary input sample rates (e.g. 48 kHz, 44.1 kHz, 16 kHz) to
//! `2 * max_formant_hz` (typically 11 kHz for female voices) with a sharp
//! Blackman-Harris windowed sinc anti-aliasing kernel.

use std::f64::consts::PI;

/// Number of output-side sinc lobes on each side of the resampling kernel.
const DEFAULT_HALF_LOBES: usize = 16;

#[inline]
fn blackman_harris(u: f64) -> f64 {
    // u in [-1, 1]
    let x = 0.5 * (u + 1.0);
    0.35875 - 0.48829 * (2.0 * PI * x).cos() + 0.14128 * (4.0 * PI * x).cos()
        - 0.01168 * (6.0 * PI * x).cos()
}

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Resample a whole audio slice from `src_sr` to `dst_sr`.
///
/// If `src_sr <= dst_sr`, returns a direct clone without upsampling.
pub fn resample_bandlimited(input: &[f64], src_sr: f64, dst_sr: f64) -> (Vec<f64>, f64) {
    if input.is_empty() || src_sr <= dst_sr + 1e-6 {
        return (input.to_vec(), src_sr);
    }

    let ratio = src_sr / dst_sr;
    let out_len = ((input.len() as f64) / ratio).floor().max(1.0) as usize;
    let cutoff = 0.985 / ratio; // slightly below Nyquist of dst_sr to avoid aliasing
    let half_support = ((DEFAULT_HALF_LOBES as f64) * ratio).ceil() as isize;
    let half_support_f = half_support as f64;
    let n = input.len() as isize;

    let mut out = Vec::with_capacity(out_len);
    for out_idx in 0..out_len {
        let src_pos = ((out_idx as f64) + 0.5) * ratio - 0.5;
        let center = src_pos.floor() as isize;
        let mut acc = 0.0;
        let mut w_sum = 0.0;
        let lo = (center - half_support).max(0);
        let hi = (center + half_support).min(n - 1);

        for k in lo..=hi {
            let d = (k as f64) - src_pos;
            let u = d / half_support_f;
            if u.abs() >= 1.0 {
                continue;
            }
            let w = sinc(d * cutoff) * blackman_harris(u);
            acc += input[k as usize] * w;
            w_sum += w;
        }
        out.push(if w_sum.abs() > 1e-12 { acc / w_sum } else { 0.0 });
    }

    (out, dst_sr)
}

/// Resample a localized window centered at `center_time_s` into `out_len` samples at `dst_sr`.
///
/// Designed for zero-latency streaming (`AudioWorklet`) where only a single
/// 50 ms frame needs to be resampled per hop.
pub fn resample_window_at(
    input: &[f64],
    src_sr: f64,
    center_time_s: f64,
    out_len: usize,
    dst_sr: f64,
) -> (Vec<f64>, f64) {
    if input.is_empty() || out_len == 0 {
        return (Vec::new(), dst_sr);
    }
    if src_sr <= dst_sr + 1e-6 {
        let center = (center_time_s * src_sr).round() as isize;
        let start = center - (out_len as isize) / 2;
        let mut out = vec![0.0; out_len];
        for i in 0..out_len {
            let idx = start + (i as isize);
            if idx >= 0 && (idx as usize) < input.len() {
                out[i] = input[idx as usize];
            }
        }
        return (out, src_sr);
    }

    let ratio = src_sr / dst_sr;
    let cutoff = 0.985 / ratio;
    let half_support = ((DEFAULT_HALF_LOBES as f64) * ratio).ceil() as isize;
    let half_support_f = half_support as f64;
    let n = input.len() as isize;

    let half_dur_s = 0.5 * (out_len as f64) / dst_sr;
    let start_t = center_time_s - half_dur_s;
    let mut out = Vec::with_capacity(out_len);

    for out_idx in 0..out_len {
        let t = start_t + ((out_idx as f64) + 0.5) / dst_sr;
        let src_pos = t * src_sr - 0.5;
        let center = src_pos.floor() as isize;
        let mut acc = 0.0;
        let mut w_sum = 0.0;
        let lo = (center - half_support).max(0);
        let hi = (center + half_support).min(n - 1);

        for k in lo..=hi {
            let d = (k as f64) - src_pos;
            let u = d / half_support_f;
            if u.abs() >= 1.0 {
                continue;
            }
            let w = sinc(d * cutoff) * blackman_harris(u);
            acc += input[k as usize] * w;
            w_sum += w;
        }
        out.push(if w_sum.abs() > 1e-12 { acc / w_sum } else { 0.0 });
    }

    (out, dst_sr)
}
