//! Boersma (1993) normalized autocorrelation pitch (f0) and harmonicity (HNR) estimator.
//!
//! Supports both full-utterance Viterbi path tracking (matching Praat `Sound: To Pitch (ac)...`
//! and `Sound: To Harmonicity (ac)...`) and causal single-frame streaming for `AudioWorklet`.

use std::f64::consts::PI;

use crate::math::{hanning_window, normalized_autocorrelation};

#[derive(Debug, Clone, Copy)]
pub struct PitchConfig {
    pub time_step_s: f64,
    pub pitch_floor_hz: f64,
    pub pitch_ceiling_hz: f64,
    pub max_candidates: usize,
    pub silence_threshold: f64,
    pub voicing_threshold: f64,
    pub octave_cost: f64,
    pub octave_jump_cost: f64,
    pub voiced_unvoiced_cost: f64,
    pub hnr_periods_per_window: f64,
    /// Absolute RMS floor below which frames are treated as ambient noise / unvoiced.
    /// Default `0.004` (~ -48 dBFS) filters quiet room floor without affecting normal speech.
    pub min_rms: f64,
}

impl Default for PitchConfig {
    fn default() -> Self {
        Self {
            time_step_s: 0.01,
            pitch_floor_hz: 75.0,
            pitch_ceiling_hz: 600.0,
            max_candidates: 15,
            silence_threshold: 0.03,
            voicing_threshold: 0.45,
            octave_cost: 0.01,
            octave_jump_cost: 0.35,
            voiced_unvoiced_cost: 0.14,
            hnr_periods_per_window: 4.5,
            min_rms: 0.004,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PitchCandidate {
    /// 0.0 denotes the unvoiced candidate.
    pub freq_hz: f64,
    /// Boersma candidate strength (including octave cost or unvoiced penalty).
    pub strength: f64,
    /// Raw normalized autocorrelation peak `r_x(tau)` (0.0 for unvoiced).
    pub raw_r: f64,
}

#[derive(Debug, Clone)]
pub struct PitchFrameCandidates {
    pub time_s: f64,
    pub local_peak: f64,
    pub rms: f64,
    pub candidates: Vec<PitchCandidate>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PitchHnrFrame {
    pub time_s: f64,
    pub f0_hz: Option<f64>,
    pub hnr_db: Option<f64>,
    pub voicing_strength: f64,
    pub rms: f64,
}

/// Precomputed window and window-autocorrelation tables for Boersma (1993) analysis.
#[derive(Debug, Clone)]
pub struct BoersmaTables {
    pub sample_rate: f64,
    pub pitch_win_len: usize,
    pub pitch_window: Vec<f64>,
    pub pitch_win_ac: Vec<f64>,
    pub hnr_win_len: usize,
    pub hnr_window: Vec<f64>,
    pub hnr_win_ac: Vec<f64>,
}

impl BoersmaTables {
    pub fn new(sample_rate: f64, cfg: &PitchConfig) -> Self {
        let mut pitch_win_len = (3.0 * sample_rate / cfg.pitch_floor_hz).round() as usize;
        if pitch_win_len % 2 == 1 {
            pitch_win_len += 1;
        }
        pitch_win_len = pitch_win_len.max(64);
        let pitch_window = hanning_window(pitch_win_len);
        let pitch_max_lag = (pitch_win_len / 2).min(pitch_win_len - 1);
        let pitch_win_ac = normalized_autocorrelation(&pitch_window, pitch_max_lag)
            .unwrap_or_else(|| vec![1.0; pitch_max_lag + 1]);

        let mut hnr_win_len =
            (cfg.hnr_periods_per_window * sample_rate / cfg.pitch_floor_hz).round() as usize;
        if hnr_win_len % 2 == 1 {
            hnr_win_len += 1;
        }
        hnr_win_len = hnr_win_len.max(pitch_win_len);
        let hnr_window = hanning_window(hnr_win_len);
        let hnr_max_lag = (hnr_win_len / 2).min(hnr_win_len - 1);
        let hnr_win_ac = normalized_autocorrelation(&hnr_window, hnr_max_lag)
            .unwrap_or_else(|| vec![1.0; hnr_max_lag + 1]);

        Self {
            sample_rate,
            pitch_win_len,
            pitch_window,
            pitch_win_ac,
            hnr_win_len,
            hnr_window,
            hnr_win_ac,
        }
    }
}

#[inline]
fn sinc_eval_hanning(data: &[f64], x: f64, half_width: usize) -> f64 {
    let n = data.len() as isize;
    let center = x.round() as isize;
    if (x - (center as f64)).abs() < 1e-12 && center >= 0 && center < n {
        return data[center as usize];
    }
    let lo = (center - (half_width as isize)).max(0);
    let hi = (center + (half_width as isize)).min(n - 1);
    let hw_f = (half_width + 1) as f64;
    let mut sum = 0.0;
    for i in lo..=hi {
        let d = x - (i as f64);
        if d.abs() >= hw_f {
            continue;
        }
        let pd = PI * d;
        let s = if d.abs() < 1e-12 { 1.0 } else { pd.sin() / pd };
        let w = 0.5 + 0.5 * (PI * d / hw_f).cos();
        sum += data[i as usize] * s * w;
    }
    sum
}

/// Refine a local maximum around integer index `k` using golden-section search
/// on Hanning-windowed sinc interpolation.
fn refine_peak_sinc(data: &[f64], k: usize) -> (f64, f64) {
    let half_w = 12usize;
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0); // ~0.6180339887
    let mut a = (k as f64) - 0.5;
    let mut b = (k as f64) + 0.5;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = sinc_eval_hanning(data, c, half_w);
    let mut fd = sinc_eval_hanning(data, d, half_w);

    for _ in 0..16 {
        if fc < fd {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = sinc_eval_hanning(data, d, half_w);
        } else {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = sinc_eval_hanning(data, c, half_w);
        }
    }
    let best_x = 0.5 * (a + b);
    let best_y = sinc_eval_hanning(data, best_x, half_w);
    (best_x, best_y)
}

/// Extract a zero-mean slice centered at `center_idx` of length `win_len`, returning
/// `(windowed_samples, local_peak, center_rms)`. Out-of-bounds edge samples are zero-padded like Praat.
fn extract_windowed_frame(
    samples: &[f64],
    center_idx: isize,
    window: &[f64],
) -> Option<(Vec<f64>, f64, f64)> {
    let win_len = window.len();
    if win_len == 0 || samples.is_empty() || center_idx < 0 || (center_idx as usize) >= samples.len()
    {
        return None;
    }
    let start = center_idx - (win_len as isize) / 2;
    let n = samples.len() as isize;
    let mut sum = 0.0;
    let mut in_bounds = 0usize;
    for i in 0..win_len {
        let idx = start + (i as isize);
        if idx >= 0 && idx < n {
            sum += samples[idx as usize];
            in_bounds += 1;
        }
    }
    if in_bounds < win_len / 2 {
        return None;
    }
    let mean = sum / (in_bounds as f64);
    let mut local_peak = 0.0_f64;
    let mut center_sq_sum = 0.0_f64;
    let mut center_count = 0usize;
    let center_lo = win_len / 3;
    let center_hi = win_len - center_lo;
    let mut out = Vec::with_capacity(win_len);
    for (i, &w) in window.iter().enumerate() {
        let idx = start + (i as isize);
        let centered = if idx >= 0 && idx < n {
            samples[idx as usize] - mean
        } else {
            0.0
        };
        // Match Praat's localPeak: peak amplitude within the central 1/pitch_floor segment
        // so decaying energy at the tapered edges of the window does not defeat silence detection.
        if i >= center_lo && i < center_hi {
            let a = centered.abs();
            if a > local_peak {
                local_peak = a;
            }
            center_sq_sum += centered * centered;
            center_count += 1;
        }
        out.push(centered * w);
    }
    let center_rms = if center_count > 0 {
        (center_sq_sum / (center_count as f64)).sqrt()
    } else {
        0.0
    };
    Some((out, local_peak, center_rms))
}

/// Extract Boersma (1993) pitch candidates for a single frame centered at `center_idx`.
pub fn extract_frame_pitch_candidates(
    samples: &[f64],
    center_idx: isize,
    time_s: f64,
    global_peak: f64,
    cfg: &PitchConfig,
    tables: &BoersmaTables,
) -> PitchFrameCandidates {
    let unvoiced_default = |local_peak: f64| -> PitchCandidate {
        let peak_ratio = if global_peak > 1e-12 {
            local_peak / global_peak
        } else {
            0.0
        };
        let silence_term = if cfg.silence_threshold > 0.0 {
            (2.0 - peak_ratio / (cfg.silence_threshold / (1.0 + cfg.voicing_threshold))).max(0.0)
        } else {
            0.0
        };
        PitchCandidate {
            freq_hz: 0.0,
            strength: cfg.voicing_threshold + silence_term,
            raw_r: 0.0,
        }
    };

    let Some((windowed, local_peak, center_rms)) =
        extract_windowed_frame(samples, center_idx, &tables.pitch_window)
    else {
        return PitchFrameCandidates {
            time_s,
            local_peak: 0.0,
            rms: 0.0,
            candidates: vec![unvoiced_default(0.0)],
        };
    };

    let mut candidates = Vec::with_capacity(cfg.max_candidates);
    candidates.push(unvoiced_default(local_peak));

    if center_rms < cfg.min_rms
        || local_peak <= 1e-9
        || (global_peak > 1e-12 && local_peak / global_peak < cfg.silence_threshold * 0.25)
    {
        return PitchFrameCandidates {
            time_s,
            local_peak,
            rms: center_rms,
            candidates,
        };
    }

    let min_lag = ((tables.sample_rate / cfg.pitch_ceiling_hz).floor() as usize).max(2);
    let max_lag = ((tables.sample_rate / cfg.pitch_floor_hz).ceil() as usize)
        .min(tables.pitch_win_ac.len().saturating_sub(2));
    if min_lag >= max_lag {
        return PitchFrameCandidates {
            time_s,
            local_peak,
            rms: center_rms,
            candidates,
        };
    }

    let Some(r_a) = normalized_autocorrelation(&windowed, max_lag + 1) else {
        return PitchFrameCandidates {
            time_s,
            local_peak,
            rms: center_rms,
            candidates,
        };
    };

    let mut r_x = vec![0.0; r_a.len()];
    for lag in 0..r_a.len() {
        let rw = tables.pitch_win_ac[lag];
        r_x[lag] = if rw > 1e-6 { r_a[lag] / rw } else { 0.0 };
    }

    // Collect local maxima inside [min_lag, max_lag]
    let mut voiced = Vec::new();
    for lag in min_lag..=max_lag {
        if lag + 1 >= r_x.len() {
            break;
        }
        if r_x[lag] > r_x[lag - 1] && r_x[lag] >= r_x[lag + 1] && r_x[lag] > 0.5 * cfg.voicing_threshold {
            let (ref_lag, ref_r) = refine_peak_sinc(&r_x, lag);
            let r_clamped = ref_r.min(1.0);
            if ref_lag > 0.0 && r_clamped > 0.0 {
                let freq = tables.sample_rate / ref_lag;
                if freq >= cfg.pitch_floor_hz && freq <= cfg.pitch_ceiling_hz {
                    let strength =
                        r_clamped - cfg.octave_cost * (cfg.pitch_ceiling_hz / freq).log2();
                    voiced.push(PitchCandidate {
                        freq_hz: freq,
                        strength,
                        raw_r: r_clamped,
                    });
                }
            }
        }
    }

    voiced.sort_by(|a, b| b.strength.total_cmp(&a.strength));
    voiced.truncate(cfg.max_candidates.saturating_sub(1));
    candidates.extend(voiced);

    PitchFrameCandidates {
        time_s,
        local_peak,
        rms: center_rms,
        candidates,
    }
}

/// Compute Boersma (1993) HNR in dB at `center_idx` using a `4.5 / pitch_floor` window
/// (matching Praat `Sound: To Harmonicity (ac)...`).
pub fn compute_frame_hnr_db(
    samples: &[f64],
    center_idx: isize,
    global_peak: f64,
    cfg: &PitchConfig,
    tables: &BoersmaTables,
) -> Option<f64> {
    let (windowed, local_peak, center_rms) =
        extract_windowed_frame(samples, center_idx, &tables.hnr_window)?;
    if center_rms < cfg.min_rms
        || local_peak <= 1e-9
        || (global_peak > 1e-12 && local_peak / global_peak < cfg.silence_threshold)
    {
        return None;
    }

    let min_lag = ((tables.sample_rate / cfg.pitch_ceiling_hz).floor() as usize).max(2);
    let max_lag = ((tables.sample_rate / cfg.pitch_floor_hz).ceil() as usize)
        .min(tables.hnr_win_ac.len().saturating_sub(2));
    if min_lag >= max_lag {
        return None;
    }

    let r_a = normalized_autocorrelation(&windowed, max_lag + 1)?;
    let mut r_x = vec![0.0; r_a.len()];
    for lag in 0..r_a.len() {
        let rw = tables.hnr_win_ac[lag];
        r_x[lag] = if rw > 1e-6 { r_a[lag] / rw } else { 0.0 };
    }

    let mut best_r = 0.0_f64;
    for lag in min_lag..=max_lag {
        if lag + 1 >= r_x.len() {
            break;
        }
        if r_x[lag] > r_x[lag - 1] && r_x[lag] >= r_x[lag + 1] && r_x[lag] > 0.0 {
            let (_, ref_r) = refine_peak_sinc(&r_x, lag);
            if ref_r > best_r {
                best_r = ref_r;
            }
        }
    }

    if best_r <= 1e-6 {
        return None;
    }
    let r = best_r.clamp(1e-6, 1.0 - 1e-7);
    Some(10.0 * (r / (1.0 - r)).log10())
}

#[inline]
fn transition_cost(prev_f: f64, curr_f: f64, cfg: &PitchConfig) -> f64 {
    let time_scale = 0.01 / cfg.time_step_s.max(1e-4);
    let prev_v = prev_f > 0.0;
    let curr_v = curr_f > 0.0;
    match (prev_v, curr_v) {
        (false, false) => 0.0,
        (true, false) | (false, true) => cfg.voiced_unvoiced_cost * time_scale,
        (true, true) => cfg.octave_jump_cost * (prev_f / curr_f).log2().abs() * time_scale,
    }
}

/// Full-utterance Viterbi pitch & HNR tracking matching Praat's path finder.
pub fn analyze_pitch_hnr_batch(
    samples: &[f64],
    frame_times_s: &[f64],
    cfg: &PitchConfig,
    tables: &BoersmaTables,
) -> Vec<PitchHnrFrame> {
    if samples.is_empty() || frame_times_s.is_empty() {
        return Vec::new();
    }

    let mean_all = samples.iter().sum::<f64>() / (samples.len() as f64);
    let global_peak = samples
        .iter()
        .map(|&s| (s - mean_all).abs())
        .fold(0.0_f64, f64::max);

    let frame_cands: Vec<PitchFrameCandidates> = frame_times_s
        .iter()
        .map(|&t| {
            let center_idx = (t * tables.sample_rate).round() as isize;
            extract_frame_pitch_candidates(samples, center_idx, t, global_peak, cfg, tables)
        })
        .collect();

    // Viterbi forward pass
    let n_frames = frame_cands.len();
    let mut dp: Vec<Vec<f64>> = Vec::with_capacity(n_frames);
    let mut back: Vec<Vec<usize>> = Vec::with_capacity(n_frames);

    dp.push(frame_cands[0].candidates.iter().map(|c| c.strength).collect());
    back.push(vec![0; frame_cands[0].candidates.len()]);

    for t in 1..n_frames {
        let prev_cands = &frame_cands[t - 1].candidates;
        let curr_cands = &frame_cands[t].candidates;
        let prev_dp = &dp[t - 1];

        let mut curr_dp = vec![f64::NEG_INFINITY; curr_cands.len()];
        let mut curr_back = vec![0usize; curr_cands.len()];

        for (j, curr) in curr_cands.iter().enumerate() {
            let mut best_score = f64::NEG_INFINITY;
            let mut best_prev = 0usize;
            for (i, prev) in prev_cands.iter().enumerate() {
                let score = prev_dp[i] - transition_cost(prev.freq_hz, curr.freq_hz, cfg) + curr.strength;
                if score > best_score {
                    best_score = score;
                    best_prev = i;
                }
            }
            curr_dp[j] = best_score;
            curr_back[j] = best_prev;
        }
        dp.push(curr_dp);
        back.push(curr_back);
    }

    // Backtrack best path
    let mut chosen = vec![0usize; n_frames];
    let last_dp = &dp[n_frames - 1];
    let mut best_last = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (i, &v) in last_dp.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_last = i;
        }
    }
    chosen[n_frames - 1] = best_last;
    for t in (1..n_frames).rev() {
        chosen[t - 1] = back[t][chosen[t]];
    }

    // Assemble final pitch + HNR frames
    let mut out = Vec::with_capacity(n_frames);
    for t in 0..n_frames {
        let cand = frame_cands[t].candidates[chosen[t]];
        let center_idx = (frame_times_s[t] * tables.sample_rate).round() as isize;
        let f0_hz = if cand.freq_hz > 0.0 {
            Some(cand.freq_hz)
        } else {
            None
        };
        let hnr_db = if f0_hz.is_some() {
            compute_frame_hnr_db(samples, center_idx, global_peak, cfg, tables).or_else(|| {
                if cand.raw_r > 1e-6 {
                    let r = cand.raw_r.clamp(1e-6, 1.0 - 1e-7);
                    Some(10.0 * (r / (1.0 - r)).log10())
                } else {
                    None
                }
            })
        } else {
            None
        };
        out.push(PitchHnrFrame {
            time_s: frame_times_s[t],
            f0_hz,
            hnr_db,
            voicing_strength: cand.raw_r,
            rms: frame_cands[t].rms,
        });
    }
    out
}

/// Causal 1-step online pitch tracker for real-time `AudioWorklet` streaming.
#[derive(Debug, Clone)]
pub struct OnlinePitchTracker {
    prev_f0_hz: f64,
    running_peak: f64,
    peak_decay: f64,
}

impl OnlinePitchTracker {
    pub fn new() -> Self {
        Self {
            prev_f0_hz: 0.0,
            running_peak: 1e-3,
            peak_decay: 0.992,
        }
    }

    pub fn reset(&mut self) {
        self.prev_f0_hz = 0.0;
        self.running_peak = 1e-3;
    }

    pub fn process_frame(
        &mut self,
        samples: &[f64],
        center_idx: isize,
        time_s: f64,
        cfg: &PitchConfig,
        tables: &BoersmaTables,
    ) -> PitchHnrFrame {
        // Update adaptive peak envelope, keeping a floor well above ambient noise
        // so quiet room hum never scales `local_peak / global_peak` up to 1.0.
        let local_max = samples
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let peak_floor = (cfg.min_rms * 6.0).max(0.02);
        self.running_peak = (self.running_peak * self.peak_decay)
            .max(local_max)
            .max(peak_floor);

        // Apply 2.5 dB hysteresis (0.75x) while already voiced so word tails do not chop off
        let mut eff_cfg = *cfg;
        if self.prev_f0_hz > 0.0 {
            eff_cfg.min_rms = cfg.min_rms * 0.75;
        }

        let frame_cands = extract_frame_pitch_candidates(
            samples,
            center_idx,
            time_s,
            self.running_peak,
            &eff_cfg,
            tables,
        );

        let mut best_cand = frame_cands.candidates[0];
        let mut best_score = f64::NEG_INFINITY;
        for &c in &frame_cands.candidates {
            let score = c.strength - transition_cost(self.prev_f0_hz, c.freq_hz, cfg);
            if score > best_score {
                best_score = score;
                best_cand = c;
            }
        }
        self.prev_f0_hz = best_cand.freq_hz;

        let f0_hz = if best_cand.freq_hz > 0.0 {
            Some(best_cand.freq_hz)
        } else {
            None
        };
        let hnr_db = if f0_hz.is_some() {
            compute_frame_hnr_db(samples, center_idx, self.running_peak, cfg, tables).or_else(|| {
                if best_cand.raw_r > 1e-6 {
                    let r = best_cand.raw_r.clamp(1e-6, 1.0 - 1e-7);
                    Some(10.0 * (r / (1.0 - r)).log10())
                } else {
                    None
                }
            })
        } else {
            None
        };

        PitchHnrFrame {
            time_s,
            f0_hz,
            hnr_db,
            voicing_strength: best_cand.raw_r,
            rms: frame_cands.rms,
        }
    }
}

impl Default for OnlinePitchTracker {
    fn default() -> Self {
        Self::new()
    }
}
