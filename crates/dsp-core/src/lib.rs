//! `hibikase-dsp-core`: Zero-dependency acoustic analysis core for voice feminization visualization.
//!
//! Computes Source-Filter acoustic features calibrated against Praat (`parselmouth`):
//! - **Pitch & Intonation**: Boersma (1993) autocorrelation `f0` and semitone span
//! - **Vocal Size**: Praat-style Burg LPC formants (`F1`–`F4`) and Reby & McComb `ΔF`
//! - **Vocal Weight**: `H1 - H2`, Iseli-corrected `H1* - H2*`, and Spectral Tilt (`H1 - A3`, `H1* - A3*`)
//! - **Safety Guardrail**: Boersma HNR (dB) with breathiness status detection

pub mod formant;
pub mod math;
pub mod pitch;
pub mod resample;
pub mod spectral;

use formant::{
    FormantConfig, FormantPole, analyze_formant_frame_streaming, analyze_formants_batch,
};
use math::{median, percentile};
use pitch::{BoersmaTables, OnlinePitchTracker, PitchConfig, analyze_pitch_hnr_batch};
use spectral::compute_spectral_weight;

#[derive(Debug, Clone, Copy)]
pub struct AnalysisConfig {
    pub pitch: PitchConfig,
    pub formant: FormantConfig,
    /// Median HNR below this threshold (dB) raises a breathy guardrail warning.
    pub hnr_breathy_threshold_db: f64,
    /// Minimum voiced frames required for a reliable utterance summary.
    pub min_voiced_frames: usize,
}

impl Default for AnalysisConfig {
    fn default() -> Self {
        Self {
            pitch: PitchConfig::default(),
            formant: FormantConfig::default(),
            hnr_breathy_threshold_db: 12.0,
            min_voiced_frames: 5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardrailStatus {
    Healthy,
    BreathyLowHnr,
    InsufficientVoicing,
}

#[derive(Debug, Clone)]
pub struct FrameFeatures {
    pub time_s: f64,
    pub f0_hz: Option<f64>,
    pub hnr_db: Option<f64>,
    pub voicing_strength: f64,
    pub formants: [Option<FormantPole>; 4],
    pub raw_poles: Vec<FormantPole>,
    pub delta_f_hz: Option<f64>,
    pub h1_h2_db: Option<f64>,
    pub h1_h2_corrected_db: Option<f64>,
    pub h1_a3_db: Option<f64>,
    pub h1_a3_corrected_db: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct UtteranceSummary {
    pub total_frame_count: usize,
    pub voiced_frame_count: usize,
    pub voiced_ratio: f64,
    pub f0_median_hz: Option<f64>,
    pub f0_p10_hz: Option<f64>,
    pub f0_p90_hz: Option<f64>,
    pub intonation_span_st: Option<f64>,
    pub hnr_median_db: Option<f64>,
    pub hnr_p25_db: Option<f64>,
    pub f1_median_hz: Option<f64>,
    pub f2_median_hz: Option<f64>,
    pub f3_median_hz: Option<f64>,
    pub f4_median_hz: Option<f64>,
    pub delta_f_median_hz: Option<f64>,
    pub h1_h2_median_db: Option<f64>,
    pub h1_h2_corrected_median_db: Option<f64>,
    pub h1_a3_median_db: Option<f64>,
    pub h1_a3_corrected_median_db: Option<f64>,
    pub guardrail: GuardrailStatus,
}

#[derive(Debug, Clone)]
pub struct UtteranceAnalysis {
    pub frames: Vec<FrameFeatures>,
    pub summary: UtteranceSummary,
}

/// Generate Praat-aligned frame center timestamps for a buffer of `num_samples` at `sample_rate`.
pub fn praat_frame_times(num_samples: usize, sample_rate: f64, cfg: &AnalysisConfig) -> Vec<f64> {
    let duration_s = (num_samples as f64) / sample_rate;
    let min_win_s = 3.0 / cfg.pitch.pitch_floor_hz;
    if duration_s < min_win_s {
        return Vec::new();
    }
    let dt = cfg.pitch.time_step_s;
    let n_frames = (((duration_s - min_win_s) / dt).floor() as usize) + 1;
    let t1 = 0.5 * (duration_s - ((n_frames - 1) as f64) * dt);
    (0..n_frames).map(|i| t1 + (i as f64) * dt).collect()
}

/// Analyze a complete utterance (used for single-phrase mode, reference cloud extraction,
/// and Praat oracle regression tests).
pub fn analyze_utterance(
    samples: &[f64],
    sample_rate: f64,
    cfg: &AnalysisConfig,
) -> UtteranceAnalysis {
    let frame_times = praat_frame_times(samples.len(), sample_rate, cfg);
    analyze_utterance_at_times(samples, sample_rate, &frame_times, cfg)
}

/// Analyze a complete utterance at explicit frame center timestamps (in seconds).
pub fn analyze_utterance_at_times(
    samples: &[f64],
    sample_rate: f64,
    frame_times_s: &[f64],
    cfg: &AnalysisConfig,
) -> UtteranceAnalysis {
    if samples.is_empty() || frame_times_s.is_empty() {
        return UtteranceAnalysis {
            frames: Vec::new(),
            summary: summarize_frames(&[], cfg),
        };
    }

    let tables = BoersmaTables::new(sample_rate, &cfg.pitch);
    let pitch_frames = analyze_pitch_hnr_batch(samples, frame_times_s, &cfg.pitch, &tables);
    let formant_frames = analyze_formants_batch(samples, sample_rate, frame_times_s, &cfg.formant);

    let mut frames = Vec::with_capacity(frame_times_s.len());
    for i in 0..frame_times_s.len() {
        let pf = pitch_frames[i];
        let ff = &formant_frames[i];
        let center_idx = (pf.time_s * sample_rate).round() as isize;
        let spectral = if let Some(f0) = pf.f0_hz {
            compute_spectral_weight(samples, sample_rate, center_idx, f0, &ff.formants)
        } else {
            Default::default()
        };

        frames.push(FrameFeatures {
            time_s: pf.time_s,
            f0_hz: pf.f0_hz,
            hnr_db: pf.hnr_db,
            voicing_strength: pf.voicing_strength,
            formants: ff.formants,
            raw_poles: ff.raw_poles.clone(),
            delta_f_hz: ff.delta_f_hz,
            h1_h2_db: spectral.h1_h2_db,
            h1_h2_corrected_db: spectral.h1_h2_corrected_db,
            h1_a3_db: spectral.h1_a3_db,
            h1_a3_corrected_db: spectral.h1_a3_corrected_db,
        });
    }

    let summary = summarize_frames(&frames, cfg);
    UtteranceAnalysis { frames, summary }
}

/// Aggregate voiced frames into robust utterance-level summary statistics & guardrail status.
pub fn summarize_frames(frames: &[FrameFeatures], cfg: &AnalysisConfig) -> UtteranceSummary {
    let total = frames.len();
    let voiced: Vec<&FrameFeatures> = frames.iter().filter(|f| f.f0_hz.is_some()).collect();
    let voiced_count = voiced.len();

    let f0s: Vec<f64> = voiced.iter().filter_map(|f| f.f0_hz).collect();
    let hnrs: Vec<f64> = voiced.iter().filter_map(|f| f.hnr_db).collect();
    let f1s: Vec<f64> = voiced.iter().filter_map(|f| f.formants[0].map(|p| p.freq_hz)).collect();
    let f2s: Vec<f64> = voiced.iter().filter_map(|f| f.formants[1].map(|p| p.freq_hz)).collect();
    let f3s: Vec<f64> = voiced.iter().filter_map(|f| f.formants[2].map(|p| p.freq_hz)).collect();
    let f4s: Vec<f64> = voiced.iter().filter_map(|f| f.formants[3].map(|p| p.freq_hz)).collect();
    let dfs: Vec<f64> = voiced.iter().filter_map(|f| f.delta_f_hz).collect();
    let h1h2s: Vec<f64> = voiced.iter().filter_map(|f| f.h1_h2_db).collect();
    let h1h2cs: Vec<f64> = voiced.iter().filter_map(|f| f.h1_h2_corrected_db).collect();
    let h1a3s: Vec<f64> = voiced.iter().filter_map(|f| f.h1_a3_db).collect();
    let h1a3cs: Vec<f64> = voiced.iter().filter_map(|f| f.h1_a3_corrected_db).collect();

    let f0_p10 = percentile(&f0s, 10.0);
    let f0_p90 = percentile(&f0s, 90.0);
    let intonation_span_st = match (f0_p10, f0_p90) {
        (Some(p10), Some(p90)) if p10 > 0.0 && f0s.len() >= 3 => Some(12.0 * (p90 / p10).log2()),
        _ => None,
    };

    let hnr_median_db = median(&hnrs);
    let guardrail = if voiced_count < cfg.min_voiced_frames {
        GuardrailStatus::InsufficientVoicing
    } else if let Some(h) = hnr_median_db
        && h < cfg.hnr_breathy_threshold_db
    {
        GuardrailStatus::BreathyLowHnr
    } else {
        GuardrailStatus::Healthy
    };

    UtteranceSummary {
        total_frame_count: total,
        voiced_frame_count: voiced_count,
        voiced_ratio: if total > 0 {
            (voiced_count as f64) / (total as f64)
        } else {
            0.0
        },
        f0_median_hz: median(&f0s),
        f0_p10_hz: f0_p10,
        f0_p90_hz: f0_p90,
        intonation_span_st,
        hnr_median_db,
        hnr_p25_db: percentile(&hnrs, 25.0),
        f1_median_hz: median(&f1s),
        f2_median_hz: median(&f2s),
        f3_median_hz: median(&f3s),
        f4_median_hz: median(&f4s),
        delta_f_median_hz: median(&dfs),
        h1_h2_median_db: median(&h1h2s),
        h1_h2_corrected_median_db: median(&h1h2cs),
        h1_a3_median_db: median(&h1a3s),
        h1_a3_corrected_median_db: median(&h1a3cs),
        guardrail,
    }
}

/// Real-time streaming analyzer designed for `AudioWorklet` (ring buffer + causal tracking).
///
/// Feed arbitrary chunks (e.g. 128-sample Web Audio render quanta) via `push_samples`,
/// and receive one `FrameFeatures` per `time_step_s` hop.
#[derive(Debug, Clone)]
pub struct StreamingAnalyzer {
    cfg: AnalysisConfig,
    sample_rate: f64,
    tables: BoersmaTables,
    tracker: OnlinePitchTracker,
    prev_formants: Option<[f64; 4]>,
    buffer: Vec<f64>,
    capacity: usize,
    hop_samples: usize,
    samples_since_hop: usize,
    total_samples_seen: u64,
}

impl StreamingAnalyzer {
    pub fn new(sample_rate: f64, cfg: AnalysisConfig) -> Self {
        let tables = BoersmaTables::new(sample_rate, &cfg.pitch);
        let formant_win_samples =
            ((2.0 * cfg.formant.window_length_s + 0.015) * sample_rate).ceil() as usize;
        let capacity = tables.hnr_win_len.max(formant_win_samples) + 128;
        let hop_samples = ((cfg.pitch.time_step_s * sample_rate).round() as usize).max(1);
        Self {
            cfg,
            sample_rate,
            tables,
            tracker: OnlinePitchTracker::new(),
            prev_formants: None,
            buffer: Vec::with_capacity(capacity * 2),
            capacity,
            hop_samples,
            samples_since_hop: 0,
            total_samples_seen: 0,
        }
    }

    pub fn reset(&mut self) {
        self.buffer.clear();
        self.samples_since_hop = 0;
        self.total_samples_seen = 0;
        self.tracker.reset();
        self.prev_formants = None;
    }

    pub fn set_min_rms(&mut self, min_rms: f64) {
        if min_rms.is_finite() && min_rms >= 0.0 {
            self.cfg.pitch.min_rms = min_rms;
        }
    }

    /// Push a chunk of f32 PCM samples (as provided by `AudioWorkletProcessor`),
    /// returning any newly completed analysis frames.
    pub fn push_f32(&mut self, chunk: &[f32]) -> Vec<FrameFeatures> {
        let mut out = Vec::new();
        for &s in chunk {
            self.buffer.push(s as f64);
            self.total_samples_seen += 1;
            self.samples_since_hop += 1;

            if self.buffer.len() > self.capacity {
                let excess = self.buffer.len() - self.capacity;
                self.buffer.drain(0..excess);
            }

            if self.buffer.len() >= self.capacity && self.samples_since_hop >= self.hop_samples {
                self.samples_since_hop = 0;
                out.push(self.analyze_current_window());
            }
        }
        out
    }

    fn analyze_current_window(&mut self) -> FrameFeatures {
        let center_idx = (self.buffer.len() / 2) as isize;
        let center_sample_global =
            self.total_samples_seen.saturating_sub((self.buffer.len() - (center_idx as usize)) as u64);
        let time_s = (center_sample_global as f64) / self.sample_rate;
        let center_local_t = (center_idx as f64) / self.sample_rate;

        let pf = self.tracker.process_frame(
            &self.buffer,
            center_idx,
            time_s,
            &self.cfg.pitch,
            &self.tables,
        );

        let ff = if pf.f0_hz.is_some() {
            let f = analyze_formant_frame_streaming(
                &self.buffer,
                self.sample_rate,
                center_local_t,
                &self.cfg.formant,
                self.prev_formants,
            );
            if let (Some(f1), Some(f2), Some(f3), Some(f4)) = (
                f.formants[0],
                f.formants[1],
                f.formants[2],
                f.formants[3],
            ) {
                self.prev_formants = Some([f1.freq_hz, f2.freq_hz, f3.freq_hz, f4.freq_hz]);
            }
            f
        } else {
            self.prev_formants = None;
            Default::default()
        };

        let spectral = if let Some(f0) = pf.f0_hz {
            compute_spectral_weight(&self.buffer, self.sample_rate, center_idx, f0, &ff.formants)
        } else {
            Default::default()
        };

        FrameFeatures {
            time_s,
            f0_hz: pf.f0_hz,
            hnr_db: pf.hnr_db,
            voicing_strength: pf.voicing_strength,
            formants: ff.formants,
            raw_poles: ff.raw_poles,
            delta_f_hz: ff.delta_f_hz,
            h1_h2_db: spectral.h1_h2_db,
            h1_h2_corrected_db: spectral.h1_h2_corrected_db,
            h1_a3_db: spectral.h1_a3_db,
            h1_a3_corrected_db: spectral.h1_a3_corrected_db,
        }
    }
}
