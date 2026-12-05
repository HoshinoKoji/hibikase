//! Bare-metal `extern "C"` WASM ABI for `hibikase-dsp-core`.
//!
//! Designed with zero JS glue dependencies so the compiled `.wasm` loads cleanly
//! inside `AudioWorkletGlobalScope`, main browser threads, and Bun/Node tests alike.
//!
//! # Frame Layout (`FRAME_STRIDE = 12` `f64` values per frame; `NaN` when unavailable)
//! - `[0]`: `time_s`
//! - `[1]`: `f0_hz`
//! - `[2]`: `hnr_db`
//! - `[3]`: `voicing_strength`
//! - `[4]`: `f1_hz`
//! - `[5]`: `f2_hz`
//! - `[6]`: `f3_hz`
//! - `[7]`: `f4_hz`
//! - `[8]`: `delta_f_hz`
//! - `[9]`: `h1_h2_db`
//! - `[10]`: `h1_h2_corrected_db`
//! - `[11]`: `h1_a3_db`
//!
//! # Utterance Summary Layout (`SUMMARY_LEN = 19` `f64` values; `NaN` when unavailable)
//! - `[0]`: `total_frame_count`
//! - `[1]`: `voiced_frame_count`
//! - `[2]`: `voiced_ratio`
//! - `[3]`: `f0_median_hz`
//! - `[4]`: `f0_p10_hz`
//! - `[5]`: `f0_p90_hz`
//! - `[6]`: `intonation_span_st`
//! - `[7]`: `hnr_median_db`
//! - `[8]`: `hnr_p25_db`
//! - `[9]`: `f1_median_hz`
//! - `[10]`: `f2_median_hz`
//! - `[11]`: `f3_median_hz`
//! - `[12]`: `f4_median_hz`
//! - `[13]`: `delta_f_median_hz`
//! - `[14]`: `h1_h2_median_db`
//! - `[15]`: `h1_h2_corrected_median_db`
//! - `[16]`: `h1_a3_median_db`
//! - `[17]`: `h1_a3_corrected_median_db`
//! - `[18]`: `guardrail_code` (`0.0` Healthy, `1.0` BreathyLowHnr, `2.0` InsufficientVoicing)

use std::alloc::{Layout, alloc, dealloc};
use std::slice;

use hibikase_dsp_core::{
    AnalysisConfig, FrameFeatures, GuardrailStatus, StreamingAnalyzer, analyze_utterance,
};

pub const FRAME_STRIDE: usize = 13;
pub const SUMMARY_LEN: usize = 26;

#[inline]
fn opt_f64(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

fn push_frame_packed(dst: &mut Vec<f64>, fr: &FrameFeatures) {
    dst.push(fr.time_s);
    dst.push(opt_f64(fr.f0_hz));
    dst.push(opt_f64(fr.hnr_db));
    dst.push(fr.voicing_strength);
    dst.push(opt_f64(fr.formants[0].map(|p| p.freq_hz)));
    dst.push(opt_f64(fr.formants[1].map(|p| p.freq_hz)));
    dst.push(opt_f64(fr.formants[2].map(|p| p.freq_hz)));
    dst.push(opt_f64(fr.formants[3].map(|p| p.freq_hz)));
    dst.push(opt_f64(fr.delta_f_hz));
    dst.push(opt_f64(fr.h1_h2_db));
    dst.push(opt_f64(fr.h1_h2_corrected_db));
    dst.push(opt_f64(fr.h1_a3_db));
    dst.push(fr.rms);
}

fn build_config(
    time_step_s: f64,
    max_formant_hz: f64,
    pitch_floor_hz: f64,
    pitch_ceiling_hz: f64,
    min_rms: f64,
) -> AnalysisConfig {
    let mut cfg = AnalysisConfig::default();
    if time_step_s.is_finite() && time_step_s > 0.002 && time_step_s <= 0.1 {
        cfg.pitch.time_step_s = time_step_s;
    }
    if max_formant_hz.is_finite() && max_formant_hz >= 3500.0 && max_formant_hz <= 8000.0 {
        cfg.formant.max_formant_hz = max_formant_hz;
    }
    if pitch_floor_hz.is_finite() && pitch_floor_hz >= 40.0 && pitch_floor_hz <= 300.0 {
        cfg.pitch.pitch_floor_hz = pitch_floor_hz;
    }
    if pitch_ceiling_hz.is_finite() && pitch_ceiling_hz > cfg.pitch.pitch_floor_hz + 50.0 {
        cfg.pitch.pitch_ceiling_hz = pitch_ceiling_hz;
    }
    if min_rms.is_finite() && min_rms >= 0.0 && min_rms <= 0.5 {
        cfg.pitch.min_rms = min_rms;
    }
    cfg
}

// ---------------------------------------------------------------------------
// Linear memory allocation helpers for JS callers
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn frame_stride() -> usize {
    FRAME_STRIDE
}

#[unsafe(no_mangle)]
pub extern "C" fn summary_len() -> usize {
    SUMMARY_LEN
}

#[unsafe(no_mangle)]
pub extern "C" fn alloc_f32(len: usize) -> *mut f32 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let Ok(layout) = Layout::array::<f32>(len) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc(layout) as *mut f32 }
}

#[unsafe(no_mangle)]
pub extern "C" fn free_f32(ptr: *mut f32, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::array::<f32>(len) {
        unsafe { dealloc(ptr as *mut u8, layout) };
    }
}

// ---------------------------------------------------------------------------
// Streaming AudioWorklet Analyzer Handle
// ---------------------------------------------------------------------------

pub struct StreamHandle {
    analyzer: StreamingAnalyzer,
    out_buf: Vec<f64>,
}

#[unsafe(no_mangle)]
pub extern "C" fn stream_new(
    sample_rate: f64,
    time_step_s: f64,
    max_formant_hz: f64,
    pitch_floor_hz: f64,
    pitch_ceiling_hz: f64,
    min_rms: f64,
) -> *mut StreamHandle {
    let cfg = build_config(
        time_step_s,
        max_formant_hz,
        pitch_floor_hz,
        pitch_ceiling_hz,
        min_rms,
    );
    let handle = Box::new(StreamHandle {
        analyzer: StreamingAnalyzer::new(sample_rate, cfg),
        out_buf: Vec::with_capacity(FRAME_STRIDE * 8),
    });
    Box::into_raw(handle)
}

#[unsafe(no_mangle)]
pub extern "C" fn stream_set_min_rms(handle: *mut StreamHandle, min_rms: f64) {
    if handle.is_null() {
        return;
    }
    let h = unsafe { &mut *handle };
    h.analyzer.set_min_rms(min_rms);
}

#[unsafe(no_mangle)]
pub extern "C" fn stream_reset(handle: *mut StreamHandle) {
    if handle.is_null() {
        return;
    }
    let h = unsafe { &mut *handle };
    h.analyzer.reset();
    h.out_buf.clear();
}

#[unsafe(no_mangle)]
pub extern "C" fn stream_push_f32(
    handle: *mut StreamHandle,
    ptr: *const f32,
    len: usize,
) -> usize {
    if handle.is_null() || ptr.is_null() || len == 0 {
        return 0;
    }
    let h = unsafe { &mut *handle };
    let chunk = unsafe { slice::from_raw_parts(ptr, len) };
    let frames = h.analyzer.push_f32(chunk);
    h.out_buf.clear();
    for fr in &frames {
        push_frame_packed(&mut h.out_buf, fr);
    }
    frames.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn stream_out_ptr(handle: *const StreamHandle) -> *const f64 {
    if handle.is_null() {
        return std::ptr::null();
    }
    let h = unsafe { &*handle };
    h.out_buf.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn stream_free(handle: *mut StreamHandle) {
    if handle.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(handle));
    }
}

// ---------------------------------------------------------------------------
// Batch Utterance / Reference Anchor Cloud Analyzer
// ---------------------------------------------------------------------------

pub struct BatchResult {
    summary: [f64; SUMMARY_LEN],
    voiced_frames: Vec<f64>,
    voiced_count: usize,
}

#[unsafe(no_mangle)]
pub extern "C" fn batch_analyze_f32(
    ptr: *const f32,
    len: usize,
    sample_rate: f64,
    time_step_s: f64,
    max_formant_hz: f64,
    pitch_floor_hz: f64,
    pitch_ceiling_hz: f64,
    min_rms: f64,
) -> *mut BatchResult {
    let cfg = build_config(
        time_step_s,
        max_formant_hz,
        pitch_floor_hz,
        pitch_ceiling_hz,
        min_rms,
    );
    let samples: Vec<f64> = if ptr.is_null() || len == 0 {
        Vec::new()
    } else {
        let slice_f32 = unsafe { slice::from_raw_parts(ptr, len) };
        slice_f32.iter().map(|&v| v as f64).collect()
    };

    let res = analyze_utterance(&samples, sample_rate, &cfg);
    let s = &res.summary;
    let guardrail_code = match s.guardrail {
        GuardrailStatus::Healthy => 0.0,
        GuardrailStatus::BreathyLowHnr => 1.0,
        GuardrailStatus::InsufficientVoicing => 2.0,
    };

    let summary = [
        s.total_frame_count as f64,
        s.voiced_frame_count as f64,
        s.voiced_ratio,
        opt_f64(s.f0_median_hz),
        opt_f64(s.f0_p10_hz),
        opt_f64(s.f0_p90_hz),
        opt_f64(s.intonation_span_st),
        opt_f64(s.hnr_median_db),
        opt_f64(s.hnr_p25_db),
        opt_f64(s.f1_median_hz),
        opt_f64(s.f2_median_hz),
        opt_f64(s.f3_median_hz),
        opt_f64(s.f4_median_hz),
        opt_f64(s.delta_f_median_hz),
        opt_f64(s.h1_h2_median_db),
        opt_f64(s.h1_h2_corrected_median_db),
        opt_f64(s.h1_a3_median_db),
        opt_f64(s.h1_a3_corrected_median_db),
        guardrail_code,
        opt_f64(s.f0_center_hz),
        opt_f64(s.f0_low_hz),
        opt_f64(s.f0_high_hz),
        opt_f64(s.delta_f_center_hz),
        opt_f64(s.delta_f_low_hz),
        opt_f64(s.delta_f_high_hz),
        opt_f64(s.weight_center_db),
    ];

    let mut voiced_frames = Vec::with_capacity(s.voiced_frame_count * FRAME_STRIDE);
    let mut voiced_count = 0usize;
    for fr in &res.frames {
        if fr.f0_hz.is_some() {
            push_frame_packed(&mut voiced_frames, fr);
            voiced_count += 1;
        }
    }

    Box::into_raw(Box::new(BatchResult {
        summary,
        voiced_frames,
        voiced_count,
    }))
}

#[unsafe(no_mangle)]
pub extern "C" fn batch_summary_ptr(res: *const BatchResult) -> *const f64 {
    if res.is_null() {
        return std::ptr::null();
    }
    unsafe { (*res).summary.as_ptr() }
}

#[unsafe(no_mangle)]
pub extern "C" fn batch_frames_len(res: *const BatchResult) -> usize {
    if res.is_null() {
        return 0;
    }
    unsafe { (*res).voiced_count }
}

#[unsafe(no_mangle)]
pub extern "C" fn batch_frames_ptr(res: *const BatchResult) -> *const f64 {
    if res.is_null() {
        return std::ptr::null();
    }
    unsafe { (*res).voiced_frames.as_ptr() }
}

#[unsafe(no_mangle)]
pub extern "C" fn batch_free(res: *mut BatchResult) {
    if res.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(res));
    }
}
