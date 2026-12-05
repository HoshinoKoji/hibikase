//! Praat (`parselmouth`) golden-fixture regression tests for `hibikase-dsp-core`.
//!
//! Uses a minimal standalone WAV reader and JSON parser so tests build cleanly with
//! zero external dependencies and no host C compiler.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use hibikase_dsp_core::formant::{
    FormantConfig, FormantPole, assign_formant_slots, compute_delta_f, find_poly_roots_aberth,
};
use hibikase_dsp_core::math::{Complex, fft_in_place};
use hibikase_dsp_core::{
    AnalysisConfig, GuardrailStatus, StreamingAnalyzer, analyze_utterance,
    analyze_utterance_at_times, summarize_frames,
};

// ---------------------------------------------------------------------------
// Minimal PCM16 mono WAV reader
// ---------------------------------------------------------------------------

fn read_wav_pcm16(path: &PathBuf) -> (Vec<f64>, f64) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert!(bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");

    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut pcm_bytes: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let data_start = pos + 8;
        let data_end = (data_start + size).min(bytes.len());
        if id == b"fmt " && size >= 16 {
            sample_rate = u32::from_le_bytes(bytes[data_start + 4..data_start + 8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(bytes[data_start + 14..data_start + 16].try_into().unwrap());
        } else if id == b"data" {
            pcm_bytes = Some(&bytes[data_start..data_end]);
        }
        pos = data_end + (size % 2);
    }

    assert_eq!(bits_per_sample, 16, "expected 16-bit PCM WAV");
    let raw = pcm_bytes.expect("missing WAV data chunk");
    let mut samples = Vec::with_capacity(raw.len() / 2);
    for chunk in raw.chunks_exact(2) {
        let s = i16::from_le_bytes([chunk[0], chunk[1]]);
        samples.push((s as f64) / 32768.0);
    }
    (samples, sample_rate as f64)
}

// ---------------------------------------------------------------------------
// Minimal recursive-descent JSON parser (for fixtures/oracle.json)
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

impl Json {
    fn as_obj(&self) -> &BTreeMap<String, Json> {
        match self {
            Json::Obj(m) => m,
            _ => panic!("expected JSON object"),
        }
    }
    fn as_arr(&self) -> &[Json] {
        match self {
            Json::Arr(v) => v,
            _ => panic!("expected JSON array"),
        }
    }
    fn as_str(&self) -> &str {
        match self {
            Json::Str(s) => s,
            _ => panic!("expected JSON string"),
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(v) => Some(*v),
            Json::Null => None,
            _ => panic!("expected JSON number or null"),
        }
    }
    fn get(&self, key: &str) -> &Json {
        self.as_obj()
            .get(key)
            .unwrap_or_else(|| panic!("missing JSON key '{key}'"))
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self) -> Json {
        self.skip_ws();
        match self.bytes[self.pos] {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => Json::Str(self.parse_string()),
            b't' => {
                self.pos += 4;
                Json::Bool(true)
            }
            b'f' => {
                self.pos += 5;
                Json::Bool(false)
            }
            b'n' => {
                self.pos += 4;
                Json::Null
            }
            _ => Json::Num(self.parse_number()),
        }
    }

    fn parse_object(&mut self) -> Json {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.bytes[self.pos] == b'}' {
            self.pos += 1;
            return Json::Obj(map);
        }
        loop {
            self.skip_ws();
            let key = self.parse_string();
            self.skip_ws();
            assert_eq!(self.bytes[self.pos], b':');
            self.pos += 1;
            let val = self.parse_value();
            map.insert(key, val);
            self.skip_ws();
            match self.bytes[self.pos] {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    break;
                }
                other => panic!("unexpected byte in object: {}", other as char),
            }
        }
        Json::Obj(map)
    }

    fn parse_array(&mut self) -> Json {
        self.pos += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.bytes[self.pos] == b']' {
            self.pos += 1;
            return Json::Arr(arr);
        }
        loop {
            arr.push(self.parse_value());
            self.skip_ws();
            match self.bytes[self.pos] {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    break;
                }
                other => panic!("unexpected byte in array: {}", other as char),
            }
        }
        Json::Arr(arr)
    }

    fn parse_string(&mut self) -> String {
        assert_eq!(self.bytes[self.pos], b'"');
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return out;
            }
            if b == b'\\' {
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).unwrap();
                        self.pos += 4;
                        if let Ok(code) = u32::from_str_radix(hex, 16)
                            && let Some(ch) = char::from_u32(code)
                        {
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
            } else {
                // Collect UTF-8 slice cleanly
                let start = self.pos - 1;
                while self.pos < self.bytes.len()
                    && self.bytes[self.pos] != b'"'
                    && self.bytes[self.pos] != b'\\'
                {
                    self.pos += 1;
                }
                out.push_str(std::str::from_utf8(&self.bytes[start..self.pos]).unwrap());
            }
        }
        panic!("unterminated JSON string");
    }

    fn parse_number(&mut self) -> f64 {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .unwrap()
            .parse::<f64>()
            .unwrap()
    }
}

fn pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
    assert_eq!(xs.len(), ys.len());
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    num / (dx2 * dy2).sqrt()
}

fn fixtures_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("fixtures")
}

// ---------------------------------------------------------------------------
// Unit sanity checks
// ---------------------------------------------------------------------------

#[test]
fn fft_roundtrip_and_aberth_roots() {
    let orig: Vec<Complex> = (0..64)
        .map(|i| Complex::new(((i as f64) * 0.37).sin(), ((i as f64) * 0.19).cos()))
        .collect();
    let mut buf = orig.clone();
    fft_in_place(&mut buf, false);
    fft_in_place(&mut buf, true);
    for (a, b) in orig.iter().zip(buf.iter()) {
        assert!((a.re - b.re).abs() < 1e-11);
        assert!((a.im - b.im).abs() < 1e-11);
    }

    // Polynomial (z - (0.5 + 0.5i))(z - (0.5 - 0.5i))(z + 0.7) = (z^2 - z + 0.5)(z + 0.7)
    // = z^3 - 0.3 z^2 - 0.2 z + 0.35
    let roots = find_poly_roots_aberth(&[1.0, -0.3, -0.2, 0.35]);
    assert_eq!(roots.len(), 3);
    for r in &roots {
        let val = r
            .mul(*r)
            .mul(*r)
            .add(r.mul(*r).mul(Complex::new(-0.3, 0.0)))
            .add(r.mul(Complex::new(-0.2, 0.0)))
            .add(Complex::new(0.35, 0.0));
        assert!(val.abs() < 1e-11, "residual too large: {}", val.abs());
    }
}

#[test]
fn silence_triggers_insufficient_voicing() {
    let silence = vec![0.0_f64; 48000 / 2];
    let res = analyze_utterance(&silence, 48000.0, &AnalysisConfig::default());
    assert_eq!(res.summary.voiced_frame_count, 0);
    assert_eq!(res.summary.guardrail, GuardrailStatus::InsufficientVoicing);
}

#[test]
fn ambient_fan_hum_below_noise_gate_is_rejected() {
    // Periodic 120 Hz hum at ~ -46 dBFS (amplitude 0.007, RMS ~ 0.005)
    let sr = 48000.0;
    let n = 48000;
    let hum: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / sr;
            0.007 * (2.0 * std::f64::consts::PI * 120.0 * t).sin()
        })
        .collect();

    let mut cfg = AnalysisConfig::default();
    cfg.pitch.min_rms = 0.01; // -40 dBFS gate

    // Batch mode rejects hum cleanly
    let batch = analyze_utterance(&hum, sr, &cfg);
    assert_eq!(batch.summary.voiced_frame_count, 0);
    assert_eq!(batch.summary.guardrail, GuardrailStatus::InsufficientVoicing);

    // Streaming mode also rejects hum cleanly even after running_peak decays
    let mut stream = StreamingAnalyzer::new(sr, cfg);
    let hum_f32: Vec<f32> = hum.iter().map(|&v| v as f32).collect();
    let mut voiced_in_stream = 0usize;
    for chunk in hum_f32.chunks(128) {
        for fr in stream.push_f32(chunk) {
            if fr.f0_hz.is_some() {
                voiced_in_stream += 1;
            }
        }
    }
    assert_eq!(voiced_in_stream, 0);
}

#[test]
fn formant_slot_assignment_prevents_upward_delta_f_explosion() {
    let cfg = FormantConfig::default();

    // Case A: Weak/missing F1 on a phone/laptop mic, with sharp F2, F3, F4, F5
    let poles_missing_f1 = vec![
        FormantPole { freq_hz: 1350.0, bandwidth_hz: 140.0 },
        FormantPole { freq_hz: 2700.0, bandwidth_hz: 160.0 },
        FormantPole { freq_hz: 3750.0, bandwidth_hz: 200.0 },
        FormantPole { freq_hz: 4900.0, bandwidth_hz: 240.0 },
    ];
    let slots_a = assign_formant_slots(&poles_missing_f1, &cfg, None);
    assert!(slots_a[0].is_none(), "1350 Hz must not shift down into F1");
    assert!((slots_a[1].unwrap().freq_hz - 1350.0).abs() < 1e-6);
    assert!((slots_a[2].unwrap().freq_hz - 2700.0).abs() < 1e-6);
    assert!((slots_a[3].unwrap().freq_hz - 3750.0).abs() < 1e-6);
    let df_a = compute_delta_f(&slots_a).unwrap();
    assert!(df_a > 1000.0 && df_a < 1120.0, "expected unbiased ΔF ~1055 Hz, got {df_a:.1}");

    // Case B: Missing F2 with F5 present (old code packed [500, 2700, 3800, 4950] -> ΔF 1465 Hz!)
    let poles_missing_f2 = vec![
        FormantPole { freq_hz: 500.0, bandwidth_hz: 90.0 },
        FormantPole { freq_hz: 2700.0, bandwidth_hz: 150.0 },
        FormantPole { freq_hz: 3800.0, bandwidth_hz: 210.0 },
        FormantPole { freq_hz: 4950.0, bandwidth_hz: 240.0 },
    ];
    let slots_b = assign_formant_slots(&poles_missing_f2, &cfg, None);
    assert!((slots_b[0].unwrap().freq_hz - 500.0).abs() < 1e-6);
    assert!(slots_b[1].is_none(), "2700 Hz must stay in F3 rather than shifting into F2");
    assert!((slots_b[2].unwrap().freq_hz - 2700.0).abs() < 1e-6);
    assert!((slots_b[3].unwrap().freq_hz - 3800.0).abs() < 1e-6);
    let df_b = compute_delta_f(&slots_b).unwrap();
    assert!(df_b > 1020.0 && df_b < 1140.0, "expected unbiased ΔF ~1083 Hz, got {df_b:.1}");
}

#[test]
fn bimodal_prosody_uses_weighted_geometric_center_and_register_anchors() {
    use hibikase_dsp_core::FrameFeatures;

    // Simulate a Mandarin phrase with 55% low tone `1` (145 Hz, ΔF 1050) + 45% high tone `5`
    // (220 Hz, ΔF 1240), plus quiet trailing tail frames at 125 Hz that must not hijack stats.
    let mut frames = Vec::new();
    let make_frame = |t: f64, f0: f64, df: f64, rms: f64, strength: f64| FrameFeatures {
        time_s: t,
        f0_hz: Some(f0),
        hnr_db: Some(18.0),
        voicing_strength: strength,
        rms,
        formants: [None; 4],
        raw_poles: Vec::new(),
        delta_f_hz: Some(df),
        h1_h2_db: Some(6.0),
        h1_h2_corrected_db: Some(7.0),
        h1_a3_db: Some(24.0),
        h1_a3_corrected_db: Some(24.0),
    };

    for i in 0..22 {
        frames.push(make_frame(i as f64 * 0.01, 145.0, 1050.0, 0.12, 0.90));
    }
    for i in 22..40 {
        frames.push(make_frame(i as f64 * 0.01, 220.0, 1240.0, 0.12, 0.92));
    }
    // 10 quiet trailing tail frames that would skew an unweighted median further down
    for i in 40..50 {
        frames.push(make_frame(i as f64 * 0.01, 125.0, 960.0, 0.018, 0.55));
    }

    let summary = summarize_frames(&frames, &AnalysisConfig::default());

    // Raw unweighted median snaps down into the low cluster (~145 Hz)
    assert!(summary.f0_median_hz.unwrap() < 150.0);

    // Weighted log-f0 geometric center sits stably in the middle (~172-182 Hz)
    let center = summary.f0_center_hz.unwrap();
    assert!(
        center > 168.0 && center < 186.0,
        "expected bimodal weighted center near ~176 Hz, got {center:.1}"
    );
    // Weighted low/high anchors cleanly locate `1` (~145 Hz) and `5` (~220 Hz)
    assert!((summary.f0_low_hz.unwrap() - 145.0).abs() < 8.0);
    assert!((summary.f0_high_hz.unwrap() - 220.0).abs() < 8.0);
    // Register ΔF anchors faithfully capture pitch-resonance coupling
    assert!((summary.delta_f_low_hz.unwrap() - 1050.0).abs() < 20.0);
    assert!((summary.delta_f_high_hz.unwrap() - 1240.0).abs() < 20.0);
}

// ---------------------------------------------------------------------------
// Full Praat Oracle regression suite
// ---------------------------------------------------------------------------

#[test]
fn matches_praat_golden_fixtures() {
    let root = fixtures_root();
    let oracle_text = fs::read_to_string(root.join("oracle.json"))
        .expect("fixtures/oracle.json missing; run oracle/generate_fixtures.py");
    let parsed = JsonParser::new(&oracle_text).parse_value();
    let cases = parsed.get("cases").as_arr();
    assert!(!cases.is_empty());

    let mut fem_a_h1h2c = None;
    let mut masc_a_h1h2c = None;
    let mut fem_a_df = None;
    let mut masc_a_df = None;

    for case in cases {
        let name = case.get("name").as_str();
        let wav_rel = case.get("wav_file").as_str();
        let (samples, sr) = read_wav_pcm16(&root.join(wav_rel));

        let cfg_json = case.get("config");
        let mut cfg = AnalysisConfig::default();
        cfg.pitch.time_step_s = cfg_json.get("time_step_s").as_f64().unwrap();
        cfg.pitch.pitch_floor_hz = cfg_json.get("pitch_floor_hz").as_f64().unwrap();
        cfg.pitch.pitch_ceiling_hz = cfg_json.get("pitch_ceiling_hz").as_f64().unwrap();
        cfg.formant.max_formant_hz = cfg_json.get("max_formant_hz").as_f64().unwrap();

        let praat_frames = case.get("praat_frames").as_arr();
        let frame_times: Vec<f64> = praat_frames
            .iter()
            .map(|fr| fr.get("time_s").as_f64().unwrap())
            .collect();

        let res = analyze_utterance_at_times(&samples, sr, &frame_times, &cfg);
        let rs = &res.summary;
        let ps = case.get("praat_summary");

        let p_f0 = ps.get("f0_median_hz").as_f64().unwrap();
        let p_f1 = ps.get("f1_median_hz").as_f64().unwrap();
        let p_f2 = ps.get("f2_median_hz").as_f64().unwrap();
        let p_f3 = ps.get("f3_median_hz").as_f64().unwrap();
        let p_f4 = ps.get("f4_median_hz").as_f64().unwrap();
        let p_df = ps.get("delta_f_median_hz").as_f64().unwrap();
        let p_hnr = ps.get("hnr_median_db").as_f64().unwrap();
        let p_h1h2 = ps.get("h1_h2_median_db").as_f64().unwrap();
        let p_h1h2c = ps.get("h1_h2_corrected_median_db").as_f64().unwrap();
        let p_h1a3 = ps.get("h1_a3_median_db").as_f64().unwrap();

        let r_f0 = rs.f0_median_hz.expect("missing f0");
        let r_f1 = rs.f1_median_hz.expect("missing F1");
        let r_f2 = rs.f2_median_hz.expect("missing F2");
        let r_f3 = rs.f3_median_hz.expect("missing F3");
        let r_f4 = rs.f4_median_hz.expect("missing F4");
        let r_df = rs.delta_f_median_hz.expect("missing delta_f");
        let r_hnr = rs.hnr_median_db.expect("missing HNR");
        let r_h1h2 = rs.h1_h2_median_db.expect("missing H1-H2");
        let r_h1h2c = rs.h1_h2_corrected_median_db.expect("missing H1*-H2*");
        let r_h1a3 = rs.h1_a3_median_db.expect("missing H1-A3");

        eprintln!(
            "[cmp] {name:26} | f0: {r_f0:6.2} vs {p_f0:6.2} (err {:+.2}) | \
             ΔF: {r_df:6.1} vs {p_df:6.1} (err {:+.1}) | \
             F1..F4 err=({:+.1},{:+.1},{:+.1},{:+.1}) | \
             H1*-H2*: {r_h1h2c:5.2} vs {p_h1h2c:5.2} | \
             H1-A3: {r_h1a3:5.2} vs {p_h1a3:5.2} | \
             HNR: {r_hnr:5.2} vs {p_hnr:5.2}",
            r_f0 - p_f0,
            r_df - p_df,
            r_f1 - p_f1,
            r_f2 - p_f2,
            r_f3 - p_f3,
            r_f4 - p_f4,
        );

        // 1. Pitch f0 accuracy
        assert!(
            (r_f0 - p_f0).abs() < 0.5,
            "{name}: f0 median mismatch: rust={r_f0:.3}, praat={p_f0:.3}"
        );

        // 2. Formant frequencies & ΔF accuracy
        assert!(
            (r_f1 - p_f1).abs() < 10.0,
            "{name}: F1 median mismatch: rust={r_f1:.2}, praat={p_f1:.2}"
        );
        assert!(
            (r_f2 - p_f2).abs() < 10.0,
            "{name}: F2 median mismatch: rust={r_f2:.2}, praat={p_f2:.2}"
        );
        assert!(
            (r_f3 - p_f3).abs() < 10.0,
            "{name}: F3 median mismatch: rust={r_f3:.2}, praat={p_f3:.2}"
        );
        assert!(
            (r_f4 - p_f4).abs() < 15.0,
            "{name}: F4 median mismatch: rust={r_f4:.2}, praat={p_f4:.2}"
        );
        assert!(
            (r_df - p_df).abs() < 5.0,
            "{name}: ΔF median mismatch: rust={r_df:.2}, praat={p_df:.2}"
        );

        // 3. Spectral vocal weight metrics
        assert!(
            (r_h1h2 - p_h1h2).abs() < 0.5,
            "{name}: H1-H2 mismatch: rust={r_h1h2:.3}, praat={p_h1h2:.3}"
        );
        assert!(
            (r_h1h2c - p_h1h2c).abs() < 0.8,
            "{name}: H1*-H2* mismatch: rust={r_h1h2c:.3}, praat={p_h1h2c:.3}"
        );
        assert!(
            (r_h1a3 - p_h1a3).abs() < 0.5,
            "{name}: H1-A3 mismatch: rust={r_h1a3:.3}, praat={p_h1a3:.3}"
        );

        // 4. HNR accuracy and guardrail verification
        let hnr_tol = if p_hnr > 30.0 { 3.5 } else { 1.0 };
        assert!(
            (r_hnr - p_hnr).abs() < hnr_tol,
            "{name}: HNR mismatch: rust={r_hnr:.2}, praat={p_hnr:.2}"
        );

        if name == "breathy_low_hnr_guardrail" {
            assert_eq!(rs.guardrail, GuardrailStatus::BreathyLowHnr);
        } else {
            assert_eq!(rs.guardrail, GuardrailStatus::Healthy);
        }

        // 5. Dynamic contour correlation & intonation span
        if name == "fem_intonation_contour" {
            let mut r_f0_seq = Vec::new();
            let mut p_f0_seq = Vec::new();
            for (rf, pf) in res.frames.iter().zip(praat_frames.iter()) {
                if let (Some(rv), Some(pv)) = (rf.f0_hz, pf.get("f0_hz").as_f64()) {
                    r_f0_seq.push(rv);
                    p_f0_seq.push(pv);
                }
            }
            assert!(r_f0_seq.len() >= 50, "too few matched voiced frames");
            let corr = pearson_r(&r_f0_seq, &p_f0_seq);
            assert!(corr > 0.995, "dynamic f0 correlation too low: {corr:.5}");

            let p_span = ps.get("intonation_span_st").as_f64().unwrap();
            let r_span = rs.intonation_span_st.unwrap();
            assert!(
                (r_span - p_span).abs() < 0.3,
                "intonation span mismatch: rust={r_span:.3}, praat={p_span:.3}"
            );
        }

        if name == "fem_vowel_a_195hz" {
            fem_a_h1h2c = Some(r_h1h2c);
            fem_a_df = Some(r_df);
        }
        if name == "masc_vowel_a_115hz" {
            masc_a_h1h2c = Some(r_h1h2c);
            masc_a_df = Some(r_df);
        }
    }

    // Verify clear physiological separation between female-light /a/ and male-heavy /a/
    assert!(
        fem_a_df.unwrap() - masc_a_df.unwrap() > 80.0,
        "expected female ΔF substantially higher than male ΔF"
    );
    assert!(
        fem_a_h1h2c.unwrap() - masc_a_h1h2c.unwrap() > 6.0,
        "expected female light H1*-H2* substantially higher than male heavy H1*-H2*"
    );
}

#[test]
fn streaming_audio_worklet_matches_batch() {
    let root = fixtures_root();
    let (samples, sr) = read_wav_pcm16(&root.join("audio/fem_vowel_a_195hz.wav"));
    let cfg = AnalysisConfig::default();

    let batch = analyze_utterance(&samples, sr, &cfg);
    let mut stream = StreamingAnalyzer::new(sr, cfg);

    let f32_samples: Vec<f32> = samples.iter().map(|&v| v as f32).collect();
    let mut streamed_frames = Vec::new();
    for chunk in f32_samples.chunks(128) {
        streamed_frames.extend(stream.push_f32(chunk));
    }

    assert!(
        streamed_frames.len() >= 30,
        "expected streaming frames from 0.6s audio, got {}",
        streamed_frames.len()
    );
    let stream_summary = summarize_frames(&streamed_frames, &cfg);

    let b_f0 = batch.summary.f0_median_hz.unwrap();
    let s_f0 = stream_summary.f0_median_hz.unwrap();
    assert!(
        (b_f0 - s_f0).abs() < 1.0,
        "streaming f0 mismatch: batch={b_f0:.2}, stream={s_f0:.2}"
    );

    let b_df = batch.summary.delta_f_median_hz.unwrap();
    let s_df = stream_summary.delta_f_median_hz.unwrap();
    assert!(
        (b_df - s_df).abs() < 20.0,
        "streaming ΔF mismatch: batch={b_df:.2}, stream={s_df:.2}"
    );

    let b_w = batch.summary.h1_h2_corrected_median_db.unwrap();
    let s_w = stream_summary.h1_h2_corrected_median_db.unwrap();
    assert!(
        (b_w - s_w).abs() < 1.5,
        "streaming H1*-H2* mismatch: batch={b_w:.2}, stream={s_w:.2}"
    );
}
