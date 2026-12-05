import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { createDspEngine } from "../js/wasm-bridge.js";

const REPO_ROOT = join(import.meta.dir, "..", "..");
const WASM_PATH = join(REPO_ROOT, "web", "wasm", "hibikase_dsp.wasm");
const ORACLE_PATH = join(REPO_ROOT, "fixtures", "oracle.json");

function readWavPcm16AsF32(wavPath) {
  const buf = readFileSync(wavPath);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let pos = 12;
  let sampleRate = 0;
  let dataStart = 0;
  let dataSize = 0;
  while (pos + 8 <= buf.byteLength) {
    const id = String.fromCharCode(buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]);
    const size = view.getUint32(pos + 4, true);
    if (id === "fmt ") {
      sampleRate = view.getUint32(pos + 12, true);
    } else if (id === "data") {
      dataStart = pos + 8;
      dataSize = size;
      break;
    }
    pos += 8 + size + (size % 2);
  }
  const n = dataSize / 2;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = view.getInt16(dataStart + i * 2, true) / 32768.0;
  }
  return { samples: out, sampleRate };
}

describe("hibikase WASM DSP bridge", () => {
  test("matches Praat oracle across all golden fixtures", async () => {
    const wasmBytes = readFileSync(WASM_PATH);
    expect(wasmBytes.byteLength).toBeGreaterThan(10_000);
    expect(wasmBytes.byteLength).toBeLessThan(150_000);

    const engine = await createDspEngine(wasmBytes);
    const oracle = JSON.parse(readFileSync(ORACLE_PATH, "utf8"));

    for (const c of oracle.cases) {
      const wavPath = join(REPO_ROOT, "fixtures", c.wav_file);
      const { samples, sampleRate } = readWavPcm16AsF32(wavPath);
      const { summary, voicedFrames } = engine.analyzeUtterance(samples, sampleRate, {
        timeStepS: c.config.time_step_s,
        maxFormantHz: c.config.max_formant_hz,
        pitchFloorHz: c.config.pitch_floor_hz,
        pitchCeilingHz: c.config.pitch_ceiling_hz,
      });

      const ps = c.praat_summary;
      expect(voicedFrames.length).toBe(summary.voicedFrameCount);
      expect(Math.abs(summary.f0MedianHz - ps.f0_median_hz)).toBeLessThan(0.5);
      expect(Math.abs(summary.deltaFMedianHz - ps.delta_f_median_hz)).toBeLessThan(5.0);
      expect(Math.abs(summary.h1H2CorrectedMedianDb - ps.h1_h2_corrected_median_db)).toBeLessThan(0.8);
      expect(Math.abs(summary.h1A3MedianDb - ps.h1_a3_median_db)).toBeLessThan(0.6);

      if (c.name === "breathy_low_hnr_guardrail") {
        expect(summary.guardrail).toBe("breathy_low_hnr");
        expect(Math.abs(summary.hnrMedianDb - ps.hnr_median_db)).toBeLessThan(1.0);
      } else {
        expect(summary.guardrail).toBe("healthy");
      }
    }
  });

  test("streaming 128-sample chunks matches batch analysis", async () => {
    const engine = await createDspEngine(readFileSync(WASM_PATH));
    const { samples, sampleRate } = readWavPcm16AsF32(
      join(REPO_ROOT, "fixtures", "audio", "fem_vowel_a_195hz.wav")
    );

    const stream = engine.createStream(sampleRate);
    const frames = [];
    for (let i = 0; i < samples.length; i += 128) {
      frames.push(...stream.push(samples.subarray(i, Math.min(i + 128, samples.length))));
    }
    stream.free();

    const voiced = frames.filter((f) => f.f0Hz !== null && f.deltaFHz !== null);
    expect(voiced.length).toBeGreaterThan(30);
    const mid = voiced[Math.floor(voiced.length / 2)];
    expect(Math.abs(mid.f0Hz - 195.0)).toBeLessThan(1.5);
    expect(Math.abs(mid.deltaFHz - 1072.0)).toBeLessThan(25.0);
    expect(mid.h1H2CorrectedDb).toBeGreaterThan(4.5);
  });

  test("noise gate suppresses low-level periodic room hum in streaming and batch", async () => {
    const engine = await createDspEngine(readFileSync(WASM_PATH));
    const sr = 48000;
    const hum = new Float32Array(sr);
    for (let i = 0; i < sr; i++) {
      hum[i] = 0.006 * Math.sin((2 * Math.PI * 120 * i) / sr);
    }

    const batch = engine.analyzeUtterance(hum, sr, { minRms: 0.01 });
    expect(batch.summary.voicedFrameCount).toBe(0);
    expect(batch.summary.guardrail).toBe("insufficient_voicing");

    const stream = engine.createStream(sr, { minRms: 0.01 });
    let voiced = 0;
    for (let i = 0; i < hum.length; i += 128) {
      for (const fr of stream.push(hum.subarray(i, Math.min(i + 128, hum.length)))) {
        if (fr.f0Hz !== null) voiced += 1;
      }
    }
    expect(voiced).toBe(0);

    // Lowering the gate dynamically below the hum lets the signal through
    stream.setMinRms(0.001);
    let voicedAfterLower = 0;
    for (let i = 0; i < hum.length; i += 128) {
      for (const fr of stream.push(hum.subarray(i, Math.min(i + 128, hum.length)))) {
        if (fr.f0Hz !== null) voicedAfterLower += 1;
      }
    }
    stream.free();
    expect(voicedAfterLower).toBeGreaterThan(10);
  });
});
