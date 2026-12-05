import { describe, expect, test } from "bun:test";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { buildAnchorCloud, buildPhraseFeedback, encodeVocalWeight } from "../js/feedback.js";
import { createDspEngine } from "../js/wasm-bridge.js";

const REPO_ROOT = join(import.meta.dir, "..", "..");
const WEB_DIR = join(REPO_ROOT, "web");
const WASM_PATH = join(WEB_DIR, "wasm", "hibikase_dsp.wasm");

function walkFiles(dir, out = []) {
  for (const name of readdirSync(dir)) {
    if (name === "tests" || name === "wasm") continue;
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) walkFiles(full, out);
    else out.push(full);
  }
  return out;
}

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

describe("physical zero-playback static audit", () => {
  test("web assets contain zero audio playback elements or Web Audio playback nodes", () => {
    const forbidden = [
      /<audio\b/i,
      /\bHTMLAudioElement\b/,
      /\bnew\s+Audio\s*\(/,
      /\bcreateBufferSource\b/,
      /\bcreateMediaElementSource\b/,
      /\bAudioBufferSourceNode\b/,
      /\.play\s*\(/,
    ];

    const files = walkFiles(WEB_DIR);
    expect(files.length).toBeGreaterThanOrEqual(8);

    for (const file of files) {
      const content = readFileSync(file, "utf8");
      for (const re of forbidden) {
        expect(re.test(content)).toBe(false);
      }
    }
  });
});

describe("anchor cloud & directional feedback", () => {
  test("extracts compact numeric anchor cloud and produces clear directional guidance", async () => {
    const engine = await createDspEngine(readFileSync(WASM_PATH));

    const femWav = readWavPcm16AsF32(join(REPO_ROOT, "fixtures", "audio", "fem_vowel_a_195hz.wav"));
    const femAnalysis = engine.analyzeUtterance(femWav.samples, femWav.sampleRate);
    const anchor = buildAnchorCloud({
      id: "a_ref",
      name: "温柔参考",
      color: "#a78bfa",
      analysis: femAnalysis,
    });

    expect(anchor.pointCount).toBeGreaterThan(40);
    expect(anchor.points.length).toBeLessThanOrEqual(220);
    expect(anchor.ellipse.dfMean).toBeGreaterThan(1000);
    expect(anchor.ellipse.f0Mean).toBeGreaterThan(185);
    expect(anchor.ellipse.f0P25).toBeLessThanOrEqual(anchor.ellipse.f0P50);
    expect(anchor.ellipse.f0P50).toBeLessThanOrEqual(anchor.ellipse.f0P75);
    expect(anchor.ellipse.dfP25).toBeLessThanOrEqual(anchor.ellipse.dfP75);

    // Compare male heavy /a/ against female light reference anchor
    const mascWav = readWavPcm16AsF32(
      join(REPO_ROOT, "fixtures", "audio", "masc_vowel_a_115hz.wav")
    );
    const mascAnalysis = engine.analyzeUtterance(mascWav.samples, mascWav.sampleRate);
    const mascFb = buildPhraseFeedback(mascAnalysis.summary, anchor);
    expect(mascFb.guardrailLevel).toBe("healthy");
    expect(mascFb.hints.some((h) => h.includes("共鸣腔略偏大"))).toBe(true);
    expect(mascFb.hints.some((h) => h.includes("声重略偏厚"))).toBe(true);

    // Verify soft airy speech (5.5-10 dB) stays healthy while whisper-low (< 5.5 dB) warns
    const softAiryFb = buildPhraseFeedback(
      {
        guardrail: "breathy_low_hnr",
        f0CenterHz: 186,
        deltaFCenterHz: 1148,
        weightCenterDb: 12.0,
        hnrMedianDb: 7.8,
      },
      anchor
    );
    expect(softAiryFb.guardrailLevel).toBe("healthy");
    expect(softAiryFb.guardrailText).toContain("柔和微气声");

    const whisperFb = buildPhraseFeedback(
      {
        guardrail: "breathy_low_hnr",
        f0CenterHz: 190,
        deltaFCenterHz: 1120,
        weightCenterDb: 14.0,
        hnrMedianDb: 4.2,
      },
      anchor
    );
    expect(whisperFb.guardrailLevel).toBe("warn");
    expect(whisperFb.guardrailText).toContain("HNR");

    // Verify pitch-resonance coupling feedback when high tone 5 is much brighter than low tone 1
    const couplingFb = buildPhraseFeedback(
      {
        guardrail: "healthy",
        f0CenterHz: 178,
        f0LowHz: 145,
        f0HighHz: 218,
        deltaFCenterHz: 1150,
        deltaFLowHz: 1050,
        deltaFHighHz: 1245,
        weightCenterDb: 7.5,
        hnrMedianDb: 16.0,
      },
      anchor
    );
    expect(couplingFb.hints.some((h) => h.includes("落到低音 1"))).toBe(true);
    expect(couplingFb.hints.some((h) => h.includes("五度 1→5"))).toBe(true);

    // Verify vocal weight visual encoding monotonicity
    const heavyEnc = encodeVocalWeight(-3.0);
    const lightEnc = encodeVocalWeight(10.0);
    expect(lightEnc.radius).toBeLessThan(heavyEnc.radius);
    expect(lightEnc.norm).toBeGreaterThan(heavyEnc.norm);
  });
});

describe("static web server smoke check", () => {
  test("serves index, worklet, and wasm with correct MIME types", async () => {
    const port = 14873;
    const proc = Bun.spawn(["bash", join(REPO_ROOT, "serve.sh"), String(port), "127.0.0.1"], {
      stdout: "pipe",
      stderr: "pipe",
    });

    try {
      // Wait briefly for Bun.serve to bind
      let ready = false;
      for (let i = 0; i < 30; i++) {
        try {
          const r = await fetch(`http://127.0.0.1:${port}/`);
          if (r.ok) {
            ready = true;
            break;
          }
        } catch {
          // retry
        }
        await Bun.sleep(50);
      }
      expect(ready).toBe(true);

      const checks = [
        ["/", "text/html"],
        ["/styles.css", "text/css"],
        ["/js/app.js", "application/javascript"],
        ["/js/worklet-processor.js", "application/javascript"],
        ["/wasm/hibikase_dsp.wasm", "application/wasm"],
        ["/manifest.webmanifest", "application/manifest+json"],
        ["/sw.js", "application/javascript"],
      ];

      for (const [path, expectedMime] of checks) {
        const res = await fetch(`http://127.0.0.1:${port}${path}`);
        expect(res.status).toBe(200);
        expect(res.headers.get("content-type")).toContain(expectedMime);
      }
    } finally {
      proc.kill();
      await proc.exited;
    }
  });
});
