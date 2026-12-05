/**
 * hibikase main application controller.
 *
 * Hard invariant: physical zero playback.
 * - Zero audio playback elements or Web Audio playback nodes exist in this app.
 * - Microphone AudioWorklet connects strictly to a zero-gain sink.
 * - Reference audio files are decoded strictly for PCM feature extraction and
 *   immediately discarded from memory.
 */

import { TargetCanvasRenderer } from "./canvas-target.js";
import {
  ANCHOR_PALETTE,
  buildAnchorCloud,
  buildPhraseFeedback,
  encodeVocalWeight,
  subsample,
} from "./feedback.js";
import {
  appendHistoryEntry,
  clearHistory,
  loadAnchors,
  loadHistory,
  loadPrefs,
  saveAnchors,
  savePrefs,
} from "./storage.js";
import { TrendChartRenderer } from "./trend-chart.js";
import { createDspEngine } from "./wasm-bridge.js";

const MAX_PHRASE_SECONDS = 20;
const SPEECH_PITCH_FLOOR_HZ = 75;
const SPEECH_PITCH_CEILING_HZ = 380;

const state = {
  wasmBytes: null,
  dspEngine: null,
  audioCtx: null,
  micStream: null,
  sourceNode: null,
  workletNode: null,
  silentGain: null,
  micActive: false,
  mode: "live", // "live" | "phrase"
  capturing: false,
  captureChunks: [],
  captureSamples: 0,
  captureStartMs: 0,
  captureSampleRate: 48000,
  calibratingNoise: false,
  noiseSamplesDb: [],
  prefs: loadPrefs(),
  anchors: loadAnchors(),
  history: loadHistory(),
};

const els = {
  micBtn: document.getElementById("mic-btn"),
  micStatus: document.getElementById("mic-status"),
  modeLiveBtn: document.getElementById("mode-live-btn"),
  modePhraseBtn: document.getElementById("mode-phrase-btn"),
  viewDfBtn: document.getElementById("view-df-btn"),
  viewFormantsBtn: document.getElementById("view-formants-btn"),
  ceil5500Btn: document.getElementById("ceil-5500-btn"),
  ceil5000Btn: document.getElementById("ceil-5000-btn"),
  guideToggle: document.getElementById("guide-toggle"),
  holdPhraseBtn: document.getElementById("hold-phrase-btn"),
  targetCanvas: document.getElementById("target-canvas"),
  trendCanvas: document.getElementById("trend-canvas"),
  metricF0: document.getElementById("m-f0"),
  metricF0Sub: document.getElementById("m-f0-sub"),
  metricDf: document.getElementById("m-df"),
  metricDfSub: document.getElementById("m-df-sub"),
  metricWeight: document.getElementById("m-weight"),
  metricWeightSub: document.getElementById("m-weight-sub"),
  metricHnr: document.getElementById("m-hnr"),
  metricFormants: document.getElementById("m-formants"),
  guardrailBox: document.getElementById("guardrail-box"),
  feedbackHeadline: document.getElementById("feedback-headline"),
  feedbackHints: document.getElementById("feedback-hints"),
  dropZone: document.getElementById("anchor-drop-zone"),
  fileInput: document.getElementById("anchor-file-input"),
  anchorStatus: document.getElementById("anchor-status"),
  anchorList: document.getElementById("anchor-list"),
  trendTabs: document.querySelectorAll("[data-trend-metric]"),
  clearHistoryBtn: document.getElementById("clear-history-btn"),
  historyCount: document.getElementById("history-count"),
  wasmBadge: document.getElementById("wasm-badge"),
  levelFill: document.getElementById("level-fill"),
  levelGateMarker: document.getElementById("level-gate-marker"),
  noiseGateSlider: document.getElementById("noise-gate-slider"),
  noiseGateVal: document.getElementById("noise-gate-val"),
  calibrateNoiseBtn: document.getElementById("calibrate-noise-btn"),
};

const targetRenderer = new TargetCanvasRenderer(els.targetCanvas);
const trendRenderer = new TrendChartRenderer(els.trendCanvas);

function dbToRms(db) {
  return Math.pow(10, db / 20);
}

function rmsToDb(rms) {
  if (!Number.isFinite(rms) || rms <= 1e-6) return -65;
  return Math.max(-65, Math.min(0, 20 * Math.log10(rms)));
}

function dbToMeterPct(db) {
  // Visual range [-60 dB .. -10 dB] -> [0% .. 100%]
  return Math.max(0, Math.min(100, ((db + 60) / 50) * 100));
}

function applyNoiseGateDb(db) {
  const clamped = Math.max(-58, Math.min(-20, Math.round(db)));
  state.prefs.noiseGateDb = clamped;
  savePrefs(state.prefs);
  els.noiseGateSlider.value = String(clamped);
  els.noiseGateVal.textContent = `${clamped} dB`;
  els.levelGateMarker.style.left = `${dbToMeterPct(clamped)}%`;
  state.workletNode?.port.postMessage({
    type: "set-min-rms",
    minRms: dbToRms(clamped),
  });
}

function updateLevelMeter(rms) {
  const db = rmsToDb(rms);
  const pct = dbToMeterPct(db);
  els.levelFill.style.width = `${pct.toFixed(1)}%`;
  els.levelFill.classList.toggle("above-gate", db >= state.prefs.noiseGateDb);
  if (state.calibratingNoise) {
    state.noiseSamplesDb.push(db);
  }
}

async function startNoiseCalibration() {
  if (state.calibratingNoise) return;
  if (!state.micActive) {
    await startMic();
    if (!state.micActive) return;
  }
  state.calibratingNoise = true;
  state.noiseSamplesDb = [];
  els.calibrateNoiseBtn.classList.add("active");
  els.calibrateNoiseBtn.textContent = "请保持安静 (1s)…";
  els.micStatus.textContent = "正在采样环境底噪，请先安静 1 秒…";

  setTimeout(() => {
    state.calibratingNoise = false;
    els.calibrateNoiseBtn.classList.remove("active");
    els.calibrateNoiseBtn.textContent = "测底噪 (1s)";

    const samples = state.noiseSamplesDb.slice().sort((a, b) => a - b);
    state.noiseSamplesDb = [];
    if (samples.length < 3) {
      els.micStatus.textContent = "底噪采样帧不足，请再试一次";
      return;
    }
    const p90 = samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.9))];
    const targetGate = Math.max(-54, Math.min(-22, Math.round(p90 + 6)));
    applyNoiseGateDb(targetGate);
    els.micStatus.textContent = `环境底噪约 ${Math.round(p90)} dB，门限已自动设为 ${targetGate} dB`;
  }, 1000);
}

function activeTargetAnchor() {
  return (
    state.anchors.find((a) => a.activeTarget && a.visible) ||
    state.anchors.find((a) => a.visible) ||
    null
  );
}

function fmtHz(v) {
  return v !== null && Number.isFinite(v) ? `${Math.round(v)} Hz` : "—";
}

function fmtDb(v) {
  return v !== null && Number.isFinite(v) ? `${v.toFixed(1)} dB` : "—";
}

function updateTelemetryFromFrame(fr) {
  if (!fr || fr.f0Hz === null) return;
  els.metricF0.textContent = fmtHz(fr.f0Hz);
  els.metricF0Sub.textContent = "实时基频";
  els.metricDf.textContent = fmtHz(fr.deltaFHz);
  els.metricDfSub.textContent = "实时共鸣";
  const wVal = fr.h1H2CorrectedDb ?? fr.h1H2Db;
  const enc = encodeVocalWeight(wVal);
  els.metricWeight.textContent = fmtDb(wVal);
  els.metricWeightSub.textContent = enc.label;
  els.metricWeightSub.style.color = enc.color;
  els.metricHnr.textContent = fmtDb(fr.hnrDb);

  const fList = [fr.f1Hz, fr.f2Hz, fr.f3Hz, fr.f4Hz].map((v) =>
    v !== null ? Math.round(v) : "—"
  );
  els.metricFormants.textContent = `F1 ${fList[0]} · F2 ${fList[1]} · F3 ${fList[2]} · F4 ${fList[3]} Hz`;

  if (fr.hnrDb !== null && fr.hnrDb < 5.5) {
    setGuardrail(
      "warn",
      `实时 HNR ${fr.hnrDb.toFixed(1)} dB：接近纯气声/耳语，轻柔收一点声带闭合，保持喉咙放松。`
    );
  } else if (fr.hnrDb !== null && fr.hnrDb < 10.0) {
    setGuardrail("healthy", `实时 HNR ${fr.hnrDb.toFixed(1)} dB · 柔和微气声质感，保持喉咙放松。`);
  } else if (fr.hnrDb !== null) {
    setGuardrail("healthy", `实时 HNR ${fr.hnrDb.toFixed(1)} dB · 闭合清晰，保持颈部与喉咙放松。`);
  }
}

function updateTelemetryFromSummary(summary) {
  const f0Center = summary.f0CenterHz ?? summary.f0MedianHz;
  const f0Low = summary.f0LowHz ?? summary.f0P10Hz;
  const f0High = summary.f0HighHz ?? summary.f0P90Hz;
  const spanSt =
    f0Low && f0High && f0Low > 0 ? 12 * Math.log2(f0High / f0Low) : summary.intonationSpanSt;

  els.metricF0.textContent = fmtHz(f0Center);
  els.metricF0Sub.textContent =
    f0Low && f0High && spanSt !== null && spanSt >= 1.5
      ? `1: ${Math.round(f0Low)} · 5: ${Math.round(f0High)} Hz (${spanSt.toFixed(1)} st)`
      : spanSt !== null
        ? `起伏 ${spanSt.toFixed(1)} st`
        : "语流中轴";

  const dfCenter = summary.deltaFCenterHz ?? summary.deltaFMedianHz;
  els.metricDf.textContent = fmtHz(dfCenter);
  els.metricDfSub.textContent =
    summary.deltaFLowHz !== null &&
    summary.deltaFHighHz !== null &&
    Math.abs(summary.deltaFHighHz - summary.deltaFLowHz) >= 35
      ? `低音 ${Math.round(summary.deltaFLowHz)} → 高音 ${Math.round(summary.deltaFHighHz)}`
      : "元音核加权";

  const wVal =
    summary.weightCenterDb ?? summary.h1H2CorrectedMedianDb ?? summary.h1H2MedianDb;
  const enc = encodeVocalWeight(wVal);
  els.metricWeight.textContent = fmtDb(wVal);
  els.metricWeightSub.textContent =
    summary.h1A3MedianDb !== null
      ? `${enc.label} · Tilt ${summary.h1A3MedianDb.toFixed(1)} dB`
      : enc.label;
  els.metricWeightSub.style.color = enc.color;
  els.metricHnr.textContent = fmtDb(summary.hnrMedianDb);

  const fList = [
    summary.f1MedianHz,
    summary.f2MedianHz,
    summary.f3MedianHz,
    summary.f4MedianHz,
  ].map((v) => (v !== null ? Math.round(v) : "—"));
  els.metricFormants.textContent = `F1 ${fList[0]} · F2 ${fList[1]} · F3 ${fList[2]} · F4 ${fList[3]} Hz`;
}

function setGuardrail(level, text) {
  els.guardrailBox.dataset.level = level;
  els.guardrailBox.textContent = text;
}

function renderFeedbackCard(feedback) {
  els.feedbackHeadline.textContent = feedback.headline;
  setGuardrail(feedback.guardrailLevel, feedback.guardrailText);
  els.feedbackHints.innerHTML = "";
  for (const h of feedback.hints) {
    const li = document.createElement("li");
    li.textContent = h;
    els.feedbackHints.appendChild(li);
  }
}

function syncVisualState() {
  const target = activeTargetAnchor();
  targetRenderer.setViewMode(state.prefs.viewMode);
  targetRenderer.setShowGuideBand(state.prefs.showGuideBand);
  targetRenderer.setAnchors(state.anchors, target?.id ?? null);
  trendRenderer.setEntries(state.history);
  els.historyCount.textContent = `${state.history.length} 句`;

  els.viewDfBtn.classList.toggle("active", state.prefs.viewMode === "deltaf");
  els.viewFormantsBtn.classList.toggle("active", state.prefs.viewMode === "formants");
  els.ceil5500Btn.classList.toggle("active", state.prefs.maxFormantHz >= 5250);
  els.ceil5000Btn.classList.toggle("active", state.prefs.maxFormantHz < 5250);
  els.guideToggle.checked = state.prefs.showGuideBand;

  els.modeLiveBtn.classList.toggle("active", state.mode === "live");
  els.modePhraseBtn.classList.toggle("active", state.mode === "phrase");
  els.holdPhraseBtn.classList.toggle("phrase-emphasis", state.mode === "phrase");

  const gateDb = state.prefs.noiseGateDb ?? -40;
  els.noiseGateSlider.value = String(gateDb);
  els.noiseGateVal.textContent = `${gateDb} dB`;
  els.levelGateMarker.style.left = `${dbToMeterPct(gateDb)}%`;
}

function renderAnchorList() {
  els.anchorList.innerHTML = "";
  if (state.anchors.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-hint";
    empty.textContent = "还没有参考锚点。拖入喜欢的女声片段或自己自然说话的短音频，本地提取半透明云团。";
    els.anchorList.appendChild(empty);
    return;
  }

  for (const anchor of state.anchors) {
    const row = document.createElement("div");
    row.className = "anchor-item";

    const top = document.createElement("div");
    top.className = "anchor-item-top";

    const visLabel = document.createElement("label");
    visLabel.className = "anchor-name-wrap";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = anchor.visible;
    checkbox.addEventListener("change", () => {
      anchor.visible = checkbox.checked;
      saveAnchors(state.anchors);
      syncVisualState();
    });

    const swatch = document.createElement("span");
    swatch.className = "anchor-swatch";
    swatch.style.background = anchor.color;

    const nameSpan = document.createElement("span");
    nameSpan.className = "anchor-name";
    nameSpan.textContent = anchor.name;

    visLabel.append(checkbox, swatch, nameSpan);

    const actions = document.createElement("div");
    actions.className = "anchor-actions";

    const targetBtn = document.createElement("button");
    targetBtn.type = "button";
    targetBtn.className = "chip-btn" + (anchor.activeTarget ? " active" : "");
    targetBtn.textContent = anchor.activeTarget ? "当前目标" : "设为目标";
    targetBtn.addEventListener("click", () => {
      for (const a of state.anchors) a.activeTarget = a.id === anchor.id;
      anchor.visible = true;
      saveAnchors(state.anchors);
      renderAnchorList();
      syncVisualState();
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "chip-btn danger";
    delBtn.textContent = "删除";
    delBtn.addEventListener("click", () => {
      state.anchors = state.anchors.filter((a) => a.id !== anchor.id);
      if (state.anchors.length > 0 && !state.anchors.some((a) => a.activeTarget)) {
        state.anchors[0].activeTarget = true;
      }
      saveAnchors(state.anchors);
      renderAnchorList();
      syncVisualState();
    });

    actions.append(targetBtn, delBtn);
    top.append(visLabel, actions);

    const meta = document.createElement("div");
    meta.className = "anchor-meta";
    const s = anchor.summary || {};
    meta.textContent = `f0 ${fmtHz(s.f0MedianHz)} · ΔF ${fmtHz(s.deltaFMedianHz)} · H1*-H2* ${fmtDb(
      s.h1H2CorrectedMedianDb ?? s.h1H2MedianDb
    )} · ${anchor.pointCount} 帧`;

    row.append(top, meta);
    els.anchorList.appendChild(row);
  }
}

// ---------------------------------------------------------------------------
// WASM initialization
// ---------------------------------------------------------------------------

async function initWasm() {
  const resp = await fetch("./wasm/hibikase_dsp.wasm");
  if (!resp.ok) {
    throw new Error(`无法加载 WASM (${resp.status})`);
  }
  const bytes = await resp.arrayBuffer();
  state.wasmBytes = bytes;
  state.dspEngine = await createDspEngine(bytes);
  const kb = (bytes.byteLength / 1024).toFixed(1);
  els.wasmBadge.textContent = `Rust WASM ${kb} KB · 本地就绪`;
}

// ---------------------------------------------------------------------------
// Microphone & strictly-silent AudioWorklet pipeline
// ---------------------------------------------------------------------------

async function startMic() {
  if (state.micActive) return;
  if (!state.wasmBytes) {
    await initWasm();
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    els.micStatus.textContent = "当前环境不支持麦克风（移动端需使用 HTTPS 或 localhost）";
    return;
  }

  try {
    els.micStatus.textContent = "正在请求麦克风权限…";
    // Disable browser WebRTC DSP so formants, HNR, and spectral tilt stay faithful
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
      video: false,
    });

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    await ctx.audioWorklet.addModule("./js/worklet-processor.js");

    const source = ctx.createMediaStreamSource(stream);
    const worklet = new AudioWorkletNode(ctx, "hibikase-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    });
    // Hard zero-gain sink keeps Web Audio scheduling alive with guaranteed 0.0 audio output
    const silentGain = ctx.createGain();
    silentGain.gain.value = 0;

    source.connect(worklet);
    worklet.connect(silentGain);
    silentGain.connect(ctx.destination);

    worklet.port.onmessage = (event) => handleWorkletMessage(event.data);
    worklet.port.postMessage({
      type: "init-wasm",
      wasmBytes: state.wasmBytes.slice(0),
      config: {
        timeStepS: 0.02,
        maxFormantHz: state.prefs.maxFormantHz,
        pitchFloorHz: SPEECH_PITCH_FLOOR_HZ,
        pitchCeilingHz: SPEECH_PITCH_CEILING_HZ,
        minRms: dbToRms(state.prefs.noiseGateDb ?? -40),
      },
    });
    worklet.port.postMessage({ type: "set-live", live: state.mode === "live" });

    state.audioCtx = ctx;
    state.micStream = stream;
    state.sourceNode = source;
    state.workletNode = worklet;
    state.silentGain = silentGain;
    state.captureSampleRate = ctx.sampleRate;
    state.micActive = true;

    els.micBtn.textContent = "停止麦克风";
    els.micBtn.classList.add("active");
    els.micStatus.textContent = `麦克风已开启 (${ctx.sampleRate} Hz · 物理静音分析中)`;
  } catch (err) {
    els.micStatus.textContent = `无法开启麦克风：${err instanceof Error ? err.message : String(err)}`;
  }
}

function stopMic() {
  if (!state.micActive) return;
  if (state.capturing) {
    finishPhraseCapture(true);
  }
  try {
    state.workletNode?.port.postMessage({ type: "dispose" });
    state.sourceNode?.disconnect();
    state.workletNode?.disconnect();
    state.silentGain?.disconnect();
    state.micStream?.getTracks().forEach((t) => t.stop());
    state.audioCtx?.close();
  } catch {
    // Ignore cleanup errors
  }
  state.audioCtx = null;
  state.micStream = null;
  state.sourceNode = null;
  state.workletNode = null;
  state.silentGain = null;
  state.micActive = false;

  targetRenderer.clearLive();
  els.levelFill.style.width = "0%";
  els.levelFill.classList.remove("above-gate");
  els.micBtn.textContent = "开启麦克风";
  els.micBtn.classList.remove("active");
  els.micStatus.textContent = "麦克风已关闭";
}

function handleWorkletMessage(msg) {
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "level") {
    updateLevelMeter(msg.rms || 0);
  } else if (msg.type === "frame" && state.mode === "live" && !state.capturing) {
    updateLevelMeter(msg.rms || 0);
    const fr = msg.frame;
    // Ignore low-HNR unvoiced breath / fricative frames that falsely lock onto F1
    const isLikelyBreathArtifact =
      fr && fr.f0Hz !== null && fr.hnrDb !== null && fr.hnrDb < 4.5 && fr.f0Hz > 280;
    const cleanFrame = isLikelyBreathArtifact ? { ...fr, f0Hz: null } : fr;
    targetRenderer.pushLiveFrame(cleanFrame);
    updateTelemetryFromFrame(cleanFrame);
  } else if (msg.type === "capture-chunk" && state.capturing) {
    updateLevelMeter(msg.rms || 0);
    const maxSamples = Math.round(state.captureSampleRate * MAX_PHRASE_SECONDS);
    if (state.captureSamples < maxSamples) {
      state.captureChunks.push(msg.chunk);
      state.captureSamples += msg.chunk.length;
    }
    const elapsedS = (performance.now() - state.captureStartMs) / 1000;
    targetRenderer.setCaptureState(true, msg.rms || 0, elapsedS);
    if (elapsedS >= MAX_PHRASE_SECONDS) {
      finishPhraseCapture(false);
    }
  } else if (msg.type === "error") {
    els.micStatus.textContent = `Worklet 异常：${msg.message}`;
  }
}

// ---------------------------------------------------------------------------
// Single-phrase capture (Hold Space / Long-press Button, Zero Playback)
// ---------------------------------------------------------------------------

async function startPhraseCapture() {
  if (state.capturing) return;
  if (!state.micActive) {
    await startMic();
    if (!state.micActive) return;
  }
  if (state.audioCtx?.state === "suspended") {
    await state.audioCtx.resume();
  }

  state.capturing = true;
  state.captureChunks = [];
  state.captureSamples = 0;
  state.captureStartMs = performance.now();

  state.workletNode?.port.postMessage({ type: "set-live", live: false });
  state.workletNode?.port.postMessage({ type: "set-capturing", capturing: true });
  targetRenderer.clearLive();
  targetRenderer.setCaptureState(true, 0, 0);
  els.holdPhraseBtn.classList.add("holding");
  els.holdPhraseBtn.textContent = "正在聆听… 松手后静默分析";
}

function finishPhraseCapture(cancelled = false) {
  if (!state.capturing) return;
  state.capturing = false;
  state.workletNode?.port.postMessage({ type: "set-capturing", capturing: false });
  state.workletNode?.port.postMessage({ type: "set-live", live: state.mode === "live" });
  targetRenderer.setCaptureState(false, 0, 0);
  els.holdPhraseBtn.classList.remove("holding");
  els.holdPhraseBtn.textContent = "按住空格 / 长按说一句（松手静默分析）";

  const chunks = state.captureChunks;
  const totalLen = state.captureSamples;
  state.captureChunks = [];
  state.captureSamples = 0;

  if (cancelled || totalLen < state.captureSampleRate * 0.12 || !state.dspEngine) {
    for (const c of chunks) c.fill(0);
    if (!cancelled) {
      renderFeedbackCard(buildPhraseFeedback(null, activeTargetAnchor()));
    }
    return;
  }

  // Merge ephemeral PCM, analyze with full Viterbi Praat pipeline, then zero & discard immediately
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
    c.fill(0);
  }

  const analysis = state.dspEngine.analyzeUtterance(merged, state.captureSampleRate, {
    timeStepS: 0.01,
    maxFormantHz: state.prefs.maxFormantHz,
    pitchFloorHz: SPEECH_PITCH_FLOOR_HZ,
    pitchCeilingHz: SPEECH_PITCH_CEILING_HZ,
    minRms: dbToRms(state.prefs.noiseGateDb ?? -40),
  });
  merged.fill(0); // Immediately wipe ephemeral PCM from JS heap

  const validRaw = analysis.voicedFrames.filter((fr) => fr.f0Hz !== null && fr.deltaFHz !== null);
  const maxRms = Math.max(1e-5, ...validRaw.map((fr) => fr.rms || 0));
  const validPoints = subsample(
    validRaw.map((fr) => ({
      df: fr.deltaFHz,
      f0: fr.f0Hz,
      f1: fr.f1Hz,
      f2: fr.f2Hz,
      w: fr.h1H2CorrectedDb ?? fr.h1H2Db,
      e: Math.max(0.05, Math.min(1, ((fr.rms || 0) / maxRms) * Math.max(0.3, fr.voicingStrength || 0.7))),
    })),
    180
  );

  targetRenderer.setLastPhrase({ summary: analysis.summary, points: validPoints });
  updateTelemetryFromSummary(analysis.summary);

  const target = activeTargetAnchor();
  const feedback = buildPhraseFeedback(analysis.summary, target);
  renderFeedbackCard(feedback);

  if (analysis.summary.guardrail !== "insufficient_voicing") {
    state.history = appendHistoryEntry({
      id: `p_${Date.now()}`,
      ts: new Date().toISOString(),
      targetAnchorName: target?.name ?? null,
      summary: analysis.summary,
    });
    syncVisualState();
  }
}

// ---------------------------------------------------------------------------
// Reference Anchor Local File Extraction (Zero Playback, Zero Upload)
// ---------------------------------------------------------------------------

async function importReferenceFile(file) {
  if (!file) return;
  if (!state.dspEngine) {
    await initWasm();
  }

  els.anchorStatus.textContent = `正在静默提取「${file.name}」的频域云团…`;
  let decodeCtx = null;
  try {
    const arrBuf = await file.arrayBuffer();
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    decodeCtx = new AudioCtx();
    const audioBuffer = await decodeCtx.decodeAudioData(arrBuf);

    // Downmix to mono Float32Array (cap at first 90s to stay instant on mobile)
    const maxLen = Math.min(audioBuffer.length, Math.round(audioBuffer.sampleRate * 90));
    const mono = new Float32Array(maxLen);
    const chCount = audioBuffer.numberOfChannels;
    for (let ch = 0; ch < chCount; ch++) {
      const data = audioBuffer.getChannelData(ch);
      const scale = 1 / chCount;
      for (let i = 0; i < maxLen; i++) {
        mono[i] += data[i] * scale;
      }
    }

    const analysis = state.dspEngine.analyzeUtterance(mono, audioBuffer.sampleRate, {
      timeStepS: 0.015,
      maxFormantHz: state.prefs.maxFormantHz,
      pitchFloorHz: SPEECH_PITCH_FLOOR_HZ,
      pitchCeilingHz: SPEECH_PITCH_CEILING_HZ,
    });
    mono.fill(0); // Discard raw PCM immediately

    if (analysis.summary.voicedFrameCount < 5) {
      els.anchorStatus.textContent = "这段音频中有效有声帧不足，换一段清晰人声试试。";
      return;
    }

    const baseName = file.name.replace(/\.[^.]+$/, "").slice(0, 24);
    const color = ANCHOR_PALETTE[state.anchors.length % ANCHOR_PALETTE.length];
    for (const a of state.anchors) a.activeTarget = false;

    const anchor = buildAnchorCloud({
      id: `a_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      name: baseName,
      color,
      analysis,
    });
    state.anchors.push(anchor);
    saveAnchors(state.anchors);
    renderAnchorList();
    syncVisualState();

    els.anchorStatus.textContent = `已提取「${anchor.name}」(${anchor.pointCount} 帧)，原始音频已释放。`;
  } catch (err) {
    els.anchorStatus.textContent = `解码失败：${err instanceof Error ? err.message : String(err)}`;
  } finally {
    if (decodeCtx) {
      decodeCtx.close().catch(() => {});
    }
  }
}

// ---------------------------------------------------------------------------
// UI Event Wiring
// ---------------------------------------------------------------------------

function setMode(mode) {
  state.mode = mode === "phrase" ? "phrase" : "live";
  if (state.mode === "phrase") {
    targetRenderer.clearLive();
  }
  state.workletNode?.port.postMessage({
    type: "set-live",
    live: state.mode === "live" && !state.capturing,
  });
  syncVisualState();
}

els.micBtn.addEventListener("click", () => {
  if (state.micActive) stopMic();
  else startMic();
});

els.modeLiveBtn.addEventListener("click", () => setMode("live"));
els.modePhraseBtn.addEventListener("click", () => setMode("phrase"));

els.viewDfBtn.addEventListener("click", () => {
  state.prefs.viewMode = "deltaf";
  savePrefs(state.prefs);
  syncVisualState();
});

els.viewFormantsBtn.addEventListener("click", () => {
  state.prefs.viewMode = "formants";
  savePrefs(state.prefs);
  syncVisualState();
});

function applyMaxFormantHz(hz) {
  state.prefs.maxFormantHz = hz;
  savePrefs(state.prefs);
  targetRenderer.clearLive();
  state.workletNode?.port.postMessage({
    type: "update-config",
    config: {
      timeStepS: 0.02,
      maxFormantHz: hz,
      pitchFloorHz: SPEECH_PITCH_FLOOR_HZ,
      pitchCeilingHz: SPEECH_PITCH_CEILING_HZ,
      minRms: dbToRms(state.prefs.noiseGateDb ?? -40),
    },
  });
  syncVisualState();
}

els.ceil5500Btn.addEventListener("click", () => applyMaxFormantHz(5500));
els.ceil5000Btn.addEventListener("click", () => applyMaxFormantHz(5000));

els.guideToggle.addEventListener("change", () => {
  state.prefs.showGuideBand = els.guideToggle.checked;
  savePrefs(state.prefs);
  syncVisualState();
});

els.noiseGateSlider.addEventListener("input", () => {
  applyNoiseGateDb(Number(els.noiseGateSlider.value));
});

els.calibrateNoiseBtn.addEventListener("click", () => {
  startNoiseCalibration();
});

// Pointer hold (works seamlessly on touch screens & desktop mouse)
els.holdPhraseBtn.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  els.holdPhraseBtn.setPointerCapture?.(e.pointerId);
  startPhraseCapture();
});
const releasePointer = (e) => {
  e.preventDefault();
  finishPhraseCapture(false);
};
els.holdPhraseBtn.addEventListener("pointerup", releasePointer);
els.holdPhraseBtn.addEventListener("pointercancel", () => finishPhraseCapture(true));

// Desktop Spacebar hold-to-speak
window.addEventListener("keydown", (e) => {
  if (e.code !== "Space" || e.repeat) return;
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "BUTTON") return;
  e.preventDefault();
  startPhraseCapture();
});
window.addEventListener("keyup", (e) => {
  if (e.code !== "Space") return;
  if (state.capturing) {
    e.preventDefault();
    finishPhraseCapture(false);
  }
});
window.addEventListener("blur", () => {
  if (state.capturing) finishPhraseCapture(true);
});

// Reference anchor drag & drop + click
els.dropZone.addEventListener("click", () => els.fileInput.click());
els.fileInput.addEventListener("change", () => {
  const file = els.fileInput.files?.[0];
  els.fileInput.value = "";
  if (file) importReferenceFile(file);
});
els.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropZone.classList.add("drag-over");
});
els.dropZone.addEventListener("dragleave", () => {
  els.dropZone.classList.remove("drag-over");
});
els.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropZone.classList.remove("drag-over");
  const file = e.dataTransfer?.files?.[0];
  if (file) importReferenceFile(file);
});

// Trend metric tabs
els.trendTabs.forEach((btn) => {
  btn.addEventListener("click", () => {
    const metric = btn.dataset.trendMetric;
    els.trendTabs.forEach((b) => b.classList.toggle("active", b === btn));
    trendRenderer.setMetric(metric);
  });
});

els.clearHistoryBtn.addEventListener("click", () => {
  if (state.history.length === 0) return;
  state.history = clearHistory();
  targetRenderer.setLastPhrase(null);
  syncVisualState();
});

// Boot
renderAnchorList();
syncVisualState();
initWasm().catch((err) => {
  els.wasmBadge.textContent = `WASM 加载失败: ${err.message}`;
});

// Register offline Service Worker (when served over http/https)
if ("serviceWorker" in navigator && location.protocol.startsWith("http")) {
  navigator.serviceWorker.register("./sw.js").catch(() => {});
}
