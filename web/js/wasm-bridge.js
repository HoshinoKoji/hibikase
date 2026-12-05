/**
 * Zero-dependency JS wrapper around `hibikase_dsp.wasm`.
 *
 * Works identically in browser main thread and Bun tests.
 * Never retains audio buffers beyond the synchronous WASM analysis call.
 */

export const FRAME_STRIDE = 13;
export const SUMMARY_LEN = 26;

export const DEFAULT_ANALYSIS_CONFIG = Object.freeze({
  timeStepS: 0.01,
  maxFormantHz: 5500.0,
  pitchFloorHz: 75.0,
  pitchCeilingHz: 600.0,
  minRms: 0.004,
});

const GUARDRAIL_CODES = Object.freeze({
  0: "healthy",
  1: "breathy_low_hnr",
  2: "insufficient_voicing",
});

function numOrNull(v) {
  return Number.isFinite(v) ? v : null;
}

export function unpackFrame(view, offset) {
  return {
    timeS: view[offset],
    f0Hz: numOrNull(view[offset + 1]),
    hnrDb: numOrNull(view[offset + 2]),
    voicingStrength: view[offset + 3],
    f1Hz: numOrNull(view[offset + 4]),
    f2Hz: numOrNull(view[offset + 5]),
    f3Hz: numOrNull(view[offset + 6]),
    f4Hz: numOrNull(view[offset + 7]),
    deltaFHz: numOrNull(view[offset + 8]),
    h1H2Db: numOrNull(view[offset + 9]),
    h1H2CorrectedDb: numOrNull(view[offset + 10]),
    h1A3Db: numOrNull(view[offset + 11]),
    rms: view[offset + 12],
  };
}

export function unpackSummary(view) {
  const code = Math.round(view[18]);
  return {
    totalFrameCount: Math.round(view[0]),
    voicedFrameCount: Math.round(view[1]),
    voicedRatio: view[2],
    f0MedianHz: numOrNull(view[3]),
    f0P10Hz: numOrNull(view[4]),
    f0P90Hz: numOrNull(view[5]),
    intonationSpanSt: numOrNull(view[6]),
    hnrMedianDb: numOrNull(view[7]),
    hnrP25Db: numOrNull(view[8]),
    f1MedianHz: numOrNull(view[9]),
    f2MedianHz: numOrNull(view[10]),
    f3MedianHz: numOrNull(view[11]),
    f4MedianHz: numOrNull(view[12]),
    deltaFMedianHz: numOrNull(view[13]),
    h1H2MedianDb: numOrNull(view[14]),
    h1H2CorrectedMedianDb: numOrNull(view[15]),
    h1A3MedianDb: numOrNull(view[16]),
    h1A3CorrectedMedianDb: numOrNull(view[17]),
    guardrail: GUARDRAIL_CODES[code] || "insufficient_voicing",
    f0CenterHz: numOrNull(view[19]),
    f0LowHz: numOrNull(view[20]),
    f0HighHz: numOrNull(view[21]),
    deltaFCenterHz: numOrNull(view[22]),
    deltaFLowHz: numOrNull(view[23]),
    deltaFHighHz: numOrNull(view[24]),
    weightCenterDb: numOrNull(view[25]),
  };
}

/**
 * Instantiate `hibikase_dsp.wasm` from raw bytes (`ArrayBuffer` or `Uint8Array`).
 */
export async function createDspEngine(wasmBytes) {
  const bytes =
    wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const exports = instance.exports;

  const stride = Number(exports.frame_stride());
  const sumLen = Number(exports.summary_len());
  if (stride !== FRAME_STRIDE || sumLen !== SUMMARY_LEN) {
    throw new Error(
      `WASM ABI mismatch: expected (${FRAME_STRIDE}, ${SUMMARY_LEN}), got (${stride}, ${sumLen})`
    );
  }

  /**
   * Run full-utterance Praat-aligned analysis on mono Float32 PCM samples.
   * Immediately frees WASM scratch memory before returning.
   */
  function analyzeUtterance(samplesF32, sampleRate, config = {}) {
    const cfg = { ...DEFAULT_ANALYSIS_CONFIG, ...config };
    const len = samplesF32.length;
    if (len === 0) {
      return {
        summary: {
          totalFrameCount: 0,
          voicedFrameCount: 0,
          voicedRatio: 0,
          f0MedianHz: null,
          f0P10Hz: null,
          f0P90Hz: null,
          intonationSpanSt: null,
          hnrMedianDb: null,
          hnrP25Db: null,
          f1MedianHz: null,
          f2MedianHz: null,
          f3MedianHz: null,
          f4MedianHz: null,
          deltaFMedianHz: null,
          h1H2MedianDb: null,
          h1H2CorrectedMedianDb: null,
          h1A3MedianDb: null,
          h1A3CorrectedMedianDb: null,
          guardrail: "insufficient_voicing",
          f0CenterHz: null,
          f0LowHz: null,
          f0HighHz: null,
          deltaFCenterHz: null,
          deltaFLowHz: null,
          deltaFHighHz: null,
          weightCenterDb: null,
        },
        voicedFrames: [],
      };
    }

    const inPtr = exports.alloc_f32(len);
    if (!inPtr) {
      throw new Error("WASM alloc_f32 failed");
    }

    let resPtr = 0;
    try {
      new Float32Array(exports.memory.buffer, inPtr, len).set(samplesF32);
      resPtr = exports.batch_analyze_f32(
        inPtr,
        len,
        sampleRate,
        cfg.timeStepS,
        cfg.maxFormantHz,
        cfg.pitchFloorHz,
        cfg.pitchCeilingHz,
        cfg.minRms
      );
      if (!resPtr) {
        throw new Error("WASM batch_analyze_f32 returned null");
      }

      const memBuf = exports.memory.buffer;
      const sumPtr = exports.batch_summary_ptr(resPtr);
      const summary = unpackSummary(new Float64Array(memBuf, sumPtr, SUMMARY_LEN));

      const frameCount = Number(exports.batch_frames_len(resPtr));
      const framesPtr = exports.batch_frames_ptr(resPtr);
      const voicedFrames = [];
      if (frameCount > 0 && framesPtr) {
        const flat = new Float64Array(memBuf, framesPtr, frameCount * FRAME_STRIDE);
        for (let i = 0; i < frameCount; i++) {
          voicedFrames.push(unpackFrame(flat, i * FRAME_STRIDE));
        }
      }
      return { summary, voicedFrames };
    } finally {
      if (resPtr) {
        exports.batch_free(resPtr);
      }
      // Zero input PCM in WASM linear memory before freeing
      new Float32Array(exports.memory.buffer, inPtr, len).fill(0);
      exports.free_f32(inPtr, len);
    }
  }

  /**
   * Create a streaming analyzer instance for real-time 128-sample chunks.
   */
  function createStream(sampleRate, config = {}) {
    const cfg = { ...DEFAULT_ANALYSIS_CONFIG, ...config };
    const handle = exports.stream_new(
      sampleRate,
      cfg.timeStepS,
      cfg.maxFormantHz,
      cfg.pitchFloorHz,
      cfg.pitchCeilingHz,
      cfg.minRms
    );
    if (!handle) {
      throw new Error("WASM stream_new failed");
    }

    let chunkPtr = 0;
    let chunkCap = 0;
    let freed = false;

    function ensureCap(len) {
      if (len <= chunkCap) return;
      if (chunkPtr) {
        exports.free_f32(chunkPtr, chunkCap);
      }
      chunkCap = Math.max(len, 512);
      chunkPtr = exports.alloc_f32(chunkCap);
    }

    return {
      push(chunkF32) {
        if (freed || chunkF32.length === 0) return [];
        ensureCap(chunkF32.length);
        new Float32Array(exports.memory.buffer, chunkPtr, chunkF32.length).set(chunkF32);
        const count = Number(
          exports.stream_push_f32(handle, chunkPtr, chunkF32.length)
        );
        if (count === 0) return [];
        const outPtr = exports.stream_out_ptr(handle);
        const flat = new Float64Array(
          exports.memory.buffer,
          outPtr,
          count * FRAME_STRIDE
        );
        const frames = [];
        for (let i = 0; i < count; i++) {
          frames.push(unpackFrame(flat, i * FRAME_STRIDE));
        }
        return frames;
      },
      setMinRms(minRms) {
        if (!freed) exports.stream_set_min_rms(handle, minRms);
      },
      reset() {
        if (!freed) exports.stream_reset(handle);
      },
      free() {
        if (freed) return;
        freed = true;
        if (chunkPtr) {
          exports.free_f32(chunkPtr, chunkCap);
          chunkPtr = 0;
          chunkCap = 0;
        }
        exports.stream_free(handle);
      },
    };
  }

  return {
    analyzeUtterance,
    createStream,
  };
}
