/**
 * hibikase AudioWorkletProcessor — strictly silent, zero-playback acoustic stream analyzer.
 *
 * Instantiates the bare-metal `hibikase_dsp.wasm` directly inside `AudioWorkletGlobalScope`.
 * Never copies microphone samples to `outputs` (outputs remain untouched zeros).
 */

const FRAME_STRIDE = 13;

class HibikaseProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.exports = null;
    this.handle = 0;
    this.chunkPtr = 0;
    this.chunkCap = 0;
    this.capturing = false;
    this.liveEnabled = true;
    this.levelCounter = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "init-wasm") {
        this._initWasm(msg.wasmBytes, msg.config || {});
      } else if (msg.type === "set-capturing") {
        this.capturing = Boolean(msg.capturing);
      } else if (msg.type === "set-live") {
        this.liveEnabled = Boolean(msg.live);
      } else if (msg.type === "set-min-rms") {
        if (this.exports && this.handle && Number.isFinite(msg.minRms)) {
          this.exports.stream_set_min_rms(this.handle, msg.minRms);
        }
      } else if (msg.type === "reset") {
        if (this.exports && this.handle) {
          this.exports.stream_reset(this.handle);
        }
      } else if (msg.type === "update-config") {
        this._recreateStream(msg.config || {});
      } else if (msg.type === "dispose") {
        this._dispose();
      }
    };
  }

  async _initWasm(wasmBytes, config) {
    try {
      const bytes =
        wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
      const { instance } = await WebAssembly.instantiate(bytes, {});
      this.exports = instance.exports;
      this._recreateStream(config);
      this.port.postMessage({ type: "ready", sampleRate });
    } catch (err) {
      this.port.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }

  _recreateStream(config) {
    if (!this.exports) return;
    if (this.handle) {
      this.exports.stream_free(this.handle);
      this.handle = 0;
    }
    const timeStepS = config.timeStepS ?? 0.02;
    const maxFormantHz = config.maxFormantHz ?? 5500.0;
    const pitchFloorHz = config.pitchFloorHz ?? 75.0;
    const pitchCeilingHz = config.pitchCeilingHz ?? 600.0;
    const minRms = config.minRms ?? 0.01;
    this.handle = this.exports.stream_new(
      sampleRate,
      timeStepS,
      maxFormantHz,
      pitchFloorHz,
      pitchCeilingHz,
      minRms
    );
  }

  _ensureChunkCap(len) {
    if (!this.exports || len <= this.chunkCap) return;
    if (this.chunkPtr) {
      this.exports.free_f32(this.chunkPtr, this.chunkCap);
    }
    this.chunkCap = Math.max(len, 512);
    this.chunkPtr = this.exports.alloc_f32(this.chunkCap);
  }

  _dispose() {
    if (this.exports) {
      if (this.handle) {
        this.exports.stream_free(this.handle);
        this.handle = 0;
      }
      if (this.chunkPtr) {
        this.exports.free_f32(this.chunkPtr, this.chunkCap);
        this.chunkPtr = 0;
        this.chunkCap = 0;
      }
    }
  }

  process(inputs, outputs) {
    // Enforce silence on every output channel (physical zero-playback guarantee)
    for (let o = 0; o < outputs.length; o++) {
      for (let ch = 0; ch < outputs[o].length; ch++) {
        outputs[o][ch].fill(0);
      }
    }

    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const mono = input[0];
    if (!mono || mono.length === 0) return true;

    let sumSq = 0;
    for (let i = 0; i < mono.length; i++) {
      sumSq += mono[i] * mono[i];
    }
    const rms = Math.sqrt(sumSq / mono.length);

    // When holding Space / Phrase button, stream raw chunk to main thread for
    // ephemeral in-memory batch analysis (discarded immediately on release).
    if (this.capturing) {
      const copy = new Float32Array(mono.length);
      copy.set(mono);
      this.port.postMessage(
        { type: "capture-chunk", chunk: copy, rms },
        [copy.buffer]
      );
    }

    // Emit lightweight RMS level (~25 Hz) so the noise-gate meter & calibrator always respond
    this.levelCounter += 1;
    if (this.levelCounter >= 12) {
      this.levelCounter = 0;
      this.port.postMessage({ type: "level", rms });
    }

    if (!this.liveEnabled || !this.exports || !this.handle) {
      return true;
    }

    this._ensureChunkCap(mono.length);
    new Float32Array(this.exports.memory.buffer, this.chunkPtr, mono.length).set(mono);
    const count = Number(
      this.exports.stream_push_f32(this.handle, this.chunkPtr, mono.length)
    );
    if (count > 0) {
      const outPtr = this.exports.stream_out_ptr(this.handle);
      const flat = new Float64Array(
        this.exports.memory.buffer,
        outPtr,
        count * FRAME_STRIDE
      );
      const last = (count - 1) * FRAME_STRIDE;
      const numOrNull = (v) => (Number.isFinite(v) ? v : null);
      this.port.postMessage({
        type: "frame",
        rms,
        frame: {
          timeS: flat[last],
          f0Hz: numOrNull(flat[last + 1]),
          hnrDb: numOrNull(flat[last + 2]),
          voicingStrength: flat[last + 3],
          f1Hz: numOrNull(flat[last + 4]),
          f2Hz: numOrNull(flat[last + 5]),
          f3Hz: numOrNull(flat[last + 6]),
          f4Hz: numOrNull(flat[last + 7]),
          deltaFHz: numOrNull(flat[last + 8]),
          h1H2Db: numOrNull(flat[last + 9]),
          h1H2CorrectedDb: numOrNull(flat[last + 10]),
          h1A3Db: numOrNull(flat[last + 11]),
          rms: flat[last + 12],
        },
      });
    }

    return true;
  }
}

registerProcessor("hibikase-processor", HibikaseProcessor);
