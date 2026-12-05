/**
 * High-DPI 2D Acoustic Target Canvas for hibikase.
 *
 * Supports two switchable coordinate spaces:
 * - "deltaf": X = Formant Dispersion ΔF (820..1460 Hz), Y = log f0 (85..360 Hz)
 * - "formants": X = F2 reversed (3000..700 Hz), Y = F1 reversed (1050..220 Hz)
 *
 * Dot color & halo radius encode Vocal Weight (H1* - H2*).
 */

import { DEFAULT_MEZZO_GUIDE, encodeVocalWeight, quantile } from "./feedback.js";

const DF_RANGE = { min: 820, max: 1460 };
const F0_RANGE = { min: 85, max: 360 };
const F2_RANGE = { min: 700, max: 3000 };
const F1_RANGE = { min: 220, max: 1050 };

const VOWEL_LANDMARKS = [
  { label: "/i/", f1: 310, f2: 2750 },
  { label: "/e/", f1: 520, f2: 2200 },
  { label: "/a/", f1: 820, f2: 1250 },
  { label: "/o/", f1: 520, f2: 960 },
  { label: "/u/", f1: 360, f2: 940 },
];

export class TargetCanvasRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.viewMode = "deltaf";
    this.showGuideBand = true;
    this.anchors = [];
    this.liveWindow = [];
    this.liveTrail = [];
    this.smoothedLive = null;
    this.lastPhrase = null; // { summary, points }
    this.capturing = false;
    this.captureRms = 0;
    this.captureElapsedS = 0;
    this.activeTargetId = null;

    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(canvas);
    this.resize();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const w = Math.max(280, Math.round(rect.width));
    const h = Math.max(240, Math.round(rect.height));
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
    }
    this.width = w;
    this.height = h;
    this.dpr = dpr;
    this.render();
  }

  setViewMode(mode) {
    this.viewMode = mode === "formants" ? "formants" : "deltaf";
    this.render();
  }

  setShowGuideBand(show) {
    this.showGuideBand = Boolean(show);
    this.render();
  }

  setAnchors(anchors, activeTargetId = null) {
    this.anchors = anchors || [];
    this.activeTargetId = activeTargetId;
    this.render();
  }

  setCaptureState(capturing, rms = 0, elapsedS = 0) {
    this.capturing = capturing;
    this.captureRms = rms;
    this.captureElapsedS = elapsedS;
    this.render();
  }

  pushLiveFrame(frame) {
    if (!frame || frame.f0Hz === null || frame.deltaFHz === null) {
      this.liveWindow = [];
      // Gently decay trail when silent, and reset EMA once faded out
      if (this.liveTrail.length > 0) {
        this.liveTrail.shift();
        if (this.liveTrail.length > 0) {
          this.liveTrail.shift();
        }
        if (this.liveTrail.length === 0) {
          this.smoothedLive = null;
        }
        this.render();
      }
      return;
    }

    const rawW = frame.h1H2CorrectedDb ?? frame.h1H2Db;
    this.liveWindow.push({
      df: frame.deltaFHz,
      f0: frame.f0Hz,
      f1: frame.f1Hz,
      f2: frame.f2Hz,
      w: rawW,
      hnr: frame.hnrDb,
    });
    if (this.liveWindow.length > 5) {
      this.liveWindow.shift();
    }

    const medOf = (key) => {
      const vals = this.liveWindow
        .map((p) => p[key])
        .filter((v) => v !== null && Number.isFinite(v))
        .sort((a, b) => a - b);
      if (!vals.length) return null;
      const mid = Math.floor(vals.length / 2);
      return vals.length % 2 === 1 ? vals[mid] : 0.5 * (vals[mid - 1] + vals[mid]);
    };

    const medPt = {
      df: medOf("df"),
      f0: medOf("f0"),
      f1: medOf("f1"),
      f2: medOf("f2"),
      w: medOf("w"),
      hnr: medOf("hnr"),
    };
    if (medPt.df === null || medPt.f0 === null) return;

    const alpha = 0.34;
    if (!this.smoothedLive) {
      this.smoothedLive = { ...medPt };
    } else {
      const s = this.smoothedLive;
      s.df = s.df + alpha * (medPt.df - s.df);
      s.f0 = s.f0 + alpha * (medPt.f0 - s.f0);
      if (medPt.f1 !== null) s.f1 = s.f1 !== null ? s.f1 + alpha * (medPt.f1 - s.f1) : medPt.f1;
      if (medPt.f2 !== null) s.f2 = s.f2 !== null ? s.f2 + alpha * (medPt.f2 - s.f2) : medPt.f2;
      if (medPt.w !== null) s.w = s.w !== null ? s.w + alpha * (medPt.w - s.w) : medPt.w;
      if (medPt.hnr !== null) s.hnr = s.hnr !== null ? s.hnr + alpha * (medPt.hnr - s.hnr) : medPt.hnr;
    }

    this.liveTrail.push({ ...this.smoothedLive });
    if (this.liveTrail.length > 30) {
      this.liveTrail.shift();
    }
    this.render();
  }

  clearLive() {
    this.liveWindow = [];
    this.liveTrail = [];
    this.smoothedLive = null;
    this.render();
  }

  setLastPhrase(phraseData) {
    this.lastPhrase = phraseData;
    this.render();
  }

  _plotBounds() {
    const padL = 54;
    const padR = 20;
    const padT = 22;
    const padB = 40;
    return {
      left: padL,
      right: this.width - padR,
      top: padT,
      bottom: this.height - padB,
      w: this.width - padL - padR,
      h: this.height - padT - padB,
    };
  }

  _mapDeltaF(df, b) {
    const t = (df - DF_RANGE.min) / (DF_RANGE.max - DF_RANGE.min);
    return b.left + Math.max(0, Math.min(1, t)) * b.w;
  }

  _mapF0(f0, b) {
    const lo = Math.log2(F0_RANGE.min);
    const hi = Math.log2(F0_RANGE.max);
    const t = (Math.log2(Math.max(40, f0)) - lo) / (hi - lo);
    return b.bottom - Math.max(0, Math.min(1, t)) * b.h;
  }

  _mapF2(f2, b) {
    // Reversed vowel chart axis: higher F2 (front) on left
    const t = (F2_RANGE.max - f2) / (F2_RANGE.max - F2_RANGE.min);
    return b.left + Math.max(0, Math.min(1, t)) * b.w;
  }

  _mapF1(f1, b) {
    // Reversed vowel chart axis: lower F1 (close) on top
    const t = (f1 - F1_RANGE.min) / (F1_RANGE.max - F1_RANGE.min);
    return b.top + Math.max(0, Math.min(1, t)) * b.h;
  }

  _pointXY(pt, b) {
    if (this.viewMode === "formants") {
      if (pt.f1 === null || pt.f2 === null) return null;
      return { x: this._mapF2(pt.f2, b), y: this._mapF1(pt.f1, b) };
    }
    if (pt.df === null || pt.f0 === null) return null;
    return { x: this._mapDeltaF(pt.df, b), y: this._mapF0(pt.f0, b) };
  }

  render() {
    const ctx = this.ctx;
    if (!ctx || !this.width || !this.height) return;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.clearRect(0, 0, this.width, this.height);

    const b = this._plotBounds();

    // Subtle radial ambient backdrop
    const bgGrad = ctx.createRadialGradient(
      b.left + b.w * 0.65,
      b.top + b.h * 0.35,
      20,
      b.left + b.w * 0.5,
      b.top + b.h * 0.5,
      Math.max(b.w, b.h) * 0.85
    );
    bgGrad.addColorStop(0, "rgba(139, 92, 246, 0.08)");
    bgGrad.addColorStop(0.55, "rgba(56, 189, 248, 0.03)");
    bgGrad.addColorStop(1, "rgba(10, 14, 24, 0.0)");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(b.left, b.top, b.w, b.h);

    this._drawGridAndAxes(ctx, b);
    if (this.showGuideBand) {
      this._drawGuideOverlay(ctx, b);
    }
    this._drawAnchors(ctx, b);
    this._drawPhraseResult(ctx, b);
    this._drawLiveTrail(ctx, b);
    if (this.capturing) {
      this._drawCaptureHalo(ctx, b);
    }

    ctx.restore();
  }

  _drawGridAndAxes(ctx, b) {
    ctx.strokeStyle = "rgba(148, 163, 184, 0.13)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "rgba(165, 180, 207, 0.72)";
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";

    if (this.viewMode === "deltaf") {
      // X grid: ΔF
      const dfTicks = [900, 1000, 1100, 1200, 1300, 1400];
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const df of dfTicks) {
        const x = this._mapDeltaF(df, b);
        ctx.beginPath();
        ctx.moveTo(x, b.top);
        ctx.lineTo(x, b.bottom);
        ctx.stroke();
        ctx.fillText(`${df}`, x, b.bottom + 7);
      }

      // Y grid: f0 (log scale)
      const f0Ticks = [100, 130, 165, 195, 240, 300];
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const f0 of f0Ticks) {
        const y = this._mapF0(f0, b);
        ctx.beginPath();
        ctx.moveTo(b.left, y);
        ctx.lineTo(b.right, y);
        ctx.stroke();
        ctx.fillText(`${f0}`, b.left - 8, y);
      }

      // Axis labels
      ctx.fillStyle = "rgba(196, 209, 235, 0.75)";
      ctx.font = "11.5px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText("共振峰间距 ΔF (Hz)  ·  越靠右声道越明亮 →", b.left + b.w / 2, this.height - 4);

      ctx.save();
      ctx.translate(14, b.top + b.h / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText("基频 f0 (Hz, 半音刻度)", 0, 0);
      ctx.restore();
    } else {
      // F2 reversed X grid
      const f2Ticks = [2800, 2400, 2000, 1600, 1200, 800];
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const f2 of f2Ticks) {
        const x = this._mapF2(f2, b);
        ctx.beginPath();
        ctx.moveTo(x, b.top);
        ctx.lineTo(x, b.bottom);
        ctx.stroke();
        ctx.fillText(`${f2}`, x, b.bottom + 7);
      }

      // F1 reversed Y grid
      const f1Ticks = [300, 450, 600, 750, 900];
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const f1 of f1Ticks) {
        const y = this._mapF1(f1, b);
        ctx.beginPath();
        ctx.moveTo(b.left, y);
        ctx.lineTo(b.right, y);
        ctx.stroke();
        ctx.fillText(`${f1}`, b.left - 8, y);
      }

      ctx.fillStyle = "rgba(196, 209, 235, 0.75)";
      ctx.font = "11.5px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText("← 口腔更靠前 · F2 (Hz) · 靠后 →", b.left + b.w / 2, this.height - 4);

      ctx.save();
      ctx.translate(14, b.top + b.h / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText("F1 (Hz, 越靠上口腔越闭合)", 0, 0);
      ctx.restore();
    }

    // Plot border
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.strokeRect(b.left, b.top, b.w, b.h);
  }

  _drawGuideOverlay(ctx, b) {
    if (this.viewMode === "deltaf") {
      const x1 = this._mapDeltaF(DEFAULT_MEZZO_GUIDE.deltaFMin, b);
      const x2 = this._mapDeltaF(DEFAULT_MEZZO_GUIDE.deltaFMax, b);
      const y1 = this._mapF0(DEFAULT_MEZZO_GUIDE.f0Max, b);
      const y2 = this._mapF0(DEFAULT_MEZZO_GUIDE.f0Min, b);

      ctx.save();
      ctx.fillStyle = "rgba(167, 139, 250, 0.08)";
      ctx.strokeStyle = "rgba(167, 139, 250, 0.34)";
      ctx.setLineDash([5, 5]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.roundRect(x1, y1, x2 - x1, y2 - y1, 10);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "rgba(196, 181, 253, 0.72)";
      ctx.font = "11px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("柔和女中音参考区", x1 + 8, y1 + 6);
      ctx.restore();
    } else {
      ctx.save();
      ctx.font = "12px ui-monospace, SFMono-Regular, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (const lm of VOWEL_LANDMARKS) {
        const x = this._mapF2(lm.f2, b);
        const y = this._mapF1(lm.f1, b);
        ctx.fillStyle = "rgba(167, 139, 250, 0.14)";
        ctx.beginPath();
        ctx.arc(x, y, 16, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "rgba(216, 180, 254, 0.7)";
        ctx.fillText(lm.label, x, y);
      }
      ctx.restore();
    }
  }

  _drawAnchors(ctx, b) {
    for (const anchor of this.anchors) {
      if (!anchor.visible) continue;
      const isTarget = anchor.id === this.activeTargetId;

      ctx.save();
      // Scatter cloud dots
      ctx.fillStyle = anchor.color;
      ctx.globalAlpha = isTarget ? 0.28 : 0.16;
      for (const pt of anchor.points || []) {
        const xy = this._pointXY(pt, b);
        if (!xy) continue;
        ctx.beginPath();
        ctx.arc(xy.x, xy.y, 2.7, 0, Math.PI * 2);
        ctx.fill();
      }

      // Robust quantile core ellipse (P25-P75 in log-f0 / ΔF or F1 / F2 space, immune to outliers)
      const pts = anchor.points || [];
      const ell = anchor.ellipse || {};
      const bandOf = (lowKey, hiKey, field) => {
        if (Number.isFinite(ell[lowKey]) && Number.isFinite(ell[hiKey])) {
          return [ell[lowKey], ell[hiKey]];
        }
        const vals = pts.map((p) => p[field]).filter((v) => v !== null && Number.isFinite(v));
        if (vals.length >= 4) {
          return [quantile(vals, 0.25), quantile(vals, 0.75)];
        }
        return [null, null];
      };

      let cx, cy, rx, ry;
      if (this.viewMode === "deltaf") {
        const [df25, df75] = bandOf("dfP25", "dfP75", "df");
        const [f025, f075] = bandOf("f0P25", "f0P75", "f0");
        if (df25 !== null && df75 !== null && f025 !== null && f075 !== null) {
          const xLo = this._mapDeltaF(df25, b);
          const xHi = this._mapDeltaF(df75, b);
          // Log-f0 quantile span: monotone-equivariant with log2(f0) IQR
          const yHi = this._mapF0(f075, b);
          const yLo = this._mapF0(f025, b);
          cx = 0.5 * (xLo + xHi);
          cy = 0.5 * (yLo + yHi);
          rx = Math.max(12, 0.5 * Math.abs(xHi - xLo) * 1.25);
          ry = Math.max(10, 0.5 * Math.abs(yLo - yHi) * 1.25);
        }
      } else if (this.viewMode === "formants") {
        const [f125, f175] = bandOf("f1P25", "f1P75", "f1");
        const [f225, f275] = bandOf("f2P25", "f2P75", "f2");
        if (f125 !== null && f175 !== null && f225 !== null && f275 !== null) {
          const x1 = this._mapF2(f275, b);
          const x2 = this._mapF2(f225, b);
          const y1 = this._mapF1(f125, b);
          const y2 = this._mapF1(f175, b);
          cx = 0.5 * (x1 + x2);
          cy = 0.5 * (y1 + y2);
          rx = Math.max(14, 0.5 * Math.abs(x2 - x1) * 1.25);
          ry = Math.max(12, 0.5 * Math.abs(y2 - y1) * 1.25);
        }
      }

      if (cx !== undefined) {
        ctx.globalAlpha = isTarget ? 0.14 : 0.08;
        ctx.fillStyle = anchor.color;
        ctx.beginPath();
        ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();

        ctx.globalAlpha = isTarget ? 0.8 : 0.45;
        ctx.strokeStyle = anchor.color;
        ctx.lineWidth = isTarget ? 1.8 : 1.1;
        ctx.setLineDash([4, 4]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Median cross + auto-aligned label (never clips off the right border)
        const medPt = {
          df: ell.dfP50 ?? anchor.summary?.deltaFCenterHz ?? anchor.summary?.deltaFMedianHz ?? ell.dfMean,
          f0: ell.f0P50 ?? anchor.summary?.f0CenterHz ?? anchor.summary?.f0MedianHz ?? ell.f0Mean,
          f1: ell.f1P50 ?? anchor.summary?.f1MedianHz ?? ell.f1Mean,
          f2: ell.f2P50 ?? anchor.summary?.f2MedianHz ?? ell.f2Mean,
        };
        const mxy = this._pointXY(medPt, b);
        if (mxy) {
          ctx.globalAlpha = 0.95;
          ctx.strokeStyle = anchor.color;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(mxy.x - 6, mxy.y);
          ctx.lineTo(mxy.x + 6, mxy.y);
          ctx.moveTo(mxy.x, mxy.y - 6);
          ctx.lineTo(mxy.x, mxy.y + 6);
          ctx.stroke();

          ctx.font = "600 11px system-ui, -apple-system, sans-serif";
          ctx.fillStyle = anchor.color;
          const labelW = ctx.measureText(anchor.name).width;
          const placeLeft = mxy.x + 10 + labelW > b.right - 4;
          ctx.textAlign = placeLeft ? "right" : "left";
          ctx.textBaseline = "bottom";
          ctx.fillText(anchor.name, placeLeft ? mxy.x - 8 : mxy.x + 8, mxy.y - 5);
        }
      }
      ctx.restore();
    }
  }

  _drawPhraseResult(ctx, b) {
    if (!this.lastPhrase || !this.lastPhrase.summary) return;
    const { summary, points } = this.lastPhrase;
    if (summary.guardrail === "insufficient_voicing") return;

    ctx.save();
    // Utterance frame scatter (energy-weighted opacity: vowel nuclei pop, weak tails fade)
    for (const pt of points || []) {
      const xy = this._pointXY(pt, b);
      if (!xy) continue;
      const enc = encodeVocalWeight(pt.w);
      const energyAlpha = pt.e !== undefined ? 0.14 + 0.42 * pt.e : 0.3;
      ctx.fillStyle = enc.color;
      ctx.globalAlpha = energyAlpha;
      ctx.beginPath();
      ctx.arc(xy.x, xy.y, pt.e !== undefined ? 2.2 + 1.4 * pt.e : 2.8, 0, Math.PI * 2);
      ctx.fill();
    }

    const centerDf = summary.deltaFCenterHz ?? summary.deltaFMedianHz;
    const centerF0 = summary.f0CenterHz ?? summary.f0MedianHz;
    const centerW =
      summary.weightCenterDb ?? summary.h1H2CorrectedMedianDb ?? summary.h1H2MedianDb;

    const med = {
      df: centerDf,
      f0: centerF0,
      f1: summary.f1MedianHz,
      f2: summary.f2MedianHz,
    };
    const mxy = this._pointXY(med, b);
    if (mxy) {
      // Optional dashed vector to active anchor target
      const target = this.anchors.find((a) => a.id === this.activeTargetId && a.visible);
      if (target) {
        const txy = this._pointXY(
          {
            df: target.summary?.deltaFCenterHz ?? target.summary?.deltaFMedianHz ?? null,
            f0: target.summary?.f0CenterHz ?? target.summary?.f0MedianHz ?? null,
            f1: target.summary?.f1MedianHz ?? null,
            f2: target.summary?.f2MedianHz ?? null,
          },
          b
        );
        if (txy) {
          ctx.globalAlpha = 0.45;
          ctx.strokeStyle = "#e2e8f0";
          ctx.lineWidth = 1.2;
          ctx.setLineDash([3, 4]);
          ctx.beginPath();
          ctx.moveTo(mxy.x, mxy.y);
          ctx.lineTo(txy.x, txy.y);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }

      // Draw prosodic 1 -> center -> 5 axis in ΔF × f0 view when pitch spans >= 1.8 semitones
      const f0Low = summary.f0LowHz ?? summary.f0P10Hz;
      const f0High = summary.f0HighHz ?? summary.f0P90Hz;
      const spanSt =
        f0Low && f0High && f0Low > 0 ? 12 * Math.log2(f0High / f0Low) : 0;
      const showAxis =
        this.viewMode === "deltaf" &&
        spanSt >= 1.8 &&
        summary.deltaFLowHz !== null &&
        summary.deltaFHighHz !== null;

      if (showAxis) {
        const lowXY = this._pointXY({ df: summary.deltaFLowHz, f0: f0Low }, b);
        const highXY = this._pointXY({ df: summary.deltaFHighHz, f0: f0High }, b);
        if (lowXY && highXY) {
          // Luminous connecting axis (1 -> center -> 5)
          ctx.globalAlpha = 0.85;
          ctx.strokeStyle = "rgba(226, 232, 240, 0.78)";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(lowXY.x, lowXY.y);
          ctx.lineTo(mxy.x, mxy.y);
          ctx.lineTo(highXY.x, highXY.y);
          ctx.stroke();

          // Draw `1` (low) and `5` (high) tone endpoint badges
          const drawBadge = (xy, label) => {
            ctx.globalAlpha = 0.96;
            ctx.fillStyle = "#171e32";
            ctx.strokeStyle = "#cbd5e1";
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(xy.x, xy.y, 9, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = "#f8fafc";
            ctx.font = "700 10.5px ui-monospace, SFMono-Regular, monospace";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(label, xy.x, xy.y + 0.5);
          };

          drawBadge(lowXY, "1");
          drawBadge(highXY, "5");
        }
      }

      // Weighted prosodic center marker
      const enc = encodeVocalWeight(centerW);
      ctx.globalAlpha = 1;
      ctx.shadowColor = enc.color;
      ctx.shadowBlur = 14;
      ctx.fillStyle = enc.color;
      ctx.beginPath();
      ctx.arc(mxy.x, mxy.y, Math.max(6.5, enc.radius), 0, Math.PI * 2);
      ctx.fill();

      ctx.shadowBlur = 0;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = "#f8fafc";
      ctx.font = "600 11.5px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(showAxis ? "语流中轴" : "本句中心", mxy.x + Math.max(6.5, enc.radius) + 7, mxy.y);
    }
    ctx.restore();
  }

  _drawLiveTrail(ctx, b) {
    if (this.liveTrail.length === 0) return;

    ctx.save();
    const len = this.liveTrail.length;
    // Soft trail path
    for (let i = 0; i < len; i++) {
      const pt = this.liveTrail[i];
      const xy = this._pointXY(pt, b);
      if (!xy) continue;
      const frac = (i + 1) / len;
      const enc = encodeVocalWeight(pt.w);
      ctx.globalAlpha = frac * frac * 0.55;
      ctx.fillStyle = enc.color;
      ctx.beginPath();
      ctx.arc(xy.x, xy.y, Math.max(2.2, enc.radius * (0.35 + 0.55 * frac)), 0, Math.PI * 2);
      ctx.fill();
    }

    // Current glowing prism dot
    const cur = this.liveTrail[len - 1];
    const cxy = this._pointXY(cur, b);
    if (cxy) {
      const enc = encodeVocalWeight(cur.w);
      ctx.globalAlpha = 0.28;
      ctx.fillStyle = enc.color;
      ctx.beginPath();
      ctx.arc(cxy.x, cxy.y, enc.radius + 9, 0, Math.PI * 2);
      ctx.fill();

      ctx.globalAlpha = 1;
      ctx.shadowColor = enc.color;
      ctx.shadowBlur = 18;
      ctx.fillStyle = enc.color;
      ctx.beginPath();
      ctx.arc(cxy.x, cxy.y, enc.radius, 0, Math.PI * 2);
      ctx.fill();

      ctx.shadowBlur = 0;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawCaptureHalo(ctx, b) {
    const cx = b.left + b.w / 2;
    const cy = b.top + b.h / 2;
    const pulse = Math.min(1, this.captureRms * 10);
    const radius = 34 + pulse * 36;

    ctx.save();
    ctx.fillStyle = "rgba(15, 23, 42, 0.48)";
    ctx.fillRect(b.left, b.top, b.w, b.h);

    const grad = ctx.createRadialGradient(cx, cy, 4, cx, cy, radius * 1.45);
    grad.addColorStop(0, "rgba(130, 224, 255, 0.45)");
    grad.addColorStop(0.6, "rgba(167, 139, 250, 0.22)");
    grad.addColorStop(1, "rgba(167, 139, 250, 0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, radius * 1.45, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = "rgba(186, 230, 253, 0.85)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = "#f8fafc";
    ctx.font = "600 14px system-ui, -apple-system, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`正在聆听 · ${this.captureElapsedS.toFixed(1)} s`, cx, cy - 6);

    ctx.fillStyle = "rgba(203, 213, 225, 0.82)";
    ctx.font = "12px system-ui, -apple-system, sans-serif";
    ctx.fillText("松手后静默输出频域落点（零回放）", cx, cy + 16);
    ctx.restore();
  }
}
