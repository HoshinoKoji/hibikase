/**
 * Compact high-DPI local history trend chart for single-phrase sessions.
 */

const METRIC_META = {
  deltaF: {
    label: "ΔF (Hz)",
    color: "#38bdf8",
    extract: (e) => e.summary?.deltaFCenterHz ?? e.summary?.deltaFMedianHz ?? null,
    fmt: (v) => `${Math.round(v)}`,
  },
  f0: {
    label: "f0 中轴 (Hz)",
    color: "#a78bfa",
    extract: (e) => e.summary?.f0CenterHz ?? e.summary?.f0MedianHz ?? null,
    fmt: (v) => `${Math.round(v)}`,
  },
  weight: {
    label: "H1*-H2* (dB)",
    color: "#f472b6",
    extract: (e) =>
      e.summary?.weightCenterDb ??
      e.summary?.h1H2CorrectedMedianDb ??
      e.summary?.h1H2MedianDb ??
      null,
    fmt: (v) => `${v.toFixed(1)}`,
  },
  hnr: {
    label: "HNR (dB)",
    color: "#34d399",
    extract: (e) => e.summary?.hnrMedianDb ?? null,
    fmt: (v) => `${v.toFixed(1)}`,
  },
};

export class TrendChartRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.metric = "deltaF";
    this.entries = [];

    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(canvas);
    this.resize();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const w = Math.max(220, Math.round(rect.width));
    const h = Math.max(110, Math.round(rect.height));
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.width = w;
    this.height = h;
    this.dpr = dpr;
    this.render();
  }

  setMetric(metric) {
    if (METRIC_META[metric]) {
      this.metric = metric;
      this.render();
    }
  }

  setEntries(entries) {
    this.entries = entries || [];
    this.render();
  }

  render() {
    const ctx = this.ctx;
    if (!ctx || !this.width || !this.height) return;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.clearRect(0, 0, this.width, this.height);

    const meta = METRIC_META[this.metric];
    const recent = this.entries.slice(-30);
    const vals = recent
      .map((e, idx) => ({ idx, v: meta.extract(e) }))
      .filter((p) => p.v !== null && Number.isFinite(p.v));

    if (vals.length === 0) {
      ctx.fillStyle = "rgba(148, 163, 184, 0.65)";
      ctx.font = "12px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("按住空格完成几句练习后，这里会自动沉淀趋势曲线", this.width / 2, this.height / 2);
      ctx.restore();
      return;
    }

    const padL = 40;
    const padR = 14;
    const padT = 14;
    const padB = 20;
    const w = this.width - padL - padR;
    const h = this.height - padT - padB;

    let minV = Math.min(...vals.map((p) => p.v));
    let maxV = Math.max(...vals.map((p) => p.v));
    const span = Math.max(maxV - minV, this.metric === "deltaF" ? 60 : this.metric === "f0" ? 20 : 4);
    minV -= span * 0.18;
    maxV += span * 0.18;

    const mapX = (i) =>
      vals.length === 1 ? padL + w / 2 : padL + (i / (vals.length - 1)) * w;
    const mapY = (v) => padT + h - ((v - minV) / (maxV - minV)) * h;

    // Gridlines
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "rgba(148, 163, 184, 0.72)";
    ctx.font = "10.5px ui-monospace, SFMono-Regular, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let k = 0; k <= 2; k++) {
      const v = minV + ((maxV - minV) * k) / 2;
      const y = mapY(v);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + w, y);
      ctx.stroke();
      ctx.fillText(meta.fmt(v), padL - 6, y);
    }

    // Area fill
    if (vals.length >= 2) {
      const grad = ctx.createLinearGradient(0, padT, 0, padT + h);
      grad.addColorStop(0, `${meta.color}44`);
      grad.addColorStop(1, `${meta.color}00`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(mapX(0), padT + h);
      vals.forEach((p, i) => ctx.lineTo(mapX(i), mapY(p.v)));
      ctx.lineTo(mapX(vals.length - 1), padT + h);
      ctx.closePath();
      ctx.fill();

      // Polyline
      ctx.strokeStyle = meta.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      vals.forEach((p, i) => {
        if (i === 0) ctx.moveTo(mapX(i), mapY(p.v));
        else ctx.lineTo(mapX(i), mapY(p.v));
      });
      ctx.stroke();
    }

    // Points
    vals.forEach((p, i) => {
      const x = mapX(i);
      const y = mapY(p.v);
      ctx.fillStyle = i === vals.length - 1 ? "#ffffff" : meta.color;
      ctx.beginPath();
      ctx.arc(x, y, i === vals.length - 1 ? 3.8 : 2.6, 0, Math.PI * 2);
      ctx.fill();
    });

    ctx.fillStyle = "rgba(148, 163, 184, 0.7)";
    ctx.font = "10.5px system-ui, -apple-system, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText(`最近 ${vals.length} 句 · ${meta.label}`, padL + w, this.height - 2);

    ctx.restore();
  }
}
