/**
 * Acoustic feature post-processing, reference anchor cloud extraction,
 * color encoding, and directional feedback guidance.
 *
 * Pure JS module with zero DOM dependencies so it is unit-testable in Bun.
 */

export const ANCHOR_PALETTE = [
  "#a78bfa", // soft lavender
  "#f472b6", // gentle sakura rose
  "#38bdf8", // clear sky cyan
  "#34d399", // mint prism
  "#fbbf24", // warm glow
];

export const DEFAULT_MEZZO_GUIDE = Object.freeze({
  f0Min: 165,
  f0Max: 195,
  deltaFMin: 1080,
  deltaFMax: 1260,
  weightMin: 2.5,
  hnrMin: 5.5,
});

function meanAndStd(values) {
  if (!values.length) return { mean: null, std: null };
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const variance =
    values.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) /
    Math.max(1, values.length - 1);
  return { mean, std: Math.sqrt(variance) };
}

export function quantile(values, q) {
  const clean = values.filter((v) => v !== null && Number.isFinite(v)).sort((a, b) => a - b);
  if (!clean.length) return null;
  if (clean.length === 1) return clean[0];
  const pos = Math.max(0, Math.min(1, q)) * (clean.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return clean[lo] + (pos - lo) * (clean[hi] - clean[lo]);
}

function robustBand(values) {
  return {
    p25: quantile(values, 0.25),
    p50: quantile(values, 0.5),
    p75: quantile(values, 0.75),
  };
}

/**
 * Evenly subsample an array to at most `maxCount` elements for lightweight storage/rendering.
 */
export function subsample(items, maxCount = 220) {
  if (items.length <= maxCount) return items.slice();
  const out = [];
  const step = (items.length - 1) / (maxCount - 1);
  for (let i = 0; i < maxCount; i++) {
    out.push(items[Math.round(i * step)]);
  }
  return out;
}

/**
 * Build a compact, audio-free reference anchor cloud from WASM batch analysis output.
 */
export function buildAnchorCloud({ id, name, color, analysis }) {
  const { summary, voicedFrames } = analysis;
  const baseValid = voicedFrames.filter(
    (fr) =>
      fr.f0Hz !== null &&
      fr.deltaFHz !== null &&
      fr.f0Hz >= 75 &&
      fr.f0Hz <= 385 &&
      fr.deltaFHz >= 700 &&
      fr.deltaFHz <= 1700
  );
  // Prefer clean vowel nuclei (HNR >= 5 dB & strong periodicity) to exclude breathy /h/ F1 lock-ons
  const cleanNuclei = baseValid.filter(
    (fr) =>
      (fr.hnrDb === null || fr.hnrDb >= 5.0) &&
      (fr.voicingStrength === undefined || fr.voicingStrength >= 0.62)
  );
  const chosen = cleanNuclei.length >= 12 ? cleanNuclei : baseValid;

  const valid = chosen.map((fr) => ({
    df: Math.round(fr.deltaFHz * 10) / 10,
    f0: Math.round(fr.f0Hz * 10) / 10,
    f1: fr.f1Hz !== null ? Math.round(fr.f1Hz) : null,
    f2: fr.f2Hz !== null ? Math.round(fr.f2Hz) : null,
    w:
      fr.h1H2CorrectedDb !== null
        ? Math.round(fr.h1H2CorrectedDb * 10) / 10
        : fr.h1H2Db !== null
          ? Math.round(fr.h1H2Db * 10) / 10
          : null,
    hnr: fr.hnrDb !== null ? Math.round(fr.hnrDb * 10) / 10 : null,
  }));

  const sampled = subsample(valid, 220);
  const dfs = valid.map((p) => p.df);
  const f0s = valid.map((p) => p.f0);
  const f1s = valid.map((p) => p.f1).filter((v) => v !== null);
  const f2s = valid.map((p) => p.f2).filter((v) => v !== null);

  const dfStat = meanAndStd(dfs);
  const f0Stat = meanAndStd(f0s);
  const f1Stat = meanAndStd(f1s);
  const f2Stat = meanAndStd(f2s);

  const dfQ = robustBand(dfs);
  const f0Q = robustBand(f0s);
  const f1Q = robustBand(f1s);
  const f2Q = robustBand(f2s);

  return {
    id,
    name: name.trim() || "参考锚点",
    color,
    visible: true,
    activeTarget: true,
    createdAt: new Date().toISOString(),
    pointCount: valid.length,
    summary,
    ellipse: {
      dfMean: dfStat.mean,
      dfStd: dfStat.std,
      f0Mean: f0Stat.mean,
      f0Std: f0Stat.std,
      f1Mean: f1Stat.mean,
      f1Std: f1Stat.std,
      f2Mean: f2Stat.mean,
      f2Std: f2Stat.std,
      dfP25: dfQ.p25,
      dfP50: dfQ.p50,
      dfP75: dfQ.p75,
      f0P25: f0Q.p25,
      f0P50: f0Q.p50,
      f0P75: f0Q.p75,
      f1P25: f1Q.p25,
      f1P50: f1Q.p50,
      f1P75: f1Q.p75,
      f2P25: f2Q.p25,
      f2P50: f2Q.p50,
      f2P75: f2Q.p75,
    },
    points: sampled,
  };
}

/**
 * Map Vocal Weight (`H1* - H2*` in dB) to a luminous color and relative dot radius.
 * Higher H1*-H2* => steeper spectral rolloff => lighter/softer vocal weight (cool luminous cyan/lavender, smaller radius).
 * Lower H1*-H2* => flatter spectrum => heavier vocal weight (warm amber/coral, larger radius).
 */
export function encodeVocalWeight(h1H2CorrectedDb) {
  if (h1H2CorrectedDb === null || !Number.isFinite(h1H2CorrectedDb)) {
    return {
      color: "rgba(186, 200, 232, 0.85)",
      glow: "rgba(186, 200, 232, 0.35)",
      radius: 7.5,
      norm: 0.5,
      label: "—",
    };
  }
  // Normalize [-4 dB (heavy) .. +12 dB (very light)] -> [0..1]
  const t = Math.max(0, Math.min(1, (h1H2CorrectedDb + 4) / 16));
  // Piecewise RGB interpolation: amber (246,158,92) -> rose-lavender (232,148,206) -> prism sky (130,224,255)
  let r, g, b;
  if (t < 0.5) {
    const u = t * 2;
    r = Math.round(246 + (232 - 246) * u);
    g = Math.round(158 + (148 - 158) * u);
    b = Math.round(92 + (206 - 92) * u);
  } else {
    const u = (t - 0.5) * 2;
    r = Math.round(232 + (130 - 232) * u);
    g = Math.round(148 + (224 - 148) * u);
    b = Math.round(206 + (255 - 206) * u);
  }

  const radius = 10.5 - t * 4.5; // heavy ~10.5px, light ~6px
  const label = t >= 0.62 ? "轻薄柔和" : t >= 0.35 ? "适中平衡" : "偏厚实";
  return {
    color: `rgb(${r}, ${g}, ${b})`,
    glow: `rgba(${r}, ${g}, ${b}, 0.42)`,
    radius,
    norm: t,
    label,
  };
}

/**
 * Generate concise, affirmative directional hints for a completed single-phrase utterance.
 */
export function buildPhraseFeedback(summary, targetAnchor = null) {
  if (!summary || summary.guardrail === "insufficient_voicing") {
    return {
      headline: "有效发声帧偏少",
      guardrailLevel: "muted",
      guardrailText: "按住再多说几个字，自然发声即可。",
      hints: ["保持麦克风距离适中，在按住期间说完一整句再松手。"],
    };
  }

  const hints = [];
  const refDf = targetAnchor?.summary?.deltaFCenterHz ?? targetAnchor?.summary?.deltaFMedianHz ?? 1140;
  const refF0 = targetAnchor?.summary?.f0CenterHz ?? targetAnchor?.summary?.f0MedianHz ?? 178;
  const refWeight =
    targetAnchor?.summary?.weightCenterDb ??
    targetAnchor?.summary?.h1H2CorrectedMedianDb ??
    targetAnchor?.summary?.h1H2MedianDb ??
    4.5;
  const refLabel = targetAnchor ? `「${targetAnchor.name}」` : "柔和女中音参考区";

  const curDf = summary.deltaFCenterHz ?? summary.deltaFMedianHz;
  const curF0 = summary.f0CenterHz ?? summary.f0MedianHz;
  const curW = summary.weightCenterDb ?? summary.h1H2CorrectedMedianDb ?? summary.h1H2MedianDb;

  // 1. Vocal Size (ΔF) + pitch-resonance coupling check
  if (curDf !== null) {
    const diffDf = curDf - refDf;
    if (Math.abs(diffDf) <= 55) {
      hints.push(`共鸣腔中心很稳，已贴近${refLabel}（加权 ΔF ${Math.round(curDf)} Hz）。`);
    } else if (diffDf < -55) {
      hints.push(
        `共鸣腔略偏大（ΔF 低 ${Math.round(-diffDf)} Hz），可试着微笑提一点口腔明亮度，让声音更靠前。`
      );
    } else {
      hints.push(
        `共鸣腔很明亮（ΔF 高 ${Math.round(diffDf)} Hz），注意保留纵向口腔空间，避免过紧发尖。`
      );
    }

    if (
      summary.deltaFHighHz !== null &&
      summary.deltaFLowHz !== null &&
      summary.deltaFHighHz - summary.deltaFLowHz >= 85
    ) {
      hints.push(
        `高音 5 共鸣很亮（${Math.round(summary.deltaFHighHz)} Hz），落到低音 1 时往左回落了约 ${Math.round(
          summary.deltaFHighHz - summary.deltaFLowHz
        )} Hz，降调时试着继续托住口腔靠前感。`
      );
    }
  }

  // 4. HNR Guardrail & throat relaxation reminder (three-tier: clear >= 10, soft airy 5.5..10, whisper-low < 5.5)
  const hnrVal = summary.hnrMedianDb;
  const isWhisperLow = hnrVal !== null && Number.isFinite(hnrVal) && hnrVal < 5.5;
  const isSoftAiry = hnrVal !== null && Number.isFinite(hnrVal) && hnrVal >= 5.5 && hnrVal < 10.0;

  // 2. Vocal Weight (H1* - H2*)
  if (curW !== null) {
    const diffW = curW - refWeight;
    if (diffW < -2.5) {
      hints.push(
        `声重略偏厚（H1*-H2* ${curW.toFixed(1)} dB），可放轻音量、让声带边缘更轻薄地振动。`
      );
    } else if (diffW > 4.5 && isWhisperLow) {
      hints.push("声重很轻，同时配合清晰声带轻闭合把气流稳住。");
    } else {
      hints.push(`声重轻盈自然（H1*-H2* ${curW.toFixed(1)} dB），听感柔和顺滑。`);
    }
  }

  // 3. Pitch & Five-Level Tone Range (1 -> center -> 5)
  if (curF0 !== null) {
    const diffF0 = curF0 - refF0;
    const f0Low = summary.f0LowHz ?? summary.f0P10Hz;
    const f0High = summary.f0HighHz ?? summary.f0P90Hz;
    const span =
      f0Low && f0High && f0Low > 0 ? 12 * Math.log2(f0High / f0Low) : summary.intonationSpanSt;
    const rangeText =
      f0Low && f0High && Number.isFinite(span) && span >= 1.8
        ? `五度 1→5 约 ${Math.round(f0Low)}–${Math.round(f0High)} Hz（${span.toFixed(1)} 半音）`
        : Number.isFinite(span)
          ? `起伏约 ${span.toFixed(1)} 半音`
          : "";
    if (Math.abs(diffF0) <= 18) {
      hints.push(
        `语流中轴落在舒适区（${Math.round(curF0)} Hz）${rangeText ? "，" + rangeText : ""}。`
      );
    } else if (diffF0 < -18) {
      hints.push(
        `语流中轴较${refLabel}偏低约 ${Math.round(-diffF0)} Hz（当前 ${Math.round(curF0)} Hz），可先稳住共鸣再轻轻托起音高${rangeText ? "；" + rangeText : ""}。`
      );
    } else {
      hints.push(
        `语流中轴偏高（${Math.round(curF0)} Hz），如果喉部发紧可以放心降回 165–190 Hz，靠共鸣与轻声重同样很柔和${rangeText ? "；" + rangeText : ""}。`
      );
    }
  }

  let guardrailLevel = "healthy";
  let guardrailText = `HNR ${hnrVal?.toFixed(1) ?? "—"} dB · 声带闭合清晰，保持颈部与喉咙放松。`;
  if (isWhisperLow) {
    guardrailLevel = "warn";
    guardrailText = `HNR 偏低（${hnrVal.toFixed(1)} dB）：接近纯气声/耳语，可轻柔收一点声带闭合，同时保持喉咙放松。`;
  } else if (isSoftAiry) {
    guardrailText = `HNR ${hnrVal.toFixed(1)} dB · 柔和微气声质感，只要喉咙轻松不累就很自然。`;
  }

  const headline =
    guardrailLevel === "warn"
      ? "气声偏重接近耳语，轻柔收一点闭合更稳"
      : curDf !== null && Math.abs(curDf - refDf) <= 65
        ? "语流中心很贴近目标，继续保持松弛感"
        : "已记录本句语流轴线，可按方向微调";

  return {
    headline,
    guardrailLevel,
    guardrailText,
    hints,
  };
}
