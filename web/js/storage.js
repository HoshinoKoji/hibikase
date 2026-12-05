/**
 * Pure numeric local persistence for hibikase.
 *
 * Stores ONLY compact acoustic numbers (saved reference anchor clouds,
 * phrase history summaries, and UI preferences). Never stores audio blobs.
 */

const KEYS = {
  anchors: "hibikase.anchors.v1",
  history: "hibikase.history.v1",
  prefs: "hibikase.prefs.v1",
};

const MAX_HISTORY = 200;

function readJson(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw);
  } catch {
    return fallback;
  }
}

function writeJson(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore quota errors gracefully
  }
}

export function loadPrefs() {
  return {
    viewMode: "deltaf",
    maxFormantHz: 5500,
    showGuideBand: true,
    noiseGateDb: -40,
    ...readJson(KEYS.prefs, {}),
  };
}

export function savePrefs(prefs) {
  writeJson(KEYS.prefs, prefs);
}

export function loadAnchors() {
  const arr = readJson(KEYS.anchors, []);
  return Array.isArray(arr) ? arr : [];
}

export function saveAnchors(anchors) {
  writeJson(KEYS.anchors, anchors);
}

export function loadHistory() {
  const arr = readJson(KEYS.history, []);
  return Array.isArray(arr) ? arr : [];
}

export function saveHistory(history) {
  writeJson(KEYS.history, history.slice(-MAX_HISTORY));
}

export function appendHistoryEntry(entry) {
  const list = loadHistory();
  list.push(entry);
  const trimmed = list.slice(-MAX_HISTORY);
  saveHistory(trimmed);
  return trimmed;
}

export function clearHistory() {
  saveHistory([]);
  return [];
}
