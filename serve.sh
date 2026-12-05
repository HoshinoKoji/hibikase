#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${1:-4173}"
HOST="${2:-127.0.0.1}"

if [ ! -f "$ROOT/web/wasm/hibikase_dsp.wasm" ]; then
  "$ROOT/build.sh"
fi

exec bun -e '
const root = process.argv[1];
const host = process.argv[2];
const port = Number(process.argv[3]);
const mime = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".webmanifest": "application/manifest+json; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
};

const server = Bun.serve({
  hostname: host,
  port,
  async fetch(req) {
    const url = new URL(req.url);
    let rel = decodeURIComponent(url.pathname);
    if (rel === "/") rel = "/index.html";
    if (rel.includes("..")) return new Response("Forbidden", { status: 403 });
    const file = Bun.file(root + "/web" + rel);
    if (!(await file.exists())) return new Response("Not Found", { status: 404 });
    const ext = rel.slice(rel.lastIndexOf("."));
    return new Response(file, {
      headers: {
        "Content-Type": mime[ext] || "application/octet-stream",
        "Cache-Control": "no-cache",
      },
    });
  },
});
console.log(`[hibikase] Static zero-playback UI ready at http://${server.hostname}:${server.port}`);
' "$ROOT" "$HOST" "$PORT"
