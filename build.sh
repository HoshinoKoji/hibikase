#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if ! command -v cargo >/dev/null 2>&1; then
  if [ -x "$HOME/.cache/hibikase-rust/cargo/bin/cargo" ]; then
    export RUSTUP_HOME="$HOME/.cache/hibikase-rust/rustup"
    export CARGO_HOME="$HOME/.cache/hibikase-rust/cargo"
  else
    if [ -z "${RUSTUP_HOME:-}" ] || [ ! -d "${RUSTUP_HOME}" ]; then
      export RUSTUP_HOME="$HOME/.rustup"
    fi
    export CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}"
  fi
fi
if [ -n "${CARGO_HOME:-}" ]; then
  export PATH="$CARGO_HOME/bin:$PATH"
fi

cd "$ROOT"

echo "[build] Compiling hibikase-dsp-wasm (wasm32-unknown-unknown --release)..."
cargo build --release -p hibikase-dsp-wasm --target wasm32-unknown-unknown

mkdir -p "$ROOT/web/wasm"
cp "$ROOT/target/wasm32-unknown-unknown/release/hibikase_dsp_wasm.wasm" \
   "$ROOT/web/wasm/hibikase_dsp.wasm"

WASM_SIZE=$(wc -c < "$ROOT/web/wasm/hibikase_dsp.wasm")
echo "[build] Output: web/wasm/hibikase_dsp.wasm (${WASM_SIZE} bytes)"
