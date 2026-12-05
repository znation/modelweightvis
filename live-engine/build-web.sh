#!/bin/sh
# Build the browser engine: live-engine as WebAssembly plus its wasm-bindgen
# JavaScript glue, into web/pkg (committed, so modelweightvis can bundle it
# without a wasm toolchain). Needs rustup's wasm32-unknown-unknown target and
# wasm-bindgen-cli at the version in Cargo.lock.
set -eu
cd "$(dirname "$0")"
RUSTUP="${RUSTUP:-$HOME/.cargo/bin/rustup}"
# rustup's cargo and rustc (the pinned toolchain has the wasm target), not a
# system one that may come first on PATH.
export RUSTC="$("$RUSTUP" which rustc)"
CARGO="$("$RUSTUP" which cargo)"
# getrandom (pulled in by tokenizers) needs its browser backend chosen.
export RUSTFLAGS='--cfg getrandom_backend="wasm_js"'
"$CARGO" build --target wasm32-unknown-unknown --release --lib --target-dir ../target/wasm
rm -rf web/pkg
wasm-bindgen --target web --no-typescript --out-dir web/pkg \
  ../target/wasm/wasm32-unknown-unknown/release/live_engine.wasm
# Record which sources this build came from; a test fails once they change.
env -u RUSTFLAGS -u RUSTC LIVE_ENGINE_WRITE_STAMP=1 \
  cargo test --quiet --lib web_pkg_is_current >/dev/null
ls -l web/pkg
