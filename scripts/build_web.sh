#!/usr/bin/env bash
# Builds the browser segmenter (crates/web: brandmask-segment + brandmask-gpu for wasm32 on
# WebGPU) into extension/pkg/ (wasm-bindgen --target web), for the extension and its test page.
#
#   scripts/build_web.sh            # profile wasm-release (LTO, no debug info)
#   NAMES=1 scripts/build_web.sh   # keep the name section (18 MB; readable wasm stack traces)
#
# Needs: rustup target add wasm32-unknown-unknown; the wasm-bindgen CLI at the exact version of
# the wasm-bindgen crate in Cargo.lock (the script prints the install command if it differs).
# wasm-opt (binaryen) is used when installed.
set -euo pipefail
cd "$(dirname "$0")/.."

PROFILE=${PROFILE:-wasm-release}
TARGET=wasm32-unknown-unknown
OUT=extension/pkg

want=$(awk '/^name = "wasm-bindgen"$/ { getline; gsub(/"/, "", $3); print $3; exit }' Cargo.lock)
have=$(wasm-bindgen --version 2>/dev/null | awk '{ print $2 }' || true)
if [[ "$have" != "$want" ]]; then
  echo "wasm-bindgen CLI ${have:-missing}, Cargo.lock has $want: cargo install wasm-bindgen-cli --version $want --locked" >&2
  exit 1
fi

cargo build -p brandmask-web --target "$TARGET" --profile "$PROFILE"
wasm="target/$TARGET/$PROFILE/brandmask_web.wasm"
rm -rf "$OUT"
names=(--remove-name-section)
[[ "${NAMES:-0}" == 1 ]] && names=()
wasm-bindgen --target web --no-typescript ${names[@]+"${names[@]}"} --out-dir "$OUT" "$wasm"
if command -v wasm-opt >/dev/null; then
  wasm-opt -O2 --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals \
    "$OUT/brandmask_web_bg.wasm" -o "$OUT/brandmask_web_bg.wasm"
fi
ls -l "$wasm" "$OUT"/
