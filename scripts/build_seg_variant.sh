#!/usr/bin/env bash
# Builds brandmask with another stage-1 segmenter compiled in (the segmenter is embedded from
# crates/segment/model/segmenter.onnx at build time), saves that binary as OUT_EXE next to DXC,
# then restores the shipped model (git checkout -- crates/segment/model/) and rebuilds
# target/release/brandmask.exe from the repo as it is. The shipped model is restored on any exit.
# Usage: scripts/build_seg_variant.sh SEGMENTER_ONNX OUT_EXE
#   e.g. scripts/build_seg_variant.sh data/models/seg_closed_hr/segmenter.onnx data/bin/brandmask-e2e.exe
# Window brandmask:build-seg-variant, log logs/build-seg-variant.log. Not GPU work (no lock).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_job.sh
source scripts/_windows.sh
in_job_window build-seg-variant "$@"
onnx=$1; exe=$2
model=crates/segment/model/segmenter.onnx
if [[ -n $(git status --porcelain -- crates/segment/model) ]]; then
    log "crates/segment/model has local changes; refusing to overwrite them"
    exit 1
fi
restore() {
    git checkout -- crates/segment/model/
    rm -f "$BM_ROOT/logs/build-seg-variant.running"
}
trap restore EXIT
win_init
log "variant: $onnx compiled in"
cp "$onnx" "$model"
win_build
mkdir -p "$(dirname "$exe")"
cp target/release/brandmask.exe "$exe"
for dll in dxcompiler.dll dxil.dll; do
    [[ -f "$(dirname "$exe")/$dll" ]] || cp "target/release/$dll" "$(dirname "$exe")/"
done
log "variant binary: $exe ($(sha256sum "$exe" | cut -c1-12))"
git checkout -- crates/segment/model/
log "shipped segmenter restored; rebuilding target/release/brandmask.exe"
win_build
log "shipped binary: target/release/brandmask.exe ($(sha256sum target/release/brandmask.exe | cut -c1-12))"
log "done"
