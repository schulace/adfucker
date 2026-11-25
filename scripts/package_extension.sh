#!/usr/bin/env bash
# Builds the Chrome extension: the wasm engine into extension/pkg/ (scripts/build_web.sh), which makes
# extension/ itself the unpacked extension (chrome://extensions > Load unpacked), then the packed zip
# of the files the extension needs (no tests, docs or build inputs):
#   target/dist/brandmask-extension-<version>.zip (one brandmask-extension/ folder, with INSTALL.txt)
# Checks first that the model files config.json names are there (extension/models/).
#   scripts/package_extension.sh            build + zip
#   NO_BUILD=1 scripts/package_extension.sh zip the current extension/pkg
set -euo pipefail
cd "$(dirname "$0")/.."
E=extension
for f in models/config.json models/segmenter.safetensors models/segmenter.json models/classifier/student_arch.json \
    models/classifier/student.safetensors models/classifier/head.json models/classifier/head.safetensors; do
    [[ -f $E/$f ]] || { echo "missing $E/$f (copy the model exports into extension/models/, see extension/README.md)" >&2; exit 1; }
done
[[ ${NO_BUILD:-0} == 1 ]] || bash scripts/build_web.sh
version=$(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' $E/manifest.json | head -n 1)
mkdir -p target/dist
zip=target/dist/brandmask-extension-$version.zip
rm -f "$zip"
FILES=(manifest.json background.js content.js popup.html popup.js options.html options.js INSTALL.txt PRIVACY.md src/overlay.js
    icons/16.png icons/48.png icons/128.png pkg/brandmask_web.js pkg/brandmask_web_bg.wasm
    models/config.json models/segmenter.safetensors models/segmenter.json models/classifier/student_arch.json
    models/classifier/student.safetensors models/classifier/head.json models/classifier/head.safetensors)
for f in "${FILES[@]}"; do
    [[ -f $E/$f ]] || { echo "missing $E/$f" >&2; exit 1; }
done
# Python's zipfile (no zip binary in Git Bash), deflated. Everything under one brandmask-extension/
# folder (unzips cleanly on macOS / Windows / Linux; that folder is what Load unpacked takes).
(cd $E && python -c '
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for f in sys.argv[2:]:
        z.write(f, "brandmask-extension/" + f)
' "../$zip" "${FILES[@]}")
ls -l "$zip"
echo "unpacked: $E/   packed: $zip"
