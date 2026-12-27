#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
install -m 600 tools/a2f/bridge.wav static/bridge.wav
cp node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2 static/inter.woff2
cp node_modules/@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-400-normal.woff2 static/mono.woff2
node_modules/.bin/esbuild frontend/main.js --bundle --format=esm --minify --outfile=static/app.js
bash tools/build_viewer.sh

if [[ ! -e static/reference-views.json ]]; then printf "%s\n" "{}" > static/reference-views.json; fi

if [[ ! -s static/riglogic.wasm || ! -s static/riglogic.mjs ]]; then
  bash tools/phase4/setup.sh
  install -m 600 .candidate/static/{riglogic.wasm,riglogic.mjs,OpenRigLogic-LICENSE.txt} static/
fi
