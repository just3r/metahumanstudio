#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export JOB="${JOB:-$(cat reports/local/multifit/v19/final-id)}"
export STUDIO_URL="${STUDIO_URL:-http://127.0.0.1:7865}"
export OUT="${OUT:-reports/phase4/chromium/}"
if [[ -n ${FIREFOX:-} ]]; then
  PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/browsers" xvfb-run -a node tests/motion.mjs
else
  node tests/motion.mjs
fi
.candidate/p4/check "${OUT}face.dna"
