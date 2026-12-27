#!/bin/bash
set -euo pipefail
umask 077
source env.sh
guard
d=reports/phase3
mkdir -p "$d"
if [[ ! -f .candidate/state/studio.db ]]; then
 echo 'Tarvitaan projektin erillinen ehdokaskanta. Katso README.md.' >&2
 exit 1
fi
measure(){ .venv/bin/python -m tools.phase3.measure "$@"; }
if ! test -s "$weights/phase3/ict/basis.npz"; then .venv/bin/python -m tools.phase3.ict; fi
measure detect .phase3-venv/bin/python -m tools.phase3.detect
for i in 2 3 4 5; do
  out=".candidate/state/p3-$i"
  if [[ -s "$out/2/done.json" ]] && cmp -s "$d/source$i.png" "$out/input.png"; then continue; fi
  mkdir -p "$out"
  cp "$d/source$i.png" "$out/input.png"
  STUDIO_CANDIDATE=1 measure "infer$i" flock -w 480 "$cache/runtime/gpu.lock" bash tools/sandbox.sh 7876 "$ROOT/.venv/bin/python" -m studio.infer "$ROOT/state/p3-$i" 2
done
measure fit .venv/bin/python -m tools.phase3.fit
measure detail .venv/bin/python -m tools.phase3.detail
measure compare .venv/bin/python -m tools.phase3.compare
if [[ "${1:-}" == fit ]]; then exit 0; fi
measure bake .phase3-venv/bin/python -m tools.phase3.bake
hair=$(python3 -c 'import json;print(int(json.load(open("frontend/features.json"))["hair"]))')
if [[ "$hair" == 1 ]]; then
  measure groom bash tools/phase3/groom.sh
  measure final-render bash tools/phase3/render.sh 128 0 32 90 -45 180
fi
.venv/bin/python -m tools.phase3.stage
