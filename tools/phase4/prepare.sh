#!/bin/bash
# Local Unreal authoring only. The DCC source and derived DNA never enter the web root.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
source env.sh
guard
if [[ $# != 3 || ! $1 =~ ^[0-9a-f]{32}$ ]]; then
    echo "Usage: bash tools/phase4/prepare.sh JOB STUDIO-UE.zip PRIVATE-MH4.dna" >&2
    exit 2
fi
job=$1
input=$2
src=$3
test -s "$src"
test -s "state/jobs/$job/0/head.obj"
test -s "state/jobs/$job/parts.npz"
test -s ".cache/rig-native/libriglogic413_2_9.a"
mkdir -p .candidate/p4 reports/phase4/dcc
out=$(mktemp -d "reports/phase4/dcc/$job.XXXXXX")
.venv/bin/python -B - "$input" "$job" <<'PY'
import json,sys,zipfile
from pathlib import Path
from studio.geometry import sha
with zipfile.ZipFile(sys.argv[1]) as z:
    doc=json.loads(z.read('manifest.json'))
    curve=json.loads(z.read('motion.json'))
    if doc['job']!=sys.argv[2] or doc['job']!=curve['job'] or curve['fps']!=30:
        raise ValueError('Työtunniste tai kuvataajuus ei vastaa pakettia.')
    if doc['sha256']['head.obj']!=sha(Path('state/jobs')/doc['job']/'0/head.obj'):
        raise ValueError('Paketin geometria ei vastaa paikallista työtä.')
PY
.venv/bin/python -B -m tools.phase4.curves "$input" "$out/animation.txt"
bash tools/phase4/reference.sh "$src" "$job" "$out/animation.txt" "$out/template.log"
bash tools/phase4/dcc-build.sh
OPENBLAS_NUM_THREADS=2 .venv/bin/python -B -m tools.phase4.dcc "state/jobs/$job" "$src" "$out" "$out/animation.txt" >"$out/evaluation.log"
bash tools/phase4/reference.sh "$out/Studio.dna" "$job" "$out/animation.txt" "$out/verify.log"
tail -2 "$out/verify.log"
echo "$out"
