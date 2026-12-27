#!/bin/bash
# Non-destructive comparison of full Studio heads. Run from the project root.
set -euo pipefail
umask 077
source env.sh
guard
if [[ $# != 2 || ! $1 =~ ^[0-9a-f]{32}$ || ! $2 =~ ^(classic|realistic|cinematic)$ ]]; then
    echo 'Käyttö: bash tools/groom_job.sh TYÖN_TUNNISTE classic|realistic|cinematic' >&2
    exit 2
fi
job=state/jobs/$1
obj=$job/0/head.obj
test -s "$job/0/done.json"
texture=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["texture_id"])' "$job/capture.json")
[[ $texture =~ ^[0-9a-f]{32}$ ]]
skin=state/textures/$texture/face.png
test -s "$skin"
d=$(mktemp -d "reports/groom-$1-$2-XXXXXXXX")
echo "$d"
cp "${STUDIO_HAIR_MAP:-$job/hair/locks.png}" "$d/"
node tools/guides.mjs >"$d/curves.jsonl"
blender=(vendor/blender/blender -b --factory-startup --disable-autoexec --python-exit-code 1)
"${blender[@]}" --python tools/groom.py -- "$d" "$obj" "$d/curves.jsonl" "$2"
export CUDA_CACHE_PATH="$cache/runtime/cuda" OPTIX_CACHE_PATH="$cache/runtime/optix"
mkdir -p "$CUDA_CACHE_PATH" "$OPTIX_CACHE_PATH"
export STUDIO_GROOM_COMPARE=1
flock -w 480 "$cache/runtime/gpu.lock" "${blender[@]}" --python tools/render_groom.py -- "$d" "$obj" "$skin" 64 42 0 90
