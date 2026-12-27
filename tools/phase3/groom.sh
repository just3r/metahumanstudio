set -eu
umask 077
source env.sh
guard
d=reports/phase3
mkdir -p "$d/hair"
cp "${STUDIO_HAIR_MAP:-state/jobs/${PHASE3_STRIP_JOB}/hair/locks.png}" "$d/hair/locks.png"
node tools/guides.mjs >"$d/curves.jsonl"
export STUDIO_GROOM_ANGLE
STUDIO_GROOM_ANGLE=$(.venv/bin/python -c 'from tools.phase3.fixture import portrait_fixture; print(portrait_fixture()["yaw"][2])')
vendor/blender/blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/groom.py -- "$d/hair" "$d/refined/head.obj" "$d/curves.jsonl"
