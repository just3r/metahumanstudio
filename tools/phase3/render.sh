set -eu
source env.sh
umask 077
guard
d=reports/phase3
export CUDA_CACHE_PATH="$cache/runtime/cuda" OPTIX_CACHE_PATH="$cache/runtime/optix"
mkdir -p "$CUDA_CACHE_PATH" "$OPTIX_CACHE_PATH"
flock -w 480 "$cache/runtime/gpu.lock" vendor/blender/blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/render_groom.py -- "$d/hair" "$d/refined/head.obj" "$d/skin/face.png" "$@"
