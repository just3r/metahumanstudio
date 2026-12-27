#!/bin/bash
set -euo pipefail
umask 077
source "$(dirname "$0")/../env.sh"
guard
port=$1
shift
# Only explicitly bound paths are visible inside the service. No home or session bus.
paths=()
for p in hqhead .hq-venv; do
  if [[ -d "$ROOT/$p" ]]; then paths+=(--ro-bind "$ROOT/$p" "$ROOT/$p"); fi
done
for p in .fa-eval/src .fa-eval/deps; do
  if [[ -d "$ROOT/$p" ]]; then paths+=(--ro-bind "$ROOT/$p" "$ROOT/$p"); fi
done
for p in .venv studio tools sources.lock texture.lock.json unreal vendor/TOPOS vendor/dinov2 vendor/blender-4.5.18-linux-x64 models.tsv models.sha256; do
  paths+=(--ro-bind "$ROOT/$p" "$ROOT/$p")
done
if [[ -d "$ROOT/.texture-venv" ]]; then paths+=(--ro-bind "$ROOT/.texture-venv" "$ROOT/.texture-venv"); fi
if [[ -d "$ROOT/.phase3-venv" ]]; then
  paths+=(--ro-bind "$ROOT/.phase3-venv" "$ROOT/.phase3-venv")
  # Files in the Studio tree are already visible. Expose only individual shared targets.
  for name in face_landmarker.task 2dfan4.onnx bisenet_resnet_34.onnx; do
    link="$weights/phase3/$name"
    [[ -f "$link" ]] || continue
    data=$(realpath -e "$link")
    [[ "$data" == "$weights/"* ]] && continue
    if [[ "$data" != "$library/"* || "${data##*/}" != "$name" || $(findmnt -rn -T "$data" -o TARGET) != /mnt/data ]]; then
      echo "Tarkista jaetun mallin polku: $name" >&2
      exit 1
    fi
    paths+=(--ro-bind "$data" "$data")
  done
  data="$library/shared/comfyui/upscale_models/RealESRGAN_x2.pth"
  if [[ -f "$data" ]]; then paths+=(--ro-bind "$data" "$data"); fi
fi
if [[ -d "$ROOT/.a2f-venv" && -d "$library/audio/metahuman-studio" ]]; then
  paths+=(--ro-bind "$ROOT/.a2f-venv" "$ROOT/.a2f-venv")
  paths+=(--ro-bind "$library/audio/metahuman-studio" "$library/audio/metahuman-studio")
fi
runtime=$ROOT
if [[ ${STUDIO_CANDIDATE:-0} == 1 ]]; then runtime="$ROOT/.candidate"; fi
paths+=(--ro-bind "$runtime/static" "$ROOT/static")
for dev in nvidia0 nvidiactl nvidia-uvm nvidia-uvm-tools; do
  paths+=(--dev-bind "/dev/$dev" "/dev/$dev")
done
exec bwrap --die-with-parent --new-session --unshare-user --disable-userns --uid 7865 --gid 7865 \
  --unshare-pid --unshare-ipc --unshare-uts --hostname mh-studio --cap-drop ALL \
  --ro-bind /usr /usr --tmpfs /usr/local --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin \
  --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/localtime /etc/localtime \
  --ro-bind "$ROOT/tools/passwd" /etc/passwd --ro-bind "$ROOT/tools/group" /etc/group \
  --dev /dev --dev-bind /dev/nvidia-caps /dev/nvidia-caps --ro-bind /sys/module /sys/module --proc /proc --ro-bind /sys/devices /sys/devices --ro-bind /sys/bus/pci /sys/bus/pci \
  --tmpfs /tmp --tmpfs /dev/shm "${paths[@]}" --symlink blender-4.5.18-linux-x64 "$ROOT/vendor/blender" \
  --ro-bind "$weights" "$weights" --symlink "$weights" "$ROOT/models" \
  --bind "$runtime/state" "$ROOT/state" --bind "$cache/runtime" "$cache/runtime" \
  --clearenv --setenv LANG C.UTF-8 --setenv PATH /usr/bin:/bin --setenv HOME "$ROOT/state" \
  --setenv XDG_CACHE_HOME "$ROOT/state/cache" --setenv HF_HOME "$cache/runtime/hf" --setenv TORCH_HOME "$cache/runtime/torch" \
  --setenv HF_HUB_OFFLINE 1 --setenv TRANSFORMERS_OFFLINE 1 --setenv STUDIO_GPU_LOCK "$cache/runtime/gpu.lock" --setenv STUDIO_LAN "${STUDIO_LAN:-}" --setenv STUDIO_PORT "$port" --setenv PYTHONDONTWRITEBYTECODE 1 --setenv PYTHONNOUSERSITE 1 \
  --setenv TORCH_FORCE_WEIGHTS_ONLY_LOAD 1 --setenv OMP_NUM_THREADS 4 --setenv OPENBLAS_NUM_THREADS 2 \
  --chdir "$ROOT" "$@"
