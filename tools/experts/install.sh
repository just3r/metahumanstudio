#!/bin/bash
set -euo pipefail
umask 077
source env.sh
guard
target="$weights/multifit"
test "$(realpath -m "$target")" = "$target"
mkdir -p "$target"
test "$(findmnt -rn -T "$target" -o TARGET)" = /mnt/data
url=https://facesyntheticspubwedata.z6.web.core.windows.net/iccv-2025/models/multi-task-model-vitl16_384.onnx
digest=cf993e33ac7d6acac642c59b1512bdf97cd576975e93fe5c9697f3425023b6c1
test ! -L "$target/david.onnx"
if [[ ! -e "$target/david.onnx" ]]; then
    tmp=$(mktemp "$target/david.XXXXXXXX")
    trap 'rm -f -- "$tmp"' EXIT
    curl -fsSL --retry 4 --proto '=https' "$url" -o "$tmp"
    printf '%s  %s\n' "$digest" "$tmp" | sha256sum --check
    mv "$tmp" "$target/david.onnx"
fi
printf '%s  %s\n' "$digest" "$target/david.onnx" | sha256sum --check
for module in mid eyes fusion; do
    bash "$(dirname "$0")/$module/install.sh"
done
