#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../vendor"
ver=4.5.18
file=blender-$ver-linux-x64
if [[ ! -x "$file/blender" ]]; then
  base=https://download.blender.org/release/Blender4.5
  cp ../blender.sha256 blender.sha256
  curl -fsSL --retry 3 -C - "$base/$file.tar.xz" -o "$file.tar.xz"
  sha256sum -c blender.sha256
  tar -xf "$file.tar.xz"
fi
ln -sfn "$file" blender
blender/blender -b --version | head
