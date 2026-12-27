#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
guard
target="$weights/hqhead"
mkdir -p "$target"
[[ $(realpath "$target") == "$target" && $(findmnt -rn -T "$target" -o TARGET) == /mnt/data ]]
cd "$target"
while read -r hash file; do
  [[ "$file" =~ ^[a-zA-Z0-9._+-]+$ && ! -L "$file" && ! -L "$file.part" ]]
  if [[ ! -f "$file" ]]; then
    curl -fsSL --retry 3 -C - "https://huggingface.co/BarryGao/HQ-Head/resolve/29efb5f96568f5468128ec49ac4e205bc123ffbd/$file" -o "$file.part"
    echo "$hash  $file.part" | sha256sum -c -
    mv "$file.part" "$file"
  fi
  echo "$hash  $file" |sha256sum -c -
  realpath "$file"
done < "$ROOT/tools/hqhead.sha256"
