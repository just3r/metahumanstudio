#!/bin/bash
set -euo pipefail
umask 077
source env.sh
guard
ear_dir="$weights/phase3/ear-landmarker"
test "$(realpath -m "$ear_dir")" = "$ear_dir"
mkdir -p "$ear_dir"
test "$(findmnt -rn -T "$ear_dir" -o TARGET)" = /mnt/data
source_url=https://raw.githubusercontent.com/shameem4/Ear_Landmarker/1c3dfdb1a71897c098966a9cf4d808119a7b52b7
ear_file() (
  local dest="$ear_dir/${1##*/}" tmp
  if [[ -f "$dest" ]]; then
    echo "$2  $dest" | sha256sum --check
    return
  fi
  tmp=$(mktemp "$ear_dir/.download-XXXXXX")
  trap 'if [[ -f "$tmp" ]]; then rm -- "$tmp"; fi' EXIT
  curl --proto '=https' --proto-redir '=https' --fail --silent --show-error --location \
    --max-filesize 3000000 --retry 2 -o "$tmp" "$source_url/$1"
  echo "$2  $tmp" | sha256sum --check
  mv -T "$tmp" "$dest"
)
ear_file LICENSE 4828a125254ac92a165634597f2da95a2c578c64a36a738e0d041adf8d7234e6
ear_file NOTICE aba715ef8daca4a3896137ac20eb1cc72f961ef4816ce49ffbf5883c2b1b5dd2
ear_file docs/EarLandmarker_web.onnx d179219a4a3bc7fc3fca962287504999ca3e4fa914b081c749851f53a4bb8a72
if [[ ! -x .phase3-venv/bin/python ]]; then uv venv --python /usr/bin/python3 .phase3-venv; fi
uv pip install --only-binary=:all: --python .phase3-venv/bin/python -r phase3-requirements.lock
uv pip check --python .phase3-venv/bin/python
.phase3-venv/bin/python -c 'from tools.phase3.detect import verify; verify()'
if [[ ! -f "$weights/phase3/ict/expressions.npz" ]]; then .venv/bin/python -m tools.phase3.ict; fi
test "$(findmnt -rn -T "$weights/phase3/ict/basis.npz" -o TARGET)" = /mnt/data
