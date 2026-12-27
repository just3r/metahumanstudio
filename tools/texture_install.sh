#!/bin/bash
set -euo pipefail
umask 077
source "$(dirname "$0")/../env.sh"
guard
export UV_HTTP_TIMEOUT=600
envdir="$ROOT/.texture-venv"
if [[ ! -x "$envdir/bin/python" ]]; then uv venv --python /usr/bin/python3 "$envdir"; fi
if [[ ! -e "$envdir/.installed" || texture-requirements.lock -nt "$envdir/.installed" ]]; then
  uv pip install --python "$envdir/bin/python" --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128 torchvision==0.26.0+cu128
  uv pip install --python "$envdir/bin/python" -r texture-requirements.lock
  uv pip check --python "$envdir/bin/python"
  touch "$envdir/.installed"
fi
python3 tools/texture_models.py
realpath models/texture/{Qwen-Image-Edit-2511,TOPOS-Texture}
