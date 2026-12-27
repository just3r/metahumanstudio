#!/bin/bash
set -euo pipefail
umask 077
STUDIO_INSTALL_HF_HOME=${STUDIO_INSTALL_HF_HOME-${HF_HOME:-}}
source "$(dirname "$0")/../../env.sh"
guard
[[ -x .venv/bin/python && -x .texture-venv/bin/python ]] || { echo 'Aja ensin ./studio.sh install.' >&2; exit 1; }
[[ -x .a2f-venv/bin/python ]] || uv venv --python /usr/bin/python3 .a2f-venv
uv pip install --python .a2f-venv/bin/python --require-hashes -r tools/a2f/requirements.lock
uv pip check --python .a2f-venv/bin/python
.venv/bin/python -B tools/a2f/download.py
# The HF client resolves the operator's own login. Only model downloads are
# redirected to ADATA. No login is needed in the offline service.
if [[ -n ${STUDIO_INSTALL_HF_HOME:-} ]]; then export HF_HOME="$STUDIO_INSTALL_HF_HOME"; else unset HF_HOME; fi
.texture-venv/bin/python -B tools/a2f/emotion.py
