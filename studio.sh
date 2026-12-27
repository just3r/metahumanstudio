#!/bin/bash
set -euo pipefail
umask 077
STUDIO_INSTALL_HF_HOME=${HF_HOME:-}
source "$(dirname "$0")/env.sh"
unit=metahuman-studio.service
mkdir -p state/{cache/torch/kernels,logs} reports
install_studio(){
  guard
  mkdir -p "$cache/runtime"
  for pair in "$weights:models" "$cache:model-cache"; do
    if [[ ! -L ${pair#*:} ]]; then ln -s "${pair%:*}" "${pair#*:}"; fi
    [[ $(realpath "${pair#*:}") == "${pair%:*}" ]]
  done
  mkdir -p vendor
  while read -r name revision url; do
    if [[ ! -d vendor/$name ]]; then
      git init -q "vendor/$name"
      git -C "vendor/$name" fetch --depth 1 "$url" "$revision"
      git -C "vendor/$name" checkout --detach FETCH_HEAD
    fi
    [[ $(git -C "vendor/$name" rev-parse HEAD) == "$revision" ]] || { echo "Tarkista $name revisio"; exit 1; }
  done < sources.lock
  if [[ ! -f .venv/.installed || requirements.lock -nt .venv/.installed ]]; then
    [[ -x .venv/bin/python ]] || uv venv --python /usr/bin/python3 .venv
    uv pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0
    uv pip install -r requirements.lock
    uv pip check
    touch .venv/.installed
  fi
  bash tools/blender.sh
  if [[ ! -x node_modules/.bin/esbuild || package-lock.json -nt node_modules ]]; then npm ci --no-audit --no-fund; fi
  if [[ ! -f studio/raster.so || studio/raster.cpp -nt studio/raster.so ]]; then g++ -O3 -shared -fPIC studio/raster.cpp -o studio/raster.so; fi
  bash tools/models.sh
  bash tools/build.sh
}
address(){
  local port
  port=$(cat state/port)
  echo "http://127.0.0.1:$port"
  if [[ -s state/lan ]]; then echo "http://$(cat state/lan):$port"; fi
  echo "ssh -N -L $port:127.0.0.1:$port $(id -un)@$(hostname)"
}
case "${1:-start}" in
  trial)
    # A disposable working copy only. Never open production state with a second worker.
    [[ -f state/.trial && "$(cat state/.trial)" = "$ROOT" && ! -L state ]]
    unit=metahuman-studio-trial.service
    if [[ ${2:-start} == stop ]]; then systemctl --user stop "$unit"; exit; fi
    port=7876
    .venv/bin/python -c "import socket; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(('127.0.0.1',$port))"
    echo "$port" >state/port
    systemd-run --user --quiet --collect --unit="$unit" -p Type=exec -p NoNewPrivileges=yes -p UMask=0077 \
      -p KillMode=control-group -p TimeoutStopSec=15 -p "StandardOutput=append:$ROOT/state/logs/studio.log" -p StandardError=inherit \
      /bin/bash "$ROOT/tools/sandbox.sh" "$port" "$ROOT/.venv/bin/python" -m studio.serve
    for i in {1..80}; do
      if curl -sf --max-time 2 "http://127.0.0.1:$port/api/state" >/dev/null; then
        systemctl --user show -p MainPID --value "$unit" >test.pid
        echo "http://127.0.0.1:$port"; exit 0
      fi
      sleep .2
    done
    tail -10 state/logs/studio.log; exit 1 ;;
  install) install_studio; bash tools/texture_install.sh ;;
  texture-models) bash tools/texture_install.sh ;;
  audio-install) STUDIO_INSTALL_HF_HOME="$STUDIO_INSTALL_HF_HOME" bash tools/a2f/install.sh ;;
  phase3-install) bash tools/phase3/install.sh ;;
  models) bash tools/models.sh ;;
  start)
    if systemctl --user is-active --quiet "$unit"; then address; exit 0; fi
    studio_options
    install_studio
    port=$(.venv/bin/python - <<'PY'
import socket
for i in range(7865,7965):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        try: sock.bind(('127.0.0.1',i))
        except OSError: continue
        print(i)
        break
else: raise SystemExit('Ei vapaata porttia')
PY
)
    echo "$port" > state/port
    lan=""
    if [[ $STUDIO_LOCAL_ONLY == 0 && ! -e state/local-only ]]; then
      lan=$(ip -4 -o addr show scope global | awk '$4 ~ /^192[.]168[.]0[.][0-9]+\/24$/ {split($4,a,"/"); print a[1];exit}')
    fi
    printf '%s' "$lan" >state/lan
    systemd-run --user --quiet --collect --setenv="STUDIO_LAN=$lan" --unit="$unit" -p Type=exec -p NoNewPrivileges=yes -p UMask=0077 \
      -p KillMode=control-group -p TimeoutStopSec=15 -p "StandardOutput=append:$ROOT/state/logs/studio.log" -p StandardError=inherit \
      /bin/bash "$ROOT/tools/sandbox.sh" "$port" "$ROOT/.venv/bin/python" -m studio.serve
    for i in {1..80}; do
      if curl -sf --max-time 2 "http://127.0.0.1:$port/api/state" >/dev/null; then address; exit 0; fi
      sleep .2
    done
    tail -30 state/logs/studio.log
    exit 1 ;;
  stop) systemctl --user stop "$unit" ;;
  restart) "$ROOT/studio.sh" stop; "$ROOT/studio.sh" start ;;
  status) address; systemctl --user status "$unit" --no-pager ;;
  test) .venv/bin/python -m pytest -q tests ;;
  diagnose)
    guard; pwd -P; uname -a; cat /etc/os-release; free -h; df -h . /mnt/data
    nvidia-smi; lsblk -do NAME,MODEL; findmnt -M /mnt/data; .venv/bin/python -V
    bash tools/sandbox.sh 7865 /bin/bash -ec 'id; test ! -w studio/app.py && test -w state && test ! -d /home && echo isolated
    vendor/blender/blender -b --version | head -2
    .venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0),(torch.eye(512,device=0)@torch.ones((512,512),device=0)).sum())"'
    command -v UnrealEditor || echo 'Unreal Editor ei löytynyt' ;;
  *) exit 2 ;;
esac
