#!/bin/bash
# Run from any path. Use the actual port chosen by the local service.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source ./env.sh
studio_options
./studio.sh start
port=$(cat state/port)
[[ "$port" =~ ^[0-9]{4}$ ]]
url="http://127.0.0.1:$port"
curl --noproxy '*' -fsS --max-time 10 "$url/api/state" >/dev/null
if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" && "${STUDIO_NO_OPEN:-0}" != 1 ]]; then
  xdg-open "$url" >/dev/null 2>&1 || printf 'Avaa selaimessa %s\n' "$url"
else
  printf 'Avaa selaimessa %s\n' "$url"
fi
