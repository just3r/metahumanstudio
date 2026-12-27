#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
guard || exit 1
test -s models.sha256 || { echo "Puuttuva models.sha256" >&2; exit 1; }
exec 8>"$cache/download.lock"
flock 8
check(){
  [[ -f "$1" && ! -L "$1" && $(stat -c %s "$1") -eq $size && "$(head -c2 "$1")" == PK ]] || return 1
  if [[ -f models.sha256 ]]; then
    [[ $(sha256sum "$1"|cut -d' ' -f1) == "$(awk -v n="$name" '$2==n{print $1}' models.sha256)" ]] || return 1
  fi
}
while read -r name size url license; do
  target="$weights/$name"
  if check "$target"; then echo "$name OK"; continue; fi
  temp="$cache/$name.part"
  [[ ! -L "$temp" ]] || exit 1
  if [[ -f "$temp" && ( $(stat -c %s "$temp") -ge $size || "$(head -c2 "$temp")" != PK ) ]]; then rm "$temp"; fi
  guard || exit 1
  echo "Ladataan $name"
  curl -fsSL --retry 4 -C - --max-filesize "$size" -o "$temp" "$url" || {
    code=$?
    [[ "$code" == 33 ]] || exit "$code"
    curl -fsSL --retry 3 --max-filesize "$size" -o "$temp" "$url"
  }
  check "$temp" || { echo "Virheellinen tiedosto $name"; exit 1; }
  mv "$temp" "$target"
  realpath "$target"
  findmnt -rn -T "$target" -o SOURCE,TARGET
done < models.tsv
