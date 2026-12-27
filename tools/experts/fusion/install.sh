#!/usr/bin/env bash
# Run in the workspace with env.sh, or pass its absolute path as argument 1.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
# shellcheck source=/dev/null
source "${1:-$PWD/env.sh}"
: "${weights:?Missing weights path in project env.sh}"
guard
target="$weights/multifit/fusion"
[[ "$(realpath -m "$target")" == "$target" ]]
mkdir -p "$target"
[[ "$(findmnt -rn -T "$target" -o TARGET)" == /mnt/data ]]
cd "$target"

part=''
trap 'if [[ -n $part ]]; then rm -f -- "$part"; fi' EXIT
while IFS=$'\t' read -r name digest url; do
  [[ "$name" =~ ^[a-z0-9_]+\.[a-z0-9]+$ && "$digest" =~ ^[0-9a-f]{64}$ ]]
  [[ ! -L "$name" ]]
  if [[ ! -e "$name" ]]; then
    guard
    [[ "$(realpath -e "$target")" == "$target" && "$(findmnt -rn -T "$target" -o TARGET)" == /mnt/data ]]
    part=$(mktemp "./.$name.XXXXXXXX")
    curl -q --proto '=https' --proto-redir '=https' --fail --location --silent --show-error \
      --retry 3 --connect-timeout 20 --output "$part" "$url"
    printf '%s  %s\n' "$digest" "$part" | sha256sum --check --status -
    mv -n -- "$part" "$name"
    [[ ! -e "$part" ]]
    part=''
  fi
  [[ "$(realpath -e "$name")" == "$target/$name" && "$(findmnt -rn -T "$name" -o TARGET)" == /mnt/data ]]
  printf '%s  %s\n' "$digest" "$name" | sha256sum --check -
done < "$here/models.tsv"
