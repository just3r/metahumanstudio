ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT"
# Parse the two public switches as data. Never execute a local dotenv file.
studio_options(){
  local line
  if [[ -f "$ROOT/.env" ]]; then
    while IFS= read -r line || [[ -n "$line" ]]; do
      line=${line%$'\r'}
      case "$line" in
        ''|'#'*) ;;
        STUDIO_LOCAL_ONLY=[01]) : "${STUDIO_LOCAL_ONLY:=${line#*=}}" ;;
        STUDIO_NO_OPEN=[01]) : "${STUDIO_NO_OPEN:=${line#*=}}" ;;
        *) echo "Tarkista .env ja .env.example." >&2; return 1 ;;
      esac
    done < "$ROOT/.env"
  fi
  : "${STUDIO_LOCAL_ONLY:=1}" "${STUDIO_NO_OPEN:=0}"
  [[ $STUDIO_LOCAL_ONLY == [01] && $STUDIO_NO_OPEN == [01] ]]
}
export UV_CACHE_DIR="$ROOT/.cache/uv" npm_config_cache="$ROOT/.cache/npm" PYTHONDONTWRITEBYTECODE=1
export ATTN_BACKEND=sdpa OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
library=/mnt/data/ai-models
weights=$library/images/metahuman-studio
cache=$library/shared/cache/metahuman-studio
guard(){
  local disk
  disk=$(findmnt -rn -M /mnt/data -o SOURCE) && lsblk -s -no MODEL "$disk" | grep -qi ADATA || { echo "ADATA ei ole liitetty. Lataus keskeytetty." >&2; return 1; }
  for path in "$weights" "$cache"; do
    [[ "$(realpath -m "$path")" == "$path" ]] && [[ "$(findmnt -rn -T "$(dirname "$path")" -o TARGET)" == /mnt/data ]] || return 1
    mkdir -p "$path"
    [[ "$(findmnt -rn -T "$path" -o TARGET)" == /mnt/data ]] || return 1
  done
}
export HF_HOME="$cache/hf" HF_HUB_CACHE="$cache/hf/hub" HF_XET_CACHE="$cache/hf/xet" TORCH_HOME="$cache/torch" XDG_CACHE_HOME="$ROOT/.cache"
