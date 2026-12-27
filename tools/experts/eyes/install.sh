#!/bin/bash
# Called from the project root. Installs only model assets and their notices.
set -euo pipefail
umask 077
source env.sh
guard
target="$weights/multifit/eyes"
test "$(realpath -m "$target")" = "$target"
mkdir -p "$target"
test "$(findmnt -rn -T "$target" -o TARGET)" = /mnt/data
check() {
    test -f "$1" && test ! -L "$1" && echo "$2  $1" | sha256sum --check
}
fetch() (
    local path="$target/$1" tmp
    if [[ -e "$path" ]]; then
        check "$path" "$2"
        return
    fi
    tmp=$(mktemp "$target/.fetch-XXXXXX")
    trap 'if [[ -f "$tmp" ]]; then rm -- "$tmp"; fi' EXIT
    curl -fsSL --proto '=https' --proto-redir '=https' --retry 2 --max-time 700 --max-filesize "$3" "$4" -o "$tmp"
    check "$tmp" "$2"
    mv -T "$tmp" "$path"
)
source3d='https://raw.githubusercontent.com/eververas/3DGazeNet/24e606a0a5da9dcdbc99a53d365afbf6e18ca7a7'
fetch LICENSE-3DGazeNet cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30 20000 "$source3d/LICENSE"
fetch NOTICE-3DGazeNet 37d846d2747863cfab3e716ebcd0fe3a52d74934154115ff979beacad48dc018 5000 "$source3d/NOTICE"
fetch LICENSE-Periorbital ff0b52093023b0fdb08c2a2744993ae753f4eb09ce25a4d0c71ab3fd1177434d 5000 \
    'https://raw.githubusercontent.com/monkeygobah/periorbital_package/8c0ed2758fff19b83846ea879a4df205658f406e/LICENSE'
fetch combine.pth 126a7070cc327e55f6bae5e10448eebdfb0180964babe5897c9566255741b21b 199010750 \
    'https://huggingface.co/grnahass/periorbital_segmentation/resolve/e4bc5232e3eebbb2742881a65d788ec28e3ea002/combine.pth'
gaze_sha=b1252992b15ceacb07218c24f4d1f5cc2b09c4064f77f68ec50e60dfb2c7643f
if [[ ! -e "$target/gaze.pth" ]]; then
    fetch data.zip edb8a2d089f3712792ee11810bf16eedb926a0c38511d9037896beefc06cb1e8 614443505 \
        'https://drive.usercontent.google.com/download?id=1mYvKRJGS8LY5IU3I8Qfvm-xINQyby1z5&export=download&confirm=t'
    tmp=$(mktemp "$target/.gaze-XXXXXX")
    trap 'if [[ -f "$tmp" ]]; then rm -- "$tmp"; fi' EXIT
    unzip -p "$target/data.zip" 'data/3dgazenet/models/singleview/vertex/ALL/test_0/checkpoint.pth' > "$tmp"
    check "$tmp" "$gaze_sha"
    mv -T "$tmp" "$target/gaze.pth"
fi
check "$target/gaze.pth" "$gaze_sha"
