#!/bin/bash
# Run from the project root. Only downloads pinned weights and upstream licences.
set -euo pipefail
umask 077
source env.sh
guard
target="$weights/multifit/mid"
test "$(realpath -m "$target")" = "$target"
mkdir -p "$target"
test "$(findmnt -rn -T "$target" -o TARGET)" = /mnt/data

verify_file() {
    test -f "$1" && test ! -L "$1" && printf '%s  %s\n' "$2" "$1" | sha256sum --check
}

install_asset() (
    local path="$target/$1" hash="$2" maxbytes="$3" source="$4" tmp
    if [[ -e "$path" || -L "$path" ]]; then
        verify_file "$path" "$hash"
        return
    fi
    tmp=$(mktemp "$target/.install-XXXXXXXX")
    trap 'if [[ -f "$tmp" ]]; then rm -- "$tmp"; fi' EXIT
    if [[ "$source" == https://* ]]; then
        curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 --max-time 700 \
            --max-filesize "$maxbytes" "$source" -o "$tmp"
    else
        # The archive has already been checked. Extract only the specified member to stdout.
        tar -xOf "$target/opendelight.tar" -- "$source" > "$tmp"
    fi
    verify_file "$tmp" "$hash"
    mv -T "$tmp" "$path"
)

install_asset LICENSE-LivePortrait 75fcad03ad21369e9eeb369b97b73fc0bba7f7f3243d0a661f968bd1478207bb 5000 \
    'https://raw.githubusercontent.com/KwaiVGI/LivePortrait/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/LICENSE'
install_asset LICENSE-FaceParsing e7c9cd0336b753b08d922ec1ab0f4dc85bb1af0333d037a41c060a5f82eb5e34 5000 \
    'https://raw.githubusercontent.com/yakhyo/face-parsing/1d65ad3ed5df47e2b5ae1b5cc2ffe9cabe6a4855/LICENSE'
install_asset LICENSE-OpenDelight 3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986 40000 \
    'https://raw.githubusercontent.com/yxuhan/OpenDelight/431ad736371dcfbf2ce29cfa84b04512df4ea107/LICENSE'
install_asset landmark.onnx 31d22a5041326c31f19b78886939a634a5aedcaa5ab8b9b951a1167595d147db 114666491 \
    'https://huggingface.co/KwaiVGI/LivePortrait/resolve/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/landmark.onnx'
install_asset segformer_b2.onnx 4df095146219eea64b344ac0fe1820dcaf8cc80a544d2b0e74ba09d3bd31af44 111040184 \
    'https://github.com/yakhyo/face-parsing/releases/download/weights/segformer_b2.onnx'
if [[ -e "$target/opendelight.tar" || ! -f "$target/base_delight_network.pth" || ! -f "$target/unet_enhancer.pth" ]]; then
    install_asset opendelight.tar a0f0690e0ad27cdd65f73b5f14abeac4dc536577178cb9ac97217094a8bc50bb 478177280 \
        'https://drive.usercontent.google.com/download?id=1bCIKOGNlKcGgObg5AeErUHkRTMuv0HHZ&export=download&confirm=t'
fi
install_asset base_delight_network.pth 68becd19611a9d989df1199f6c02ad3914aae718f16f4e6df2140548ea9a8437 422380674 \
    'opendelight/base_delight_network.pth'
install_asset unet_enhancer.pth 199770ed7c1335bdf00c02640d5ff0857d19c5ea719731101e51cc8a0e0ccf31 55785982 \
    'opendelight/unet_enhancer.pth'
