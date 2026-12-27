#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
mkdir -p .cache vendor
# Development dependencies only. No shell profile changes.
checkout(){
    local project=$1 repo=$2 revision=$3
    if [[ ! -e $project ]]; then
        git init -q "$project"
        git -C "$project" fetch --depth 1 "$repo" "$revision"
        git -C "$project" checkout -q --detach FETCH_HEAD
    fi
    [[ $(git -C "$project" rev-parse HEAD) == "$revision" ]]
}
checkout vendor/OpenRigLogic https://github.com/EpicGames/OpenRigLogic.git d3d329bbd6992ac38adc1c1b24203ceb998f75c0
checkout .cache/emsdk https://github.com/emscripten-core/emsdk.git 99c1928d46a29232be300eb18ebe8b3a8069b414
.cache/emsdk/emsdk install 7.0.5
.cache/emsdk/emsdk activate 7.0.5
bash tools/phase4/build.sh
node tests/riglogic.mjs
cmake -S vendor/OpenRigLogic -B .cache/rig-native -DCMAKE_BUILD_TYPE=Release -DRL_BUILD_TESTS=OFF -DRL_BUILD_BENCHMARKS=OFF -DRL_BUILD_EXAMPLES=OFF -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -include type_traits -include utility -include cstdint"
cmake --build .cache/rig-native --target riglogic4 -j 7
mkdir -p .candidate/p4
g++ -std=c++17 -O2 -Ivendor/OpenRigLogic/include tools/phase4/check.cpp .cache/rig-native/libriglogic413_2_9.a -o .candidate/p4/check
