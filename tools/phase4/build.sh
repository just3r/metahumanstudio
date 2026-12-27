#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source .cache/emsdk/emsdk_env.sh
set -u
base="$PWD/.cache/riglogic"
mkdir -p "$base"
emcmake cmake -S vendor/OpenRigLogic -B "$base" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -Wno-error -include type_traits -include utility -include cstdint" -DRL_BUILD_TESTS=OFF -DRL_BUILD_BENCHMARKS=OFF -DRL_BUILD_EXAMPLES=OFF -DRL_DISABLE_RUNTIME_FEATURE_DETECTION=ON
cmake --build "$base" -j 9 --target riglogic4
dest="${1:-.candidate/static}"
mkdir -p "$dest"
em++ -std=c++17 -O3 -DNDEBUG -Ivendor/OpenRigLogic/include tools/phase4/bridge.cpp "$base"/libriglogic413_2_9.a \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createRigLogic -sENVIRONMENT=web,node -sFILESYSTEM=0 \
  -sEXPORTED_FUNCTIONS=_malloc,_free -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,UTF8ToString \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=33554432 -sDYNAMIC_EXECUTION=0 -o "$dest/riglogic.mjs"
cp vendor/OpenRigLogic/LICENSE "$dest/OpenRigLogic-LICENSE.txt"
