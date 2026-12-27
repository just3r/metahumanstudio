#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
mkdir -p .candidate/p4
g++ -std=c++17 -O3 -Ivendor/OpenRigLogic/include tools/phase4/dcc.cpp .cache/rig-native/libriglogic413_2_9.a -o .candidate/p4/dcc
