#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
mkdir -p .candidate/p4
g++ -std=c++17 -O2 -Ivendor/OpenRigLogic/include tools/phase4/reference.cpp .cache/rig-native/libriglogic413_2_9.a -o .candidate/p4/reference
.candidate/p4/reference "${1:-models/unreal-reference/Ada.dna}" "state/jobs/${2:-$(cat reports/local/multifit/v19/final-id)}/0/head.obj" "${3:-.candidate/p4/animation.txt}" >"${4:-.candidate/p4/reference.log}"
