#!/bin/sh
set -eu
: "${GEMMUL8_ROOT:?set to a clean checkout of GEMMul8 v3.5.7}"
: "${CUDA_HOME:?set to CUDA 12.9 or newer}"
test "$(git -C "$GEMMUL8_ROOT" rev-parse HEAD)" = d8d390125964c7f1c60d5f1e0e5d9656e5614852
test -z "$(git -C "$GEMMUL8_ROOT" status --porcelain -- include src)"
mkdir -p target
"$CUDA_HOME/bin/nvcc" -std=c++20 -O3 -arch=sm_80 -I"$GEMMUL8_ROOT" \
    -DGEMMUL8_INST_TYPE=double -DGEMMUL8_INST_BACKEND=INT8 \
    -DGEMMUL8_INST_FILLMODE=CUBLAS_FILL_MODE_FULL -DGEMMUL8_INST_DIAG=CUBLAS_DIAG_NON_UNIT \
    -DGEMMUL8_INST_CONJ=false tools/scaling_oracle.cu \
    "$GEMMUL8_ROOT/src/oz2/scaling/general/cu_recipe/scaling_rowwise.cu" \
    -o target/scaling-oracle
