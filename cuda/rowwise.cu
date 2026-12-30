// RIKEN R-CCS GEMMul8 v3.5.7, src/oz2/scaling/general/cu_recipe/scaling_rowwise.cu
// Copyright (c) 2025- RIKEN R-CCS (MIT, see LICENSE).
// Keep the rowwise definition in its own translation unit as upstream does.
#include "src/oz2/scaling/general/scaling_rowwise.hpp"

namespace gemmul8::scaling::general {
template void scaling_rowwise<double, Backend::INT8, 15, CUBLAS_FILL_MODE_FULL,
                              CUBLAS_DIAG_NON_UNIT, false, false>(
    cudaStream_t, unsigned, unsigned, const double *, size_t,
    common::matptr_t<int8_t, false>, size_t, size_t, int16_t *);
}
