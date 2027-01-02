// Adapted from RIKEN R-CCS GEMMul8 v3.5.7, src/oz2/scaling/fast/scaling.hpp
// d8d390125964c7f1c60d5f1e0e5d9656e5614852. Copyright (c) 2025- RIKEN R-CCS (MIT, see LICENSE).
#include "src/oz2/scaling/fast/scaling.hpp"

using namespace gemmul8;
using namespace gemmul8::scaling;
using Packed = common::matptr_t<int8_t, false>;
constexpr auto backend = Backend::INT8;
constexpr auto full = CUBLAS_FILL_MODE_FULL;
constexpr auto diag = CUBLAS_DIAG_NON_UNIT;

extern "C" int t4a_shift_a(cudaStream_t stream, unsigned m, unsigned k,
                           const double *a, size_t lda, int8_t *scratch, int16_t *shifts) {
    fast::calc_sft_rowwise_launch<double, backend, 15, full, diag, false>(
        stream, m, k, a, lda, shifts, general::temporary_memory<int8_t, double>(scratch));
    return cudaGetLastError();
}

extern "C" int t4a_pack_a(cudaStream_t stream, unsigned m, unsigned k,
                          const double *a, size_t lda, int8_t *out, size_t ld,
                          size_t plane, int16_t *shifts) {
    general::scaling_rowwise<double, backend, 15, full, diag, false, false>(
        stream, m, k, a, lda, Packed{out}, ld, plane, shifts);
    return cudaGetLastError();
}

extern "C" int t4a_pack_b(cudaStream_t stream, unsigned k, unsigned n,
                          const double *b, size_t ldb, int8_t *out, size_t ld,
                          size_t plane, int16_t *shifts) {
    // The column kernel indexes groups of four INT8 residues.
    fast::scaling_colwise<double, backend, 15, full, diag, false, false>
        <<<n, fast::threads_fast, 0, stream>>>(k, b, ldb, Packed{out}, ld / 4, plane / 4, shifts);
    return cudaGetLastError();
}
