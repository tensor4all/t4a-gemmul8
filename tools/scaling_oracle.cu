// Standalone test driver for the unmodified GEMMul8 v3.5.7 fast dispatcher.
// No t4a code is linked. Input is one column-major f64 allocation on stdin.
// stdout contains all 15 packed planes followed by the padded shift vector.
#include "src/oz2/scaling/fast/scaling.hpp"
#include <cstdio>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

int main(int argc, char **argv) {
    using namespace gemmul8;
    if (argc != 5) return 2;
    const bool left = argv[1][0] == 'A';
    const unsigned rows = std::stoul(argv[2]), cols = std::stoul(argv[3]);
    const size_t stride = std::stoul(argv[4]);
    const size_t ld = common::padding(left ? cols : rows);
    const size_t width = common::padding(left ? rows : cols);
    const size_t plane = ld * (left ? width : cols);
    std::vector<double> input(stride * cols);
    std::vector<int8_t> output(plane * 15 + width * sizeof(int16_t));
    if (std::fread(input.data(), sizeof(double), input.size(), stdin) != input.size()) return 3;
    double *a;
    int8_t *out;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMalloc(&a, input.size() * sizeof(double)));
    check(cudaMalloc(&out, output.size()));
    check(cudaMemcpyAsync(a, input.data(), input.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(out, 0xa5, output.size(), stream));
    common::matptr_t<int8_t, false> packed{out};
    scaling::fast::scaling<double, Backend::INT8, 15>(
        stream, CUBLAS_OP_N, left ? CUBLAS_SIDE_LEFT : CUBLAS_SIDE_RIGHT,
        rows, cols, a, stride, packed, ld, plane, reinterpret_cast<int16_t *>(out + plane * 15));
    check(cudaGetLastError());
    check(cudaMemcpyAsync(output.data(), out, output.size(), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaFree(out));
    check(cudaFree(a));
    check(cudaStreamDestroy(stream));
    return std::fwrite(output.data(), 1, output.size(), stdout) == output.size() ? 0 : 4;
}
