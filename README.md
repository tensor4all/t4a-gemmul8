# t4a-gemmul8

An independent Tensor4all port of [RIKEN R-CCS GEMMul8 v3.5.7](https://github.com/RIKEN-RCCS/GEMMul8/tree/d8d390125964c7f1c60d5f1e0e5d9656e5614852) to Rust. GEMMul8 uses the Ozaki Scheme II to emulate higher-precision matrix products on low-precision matrix engines.

## Implemented

The first port covers **workspace planning** for unblocked real and complex FP64 GEMM on the INT8 path. It computes byte counts for A, B and the complete workspace, including scaling metadata, alignment slack, BLAS scratch and grouped product storage. The planner runs without a GPU and allocates no memory. It rejects invalid modulus counts and arithmetic overflow. It does not execute GEMM or guarantee FP64 accuracy.

```rust
use t4a_gemmul8::{Domain, Plan};
let plan = Plan {
    domain: Domain::Real, num_moduli: 15, fast: true,
    reuse_a: false, reuse_b: false,
};
let bytes = plan.workspace(1024, 513, 256).unwrap();
assert!(bytes.total > bytes.a + bytes.b);
```

## Verification

Run `cargo test --locked` for the checked-in fixtures and error cases. For all 2,432 comparisons, use a 64-bit host with Python 3 and a C++17 compiler.

```sh
upstream=$(mktemp -d)
git clone --quiet --depth 1 --branch v3.5.7 https://github.com/RIKEN-RCCS/GEMMul8.git "$upstream"
test "$(git -C "$upstream" rev-parse HEAD)" = d8d390125964c7f1c60d5f1e0e5d9656e5614852 || exit 1
python3 tools/reference.py "$upstream" > "$upstream/expected.txt"
GEMMUL8_REFERENCE="$upstream/expected.txt" cargo test --locked -- --include-ignored
```

The reference harness extracts the upstream C++ padding, INT8 modulus tables, grouping and workspace routines. It substitutes host types for GPU headers, uses the INT8 identity for the plane count and leaves FP8 branches uninstantiated. It exercises 8 shapes × 19 modulus counts × 8 mode combinations × 2 domains. The committed sample takes every 79th row starting at row 1, plus the last row.

## CUDA fast scaling (private)

The optional `cuda` feature builds the real, column-major NN input transforms for
15 INT8 moduli, fast mode and no reuse. Rust checks both operands before
submission. It submits A row shifts, A packing and fused B column scaling to
one caller-owned stream. A uses its packed storage for partial sums when
`k >= 1024`. The private wrapper requires separate input and scratch allocations
for each operand. Keep them alive until stream completion, including after a
launch failure. The public API still only plans workspace.

Use Linux, an A100 (SM80), a C++20 host compiler, CUDA 12.9 or newer with
cuBLAS headers, and the clean upstream checkout from Verification. CUDA 12.6
lacks cuBLASLt declarations used by the upstream common headers. The build
reads headers directly from that checkout and does not link libgemmul8.

```sh
export GEMMUL8_ROOT="$upstream"
export CUDA_HOME=/usr/local/cuda-12.9  # adjust to the toolkit root
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo build --locked --features cuda
sh tools/build-oracle.sh
cargo test --locked --features cuda --lib upstream_scaling -- --ignored --nocapture
```

Run the last command inside a GPU allocation. The standalone oracle calls
the unmodified upstream fast dispatcher and uses upstream's rowwise
instantiations. The test compares all 15 planes and the padded shift vectors
byte for byte, checks guard bytes with a deliberately misaligned scratch base,
and uses a nonblocking stream. Seven cases cover square and rectangular inputs,
zero rows and columns, padded leading dimensions, and the 255/256/257 and
1023/1024/1025 boundaries. On an A100 80GB PCIe with driver 580.178.04 and
CUDA 12.9.1, all seven matched and Compute Sanitizer memcheck reported zero
errors for the Rust test process.

## CUDA/ROCm backend boundary

This PR is CUDA-only, but the device boundary is deliberately kept narrow so a
future ROCm build does not fork the scaling pipeline. Rust is the single owner
of shape and stride validation, workspace sizing and layout, allocation
contracts, and the submission order: shift A, pack A, then fused column scaling
of B. The same Rust checks and the same scratch/guard layout must be used by
both backends.

The device backend should contain only the thin C ABI wrappers around the pinned
GEMMul8 kernels and the genuinely device-specific build details:

- nvcc versus hipcc compiler flags and target architecture;
- CUDA versus HIP stream/error/runtime linkage;
- device-specific intrinsics or compatibility shims.

The upstream kernel sources and the wrapper logic should remain one shared
implementation compiled by either compiler. In particular, the pinned
src/oz2/common/self_hipify.hpp compatibility mappings are the starting point
for sharing stream and error APIs; they should be preferred over copying the
scaling or validation pipeline into a second backend. This PR keeps the existing
CUDA compilation path and does not claim a working HIP build yet.

The CPU-side test cases, expected packed layouts, shift-vector checks, guard
checks, and boundary shapes should likewise remain shared. Each backend may
invoke its corresponding upstream dispatcher, but must validate the same
inputs and compare the same outputs. A working HIP build can therefore land as
a follow-up by adding only the compiler/runtime backend plumbing and its
dispatcher invocation, without duplicating the Rust validation or test
definitions.

## Port order

1. Preserve the upstream INT8 scaling, residue conversion and reconstruction rules. Check intermediate outputs against pinned reference data before enabling a GPU path.
2. Integrate real GEMM with caller-owned GPU streams, handles and scratch, then complex GEMM and transpose variants. Keep vendor GEMM separately callable. Any parallel CPU computation uses the caller's threadteam execution budget.
3. Compare error against higher precision references and upstream on cancellation, scaling and real application inputs. Report GPU, backend, modes, conversion costs and full-call timings. Validate FP8 independently before extending coverage to other BLAS operations.

## Provenance

The MIT license and RIKEN R-CCS notice are retained in LICENSE. The port follows the pinned upstream [common definitions and tables](https://github.com/RIKEN-RCCS/GEMMul8/tree/d8d390125964c7f1c60d5f1e0e5d9656e5614852/src/oz2/common) and the [workspace](https://github.com/RIKEN-RCCS/GEMMul8/blob/d8d390125964c7f1c60d5f1e0e5d9656e5614852/src/oz2/core/worksize.hpp) and [product storage](https://github.com/RIKEN-RCCS/GEMMul8/blob/d8d390125964c7f1c60d5f1e0e5d9656e5614852/src/oz2/core/product_workspace.hpp) routines.
