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

## Port order

1. Preserve the upstream INT8 scaling, residue conversion and reconstruction rules. Check intermediate outputs against pinned reference data before enabling a GPU path.
2. Integrate real GEMM with caller-owned GPU streams, handles and scratch, then complex GEMM and transpose variants. Keep vendor GEMM separately callable. Any parallel CPU computation uses the caller's threadteam execution budget.
3. Compare error against higher precision references and upstream on cancellation, scaling and real application inputs. Report GPU, backend, modes, conversion costs and full-call timings. Validate FP8 independently before extending coverage to other BLAS operations.

## Provenance

The MIT license and RIKEN R-CCS notice are retained in LICENSE. The port follows the pinned upstream [common definitions and tables](https://github.com/RIKEN-RCCS/GEMMul8/tree/d8d390125964c7f1c60d5f1e0e5d9656e5614852/src/oz2/common) and the [workspace](https://github.com/RIKEN-RCCS/GEMMul8/blob/d8d390125964c7f1c60d5f1e0e5d9656e5614852/src/oz2/core/worksize.hpp) and [product storage](https://github.com/RIKEN-RCCS/GEMMul8/blob/d8d390125964c7f1c60d5f1e0e5d9656e5614852/src/oz2/core/product_workspace.hpp) routines.
