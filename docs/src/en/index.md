# Colmat.jl

Colmat is a Julia BLAS / LAPACK backend that uses Rust's colmat.
`using Colmat` registers its forwarding targets with libblastrampoline (LBT), and
computation then runs through ordinary Julia arrays and the `LinearAlgebra` API.

```jldoctest
julia> using Colmat, LinearAlgebra

julia> A = [4.0 1; 1 3]; B = [2.0 0; 0 2];

julia> A * B == [8.0 2; 2 6]
true

julia> C = similar(A); mul!(C, A, B); C == A * B
true
```

## Reading guide

- [Installation](installation.md) and [Getting started](getting-started.md)
- [What happens when you load Colmat?](manual/loading.md) and [Thread settings](manual/threading.md)
- [Development](development.md) and [How Colmat registers with LBT](developer/loading.md)
- [BLAS coverage](reference/coverage.md), [Public API](reference/api.md), and [Verification evidence](reference/evidence.md)
- [Troubleshooting](troubleshooting.md) and [The 0.2 redesign](migration.md)

## Supported computations

Float32 / Float64 / ComplexF32 / ComplexF64 and LP64 / ILP64 are supported.
GEMM, GEMV, and Level 3 operations built on matrix products use the Rust colmat kernels;
some vector operations and triangular solves run in this package's Rust compatibility layer.

Colmat supplies LAPACK routines for LU, SVD, QR, Cholesky, eigenvalue, and Schur
factorizations, including generalized eigenvalue and generalized Schur routines.
Coverage depends on the routine and its options. See [Backends and fallbacks](manual/backend.md)
for how uncovered routines and specialized options are handled.
