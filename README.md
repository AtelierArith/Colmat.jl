# Colmat.jl

A Julia BLAS / LAPACK backend that uses Rust's [colmat](https://github.com/tensor4all/colmat-rs).
`using Colmat` registers its forwarding targets with libblastrampoline. Ordinary `Matrix`
and `LinearAlgebra` work as-is; no dedicated matrix types or RustCall are needed.

```julia
using Colmat, LinearAlgebra

A = randn(100, 80)
B = randn(80, 60)
C = A * B
mul!(C, A, B)

BLAS.get_config()           # shows Colmat and the existing fallbacks
BLAS.set_num_threads(2)     # sets both Colmat and the existing backends
```

Building requires Julia 1.13, Git, native linking tools, and a network connection for
the first build. Cargo from `PATH` must use Rust 1.89 or later. See [Installation](docs/src/en/installation.md)
for how the Rust toolchain is selected.

```sh
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.build("Colmat")'
julia --project examples/poc.jl
julia --project -e 'using Pkg; Pkg.test()'
```

The build uses the Rust source recorded in `deps/upstream.toml` and `Cargo.lock`.
It does not automatically update the upstream HEAD during the build. Restart Julia after
rebuilding the shared library.

## Scope

LP64 / ILP64 and Float32 / Float64 / ComplexF32 / ComplexF64 are supported.

| Category | Examples of routines forwarded to Colmat |
|---|---|
| Level 1 | copy, swap, scal, axpy, axpby, dot / dotu / dotc, nrm2, asum, iamax, rot |
| Level 2 | gemv, symv, hemv, ger / geru / gerc, syr, her, trmv, trsv |
| Level 3 | gemm, symm, hemm, syrk, syr2k, herk, her2k, trmm, trsm |

Matrix multiplication borrows Julia's memory and runs the Rust colmat kernels.
Symmetric, Hermitian, and triangular products allocate temporary storage as needed.
Some vector operations and triangular solves are implemented in this package's Rust
compatibility layer.
Many LAPACK drivers work with the caller's buffers. Individual routines can also
allocate temporary storage for workspace, layout conversion, or structured matrices.
The initial thread count inherits `BLAS.get_num_threads()` at load time. Colmat uses
this setting for parallel operations such as large matrix products and factorizations.

The ordinary-array `lu`, `qr`, `svd`, `eigen`, and `cholesky` entry points are connected to colmat-rs.

| LAPACK family | Examples of what Colmat handles |
|---|---|
| getrf / getrs / getri / gesv | LU, solves, inverses |
| potrf / potrs / potri | Cholesky, solves, inverses |
| gesdd / gesvd | SVD, full / thin / overwrite |
| geqrt / geqrf / geqp3 | QR, including column pivoting |
| geev / geevx | General eigenvalues, left/right eigenvectors, balancing |
| ggev / gees / gges | Generalized eigenvalues and ordinary/generalized Schur decompositions |
| syev / heev / syevd / heevd / syevr / heevr | Self-adjoint eigenvalues and A/I/V range selection |

BLAS and LAPACK routines with an existing target keep it if Colmat supplies no entry
for that integer ABI. Loading Colmat requires an existing ILP64 LAPACK provider for
delegated modes. Standard 64-bit Julia supplies this through OpenBLAS.
For `geevx`, `SENSE=N` is native and condition estimation is delegated to the existing backend.
Several SVD and self-adjoint EVD drivers connect to a common native factorization; the
package does not guarantee that each Netlib algorithm runs identically. Range selection
on the native path chooses from the full self-adjoint EVD.

The public API correspondence and restrictions for all 5,146 LBT symbols are recorded in
[the full routine mapping](docs/src/reference/lbt-inventory.md), and ordinary Julia API
execution results in [the measured mapping](docs/src/reference/support-matrix.md).

Switching on load applies to the whole Julia process. If another backend is loaded later,
`Colmat.load_backend()` re-selects Colmat. Switch backends before starting parallel computation.

Version 0.2 redesigned the package completely. The 0.1 APIs such as `FaerMatrix` are not provided.

[English manual](docs/src/en/index.md) / [日本語マニュアル](docs/src/ja/index.md)

[Getting started](docs/src/en/getting-started.md) / [Guide for linear algebra users](docs/src/en/manual/linear-algebra.md) /
[Background: BLAS, LAPACK, ABI, and LBT](docs/src/en/manual/concepts.md) /
[What happens when you load Colmat?](docs/src/en/manual/loading.md) /
[LinearAlgebra API mapping](docs/src/en/reference/julia-api.md) /
[Development](docs/src/en/development.md) / [Troubleshooting](docs/src/en/troubleshooting.md)

How to consult the old version's material is described in [the 0.2 redesign](docs/src/en/migration.md).
