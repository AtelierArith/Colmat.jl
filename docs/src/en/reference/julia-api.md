# LinearAlgebra API mapping

This page lists which BLAS / LAPACK routine a `LinearAlgebra` call uses and which library
serves that routine after `using Colmat`. The task-oriented explanation is in the
[guide for linear algebra users](../manual/linear-algebra.md).

## How to read the tables

- **Scope.** The mapping describes Julia 1.13 with its bundled LAPACK 3.12 interface, for
  `Matrix` / `Vector` arguments (and strided views) with element types `Float32`,
  `Float64`, `ComplexF32`, or `ComplexF64`. Other array or element types use Julia's
  generic code or are converted first, depending on the function, and do not appear here.
- **Routine.** Family names are given without the type prefix. `sy` / `he` and `or` / `un`
  denote the real and complex variants. A call can use further auxiliary routines that
  are not listed.
- **Provider.** "Colmat" means that the symbol is registered by Colmat for both integer
  interfaces. "Previous" means that Colmat does not register it and the call goes to the
  library that served it before, OpenBLAS in a standard installation. "Julia" means that
  no BLAS / LAPACK routine is called.
- **Notes.** Routines marked † are registered by Colmat and delegate particular options to
  the previous backend; the calls listed here use the native options unless stated. See
  [Backends and fallbacks](../manual/backend.md).

The provider columns can be reproduced with `BLAS.lbt_find_backing_library`; the doctest at
the end of this page checks the symbols named here. The separately measured results for a
core set of calls are in the
[measured Julia API mapping](../../reference/support-matrix.md).

## Matrix and vector products

| Julia call | Routine | Provider |
|---|---|---|
| `A * B`, `mul!(C, A, B)`, `mul!(C, A, B, α, β)`, with `A'` / `transpose(A)` operands | `gemm` | Colmat |
| `A * A'`, `A' * A`, `A * transpose(A)` | `syrk`, `herk` | Colmat |
| `Symmetric(A) * B`, `B * Hermitian(A)` | `symm`; `hemm` for complex Hermitian | Colmat |
| `A * x`, `A' * x`, `mul!(y, A, x)` | `gemv` | Colmat |
| `Symmetric(A) * x`, `Hermitian(A) * x` | `symv`; `hemv` for complex Hermitian | Colmat |
| `UpperTriangular(A) * x`, `LowerTriangular(A) * B`, `lmul!`, `rmul!` with triangular factors | `trmv`, `trmm` | Colmat |
| 2×2 and 3×3 products | — | Julia |
| `dot(x, y)` | `dot` (real), `dotc` (complex) | Colmat |
| `BLAS.dotu(x, y)` | `dotu` | Colmat |
| `norm(x)` with at least 32 elements | `nrm2` | Colmat |
| `norm(x, 1)` for a real vector with at least 32 elements | `asum` | Colmat |
| `norm(x)` / `norm(x, 1)` for shorter vectors, `norm(x, 1)` for complex vectors | — | Julia |
| `BLAS.axpy!`, `BLAS.axpby!`, `BLAS.scal!`, `BLAS.blascopy!`, `BLAS.iamax`, `BLAS.rot!` | `axpy`, `axpby`, `scal`, `copy`, `iamax`, `rot` | Colmat |
| `BLAS.ger!`, `BLAS.syr!`, `BLAS.her!` | `ger` / `gerc`, `syr`, `her` | Colmat |
| `BLAS.gbmv!`, `BLAS.sbmv!`, `BLAS.hbmv!`, `BLAS.spmv!`, `BLAS.hpmv!` | band and packed products | Colmat |

## Triangular solves and inverses

| Julia call | Routine | Provider |
|---|---|---|
| `UpperTriangular(A) \ x`, `LowerTriangular(A) \ B`, `ldiv!` with a triangular matrix | `trtrs` | Colmat |
| `B / UpperTriangular(A)`, `rdiv!` with a triangular matrix | `trsm` | Colmat |
| `inv(UpperTriangular(A))` | `trtrs` (solve against the identity) | Colmat |
| `LinearAlgebra.inv!(UpperTriangular(A))` | `trtri` | Colmat |
| `BLAS.trsv!`, `BLAS.trsm!` | `trsv`, `trsm` | Colmat |
| `cond(UpperTriangular(A), 1)`, `cond(UpperTriangular(A), Inf)` | `trcon` | Previous |

## General linear systems

| Julia call | Routine | Provider |
|---|---|---|
| `lu(A)`, `lu!(A)` | `getrf` | Colmat |
| `lu(A) \ b`, `ldiv!(lu(A), b)`, transposed and adjoint solves | `getrs` | Colmat |
| `A \ b` for square general `A` | `getrf`, `getrs` | Colmat |
| `inv(A)` | `getrf`, `getri` | Colmat |
| `det(A)`, `logdet(A)`, `logabsdet(A)` | `getrf` | Colmat |
| `cond(A, 1)`, `cond(A, Inf)` | `getrf`, `getri` through `inv` | Colmat |
| `LAPACK.gesv!` | `gesv` | Colmat |
| `LAPACK.gecon!` | `gecon` | Previous |
| `LAPACK.gesvx!` | `gesvx` | Previous |
| Direct calls of `gerfs` (Julia has no wrapper) | `gerfs` | Previous |
| `lu(Tridiagonal(...))`, `Tridiagonal(...) \ b` | — | Julia |
| `LAPACK.gtsv!`, `LAPACK.gttrf!`, `LAPACK.gttrs!` | `gtsv`, `gttrf`, `gttrs` | Colmat |
| `LAPACK.gbtrf!`, `LAPACK.gbtrs!` | `gbtrf`, `gbtrs` | Colmat |

## Symmetric and Hermitian systems

| Julia call | Routine | Provider |
|---|---|---|
| `cholesky(A)`, `cholesky(Hermitian(A))`, `cholesky!` | `potrf` | Colmat |
| `cholesky(A) \ b` | `potrs` | Colmat |
| `inv(cholesky(A))` | `potri` | Colmat |
| `cholesky(A, RowMaximum())` | `pstrf` | Colmat |
| `isposdef(A)` | `potrf`, after a check that `A` is Hermitian | Colmat |
| `bunchkaufman(Symmetric(A))` for real `A`, `bunchkaufman(Hermitian(A))` | `sytrf` (real), `hetrf` | Colmat |
| `bunchkaufman(A, true)` (rook pivoting) for the same types | `sytrf_rook` (real), `hetrf_rook` | Colmat |
| `Symmetric(A) \ b` for real `A`, `Hermitian(A) \ b` | `sytrf` / `hetrf`, `sytrs` / `hetrs` | Colmat |
| `inv(bunchkaufman(...))` for the same types | `sytri` / `hetri` | Colmat |
| `bunchkaufman(Symmetric(A))`, `Symmetric(A) \ b` for complex symmetric `A` | `csytrf`, `zsytrf`, `csytrs`, `zsytrs` | Previous |
| `LAPACK.pttrf!`, `LAPACK.pttrs!`, `LAPACK.ptsv!` | `pttrf`, `pttrs`, `ptsv` | Colmat |
| Direct calls of `pocon`, `sycon`, `hecon` (Julia has no wrappers) | `pocon`, `sycon`, `hecon` | Previous |

## Orthogonal factorizations and least squares

| Julia call | Routine | Provider |
|---|---|---|
| `qr(A)`, `qr!(A)` | `geqrt` | Colmat |
| `Q * B`, `Q' * B`, `Matrix(Q)` for `Q = qr(A).Q` | `gemqrt` | Colmat |
| `qr(A, ColumnNorm())` | `geqp3` | Colmat |
| `Q * B`, `Q' * B` for the pivoted factorization | `ormqr`, `unmqr` | Colmat |
| `lq(A)` and products with its `Q` | `gelqf`, `ormlq` / `unmlq` | Colmat |
| `A \ b` for non-square `A`, `qr(A, ColumnNorm()) \ b` | `geqp3`, `ormqr` / `unmqr`, `trtrs`; rank estimate with `laic1`; when the estimated rank is below the number of columns also `tzrzf`, `ormrz` / `unmrz` | Colmat, except `laic1` (Previous) |
| `qr(A) \ b` for square or tall `A` | `geqrt`, `gemqrt`, triangular solve | Colmat |
| `LAPACK.geqrf!`, `LAPACK.orgqr!`, `LAPACK.ormqr!`, `LAPACK.gerqf!`, `LAPACK.geqlf!` | same names | Colmat |
| `LAPACK.gels!`, `LAPACK.gelsd!`, `LAPACK.gelsy!` | `gels`, `gelsd`, `gelsy` | Colmat |
| `LAPACK.gglse!` | `gglse` | Colmat |

## Singular values

| Julia call | Routine | Provider |
|---|---|---|
| `svd(A)`, `svd(A; full=true)`, `svd!(A)` | `gesdd` | Colmat |
| `svdvals(A)`, `svdvals!(A)` | `gesdd` (values only) | Colmat |
| `svd(A; alg=LinearAlgebra.QRIteration())` | `gesvd` | Colmat |
| `opnorm(A)` and `cond(A)` for a matrix with more than one row and column, `rank(A)`, `pinv(A)`, `nullspace(A)` | `gesdd` through `svdvals` / `svd` | Colmat |
| `svd(Bidiagonal(...))`, `svdvals(Bidiagonal(...))` for real elements | `bdsdc` † | Colmat |
| `svd(A, B)`, `svdvals(A, B)` | `ggsvd3` | Previous |
| `LAPACK.gesvdx!` is not wrapped by Julia; a direct call of `gesvdx` | `gesvdx` † | Colmat |
| Direct calls of `gesvj`, `gejsv` | `gesvj`, `gejsv` | Previous |

## Eigenvalues and eigenvectors

| Julia call | Routine | Provider |
|---|---|---|
| `eigen(A)`, `eigvals(A)`, `eigvecs(A)` for general `A` | `geevx` † with `sense='N'` | Colmat |
| `eigen(A; permute=false, scale=false)` | `geevx` † with the requested balancing | Colmat |
| `LAPACK.geev!` | `geev` | Colmat |
| `eigen(Symmetric(A))`, `eigen(Hermitian(A))`, `eigvals`, `eigvecs` of these | `syevr`, `heevr` † | Colmat |
| `eigen(Hermitian(A), il:iu)`, `eigen(Hermitian(A), vl, vu)`, `eigvals` with a range | `syevr`, `heevr` † | Colmat |
| `eigen(Hermitian(A); alg=LinearAlgebra.DivideAndConquer())` | `syevd`, `heevd` | Colmat |
| `eigen(Hermitian(A); alg=LinearAlgebra.QRIteration())` | `syev`, `heev` | Colmat |
| `eigmax`, `eigmin` of a real symmetric matrix | `syevr` † with an index range | Colmat |
| `eigmax`, `eigmin` of a complex Hermitian matrix | `heevr` † for the full spectrum | Colmat |
| `eigen(A, B)`, `eigvals(A, B)` for general matrices | `ggev3` | Colmat |
| `eigen(Symmetric(A), Symmetric(B))`, `eigen(Hermitian(A), Hermitian(B))` | `sygvd`, `hegvd` † | Colmat |
| `eigen(SymTridiagonal(d, e))`, also with an index or value range | `stegr` | Colmat |
| `eigvals(SymTridiagonal(d, e))` | `stev` | Colmat |
| `eigvals(SymTridiagonal(d, e), il:iu)` | `stegr` | Colmat |
| `eigvecs(SymTridiagonal(d, e), values)` | `stein` | Previous |
| `LAPACK.stebz!` | `stebz` | Previous |

`eigen(A)` for a plain matrix that is symmetric (real) or Hermitian (complex) dispatches to
the self-adjoint row. `eigen(A, B)` does so when `A` is symmetric or Hermitian and `B` is
positive definite.

## Schur, Hessenberg, and matrix functions

| Julia call | Routine | Provider |
|---|---|---|
| `schur(A)`, `schur!(A)` | `gees` | Colmat |
| `schur(A, B)` | `gges3` | Colmat |
| `ordschur(F, select)` | `trsen` † with `job='N'` | Colmat |
| `ordschur(F::GeneralizedSchur, select)` | `tgsen` † with `ijob=0` | Colmat |
| `hessenberg(A)` | `gehrd` | Colmat |
| `hessenberg(Symmetric(A))`, `hessenberg(Hermitian(A))` | `sytrd`, `hetrd` | Colmat |
| `eigvecs(UpperTriangular(A))` | `trevc` † | Colmat |
| `exp(A)` for general `A` | `gebal`, `gesv`, and matrix products | Colmat |
| `sqrt(A)`, `log(A)` for general `A` | `gees`, then Julia's triangular algorithms, whose square-root steps can call `trsyl` | Colmat (`gees`), Previous (`trsyl`) |
| `A^p` with non-integer real `p` for general `A` | `gees`, then Julia's triangular power algorithm, whose square-root steps can call `trsyl` | Colmat (`gees`), Previous (`trsyl`) |
| `A^n` with integer `n` | Repeated matrix products (`gemm`); `inv` for negative `n` | Colmat |
| `sylvester(A, B, C)`, `lyap(A, C)` | `gees`, `trsyl` | Colmat (`gees`), Previous (`trsyl`) |
| Trigonometric and hyperbolic matrix functions | Built from `exp`, `schur`, or `eigen` | As for those functions |

For Hermitian input, `exp`, `sqrt`, and `log` use the self-adjoint eigendecomposition
instead, and diagonal input is handled element by element.

## Checking the mapping

```jldoctest
julia> using Colmat, LinearAlgebra

julia> interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64;

julia> function runs_in_colmat(symbol)
           provider = BLAS.lbt_find_backing_library(symbol, interface)
           provider !== nothing && realpath(provider.libname) == realpath(Colmat.backend_library())
       end;

julia> colmat = split("gemm syrk symm gemv symv trmv trmm trsv trsm trtri trtrs getrf getrs getri gesv gtsv gttrf gttrs gbtrf gbtrs potrf potrs potri pstrf pttrf pttrs ptsv geqrt gemqrt geqp3 gelqf tzrzf geqrf gerqf geqlf gels gelsd gelsy gglse gesdd gesvd gesvdx geevx geev ggev3 stegr gees gges3 trsen tgsen gehrd trevc gebal");

julia> all(runs_in_colmat(prefix * name * "_") for name in colmat, prefix in "sdcz")
true

julia> real_only = split("dot nrm2 asum ormqr ormlq ormrz syevr syevd syev sygvd sytrd sytrf sytrs sytri sytrf_rook stev bdsdc");

julia> all(runs_in_colmat(prefix * name * "_") for name in real_only, prefix in "sd")
true

julia> complex_only = split("dotc dotu herk hemm hemv unmqr unmlq unmrz heevr heevd heev hegvd hetrd hetrf hetrs hetri hetrf_rook");

julia> all(runs_in_colmat(prefix * name * "_") for name in complex_only, prefix in "cz")
true

julia> previous = split("trcon gecon gesvx gerfs pocon sycon laic1 ggsvd3 gesvj gejsv stein trsyl");

julia> any(runs_in_colmat(prefix * name * "_") for name in previous, prefix in "sdcz")
false

julia> any(runs_in_colmat(symbol) for symbol in ("csytrf_", "zsytrf_", "csytrs_", "zsytrs_", "dstebz_", "checon_"))
false
```
