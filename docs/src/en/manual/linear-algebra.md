# Guide for linear algebra users

This guide is for people who use `LinearAlgebra` and want to know what Colmat changes for
their computations. It does not assume knowledge of Rust or of how Julia links to BLAS.

## The short version

- You keep writing `A * B`, `A \ b`, `lu(A)`, `qr(A)`, `svd(A)`, `eigen(A)`, and so on.
  Colmat adds no matrix types and no computing functions.
- For dense arrays of `Float32`, `Float64`, `ComplexF32`, or `ComplexF64`,
  `LinearAlgebra` calls BLAS and LAPACK routines. After `using Colmat`, the routines that
  Colmat supplies run in Colmat's Rust library. All others keep running in the library
  that served them before, which is OpenBLAS in a standard Julia installation.
- The mathematical results are the same decompositions and solutions. They are not
  bitwise identical to another backend's results; see
  [What can differ numerically](#What-can-differ-numerically).
- The switch applies to the whole Julia process, including other packages that call BLAS
  or LAPACK through `LinearAlgebra`.

## Which computations reach BLAS and LAPACK

Colmat only sees a computation when `LinearAlgebra` decides to call a BLAS or LAPACK
routine for it. That depends on the array and element types, not on Colmat.

| Your data | What runs |
|---|---|
| `Matrix` / `Vector` of the four types above, and strided views of them such as `view(A, :, 1:2:n)` | BLAS / LAPACK routines, therefore Colmat for the routines it supplies |
| Wrappers such as `Symmetric`, `Hermitian`, `UpperTriangular`, `Adjoint`, and `Transpose` around those arrays | The structured BLAS / LAPACK routine that `LinearAlgebra` selects for the wrapper |
| Other element types, for example `BigFloat` or dual numbers | Julia's generic implementations; neither Colmat nor OpenBLAS is called |
| Integer or rational matrices | Depends on the function: products use generic code, while `svd` and `eigen` convert to floating point first and then reach BLAS / LAPACK. `\` does the same for integers; a square rational system is solved exactly in rational arithmetic |
| `SparseMatrixCSC` and sparse factorizations | The sparse libraries that Julia selects; loading Colmat does not change that selection |
| Products of 2×2 or 3×3 matrices, and norms of very short vectors | Julia code that `LinearAlgebra` uses for these small cases |

Mixed precision or mixed real/complex arguments are promoted or handled generically by
`LinearAlgebra` before any BLAS call, exactly as without Colmat.

## Routines by task

The tables name the routine family that Julia 1.13 selects for the default method and say
which library runs it after `using Colmat` in a standard Julia installation. Real
symmetric routines are named `sy…` and complex Hermitian ones `he…`; orthogonal `or…`
and unitary `un…` routines pair up in the same way.

"Colmat" means the call enters Colmat's library. Some of these routines hand particular
options to the previous library from inside Colmat; the last column of each table and
[Backends and fallbacks](backend.md) describe those cases. "Previous backend" means
Colmat does not register the routine at all.

### Products and vector operations

| Julia call | Routine | Runs in |
|---|---|---|
| `A * B`, `mul!(C, A, B)`, `mul!(C, A, B, α, β)` | `gemm` | Colmat |
| `A * A'`, `A' * A` | `syrk` / `herk` | Colmat |
| `Symmetric(A) * B`, `Hermitian(A) * B` | `symm` / `hemm` | Colmat |
| `A * x`, `mul!(y, A, x)` | `gemv` | Colmat |
| `Symmetric(A) * x`, `Hermitian(A) * x` | `symv` / `hemv` | Colmat |
| `UpperTriangular(A) * B`, `LowerTriangular(A) * x` | `trmm`, `trmv` | Colmat |
| `dot(x, y)` | `dot` / `dotc` | Colmat |
| `norm(x)` for 32 or more elements | `nrm2` | Colmat |
| `BLAS.axpy!`, `BLAS.scal!`, `BLAS.blascopy!` | `axpy`, `scal`, `copy` | Colmat |

A real `Hermitian` wrapper uses the symmetric routines. The structured routines require a
BLAS-compatible memory layout; for other layouts, and for 2×2 and 3×3 products,
`LinearAlgebra` uses its own code.

### Linear systems

| Julia call | Routine | Runs in |
|---|---|---|
| `A \ b` for a square general matrix, `lu(A)`, `lu(A) \ b` | `getrf`, `getrs` | Colmat |
| `inv(A)` for a general matrix | `getrf`, `getri` | Colmat |
| `det(A)`, `logdet(A)` for a general matrix | `getrf` | Colmat |
| `cholesky(A)`, `cholesky(A) \ b`, `inv(cholesky(A))` | `potrf`, `potrs`, `potri` | Colmat |
| `cholesky(A, RowMaximum())` | `pstrf` | Colmat |
| `bunchkaufman(Symmetric(A))` for real `A`, `bunchkaufman(Hermitian(A))`, and `\` with these wrappers | `sytrf` / `hetrf`, `sytrs` / `hetrs` | Colmat |
| `bunchkaufman(Symmetric(A))` for complex symmetric `A` | `csytrf`, `zsytrf` | Previous backend |
| `UpperTriangular(A) \ b`, `LowerTriangular(A) \ B`, `inv(UpperTriangular(A))` | `trtrs` | Colmat |
| `B / UpperTriangular(A)` | `trsm` | Colmat |
| `cond(UpperTriangular(A), 1)` | `trcon` | Previous backend |

`A \ b` first checks whether a square `A` is triangular or diagonal and then uses the
triangular or diagonal solve instead of LU.

### Least squares and orthogonal factorizations

| Julia call | Routine | Runs in |
|---|---|---|
| `qr(A)` | `geqrt`; `Q` is applied with `gemqrt` | Colmat |
| `qr(A, ColumnNorm())` | `geqp3`; `Q` is applied with `ormqr` / `unmqr` | Colmat |
| `lq(A)` | `gelqf`; `Q` is applied with `ormlq` / `unmlq` | Colmat |
| `A \ b` for a non-square matrix | Pivoted QR as above, then a rank estimate with `laic1`; when the estimated rank is smaller than the number of columns, also `tzrzf` and `ormrz` / `unmrz` | Colmat, except `laic1` (previous backend) |
| `pinv(A)`, `nullspace(A)`, `rank(A)` | SVD, see below | Colmat |
| `LAPACK.gels!`, `LAPACK.gelsd!`, `LAPACK.gelsy!` | `gels`, `gelsd`, `gelsy` | Colmat |

### Singular value decomposition

| Julia call | Routine | Runs in |
|---|---|---|
| `svd(A)`, `svd(A; full=true)`, `svdvals(A)` | `gesdd` | Colmat |
| `svd(A; alg=LinearAlgebra.QRIteration())` | `gesvd` | Colmat |
| `opnorm(A)`, `cond(A)` (2-norm) for a matrix with more than one row and column | `gesdd` through `svdvals` | Colmat |
| `svd(Bidiagonal(...))` for real elements | `bdsdc` | Colmat |
| `svd(A, B)` (generalized SVD) | `ggsvd3` | Previous backend |

Colmat's `gesdd` and `gesvd` entry points both use the same native SVD. Choosing
`QRIteration()` changes the LAPACK entry point that Julia calls, not the algorithm Colmat
runs.

### Eigenvalue problems

| Julia call | Routine | Runs in |
|---|---|---|
| `eigen(A)`, `eigvals(A)`, `eigvecs(A)` for a general matrix | `geevx` without condition estimates (`sense = 'N'`) | Colmat |
| `eigen(Symmetric(A))`, `eigen(Hermitian(A))`, `eigvals` of these | `syevr` / `heevr` | Colmat |
| `eigen(Hermitian(A), 2:5)`, `eigen(Hermitian(A), -1.0, 1.0)` | `syevr` / `heevr` with an index or value range | Colmat |
| `eigen(Hermitian(A); alg=LinearAlgebra.DivideAndConquer())` | `syevd` / `heevd` | Colmat |
| `eigen(A, B)`, `eigvals(A, B)` for general matrices | `ggev3` | Colmat |
| `eigen(Symmetric(A), Symmetric(B))`, `eigen(Hermitian(A), Hermitian(B))` | `sygvd` / `hegvd` | Colmat |
| `eigen(SymTridiagonal(d, e))` | `stegr` | Colmat |
| `eigvals(SymTridiagonal(d, e))` | `stev` | Colmat |
| `eigvecs(SymTridiagonal(d, e), values)` | `stein` | Previous backend |

`eigen(A)` first checks whether a plain matrix is symmetric or Hermitian and then uses the
self-adjoint path. `eigen(A, B)` does the same when `A` is symmetric or Hermitian and `B`
is positive definite.

For the self-adjoint drivers, Colmat computes the full eigendecomposition with one native
solver and, for an index or value range, selects the requested part afterwards. A range
request therefore does not reduce the work the way a specialized range algorithm can.

### Schur and Hessenberg forms

| Julia call | Routine | Runs in |
|---|---|---|
| `schur(A)` | `gees` | Colmat |
| `schur(A, B)` | `gges3` | Colmat |
| `ordschur(F, select)` | `trsen`, or `tgsen` for the generalized form, both without condition estimates | Colmat |
| `hessenberg(A)` | `gehrd` | Colmat |
| `hessenberg(Hermitian(A))` | `sytrd` / `hetrd` | Colmat |

### Matrix functions

| Julia call | Routines involved | Runs in |
|---|---|---|
| `exp(A)` for a general matrix | `gebal`, `gemm`, `gesv` | Colmat |
| `sqrt(A)`, `log(A)` for a general matrix | `gees` (Schur form), then Julia's triangular algorithms, whose square-root steps can call `trsyl` | Colmat for the Schur form; `trsyl` runs in the previous backend |
| `A^p` with non-integer real `p` for a general matrix | `gees`, then Julia's triangular power algorithm, which takes triangular square roots and can therefore also call `trsyl` | Colmat for the Schur form; `trsyl` runs in the previous backend |
| `sylvester(A, B, C)`, `lyap(A, C)` | `gees`, `trsyl` | Colmat for the Schur forms; `trsyl` runs in the previous backend |

For Hermitian input, `exp`, `sqrt`, and `log` use the self-adjoint eigendecomposition
instead, and diagonal input is handled element by element.

A function can therefore use both libraries within one call. This is the normal mode of
operation, not an error.

## Routines that stay on the previous backend

Colmat does not register every LAPACK routine. Examples that a `LinearAlgebra` user can
reach are listed here; the complete per-symbol status is in the
[routine mapping](../reference/evidence.md).

| Area | Routines |
|---|---|
| Condition number estimation from factors | `gecon`, `pocon`, `sycon`, `hecon`, `trcon` |
| Iterative refinement and expert solvers | `gerfs`, `porfs`, `gesvx`, `posvx`, `sysvx` |
| Complex symmetric indefinite factorization | `csytrf`, `zsytrf` and the matching solve and inverse routines |
| Bunch–Kaufman variants | `sytrf_rk`, `sytrf_aa`, `hetrf_aa` |
| Sylvester equations | `trsyl` |
| Jacobi and generalized SVD | `gesvj`, `gejsv`, `ggsvd3` |
| Tridiagonal bisection and inverse iteration | `stebz`, `stein` |
| Modified Givens rotations | `rotm`, `rotmg` |
| Machine parameters and environment queries | `lamch`, `ilaenv` |

These calls behave exactly as they do without Colmat.

## Checking a routine yourself

To find out which library serves a routine in your session, ask LBT. The symbol is the
lower-case routine name with the type prefix (`s`, `d`, `c`, `z`) and a trailing underscore.

```jldoctest
julia> using Colmat, LinearAlgebra

julia> interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64;

julia> function runs_in_colmat(symbol)
           provider = BLAS.lbt_find_backing_library(symbol, interface)
           provider !== nothing && realpath(provider.libname) == realpath(Colmat.backend_library())
       end;

julia> runs_in_colmat("dgesdd_"), runs_in_colmat("zheevr_")
(true, true)

julia> runs_in_colmat("dtrsyl_"), runs_in_colmat("zsytrf_")
(false, false)
```

A `true` result means that the call enters Colmat. It does not say whether Colmat then
delegates a particular option; see [Backends and fallbacks](backend.md) for that.

## What can differ numerically

Colmat implements the same mathematical operations with different algorithms and a
different order of floating-point operations. Compare results with tolerances, as you
would between any two BLAS / LAPACK libraries.

- **Rounding.** Products, solutions, and factors agree with another backend to rounding
  error, not bit for bit.
- **Non-unique factors.** Eigenvectors and singular vectors are determined only up to a
  sign or complex phase, and up to a basis change within repeated or clustered
  eigenvalues or singular values. Colmat's choice can differ from OpenBLAS's. Compare
  invariant quantities such as `A * V ≈ V * Diagonal(λ)` or `U * Diagonal(S) * Vt ≈ A`.
- **Pivoting.** When pivot candidates tie or nearly tie, the row or column chosen by LU,
  pivoted QR, or Bunch–Kaufman can differ, which changes the factors but not the validity
  of the factorization.
- **Algorithm selection.** Several LAPACK drivers that are distinct algorithms in the
  reference implementation share one native factorization in Colmat (`gesdd` and `gesvd`;
  `syev`, `syevd`, and `syevr`). Do not rely on the accuracy or speed characteristics that
  the reference algorithms have individually.
- **Error reporting.** Failures are reported through the usual LAPACK `info` value, so
  `LinearAlgebra` raises the same exception types, such as `SingularException`,
  `PosDefException`, and `LAPACKException`.

## Performance notes

- Colmat's thread count follows `BLAS.set_num_threads`; see
  [Thread settings](threading.md). Small problems run sequentially by design.
- Not every routine is faster than the previous backend, and not every routine runs
  without temporary allocations. [BLAS and LAPACK coverage](../reference/coverage.md)
  lists the computation paths.
- When you compare backends, use the same element type, sizes, and thread count, start a
  fresh Julia process for each backend, and confirm the provider of the routine as shown above.

## Lower-level interfaces

The `LinearAlgebra.BLAS` and `LinearAlgebra.LAPACK` wrappers, such as `BLAS.gemm!` and
`LAPACK.getrf!`, call the same symbols and are routed in the same way. Code that calls
`libblastrampoline` directly with `ccall`, including the CBLAS (`cblas_dgemm`) and LAPACKE
(`LAPACKE_dgetrf`) interfaces and LP64 symbols, also reaches Colmat for the symbols it
registers. An LP64 caller needs its own provider for routines that Colmat does not
supply, because a standard Julia installation only loads an ILP64 OpenBLAS.

The complete table of Julia calls and symbols is in
[LinearAlgebra API mapping](../reference/julia-api.md).
