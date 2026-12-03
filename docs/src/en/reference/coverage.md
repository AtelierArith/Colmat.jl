# BLAS and LAPACK coverage

This page summarizes which routine families Colmat supplies and how they are computed.
It is a summary: the authoritative per-symbol status is the generated
[routine mapping](evidence.md), and the mapping from Julia calls to routines is on the
[LinearAlgebra API mapping](julia-api.md) page.

## Element types and integer interfaces

| Julia element type | BLAS prefix |
|---|---|
| `Float32` | `s` |
| `Float64` | `d` |
| `ComplexF32` | `c` |
| `ComplexF64` | `z` |

One shared library provides both LP64 (32-bit integers) and ILP64 (64-bit integers).
The LP64 Fortran symbol of double-precision GEMM is `dgemm_` and the ILP64 symbol is
`dgemm_64_`. The symbol a caller uses selects the interface; `LinearAlgebra` uses the one
that matches `LinearAlgebra.BlasInt`. The width of integer arguments is independent of the
element precision.

## Number of registered symbols

Colmat registers 3,116 LBT symbols in each integer interface across Fortran BLAS / LAPACK,
CBLAS, and LAPACKE. LBT exports 5,146 symbols in Julia 1.13, so the remaining entries keep
their previous target.

```jldoctest
julia> using Colmat, LinearAlgebra

julia> cfg = BLAS.get_config();

julia> libs = filter(l -> realpath(l.libname) == realpath(Colmat.backend_library()), cfg.loaded_libs);

julia> Set(l.interface for l in libs) == Set([:lp64, :ilp64])
true

julia> all(length(BLAS.lbt_forwarded_funcs(cfg, l)) == 3116 for l in libs)
true

julia> length(cfg.exported_symbols)
5146
```

To list the symbols themselves:

```julia
cfg = BLAS.get_config()
lib = first(l for l in cfg.loaded_libs if realpath(l.libname) == realpath(Colmat.backend_library()))
BLAS.lbt_forwarded_funcs(cfg, lib)
```

## Fortran BLAS

"All four types" means the four types in the table above.

| Level | Family | Types |
|---|---|---|
| 1 | `copy`, `swap`, `scal`, `axpy`, `axpby`, `iamax`, `rot`, `rotg` | All four types |
| 1 | `dot` | The two real types |
| 1 | `dotu`, `dotc` | The two complex types |
| 1 | `nrm2`, `asum` | All four types, returning the corresponding real type |
| 1 | `csscal`, `zdscal`, `csrot`, `zdrot` | Complex arrays with real coefficients |
| 1 | `amax`, `amin`, `max`, `min`, `sum` | The two real types |
| 1 | `iamin` | All four types; complex values use `abs1`, and indices are 1-based |
| 2 | `gemv`, `symv`, `syr`, `syr2`, `trmv`, `trsv` | All four types |
| 2 | `ger` | The two real types |
| 2 | `geru`, `gerc`, `hemv`, `her`, `her2` | The two complex types |
| 2 | Band and packed: `gbmv`, `sbmv`, `spmv`, `tbmv`, `tbsv`, `tpmv`, `tpsv`, `spr`, `spr2` | All four types |
| 2 | Band and packed Hermitian: `hbmv`, `hpmv`, `hpr`, `hpr2` | The two complex types |
| 3 | `gemm`, `gemmt`, `gemmtr`, `symm`, `syrk`, `syr2k`, `trmm`, `trsm` | All four types |
| 3 | `gemm3m`, `hemm`, `herk`, `her2k` | The two complex types |

The symbols of `iamax` are `isamax_`, `idamax_`, `icamax_`, and `izamax_`. Complex norms and
absolute sums are `scnrm2_`, `dznrm2_`, `scasum_`, and `dzasum_`.

Not registered, among others: the modified Givens rotations `rotm` and `rotmg`, and the
mixed-precision dot products `dsdot` and `sdsdot`.

## CBLAS

Colmat registers 178 CBLAS entry points per integer interface. The adapters convert
row-major and column-major layouts, `Cint` enum arguments, complex coefficients passed by
pointer, and 0-based `size_t` index results, and then use the same computations as the
Fortran entries. Not every CBLAS extension that LBT exports is supplied.

CBLAS `gemm3m` composes three real GEMM operations and allocates temporary storage.
Intermediate sums can overflow or lose precision; no optimized 3M kernel or speedup is
claimed. The Fortran `gemm3m` entries run the ordinary complex GEMM.

## LAPACK

The following families are among the LAPACK routines supplied for both integer
interfaces. Unless noted, each exists for all four types, with the real `sy` / `or` and
complex `he` / `un` names counted as one family.

| Area | Families |
|---|---|
| LU | `getrf`, `getrf2`, `getf2`, `getrs`, `getri`, `gesv`, `getc2`, `gesc2` |
| Cholesky | `potrf`, `potrf2`, `potf2`, `potrs`, `potri`, `posv`, `pstrf`, `pstf2`, `lauum` |
| Symmetric indefinite | `sytrf`, `sytrs`, `sytri`, `sysv` (real), `hetrf`, `hetrs`, `hetri`, `hesv`, and the `_rook` variants |
| QR, LQ, RQ, QL | `geqrf`, `geqr2`, `geqrt`, `geqrt2`, `geqrt3`, `gemqrt`, `geqp3`, `gelqf`, `gerqf`, `geqlf`, `orgqr` / `ungqr`, `ormqr` / `unmqr`, `orglq` / `unglq`, `ormlq` / `unmlq`, `tzrzf`, `ormrz` / `unmrz`, `geqr`, `gemqr`, `gelq` |
| Least squares | `gels`, `gelsy`, `gelss`, `gelsd`, `getsls`, `gglse`, `ggglm`, `ggqrf`, `ggrqf` |
| SVD | `gesdd`, `gesvd`, `gesvdx`, `gesvdq`, `gebrd`, `orgbr` / `ungbr`, `bdsqr`, `bdsdc` (real) |
| General eigenproblems | `geev`, `geevx`, `gebal`, `gebak`, `gehrd`, `orghr` / `unghr`, `ormhr` / `unmhr`, `hseqr`, `lahqr`, `trevc`, `trevc3` |
| Schur form | `gees`, `geesx`, `trexc`, `trsen` |
| Self-adjoint eigenproblems | `syev` / `heev`, `syevd` / `heevd`, `syevr` / `heevr`, `syevx` / `heevx`, `sytrd` / `hetrd`, `orgtr` / `ungtr`, `ormtr` / `unmtr` |
| Tridiagonal eigenproblems | `steqr`, `sterf`, `stedc`, `stemr`, `stegr`, `stev`, `stevd`, `stevr`, `stevx`, `pteqr` |
| Generalized eigenproblems | `ggev`, `ggev3`, `gegv`, `ggevx`, `gges`, `gges3`, `ggesx`, `gghrd`, `gghd3`, `hgeqz`, `tgevc`, `tgexc`, `tgsen`, `sygv` / `hegv`, `sygvd` / `hegvd`, `sygvx` / `hegvx` |
| Band, packed, tridiagonal systems | `gbtrf`, `gbtrs`, `gbsv`, `pbtrf`, `pbtrs`, `pptrf`, `ppsv`, `sptrf` (real), `hptrf`, `gtsv`, `gttrf`, `gttrs`, `ptsv`, `pttrf`, `pttrs`, `tbtrs`, `tptrs`, `tptri` |
| Triangular | `trtri`, `trtrs` |
| Auxiliary | `lacpy`, `laset`, `laswp`, `lascl`, `lange`, `lansy`, `lanhe`, `lantr`, `lapmt`, `lapmr`, `larf`, `larfb`, `larfg`, `larft`, `larfx`, `lartg`, `lasr`, `geequ`, `poequ`, `gbequ`, `pbequ`, `trttf`, `tfttr` |

Several of these routines delegate particular options to the previous backend; the table
in [Backends and fallbacks](../manual/backend.md#Options-delegated-from-inside-Colmat)
lists them.

Examples of LAPACK routines that are **not** registered: condition estimators (`gecon`,
`pocon`, `sycon`, `trcon`, …), iterative refinement and expert solvers (`gerfs`, `gesvx`,
`posvx`, …), complex symmetric indefinite factorizations (`csytrf`, `zsytrf`, …), the
`_rk` and `_aa` Bunch–Kaufman variants, `trsyl`, `gesvj`, `gejsv`, `ggsvd3`, `stebz`,
`stein`, `hsein`, `trsna`, `tgsna`, `tgsyl`, `ggbal`, `ggbak`, and environment routines
such as `lamch` and `ilaenv`.

## LAPACKE

LAPACKE entries exist for the families recorded in the routine mapping, each as the
high-level function and its `_work` variant. They convert the matrix layout and
`lapack_int` arguments and call the Fortran entries above. Supplying a family in Fortran
form does not imply that its LAPACKE form is supplied, and the reverse.

## Computation paths and temporary storage

| Operation | Current path |
|---|---|
| GEMM | Borrows Julia buffers and runs the colmat matrix product |
| GEMV | Runs the colmat matrix product and copies the result from a temporary vector to the output |
| SYMM / HEMM / TRMM | Expands structured input into temporary storage and runs the matrix product |
| SYRK / SYR2K / HERK / HER2K | Computes the product in a temporary matrix and writes back the selected triangle |
| Vector operations, SYMV / HEMV, GER / SYR / HER | Loops in the Rust compatibility layer |
| TRSV / TRSM | Triangular solves in the Rust compatibility layer; right-side TRSM expands the coefficient matrix temporarily |
| GETRF / POTRF | Borrows Julia buffers and factors in place |
| GETRS / GETRI / POTRS / POTRI | Borrows the factors and writes back only the solve or inverse result |
| GESDD / GESVD | Borrows and reads the input and writes singular values and vectors to the output |
| GEEV / GEEVX / SYEV / HEEV families | Borrows the input and computes the eigenvalue decomposition; balancing and Schur form construction also run in caller buffers |
| GGEV / GGHRD families | Borrow the input and write the Schur and Hessenberg forms back to caller buffers |
| HSEQR / GEES / HGEQZ / GGES families | Borrow the input Hessenberg or triangular matrix and run scaling and block transformations in place; Q/Z are written to the output region |
| TREXC / LAEXC / TRSEN / GEESX | Use Schur block moves and the existing GEES, converting block indices, selection order, Q updates, and the intermediate state on rejection; condition and separation estimates use the saved ILP64 LAPACK |
| TREVC / TREVC3 | Compose the Schur eigenvector helper, the left side from a reversed transpose/adjoint form, selected columns, and back-transformation; native rejections use the saved LAPACK |
| TGEXC / TGEX2 / TGSEN / GGESX | QZ reordering and eigenvalue extraction from saved factors; condition and separation estimates use the saved ILP64 LAPACK; allocate internal matrices and space for integer conversion |
| Band / packed tridiagonalization and Q formation / application | Compose native tridiagonalization and packed reflector application |
| Band / packed generalized self-adjoint drivers | Expand band / packed storage into owned matrices and compose Cholesky, congruence transformations, full EVD, and range selection |
| GELS / GELSS / GELSD families | Borrow the coefficient matrix and pass it to SVD or QR; expand only the right-hand side into the scaling workspace |
| PSTRF / PSTF2 | Borrow the caller's triangle; allocate separate work for updating the residual matrix |

There is no guarantee that every routine runs without allocation or is faster than the
previous backend. When comparing performance, measure with the same forwarding target,
element type, matrix size, and thread count.

## Algorithmic notes

- **Shared factorizations.** `gesdd` and `gesvd` use one native SVD. `syev`, `syevd`,
  `syevr`, and `syevx` (and the `he` counterparts) use one native self-adjoint
  eigensolver; the range drivers select from the full decomposition. The individual
  Netlib algorithms are not reproduced.
- **QR conventions.** Reflectors and `TAU` / `T` factors are converted to LAPACK's
  conventions, including the sign and phase conventions of the diagonal of `R`. `geqrt3`
  uses the common path, not Netlib's recursive algorithm.
- **Rook pivoting.** The `_rook` routines of the real symmetric and complex Hermitian
  families use native rook pivoting with conversion to LAPACK's compact `IPIV`. Identical
  pivot choices to another library are not implied.
- **Workspace.** The minimum `WORK` sizes of the standard are accepted, and workspace
  queries are answered where the routine defines one. Adapters can allocate additional
  internal memory.

## Argument validation at the native boundary

The BLAS ABI is a contract in which the caller passes valid pointers, shapes, leading
dimensions, increments, and output regions. In addition to the checks in Julia's wrappers,
the compatibility layer validates options, dimensions, leading dimensions, and zero
increments in Level 2 and Level 3 calls. Level 1 conventions differ by routine.

If validation finds a problem, a BLAS call returns without computing and records the
argument position, which `colmat_blas_last_error()` reports; see
[Native control interface](native-abi.md#Diagnostics). LAPACK calls report through `INFO`.
