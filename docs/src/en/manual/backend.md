# Backends and fallbacks

Colmat supplies a large subset of BLAS and LAPACK, not all of it. This page explains
where a call runs when Colmat does not handle it completely, and what that means for
switching backends.

## Three ways a call is served

```text
                 Julia arrays and LinearAlgebra
                              │
                      libblastrampoline
                 ┌────────────┴─────────────┐
        entry registered by Colmat     entry not registered by Colmat
                 │                          │
           Colmat adapter             previous backend      (2)
        ┌────────┴─────────┐
  native computation   saved pointer to
        (1)            the previous backend  (3)
```

1. **Native.** The routine is registered by Colmat and computed by colmat-rs or by
   Colmat's own Rust compatibility layer.
2. **Not registered.** Colmat does not export the routine. LBT forwards the call directly
   to the library that was registered before, without entering Colmat.
3. **Delegated from inside Colmat.** The routine is registered by Colmat, but for
   particular options or numerical situations the adapter calls the implementation that
   was registered before Colmat. Colmat saved a pointer to it at load time.

`BLAS.lbt_find_backing_library` distinguishes case 2 from the other two. It cannot
distinguish case 1 from case 3, because both enter Colmat.

In every case Rust borrows the caller's arrays only for the duration of the call. Julia
keeps ownership of the memory, and in-place functions such as `mul!` and `lu!` follow the
usual `LinearAlgebra` rules.

## Routines that are not registered

Registration replaces only the symbols that Colmat's library exports and keeps the other
forwarding targets of each integer interface. In a standard Julia session the previous
backend is OpenBLAS (ILP64). Examples are listed in the
[guide for linear algebra users](linear-algebra.md#Routines-that-stay-on-the-previous-backend).

Two consequences are worth knowing.

- Whether a fallback library's *internal* BLAS calls go through LBT depends on how that
  library is linked. Julia's OpenBLAS calls its own BLAS kernels internally. A LAPACK
  routine that stays on OpenBLAS therefore does not use Colmat's matrix multiplication.
- For LP64 callers there is no previous backend in a standard installation. An LP64 call
  to an unregistered routine fails unless you have loaded an LP64 provider.

## Options delegated from inside Colmat

The following routine groups are registered by Colmat and keep a saved pointer to the
previous ILP64 implementation. The table states what Colmat computes natively and when it
delegates.

| Routines | Native in Colmat | Delegated to the saved implementation |
|---|---|---|
| `geevx` | No condition estimates (`SENSE='N'`), including balancing and left/right eigenvectors | Condition estimates (`SENSE='E'`, `'V'`, `'B'`) |
| `ggevx` | `BALANC='N'` with `SENSE='N'` | Other balancing or condition-estimate modes |
| `syevr` / `heevr` | Full spectrum and selection by index or value range | Positive `ABSTOL`, a native failure, and value intervals whose bounds lie close to a computed eigenvalue |
| `syevx` / `heevx` | Selection from the native decomposition | Positive `ABSTOL` and native failures |
| `sbevx` / `hbevx`, `spevx` / `hpevx` (band and packed) | Selection from the native decomposition | Positive `ABSTOL`, native failures, and value-range bounds close to a computed eigenvalue |
| `steqr`, `sterf`, `stevd`, `pteqr`, `stedc`, `stevr`, `stevx`, `stemr`, `stegr` (tridiagonal) | Native tridiagonal eigensolver; `stegr` uses the `stemr` path | Native non-convergence; positive `ABSTOL` in `stevr` and `stevx`; `stemr` when the caller requests high relative accuracy (`TRYRAC`) |
| `sygv` / `hegv`, `sygvd` / `hegvd`, `sygvx` / `hegvx` | Reduction to a standard problem and native solution | Native failures and range computations with positive `ABSTOL` |
| Band and packed generalized drivers (`spgv`, `spgvd`, `spgvx`, `sbgst`, `sbgv`, `sbgvd`, `sbgvx` and the Hermitian counterparts) | Composition of native factorizations and eigensolvers | Numerical recovery after a native failure; in the selected drivers `spgvx` and `sbgvx` (and Hermitian counterparts) also positive `ABSTOL` and value-range bounds close to a computed eigenvalue |
| `gesvdx`, `gesvdq` | Native SVD with selection or preconditioning | Native failures, and condition estimation in `gesvdq` |
| `trsen`, `geesx` | Reordering of the Schur form (`JOB='N'`, `SENSE='N'`) | Condition and separation estimates |
| `tgsen`, `ggesx` | Reordering of the generalized Schur form (`IJOB=0`, `SENSE='N'`) | Condition and separation estimates |
| `trevc`, `trevc3` | Eigenvectors from the Schur form | Cases in which the native path cannot interpret the Schur blocks or compute the requested vectors |
| `bdsdc` | Singular values only (`COMPQ='N'`) and explicit vectors (`COMPQ='I'`) | Compact vector storage (`COMPQ='P'`) |
| `clauum`, `zlauum`, `clauu2`, `zlauu2` | Complex triangular products whose diagonal is real | Inputs with a non-real diagonal entry |

A delegated call uses the saved **ILP64** implementation, with one exception: `geevx`
additionally keeps a saved LP64 implementation when one existed and prefers the
implementation with the caller's integer width. When an LP64 caller is served by an ILP64
implementation, Colmat converts the integer arguments, integer work arrays, and integer
results in both directions.

The functions that `LinearAlgebra` calls by default, such as `eigen(A)`,
`eigen(Hermitian(A))`, `svd(A)`, and `ordschur`, select the native modes in this table.
Delegation mostly concerns direct `LAPACK.*` calls with expert options. A high-level call
can still be delegated for numerical recovery after a native failure, or when the bound of
a value range, as in `eigen(Hermitian(A), vl, vu)`, lies close to a computed eigenvalue.

Because these pointers are required for correct operation, Colmat checks at load time that
all of them exist. This is the reason for the requirement described in
[What happens when you load Colmat?](loading.md#Requirements-at-load-time).

## Conversions performed by the adapter

Colmat's kernels use their own conventions, and the adapter converts to the LAPACK
contract. For example, the LU row permutation is converted to LAPACK's sequential pivot
vector `IPIV`, and the `V` factor of the SVD to `VT`. Factors produced by Colmat can be
passed to LAPACK routines of another library and the other way round, for the storage
formats covered by the tests.

Many routines accept LAPACK workspace queries (`lwork = -1`). The adapter may still
allocate memory of its own for a computation; the size of `WORK` provided by the caller is
honored as a contract but is not always the only memory used.

## Switching backends in a running session

```julia
Colmat.load_backend()
```

`load_backend()` repeats the registration. Use it after another BLAS provider has been
loaded and you want Colmat's routines back.

- It selects Colmat for all routines Colmat exports, in both integer interfaces.
- It keeps the current targets of all other routines. It does not restore the original
  OpenBLAS configuration and does not pin fallbacks to a particular library.
- For the delegated groups, it records the provider that currently owns the ILP64 routine.
  If that is already Colmat, the previously saved pointer is kept.
- It does not change Colmat's thread setting.

The switch is process-wide. It is not a per-computation, per-array, or per-task setting.
Complete it before starting concurrent BLAS or LAPACK work: Colmat's internal lock
serializes Colmat's own configuration calls, but it does not coordinate with other
packages that modify LBT or with numerical calls that are already running.

## Where to find the status of a routine

- [BLAS and LAPACK coverage](../reference/coverage.md) summarizes the routine families.
- [Routine mapping and execution evidence](../reference/evidence.md) leads to the
  per-symbol inventory with registration status, restrictions, and recorded test calls.
