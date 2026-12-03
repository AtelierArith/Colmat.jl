# Backends and fallbacks

## Call flow

```text
Julia Matrix / Vector and LinearAlgebra
                  ↓
           libblastrampoline
                  ↓
        BLAS ABI of libcolmat_blas
                  ↓
       Rust colmat / Rust compatibility layer
```

See [What happens when you load Colmat?](loading.md) for how LBT routes the calls and
[How Colmat registers with LBT](../developer/loading.md) for the initialization sequence.

Rust borrows Julia arrays only for the duration of the call. No Rust matrix ownership or
lifetime-management handle is exposed on the Julia side. Mutation rules such as those of
`mul!` follow the Julia API.

## Handling unsupported routines

Registration uses `clear=false`. It replaces the symbols Colmat provides and retains any
existing forwarding targets for other routines in each integer ABI.

| Call | Where it runs |
|---|---|
| GEMM / GEMV and similar for supported types | Colmat |
| LAPACK LU, SVD, QR, and Cholesky entry points supplied by Colmat | Colmat, with delegation for some specialized options |
| BLAS or LAPACK routines without a Colmat entry point | The existing forwarding target for that integer ABI, when configured |
| Julia element types such as integers or BigFloat | Julia's implementation for the element type |

Whether BLAS calls made from inside the fallback's shared library go through LBT depends
on that library's link configuration. Having an entry registered in LBT is not the same
as switching the internal computations of other unconnected factorizations to Colmat.
Loading this package alone also does not replace the choice of sparse solver.

## Scope and ordering of switching

Changes apply to the whole Julia process and also affect other packages that go through
LBT. They are not per-computation, per-array, or per-Julia-Task settings.

Loading another BLAS provider later may cause that provider to change the forwarding
targets. To re-select Colmat, run:

```julia
Colmat.load_backend()
```

This call also retains the current forwarding targets of unsupported routines. It does
not restore an original OpenBLAS configuration or pin the fallback to a specific library.

Finish switching backends before starting parallel BLAS computation.
Colmat's internal configuration lock does not synchronize other packages or direct LBT
operations.


## LAPACK conversion and unsupported options

Colmat converts the final LU permutation to LAPACK's IPIV and the SVD's V to VT.
LU and Cholesky can factor the caller's matrix in place. Many routines accept LAPACK
workspace queries such as `lwork=-1`; the adapter may still allocate internal workspace
for the computation.

For GEEVX, `SENSE=N` is native, and condition estimation for `SENSE=E/V/B` uses the saved
original implementation. An implementation with the same integer ABI is preferred; if
there is no original LP64 GEEVX, integers are converted and the call is delegated to the
saved ILP64 implementation. All four types require an ILP64 GEEVX before Colmat is
loaded. If it is missing, initialization stops with a configuration error before LBT is
changed. When `load_backend()` sees Colmat as the current target, it keeps the
previously saved implementation.

GGEV/GGEV3/GEGV and GGEVX with `BALANC=N/SENSE=N` use native GEVD.
Other balance/condition modes of GGEVX are delegated to the saved ILP64 backend, with
integer conversion for LP64 calls. Standard 64-bit Julia provides the required ILP64
LAPACK through OpenBLAS. See [the initialization sequence](../developer/loading.md) for the full prerequisite.

The native SYEVR/HEEVR path computes the full spectrum and then selects the requested
`RANGE=A/I/V` results. Positive `ABSTOL`, native failures, and value-interval bounds near
rounded eigenvalues can use the saved ILP64 backend.
Per-driver numerical implementations, storage formats, and unsupported features are
documented in [Full LBT and colmat-rs routine mapping](@ref).
