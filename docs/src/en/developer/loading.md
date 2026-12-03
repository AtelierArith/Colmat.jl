# How Colmat registers with LBT

[libblastrampoline](https://github.com/JuliaLinearAlgebra/libblastrampoline) (LBT)
exports a common BLAS/LAPACK ABI and maintains forwarding targets by symbol and
integer interface. Julia's `LinearAlgebra` wrappers call those exported symbols.
Keeping the call sites bound to LBT lets a package update selected targets at runtime,
including in a Julia session that already uses OpenBLAS.

## Initialization order

1. Julia runs `Colmat.__init__()`, which calls `load_backend()`. Under a configuration
   lock, Colmat locates the library built by `deps/build.jl` in `deps/usr/lib`, opens it
   on first use, and checks that `colmat_blas_abi_version()` returns `2`.
2. `_forward_to_colmat` reads the current LBT configuration. For routines that may
   delegate particular modes, it captures the existing function pointers and passes them
   to the Rust adapter. It skips a target that already points to Colmat and requires the
   necessary ILP64 fallbacks before calling `lbt_forward`. This includes all four
   GEEVX variants and every entry in `_FALLBACK_GROUPS`, such as selected eigensolvers,
   advanced SVD, and Schur reordering routines. An LP64-only provider cannot satisfy this step.
3. Colmat calls `BLAS.lbt_forward` twice with `clear=false`. The `64_` suffix registers
   ILP64 first, and the empty suffix registers LP64. LBT changes the entries it finds in
   the library and preserves the other entries.
4. On the first load, Colmat reads the current BLAS thread setting before registering
   its thread hooks with LBT and applies that setting to Colmat. A later call to
   `load_backend()` preserves Colmat's configured width.

The Julia code lives in [`src/Colmat.jl`](https://github.com/AtelierArith/Colmat.jl/blob/main/src/Colmat.jl)
and [`src/backend.jl`](https://github.com/AtelierArith/Colmat.jl/blob/main/src/backend.jl).
Colmat's lock serializes its own configuration calls. All callers sharing LBT must
finish using BLAS and LAPACK before the forwarding tables are updated.

## LP64 and ILP64 entry points

LP64 and ILP64 refer to the width of routine integer arguments, such as dimensions,
strides, and pivot indices. They use 32-bit and 64-bit integers, respectively, regardless
of the precision of the matrix elements. For example, Colmat exports `dgemm_` and
`dgemm_64_` for the two interfaces of double-precision GEMM. LBT appends `64_` to the
complete Fortran symbol `dgemm_`, including its trailing underscore.

The Rust entry points in `deps/rust/src/abi.rs` adapt the BLAS calling conventions to the
kernels. For GEMM the adapter borrows the caller's buffers for the duration of the call.
Both integer ABIs are available simultaneously. The symbol used by the caller selects
the forwarding table, and `LinearAlgebra` uses the one that matches `LinearAlgebra.BlasInt`.
When working on a routine, check both integer ABIs and distinguish a direct shared
library call from a call through an LBT entry, as described in [Development](../development.md).

## Two ways a call can reach another backend

| Situation | Call path |
|---|---|
| Colmat does not export the routine | LBT forwards directly to the previous target for that routine and interface. |
| The routine is registered to Colmat, and the adapter needs another implementation for a mode | LBT enters Colmat, which invokes a saved function pointer. |

For example, GEEVX enters Colmat for both `SENSE=N` and `SENSE=E/V/B`. Colmat
computes `SENSE=N` natively and calls the saved backend for condition estimates. If an
LP64 caller has no saved LP64 implementation, the adapter converts integer arguments
and outputs for the saved ILP64 call. The original pointer is captured before updating
LBT so delegation can bypass Colmat's own forwarding entry.

See [Backends and fallbacks](../manual/backend.md) for more routine examples and
[the mapping and execution evidence](../reference/evidence.md) for what has been verified.
