# What happens when you load Colmat?

## What LBT does

Julia uses BLAS (Basic Linear Algebra Subprograms) for operations such as dense matrix
multiplication and LAPACK (Linear Algebra PACKage) for operations such as matrix
factorizations. Julia ships with [libblastrampoline](https://github.com/JuliaLinearAlgebra/libblastrampoline)
(LBT), the shared library that receives these calls from `LinearAlgebra`. For each
routine, LBT forwards the call to a numerical library such as OpenBLAS or Colmat.

This indirection lets Julia choose a backend at runtime. With calls bound directly to
OpenBLAS, redirecting them would require changing how Julia or its callers link to BLAS.
LBT gives callers a stable binary interface and lets a backend provide just a subset
of routines. Julia programs can keep using `A * B`, `mul!`, or `svd` with ordinary arrays.

## What `using Colmat` changes

When Julia first loads Colmat in a process, Colmat registers the routines exported by its
Rust shared library with LBT. Routines with an existing target keep that target unless
Colmat supplies a replacement for the same integer ABI. Colmat also needs an existing
ILP64 LAPACK provider for routines that delegate certain options. Standard 64-bit Julia
provides this through OpenBLAS, which can still appear in `BLAS.get_config()` after loading Colmat.

For example, when `LinearAlgebra` selects double-precision GEMM for a dense product,
the call follows this path.

```text
Julia matrix product → LinearAlgebra → LBT → Colmat's BLAS entry point → Rust matrix product
```

To check where that routine is routed, ask LBT for the provider of `dgemm_`, the
double-precision GEMM entry point. LP64 uses 32-bit integers for dimensions and strides,
and ILP64 uses 64-bit integers. Select the ABI that matches Julia's `BlasInt` when querying LBT.

```jldoctest
julia> using Colmat, LinearAlgebra

julia> interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64;

julia> provider = BLAS.lbt_find_backing_library("dgemm_", interface);

julia> realpath(provider.libname) == realpath(Colmat.backend_library())
true
```

In a standard 64-bit Julia session the ILP64 entry initially points to OpenBLAS. After
loading Colmat, it points to Colmat, while the ILP64 `dgejsv_` (a Jacobi SVD driver)
still points to OpenBLAS. An LP64 caller needs its own provider for entries Colmat
does not supply and that have no LP64 target configured.

The setting affects the entire Julia process, including other packages that call through
LBT. If another backend redirects those routines later, call `Colmat.load_backend()` to
select Colmat again. Make this change before launching concurrent BLAS or LAPACK work.
To return to Julia's default configuration, start a fresh session without loading Colmat.

See [Backends and fallbacks](backend.md) for coverage and switching details, and
[How Colmat registers with LBT](../developer/loading.md) for the initialization sequence.
