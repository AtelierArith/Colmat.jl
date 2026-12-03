# Colmat.jl

Colmat.jl is a BLAS / LAPACK backend for Julia. Its numerical kernels come from the Rust
library [colmat](https://github.com/tensor4all/colmat-rs). After `using Colmat`, the
`LinearAlgebra` functions you already use, such as `A * B`, `A \ b`, `lu`, `qr`, `svd`,
and `eigen`, run through Colmat for ordinary Julia arrays.

```jldoctest
julia> using Colmat, LinearAlgebra

julia> A = [4.0 1; 1 3]; b = [1.0, 2.0];

julia> x = A \ b;            # LU factorization and solve

julia> A * x ≈ b
true

julia> F = svd(A); F.U * Diagonal(F.S) * F.Vt ≈ A
true
```

There are no Colmat matrix types and no Colmat-specific functions for computing. Colmat
changes which library executes the BLAS and LAPACK routines behind `LinearAlgebra`.

## Colmat at a glance

| Item | Status |
|---|---|
| Element types | `Float32`, `Float64`, `ComplexF32`, `ComplexF64` |
| Integer interfaces | LP64 and ILP64, both registered at the same time |
| Registered routines | 3,116 symbols per integer interface across Fortran BLAS/LAPACK, CBLAS, and LAPACKE |
| Routines Colmat does not supply | Stay on the library that provided them before, normally Julia's OpenBLAS |
| Scope of the switch | The whole Julia process |
| Public Julia API | Four configuration functions: `load_backend`, `backend_library`, `get_num_threads`, `set_num_threads` |
| Requirements | Julia 1.13; the build needs Git and a Rust toolchain (1.89 or later) |

## Where to start

**If you use linear algebra and want to know what changes for you**

1. [Installation](installation.md) and [Getting started](getting-started.md).
2. [Guide for linear algebra users](manual/linear-algebra.md) lists, task by task, which
   routine each `LinearAlgebra` call uses and which library runs it.
3. [Background: BLAS, LAPACK, ABI, and LBT](manual/concepts.md) explains what an ABI is,
   why Julia needs libblastrampoline, and how Colmat relates to MKL.jl, AOCL.jl, and
   other backend packages.
4. [What happens when you load Colmat?](manual/loading.md) explains the effect of
   `using Colmat` on your Julia session.
5. [Backends and fallbacks](manual/backend.md), [Thread settings](manual/threading.md),
   and [Troubleshooting](troubleshooting.md).

**If you develop Colmat.jl**

1. [Development workflow](development.md): building, the pinned Rust source, and the
   documentation.
2. [Architecture](developer/architecture.md): the layers and the source map.
3. [How Colmat registers with LBT](developer/loading.md): the initialization sequence
   and the fallback registry.
4. [Adding and changing routines](developer/adding-routines.md) and
   [Tests and execution evidence](developer/testing.md).

**If you need a reference**

- [Public API](reference/api.md): the four functions with their full contracts.
- [LinearAlgebra API mapping](reference/julia-api.md): Julia call, routine, and provider.
- [BLAS and LAPACK coverage](reference/coverage.md): the routine families Colmat supplies.
- [Native control interface](reference/native-abi.md): the non-BLAS symbols of the shared library.
- [Routine mapping and execution evidence](reference/evidence.md): the per-symbol inventory.

Version 0.2 replaced the earlier binding-style package; see [The 0.2 redesign](migration.md).
