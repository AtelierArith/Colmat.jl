# Getting started

Build the package as described in [Installation](installation.md), then start a new Julia
process.

## Load Colmat and compute

```jldoctest
julia> using Colmat, LinearAlgebra

julia> A = [1.0 2; 3 4]; B = [2.0 1; 1 3];

julia> A * B == [4.0 7; 10 15]
true

julia> C = zeros(2, 2); mul!(C, A, B); C == A * B
true

julia> x = [2.0, 3.0]; A * x == [8.0, 18.0]
true

julia> dot(x, x) == 13.0
true
```

The arguments and results are ordinary `Matrix` and `Vector` values, and Julia owns their
memory. Colmat borrows the buffers only for the duration of each call.

Factorizations and solves work the same way.

```jldoctest
julia> using Colmat, LinearAlgebra

julia> A = [4.0 1; 1 3]; b = [1.0, 2.0];

julia> A * (A \ b) ≈ b
true

julia> F = svd(A); F.U * Diagonal(F.S) * F.Vt ≈ A
true

julia> E = eigen(Symmetric(A)); A * E.vectors ≈ E.vectors * Diagonal(E.values)
true
```

## Confirm that Colmat is running a routine

`BLAS.get_config()` lists the libraries registered with libblastrampoline (LBT), the
library through which Julia calls BLAS and LAPACK. To see which library serves one
routine, ask LBT for the provider of its symbol. Double-precision matrix multiplication is
`dgemm_`, and LU factorization is `dgetrf_`.

```jldoctest
julia> using Colmat, LinearAlgebra

julia> interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64;

julia> uses_colmat(symbol) = realpath(BLAS.lbt_find_backing_library(symbol, interface).libname) == realpath(Colmat.backend_library());

julia> uses_colmat("dgemm_"), uses_colmat("dgetrf_")
(true, true)
```

Julia's OpenBLAS usually remains in the list as well. It serves the routines Colmat does
not supply. [What happens when you load Colmat?](manual/loading.md) describes the details.

## Set the number of threads

Use the standard `LinearAlgebra` function. It configures Colmat and the other loaded
libraries together.

```julia
BLAS.set_num_threads(4)
```

[Thread settings](manual/threading.md) explains how Colmat uses this number.

## Next steps

- [Guide for linear algebra users](manual/linear-algebra.md) shows which library runs
  each kind of computation.
- [Backends and fallbacks](manual/backend.md) explains what happens to routines and
  options that Colmat does not handle itself.
- [Public API](reference/api.md) documents the four configuration functions.
