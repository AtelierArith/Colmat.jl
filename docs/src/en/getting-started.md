# Getting started

Complete the build described in [Installation](@ref) and run the examples in a new Julia process.

## Computing with ordinary arrays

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

Inputs and results are ordinary `Matrix` / `Vector` values. There is no operation that
converts a matrix to a Colmat-specific type, and Julia still owns the matrix memory.
Julia has specialized paths for small products such as the 2×2 example above.

## Checking the forwarding targets

`BLAS.get_config()` shows the loaded libraries. See [What happens when you load Colmat?](manual/loading.md)
for how to inspect the forwarding target of a specific routine, such as double-precision GEMM.

## Operations that use LAPACK

```jldoctest
julia> using Colmat, LinearAlgebra

julia> A = [4.0 1; 1 3]; b = [1.0, 2.0];

julia> A * (A \ b) ≈ b
true

julia> F = svd(A); F.U * Diagonal(F.S) * F.Vt ≈ A
true
```

These LU and SVD drivers connect to colmat-rs factorizations and solves.
The forwarding boundary is described in [Backends and fallbacks](@ref).
