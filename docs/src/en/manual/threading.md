# Thread settings

## Setting Colmat and the fallbacks together

```julia
using Colmat, LinearAlgebra
BLAS.set_num_threads(2)
```

Because Colmat registers its thread-setting function with LBT, this standard API sets
both Colmat and every loaded library that supports thread settings.

## Setting only Colmat

```jldoctest
julia> using Colmat

julia> saved = Colmat.get_num_threads();

julia> Colmat.set_num_threads(2); Colmat.get_num_threads()
2

julia> Colmat.set_num_threads(saved)
```

The initial value is the value of `BLAS.get_num_threads()` at the time `using Colmat` runs.
`Colmat.set_num_threads(n)` accepts integers in `1:typemax(Cint)` and raises
`ArgumentError` for values outside that range.
`Colmat.get_num_threads()` returns Colmat's own setting. Through LBT,
`BLAS.get_num_threads()` returns the largest count reported by the loaded backends.
Changing Colmat alone can therefore change the reported maximum.

```julia
BLAS.set_num_threads(2)    # Colmat and OpenBLAS are both set to 2
Colmat.set_num_threads(3)  # BLAS.get_num_threads() returns 3
Colmat.set_num_threads(1)  # BLAS.get_num_threads() returns 2 from OpenBLAS
```

## Execution width and pools

The setting controls the maximum number of participants, including the caller, for
Colmat operations that use its parallel team. This includes sufficiently large matrix
products and native paths in routines such as LU, Cholesky, and SVD. Many small calls
run sequentially, according to the operation and input size.

Each calling OS thread creates and keeps its own team when it first needs one. The next
parallel call on that thread replaces the team if the configured width has changed.
Width one runs sequentially. If pool creation or team acquisition fails, the operation
also runs sequentially.

When multiple Julia threads call matrix multiplication at the same time, each caller
acquires its own participants. When combining this with outer Julia parallelism, choose
the configuration with Colmat's execution width in mind. Changes take effect on
subsequent calls.
