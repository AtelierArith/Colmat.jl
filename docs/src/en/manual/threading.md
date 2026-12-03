# Thread settings

Colmat has its own thread configuration, called its *width*: the maximum number of
participants, including the calling thread, that one Colmat operation may use. The width
is connected to Julia's standard BLAS thread functions.

## The standard way

```julia
using Colmat, LinearAlgebra
BLAS.set_num_threads(4)
```

Colmat registers its thread functions with LBT when it is loaded. `BLAS.set_num_threads(n)`
therefore sets Colmat **and** every other loaded library that supports thread control,
such as the OpenBLAS that serves the fallback routines. This is the recommended interface.

## The initial value

At the first load, Colmat adopts the value that `BLAS.get_num_threads()` reports at that
moment. Loading Colmat does not silently reduce or raise the thread count you had before.
A later `Colmat.load_backend()` leaves Colmat's width unchanged.

## Setting only Colmat

```jldoctest
julia> using Colmat

julia> saved = Colmat.get_num_threads();

julia> Colmat.set_num_threads(2); Colmat.get_num_threads()
2

julia> Colmat.set_num_threads(saved)
```

`Colmat.set_num_threads(n)` accepts integers in `1:typemax(Cint)` and throws an
`ArgumentError` otherwise. It does not touch the other libraries.

```jldoctest
julia> using Colmat

julia> Colmat.set_num_threads(0)
ERROR: ArgumentError: thread count must be in 1:2147483647
[...]
```

## Reading the values

`Colmat.get_num_threads()` returns Colmat's width. `BLAS.get_num_threads()` asks every
loaded library and returns the largest value. The two can therefore differ.

```julia
BLAS.set_num_threads(2)    # Colmat and OpenBLAS are both set to 2
Colmat.set_num_threads(3)  # BLAS.get_num_threads() now returns 3
Colmat.set_num_threads(1)  # BLAS.get_num_threads() returns 2, reported by OpenBLAS
```

## How Colmat uses the width

- **Small problems run sequentially.** Entering the thread team has a fixed cost, so many
  operations have a work threshold below which they run on the calling thread regardless
  of the width. For example, a real matrix product of two 64×64 matrices is below the
  threshold, and a 128×128 product may use the team when the width is larger than one.
  The thresholds are tuned per operation (matrix product, LU, Cholesky, triangular solve,
  QR, SVD, and eigenvalue solvers). Not every operation has one; matrix–vector products,
  for example, request the team directly.
- **Width one is strictly sequential.** A calling thread also releases the team it kept
  from an earlier, wider setting the next time it runs a Colmat operation that would use
  the team.
- **Each calling thread has its own team.** A team is created the first time a thread needs
  one and is kept for later calls. If the width has changed, the team is replaced at that
  thread's next parallel call.
- **Failure to create a team is not an error.** The operation then runs sequentially.
- **The setting takes effect for subsequent calls.**

Colmat's worker threads are operating-system threads managed by the Rust library. They
are separate from Julia's threads (`Threads.nthreads()`) and are named `colmat-blas-<i>`
in system tools.

## Combining with Julia threads

When several Julia tasks on different threads call BLAS or LAPACK at the same time, each
calling thread uses its own team of up to `width` participants. With `Threads.nthreads()`
callers, up to `Threads.nthreads() × width` threads can be busy. To avoid oversubscription
when the outer loop is already parallel, reduce the width:

```julia
BLAS.set_num_threads(1)
Threads.@threads for i in 1:n
    results[i] = svdvals(matrices[i])
end
```

Conversely, for one large factorization at a time, set the width to the number of cores
you want to use.

## Routines on the fallback backend

A routine that is not registered by Colmat, or an option that Colmat delegates, runs with
the thread setting of the library that executes it. `BLAS.set_num_threads` keeps the
settings consistent; `Colmat.set_num_threads` changes only Colmat.
