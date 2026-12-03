# Public API

Colmat exports no names. Matrix computations use Base and `LinearAlgebra`. The package
has four public functions, all for configuration and inspection, which are called with the
`Colmat.` prefix. They are declared with Julia's `public` keyword.

```jldoctest
julia> using Colmat

julia> names(Colmat)
5-element Vector{Symbol}:
 :Colmat
 :backend_library
 :get_num_threads
 :load_backend
 :set_num_threads

julia> Base.isexported(Colmat, :load_backend)
false
```

| Function | Purpose |
|---|---|
| `Colmat.load_backend(; verbose=false)` | Register Colmat's BLAS / LAPACK entry points with LBT (again) |
| `Colmat.backend_library()` | Absolute path of Colmat's shared library |
| `Colmat.get_num_threads()` | Colmat's configured width |
| `Colmat.set_num_threads(n)` | Set Colmat's width |

Everything else in the module, including names that begin with an underscore, is internal
and can change without notice.

## Module

```@docs
Colmat
```

Loading the module runs `Colmat.load_backend()` once per process from `__init__`. The
effects are described in [What happens when you load Colmat?](../manual/loading.md).

## `load_backend`

```@docs
Colmat.load_backend
```

**Signature.** `Colmat.load_backend(; verbose::Bool=false) -> Nothing`

**When to call it.** Ordinary use needs no explicit call. Call it after another BLAS
provider was loaded and took over routines, to select Colmat again.

**Effects.**

- Opens the shared library on the first call and verifies the adapter version.
- Saves the current ILP64 implementations of the LAPACK routines that Colmat delegates
  options to, and for `geevx` also an available LP64 implementation. Entries that Colmat
  already owns are skipped.
- Registers all symbols exported by the library for ILP64 and LP64 with `clear=false`.
  Forwarding targets of other symbols are kept.
- Registers Colmat's thread functions with LBT.
- In the call that first opens the library, sets Colmat's width to
  `BLAS.get_num_threads()`. Later calls keep the current width.

**Keyword.** `verbose=true` is passed to `BLAS.lbt_forward`, which prints diagnostic
output while registering.

**Errors.** An `ErrorException` is thrown when

- the shared library file is missing (run `Pkg.build("Colmat")`),
- the adapter version of the library is not the one this package version expects,
- a required ILP64 fallback routine has no provider (LBT's tables are unchanged in this case),
- LBT registers no symbol for an interface.

**Scope and thread safety.** The registration applies to the whole process. Calls to
`load_backend` are serialized with each other by an internal lock. They are not
synchronized with BLAS / LAPACK calls in progress or with other packages that reconfigure
LBT; call it while no numerical work is running.

**Example.**

```jldoctest
julia> using Colmat, LinearAlgebra

julia> Colmat.load_backend()

julia> interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64;

julia> realpath(BLAS.lbt_find_backing_library("dgemm_", interface).libname) == realpath(Colmat.backend_library())
true
```

## `backend_library`

```@docs
Colmat.backend_library
```

**Signature.** `Colmat.backend_library() -> String`

The path is `deps/usr/lib/libcolmat_blas.<ext>` inside the package directory, with the
platform's shared-library extension. The function only computes the path. It does not
check that the file exists and does not load it, so it is safe to call for diagnostics.

Typical uses are comparing against `lib.libname` entries of `BLAS.get_config()` (apply
`realpath` to both sides) and calling the library's
[native control functions](native-abi.md) with `ccall`.

```jldoctest
julia> using Colmat

julia> path = Colmat.backend_library();

julia> isabspath(path) && isfile(path)
true
```

## `get_num_threads`

```@docs
Colmat.get_num_threads
```

**Signature.** `Colmat.get_num_threads() -> Int`

Returns Colmat's width: the maximum number of participants, including the caller, of one
Colmat operation. The width applies to all operations that use Colmat's thread team, such
as large matrix products and factorizations, not only to matrix multiplication.

The value is Colmat's own. `BLAS.get_num_threads()` reports the largest value among all
loaded libraries and can therefore be larger.

## `set_num_threads`

```@docs
Colmat.set_num_threads
```

**Signature.** `Colmat.set_num_threads(n::Integer) -> Nothing`

Sets Colmat's width for subsequent calls. Other libraries, such as the fallback OpenBLAS,
are not changed; use `BLAS.set_num_threads(n)` to set all libraries together.

**Errors.** `ArgumentError` unless `1 <= n <= typemax(Cint)`.

**Behavior.** Thread teams are created lazily per calling OS thread and replaced when the
width has changed. With a width of 1 all Colmat operations run on the calling thread.
Operations below a size threshold run sequentially for any width. See
[Thread settings](../manual/threading.md).

```jldoctest
julia> using Colmat

julia> saved = Colmat.get_num_threads();

julia> Colmat.set_num_threads(2)

julia> Colmat.get_num_threads()
2

julia> Colmat.set_num_threads(saved)
```

## Related standard functions

Colmat is controlled mostly through `LinearAlgebra.BLAS`.

| Function | Use with Colmat |
|---|---|
| `BLAS.get_config()` | Lists the loaded libraries; Colmat appears once per integer interface |
| `BLAS.lbt_find_backing_library(symbol, interface)` | The library that serves one routine |
| `BLAS.lbt_forwarded_funcs(config, lib)` | The symbols a library serves |
| `BLAS.set_num_threads(n)` / `BLAS.get_num_threads()` | Sets every library whose thread functions LBT knows, including Colmat / reports the maximum |
| `BLAS.lbt_forward(path; clear=true)` | Replaces the whole configuration with another library; call `Colmat.load_backend()` afterwards to add Colmat again |

## Stability

Colmat is in a pre-release state (version 0.2). The four functions above are the supported
interface. The set of registered routines, the delegation rules, and the native control
symbols can change between versions.
