# Installation

Colmat.jl is built from source. The build compiles a Rust shared library once; loading
the package afterwards does not compile or download anything.

## Requirements

| Requirement | Notes |
|---|---|
| Julia 1.13 | The package and its `LinearAlgebra` compatibility bound target 1.13. |
| Git | The build clones the pinned Rust source. |
| Rust 1.89 or later | Cargo on your `PATH` is used when present. Otherwise [RustToolChain.jl](https://github.com/AtelierArith/RustToolChain.jl) provides a toolchain on supported platforms. |
| Native linking tools | The compiler and linker your operating system normally provides for building native code. |
| Network access | Needed for the first build, to fetch the Rust source and Cargo dependencies. |

Continuous integration builds and tests on Linux and macOS.

## Building from a checkout

Run the following from the repository root.

```sh
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.build("Colmat")'
julia --project examples/poc.jl
```

The second command runs a small example and prints the BLAS configuration.

To use the checkout from another Julia project, add it there as a development package and
build it.

```julia
using Pkg
Pkg.develop(path="/absolute/path/to/Colmat.jl")
Pkg.build("Colmat")
```

Then start a new Julia process and run `using Colmat, LinearAlgebra`.

## Checking the installation

`Colmat.backend_library()` returns the path of the shared library that the build
installed. After loading, the library appears in the BLAS configuration for both integer
interfaces.

```jldoctest
julia> using Colmat, LinearAlgebra

julia> isfile(Colmat.backend_library())
true

julia> own = realpath(Colmat.backend_library());

julia> sort([lib.interface for lib in BLAS.get_config().loaded_libs if realpath(lib.libname) == own])
2-element Vector{Symbol}:
 :ilp64
 :lp64
```

## What the build does

`deps/build.jl` performs these steps in order.

1. If `deps/colmat-rs` is absent, clone the repository named in `deps/upstream.toml` and
   check out the pinned revision.
2. Stop unless the checkout's `HEAD` equals that revision and its tracked files are unmodified.
3. Run `cargo build --release --locked` for the crate in `deps/rust`.
4. Copy the result to `deps/usr/lib/libcolmat_blas.<ext>`, where `<ext>` is the platform's
   shared-library extension.

The Rust source revision is pinned by `deps/upstream.toml` and the Cargo dependencies by
`deps/rust/Cargo.lock`. A build never moves to a newer upstream commit on its own.
The build ignores `RUSTC_WRAPPER` and `RUSTC_WORKSPACE_WRAPPER` so that a wrapper from your
Cargo configuration cannot interfere.

The Julia packages needed only by the build script are declared in `deps/Project.toml`.
Colmat itself depends only on the standard libraries `LinearAlgebra` and `Libdl`.

## Rebuilding

Run `Pkg.build("Colmat")` again after updating the checkout, then restart Julia. A running
Julia process keeps using the library it opened when Colmat was first loaded.

If the build or the first load fails, see [Troubleshooting](troubleshooting.md).
