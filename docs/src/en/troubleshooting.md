# Troubleshooting

## The shared library is not found

If `Colmat's BLAS library is missing` appears, build in the target Julia project and
restart Julia.

```julia
using Pkg
Pkg.build("Colmat")
```

If the build fails, check `deps/build.log` and verify that Git and the operating system's
development tools are available. If you use Cargo from your `PATH`, check that it
uses a compatible Rust toolchain.

## The shared library fails to register

`Unsupported Colmat BLAS ABI` means the Julia wrapper and the shared library expect
different adapter versions. Rebuild Colmat and restart Julia. If LBT reports that
it could not register Colmat's symbols, check that the build installed the shared
library for the current checkout and platform.

An error requesting an existing ILP64 backend means a required LAPACK routine is
missing from the previous configuration. Start a fresh standard Julia session or
configure a provider for the required ILP64 LAPACK routines before loading Colmat.
See [How Colmat registers with LBT](developer/loading.md).

## The Rust source commit does not match

The build compares the actual checkout HEAD against `deps/upstream.toml`.
The following commands only inspect the state.

```sh
git -C deps/colmat-rs rev-parse HEAD
git -C deps/colmat-rs status --short
cat deps/upstream.toml
```

If there are local changes, save them and then prepare a clean checkout at the specified
revision. For the procedure for an intentional dependency update, see [Development](@ref).

## OpenBLAS also appears

Multiple libraries appearing in `BLAS.get_config()` is expected because the forwarding
targets for unsupported BLAS and LAPACK routines are retained. You can check the actual
GEMM forwarding target with the method in [What happens when you load Colmat?](manual/loading.md). The display order of
libraries alone does not tell you where each routine runs.

## Returning after another backend was loaded

Stop parallel computation, then call `Colmat.load_backend()`.
[Backends and fallbacks](@ref) explains the scope and ordering of switching.

## Thread counts do not match

`Colmat.get_num_threads()` returns Colmat's configuration value, while
`BLAS.get_num_threads()` returns the largest count reported by loaded backends.
Use `BLAS.set_num_threads(n)` to set every backend with a supported thread setter.
See [Thread settings](@ref) for details.

## An old name is not found

`FaerMatrix`, `FaerScratch`, `FaerTeam`, `with_resource`, and similar names were removed
in 0.2. Use ordinary `Matrix` / `Vector` and `LinearAlgebra`.
See [The 0.2 redesign](@ref) for the policy on the old API.
