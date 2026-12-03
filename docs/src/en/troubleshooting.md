# Troubleshooting

## Start with these checks

```julia
using Colmat, LinearAlgebra

Colmat.backend_library()          # path of the shared library
isfile(Colmat.backend_library())  # must be true
BLAS.get_config()                 # Colmat should appear for ILP64 and LP64
Colmat.get_num_threads(), BLAS.get_num_threads()
```

To see which library serves one routine for one integer interface:

```julia
BLAS.lbt_find_backing_library("dgetrf_", :ilp64)
```

The result names the library behind the LBT entry. If it is Colmat, Colmat may still
delegate particular options to a saved implementation; see
[Backends and fallbacks](manual/backend.md).

## Build problems

### `Colmat's BLAS library is missing`

The shared library has not been built for this checkout. Build it in the Julia project
that uses Colmat and restart Julia.

```julia
using Pkg
Pkg.build("Colmat")
```

### The build fails

Read `deps/build.log` in the Colmat directory. Common causes:

- Git is not available, or the network is unreachable during the first build.
- Cargo on your `PATH` belongs to a Rust toolchain older than 1.89. Update it, or remove
  it from `PATH` so that the toolchain from RustToolChain.jl is used.
- The operating system's linker or C toolchain is missing.

### `Colmat source is at …; expected …`

The checkout in `deps/colmat-rs` is not at the revision pinned in `deps/upstream.toml`.
Inspect the state with:

```sh
git -C deps/colmat-rs rev-parse HEAD
git -C deps/colmat-rs status --short
cat deps/upstream.toml
```

Check out the pinned revision, or delete `deps/colmat-rs` so that the next build clones
it again. For an intentional update of the pin, see
[Development workflow](development.md#Updating-the-pinned-Rust-source).

### `Colmat source has local changes`

Tracked files in `deps/colmat-rs` were modified. Save the changes elsewhere and restore
the checkout. The build refuses to compile a source tree that differs from the pin.

## Load problems

### `Unsupported Colmat BLAS ABI`

The Julia code and the shared library come from different versions of the package.
Rebuild Colmat and restart Julia.

### `Colmat … requires an existing ILP64 … backend`

Colmat delegates some LAPACK options to the library that was registered before it and
needs that library at load time. The message names the routine group that has no ILP64
provider. In a standard 64-bit Julia session OpenBLAS provides all of them, so this error
indicates a modified BLAS configuration, for example a provider loaded with `clear=true`
that lacks LAPACK, or an LP64-only setup.

LBT's forwarding tables are not changed when this error occurs. If it occurs during
`using Colmat`, start a fresh Julia session in which a complete ILP64 LAPACK provider is
loaded before Colmat. If Colmat is already loaded and a later `Colmat.load_backend()`
fails this way, fix the provider and call `Colmat.load_backend()` again.

### `Could not register Colmat BLAS symbols`

LBT found no symbols in the library for one integer interface. Check that
`Colmat.backend_library()` is the library built for the current checkout and platform, and
rebuild.

## Run-time questions

### OpenBLAS still appears in `BLAS.get_config()`

This is expected. OpenBLAS serves the routines Colmat does not supply and the options
Colmat delegates. The order of the list does not determine which library runs a routine;
query the routine as shown at the top of this page.

### A computation does not seem to use Colmat

Check, in this order:

1. The element type. Only `Float32`, `Float64`, `ComplexF32`, and `ComplexF64` reach BLAS
   and LAPACK.
2. The array type. Sparse matrices and non-strided arrays use other code.
3. The size. Julia computes 2×2 and 3×3 products and short vector norms itself.
4. The routine. Look it up in the
   [guide for linear algebra users](manual/linear-algebra.md) or query LBT.

### Results differ slightly from OpenBLAS

Differences of the order of rounding error, and different signs or phases of eigenvectors
and singular vectors, are expected between backends. See
[What can differ numerically](manual/linear-algebra.md#What-can-differ-numerically).
If a result is wrong beyond that, please open an issue with the matrix, the call, and the
output of `BLAS.get_config()`.

### Another backend took over after I loaded it

The provider that registers last owns the routines. Stop concurrent numerical work and
call `Colmat.load_backend()`.

### Thread counts do not match

`Colmat.get_num_threads()` returns Colmat's width. `BLAS.get_num_threads()` returns the
largest value among all loaded libraries. Use `BLAS.set_num_threads(n)` to set all of
them; see [Thread settings](manual/threading.md).

### The machine is oversubscribed

Each Julia thread that calls BLAS uses its own Colmat team. Lower the width with
`BLAS.set_num_threads` when you parallelize an outer loop with Julia threads.

### How do I go back to OpenBLAS?

Start a new Julia session without loading Colmat. There is no unload function.

### `FaerMatrix` or another old name is not defined

`FaerMatrix`, `FaerScratch`, `FaerTeam`, `with_resource`, and similar names were removed in
version 0.2. Use ordinary arrays and `LinearAlgebra`; see [The 0.2 redesign](migration.md).
