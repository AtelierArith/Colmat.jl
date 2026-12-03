# How Colmat registers with LBT

This page follows `Colmat.load_backend()` through `src/backend.jl` step by step. The
user-level description is in [What happens when you load Colmat?](../manual/loading.md).

## LBT in brief

[libblastrampoline](https://github.com/JuliaLinearAlgebra/libblastrampoline) (LBT) exports
the BLAS, LAPACK, CBLAS, and LAPACKE symbols that `LinearAlgebra` calls. Behind each
symbol it keeps a forwarding pointer per integer interface (LP64 and ILP64). Julia exposes
the functions used here:

| Function | Purpose |
|---|---|
| `BLAS.lbt_forward(path; clear, suffix_hint, verbose)` | Point every symbol that the library at `path` exports to that library |
| `BLAS.lbt_get_config()` | Snapshot of the loaded libraries and their forwarded symbols |
| `BLAS.lbt_find_backing_library(symbol, interface; config)` | The library that currently serves a symbol |
| `BLAS.lbt_get_forward(symbol, interface)` | The current function pointer of a symbol |
| `lbt_register_thread_interface(getter, setter)` (C function) | Names of the thread functions LBT calls in every loaded library |

## The sequence

`__init__` calls `load_backend()`. Everything below runs while holding
`_configuration_lock`, a `ReentrantLock` that serializes Colmat's own configuration calls.

### 1. Locate and open the library

`backend_library()` is `deps/usr/lib/libcolmat_blas.<dlext>` relative to the package
source. If the file does not exist, `load_backend` throws an error that asks for
`Pkg.build("Colmat")`.

On the first call the library is opened with `Libdl.dlopen(path, RTLD_LAZY | RTLD_LOCAL)`
and the handle is cached in `_handle`. `RTLD_LOCAL` keeps Colmat's symbols out of the
global namespace, so that they are reached only through LBT or through explicit lookups.

### 2. Check the adapter version

`colmat_blas_abi_version()` must return `2`. The number changes when the contract between
`src/backend.jl` and the shared library changes, for example the fallback group layout.
A mismatch means that the library was built from a different version of the package.

### 3. Save fallback entry points

`_forward_to_colmat` takes one snapshot of the LBT configuration and saves pointers
*before* it changes any forwarding entry. Otherwise the previous implementation would no
longer be reachable.

**GEEVX** (`_install_geevx_fallbacks!`). For each scalar type (`s`, `d`, `c`, `z` with ids
0–3) and each interface, if the current provider of `?geevx_` is a library other than
Colmat, its pointer is passed to `colmat_lapack_set_expert_fallback(id, bits, pointer)`
with `bits` 32 or 64. Afterwards `colmat_lapack_has_expert_fallback(id, 64)` must be true
for all four types; otherwise an error is thrown. An LP64 original is optional: without
one, the adapter converts integers and calls the saved ILP64 implementation.

**The fallback groups** (`_install_fallbacks!`). `_FALLBACK_GROUPS` lists 13 groups. For
every symbol of a group, if the current ILP64 provider is a library other than Colmat, its
pointer is passed to `colmat_fallback_set(group, slot, pointer)`. Then
`colmat_fallback_has(group, slot)` must be true; otherwise an error names the group.

| Group | Name in `lib.rs` | Symbols (four types unless noted) |
|---|---|---|
| 0 | `GGEVX` | `ggevx` |
| 1 | `TRIDIAGONAL` | `steqr`, `sterf`\*, `stevd`\*, `pteqr`, `stedc`, `stevr`\*, `stevx`\*, `stemr` |
| 2 | `SELFADJOINT_GV` | `sygv` / `hegv`, `sygvd` / `hegvd`, `sygvx` / `hegvx` |
| 3 | `ADVANCED_SVD` | `gesvdx`, `gesvdq` |
| 4 | `SELFADJOINT_VX` | `syevx` / `heevx` |
| 5 | `SELFADJOINT_VR` | `syevr` / `heevr` |
| 6 | `TRIANGULAR_PRODUCT` | `clauum`, `zlauum`, `clauu2`, `zlauu2` |
| 7 | `STRUCTURED_EVD` | `sbevx` / `hbevx`, `spevx` / `hpevx` |
| 8 | `QZ_REORDER` | `tgsen`, `ggesx` |
| 9 | `STRUCTURED_GV` | `spgv`, `spgvd`, `spgvx`, `sbgst`, `sbgv`, `sbgvd`, `sbgvx` and the Hermitian `hp…` / `hb…` counterparts |
| 10 | `SCHUR_VECTORS` | `trevc`, `trevc3` |
| 11 | `BDSDC` | `sbdsdc`, `dbdsdc` |
| 12 | `SCHUR_EXPERT` | `trsen`, `geesx` |

\* real types only.

The slot id of a symbol is its 0-based position in the flattened `symbols` tuple of its
group. The group number indexes `GROUPS` in `deps/rust/src/lib.rs`, and each Rust adapter
interprets the slot ids of its own group. These three places must stay in step.

Two properties follow from the "other than Colmat" condition:

- Calling `load_backend()` again while Colmat owns a symbol keeps the pointer saved
  earlier. Colmat never saves a pointer to itself.
- If another provider has taken over a symbol in the meantime, its pointer replaces the
  saved one. Delegated options then run in that provider.

If a required fallback is missing, the error is thrown before `lbt_forward` is called.
LBT's tables are then unchanged, but the library stays open and slots filled so far stay
filled.

### 4. Forward both interfaces

```julia
for suffix in ("64_", "")
    count = BLAS.lbt_forward(path; clear=false, suffix_hint=suffix, verbose)
    count > 0 || error(...)
end
```

- `clear=false` keeps every entry that Colmat's library does not export. A complete BLAS
  provider would typically use `clear=true`; Colmat must not, because it depends on the
  entries of the previous backend.
- The suffix selects the interface. LBT appends it to the complete Fortran name including
  the trailing underscore, so the ILP64 symbol of `dgemm_` is `dgemm_64_`. ILP64 is
  registered first, then LP64.
- Each call must forward at least one symbol. A doctest on the
  [coverage page](../reference/coverage.md) checks the expected number, 3,116 per
  interface, and `test/lbt_inventory.jl` compares the recorded registrations with the live
  tables symbol by symbol.

### 5. Connect the thread functions

On the first load only, `BLAS.get_num_threads()` is read at this point, after the forwards
and before Colmat's thread functions are registered. The value therefore reflects the
libraries that were loaded before Colmat.

`lbt_register_thread_interface("colmat_blas_get_num_threads", "colmat_blas_set_num_threads")`
then tells LBT the names of Colmat's getter and setter. LBT appends the interface suffix
when it looks them up, which is why the library also exports
`colmat_blas_get_num_threads64_` and `colmat_blas_set_num_threads64_`.

Finally the saved value is applied with `colmat_blas_set_num_threads`. The Rust default is
a width of 1, so skipping this step would make a freshly loaded Colmat sequential.

"First load" means that `_handle` was null when `load_backend` was entered. A later call
does not touch the width. This also applies to a retry after a first attempt that failed
after opening the library: the retry does not adopt the BLAS thread count and keeps the
width that the open library currently has, which is initially 1.

## Two ways a call reaches another backend

| Situation | Path |
|---|---|
| Colmat does not export the routine | LBT → previous target of that routine and interface. Colmat is not involved. |
| Colmat exports the routine and the adapter needs another implementation for an option | LBT → Colmat adapter → saved function pointer |

The saved pointer bypasses LBT. This is necessary because the LBT entry of that routine
now points to Colmat itself.

For example, `geevx` enters Colmat for every `SENSE` value. Colmat computes `SENSE='N'`
natively and calls the saved implementation for `'E'`, `'V'`, and `'B'`. For an LP64
caller without a saved LP64 implementation, the adapter converts the integer arguments,
the integer workspace, and the integer results for the saved ILP64 implementation. If an
integer result does not fit the caller's 32-bit integers, the call records diagnostic `-2`
for `colmat_blas_last_error`.

## Concurrency

`_configuration_lock` protects Colmat's own state: the handle, the slot updates, and the
order of the two forwards. It does not protect LBT's tables against other packages, and it
does not wait for numerical calls that are in progress. The slots are atomic pointers, so
a concurrent numerical call reads either the old or the new pointer, but a caller that is
switched between backends in the middle of a sequence of related calls (for example a
factorization followed by a solve) may combine results from two libraries. Reconfigure
only while no BLAS or LAPACK work is running.

## Reading the result

```jldoctest
julia> using Colmat, LinearAlgebra

julia> cfg = BLAS.lbt_get_config();

julia> own = realpath(Colmat.backend_library());

julia> sort([lib.interface for lib in cfg.loaded_libs if realpath(lib.libname) == own])
2-element Vector{Symbol}:
 :ilp64
 :lp64

julia> using Libdl

julia> handle = Libdl.dlopen(Colmat.backend_library());

julia> ccall(Libdl.dlsym(handle, :colmat_blas_abi_version), Cint, ())
2
```

`Colmat.load_backend(verbose=true)` passes `verbose` to `lbt_forward`, which then prints
the symbols it processes.
