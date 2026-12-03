# Native control interface

Besides the BLAS, LAPACK, CBLAS, and LAPACKE symbols, `libcolmat_blas` exports ten control
symbols. `src/backend.jl` uses them to configure the library. They are **internal**: the
supported interface is the four functions on the [Public API](api.md) page. This page
documents them for contributors and for diagnostics.

All functions use the C calling convention and take and return plain C values. Integers
written `int` are 32-bit (`Cint`) regardless of the BLAS integer interface.

## Overview

| Symbol | C signature | Used by |
|---|---|---|
| `colmat_blas_abi_version` | `int (void)` | `load_backend` |
| `colmat_blas_last_error` | `int (void)` | Tests, diagnostics |
| `colmat_blas_get_num_threads` | `int (void)` | `Colmat.get_num_threads`, LBT |
| `colmat_blas_set_num_threads` | `void (int n)` | `Colmat.set_num_threads`, LBT |
| `colmat_blas_get_num_threads64_` | `int (void)` | LBT (ILP64 name of the getter) |
| `colmat_blas_set_num_threads64_` | `void (int n)` | LBT (ILP64 name of the setter) |
| `colmat_fallback_set` | `void (int group, int slot, void *function)` | `load_backend` |
| `colmat_fallback_has` | `int (int group, int slot)` | `load_backend` |
| `colmat_lapack_set_expert_fallback` | `void (int id, int bits, void *function)` | `load_backend` |
| `colmat_lapack_has_expert_fallback` | `int (int id, int bits)` | `load_backend` |

The library is opened with `RTLD_LOCAL`, so these names are not visible globally. Look
them up through a handle of the library:

```jldoctest
julia> using Colmat, Libdl

julia> handle = Libdl.dlopen(Colmat.backend_library());

julia> ccall(Libdl.dlsym(handle, :colmat_blas_abi_version), Cint, ())
2
```

## Adapter version

`colmat_blas_abi_version()` returns the version of the contract between the Julia package
and the shared library, currently `2`. `load_backend` refuses a library that reports
another number. The number covers the control symbols and the fallback slot layout. It
does not describe the numerical entry points, which follow the established BLAS / LAPACK
binary conventions.

## Diagnostics

`colmat_blas_last_error()` returns the last diagnostic recorded on the **calling OS
thread** and resets it to zero.

| Value | Meaning |
|---|---|
| `0` | No diagnostic since the last read |
| `> 0` | The position of an invalid argument in the most recent rejected call |
| `-1` | A required saved implementation is not available |
| `-2` | An integer result of a saved implementation does not fit the caller's integer width |

Background: the BLAS standard has no error return. A routine that receives an invalid
argument returns without computing; the reference implementation additionally calls
`xerbla`. Colmat records the argument position instead, so that tests can observe the
rejection. LAPACK routines report errors through their `INFO` argument as the standard
requires; some of them record the same position as well.

The values `-1` and `-2` are diagnostics of Colmat's adapters. They are not LAPACK `INFO`
values.

This mechanism is neither an exception channel nor a memory-safety check. A caller that
passes invalid pointers or wrong buffer sizes causes undefined behavior, as with any BLAS
library.

```jldoctest
julia> using Colmat, Libdl

julia> handle = Libdl.dlopen(Colmat.backend_library());

julia> last_error() = ccall(Libdl.dlsym(handle, :colmat_blas_last_error), Cint, ());

julia> last_error();   # clear any earlier diagnostic

julia> last_error()
0
```

## Thread width

`colmat_blas_set_num_threads(n)` stores `n` as the global width when `n > 0` and ignores
other values. `colmat_blas_get_num_threads()` returns the width. The initial width of a
freshly opened library is 1; `load_backend` sets it on first load.

The variants ending in `64_` are aliases. LBT looks up the registered getter and setter
names with the suffix of each interface it loaded the library for, so both spellings must
exist.

The Julia wrappers add argument validation: `Colmat.set_num_threads` accepts only
`1:typemax(Cint)` and throws for other values instead of ignoring them.

## Fallback slots

`colmat_fallback_set(group, slot, function)` stores a function pointer in the slot of a
fallback group, and `colmat_fallback_has(group, slot)` returns 1 if the slot is non-null
and 0 otherwise. Both ignore a group or slot that is out of range (`has` returns 0).

- `group` is the index into `GROUPS` in `deps/rust/src/lib.rs`, 0 to 12.
- `slot` is the 0-based position of the symbol in the group's symbol list in
  `_FALLBACK_GROUPS` (`src/backend.jl`).
- `function` must be the **ILP64** entry point of that LAPACK routine in another library.
  It must stay valid for as long as Colmat can be called, which in practice means that the
  library providing it must not be unloaded.

The groups and their symbols are listed in
[How Colmat registers with LBT](../developer/loading.md#3.-Save-fallback-entry-points).

Slots are atomic pointers. They can be replaced while other threads compute, but a
consistent configuration is only guaranteed when no numerical call is in progress.

## GEEVX fallbacks

`geevx` has its own table because it keeps implementations of both integer widths.

`colmat_lapack_set_expert_fallback(id, bits, function)` stores the previous `geevx` entry.

- `id`: 0 = `sgeevx`, 1 = `dgeevx`, 2 = `cgeevx`, 3 = `zgeevx`.
- `bits`: 32 for the LP64 entry, 64 for the ILP64 entry.
- An `id` outside 0–3 or another `bits` value is ignored by the setter and makes the
  getter return 0.
- A pointer to one of Colmat's own `geevx` entry points is ignored, so the adapter can
  never call itself.

`colmat_lapack_has_expert_fallback(id, bits)` returns the *effective* availability: for
`bits = 64`, whether an ILP64 entry is saved; for `bits = 32`, whether an LP64 entry **or**
an ILP64 entry is saved, because an LP64 call can be served by the ILP64 implementation
with integer conversion.

## BLAS and LAPACK symbols

The numerical entry points follow the standard ABIs and need no Colmat-specific
documentation:

- Fortran BLAS / LAPACK: `name_` (LP64) and `name_64_` (ILP64), arguments by reference.
- CBLAS: `cblas_name` and `cblas_name64_`, following the OpenBLAS `cblas.h` signatures.
- LAPACKE: `LAPACKE_name` and `LAPACKE_name_work` with their `64_` variants, following
  Reference LAPACK.

[BLAS and LAPACK coverage](coverage.md) and the [routine mapping](evidence.md) list which
of them exist.
