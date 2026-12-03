# What happens when you load Colmat?

`using Colmat` looks like an ordinary package load, but it changes how the whole Julia
process computes dense linear algebra. This page explains that change from a user's point
of view. The exact sequence in the source code is described for contributors in
[How Colmat registers with LBT](../developer/loading.md).

## Background in brief

[Background: BLAS, LAPACK, ABI, and LBT](concepts.md) explains these terms in detail,
including what an ABI is and why Julia needs LBT. The essentials are:

Julia's `LinearAlgebra` does not implement dense matrix multiplication or factorizations
for floating-point matrices itself. It calls two standard libraries:

- **BLAS** (Basic Linear Algebra Subprograms) for products, triangular solves, and vector
  operations.
- **LAPACK** (Linear Algebra PACKage) for factorizations, linear systems, least squares,
  eigenvalues, and singular values.

Several implementations of these standards exist. Julia ships with OpenBLAS. To make the
implementation exchangeable at run time, Julia calls BLAS and LAPACK through
[libblastrampoline](https://github.com/JuliaLinearAlgebra/libblastrampoline) (LBT). LBT
keeps a table with one entry per routine and forwards each call to the library registered
for that routine.

```text
A * B   →   LinearAlgebra   →   LBT table entry "dgemm"   →   the registered library
```

A library does not have to supply every routine. Entries that it does not replace keep
their previous target. Colmat relies on this.

## What `using Colmat` does

The first `using Colmat` in a process performs four steps.

1. **Open Colmat's shared library.** It was built by `Pkg.build("Colmat")` and is located
   at `Colmat.backend_library()`. Nothing is compiled or downloaded at load time. Colmat
   checks that the library matches the version of the Julia package.
2. **Remember the current provider of some LAPACK routines.** Colmat implements a number
   of LAPACK routines only for their common options and passes the remaining options to
   the library that was registered before. To be able to do that, it records where those
   routines pointed before the switch.
3. **Register Colmat's routines with LBT.** Every routine that Colmat supplies now points
   to Colmat, for both integer interfaces (see below). All other entries are left alone.
4. **Take over the BLAS thread setting.** Colmat adopts the value of
   `BLAS.get_num_threads()` and registers its thread functions with LBT, so that
   `BLAS.set_num_threads` also controls Colmat from then on.

Loading Colmat again in the same process, for example from a second package, does nothing
further, because Julia initializes a module once.

## Before and after

In a standard 64-bit Julia session, the BLAS configuration contains one OpenBLAS entry
before Colmat is loaded and three entries afterwards.

```julia-repl
julia> using LinearAlgebra

julia> BLAS.get_config()
LinearAlgebra.BLAS.LBTConfig
Libraries:
└ [ILP64] libopenblas64_.so

julia> using Colmat

julia> BLAS.get_config()
LinearAlgebra.BLAS.LBTConfig
Libraries:
├ [ILP64] libopenblas64_.so
├ [ILP64] libcolmat_blas.so
└ [ LP64] libcolmat_blas.so
```

The file names depend on the platform. OpenBLAS stays in the list because it still serves
the routines that Colmat does not supply. The order of the list says nothing about which
library runs a particular routine. To find that out, query the routine.

```jldoctest
julia> using Colmat, LinearAlgebra

julia> interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64;

julia> provider = BLAS.lbt_find_backing_library("dgemm_", interface);

julia> realpath(provider.libname) == realpath(Colmat.backend_library())
true
```

`dgemm_` is the symbol of double-precision matrix multiplication. In the same session,
`dgejsv_`, a Jacobi SVD driver that Colmat does not supply, still points to OpenBLAS.

## Two integer interfaces

BLAS and LAPACK routines take integer arguments such as dimensions and pivot indices.
Libraries exist in two variants that differ in the width of these integers:

- **LP64** uses 32-bit integers.
- **ILP64** uses 64-bit integers.

This is independent of the precision of the matrix elements. 64-bit Julia calls the ILP64
variant (`LinearAlgebra.BlasInt == Int64`). LBT keeps a separate table for each variant,
and Colmat registers the same set of routines in both. The LP64 registration matters for
binary libraries in the process that call LP64 BLAS through LBT.

A standard Julia installation loads only an ILP64 OpenBLAS. An LP64 caller therefore has
no provider for the routines that Colmat does not supply unless you load an LP64 library
yourself.

## What changes for your session

- **Dense linear algebra on the four BLAS element types runs in Colmat** wherever Colmat
  supplies the routine. The [guide for linear algebra users](linear-algebra.md) lists this
  by task.
- **Every package in the process is affected.** A package that calls `mul!` or `svd`
  internally uses Colmat as well. The setting is not scoped to a module, a task, or an array.
- **OpenBLAS is still loaded and still used** for routines and options outside Colmat's
  coverage.
- **Thread control stays with `BLAS.set_num_threads`.** See [Thread settings](threading.md).
- **Colmat does not change which method Julia selects.** Computations that do not call
  BLAS or LAPACK, such as those on `BigFloat` arrays, run as before, and Julia's choice of
  sparse solver is unchanged.

## Requirements at load time

Colmat needs an existing ILP64 LAPACK provider when it is loaded, because of step 2. In a
standard 64-bit Julia this is OpenBLAS, and no action is needed. If you have replaced or
removed the default library before loading Colmat and a required routine has no provider,
`using Colmat` stops with an error such as

```text
Colmat GEEVX requires an existing ILP64 expert backend; configure one before loading Colmat.
```

LBT's tables are not modified in that case. See [Troubleshooting](../troubleshooting.md).

## Load order with other BLAS providers

Packages such as MKL.jl, AOCL.jl, or AppleAccelerate.jl also register themselves with LBT
when they are loaded; see
[Other backend packages](concepts.md#Other-backend-packages). The provider that registers
last owns the routines both supply.

- If another provider is loaded **after** Colmat, call `Colmat.load_backend()` to select
  Colmat again. Colmat then records that provider as the target for the options it
  delegates and leaves the provider's other routines in place.
- If another provider is loaded **before** Colmat and offers the required ILP64 LAPACK
  routines, Colmat uses it instead of OpenBLAS for delegated options and unsupplied routines.

Change the configuration before you start concurrent BLAS or LAPACK work. LBT's tables are
shared by all threads, and a call that is in progress during a switch is not protected.

## Undoing the switch

There is no function that removes Colmat's registrations. To return to Julia's default
configuration, start a new Julia session and do not load Colmat. Loading a package that
depends on Colmat loads Colmat as well.

## Summary

| Question | Answer |
|---|---|
| Do I need new types or functions? | No. Use `LinearAlgebra` as before. |
| Which routines move to Colmat? | The 3,116 symbols Colmat registers per integer interface; see [coverage](../reference/coverage.md). |
| What happens to the others? | They keep their previous provider. |
| Is the change local to my module? | No. It applies to the whole process. |
| How do I check one routine? | `BLAS.lbt_find_backing_library(symbol, interface)`. |
| How do I go back? | Start a new session without Colmat. |
