# Background: BLAS, LAPACK, ABI, and LBT

This page explains the terms that the rest of the manual uses: what BLAS and LAPACK are,
what an ABI is, why Julia needs libblastrampoline (LBT), and which other backend packages
exist besides Colmat (MKL.jl, AOCL.jl, AppleAccelerate.jl, BLISBLAS.jl, PureBLAS.jl). You can use Colmat without reading it, but it makes the other pages
easier to follow.

## BLAS and LAPACK are specifications

BLAS (Basic Linear Algebra Subprograms) and LAPACK (Linear Algebra PACKage) are, first of
all, lists of routines with agreed names and meanings.

- BLAS defines building blocks: vector operations (Level 1), matrix–vector operations
  (Level 2), and matrix–matrix operations (Level 3). `dgemm` is the double-precision
  general matrix product.
- LAPACK defines the algorithms built on them: factorizations, linear systems, least
  squares, eigenvalues, and singular values. `dgetrf` is the double-precision LU
  factorization.

The first letter of a name gives the element type: `s` (`Float32`), `d` (`Float64`), `c`
(`ComplexF32`), `z` (`ComplexF64`).

Many libraries implement these lists: the reference implementation (Netlib), OpenBLAS,
Intel oneMKL, Apple Accelerate, AMD AOCL, BLIS, and others. They differ in speed, threading,
and supported hardware, but a program written against the standard names can use any of
them. Julia ships with OpenBLAS, and Colmat is one more implementation, written in Rust.

## API and ABI

Two kinds of agreement make this exchangeability possible.

An **API** (application programming interface) is an agreement at the level of source
code: which functions exist, what arguments they take, and what they compute. `mul!(C, A, B)`
in Julia is an API. So is "`dgemm` takes two transpose flags, three dimensions, a scalar,
a matrix, …".

An **ABI** (application binary interface) is the same agreement at the level of compiled
machine code. A compiled program does not contain "call matrix multiplication". It
contains "jump to the address of the symbol named `dgemm_`, with the first argument in
this register as a pointer to one byte, the second …". For two separately compiled pieces
of code to work together, they must agree on every such detail:

| Part of the ABI | For BLAS / LAPACK |
|---|---|
| Symbol name | `dgemm_` (Fortran name, lower case, trailing underscore) |
| How arguments are passed | Every argument by reference (a pointer), following the Fortran convention |
| Width of integers | 32-bit (LP64) or 64-bit (ILP64) for dimensions, increments, pivots, `INFO` |
| Layout of arrays | Column-major storage with a "leading dimension" for each matrix |
| Layout of scalars | `Float64` as 8 bytes; complex numbers as two adjacent reals |
| How results are returned | In registers for real functions; complex function results differ between compilers |
| Character arguments | A pointer to one character, plus hidden string-length arguments in some compilers |

An API mismatch is usually caught when a program is compiled. An ABI mismatch usually is
not: the program runs and reads the wrong bytes. If a caller passes 64-bit integers to a
library that expects 32-bit integers, the call may even appear to work for small values
and then misread arrays, return wrong results, or corrupt memory. This is why the ABI
matters so much for a library that is swapped in at run time, and why most of Colmat's
tests call each routine through its exact binary signature.

### Seeing the ABI from Julia

`LinearAlgebra` hides the ABI behind functions such as `dot`. Calling the routine directly
shows what is underneath. The following computes a dot product through the Fortran BLAS
ABI: the symbol `ddot_` (with the suffix of the integer interface in use), all arguments
passed by reference, and integers of type `BlasInt`.

```jldoctest
julia> using Colmat, LinearAlgebra

julia> using LinearAlgebra: BlasInt

julia> x = [1.0, 2.0, 3.0]; y = [4.0, 5.0, 6.0];

julia> ccall((BLAS.@blasfunc(ddot_), BLAS.libblastrampoline), Float64,
             (Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt}),
             length(x), x, 1, y, 1)
32.0

julia> dot(x, y)
32.0
```

Both calls end in the same machine code inside Colmat. Colmat's job is to provide
functions that honor this binary contract exactly, for every routine it registers.

### LP64 and ILP64

The most important ABI variant is the integer width.

- **LP64** libraries use 32-bit integers. A dimension cannot exceed 2³¹ − 1.
- **ILP64** libraries use 64-bit integers. 64-bit Julia uses this variant
  (`LinearAlgebra.BlasInt == Int64`).

The two variants of a routine take the same arguments in source code but are incompatible
in machine code. To let both exist in one process, ILP64 symbols carry a suffix: Julia's
convention is `dgemm_64_` next to the LP64 `dgemm_`. Colmat exports both.

### Fortran, CBLAS, and LAPACKE interfaces

The same routines are also available through C-style interfaces, which are separate ABIs
with their own symbols:

- **CBLAS** (`cblas_dgemm`): scalars by value, an explicit row-major / column-major
  argument, and enum constants instead of characters.
- **LAPACKE** (`LAPACKE_dgetrf`): a C interface to LAPACK with layout arguments and
  automatic workspace handling.

Colmat registers Fortran, CBLAS, and LAPACKE symbols, for both integer widths.

## Why Julia uses libblastrampoline

### The problem

`LinearAlgebra` is compiled code that calls BLAS and LAPACK symbols. If it were linked
directly to OpenBLAS, the address behind `dgemm_64_` would be fixed when Julia is built.
Using another library would then require rebuilding Julia or its system image, and every
binary package that calls BLAS would have to be built against the same library. Julia
worked this way before version 1.7.

There are further obstacles to exchanging libraries directly:

- Libraries use different symbol names for ILP64 (`dgemm_64_`, `dgemm64_`, or an unsuffixed
  name in a separate library file).
- Libraries differ in how complex function results are returned and in other compiler
  conventions.
- A library may implement only part of the standard, for example BLAS without LAPACK.
- Each library has its own function for setting the number of threads.

### The solution

[libblastrampoline](https://github.com/JuliaLinearAlgebra/libblastrampoline) (LBT) is a
small library that exports every BLAS, LAPACK, CBLAS, and LAPACKE symbol but implements
none of them. Each exported symbol is a *trampoline*: a jump through a table entry that
holds the address of the real implementation. `LinearAlgebra` and binary packages link
only to LBT.

```text
        compile time                         run time
LinearAlgebra  ──links to──▶  LBT:  dgemm_64_  ──table entry──▶  OpenBLAS, or Colmat, or MKL, …
```

Because the table can be rewritten while the program runs, LBT provides:

| Feature | What it enables |
|---|---|
| Run-time switching | `using MKL` or `using Colmat` changes the backend without rebuilding anything |
| One entry per symbol | A backend may supply only some routines; the others keep their previous target. Colmat depends on this |
| Separate LP64 and ILP64 tables | Callers of either integer width work in the same process |
| ABI adaptation | LBT detects a library's symbol suffix and conventions when loading it and compensates for known differences |
| Unified thread control | `BLAS.set_num_threads` calls the thread functions of the loaded libraries that LBT knows about |
| Introspection | `BLAS.get_config()` and `BLAS.lbt_find_backing_library` show what is loaded and who serves a symbol |

The cost is one indirect jump per call, which is negligible next to the work of a BLAS or
LAPACK routine.

Colmat uses these features in a specific way. It registers its symbols without clearing
the table, so that routines it does not supply still reach the previous backend, and it
reads the table before changing it, so that it can call the previous implementation of a
routine for options it does not handle itself.
[What happens when you load Colmat?](loading.md) describes this.

## Other backend packages

Colmat is one of several Julia packages that register a BLAS / LAPACK implementation with
LBT. They all work the same way from the user's side: load the package, and
`LinearAlgebra` uses the new library.

| Package | Library | Supplies | Platforms |
|---|---|---|---|
| (default) | [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS) | BLAS and LAPACK | Bundled with standard Julia builds |
| [MKL.jl](https://github.com/JuliaLinearAlgebra/MKL.jl) | Intel oneMKL | BLAS and LAPACK | Platforms with oneMKL binaries (x86) |
| [AppleAccelerate.jl](https://github.com/JuliaLinearAlgebra/AppleAccelerate.jl) | Apple Accelerate | BLAS and LAPACK; keeps existing targets for symbols Accelerate lacks | macOS (13.4 or later for ILP64) |
| [AOCL.jl](https://github.com/JuliaLinearAlgebra/AOCL.jl) | AMD Optimizing CPU Libraries (BLIS and libFLAME) | BLAS and LAPACK | Platforms with AOCL binaries (Linux x86-64) |
| [BLISBLAS.jl](https://github.com/JuliaLinearAlgebra/BLISBLAS.jl) | BLIS, with a separate LAPACK library | BLAS from BLIS and LAPACK from the accompanying library | Platforms with BLIS binaries |
| [PureBLAS.jl](https://github.com/el-oso/PureBLAS.jl) | None: the routines are written in Julia | BLAS and LAPACK, after an explicit `PureBLAS.activate()` | Julia 1.13; not in the General registry |
| Colmat.jl | colmat-rs (Rust) | A large subset of BLAS and LAPACK; the rest stays on the previous backend | Linux and macOS are tested |

```julia
using MKL              # Intel oneMKL
using AppleAccelerate  # Apple Accelerate
using AOCL             # AMD AOCL
using Colmat           # colmat-rs

using PureBLAS         # pure Julia; loading alone changes nothing
PureBLAS.activate()    # route BLAS / LAPACK to PureBLAS
```

Which one is fastest depends on the processor, the routine, the matrix size, and the
thread count. The vendor libraries are tuned for their own hardware. Check the
documentation of each package for its requirements and thread settings. The statements
in this table describe the package versions current when this page was written; some
libraries need their own thread configuration in addition to `BLAS.set_num_threads`.

### PureBLAS.jl

[PureBLAS.jl](https://github.com/el-oso/PureBLAS.jl) is the closest relative of Colmat in
spirit: both replace the default library with an implementation in a modern language
instead of wrapping a vendor library. PureBLAS.jl implements BLAS and LAPACK in Julia
itself; the existing libraries stay loaded while it is active. It can also be built as a
shared library for programs in other languages. The following describes version 0.1.2.

| | PureBLAS.jl | Colmat.jl |
|---|---|---|
| Implementation | Julia | Rust (colmat-rs), built into a shared library |
| Activation | Explicit: `PureBLAS.activate()`. `PureBLAS.deactivate()` clears LBT's table and reloads the libraries that were loaded when PureBLAS.jl was imported | Automatic on `using Colmat` |
| Registration with LBT | Individual function pointers into the running Julia process (`lbt_set_forward`), ILP64 only | A shared library forwarded with `lbt_forward`, LP64 and ILP64 |
| Visible in `BLAS.get_config()` | No; the originally loaded library is still listed. Use `PureBLAS.is_active()` | Yes, one entry per integer interface |
| Thread control | `PureBLAS.set_num_threads(n)`, using Julia threads; `BLAS.set_num_threads` does not reach it | `BLAS.set_num_threads(n)` or `Colmat.set_num_threads(n)`; Colmat's own threads |
| Direct use | Also callable as ordinary Julia functions (`PureBLAS.gemm!`), which accept generic element types | Only through the BLAS / LAPACK ABI |

PureBLAS.jl does not appear in `BLAS.get_config()`, and
`BLAS.lbt_find_backing_library` returns `nothing` for a symbol that PureBLAS.jl serves,
because no library file stands behind it. Use PureBLAS's own status functions to see what
is active. The repository's `benchmarks/backends` directory includes PureBLAS.jl among the
compared backends.

### How Colmat differs

- **Implementation language.** Colmat's kernels are written in Rust (colmat-rs) and built
  from source by `Pkg.build`. MKL.jl, AOCL.jl, AppleAccelerate.jl, and BLISBLAS.jl use
  prebuilt vendor or C / Fortran libraries, and PureBLAS.jl is written in Julia.
- **Partial coverage by design.** MKL.jl, AOCL.jl, and BLISBLAS.jl clear LBT's table when
  they are loaded and install a complete BLAS / LAPACK. Colmat replaces only the symbols
  it supplies and keeps the rest. AppleAccelerate.jl also keeps existing targets by
  default, for the few symbols that Accelerate lacks.
- **Delegation inside a routine.** For some LAPACK routines Colmat computes the common
  options itself and passes rarely used options to the previous backend. A complete
  provider has no need for this.

### Using Colmat together with another backend

The provider that registers last owns the symbols that both supply.

```julia
using MKL      # MKL becomes the backend for everything
using Colmat   # Colmat takes the routines it supplies; MKL keeps the others
```

In this order, MKL also serves as the "previous backend" for the routines and options that
Colmat does not handle. In the opposite order, MKL.jl clears the table, including Colmat's
entries, and `Colmat.load_backend()` selects Colmat again.

Colmat's test suite runs against Julia's default OpenBLAS configuration. Combinations with
other providers use the same mechanism but are not part of the tested configurations, and
Colmat requires an ILP64 LAPACK from the previous backend at load time; see
[Requirements at load time](loading.md#Requirements-at-load-time). The repository's
`benchmarks/` directory compares the backends in separate processes, one backend per
process.

## Where to go next

- [What happens when you load Colmat?](loading.md) applies these concepts to `using Colmat`.
- [Guide for linear algebra users](linear-algebra.md) lists the routines by task.
- [Backends and fallbacks](backend.md) explains partial coverage and delegation in detail.
