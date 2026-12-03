# The 0.2 redesign

Version 0.2 changed Colmat.jl from a Julia binding of Rust matrix types into a BLAS /
LAPACK backend. It is not backward compatible with 0.1.

## What changed

| In 0.1 | From 0.2 |
|---|---|
| Create `FaerMatrix` / `FaerVector` | Use ordinary `Matrix` / `Vector` |
| Call multiplication or `mul!` on the dedicated types | Use the same Base / `LinearAlgebra` functions on ordinary arrays |
| Dedicated factorization functions | `lu`, `qr`, `cholesky`, `svd`, `eigen`, `schur` from `LinearAlgebra` |
| Multiply with a `FaerTeam` | `BLAS.set_num_threads` or `Colmat.set_num_threads` |
| Release Rust handles with `close` / `with_resource` | Nothing to release; Julia owns the arrays |
| Bindings generated with RustCall | A shared library with the BLAS / LAPACK ABI, built with Cargo |
| Sparse, iterative, and NPY functions | Not part of Colmat; choose a Julia package for each task |

The package now has four public functions, all for configuration; see
[Public API](reference/api.md).

## Old material

The feature ledger, the Issue #1 plan, and the reproducers that belonged to the old design
are not part of the current documentation. They remain available in the Git history at
the last commit before the redesign, `ced1e13bf765f18b44e92317bc053b8e212fed4e`.

```sh
git show ced1e13bf765f18b44e92317bc053b8e212fed4e:docs/implementation-status.md
git ls-tree -r --name-only ced1e13bf765f18b44e92317bc053b8e212fed4e docs/reproducers
```

Test counts and dependency revisions in those records describe the old implementation. Do
not use them as statements about the current coverage.
