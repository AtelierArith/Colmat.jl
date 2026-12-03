# Tests and execution evidence

Colmat's tests answer three separate questions, and the documentation keeps them apart:

| Question | Where it is answered |
|---|---|
| Is the symbol registered with LBT for an interface? | `adapter_lp64` / `adapter_ilp64` in the symbol inventory, checked against the live tables by `test/lbt_inventory.jl` |
| Was the entry point actually called through its exact C signature, with a correct result? | The ABI execution evidence recorded by the full test suite |
| Does the high-level Julia API reach Colmat and succeed? | The measured mapping produced by `test/support_matrix.jl` |

## Running the tests

```sh
# Rust unit tests
cargo test --manifest-path deps/rust/Cargo.toml --locked

# Inventory and evidence validation (Python 3.11 or later)
python3 -m unittest discover -s docs/tests -v

# Julia tests
julia --project -e 'using Pkg; Pkg.test()'
```

Useful variations of the Julia run:

```sh
julia --project -e 'using Pkg; Pkg.test(; test_args=["--list"])'              # list the groups
julia --project -e 'using Pkg; Pkg.test(; test_args=["structured_lapack"])'   # one group
julia --project -e 'using Pkg; Pkg.test(; test_args=["--jobs=2"])'            # limit workers
COLMAT_TEST_SERIAL=true julia --project -e 'using Pkg; Pkg.test()'            # one process
```

## Structure of the Julia suite

`test/runtests.jl` loads the evidence recorder and then either runs everything in one
process (`COLMAT_TEST_SERIAL=true`, through `test/suite.jl`) or starts
`test/parallel_suite.jl`.

The parallel runner uses ParallelTestRunner.jl with four groups, each a file in
`test/groups/`:

| Group | Main contents |
|---|---|
| `blas_and_dense_lapacke` | The public API (`test/backend.jl`), Fortran BLAS, CBLAS, and the LAPACKE entries of the dense drivers |
| `structured_lapack` | Further LAPACKE families, band / packed / tridiagonal storage, and auxiliary routines |
| `orthogonal_and_factorizations` | QR, LQ, and least-squares families, direct ABI tests of the factorizations, and the guard-page tests |
| `eigen_schur_and_conformance` | Hessenberg, Schur, and QZ routines, Bunch–Kaufman, generalized and tridiagonal eigenproblems, the inventory check, the measured mapping, and Julia's own `LinearAlgebra` BLAS and LAPACK tests |

The grouping balances run time; it is not a strict classification. To find where a test
file runs, search for its name in `test/groups/`.

By default up to four worker processes run. Every worker is a separate Julia process with
its own LBT configuration, so groups in different workers cannot disturb each other. A
worker can run more than one group; the group setup then calls `Colmat.load_backend()`
again. Before loading Colmat, each worker records the original pointers of
two routines that stay on the previous backend (`drotm_` and `dggsvd3_`), which the tests
use to check that unregistered routines keep their target.

The parallel workers call `BLAS.set_num_threads(1)` after loading Colmat. Thread behavior
is covered by dedicated tests that set the width themselves.

## What the tests check

- Forwarding targets for LP64 and ILP64.
- Numerical results against references that do not call the routine under test: scalar
  loops, defining identities, and residuals.
- Storage contracts: transposes and conjugation, padded leading dimensions, negative
  increments, zero coefficients, empty arrays, unreferenced triangles.
- Workspace queries and minimum workspaces.
- Delegated options and the integer conversion for LP64 callers.
- Guard-page tests that detect reads or writes outside the caller's buffers
  (`test/abi_guard_pages.jl`).
- Julia's own `LinearAlgebra` test files `test/blas.jl` and `test/lapack.jl` of the
  standard library, run under the Colmat configuration. Colmat's registration is restored
  between the two, because the BLAS tests modify LBT.
- The public API and thread functions (`test/backend.jl`).

## ABI execution evidence

`test/abi_execution_evidence.jl` wraps the inclusion of test files and rewrites their
`ccall` expressions. A `ccall` whose first argument is a function pointer obtained at run
time (for example from `Libdl.dlsym` or `BLAS.lbt_get_forward`) is recorded after it
returns, together with the symbols that the pointer resolves to, the integer interface,
and the argument and return types. The static form `ccall((:name, library), …)` is not
recorded. At the end of a complete run it verifies
that every registered LAPACK, CBLAS, and LAPACKE entry in scope was called with an
acceptable signature, and writes `test-output/abi-execution.toml`.

The artifact identifies exactly what was tested. It contains the repository revision, the
colmat-rs revision, SHA-256 digests of the shared library, of `Manifest.toml`, and of every
hashed source file, and the digest of the registration columns of the inventory. The hashed
sources are

- all `.jl` files under `src/`,
- all `.jl` and `.c` files under `test/`,
- all `.rs` files under `deps/rust/src/`,
- `Project.toml`, `test/Project.toml`, `deps/upstream.toml`, `deps/build.jl`,
  `deps/rust/Cargo.toml`, and `deps/rust/Cargo.lock`.

Files under `docs/` are not hashed, apart from the inventory's registration columns.

The run only writes the artifact under these conditions:

- All four groups ran. A filtered run that leaves out a group skips the finalization. The
  serial mode always finalizes.
- In a Git checkout, the working tree has no modified tracked files, every hashed source
  file is tracked, and `HEAD` did not change during the run.
- All workers saw the same source hashes and the same library.

CI uploads the artifact of each platform. It does not compare the artifact with the
committed snapshot.

## The committed snapshot

`docs/src/assets/lapack-abi-execution.json` is an imported copy of one such artifact.
`python3 -m unittest discover -s docs/tests` validates it against the current tree and
fails when

- a hashed source file differs from the recorded digest
  (`Stale execution evidence source: <file>`),
- the set of hashed files changed
  (`Execution evidence omits current production, test or worker sources`),
- the colmat-rs revision, `Manifest.toml`, or the registration inventory differs,
- the recorded run was not a complete successful run, or a registered entry lacks a
  recorded call with an acceptable signature.

Consequently, **any change to a hashed file requires a refreshed snapshot in the same
pull request**, even when the change is only a comment or a docstring. Changes that are confined to `docs/src/en`, `docs/src/ja`,
and other unhashed files do not.

### Refreshing the committed evidence

1. Finish and commit the source change. The full suite requires a clean tracked tree.
2. Build the library from that tree and run the full suite:
   `julia --project -e 'using Pkg; Pkg.test()'`.
3. Import the artifact: `python3 docs/import_abi_execution.py test-output/abi-execution.toml`.
   The script validates provenance before it overwrites the snapshot.
4. Regenerate the inventory: `python3 docs/generate_lbt_inventory.py`.
5. Run `python3 -m unittest discover -s docs/tests` and commit the regenerated files.

Do not edit hashed files between steps 2 and 5; doing so invalidates the artifact.

When the set of registered symbols changed, the inventory must describe the new
registration before step 2, because the artifact records the digest of the registration
columns. The generator validates the existing snapshot, which is stale at that point.
The generator skips that validation when the snapshot file is absent. Move
`docs/src/assets/lapack-abi-execution.json` aside, run
`python3 docs/generate_lbt_inventory.py`, move the file back, commit the regenerated
inventory, and then continue with step 2. The inventory generated this way marks every
row `not_catalogued` in the execution columns; steps 3 and 4 replace the snapshot and fill them in again.

## The symbol inventory

```sh
python3 docs/generate_lbt_inventory.py
julia --project=test test/lbt_inventory.jl
```

The generator needs a built Colmat and Julia: it runs `docs/dump_lbt_inventory.jl` to read
the canonical symbol list and both registration tables from the live LBT configuration.
It combines them with `docs/lbt-capabilities.json` (the assessment of what colmat-rs offers
per family) and the execution snapshot, and writes the TSV and JSON files in
`docs/src/assets/` and the report `docs/src/reference/lbt-inventory.md`.

`test/lbt_inventory.jl` checks that the recorded symbols equal LBT's exported symbols
without duplicates, that every row is classified, and that both registration columns match
the live tables.

## The measured Julia API mapping

```sh
julia --project=test test/support_matrix.jl --output=/tmp/colmat-support-matrix.md
```

The probe runs high-level operations on ordinary arrays for the four element types, checks
the residuals with scalar arithmetic, and looks up the forwarding target of the main entry
symbol. It is part of `Pkg.test()`, but a test run does not overwrite the documentation.
To update `docs/src/reference/support-matrix.md`, generate the file as shown and replace
the opening measurement section. Keep the historical addenda that follow it.

## Continuous integration

`.github/workflows/ci.yml` runs on Linux and macOS: build, `cargo fmt --check`,
`cargo test`, the Python inventory tests, `Pkg.test()`, upload of the evidence artifact,
and `examples/poc.jl`. `.github/workflows/documentation.yml` builds the manual for every
pull request and deploys it for pushes to `main` and version tags.
