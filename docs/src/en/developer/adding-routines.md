# Adding and changing routines

This page describes what a change to the set of supplied routines involves. The amount of
work outside the Rust code is deliberate: registering a symbol makes every caller in the
process use it, so each registration is backed by tests through LBT and by recorded
evidence that the entry point was actually called.

## Before you start

1. **Check the status of the routine.** `docs/src/assets/lbt-symbol-inventory.tsv` has one
   row per LBT symbol with its registration state, and
   [the routine mapping](../reference/evidence.md) explains the columns.
2. **Read the reference contract.** Argument order, workspace queries, `INFO` values,
   which triangle or band is referenced, and behavior for empty inputs come from the
   Reference LAPACK / BLAS source. Record the version you checked in the module comment,
   as the existing modules do.
3. **Decide how complete the native path is.** If some options cannot be computed
   natively, either leave the routine unregistered or delegate those options to a saved
   entry point (see [Delegating options](#Delegating-options)).

## Implementing an entry point

### Fortran BLAS and LAPACK

- Define the routine for all scalar types it has in the standard and for **both** integer
  interfaces. The existing macros generate the `name_` and `name_64_` symbols from one body.
- Validate arguments in the order of the reference implementation. BLAS routines call
  `crate::invalid(position)` and return; LAPACK routines set `INFO = -position`.
- Honor the storage contract: leading dimensions, negative and zero increments, the
  unreferenced triangle, unit diagonals, and quick returns for zero sizes and zero
  coefficients.
- Support the workspace query (`LWORK = -1`) where the routine has one, and accept the
  documented minimum workspace. Internal allocations are allowed, but a legal call must
  not fail because the caller's `WORK` is only the minimum.
- Borrow caller memory only for the duration of the call.
- Use `threading::with_par_if` with a work estimate for operations that can run on the
  team, so that small inputs stay sequential.

New modules need a `mod` line in `deps/rust/src/lib.rs` (or `lapacke.rs` for LAPACKE
families), in alphabetical order; `cargo fmt --check` enforces the formatting in CI.

### CBLAS and LAPACKE

CBLAS and LAPACKE entries are layers over the Fortran entries. They convert row-major
layouts, enum arguments, complex scalars passed by pointer, and index conventions, and
then call the native routine. A LAPACKE family normally provides both the high-level
function and its `_work` variant.

## Delegating options

To delegate an option to the implementation that was registered before Colmat:

1. Add the symbols to a group in `_FALLBACK_GROUPS` in `src/backend.jl`, or add a new
   group with the next number.
2. Add or extend the matching slot array in the Rust module and its entry in `GROUPS` in
   `deps/rust/src/lib.rs`. The slot order must equal the flattened order of the Julia tuple.
3. In the adapter, load the slot, convert integers for LP64 callers, call the saved
   function, and convert integer outputs back.
4. Increase the number returned by `colmat_blas_abi_version` and the number expected in
   `load_backend` whenever the layout of existing groups changes, so that a stale library
   is rejected at load time.

Every symbol in a group becomes a load-time requirement: `using Colmat` fails when no
ILP64 provider exists for it. Add symbols only when the adapter really needs them.

## Tests

Add a test file under `test/` and include it from the fitting file in `test/groups/`.
A complete test covers:

- The LBT forwarding target of every new symbol, for both interfaces.
- Direct calls of both the LP64 and the ILP64 symbol with concrete `ccall` signatures.
  The evidence recorder sees `ccall` expressions that are written out in the test file
  with a function pointer obtained at run time and a literal argument-type tuple. A
  `ccall` assembled with `eval`, hidden in a helper outside the traced files, or written
  in the static `(:name, library)` form is not recorded.
- Results against a reference that does not use the routine under test, such as scalar
  loops or residuals of the defining identity.
- All four element types where applicable, both triangles, transposes and conjugations,
  padded leading dimensions, negative increments, empty and rectangular shapes, and the
  minimum legal workspace.
- Invalid arguments and their diagnostics.
- Interoperability with the previous backend where a storage format is shared, for example
  solving with factors produced by OpenBLAS and the reverse.
- The delegated options, if any.

[Tests and execution evidence](testing.md) describes the runner.

## Inventory and evidence

After the code and tests work:

1. Register the new entries with the execution checks: the expected signatures in
   `docs/lbt_execution.py`, the LAPACKE family list in `test/lapacke_execution_checks.jl`
   for LAPACKE entries, and the expected counts in `docs/tests/test_lbt_execution.py`.
2. Describe the family in `docs/generate_lbt_inventory.py` or `docs/lbt-capabilities.json`
   so that the generated mapping states what is native, what is converted, and what is
   restricted.
3. Update the number of registered symbols on the
   [coverage page](../reference/coverage.md) in both languages. Its doctest compares the
   number with the live LBT tables.
4. Refresh the committed execution evidence as described in
   [Tests and execution evidence](testing.md#Refreshing-the-committed-evidence).
5. Add a short audit note under `docs/audits/` when the work involved decisions that a
   later reader needs, such as a contract difference or a numerical limitation.

## Removing or renaming

Colmat is in a pre-release state. Remove superseded code and entries outright instead of
keeping compatibility shims. Removing a registered symbol changes the symbol count, the
inventory, and the evidence in the same way as adding one.
