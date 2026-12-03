# Routine mapping and execution evidence

The statements in this manual about which routines Colmat supplies rest on three
generated records. They answer different questions, and it is important not to read one
as another.

| Record | Question it answers | Source |
|---|---|---|
| [Full LBT and colmat-rs routine mapping](../../reference/lbt-inventory.md) | For each of the 5,146 LBT symbols: is it registered by Colmat for LP64 and ILP64, and what does colmat-rs offer for it? | `docs/generate_lbt_inventory.py`, live LBT tables |
| ABI execution evidence (columns of the same mapping) | Was the registered entry point actually called with its exact C signature in a passing full test run? | `test/abi_execution_evidence.jl` |
| [Measured Julia API mapping](../../reference/support-matrix.md) | Do high-level `LinearAlgebra` calls on ordinary arrays succeed, and where does their main entry symbol point? | `test/support_matrix.jl` |

The shared reports are written in English and are linked from both language versions.

## Reading the routine mapping

The mapping is also available as machine-readable files:
[all symbols as TSV](../../assets/lbt-symbol-inventory.tsv) and
[generation metadata as JSON](../../assets/lbt-symbol-inventory.json).

| Column | Meaning |
|---|---|
| `adapter_lp64`, `adapter_ilp64` | Whether Colmat registers the symbol for that integer interface. This is the answer to "does the call enter Colmat?" |
| `capability_status`, `capability_evidence` | An assessment of what the public colmat-rs API offers for the routine (`native`, `representation`, `composition`, `conditional`, `unsupported`, `unverified`). It does not say that an adapter exists |
| `execution_evidence_status`, `execution_evidence` | Whether a completed call of the entry point is recorded, and where |
| `independent_algorithm_status` | Whether the routine has been checked as an independent algorithm rather than a shared path |
| `contract`, `colmat_api` | Restrictions and the Rust-side functionality used |

Keep three things apart when you draw conclusions:

1. **A numerical capability exists** in colmat-rs (`capability_status`).
2. **An ABI entry point is registered** (`adapter_*`).
3. **The entry point was executed and verified** (`execution_evidence_status`, and the
   numerical tests for the options they cover).

A recorded call covers the call that was executed. It does not prove every option of the
routine; consult the individual tests in `test/` for those.

## Reading the measured Julia API mapping

The opening table reports, for each of the four element types, whether a high-level call
met its residual check, and the library behind the main entry symbol. It was generated in
the environment stated at the top of that page. The sections after it are historical
addenda from individual verification runs with their own environments.

The measured table is a small probe of everyday calls, not exhaustive verification. The
broader hand-maintained table of Julia calls is
[LinearAlgebra API mapping](julia-api.md).

## Reproducing the records

[Tests and execution evidence](../developer/testing.md) explains how the records are
generated and validated, and how the committed snapshot is kept consistent with the
sources.
