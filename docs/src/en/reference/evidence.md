# Routine mapping and execution evidence

- [Full LBT and colmat-rs routine mapping](../../reference/lbt-inventory.md) records
  Colmat's LP64 and ILP64 registrations and the colmat-rs capabilities assessed for each
  canonical LBT symbol.
- [Measured Julia API mapping](../../reference/support-matrix.md) records operations run
  on ordinary Julia arrays, with the inspected forwarding targets and the environment
  used for verification.

To check a routine in the inventory, read `adapter_lp64` or `adapter_ilp64` for the ABI
registration and `execution_evidence_status` for evidence of a completed call.
`capability_status` assesses the public Rust API. A direct call witness covers the call
that was executed. Consult the individual numerical tests for the options they verify.
