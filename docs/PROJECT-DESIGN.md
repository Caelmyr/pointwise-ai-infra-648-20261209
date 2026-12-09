# Rounding Relay structure

## Modules

| ID | Responsibility | Operation | Core files | Tests |
|---|---|---|---|---|
| M1 Intake | Accept controller and worker frames in station order | accept | `rounding_relay/intake/orders.py`, `rounding_relay/intake/worker.py`, `rounding_relay/intake/archive.py` | `tests/test_intake.py` |
| M2 Reduction | Measure the three-input floating-point reduction | evaluate | `rounding_relay/reduction/topology.py`, `rounding_relay/reduction/result.py`, `rounding_relay/reduction/trace.py` | `tests/test_reduction.py` |
| M3 Optimizer | Keep a validated optimizer checkpoint and apply momentum steps | update | `rounding_relay/optimizer/checkpoint.py`, `rounding_relay/optimizer/update.py` | `tests/test_optimizer.py` |

The modules use the standard library and basic wire validation. The station passes typed worker vectors to the reducer, then updates the current checkpoint and reports the resulting state. Each module can be exercised independently. `rounding_relay/replay.py` runs the actual station with the same descriptors as a live caller.

| ID | Input property | Core file | Regression test |
|---|---|---|---|
| TRAP-31 | Arrival identities distinguish reversal from a change to the control row. | `rounding_relay/intake/worker.py` | `tests/test_intake.py::TestIntake::test_arrival_preserves_receipt_order` |
| TRAP-32 | Independent cycle identifiers distinguish equal batch labels. | `rounding_relay/intake/orders.py` | `tests/test_intake.py::TestIntake::test_old_cycle_packet_is_ignored` |
| TRAP-56 | Round-to-nearest uses ties to even at a binary32 boundary. | `rounding_relay/reduction/topology.py` | `tests/test_reduction.py::TestReduction::test_round_to_even_ties` |
| TRAP-60 | Out-of-range optimizer arithmetic leaves the checkpoint intact. | `rounding_relay/optimizer/update.py` | `tests/test_optimizer.py::TestOptimizer::test_overflow_leaves_all_state_intact` |
