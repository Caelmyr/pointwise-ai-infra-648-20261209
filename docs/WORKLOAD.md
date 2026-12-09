# Replay workload

`python3.11 -B -m rounding_relay.replay --rounds 20 --groups 256` launches the normal station, opens separate controller and worker pipes, waits for each ready reply, writes three workers, and drains the complete optimizer state for each round. The station starts from a visible deterministic checkpoint. A new invocation restores the same starting state. At each odd-numbered round the same per-worker pattern arrives in reverse order. The wrapper checks output shape as it drains the replies.

The default capture contains 20 rounds with 256 groups. One-third have an ordinary three-number sum, and the remaining groups mix cancelling binary32 values with a unit contribution. Pass `--groups` or `--rounds` to generate more groups or rounds. Standard output has one full state reply per round, so it can be redirected to a file. Measure elapsed time from wrapper startup to its exit with all output consumed, for example with `/usr/bin/time` and `taskset` on Linux.

To replay an archive through the same process and channels, run `python3.11 -B -m rounding_relay.replay --capture cases/split.capture.ndjson --checkpoint cases/state.json`. The replay builds each exact controller order from the archive and sends the worker list in its recorded order after `ready`. All rounds in the archive use the same checkpoint instance.
