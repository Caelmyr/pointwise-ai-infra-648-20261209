# Rounding Relay

Rounding Relay replays three-worker gradient reductions and reports the optimizer checkpoint after each round. The controller sends orders on stdin. Worker packets arrive on a separate open file descriptor. The reply stream records the actual worker order, the device readout, the groups stepped, their weights, and their momentum.

Run from this directory with Linux and CPython 3.11. A recorded session can use files for both channels.

```sh
python3.11 -B -m rounding_relay session cases/state.json 3 < cases/plain.order.ndjson 3< cases/plain.workers.ndjson
python3.11 -B -m rounding_relay session cases/state.json 3 < cases/split.order.ndjson 3< cases/split.workers.ndjson
python3.11 -B -m rounding_relay.replay --rounds 20 --groups 256
python3.11 -B -m unittest discover -s tests
```

Live controllers wait for `ready` before writing the three worker packets for a round. The station processes rounds in controller order and flushes complete replies while both input streams remain open. See [the wire contract](docs/PROTOCOL.md) and [the replay workload](docs/WORKLOAD.md).

The local image can run the replay with `docker compose run --rm -T --entrypoint python relay -B -m rounding_relay.replay`. It uses a locally available `python:3.11-slim` base image and no network at runtime.
