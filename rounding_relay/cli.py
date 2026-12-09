"""Public two-channel CLI. Only the state owner can commit a training step."""
import argparse
from functools import partial
import sys

from .errors import Invalid
from .intake import Controller, receive
from .optimizer import Checkpoint, Optimizer
from .reduction import Topology, select_reading
from .wire import lines, parse, send


def receipt(batch, measured, applied, optimizer):
    return {**batch.order.identity, 'order': list(batch.identities), **measured.public(),
            'applied': list(applied), **optimizer.current.public()}


def dense_step(optimizer, batch):
    # One device tree is chosen for the whole round from the vectors that
    # actually arrived.  Only lanes whose device readout equals the exact
    # audit total may step; every other group keeps its checkpoint values.
    measured = select_reading(Topology(batch.vectors), batch.order.cold)
    applied = optimizer.take_selected(measured.cold, measured.matches())
    return receipt(batch, measured, applied, optimizer)


def session(controller, workers, sink, initial, step=dense_step):
    optimizer = Optimizer(initial)
    requests = Controller(optimizer.width)
    output = partial(send, sink)
    for frame, error in lines(controller):
        try:
            if error is not None:
                raise error
            order = requests.accept(frame)
        except Invalid:
            output({'error': 'invalid_order'})
            continue
        output(order.ready())
        batch = receive(workers, order, output)
        if batch is None:
            output({**order.identity, 'error': 'worker_closed', **optimizer.current.public()})
            return
        try:
            result = step(optimizer, batch)
        except Invalid as exc:
            result = {**order.identity, 'error': exc.code, **optimizer.current.public()}
        output(result)


def main(argv=None, *, step=dense_step):
    parser = argparse.ArgumentParser(prog='rounding-relay')
    subcommands = parser.add_subparsers(dest='command', required=True)
    command = subcommands.add_parser('session', help='read control from stdin and workers from a second file descriptor')
    command.add_argument('state', help='initial optimizer checkpoint JSON file')
    command.add_argument('worker_fd', type=int, help='open worker descriptor, separate from standard streams')
    config = parser.parse_args(argv)
    if config.worker_fd < 3:
        parser.error('worker_fd must be separate from standard streams')
    try:
        with open(config.state, 'rb') as state:
            initial = Checkpoint.read(parse(state.read()))
        with open(config.worker_fd, 'rb', closefd=False) as worker:
            session(sys.stdin.buffer, worker, sys.stdout.buffer, initial, step)
    except (Invalid, OSError) as exc:
        print(f'rounding-relay: {exc}', file=sys.stderr)
        return 2
    return 0
