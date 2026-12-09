"""Offline tools for controller capture and numeric trace replay."""
import argparse
from functools import partial
import sys

from .errors import Invalid
from .intake import Order, archive_order, receive
from .optimizer import Checkpoint
from .reduction import Topology, inspect
from .wire import lines, parse, send


def audit(source, sink, width):
    for frame, error in lines(source):
        try:
            if error is not None:
                raise error
            order = archive_order(frame, width)
        except Invalid as exc:
            send(sink, {'error': exc.code})
            continue
        send(sink, {**order.identity, 'cold': list(order.cold)})


def trace(source, sink, checkpoint, order, indices):
    output = partial(send, sink)
    completed = receive(source, Order.read(order, checkpoint.width), output)
    if completed is None:
        raise Invalid('worker_closed')
    topology = Topology(completed.vectors)
    if topology.reference() != completed.order.cold:
        raise Invalid('reference_mismatch')
    groups = inspect(topology, indices)
    for group in groups:
        group['initial'] = checkpoint.group(group['group'])
    output({**completed.order.identity, 'order': list(completed.identities), 'groups': groups})


def command_line(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='tool', required=True)
    audit_parser = commands.add_parser('audit', help='emit controller orders from capture rows on stdin')
    audit_parser.add_argument('checkpoint')
    trace_parser = commands.add_parser('trace', help='report numeric intermediates for a captured worker sequence')
    trace_parser.add_argument('checkpoint')
    trace_parser.add_argument('order')
    trace_parser.add_argument('indices', nargs='+', type=int)
    return parser.parse_args(argv)


def file_record(path):
    with open(path, 'rb') as stream:
        return parse(stream.read())


def main(argv=None):
    args = command_line(argv)
    try:
        checkpoint = Checkpoint.read(file_record(args.checkpoint))
        if args.tool == 'audit':
            audit(sys.stdin.buffer, sys.stdout.buffer, checkpoint.width)
        else:
            trace(sys.stdin.buffer, sys.stdout.buffer, checkpoint, file_record(args.order), args.indices)
    except (Invalid, OSError) as exc:
        print(f'rounding-capture: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
