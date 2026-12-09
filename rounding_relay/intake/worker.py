"""Capture each worker once, retaining the observed order of the channel."""
from dataclasses import dataclass

from ..errors import Invalid
from ..wire import lines
from .orders import GRADIENT_LIMIT, Order, cycle_id

WORKERS = frozenset(('a', 'b', 'c'))
WORKER_FIELDS = {'batch', 'worker', 'grad'}


def gradient(value):
    if type(value) is not int or abs(value) > GRADIENT_LIMIT:
        raise Invalid('gradient_range')
    spacing = 1 << max(0, abs(value).bit_length() - 24)
    if value % spacing:
        raise Invalid('gradient_precision')
    return value


@dataclass(frozen=True, slots=True)
class Packet:
    worker: str
    grad: tuple

    @classmethod
    def read(cls, frame, order):
        if type(frame) is not dict or frame.keys() not in (WORKER_FIELDS, WORKER_FIELDS | {'cycle'}):
            raise Invalid('worker_fields')
        cycle = cycle_id(frame['cycle']) if 'cycle' in frame else None
        if frame['batch'] != order.batch or cycle != order.cycle:
            raise Invalid('foreign_return')
        identity = frame['worker']
        if type(identity) is not str or identity not in WORKERS:
            raise Invalid('worker_id')
        values = frame['grad']
        if type(values) is not list or len(values) != len(order.cold):
            raise Invalid('worker_width')
        return cls(identity, tuple(map(gradient, values)))


@dataclass(frozen=True, slots=True)
class Batch:
    order: Order
    arrivals: tuple

    @property
    def identities(self):
        return tuple(packet.worker for packet in self.arrivals)

    @property
    def vectors(self):
        return tuple(packet.grad for packet in self.arrivals)


class Window:
    def __init__(self, order):
        self.order = order
        self.accepted = {}

    def add(self, frame):
        packet = Packet.read(frame, self.order)
        if packet.worker in self.accepted:
            raise Invalid('duplicate_return')
        self.accepted[packet.worker] = packet

    def finish(self):
        if self.accepted.keys() != WORKERS:
            return None
        return Batch(self.order, tuple(self.accepted.values()))


def receive(stream, order, report):
    window = Window(order)
    for frame, error in lines(stream):
        try:
            if error is not None:
                raise error
            window.add(frame)
        except Invalid:
            report({**order.identity, 'worker_error': 'invalid_return'})
            continue
        finished = window.finish()
        if finished is not None:
            return finished
    return None
