"""Controller frames own the expected cold sum and optional cycle identity."""
from dataclasses import dataclass

from ..errors import Invalid


ORDER_FIELDS = {'batch', 'cold'}
GRADIENT_LIMIT = 1 << 26


def identifier(value):
    if type(value) is not str or not value or not value.isprintable():
        raise Invalid('batch_id')
    return value


def cycle_id(value):
    if type(value) is not int or value < 0:
        raise Invalid('cycle_id')
    return value


@dataclass(frozen=True, slots=True)
class Order:
    batch: str
    cold: tuple
    cycle: int | None = None

    @classmethod
    def read(cls, frame, width):
        if type(frame) is not dict or frame.keys() not in (ORDER_FIELDS, ORDER_FIELDS | {'cycle'}):
            raise Invalid('order_fields')
        batch = identifier(frame['batch'])
        cycle = cycle_id(frame['cycle']) if 'cycle' in frame else None
        expected = frame['cold']
        if type(expected) is not list or len(expected) != width:
            raise Invalid('order_width')
        if any(type(value) is not int or abs(value) > 3 * GRADIENT_LIMIT for value in expected):
            raise Invalid('cold_value')
        return cls(batch, tuple(expected), cycle)

    @property
    def identity(self):
        if self.cycle is None:
            return {'batch': self.batch}
        return {'batch': self.batch, 'cycle': self.cycle}

    def ready(self):
        return {**self.identity, 'ready': True}


class Controller:
    """Accept live control rows and keep optional cycles strictly increasing."""
    def __init__(self, group_count):
        self.group_count = group_count
        self.last_cycle = None

    def accept(self, frame):
        work = Order.read(frame, self.group_count)
        if work.cycle is not None:
            if self.last_cycle is not None and work.cycle <= self.last_cycle:
                raise Invalid('old_cycle')
            self.last_cycle = work.cycle
        return work
