"""Compare a measured tree against the work order without changing the readout."""
from dataclasses import dataclass

from ..errors import Invalid
from .topology import Direction, Topology


@dataclass(frozen=True, slots=True)
class Reduction:
    direction: Direction
    cold: tuple
    observed: tuple

    def __post_init__(self):
        if not isinstance(self.direction, Direction) or len(self.cold) != len(self.observed):
            raise Invalid('reduction_shape')

    def error_at(self, index):
        if type(index) is not int or not 0 <= index < len(self.cold):
            raise Invalid('trace_index')
        return self.observed[index] - self.cold[index]

    def public(self):
        return {'tree': self.direction.value, 'cold': list(self.cold), 'observed': list(self.observed)}

    def matches(self):
        return tuple(index for index, (got, expected) in enumerate(zip(self.observed, self.cold, strict=True))
                     if got == expected)


def read(topology, cold, direction):
    if tuple(cold) != topology.reference():
        raise Invalid('reference_mismatch')
    return Reduction(direction, tuple(cold), topology.evaluate(direction))
