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


def select_reading(topology, cold):
    """Audit the exact totals and choose the one device tree for the round.

    The station keeps one direction for every group in a round.  The
    incumbent tree is ``left`` (the station's fixed fold).  Both legal
    device results are measured so the round can adopt the more complete
    reconciliation: when the alternative tree reconciles every lane the
    incumbent reconciles and at least one additional lane, the alternative
    is used.  When the two reconciled lane sets conflict (each tree saves
    lanes the other loses), either result is legal and the incumbent keeps
    the round deterministic.  Only the chosen :class:`Reduction` is adopted;
    its :meth:`Reduction.matches` lanes are exactly the groups that may
    step against the exact audit.
    """
    exact = topology.reference()
    if tuple(cold) != exact:
        raise Invalid('reference_mismatch')
    expected = tuple(cold)
    left = Reduction(Direction.LEFT, expected, topology.evaluate(Direction.LEFT))
    right = Reduction(Direction.RIGHT, expected, topology.evaluate(Direction.RIGHT))
    left_lanes = set(left.matches())
    right_lanes = set(right.matches())
    if left_lanes < right_lanes:
        return right
    return left
