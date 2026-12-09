"""Offline numeric traces of the existing device directions."""
from ..errors import Invalid
from .result import Reduction
from .topology import Direction, binary32


def trace_lane(values, direction):
    a, b, c = values
    if direction is Direction.LEFT:
        intermediate = binary32(a + b)
    elif direction is Direction.RIGHT:
        intermediate = binary32(b + c)
    else:
        raise Invalid('topology_direction')
    return intermediate


def inspect(topology, indices):
    """Report intermediate rounding at explicitly requested parameter groups."""
    report = []
    exact = topology.reference()
    reductions = {tree: Reduction(tree, exact, topology.evaluate(tree)) for tree in Direction}
    for group in indices:
        values = topology.lane(group)
        trees = {}
        for tree, reduction in reductions.items():
            intermediate = trace_lane(values, tree)
            trees[tree.value] = {'expected': exact[group], 'measured': reduction.observed[group],
                                 'intermediate': intermediate, 'difference': reduction.error_at(group)}
        report.append({'group': group, 'values': list(values), 'trees': trees})
    return report
