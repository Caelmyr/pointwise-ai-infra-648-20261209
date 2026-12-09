"""Binary32 arithmetic and readout for the fixed three-input topology."""
from .result import Reduction, read
from .topology import Direction, Topology, binary32, exact_sum

__all__ = ['Direction', 'Reduction', 'Topology', 'binary32', 'exact_sum', 'read']

from .trace import inspect
