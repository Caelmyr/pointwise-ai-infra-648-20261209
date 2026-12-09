"""Evaluate a hardware reduction with a binary32 rounding point per add."""
from enum import Enum
from struct import Struct

from ..errors import Invalid


F32 = Struct('>f')


class Direction(str, Enum):
    LEFT = 'left'
    RIGHT = 'right'


def binary32(value):
    return F32.unpack(F32.pack(value))[0]


def exact_sum(vectors):
    return tuple(sum(column) for column in zip(*vectors, strict=True))


def left(a, b, c):
    return binary32(binary32(a + b) + c)


def right(a, b, c):
    return binary32(a + binary32(b + c))


FOLD = {Direction.LEFT: left, Direction.RIGHT: right}


class Topology:
    """Keep arrival slots intact and evaluate one choice across all lanes."""
    def __init__(self, vectors):
        self.vectors = tuple(map(tuple, vectors))
        if len(self.vectors) != 3:
            raise Invalid('topology_arity')
        if any(len(row) != len(self.vectors[0]) for row in self.vectors):
            raise Invalid('topology_width')

    @property
    def width(self):
        return len(self.vectors[0])

    def lane(self, index):
        if type(index) is not int or not 0 <= index < self.width:
            raise Invalid('trace_index')
        return tuple(vector[index] for vector in self.vectors)

    def reference(self):
        return exact_sum(self.vectors)

    def evaluate(self, direction):
        if direction not in FOLD:
            raise Invalid('topology_direction')
        fold = FOLD[direction]
        return tuple(fold(*parts) for parts in zip(*self.vectors, strict=True))
