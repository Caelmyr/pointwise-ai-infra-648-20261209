"""Validate, retain, and serialise optimizer state without aliasing inputs."""
from dataclasses import dataclass
import math

from ..errors import Invalid


def finite(value):
    if type(value) not in (int, float):
        raise Invalid('state_value')
    try:
        if math.isfinite(value):
            return value
    except OverflowError:
        pass
    raise Invalid('state_value')


def column(row):
    if type(row) is not list or not row:
        raise Invalid('state_shape')
    return tuple(map(finite, row))


@dataclass(frozen=True, slots=True)
class Checkpoint:
    weights: tuple
    momentum: tuple

    def __post_init__(self):
        if type(self.weights) is not tuple or type(self.momentum) is not tuple:
            raise Invalid('state_shape')
        if not self.weights or len(self.weights) != len(self.momentum):
            raise Invalid('state_width')

    @classmethod
    def read(cls, row):
        if type(row) is not dict or row.keys() != {'weights', 'momentum'}:
            raise Invalid('state_fields')
        weights, momentum = column(row['weights']), column(row['momentum'])
        return cls(weights, momentum)

    @property
    def width(self):
        return len(self.weights)

    def group(self, index):
        if type(index) is not int or not 0 <= index < self.width:
            raise Invalid('state_group')
        return {'weight': self.weights[index], 'momentum': self.momentum[index]}

    def public(self):
        return {'weights': list(self.weights), 'momentum': list(self.momentum)}
