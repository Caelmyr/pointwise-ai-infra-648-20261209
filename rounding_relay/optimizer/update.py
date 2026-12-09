"""Apply one dense momentum update atomically to the live checkpoint."""
from dataclasses import dataclass
import math

from ..errors import Invalid
from .checkpoint import Checkpoint


def transition(weight, momentum, gradient):
    try:
        next_m = momentum / 2 + gradient
        next_w = weight - next_m
        if math.isfinite(next_w) and math.isfinite(next_m):
            return next_w, next_m
    except OverflowError:
        pass
    raise Invalid('state_overflow')


@dataclass(frozen=True, slots=True)
class PendingStep:
    """An evaluated step tied to the exact checkpoint that supplied its state."""
    before: Checkpoint
    after: Checkpoint

    def __post_init__(self):
        if not isinstance(self.before, Checkpoint) or not isinstance(self.after, Checkpoint):
            raise Invalid('step_checkpoint')
        if self.before.width != self.after.width:
            raise Invalid('step_width')


class Optimizer:
    def __init__(self, checkpoint):
        self._checkpoint = checkpoint

    @property
    def current(self):
        return self._checkpoint

    @property
    def width(self):
        return self.current.width

    def _plan(self, gradient):
        before = self.current
        if len(gradient) != self.width:
            raise Invalid('step_width')
        weights, momentum = [], []
        for w, m, g in zip(self.current.weights, self.current.momentum, gradient, strict=True):
            next_w, next_m = transition(w, m, g)
            weights.append(next_w)
            momentum.append(next_m)
        after = Checkpoint(tuple(weights), tuple(momentum))
        return PendingStep(before, after)

    def _plan_selected(self, gradient, indices):
        """Build the next checkpoint updating only ``indices``.

        Every other group is copied verbatim from the current checkpoint, so
        a group the reduction could not reconcile keeps both its weight and
        momentum.  All transitions are evaluated before the checkpoint is
        published, so an overflow in any selected group leaves the live
        checkpoint untouched.
        """
        before = self.current
        if len(gradient) != self.width:
            raise Invalid('step_width')
        selected = tuple(indices)
        if any(type(index) is not int or not 0 <= index < self.width for index in selected):
            raise Invalid('step_group')
        if len(set(selected)) != len(selected):
            raise Invalid('step_indices')
        weights = list(before.weights)
        momentum = list(before.momentum)
        for index in selected:
            next_w, next_m = transition(before.weights[index], before.momentum[index],
                                         gradient[index])
            weights[index] = next_w
            momentum[index] = next_m
        after = Checkpoint(tuple(weights), tuple(momentum))
        return PendingStep(before, after), selected

    def _commit(self, step):
        if not isinstance(step, PendingStep):
            raise Invalid('step_checkpoint')
        if self.current is not step.before:
            raise Invalid('stale_step')
        self._checkpoint = step.after

    def take(self, gradient):
        step = self._plan(gradient)
        self._commit(step)
        return tuple(range(self.width))

    def take_selected(self, gradient, indices):
        step, selected = self._plan_selected(gradient, indices)
        self._commit(step)
        return selected
