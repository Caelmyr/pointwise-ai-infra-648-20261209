"""Deterministic CPU replay data for open controller and worker channels."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ReplayRound:
    control: dict
    workers: tuple


def checkpoint(groups):
    if groups < 1:
        raise ValueError('at least one parameter group is required')
    return {'weights': [100 + index for index in range(groups)],
            'momentum': [2 * (1 + index % 4) for index in range(groups)]}


def round_at(turn, groups, amplitude):
    """Keep both cancelling patterns and an ordinary group in every full trio."""
    first, second, third, cold = [], [], [], []
    for index in range(groups):
        slot = index % 3
        if slot == 0:
            parts = (amplitude, -amplitude, 1)
        elif slot == 1:
            parts = (1, amplitude, -amplitude)
        else:
            parts = (2, 3, 4)
        a, b, c = parts
        first.append(a)
        second.append(b)
        third.append(c)
        cold.append(sum(parts))
    batch = f'replay-{turn}'
    workers = tuple({'batch': batch, 'worker': worker, 'grad': gradient}
                    for worker, gradient in zip('abc', (first, second, third), strict=True))
    if turn % 2:
        workers = workers[::-1]
    return ReplayRound({'batch': batch, 'cold': cold}, workers)


def generate(rounds, groups, *, amplitude=1 << 25):
    if rounds < 1:
        raise ValueError('at least one replay round is required')
    for turn in range(rounds):
        yield round_at(turn, groups, amplitude)


def archived_rounds(stream, width):
    """Replay a capture in file order, with the worker list as arrival order.

    The order's exact reference is first prepared from the complete archive.
    The replay driver releases the captured workers only after the ready reply.
    """
    from .errors import Invalid
    from .intake import archive_order
    from .wire import lines

    for frame, error in lines(stream):
        if error is not None:
            raise error
        order = archive_order(frame, width)
        control = {**order.identity, 'cold': list(order.cold)}
        packets = tuple({**order.identity, **worker} for worker in frame['workers'])
        yield ReplayRound(control, packets)
