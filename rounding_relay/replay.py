"""Drive the public station while independently writing to both live channels."""
import argparse
import os
from pathlib import Path
import selectors
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from .optimizer import Checkpoint
from .wire import encode, parse, send
from .workload import archived_rounds, checkpoint, generate


class ReplyReader:
    def __init__(self, stream, timeout):
        self.fd = stream.fileno()
        self.timeout = timeout
        self.pending = bytearray()
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.fd, selectors.EVENT_READ)

    def close(self):
        self.selector.close()

    def take(self):
        deadline = monotonic() + self.timeout
        while (end := self.pending.find(b'\n')) < 0:
            remaining = max(deadline - monotonic(), 0)
            if not self.selector.select(remaining):
                raise RuntimeError('station timed out before a complete reply')
            data = os.read(self.fd, 65536)
            if not data:
                raise RuntimeError('station closed before a complete reply')
            self.pending.extend(data)
        line = bytes(self.pending[:end + 1])
        del self.pending[:end + 1]
        return parse(line)


def send_worker_data(writer, packets):
    for packet in packets:
        send(writer, packet)


def check_shape(answer, control, width):
    """Check completion and shape without an implementation-specific oracle."""
    if type(answer) is not dict or answer.get('batch') != control['batch']:
        raise RuntimeError('station returned a result for a different control order')
    if answer.get('error'):
        raise RuntimeError(f"station rejected a replay round: {answer['error']}")
    required = ('cold', 'observed', 'weights', 'momentum')
    if any(type(answer.get(key)) is not list or len(answer[key]) != width for key in required):
        raise RuntimeError('station returned a truncated result')
    if 'cycle' in control and answer.get('cycle') != control['cycle']:
        raise RuntimeError('station returned a result for a different replay cycle')
    if answer['cold'] != control['cold']:
        raise RuntimeError('station changed the cold audit values')
    if sorted(answer.get('order', ())) != ['a', 'b', 'c']:
        raise RuntimeError('station returned an incomplete worker arrival list')
    selected = answer.get('applied')
    if (type(selected) is not list or any(type(lane) is not int or not 0 <= lane < width for lane in selected)
            or len(set(selected)) != len(selected)):
        raise RuntimeError('station returned invalid step indices')


def station_args(checkpoint_file, worker_fd):
    return [sys.executable, '-B', '-m', 'rounding_relay', 'session', str(checkpoint_file), str(worker_fd)]


def exchange(child, writer, width, rounds, sink, timeout):
    reader = ReplyReader(child.stdout, timeout)
    try:
        for turn in rounds:
            send(child.stdin, turn.control)
            ready = reader.take()
            expected_ready = {name: value for name, value in turn.control.items() if name != 'cold'}
            expected_ready['ready'] = True
            if ready != expected_ready:
                raise RuntimeError('station did not open the expected round')
            send_worker_data(writer, turn.workers)
            result = reader.take()
            check_shape(result, turn.control, width)
            send(sink, result)
    finally:
        reader.close()


def replay(checkpoint_file, rounds, groups, sink, timeout):
    worker_rx, worker_tx = os.pipe()
    try:
        child = subprocess.Popen(station_args(checkpoint_file, worker_rx), stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, pass_fds=(worker_rx,))
    except BaseException:
        os.close(worker_tx)
        raise
    finally:
        os.close(worker_rx)
    with child, os.fdopen(worker_tx, 'wb') as writer:
        try:
            exchange(child, writer, groups, rounds, sink, timeout)
            child.stdin.close()
            writer.close()
            if child.wait(timeout=timeout) != 0:
                raise RuntimeError('station failed after the final round')
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return result


def count_width(state_file):
    with open(state_file, 'rb') as state:
        return Checkpoint.read(parse(state.read())).width


def live_capture(capture, state, wait, sink):
    groups = count_width(state)
    with open(capture, 'rb') as archive:
        replay(state, archived_rounds(archive, groups), groups, sink, wait)


def generated_capture(rounds, groups, wait, sink):
    with TemporaryDirectory(prefix='rounding-replay-') as temporary:
        state = Path(temporary) / 'checkpoint.json'
        state.write_bytes(encode(checkpoint(groups)))
        replay(state, generate(rounds, groups), groups, sink, wait)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=positive, default=20)
    parser.add_argument('--groups', type=positive, default=256)
    parser.add_argument('--wait', type=positive, default=10, help='reply timeout in seconds')
    parser.add_argument('--capture', help='archived worker rows to replay')
    parser.add_argument('--checkpoint', help='starting state for an archived replay')
    args = parser.parse_args(argv)
    if bool(args.capture) != bool(args.checkpoint):
        parser.error('--capture and --checkpoint must be supplied together')
    try:
        if args.capture:
            live_capture(args.capture, args.checkpoint, args.wait, sys.stdout.buffer)
        else:
            generated_capture(args.rounds, args.groups, args.wait, sys.stdout.buffer)
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        print(f'rounding-replay: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
