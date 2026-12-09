import io
import json
from pathlib import Path
import subprocess
import sys
import unittest

from rounding_relay.cli import session
from rounding_relay.optimizer import Checkpoint
from rounding_relay.wire import encode


ROOT = Path(__file__).resolve().parents[1]
STATE = {'weights': [100, 200, 300], 'momentum': [4, 6, 8]}


def replay(control, workers, state=STATE):
    sink = io.BytesIO()
    session(io.BytesIO(control), io.BytesIO(workers), sink, Checkpoint.read(state))
    return [json.loads(line) for line in sink.getvalue().splitlines()]


def fixture(name):
    return (ROOT / 'cases' / name).read_bytes()


def tagged(frame, cycle):
    return encode(dict(json.loads(frame), cycle=cycle))


class TestStation(unittest.TestCase):
    def test_normal_cli_reports_actual_worker_sequence_and_state(self):
        path = ROOT / 'cases/state.json'
        command = [sys.executable, '-B', '-m', 'rounding_relay', 'session', str(path)]
        with (ROOT / 'cases/plain.workers.ndjson').open('rb') as workers:
            run = subprocess.run([*command, str(workers.fileno())], input=fixture('plain.order.ndjson'),
                                 capture_output=True, cwd=ROOT, pass_fds=(workers.fileno(),), check=True, timeout=8)
        self.assertEqual(run.stderr, b'')
        first, reply = map(json.loads, run.stdout.splitlines())
        self.assertEqual(first, {'batch': 'plain', 'ready': True})
        self.assertEqual(reply['order'], ['a', 'b', 'c'])
        self.assertEqual(reply['observed'], [9, 9, 9])
        self.assertEqual(reply['weights'], [89, 188, 287])
        self.assertEqual(reply['momentum'], [11, 12, 13])

    def test_worker_eof_never_commits_partial_data(self):
        packets = fixture('plain.workers.ndjson').splitlines(keepends=True)
        first, result = replay(fixture('plain.order.ndjson'), b''.join(packets[:2]))
        self.assertEqual(first, {'batch': 'plain', 'ready': True})
        self.assertEqual(result, {'batch': 'plain', 'error': 'worker_closed', **STATE})

    def test_malformed_control_does_not_consume_worker_input(self):
        first, ready, result = replay(b'{bad\n' + fixture('plain.order.ndjson'), fixture('plain.workers.ndjson'))
        self.assertEqual(first, {'error': 'invalid_order'})
        self.assertEqual(ready, {'batch': 'plain', 'ready': True})
        self.assertEqual(result['applied'], [0, 1, 2])

    def test_mismatched_cold_readback_leaves_state_for_next_round(self):
        invalid = encode({'batch': 'plain', 'cold': [9, 0, 9]})
        args = invalid + fixture('plain.order.ndjson')
        data = fixture('plain.workers.ndjson') * 2
        ready, rejected, again, result = replay(args, data)
        self.assertEqual(ready, again)
        self.assertEqual(rejected, {'batch': 'plain', 'error': 'reference_mismatch', **STATE})
        self.assertEqual(result['weights'], [89, 188, 287])

    def test_reused_name_with_cycle_rejects_delayed_old_packet(self):
        order = fixture('plain.order.ndjson')
        packets = fixture('plain.workers.ndjson').splitlines()
        requests = tagged(order, 10) + tagged(order, 11)
        first_workers = b''.join(tagged(packet, 10) for packet in packets)
        delayed = tagged(packets[2], 10)
        second_workers = b''.join(tagged(packet, 11) for packet in packets[::-1])
        ready, first, again, error, second = replay(requests, first_workers + delayed + second_workers)
        self.assertEqual(ready['cycle'], 10)
        self.assertEqual(first['order'], ['a', 'b', 'c'])
        self.assertEqual(again['cycle'], 11)
        self.assertEqual(error, {'batch': 'plain', 'cycle': 11, 'worker_error': 'invalid_return'})
        self.assertEqual(second['order'], ['c', 'b', 'a'])
        self.assertEqual(second['weights'], [74.5, 173, 271.5])

    def test_replay_keeps_successive_optimizer_state(self):
        orders = fixture('plain.order.ndjson') * 3
        workers = fixture('plain.workers.ndjson') * 3
        rows = replay(orders, workers)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[1]['momentum'], [11, 12, 13])
        self.assertEqual(rows[3]['momentum'], [14.5, 15, 15.5])
        self.assertEqual(rows[5]['momentum'], [16.25, 16.5, 16.75])
        self.assertEqual(rows[5]['weights'], [58.25, 156.5, 254.75])
