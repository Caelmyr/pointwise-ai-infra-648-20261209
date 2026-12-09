import io
import json
from pathlib import Path
import subprocess
import sys
import unittest

from rounding_relay.capture import audit, trace
from rounding_relay.errors import Invalid
from rounding_relay.optimizer import Checkpoint
from rounding_relay.wire import encode
from rounding_relay.workload import archived_rounds, checkpoint, generate


ROOT = Path(__file__).resolve().parents[1]


def payload(name):
    return (ROOT / 'cases' / name).read_bytes()


class TestCapture(unittest.TestCase):
    def test_audit_then_trace_report_distinct_intermediates(self):
        out = io.BytesIO()
        audit(io.BytesIO(payload('split.capture.ndjson')), out, 3)
        self.assertEqual(out.getvalue(), payload('split.order.ndjson'))
        order = json.loads(out.getvalue())
        state = Checkpoint.read(json.loads(payload('state.json')))
        result = io.BytesIO()
        trace(io.BytesIO(payload('split.workers.ndjson')), result, state, order, [0, 1])
        groups = json.loads(result.getvalue())['groups']
        self.assertEqual(groups[1]['initial'], {'weight': 200, 'momentum': 6})
        self.assertEqual(groups[1]['trees']['left']['measured'], 0)
        self.assertEqual(groups[1]['trees']['right']['measured'], 1)

    def test_bad_capture_leaves_next_row_available(self):
        sample = payload('plain.capture.ndjson')
        out = io.BytesIO()
        audit(io.BytesIO(b'invalid\n' + sample), out, 3)
        error, order = map(json.loads, out.getvalue().splitlines())
        self.assertEqual(error, {'error': 'invalid_json'})
        self.assertEqual(order, {'batch': 'plain', 'cold': [9, 9, 9]})

    def test_trace_rejects_mismatched_cold_values(self):
        order = {'batch': 'plain', 'cold': [9, 8, 9]}
        state = Checkpoint.read(json.loads(payload('state.json')))
        with self.assertRaisesRegex(Invalid, 'reference_mismatch'):
            trace(io.BytesIO(payload('plain.workers.ndjson')), io.BytesIO(), state, order, [0])

    def test_archived_cycle_read_roundtrips(self):
        frame = json.loads(payload('split.capture.ndjson'))
        frame['cycle'] = 27
        frame['workers'].reverse()
        replay, = archived_rounds(io.BytesIO(encode(frame)), 3)
        self.assertEqual(replay.control, {'batch': 'split', 'cold': [1, 1, 9], 'cycle': 27})
        self.assertEqual([worker['worker'] for worker in replay.workers], ['c', 'b', 'a'])
        self.assertTrue(all(worker['cycle'] == 27 for worker in replay.workers))

    def test_replay_uses_real_station_for_capture(self):
        args = [sys.executable, '-B', '-m', 'rounding_relay.replay', '--capture',
                'cases/plain.capture.ndjson', '--checkpoint', 'cases/state.json']
        result = subprocess.run(args, cwd=ROOT, capture_output=True, check=True, timeout=8)
        receipt = json.loads(result.stdout)
        self.assertFalse(result.stderr)
        self.assertEqual(receipt['weights'], [89, 188, 287])
        self.assertEqual(receipt['observed'], [9, 9, 9])

    def test_generated_workload_keeps_width_and_worker_identities(self):
        self.assertEqual(checkpoint(4), {'weights': [100, 101, 102, 103], 'momentum': [2, 4, 6, 8]})
        first, second = generate(2, 5)
        self.assertEqual(first.control['cold'], [1, 1, 9, 1, 1])
        self.assertEqual(second.control['cold'], first.control['cold'])
        self.assertEqual([part['worker'] for part in first.workers], ['a', 'b', 'c'])
        self.assertEqual([part['worker'] for part in second.workers], ['c', 'b', 'a'])
        self.assertEqual(second.workers[0]['grad'], first.workers[2]['grad'])
