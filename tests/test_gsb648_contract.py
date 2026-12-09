"""Contract tests for reconciled group stepping and per-round tree choice.

The station keeps the existing two-channel terminal entry point.  A round
is driven by the three worker vectors that actually arrived for the current
batch; exactly one device tree is adopted per round; only lanes whose device
readout equals the exact audit total step; every other lane keeps its
checkpoint values.
"""
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

from rounding_relay.cli import session
from rounding_relay.errors import Invalid
from rounding_relay.optimizer import Checkpoint
from rounding_relay.reduction import Direction, Topology, select_reading
from rounding_relay.wire import encode

ROOT = Path(__file__).resolve().parents[1]
STATE = {'weights': [100, 200, 300], 'momentum': [4, 6, 8]}
LARGE = 1 << 25
COLD = [1, 1, 9]

SPLIT = [
    {'batch': 'split', 'worker': 'a', 'grad': [LARGE, 1, 2]},
    {'batch': 'split', 'worker': 'b', 'grad': [-LARGE, LARGE, 3]},
    {'batch': 'split', 'worker': 'c', 'grad': [1, -LARGE, 4]},
]
ACTUAL = [
    {'batch': 'actual', 'worker': 'a', 'grad': [LARGE, LARGE, 2]},
    {'batch': 'actual', 'worker': 'b', 'grad': [-LARGE, -LARGE, 3]},
    {'batch': 'actual', 'worker': 'c', 'grad': [1, 1, 4]},
]


def run_session(orders, workers, state=STATE):
    if isinstance(orders, list):
        control = b''.join(encode(row) for row in orders)
    else:
        control = orders
    if isinstance(workers, list):
        stream = b''.join(encode(row) for row in workers)
    else:
        stream = workers
    sink = io.BytesIO()
    session(io.BytesIO(control), io.BytesIO(stream), sink, Checkpoint.read(state))
    return [json.loads(line) for line in sink.getvalue().splitlines()]


def split_order(batch='split', cold=None):
    return {'batch': batch, 'cold': COLD if cold is None else cold}


class TestReconciledStepping(unittest.TestCase):
    def test_split_forward_round_steps_only_groups_that_reconcile(self):
        ready, reply = run_session([split_order()], SPLIT)
        self.assertEqual(ready, {'batch': 'split', 'ready': True})
        self.assertEqual(reply['order'], ['a', 'b', 'c'])
        self.assertEqual(reply['tree'], 'left')
        self.assertEqual(reply['observed'], [1.0, 0.0, 9.0])
        # Group 1's device readout (0) disagrees with cold (1): it must not
        # step, so its original weight and momentum survive.
        self.assertEqual(reply['applied'], [0, 2])
        self.assertEqual(reply['weights'], [97.0, 200, 287.0])
        self.assertEqual(reply['momentum'], [3.0, 6, 13.0])
        self._assert_reply_consistent(reply, SPLIT, split_order())

    def test_split_reversed_arrival_changes_the_skipped_group(self):
        reversed_workers = SPLIT[::-1]
        ready, reply = run_session([split_order()], reversed_workers)
        self.assertEqual(ready['ready'], True)
        self.assertEqual(reply['order'], ['c', 'b', 'a'])
        self.assertEqual(reply['tree'], 'left')
        self.assertEqual(reply['observed'], [0.0, 1.0, 9.0])
        self.assertEqual(reply['applied'], [1, 2])
        self.assertEqual(reply['weights'], [100, 196.0, 287.0])
        self.assertEqual(reply['momentum'], [4, 4.0, 13.0])
        self._assert_reply_consistent(reply, reversed_workers, split_order())

    def test_actual_forward_full_reconciliation_keeps_left(self):
        order = {'batch': 'actual', 'cold': COLD}
        ready, reply = run_session([order], ACTUAL)
        self.assertEqual(reply['tree'], 'left')
        self.assertEqual(reply['observed'], [1.0, 1.0, 9.0])
        self.assertEqual(reply['applied'], [0, 1, 2])
        self.assertEqual(reply['weights'], [97.0, 196.0, 287.0])
        self.assertEqual(reply['momentum'], [3.0, 4.0, 13.0])

    def test_actual_reverse_adopts_the_more_complete_tree(self):
        order = {'batch': 'actual', 'cold': COLD}
        reversed_actual = ACTUAL[::-1]
        ready, reply = run_session([order], reversed_actual)
        # LEFT reconciles only group 2; RIGHT keeps group 2 and additionally
        # saves groups 0 and 1, so the superset result must be adopted.
        self.assertEqual(reply['order'], ['c', 'b', 'a'])
        self.assertEqual(reply['tree'], 'right')
        self.assertEqual(reply['observed'], [1.0, 1.0, 9.0])
        self.assertEqual(reply['applied'], [0, 1, 2])
        self.assertEqual(reply['weights'], [97.0, 196.0, 287.0])
        self.assertEqual(reply['momentum'], [3.0, 4.0, 13.0])
        self._assert_reply_consistent(reply, reversed_actual, order)

    def test_zero_gradient_reconciled_lane_is_still_applied(self):
        order = {'batch': 'zero', 'cold': [0, 1]}
        workers = [
            {'batch': 'zero', 'worker': 'a', 'grad': [0, 1]},
            {'batch': 'zero', 'worker': 'b', 'grad': [0, 0]},
            {'batch': 'zero', 'worker': 'c', 'grad': [0, 0]},
        ]
        state = {'weights': [12, 7], 'momentum': [0, 4]}
        ready, reply = run_session([order], workers, state=state)
        self.assertEqual(reply['observed'], [0.0, 1.0])
        self.assertEqual(reply['applied'], [0, 1])
        self.assertEqual(reply['weights'], [12.0, 4.0])
        self.assertEqual(reply['momentum'], [0.0, 3.0])

    def test_overflow_round_is_atomic_and_session_continues(self):
        state = {'weights': [10.0, -1.7e308], 'momentum': [2.0, 1.7e308]}
        orders = [{'batch': 'bad', 'cold': [3, 1]},
                  {'batch': 'safe', 'cold': [1, 1]}]
        workers = [
            {'batch': 'bad', 'worker': 'a', 'grad': [1, 1]},
            {'batch': 'bad', 'worker': 'b', 'grad': [1, 0]},
            {'batch': 'bad', 'worker': 'c', 'grad': [1, 0]},
            # Conflict columns: LEFT saves group 0 only, RIGHT saves group 1
            # only.  The sets are incomparable, so LEFT is adopted and the
            # overflowing group 1 is never touched.
            {'batch': 'safe', 'worker': 'a', 'grad': [LARGE, 1]},
            {'batch': 'safe', 'worker': 'b', 'grad': [-LARGE, LARGE]},
            {'batch': 'safe', 'worker': 'c', 'grad': [1, -LARGE]},
        ]
        rows = run_session(orders, workers, state=state)
        ready1, err1, ready2, ok2 = rows
        self.assertEqual(ready1, {'batch': 'bad', 'ready': True})
        self.assertEqual(err1, {'batch': 'bad', 'error': 'state_overflow', **state})
        self.assertEqual(ready2, {'batch': 'safe', 'ready': True})
        self.assertEqual(ok2['tree'], 'left')
        self.assertEqual(ok2['observed'], [1.0, 0.0])
        self.assertEqual(ok2['applied'], [0])
        self.assertEqual(ok2['weights'], [8.0, -1.7e308])
        self.assertEqual(ok2['momentum'], [2.0, 1.7e308])

    def test_select_reading_policy_is_inclusion_maximal(self):
        topology = Topology(tuple(tuple(row['grad']) for row in SPLIT))
        chosen = select_reading(topology, COLD)
        self.assertIs(chosen.direction, Direction.LEFT)
        self.assertEqual(chosen.matches(), (0, 2))

        reversed_topology = Topology(tuple(tuple(row['grad']) for row in SPLIT[::-1]))
        chosen = select_reading(reversed_topology, COLD)
        self.assertIs(chosen.direction, Direction.LEFT)
        self.assertEqual(chosen.matches(), (1, 2))

        actual_reverse = Topology(tuple(tuple(row['grad']) for row in ACTUAL[::-1]))
        chosen = select_reading(actual_reverse, COLD)
        self.assertIs(chosen.direction, Direction.RIGHT)
        self.assertEqual(chosen.matches(), (0, 1, 2))

    def test_select_reading_rejects_audit_mismatch(self):
        topology = Topology(tuple(tuple(row['grad']) for row in SPLIT))
        with self.assertRaisesRegex(Invalid, 'reference_mismatch'):
            select_reading(topology, [1, 0, 9])

    def test_continuous_bad_and_duplicate_frames_do_not_pollute_next_batch(self):
        control = encode(split_order('r1')) + encode({'batch': 'r2', 'cold': [9, 9, 9]})
        stream = b'not-json\n'
        stream += encode({'batch': 'r1', 'worker': 'a', 'grad': [LARGE, 1, 2]})
        stream += encode({'batch': 'r1', 'worker': 'a', 'grad': [9, 9, 9]})
        stream += encode({'batch': 'r1', 'worker': 'b', 'grad': [-LARGE, LARGE, 3]})
        stream += encode({'batch': 'r1', 'worker': 'c', 'grad': [1, 2, 3.0]})
        stream += encode({'batch': 'r1', 'worker': 'c', 'grad': [1, -LARGE, 4]})
        # A late frame from the previous batch arrives while r2 is open.
        stream += encode({'batch': 'r1', 'worker': 'c', 'grad': [1, -LARGE, 4]})
        stream += encode({'batch': 'r2', 'worker': 'a', 'grad': [2, 2, 2]})
        stream += encode({'batch': 'r2', 'worker': 'b', 'grad': [3, 3, 3]})
        stream += encode({'batch': 'r2', 'worker': 'a', 'grad': [1, 1, 1]})
        stream += encode({'batch': 'r2', 'worker': 'c', 'grad': [4, 4, 4]})

        rows = run_session(control, stream)

        def kind(row):
            if row.get('ready'):
                return 'ready'
            if row.get('worker_error'):
                return 'error'
            return 'result'

        kinds = [(kind(r), r['batch']) for r in rows]
        self.assertEqual(kinds, [
            ('ready', 'r1'), ('error', 'r1'), ('error', 'r1'), ('error', 'r1'),
            ('result', 'r1'), ('ready', 'r2'), ('error', 'r2'), ('error', 'r2'),
            ('result', 'r2')])
        r1 = rows[4]
        self.assertEqual(r1['applied'], [0, 2])
        self.assertEqual(r1['weights'], [97.0, 200, 287.0])
        self.assertEqual(r1['momentum'], [3.0, 6, 13.0])
        r2 = rows[-1]
        self.assertEqual(r2['order'], ['a', 'b', 'c'])
        self.assertEqual(r2['applied'], [0, 1, 2])
        # r2 builds on r1's partially committed checkpoint.
        self.assertEqual(r2['weights'], [86.5, 188.0, 271.5])
        self.assertEqual(r2['momentum'], [10.5, 12.0, 15.5])

    def test_cli_on_recorded_split_case_files(self):
        command = [sys.executable, '-B', '-m', 'rounding_relay', 'session',
                   str(ROOT / 'cases/state.json')]
        with (ROOT / 'cases/split.workers.ndjson').open('rb') as workers:
            run = subprocess.run(
                [*command, str(workers.fileno())],
                input=(ROOT / 'cases/split.order.ndjson').read_bytes(),
                capture_output=True, cwd=ROOT, pass_fds=(workers.fileno(),),
                check=True, timeout=8)
        self.assertEqual(run.stderr, b'')
        ready, reply = map(json.loads, run.stdout.splitlines())
        self.assertEqual(ready, {'batch': 'split', 'ready': True})
        self.assertEqual(reply['applied'], [0, 2])
        self.assertEqual(reply['weights'], [97.0, 200, 287.0])
        self.assertEqual(reply['momentum'], [3.0, 6, 13.0])

    def _assert_reply_consistent(self, reply, worker_rows, order):
        """Cross-check the reply against both legal device reductions."""
        by_worker = {row['worker']: row['grad'] for row in worker_rows}
        arrival = reply['order']
        slot_vectors = tuple(tuple(by_worker[name]) for name in arrival)
        topology = Topology(slot_vectors)
        self.assertEqual(topology.reference(), tuple(order['cold']))
        left = topology.evaluate(Direction.LEFT)
        right = topology.evaluate(Direction.RIGHT)
        self.assertEqual(reply['observed'],
                         list(left if reply['tree'] == 'left' else right))
        chosen = left if reply['tree'] == 'left' else right
        reconciled = [i for i, (got, cold) in enumerate(zip(chosen, order['cold']))
                      if got == cold]
        self.assertEqual(reply['applied'], reconciled)
        # The chosen tree must be inclusion-maximal: never a strict subset
        # of the other tree's reconciled lanes.
        other = right if reply['tree'] == 'left' else left
        chosen_set = {i for i, (got, cold) in enumerate(zip(chosen, order['cold']))
                      if got == cold}
        other_set = {i for i, (got, cold) in enumerate(zip(other, order['cold']))
                     if got == cold}
        self.assertFalse(chosen_set < other_set)
        # State must equal the checkpoint advanced exactly on applied lanes.
        w = list(STATE['weights'])
        m = list(STATE['momentum'])
        for i in reply['applied']:
            next_m = m[i] / 2 + order['cold'][i]
            m[i] = next_m
            w[i] = w[i] - next_m
        self.assertEqual(reply['weights'], w)
        self.assertEqual(reply['momentum'], m)


if __name__ == '__main__':
    unittest.main()
