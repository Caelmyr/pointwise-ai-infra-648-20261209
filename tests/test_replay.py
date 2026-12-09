import io
from pathlib import Path
import subprocess
import sys
import unittest

from rounding_relay.replay import ReplyReader, check_shape
from rounding_relay.wire import parse
from rounding_relay.workload import checkpoint, generate


ROOT = Path(__file__).resolve().parents[1]


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.control = {'batch': 'sample', 'cycle': 9, 'cold': [0, 3]}
        self.answer = {'batch': 'sample', 'cycle': 9, 'cold': [0, 3], 'order': ['a', 'b', 'c'],
                       'tree': 'left', 'observed': [0, 3], 'applied': [0, 1],
                       'weights': [1, 2], 'momentum': [3, 4]}

    def test_shape_accepts_a_complete_record(self):
        check_shape(self.answer, self.control, 2)
        self.assertEqual(self.answer['weights'], [1, 2])
        self.assertEqual(self.answer['cycle'], self.control['cycle'])

    def test_shape_distinguishes_identity_from_truncation(self):
        candidates = [({'batch': 'other'}, 'different control order'),
                      ({'cycle': 10}, 'different replay cycle'),
                      ({'momentum': [3]}, 'truncated result'),
                      ({'cold': [1, 3]}, 'changed the cold audit values'),
                      ({'order': ['a', 'b', 'a']}, 'incomplete worker arrival list'),
                      ({'applied': [0, 0]}, 'invalid step indices'),
                      ({'applied': [0, True]}, 'invalid step indices'),
                      ({'error': 'reject'}, 'rejected a replay round')]
        for patch, reason in candidates:
            with self.subTest(patch=patch), self.assertRaisesRegex(RuntimeError, reason):
                check_shape(self.answer | patch, self.control, 2)

    def test_reply_reader_buffers_following_frames(self):
        args = [sys.executable, '-B', '-c', "import sys;sys.stdout.write('{\"a\":1}\\n{\"b\":2}\\n');sys.stdout.flush()"]
        with subprocess.Popen(args, stdout=subprocess.PIPE) as process:
            reader = ReplyReader(process.stdout, 3)
            try:
                self.assertEqual(reader.take(), {'a': 1})
                self.assertEqual(reader.take(), {'b': 2})
                with self.assertRaisesRegex(RuntimeError, 'closed before'):
                    reader.take()
            finally:
                reader.close()
            self.assertEqual(process.wait(timeout=3), 0)

    def test_generated_replay_drains_expected_batches_in_order(self):
        args = [sys.executable, '-B', '-m', 'rounding_relay.replay', '--rounds', '4', '--groups', '19']
        capture = subprocess.run(args, cwd=ROOT, check=True, capture_output=True, timeout=8)
        readback = [parse(line) for line in io.BytesIO(capture.stdout)]
        self.assertEqual(len(readback), 4)
        self.assertFalse(capture.stderr)
        for turn, round_data in enumerate(generate(4, 19)):
            reply = readback[turn]
            check_shape(reply, round_data.control, 19)
            self.assertEqual(reply['order'], [worker['worker'] for worker in round_data.workers])
            self.assertEqual(len(reply['weights']), 19)
            self.assertEqual(len(reply['momentum']), 19)

    def test_checkpoint_vectors_are_independent_between_calls(self):
        first = checkpoint(7)
        second = checkpoint(7)
        self.assertEqual(first, second)
        self.assertEqual(first['momentum'], [2, 4, 6, 8, 2, 4, 6])
        first['weights'][0] = -4
        first['momentum'][0] = 12
        self.assertEqual(second['weights'][0], 100)
        self.assertEqual(second['momentum'][0], 2)
