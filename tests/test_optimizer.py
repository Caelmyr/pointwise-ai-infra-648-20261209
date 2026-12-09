import unittest

from rounding_relay.errors import Invalid
from rounding_relay.optimizer import Checkpoint, Optimizer, transition


class TestOptimizer(unittest.TestCase):
    def setUp(self):
        self.original = {'weights': [100, 200, 300], 'momentum': [4, 6, 8]}
        self.state = Checkpoint.read(self.original)
        self.optimizer = Optimizer(self.state)

    def test_input_and_readback_do_not_alias_checkpoint(self):
        self.original['weights'][0] = -1
        issued = self.state.public()
        issued['weights'][1] = -2
        self.assertEqual(self.state.weights, (100, 200, 300))
        self.assertEqual(self.state.group(0), {'weight': 100, 'momentum': 4})
        with self.assertRaisesRegex(Invalid, 'state_group'):
            self.state.group(-1)

    def test_dense_step_reports_all_groups_including_unchanged_zero(self):
        state = Checkpoint.read({'weights': [12, 7], 'momentum': [0, 4]})
        optimizer = Optimizer(state)
        self.assertEqual(optimizer.take([0, 1]), (0, 1))
        self.assertEqual(optimizer.current.public(), {'weights': [12, 4], 'momentum': [0, 3]})
        self.assertEqual(state.public(), {'weights': [12, 7], 'momentum': [0, 4]})

    def test_plan_does_not_mutate_and_commit_uses_current_state(self):
        step = self.optimizer._plan((1, 1, 9))
        self.assertIs(self.optimizer.current, self.state)
        self.assertEqual(step.after.public(), {'weights': [97, 196, 287], 'momentum': [3, 4, 13]})
        self.optimizer._commit(step)
        self.assertIs(self.optimizer.current, step.after)
        with self.assertRaisesRegex(Invalid, 'stale_step'):
            self.optimizer._commit(step)

    def test_two_pending_plans_cannot_both_consume_one_checkpoint(self):
        first = self.optimizer._plan((0, 0, 0))
        second = self.optimizer._plan((4, 4, 4))
        self.optimizer._commit(second)
        with self.assertRaisesRegex(Invalid, 'stale_step'):
            self.optimizer._commit(first)
        self.assertEqual(self.optimizer.current, second.after)

    def test_wrong_gradient_width_leaves_checkpoint_intact(self):
        with self.assertRaisesRegex(Invalid, 'step_width'):
            self.optimizer.take((1, 2))
        self.assertIs(self.optimizer.current, self.state)

    def test_overflow_leaves_all_state_intact(self):
        # TRAP-60: the first group can be evaluated before another overflows.
        state = Checkpoint.read({'weights': [10, -1.7e308], 'momentum': [2, 1.7e308]})
        optimizer = Optimizer(state)
        with self.assertRaisesRegex(Invalid, 'state_overflow'):
            optimizer.take((3, 1))
        self.assertIs(optimizer.current, state)
        self.assertEqual(optimizer.current.weights[0], 10)

    def test_rejects_nonfinite_and_misaligned_checkpoint(self):
        with self.assertRaisesRegex(Invalid, 'state_width'):
            Checkpoint.read({'weights': [1], 'momentum': [2, 3]})
        for bad in (True, '3', float('nan'), float('inf'), 10 ** 400):
            with self.subTest(bad=type(bad)), self.assertRaisesRegex(Invalid, 'state_value'):
                Checkpoint.read({'weights': [bad], 'momentum': [0]})

    def test_momentum_update_with_negative_gradient(self):
        self.assertEqual(transition(10, -8, -3), (17, -7))
        self.assertEqual(transition(10, -8, 4), (10, 0))

    def test_zero_gradient_still_consumes_momentum_in_the_dense_update(self):
        self.assertEqual(self.optimizer.take([0, 0, 0]), (0, 1, 2))
        self.assertEqual(self.optimizer.current.weights, (98, 197, 296))
        self.assertEqual(self.optimizer.current.momentum, (2, 3, 4))
        self.assertEqual(self.state.weights, (100, 200, 300))
        self.assertEqual(self.state.momentum, (4, 6, 8))

    def test_rejects_an_untyped_pending_update(self):
        with self.assertRaisesRegex(Invalid, 'step_checkpoint'):
            self.optimizer._commit({'weights': [0], 'momentum': [0]})
        self.assertIs(self.optimizer.current, self.state)
