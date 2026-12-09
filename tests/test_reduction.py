import unittest

from rounding_relay.errors import Invalid
from rounding_relay.reduction import Direction, Reduction, Topology, binary32, inspect, read


class TestReduction(unittest.TestCase):
    def setUp(self):
        large = 1 << 25
        self.split = ((large, 1, 2), (-large, large, 3), (1, -large, 4))

    def test_round_to_even_ties(self):
        # TRAP-56: near-cancellation at a tie changes the actual device sum.
        self.assertEqual(binary32((1 << 24) + 1), 1 << 24)
        self.assertEqual(binary32((1 << 24) + 3), (1 << 24) + 4)
        self.assertEqual(binary32(-((1 << 24) + 3)), -((1 << 24) + 4))

    def test_exact_integer_sum_differs_between_trees(self):
        topology = Topology(self.split)
        self.assertEqual(topology.reference(), (1, 1, 9))
        self.assertEqual(topology.evaluate(Direction.LEFT), (1, 0, 9))
        self.assertEqual(topology.evaluate(Direction.RIGHT), (0, 1, 9))

    def test_reversed_arrival_exchanges_measured_directions(self):
        forward = Topology(self.split)
        reverse = Topology(self.split[::-1])
        self.assertEqual(forward.reference(), reverse.reference())
        self.assertEqual(forward.evaluate(Direction.LEFT), reverse.evaluate(Direction.RIGHT))
        self.assertEqual(forward.evaluate(Direction.RIGHT), reverse.evaluate(Direction.LEFT))

    def test_materialized_directions_have_stable_values(self):
        mutable = [list(row) for row in self.split]
        topology = Topology(mutable)
        first = read(topology, (1, 1, 9), Direction.LEFT)
        mutable[0][0] = 11
        second = read(topology, (1, 1, 9), Direction.RIGHT)
        self.assertEqual(first.matches(), (0, 2))
        self.assertEqual(second.matches(), (1, 2))
        self.assertEqual(first.public()['observed'], [1, 0, 9])

    def test_rejects_bad_shape_and_arity(self):
        with self.assertRaisesRegex(Invalid, 'topology_arity'):
            Topology(((1,), (2,)))
        with self.assertRaisesRegex(Invalid, 'topology_width'):
            Topology(((1, 2), (3,), (4,)))
        with self.assertRaisesRegex(Invalid, 'reduction_shape'):
            Reduction(Direction.LEFT, (1,), (1, 2))

    def test_bad_direction_and_cold_mismatch_do_not_make_results(self):
        topology = Topology(self.split)
        with self.assertRaisesRegex(Invalid, 'reference_mismatch'):
            read(topology, (1, 0, 9), Direction.RIGHT)
        with self.assertRaisesRegex(Invalid, 'topology_direction'):
            topology.evaluate('middle')

    def test_trace_keeps_intermediate_round_and_group_identity(self):
        topology = Topology(self.split)
        group, = inspect(topology, [0])
        self.assertEqual(group['group'], 0)
        self.assertEqual(group['values'], [1 << 25, -(1 << 25), 1])
        self.assertEqual(group['trees']['left'], {'intermediate': 0, 'measured': 1, 'expected': 1, 'difference': 0})
        self.assertEqual(group['trees']['right'], {'intermediate': -(1 << 25), 'measured': 0,
                                                   'expected': 1, 'difference': -1})

    def test_trace_does_not_accept_negative_index(self):
        topology = Topology(self.split)
        with self.assertRaisesRegex(Invalid, 'trace_index'):
            inspect(topology, [-1])
        measured = read(topology, (1, 1, 9), Direction.RIGHT)
        with self.assertRaisesRegex(Invalid, 'trace_index'):
            measured.error_at(True)

    def test_boundaries_match_an_integer_oracle_over_cancelling_triples(self):
        def round_integer(value):
            quantum = 1 << max(0, abs(value).bit_length() - 24)
            q, r = divmod(abs(value), quantum)
            rounded = (q + (r * 2 > quantum or (r * 2 == quantum and q % 2 == 1))) * quantum
            return rounded if value >= 0 else -rounded

        for value in ((1 << 24) - 1, 1 << 24, (1 << 24) + 2, 1 << 25, 1 << 26):
            for small in (-3, -1, 0, 1, 3):
                a, b, c = value, -value, small
                instance = Topology(((a,), (b,), (c,)))
                self.assertEqual(instance.reference(), (small,))
                self.assertEqual(instance.evaluate(Direction.LEFT), (round_integer(round_integer(a + b) + c),))
                self.assertEqual(instance.evaluate(Direction.RIGHT), (round_integer(a + round_integer(b + c)),))

    def test_all_zero_and_signed_zero_share_one_exact_observable_value(self):
        columns = ((0, 0, 1), (0, 0, -1), (0, 0, 0))
        topology = Topology(columns)
        for direction in Direction:
            result = read(topology, (0, 0, 0), direction)
            self.assertEqual(result.observed, (0, 0, 0))
            self.assertEqual(result.matches(), (0, 1, 2))
            self.assertEqual(result.public()['tree'], direction.value)
