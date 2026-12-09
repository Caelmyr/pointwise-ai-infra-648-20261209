import io
import unittest

from rounding_relay.errors import Invalid
from rounding_relay.intake import Controller, Order, archive_order, capture_record, receive
from rounding_relay.intake.worker import gradient
from rounding_relay.wire import encode


def packet(worker, grad, batch='run', **extra):
    return {'batch': batch, 'worker': worker, 'grad': grad, **extra}


class TestIntake(unittest.TestCase):
    def setUp(self):
        self.order = Order.read({'batch': 'run', 'cold': [1, 9]}, 2)

    def read(self, rows, order=None):
        lines = b''.join(encode(item) if type(item) is dict else item for item in rows)
        reports = []
        value = receive(io.BytesIO(lines), order or self.order, reports.append)
        return value, reports

    def test_arrival_preserves_receipt_order(self):
        # TRAP-31: capture identity cannot replace ordered physical arrival.
        source = [packet('c', [1, 4]), packet('a', [1 << 25, 2]), packet('b', [-(1 << 25), 3])]
        batch, reports = self.read(source)
        self.assertEqual(batch.identities, ('c', 'a', 'b'))
        self.assertEqual(batch.vectors, ((1, 4), (1 << 25, 2), (-(1 << 25), 3)))
        self.assertEqual(reports, [])

    def test_duplicate_cannot_overwrite_an_accepted_worker(self):
        source = [packet('a', [1, 2]), packet('a', [9, 9]), packet('b', [0, 3]), packet('c', [0, 4])]
        batch, reports = self.read(source)
        self.assertEqual(batch.vectors[0], (1, 2))
        self.assertEqual(batch.identities, ('a', 'b', 'c'))
        self.assertEqual(reports, [{'batch': 'run', 'worker_error': 'invalid_return'}])

    def test_invalid_payload_leaves_worker_available(self):
        source = [b'\xff\n', packet('a', [1]), packet('a', [1, 2]), packet('b', [0, 3]), packet('c', [0, 4])]
        batch, reports = self.read(source)
        self.assertEqual(batch.vectors, ((1, 2), (0, 3), (0, 4)))
        self.assertEqual(len(reports), 2)
        self.assertTrue(all(item['worker_error'] == 'invalid_return' for item in reports))

    def test_old_cycle_packet_is_ignored(self):
        # TRAP-32: old packets may still be in flight for a reused batch label.
        order = Order.read({'batch': 'run', 'cycle': 4, 'cold': [1, 9]}, 2)
        source = [packet('a', [1, 2], cycle=3), packet('b', [0, 3], cycle=4),
                  packet('a', [1, 2], cycle=4), packet('c', [0, 4], cycle=4)]
        batch, reports = self.read(source, order)
        self.assertEqual(batch.identities, ('b', 'a', 'c'))
        self.assertEqual(batch.vectors, ((0, 3), (1, 2), (0, 4)))
        self.assertEqual(reports, [{'batch': 'run', 'cycle': 4, 'worker_error': 'invalid_return'}])

    def test_incomplete_eof_returns_no_batch(self):
        batch, reports = self.read([packet('a', [0, 0]), packet('c', [1, 9])])
        self.assertIsNone(batch)
        self.assertFalse(reports)

    def test_cycles_increase_across_different_batch_labels(self):
        controller = Controller(2)
        order = controller.accept({'batch': 'one', 'cold': [1, 9], 'cycle': 4})
        self.assertEqual(order.ready(), {'batch': 'one', 'cycle': 4, 'ready': True})
        with self.assertRaisesRegex(Invalid, 'old_cycle'):
            controller.accept({'batch': 'two', 'cold': [1, 9], 'cycle': 4})
        order = controller.accept({'batch': 'two', 'cold': [1, 9], 'cycle': 5})
        self.assertEqual(order.identity, {'batch': 'two', 'cycle': 5})

    def test_order_rejects_width_and_boolean_values(self):
        with self.assertRaisesRegex(Invalid, 'order_width'):
            Order.read({'batch': 'run', 'cold': [1]}, 2)
        with self.assertRaisesRegex(Invalid, 'cold_value'):
            Order.read({'batch': 'run', 'cold': [True, 2]}, 2)
        with self.assertRaisesRegex(Invalid, 'cycle_id'):
            Order.read({'batch': 'run', 'cold': [1, 2], 'cycle': False}, 2)

    def test_worker_limits_match_integer_binary32_grid(self):
        for value in (0, 1 << 26, -(1 << 26), (1 << 24) + 2):
            self.assertEqual(gradient(value), value)
        for value in (False, float(3), (1 << 24) + 1, -(1 << 26) - 8):
            with self.subTest(value=value), self.assertRaises(Invalid):
                gradient(value)

    def test_archive_exact_totals_ignore_archive_order(self):
        workers = [packet('b', [-(1 << 25), 3]), packet('c', [1, 4]), packet('a', [1 << 25, 2])]
        control = {'batch': 'run', 'cold': [1, 9], 'cycle': 7}
        first = archive_order(capture_record(control, workers), 2)
        second = archive_order(capture_record(control, workers[::-1]), 2)
        self.assertEqual(first, second)
        self.assertEqual(first.cold, (1, 9))
        self.assertEqual(first.identity, {'batch': 'run', 'cycle': 7})

    def test_capture_rejects_duplicate_worker(self):
        workers = [packet('b', [0]), packet('b', [1]), packet('a', [1])]
        record = capture_record({'batch': 'run'}, workers)
        with self.assertRaisesRegex(Invalid, 'duplicate_return'):
            archive_order(record, 1)
