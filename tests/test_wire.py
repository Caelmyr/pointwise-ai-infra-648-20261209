import io
import unittest

from rounding_relay.errors import Invalid
from rounding_relay.wire import encode, lines, parse, send


class TestWire(unittest.TestCase):
    def test_duplicate_and_nonfinite_frames_are_rejected(self):
        for frame in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}', b'\xff'):
            with self.subTest(frame=frame), self.assertRaisesRegex(Invalid, 'invalid_json'):
                parse(frame)

    def test_line_recovery_and_whitespace(self):
        source = io.BytesIO(b'\n  \t\nnot-json\n{"x":3}\n')
        rejected, accepted = list(lines(source))
        self.assertIsNone(rejected[0])
        self.assertEqual(rejected[1].code, 'invalid_json')
        self.assertEqual(accepted, ({'x': 3}, None))

    def test_round_trip_and_write_boundaries(self):
        sink = io.BytesIO()
        first = {'batch': '暖流', 'cold': [1, 4]}
        second = {'batch': 'warm', 'cold': [1, 0]}
        send(sink, first)
        send(sink, second)
        self.assertEqual(sink.getvalue(), encode(first) + encode(second))
        self.assertEqual([row for row, _ in lines(io.BytesIO(sink.getvalue()))], [first, second])
