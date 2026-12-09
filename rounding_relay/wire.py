"""Line-delimited messages on the two independent station channels."""
import json

from .errors import Invalid


def unique(items):
    fields = dict(items)
    if len(fields) != len(items):
        raise Invalid('duplicate_field')
    return fields


def nonfinite(_):
    raise Invalid('nonfinite_json')


def parse(line):
    try:
        return json.loads(line, object_pairs_hook=unique, parse_constant=nonfinite)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise Invalid('invalid_json') from exc


def lines(stream):
    """Skip empty physical lines while keeping errors local to one line."""
    for line in stream:
        if not line.strip():
            continue
        try:
            row = parse(line)
        except Invalid as exc:
            yield None, exc
        else:
            yield row, None


def encode(row):
    return (json.dumps(row, separators=(',', ':'), ensure_ascii=True, allow_nan=False) + '\n').encode('utf-8')


def send(stream, row):
    stream.write(encode(row))
    stream.flush()
