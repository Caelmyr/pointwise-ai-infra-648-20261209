"""Prepare a controller order from a captured worker snapshot."""
from ..errors import Invalid
from .orders import Order, cycle_id, identifier
from .worker import Window


FIELDS = {'batch', 'workers'}


def archive_order(row, width):
    """Sum exactly before any device topology or live arrival order is chosen."""
    if type(row) is not dict or row.keys() not in (FIELDS, FIELDS | {'cycle'}):
        raise Invalid('capture_fields')
    batch = identifier(row['batch'])
    cycle = cycle_id(row['cycle']) if 'cycle' in row else None
    packets = row['workers']
    if type(packets) is not list or len(packets) != 3:
        raise Invalid('capture_workers')
    shape = Order(batch, (0,) * width, cycle)
    check = Window(shape)
    for packet in packets:
        if type(packet) is not dict or packet.keys() != {'worker', 'grad'}:
            raise Invalid('capture_packet')
        check.add({**shape.identity, **packet})
    captured = check.finish()
    summed = tuple(sum(terms) for terms in zip(*captured.vectors, strict=True))
    return Order(batch, summed, cycle)


def capture_record(control, packets):
    """Form a work archive that describes data but makes no arrival claim."""
    batch = identifier(control['batch'])
    source = {'batch': batch}
    if 'cycle' in control:
        source['cycle'] = cycle_id(control['cycle'])
    source['workers'] = [{'worker': packet['worker'], 'grad': packet['grad']} for packet in packets]
    return source
