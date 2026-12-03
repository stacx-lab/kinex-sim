"""Optional arithmetic for a finite, stepped clock. No Kinex imports or actions."""
from fractions import Fraction
from math import isfinite
from functools import wraps
import json


def _logged(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        try:
            value = fn(*args, **kwargs)
            line = json.dumps(dict(op=fn.__name__, ok=True, result=value), allow_nan=False)
        except Exception as exc:
            print(json.dumps(dict(op=fn.__name__, ok=False, reason=str(exc))))
            raise
        print(line)
        return value
    return run


def _ns(name, seconds):
    if type(seconds) not in (float, int) or (type(seconds) is float and not isfinite(seconds)) or seconds < 0:
        raise ValueError(f'{name}: expected finite nonnegative seconds, got {seconds!r}')
    return round(Fraction(str(seconds)) * 10**9)


@_logged
def move_wait(*end_s, settle_s):
    """One actual stages.move wait: final cumulative times, not segment times."""
    if len(end_s) not in (1, 2):
        raise ValueError('end_s: supply one or two arm plan end times')
    for end in end_s:
        if not _ns('end_s', end):
            raise ValueError(f'end_s={end!r}: need positive plan duration')
    _ns('settle_s', settle_s)
    return max(end_s) + settle_s


@_logged
def budget(used_s, limit_s, tick_s, waits):
    """Estimate full waits, not success: iterable of (label, actual wait seconds).

    Use one entry per world.wait (including each sequential grip), not per arm.
    Seconds normalized to nearest ns to discard float dust at tick boundaries.
    Remaining is whole available ticks BEFORE this candidate sequence.
    """
    used, limit, tick = (_ns(k, v) for k, v in [('used_s', used_s), ('limit_s', limit_s), ('tick_s', tick_s)])
    if not tick or used > limit:
        raise ValueError(f'need positive tick and used <= limit: tick_s={tick_s}, used_s={used_s}, limit_s={limit_s}')
    rows = []
    for name, wait_s in waits:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f'need wait label, got {name!r}')
        n = _ns(name, wait_s)
        rows.append((name, wait_s, (n + tick - 1) // tick))
    ticks = sum(row[2] for row in rows)
    remaining = (limit - used) // tick
    surplus = remaining - ticks
    return dict(used_s=used_s, limit_s=limit_s, tick_s=tick_s, waits=rows, ticks=ticks,
                remaining_ticks=remaining, surplus_ticks=surplus, deficit_ticks=max(0, -surplus))
