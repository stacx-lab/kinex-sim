"""Extrapolate one observed material mark; no devices, waits, motion or grasp decision."""
import math
from numbers import Integral, Real

from kinex.lib.tabletop import _operation


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError('need finite real measurements')
    return float(x)


def _in_frame(frame, xy):
    if frame == 'head_px' and not (0 <= xy[0] < 640 and 0 <= xy[1] < 480):
        raise ValueError('mark outside fixed native head image')


def _sample(sample):
    ns, frame, mark, xy = sample
    if isinstance(ns, bool) or not isinstance(ns, Integral) or ns < 0:
        raise ValueError('need nonnegative integer exposure_ns from the image header')
    if frame not in ('head_px', 'world_xy_m'):
        raise ValueError('use fixed native head_px or registered world_xy_m')
    if not isinstance(mark, str) or not mark.strip():
        raise ValueError('name the distinctive material point')
    x, y = xy
    xy = (_number(x), _number(y))
    _in_frame(frame, xy)
    return int(ns), frame, mark, xy


@_operation
def lead(first, second, seconds_to_contact):
    """Each sample: (exposure_ns, frame, feature_id, (x,y)). Seconds from SECOND exposure
    to intended contact under the actual schedule, not wall time. Report constant-velocity
    forecast in input units, not a TCP. Caller establishes identity, synchronized views,
    fixed frame, contact-time interval, visibility and working margins; no detector here.
    """
    a, fa, ma, p = _sample(first)
    b, fb, mb, q = _sample(second)
    if fa != fb or ma != mb:
        raise ValueError('need the same material point in the same stationary frame')
    if b <= a:
        raise ValueError('exposures must be strictly increasing')
    h = _number(seconds_to_contact)
    if h < 0:
        raise ValueError('seconds_to_contact must be nonnegative from the latest exposure')
    if p == q:
        raise ValueError('no resolved displacement; do not infer a belt speed')
    dt = (b-a)/1e9
    velocity = [(y-x)/dt for x, y in zip(p, q)]
    delta = [v*h for v in velocity]
    predicted = [x+d for x,d in zip(q,delta)]
    _in_frame(fb, predicted)
    return dict(frame=fb, feature=mb, elapsed_s=dt, horizon_s=h, velocity_xy_per_s=velocity,
                lead_xy=delta, predicted_xy=predicted)
