"""Register a straight, fixed-attitude entry of a measured feature; no IK or motion."""
import math
from kinex.lib import tabletop as _t


@_t._operation
def line(tcp_xyz, held_xyz, entry_xyz, end_xyz, *, first_m=None):
    """Return world pad centers (metres) for aligning a held point then advancing it on a measured line.

    tcp_xyz and held_xyz are measured in the SAME final carried attitude. entry_xyz and end_xyz are two distinct desired positions of that very point (e.g. aperture center just at shaft tip, then inboard on shaft). All points in one world frame. Result keys align, end, witness (None unless requested), travel_m, remaining_m. Optional first_m puts one witness *within*, not beyond, the original stroke. No orientation, depth choice, feasibility, collision or progress test. Preview separately at unchanged facing and compare actual material at each physical stop. Remeasure after a grip or receiver shift. Invalid inputs return None and a diagnostic."""
    tcp, held, entry, end = (_t._vec(p,3) for p in (tcp_xyz,held_xyz,entry_xyz,end_xyz))
    step = end - entry
    length = math.hypot(*step)
    if not math.isfinite(length) or length == 0:
        raise ValueError(f'entry-to-end distance {length:g} m: measure two distinct positions of the same working feature')
    align = tcp + (entry-held)
    witness = None
    first = 0.
    if first_m is not None:
        first, = _t._vec([first_m],1)
        if not 0 < first < length:
            raise ValueError(f'witness {first:g} m outside open interval (0,{length:g}); use the original end without a split or choose a shorter witness')
        witness = (align + (first/length)*step).tolist()
    return dict(align=align.tolist(), end=(align+step).tolist(), witness=witness,
                travel_m=length, remaining_m=float(length-first))
