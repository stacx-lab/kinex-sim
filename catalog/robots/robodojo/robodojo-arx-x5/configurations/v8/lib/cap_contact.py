"""One reviewed stage at a stationary contact: preview, then separately move.

No sequence, ledger, jaw action or interpretation of contact. All scene and
motion parameters are caller measurements/choices. World metres, base degrees.
"""
from kinex.lib import stages as _s, tabletop as _t


from kinex.lib.contact_stages import _checked_args


@_checked_args('cap_preview')
async def preview(side, uv, *, feature_z, tcp_z, yaw, pitch, duration):
    """Return a dry one-point Plan at the native head mark. Never publishes.

    Keep uv and feature_z fixed for descent/withdrawal along one vertical lane;
    tcp_z is the selected pad-center destination, not the projection plane.
    Inspect the route yourself; reachable endpoints do not prove clearance.
    """
    def point():
        # _plan_tcp consumes this inside its outcome boundary. Thus projection,
        # input, state, and IK errors produce the same single diagnostic.
        u, v = _t._vec(uv, 2)
        x, y, _ = _t._on_plane(u, v, feature_z)
        yield (x, y, tcp_z, yaw, pitch)

    return await _s._plan_tcp('cap_preview', side, point(), [duration], False, 5)


@_checked_args('cap_move')
async def move(plan, *, settle):
    """Send just ONE reviewed preview. Wait, check arrival, return joint residuals.

    No latent next stage, retries, or claim of physical contact. On interruption
    consult the move phase and measured scene; do not replay a possible touch.
    """
    if not isinstance(plan, _s.Plan) or len(plan.points) != 1:
        with _s._outcome('cap_move'):
            raise ValueError('need one reviewed single-point preview for one arm')
    # Delegate outcome reporting, stale-seed check, transport, tracking and
    # stop handling without hiding any of their diagnostics behind another log.
    return await _s._move('cap_move', plan, settle)
