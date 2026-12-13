"""Preview a base/world-axis bank or lean on either arm, or construct a level side-entry pair. Never actuates."""
import numpy as np
from kinex.lib import axialmotion, tabletop


async def plan_bank(side, rows, durations=None, *, frame, axis_xyz, base_ypr_deg, offset_xyz):
    """Return a stages.Plan; do not move. Each row is (world mark x,y,z m,
    signed degrees FROM the reference attitude, not a delta from the last row).
    Supply a unit axis in 'world' or 'base', reference arm-base yaw/pitch/roll
    (degrees), and WORLD mark minus TCP in the reference grip (m; 0,0,0 for
    TCP). Optional durations are per segment, seconds. Logs once and raises on
    invalid data or IK failure; no partial Plan. Not a clearance check.
    """
    from kinex.lib import stages

    def target(s, x, y, z, angle):
        # _plan_tcp owns the outcome; don't invoke bank_pose's print wrapper.
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            pose = axialmotion.bank_pose.__wrapped__(
                (x, y, z), offset_xyz, base_ypr_deg, axis_xyz, angle, frame)
            return tabletop._flange_target(s, *pose)

    return await stages._plan_tcp('plan_bank', side, rows, durations, False, 4, target_fn=target)


@tabletop._operation
def level_entry(outside_xy, contact_xyz, yaw_deg, pitch_deg):
    """Two stages.plan rows only: world TCP metres, fixed arm-base degrees.
    Caller identifies free outside XY at contact height and reviews the route
    TO it separately. Heading is not inferred from the XY displacement.
    Returns None on malformed geometry. No IK, grip, lift or motion.
    """
    u, v = tabletop._vec(outside_xy, 2)
    x, y, z = tabletop._vec(contact_xyz, 3)
    yaw, pitch = tabletop._vec([yaw_deg, pitch_deg], 2)
    if (u, v) == (x, y):
        raise ValueError(f'outside and contact coincide at ({u:g},{v:g}); mark a free standoff outside the object at contact height')
    return [[u, v, z, yaw, pitch], [x, y, z, yaw, pitch]]
