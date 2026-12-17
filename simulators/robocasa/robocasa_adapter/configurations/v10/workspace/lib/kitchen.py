"""PandaOmron kitchen toolkit (skill kitchen-playbook; finish(K.api()) lists signatures): look, find, IK, move, carry.

Frames: every position is in base:base (chassis origin, x forward, y left, z up) unless a name says odom.
odom = the base pose (x, y, yaw) relative to where the episode started. The arm base sits at
(0, 0, 0.7 + torso) in base:base. TCP = flange * Rz(-90 deg) * (0, 0, 0.097): TCP z is the approach
axis (fingers point along it), TCP x is the finger-closing axis. Rotations are 3x3 numpy matrices.
Only waits advance the stepped simulation; reading cameras, FK and IK cost no sim time.
Every function that acts prints one JSON line {"op": ..., ...} saying what it measured.
"""
import json
import math
import re

import numpy as np

from kinex import device, world

ARM = [f"robot0_joint{i}" for i in range(1, 8)]
TORSO = "mobilebase0_joint_torso_height"
HOME = [-0.01612974, -1.03446714, -0.02397936, -2.27550888, 0.03932365, 1.51639493, 0.69615947]
LIMITS = np.array([[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698],
                   [-2.8973, 2.8973], [-0.0175, 3.7525], [-2.8973, 2.8973]])
TORSO_MAX = 0.34
ARM_BASE_Z = 0.7          # arm base above base:base at torso 0
TCP_OFFSET = 0.097        # TCP along flange z
CAMERAS = ("camera_left", "camera_right", "camera_wrist")
BASE_DEADBAND = 0.26      # normalized linear command that barely moves the base (v ~ cmd - 0.26 m/s)
BASE_DEADBAND_W = 0.15    # normalized angular command deadband (full scale 1.5 rad/s)
GRIP_TRAVEL_S = 0.5       # the applied grip command moves 0.2 per 0.05 s: open->closed in 0.5 s

_RZ_M90 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # Rz(-90 deg)
_model = None


class EpisodeEnded(RuntimeError):
    """The episode ended during a wait (success, time limit or sim failure); the message says which."""


def _emit(op, **fields):
    rec = {"op": op}
    for k, v in fields.items():
        if isinstance(v, np.ndarray):
            v = v.tolist()
        if isinstance(v, float):
            v = round(v, 4)
        if isinstance(v, list):
            v = [round(float(x), 4) if isinstance(x, (float, np.floating)) else x for x in v]
        rec[k] = v
    print(json.dumps(rec, default=str))
    return rec


def _ended(msg):
    return isinstance(msg, str) and "episode" in msg and ("ended" in msg or "done" in msg)


async def wait(seconds):
    """Advance sim time by seconds through the world's wait service; raise EpisodeEnded (after printing it) when
    the episode ends. The service reply is checked too: a wait the episode ended during can return normally with
    "episode ended ..." in its message (world.wait alone then hid a success until the next wait)."""
    try:
        r = await device("world").service("wait")(seconds=float(max(0.0, seconds)))
    except Exception as e:  # OperationError carries the world's message
        msg = str(e)
        if _ended(msg):
            _emit("episode_ended", message=msg)
            raise EpisodeEnded(msg) from None
        _emit("wait_failed", message=msg)
        raise
    msg = getattr(r, "message", "")
    if _ended(msg):
        _emit("episode_ended", message=msg)
        raise EpisodeEnded(msg)
    if getattr(r, "success", True) is False:  # a command a device refused since the last reply
        _emit("wait_failed", message=msg)
        raise RuntimeError(f"wait refused: {msg}")
    return getattr(r, "time_s", None)


# ---------------------------------------------------------------- rotations
def quat_from_matrix(R):
    """[qx, qy, qz, qw] of a 3x3 rotation matrix."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q)
    return (q / np.linalg.norm(q)).tolist()


def matrix_from_quat(q):
    """3x3 rotation matrix of [qx, qy, qz, qw]."""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_axes(approach, closing):
    """TCP rotation whose z (approach) is `approach` and x (finger closing) is `closing`, both base:base."""
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    x = np.asarray(closing, float)
    x = x - z * float(x @ z)
    if np.linalg.norm(x) < 1e-6:
        raise ValueError("closing axis is parallel to the approach axis")
    x = x / np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def rot_down(close_yaw=math.pi / 2):
    """TCP pointing straight down; fingers close along (cos close_yaw, sin close_yaw, 0) (default base y)."""
    return rot_axes([0, 0, -1], [math.cos(close_yaw), math.sin(close_yaw), 0])


def rot_forward(pitch_deg=0.0, yaw_deg=0.0):
    """TCP pointing horizontally along yaw_deg (0 = base +x), tipped down by pitch_deg; fingers close horizontally."""
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    a = [math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)]
    return rot_axes(a, [-math.sin(y), math.cos(y), 0])


def angle_between(Ra, Rb):
    """Rotation angle (rad) between two rotation matrices."""
    c = (np.trace(np.asarray(Ra).T @ np.asarray(Rb)) - 1) / 2
    return float(math.acos(max(-1.0, min(1.0, c))))


# ---------------------------------------------------------------- frames
def wrap(a):
    """Angle(s) wrapped to (-pi, pi] (float or array)."""
    if np.ndim(a):
        return np.arctan2(np.sin(a), np.cos(a))
    return math.atan2(math.sin(a), math.cos(a))


def to_odom(p_base, odom):
    """Point(s) in base:base -> odom frame, given odom = (x, y, yaw) of the base."""
    p = np.array(p_base, float)
    c, s = math.cos(odom[2]), math.sin(odom[2])
    out = p.copy()
    out[..., 0] = odom[0] + c * p[..., 0] - s * p[..., 1]
    out[..., 1] = odom[1] + s * p[..., 0] + c * p[..., 1]
    return out


def to_base(p_odom, odom):
    """Point(s) in odom -> base:base, given odom = (x, y, yaw) of the base now."""
    p = np.array(p_odom, float)
    c, s = math.cos(odom[2]), math.sin(odom[2])
    dx, dy = p[..., 0] - odom[0], p[..., 1] - odom[1]
    out = p.copy()
    out[..., 0] = c * dx + s * dy
    out[..., 1] = -s * dx + c * dy
    return out


# ---------------------------------------------------------------- state
async def arm_q():
    """Measured arm joints (7,)."""
    return np.array((await device("arm").topic("joint_state").next()).position, float)


async def torso_h():
    """Measured torso lift height (m)."""
    return float((await device("torso").topic("joint_state").next()).position[0])


async def odom():
    """Base pose (x, y, yaw) in the episode-start odom frame."""
    o = await device("base").topic("odometry").next()
    p, q = o.pose.pose.position, o.pose.pose.orientation
    return np.array([p.x, p.y, 2 * math.atan2(q.z, q.w)], float)


async def state():
    """Joints, torso, applied grip command, odom, TCP pose and sim time/budget in one dict."""
    q, h, od = await arm_q(), await torso_h(), await odom()
    g = float((await device("gripper").topic("joint_state").next()).position[0])
    pos, R = tcp_fk(q, h)
    now = await world.now()
    return {"q": q.round(4).tolist(), "torso": round(h, 4), "grip_cmd": round(g, 3),
            "odom": od.round(4).tolist(), "tcp": pos.round(4).tolist(),
            "tcp_approach": R[:, 2].round(3).tolist(), "tcp_closing": R[:, 0].round(3).tolist(),
            "time_s": now[0], "used_s": now[1], "max_s": now[2]}


async def look(cameras=CAMERAS):
    """state() plus every camera's current image; returns (info, images) -> finish(info, file=images)."""
    from kinex.lib import images as _img
    info = await state()
    ims = []
    for cam in cameras:
        im, _ = await _img.camera_frame(cam)
        ims.append(im)
    info["images"] = list(cameras)
    _emit("look", time_s=info["time_s"], max_s=info["max_s"], tcp=info["tcp"], odom=info["odom"])
    return info, ims


# ---------------------------------------------------------------- kinematics
def model():
    """The arm's kinematic model (cached)."""
    global _model
    if _model is None:
        from kinex.lib import kinematics
        _model = kinematics.joint_model("arm")
    return _model


def _T(pose_obj):
    m = pose_obj.as_matrix() if hasattr(pose_obj, "as_matrix") else np.asarray(pose_obj)
    return np.asarray(m, float).reshape(4, 4)


def tcp_fk(q, torso=0.0):
    """(TCP position (3,), TCP rotation 3x3) in base:base for arm joints q at torso height."""
    T = _T(model().fk(list(map(float, q))))
    Rf = T[:3, :3]
    pos = T[:3, 3] + TCP_OFFSET * Rf[:, 2] + np.array([0, 0, ARM_BASE_Z + torso])
    return pos, Rf @ _RZ_M90


def link_points(q, torso=0.0, links=("link3", "link4", "link5", "link6", "link7", "flange")):
    """Dict {link name: position (3,)} in base:base of the arm links plus "tcp" (for clearance checks)."""
    off = np.array([0, 0, ARM_BASE_Z + torso])
    out = {l: _T(model().fk(list(map(float, q)), l))[:3, 3] + off for l in links}
    out["tcp"] = tcp_fk(q, torso)[0]
    return out


LINK_RADIUS = 0.04   # arm links are 6-8 cm thick: their surface is about this far from the sampled centre line


def _body_parts(q, torso=0.0, n_seg=5):
    names = ["link1", "link2", "link3", "link4", "link5", "link6", "link7", "flange"]
    off = np.array([0, 0, ARM_BASE_Z + torso])
    L = [off.copy()] + [_T(model().fk(list(map(float, q)), l))[:3, 3] + off for l in names]
    links = [a + s * (b - a) for a, b in zip(L[:-1], L[1:]) for s in np.linspace(0, 1, n_seg)]
    tcp, R = tcp_fk(q, torso)
    hand = []
    for d in (0.0, 0.04, 0.09):                    # along -approach from the TCP
        for w in (-0.1, -0.05, 0.0, 0.05, 0.1):    # along the closing axis (hand body is ~0.2 m wide)
            if d == 0.0 and abs(w) > 0.045:
                continue
            for hh in (-0.03, 0.03):
                hand.append(tcp - d * R[:, 2] + w * R[:, 0] + hh * R[:, 1])
    return np.array(links), np.array(hand)


def body_points(q, torso=0.0, n_seg=5):
    """Array of sample points (base:base): arm link centre lines plus a box around the hand and fingers."""
    links, hand = _body_parts(q, torso, n_seg)
    return np.vstack([links, hand])


ROBOT_BOXES = (((-0.75, -0.40, -0.05), (0.22, 0.40, 0.45)),     # base body
               ((-0.25, -0.22, 0.40), (0.10, 0.22, 0.75)),     # torso column up to the arm base (+ torso height)
               ((-0.75, -0.55, 0.45), (-0.25, 0.55, 2.00)),    # camera mast behind the arm (+ torso height)
               ((0.05, -0.10, 1.52), (0.24, 0.10, 1.75)))      # camera-mount residue over the arm base (+ torso height)


def slab(corner, edge1, edge2, step=0.02):
    """Synthetic points on the parallelogram corner + s*edge1 + t*edge2 (s, t in 0..1), every `step` m: add them to a
    cloud for what the cameras miss (open door panels and bins, shelf lips, unit undersides, the held item's extent)
    before K.clearance / K.move_path - planned clearances passed while such parts were hit in 6+ tasks."""
    c, e1, e2 = (np.asarray(v, float) for v in (corner, edge1, edge2))
    n1 = max(2, int(np.ceil(np.linalg.norm(e1) / step)) + 1)
    n2 = max(2, int(np.ceil(np.linalg.norm(e2) / step)) + 1)
    s_, t_ = np.meshgrid(np.linspace(0, 1, n1), np.linspace(0, 1, n2))
    pts = c + s_.reshape(-1, 1) * e1 + t_.reshape(-1, 1) * e2
    _emit("slab", n=len(pts))
    return pts


def drop_robot(P, C=None, q=None, torso=0.0, r=0.15, r_hand=0.05, streak=0.45, streak_r=0.03):
    """Returns P flattened to Nx3 (or (P, C)) without the robot's own points for posture q at capture time: arm links
    within r of their centre lines, hand within r_hand of its box, base/torso/camera-mast boxes, and the stray
    streak along the approach axis (within streak_r of it, up to streak m ahead of the TCP; 0 keeps it - use 0 to
    measure an item right under a hovering hand: the cut removed its middle).
    With r 0.08-0.11 elbow points stayed and read as 0.3-4 cm obstacles; 0.14-0.16 removed them. The streak caused
    most other false refusals. Real obstacles inside these zones at capture time are removed too: clearance cannot
    read below ~r - LINK_RADIUS next to the arm, nor see what sits right ahead of the fingers."""
    P = np.asarray(P, float).reshape(-1, 3)
    keep = np.isfinite(P).all(1)
    for k, (lo, hi) in enumerate(ROBOT_BOXES):
        lo, hi = np.array(lo), np.array(hi) + [0.0, 0.0, torso if k else 0.0]
        with np.errstate(invalid="ignore"):
            keep &= ~np.all((P >= lo) & (P <= hi), axis=1)
    if q is not None:
        links, hand = _body_parts(q, torso)
        for b in links:
            keep &= np.linalg.norm(P - b, axis=1) > r
        for b in hand:
            keep &= np.linalg.norm(P - b, axis=1) > r_hand
        if streak:
            p, R = tcp_fk(q, torso)
            v = P - p
            along = v @ R[:, 2]
            off = np.linalg.norm(v - np.outer(along, R[:, 2]), axis=1)
            with np.errstate(invalid="ignore"):
                keep &= ~((along > -0.02) & (along < streak) & (off < streak_r))
    return (P[keep], np.asarray(C).reshape(-1, 3)[keep]) if C is not None else P[keep]


def clearance(qs, P, torso=0.0, ignore=None, ignore_r=0.06, exclude_q=None, capture_torso=None):
    """(distance m, closest scene point): surface clearance of the arm (link centre lines minus LINK_RADIUS) and hand
    box over postures qs to scene points P (base:base). Skips points within ignore_r of `ignore` (the object to
    grasp or press) and, with exclude_q (posture when P was taken, at capture_torso, default torso), the robot itself.
    Below about 0.02 the path touches something. Build P from the torso cameras: wrist clouds carry stray pixels
    along the fingers."""
    ct = torso if capture_torso is None else capture_torso
    Q = drop_robot(P, None, exclude_q, ct)
    if ignore is not None:
        for g in np.atleast_2d(np.asarray(ignore, float)):     # one point or a list of points
            Q = Q[np.linalg.norm(Q - g, axis=1) > ignore_r]
    if len(Q) == 0:
        return float("inf"), None
    if len(Q) > 40000:
        Q = Q[np.random.default_rng(0).choice(len(Q), 40000, replace=False)]
    best, where = float("inf"), None
    for q in (qs if np.ndim(qs) == 2 else [qs]):
        links, hand = _body_parts(q, torso)
        for pts, rad in ((links, LINK_RADIUS), (hand, 0.0)):
            for b in pts:
                d = np.linalg.norm(Q - b, axis=1)
                k = int(np.argmin(d))
                if d[k] - rad < best:
                    best, where = float(d[k] - rad), Q[k]
    return best, where


def _flange_target(pos, R, torso):
    Rf = np.asarray(R, float) @ _RZ_M90.T
    pf = np.asarray(pos, float) - TCP_OFFSET * Rf[:, 2] - np.array([0, 0, ARM_BASE_Z + torso])
    return list(map(float, pf)) + quat_from_matrix(Rf)


class IKFailed(ValueError):
    """No arm posture near the seed reaches the TCP pose; .details has reason and errors."""

    def __init__(self, msg, details=None):
        super().__init__(msg)
        self.details = details if details is not None else {}


def _margin(q):
    """Smallest distance (rad) of any joint from its limit."""
    q = np.asarray(q, float)
    return float(np.min(np.minimum(q - LIMITS[:, 0], LIMITS[:, 1] - q)))


IK_BUDGET_S = 100.0  # IK compute seconds per program before ik() refuses (the exec times out at 120 s wall)
_IK_SPENT = [0.0, 0.0]   # [IK seconds in the current burst, time of the last IK call]


def ik(pos, R, seed, torso=0.0, pos_tol=2e-3, rot_tol=1e-2, accept_m=5e-3, accept_rad=0.03,
       allow_posture_change=True, free_axis=None, fallback=True, min_margin=0.1):
    """Arm joints placing the TCP at pos with rotation R (base:base); raises IKFailed (never returns None).

    A solution near `seed` that keeps every joint at least min_margin rad from its limits is returned at once.
    Otherwise (fallback=True) it also solves from postures that solved hard reaches before (seeds_for(pos)) and
    returns, among the FK-verified answers, the nearest to the seed that keeps the margin (else the one with the
    most margin): a joint at its limit cannot move further and jammed wrists in recorded episodes. The answer
    may be a distant posture (plan its sweep). fallback=False stays near the seed (straight lines).
    free_axis (flange frame): [0,0,1] frees rotation about the approach, [0,1,0] about the finger-closing axis
    (free pitch - it reached handles above the shoulder). Raises IKFailed with the reason and a hint. After
    IK_BUDGET_S (100) s of IK compute in one burst (no pause > 5 s) every call raises IKFailed (reason 'ik_budget') at once, so a
    search loop ends and the program can finish() before the 120 s exec timeout (hand-written IK grids timed out
    in 32 tasks; a failed fallback search costs ~0.6 s). With a longer exec timeout set K.IK_BUDGET_S = None (or higher) first."""
    import time as _time
    if _time.time() - _IK_SPENT[1] > 5.0:     # a pause > 5 s (motion, a new program) starts a new budget window
        _IK_SPENT[0] = 0.0
    if IK_BUDGET_S is not None and _IK_SPENT[0] > IK_BUDGET_S:
        raise IKFailed(f"ik_budget: {_IK_SPENT[0]:.0f} s of IK compute in this program (K.IK_BUDGET_S = {IK_BUDGET_S}); "
                       "finish() with what you have and narrow the search", {"reason": "ik_budget"})
    _t_ik = _time.time()
    try:
        return _ik_solve(pos, R, seed, torso, pos_tol, rot_tol, accept_m, accept_rad, allow_posture_change,
                         free_axis, fallback, min_margin)
    finally:
        _IK_SPENT[0] += _time.time() - _t_ik
        _IK_SPENT[1] = _time.time()


def _ik_solve(pos, R, seed, torso, pos_tol, rot_tol, accept_m, accept_rad, allow_posture_change, free_axis,
              fallback, min_margin):
    m = model()
    opts = {"position_tolerance_m": pos_tol, "rotation_tolerance_rad": rot_tol, "max_iterations": 400,
            "budget": {"max_attempts": 10, "attempt_time_s": 0.05, "max_time_s": 0.4}}
    if free_axis is not None:
        opts["free_axis"] = list(map(float, free_axis))
    names = list(getattr(m, "names", ARM))
    R = np.asarray(R, float)

    def vec(j):
        return None if j is None else np.array([j[n] for n in names] if isinstance(j, dict) else j, float)

    def verified(q):  # the solver's answer checked with FK (a flipped hand or a miss is not a solution)
        p, Rq = tcp_fk(q, torso)
        fa = None if free_axis is None else np.asarray(free_axis, float)
        if fa is None:
            ok_rot = angle_between(Rq, R) < 2 * accept_rad
        elif abs(fa[2]) > 0.9:   # free about the approach: the approach must match
            ok_rot = float(Rq[:, 2] @ R[:, 2]) > math.cos(2 * accept_rad)
        else:                    # free about another axis (e.g. the closing axis): that axis must match
            ok_rot = abs(float(Rq[:, 0] @ R[:, 0])) > math.cos(2 * accept_rad)
        return float(np.linalg.norm(p - np.asarray(pos, float))) < 2 * accept_m and ok_rot

    seed = np.clip(np.asarray(seed, float), LIMITS[:, 0] + 1e-4, LIMITS[:, 1] - 1e-4)
    target, first, sols = _flange_target(pos, R, torso), None, []
    seeds = [seed] + (seeds_for(pos) if fallback else [])
    for k, s0 in enumerate(seeds):
        q = None
        try:
            q = np.asarray(m.ik(target, list(s0), **opts), float)
            if not verified(q):
                first, q = first or {"reason": "fk_mismatch"}, None
        except ValueError as e:
            d = getattr(e, "details", None) or {}
            first = first or d
            bj = vec(d.get("best_joints"))
            pe, re_ = d.get("position_error_m", 1.0), d.get("rotation_error_rad", 1.0)
            if bj is not None and pe is not None and re_ is not None and pe < accept_m and re_ < accept_rad and verified(bj):
                q = bj
            elif d.get("reason") == "posture_change" and allow_posture_change and fallback and d.get("alternative_joints") is not None:
                alt = vec(d["alternative_joints"])
                q = alt if verified(alt) else None
        if q is None:
            continue
        if k == 0 and _margin(q) >= min_margin:
            return q
        sols.append(q)
    if sols:
        good = [q for q in sols if _margin(q) >= min_margin]
        q = min(good, key=lambda x: float(np.max(np.abs(x - seed)))) if good else max(sols, key=_margin)
        return q  # may be a distant posture: move_tcp warns when it would sweep more than 2.5 rad
    d = first or {}
    hint = {"posture_change": "reachable only from a distant posture: seed from a nearer posture, add a via pose, or accept the jump with fallback=True after checking the sweep",
            "out_of_reach": "move the base or torso, or tilt the hand"}.get(d.get("reason"), "tilt the hand, free an axis, or seed differently")
    raise IKFailed(f"IK failed ({d.get('reason')}): pos_err={d.get('position_error_m')} rot_err={d.get('rotation_error_rad')}; {hint}",
                   {"reason": d.get("reason"), "position_error_m": d.get("position_error_m"),
                    "rotation_error_rad": d.get("rotation_error_rad"), "target": list(map(float, pos))})


# Postures that solved hard reaches in recorded episodes (IK seeds):
FLIPPED_WRIST = [0.84, 0.70, -0.08, -2.40, -2.36, 1.64, -0.78]  # level hand pointing forward at arm-base height
FLIPPED_WRIST_2 = [-0.3, 0.47, 0.0, -2.6, 2.84, 1.65, -0.77]    # level hand into a front panel (knobs, drawer bars)
HAND_UP = [-0.34, -0.43, 0.40, -2.50, -2.89, 0.79, 0.96]         # hand pointing up under a high door


def level_seed(yaw):
    """Elbow-up posture with the hand level, facing base-frame yaw: forward reaches at appliance height."""
    return np.clip(np.array([wrap(yaw), 0.2, 0.0, -1.5, 0.0, 1.7, 0.785]), LIMITS[:, 0] + 1e-3, LIMITS[:, 1] - 1e-3)


def seeds_for(pos):
    """IK seeds tried after the caller's seed: postures facing pos that solved reaches in recorded episodes."""
    yaw = math.atan2(float(pos[1]), float(pos[0]))
    return [elbow_up_seed(yaw), level_seed(yaw), forward_seed(yaw), np.array(FLIPPED_WRIST),
            np.array(FLIPPED_WRIST_2), np.array(HAND_UP), np.array(HOME)]


def forward_seed(yaw):
    """Planar posture (j3 = j5 = 0) with the hand pointing forward and down: pushing drawers/doors."""
    return np.clip(np.array([wrap(yaw), 0.07, 0.0, -2.63, 0.0, 3.48, 0.785]), LIMITS[:, 0] + 1e-3, LIMITS[:, 1] - 1e-3)


def planar_ik(pos, pitch_deg, torso=0.0, tol=3e-3):
    """Arm joints with j3 = j5 = 0, j7 = 0.785 and j1 facing pos, putting the TCP at pos with the hand pointing
    along that bearing pitched down by pitch_deg (fingers closing horizontally): the posture family that pushed
    a drawer shut when the general IK timed out. Raises IKFailed if the residual exceeds tol."""
    pos = np.asarray(pos, float)
    yaw = math.atan2(pos[1], pos[0])
    R = rot_forward(pitch_deg, math.degrees(yaw))
    idx = [1, 3, 5]
    lo, hi = LIMITS[idx, 0] + 1e-3, LIMITS[idx, 1] - 1e-3

    def full(v):
        return np.array([yaw, v[0], 0.0, v[1], 0.0, v[2], 0.785])

    def res(v):
        p, Rq = tcp_fk(full(v), torso)
        W = Rq @ R.T
        return np.r_[p - pos, 0.15 * np.array([W[2, 1] - W[1, 2], W[0, 2] - W[2, 0], W[1, 0] - W[0, 1]])]
    best = None
    for v in map(np.array, ([0.0, -2.6, 3.4], [-0.3, -2.9, 3.5], [0.3, -2.3, 3.3], [0.6, -1.8, 3.0])):
        for _ in range(40):
            r = res(v)
            J = np.column_stack([(res(v + 1e-6 * e) - r) / 1e-6 for e in np.eye(3)])
            dv = np.linalg.lstsq(J, -r, rcond=None)[0]
            v = np.clip(v + np.clip(dv, -0.3, 0.3), lo, hi)
            if np.abs(dv).max() < 1e-7:
                break
        err = float(np.linalg.norm(res(v)))
        best = (v, err) if best is None or err < best[1] else best
    if best[1] > tol:
        raise IKFailed(f"planar posture cannot reach {pos.round(3).tolist()} at pitch {pitch_deg}: residual {best[1]:.4f}",
                       {"reason": "out_of_reach", "target": pos.tolist()})
    return full(best[0])


def elbow_up_seed(yaw):
    """An elbow-up arm posture whose first joint faces base-frame yaw (rad); a good IK seed for reaches."""
    return np.clip(np.array([wrap(yaw), 0.0, 0.0, -2.2, 0.0, 2.2, 0.785]), LIMITS[:, 0] + 1e-3, LIMITS[:, 1] - 1e-3)


def line_qs(q0, pos, R, torso=0.0, step_m=0.02, step_rad=0.1):
    """Joint waypoints for a straight TCP line from FK(q0) to (pos, R); orientation interpolated (R=None keeps it)."""
    p0, R0 = tcp_fk(q0, torso)
    pos = np.asarray(pos, float)
    R = R0 if R is None else np.asarray(R, float)   # None keeps the current hand rotation
    ang = angle_between(R0, R)
    n = max(1, int(math.ceil(max(np.linalg.norm(pos - p0) / step_m, ang / step_rad))))
    q, out = np.asarray(q0, float), []
    for i in range(1, n + 1):
        s = i / n
        qn = ik(p0 + s * (pos - p0), _slerp(R0, np.asarray(R, float), s), q, torso, fallback=False)
        if float(np.max(np.abs(qn - q))) > 0.6:
            raise IKFailed(f"straight line breaks posture at step {i}/{n}",
                           {"reason": "posture_change", "step": i, "jump_rad": float(np.max(np.abs(qn - q)))})
        q = qn
        out.append(q)
    return out


def _slerp(R0, R1, s):
    Rd = R0.T @ R1
    ang = math.acos(max(-1.0, min(1.0, (np.trace(Rd) - 1) / 2)))
    if ang < 1e-9:
        return R1.copy()
    axis = np.array([Rd[2, 1] - Rd[1, 2], Rd[0, 2] - Rd[2, 0], Rd[1, 0] - Rd[0, 1]])
    if np.linalg.norm(axis) < 1e-9:  # 180 deg: pick any perpendicular axis via eigenvector
        w, v = np.linalg.eigh(Rd + Rd.T)
        axis = v[:, -1]
    axis = axis / np.linalg.norm(axis)
    a = ang * s
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return R0 @ (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K)


# ---------------------------------------------------------------- arm / torso / gripper
def _dur(t):
    sec, nsec = divmod(int(round(float(t) * 1e9)), 1000000000)   # 0.9999999999 s must not become 0 s
    return {"sec": int(sec), "nanosec": int(nsec)}


async def send_arm(qs, times):
    """Publish an arm trajectory (waypoints qs at cumulative times in s); does not wait."""
    pts, last = [], 0.0
    for q, t in zip(qs, times):
        q = np.clip(np.asarray(q, float), LIMITS[:, 0] + 1e-4, LIMITS[:, 1] - 1e-4)
        last = max(0.05, float(t), last + 0.01)  # strictly increasing, as the arm requires
        pts.append({"positions": [float(v) for v in q], "time_from_start": _dur(last)})
    await device("arm").topic("joint_target").publish({"joint_names": ARM, "points": pts})


LAST_BIAS = np.zeros(7)   # joint offset the last correction needed (add it to a following straight move: bias=)


async def _settle(q, max_extra):
    """Wait (0.2 s steps, up to max_extra s) while the arm is still closing in on q; returns (measured q, waited s)."""
    qm = await arm_q()
    lag, extra = float(np.max(np.abs(qm - q))), 0.0
    while lag > 0.03 and extra < max_extra - 1e-9:
        await wait(0.2)
        extra += 0.2
        qn = await arm_q()
        lag1 = float(np.max(np.abs(qn - q)))
        progressed = lag - lag1 > 0.01
        qm, lag = qn, lag1
        if not progressed:
            break
    return qm, extra


async def _correct(q, rounds, tol, dt=0.25):
    """Re-command q plus the accumulated measured error (the arm settles short under load); returns measured q.
    Stops when the error stops shrinking (contact: correcting there only pushes harder) - prints "stall"."""
    global LAST_BIAS
    qm = await arm_q()
    off = np.zeros(7)
    prev = None
    for _ in range(int(rounds)):
        e = np.asarray(q, float) - qm
        err = float(np.max(np.abs(e)))
        if err < tol:
            break
        if prev is not None and err > 0.8 * prev and err > 0.05:
            _emit("stall", lag_rad=err, worst_joint=int(np.argmax(np.abs(e))) + 1,
                  note="correction did not reduce the error: contact? look before pushing on")
            break
        await wait(0.1)                       # still moving? then wait instead of adding the error (overshoot)
        q2 = await arm_q()
        if float(np.max(np.abs(q2 - qm))) > 0.01:
            qm = q2
            continue
        prev = err
        off += np.asarray(q, float) - q2
        await send_arm([np.asarray(q, float) + off], [0.15])
        await wait(dt)
        qm = await arm_q()
    LAST_BIAS = off
    return qm


async def arm_to(q, duration=None, vmax=1.0, settle=0.2, smooth=True, correct=2, tol=0.01, max_extra=3.0):
    """Move the arm to joints q (min-jerk over duration, default max|dq|/vmax >= 0.4 s) and wait until it arrives.
    While a joint is still closing in it waits up to max_extra s (j7 lagged 1-2 rad after big wrist turns), then up
    to `correct` rounds of 0.25 s re-command q + error (the arm stops 1-4 cm short otherwise); a correction that does
    not reduce the error stops (contact). Prints the final lag and the worst joint; returns measured q."""
    q0 = await arm_q()
    q = np.clip(np.asarray(q, float), LIMITS[:, 0] + 1e-4, LIMITS[:, 1] - 1e-4)
    dq = float(np.max(np.abs(q - q0)))
    T = float(duration) if duration else max(0.4, dq / vmax)
    if smooth:
        n = 8
        ss = [(i / n) ** 3 * (10 - 15 * (i / n) + 6 * (i / n) ** 2) for i in range(1, n + 1)]
        await send_arm([q0 + s * (q - q0) for s in ss], [T * i / n for i in range(1, n + 1)])
    else:
        await send_arm([q], [T])
    await wait(T + settle)
    qm, extra = await _settle(q, max_extra)
    lag0 = float(np.max(np.abs(qm - q)))
    qm = await _correct(q, correct, tol)
    err = float(np.max(np.abs(qm - q)))
    dqm = np.abs(qm - q)
    if float(np.max(dqm[:6])) > 0.15 or (correct and err > 0.04 and lag0 - err < 0.2 * lag0):
        _emit("stall", lag_rad=err, worst_joint=int(np.argmax(dqm)) + 1,
              note="posture not reached (contact or limit): look before the next move; do not open the gripper here")
    _emit("arm_to", duration=T, max_joint_move=dq, extra_wait=round(extra, 2), lag_before_rad=lag0, lag_rad=err,
          worst_joint=int(np.argmax(np.abs(qm - q))) + 1, ok=err < 0.03)
    return qm


async def arm_path(qs, duration, settle=0.2, correct=1, tol=0.01, bias=None, minjerk=False, max_extra=1.5):
    """Run joint waypoints qs evenly over duration (e.g. from line_qs), wait until the arm arrives (up to max_extra
    s while it is still closing in), correct the end, report lag. bias (7,) is added to every waypoint, e.g.
    K.LAST_BIAS after a correction near the same pose. minjerk=True: smooth start and stop (open containers)."""
    n = len(qs)
    b = np.zeros(7) if bias is None else np.asarray(bias, float)
    ts = [duration * (i + 1) / n for i in range(n)]
    if minjerk:
        u = np.linspace(0, 1, 2001)
        prog = u ** 3 * (10 - 15 * u + 6 * u ** 2)
        ts = [duration * float(np.interp((i + 1) / n, prog, u)) for i in range(n)]
    await send_arm([np.asarray(q, float) + b for q in qs], ts)
    await wait(duration + settle)
    qm, extra = await _settle(np.asarray(qs[-1], float) + b, max_extra)
    lag0 = float(np.max(np.abs(qm - np.asarray(qs[-1]))))
    qm = await _correct(qs[-1], correct, tol)
    err = float(np.max(np.abs(qm - np.asarray(qs[-1]))))
    dq = np.abs(qm - np.asarray(qs[-1]))
    big = float(np.max(dq[:6]))          # j7 alone lags after big wrist turns in free space
    if (correct and err > 0.04 and lag0 - err < 0.2 * lag0) or (not correct and big > 0.12) or big > 0.15:
        _emit("stall", lag_rad=err, worst_joint=int(np.argmax(dq)) + 1,
              note="path end not reached (contact or limit): look before the next move; do not open the gripper here")
    _emit("arm_path", n=n, duration=duration, extra_wait=round(extra, 2), lag_before_rad=lag0, lag_rad=err,
          worst_joint=int(np.argmax(np.abs(qm - np.asarray(qs[-1])))) + 1, ok=err < 0.03)
    return qm


async def move_tcp(pos, R=None, duration=None, straight=False, speed=0.25, settle=0.2, seed=None,
                   free_axis=None, correct=1, bias=None, max_err=None, max_jump=None):
    """Move the TCP to pos (base:base) with rotation R (default: keep current). straight=True follows a
    line at `speed` m/s (bias: joint offset added to its waypoints, see arm_path). Returns (measured TCP
    position, error m). Raises IKFailed if unreachable (or the joint move exceeds max_jump rad); with max_err (m)
    raises RuntimeError when the TCP ends
    farther than that (use it for free-space moves; contact moves legitimately stop short). correct=0 for presses."""
    h = await _torso_ready()
    q0 = await arm_q()
    p0, R0 = tcp_fk(q0, h)
    R = R0 if R is None else np.asarray(R, float)
    pos = np.asarray(pos, float)
    dist = float(np.linalg.norm(pos - p0))
    if straight:
        qs = line_qs(q0, pos, R, h)
        T = float(duration) if duration else max(0.3, dist / speed)
        qm = await arm_path(qs, T, settle, correct=correct, bias=bias)
    else:
        q = ik(pos, R, q0 if seed is None else seed, h, free_axis=free_axis)
        jump = float(np.max(np.abs(q - q0)))
        if max_jump is not None and jump > max_jump:
            raise IKFailed(f"move_tcp: joint move {jump:.2f} rad exceeds max_jump {max_jump}: plan a via pose or a "
                           "straight path (big joint sweeps knocked items and hit fixtures)", {"reason": "max_jump", "jump": jump})
        if jump > 1.5:
            _emit("move_tcp_warning", note="large joint jump; check the sweep", max_joint_move=jump)
        qm = await arm_to(q, duration, settle=settle, correct=correct)
    pm, Rm = tcp_fk(qm, h)
    err = float(np.linalg.norm(pm - pos))
    _emit("move_tcp", target=pos, reached=pm, err_m=err, rot_err_deg=math.degrees(angle_between(Rm, R)), ok=err < 0.01)
    if max_err is not None and err > max_err:
        raise RuntimeError(f"move_tcp missed by {err:.3f} m (target {np.round(pos, 3).tolist()}, reached "
                           f"{np.round(pm, 3).tolist()}): contact or wrong posture - look, then re-plan the path")
    return pm, err


async def hold():
    """Command the measured arm posture (stop pressing after a contact stall); returns it. No sim time."""
    q = await arm_q()
    await send_arm([q], [0.05])
    _emit("hold", q=q)
    return q


_TORSO_PENDING = None


async def _torso_ready(max_s=3.0):
    """Wait for a torso move started with block=False to finish; returns the torso height."""
    global _TORSO_PENDING
    h = await torso_h()
    if _TORSO_PENDING is None:
        return h
    t = 0.0
    while abs(h - _TORSO_PENDING) > 0.005 and t < max_s:
        await wait(0.1)
        t += 0.1
        h = await torso_h()
    _TORSO_PENDING = None
    return h


async def torso_to(height, duration=None, settle=0.1, block=True):
    """Move the torso lift to height (0..0.34 m) and wait until it is there (block=False: only send it)."""
    h0 = await torso_h()
    height = float(min(TORSO_MAX, max(0.0, height)))
    T = float(duration) if duration else max(0.3, abs(height - h0) / 0.1)   # it moves about 0.1 m/s
    await device("torso").topic("joint_target").publish(
        {"joint_names": [TORSO], "points": [{"positions": [height], "time_from_start": _dur(T)}]})
    global _TORSO_PENDING
    if not block:
        _TORSO_PENDING = height       # arm planners wait for it (planning with a moving torso missed by 0.2 m)
        _emit("torso_sent", target=height, duration=T)
        return h0
    _TORSO_PENDING = None
    await wait(T + settle)
    h, extra = await torso_h(), 0.0
    while abs(h - height) > 0.005 and extra < 2.0:  # a reading taken mid-move misplaced later reaches
        await wait(0.1)
        extra += 0.1
        h = await torso_h()
    _emit("torso_to", target=height, reached=h, extra_wait=round(extra, 2), ok=abs(h - height) < 0.01)
    return h


async def grip(value, wait_s=None):
    """Gripper command -1 (open) .. +1 (closed); waits for the command to travel (0.5 s full stroke), or wait_s
    (wait_s=0: send only, e.g. to open while the arm moves)."""
    value = float(max(-1.0, min(1.0, value)))
    g0 = float((await device("gripper").topic("joint_state").next()).position[0])
    await device("gripper").topic("target").publish({"data": value})
    T = abs(value - g0) / 2.0 * GRIP_TRAVEL_S + 0.1 if wait_s is None else float(wait_s)
    if T > 0:
        await wait(T)
    _emit("grip", command=value, waited=T)
    return value


async def open_gripper(wait_s=None):
    """Open fully (-1)."""
    return await grip(-1.0, wait_s)


async def close_gripper(wait_s=None):
    """Close fully (+1); a held object stays held only by friction."""
    return await grip(1.0, wait_s)


# ---------------------------------------------------------------- base
async def base_twist(vx=0.0, vy=0.0, wz=0.0):
    """Publish one normalized body twist (each in [-1, 1]); the base stops 0.5 s after the last one."""
    c = [float(max(-1.0, min(1.0, v))) for v in (vx, vy, wz)]
    await device("base").topic("velocity").publish(
        {"linear": {"x": c[0], "y": c[1], "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": c[2]}})


async def drive_to(x, y, yaw=None, tol=0.02, tol_yaw=0.03, vmax=0.5, wmax=0.8, timeout=10.0, dt=0.1,
                   stall_s=0.8, accel=None):
    """Drive the base origin to odom pose (x, y, yaw) by closed-loop twists with deadband compensation.

    vmax m/s, wmax rad/s are real speeds; accel (m/s^2, rad/s^2) ramps speed changes (holding an item:
    use K.carry_to, accel 0.2 - faster legs dropped items). Stops on arrival, timeout, or a stall (commanded motion but
    no progress for stall_s: contact). Returns (odom, status) with status 'arrived'|'stalled'|'timeout'. Within 2.5x
    tol and no longer improving it stops as 'arrived' and prints short_m (it used to sit 2-3 cm short until the 10 s
    timeout): plan arm targets from the returned odometry."""
    t, still, prev, last_v = 0.0, 0.0, None, (0.0, 0.0, 0.0)
    status = "timeout"
    best, best_t, short = float("inf"), 0.0, None
    od = await odom()
    while t < timeout:
        od = await odom()
        ex, ey = x - od[0], y - od[1]
        eyaw = 0.0 if yaw is None else wrap(yaw - od[2])
        dist = math.hypot(ex, ey)
        if dist < tol and abs(eyaw) < tol_yaw:
            status = "arrived"
            break
        score = dist + 0.2 * abs(eyaw)
        if score < best - 0.003:
            best, best_t = score, t
        elif dist < 2.5 * tol and abs(eyaw) < 2.5 * tol_yaw and t - best_t > 0.6:
            status, short = "arrived", round(dist, 3)   # close and no longer improving: do not burn the timeout
            break
        c, s = math.cos(od[2]), math.sin(od[2])
        bx, by = c * ex + s * ey, -s * ex + c * ey
        sp = min(vmax, 1.5 * dist) if dist >= tol else 0.0
        vx, vy = (bx / dist * sp, by / dist * sp) if dist > 1e-6 else (0.0, 0.0)
        w = max(-wmax, min(wmax, 2.0 * eyaw)) if abs(eyaw) >= tol_yaw else 0.0
        if accel is not None:
            pv = last_v
            vx = pv[0] + max(-accel * dt, min(accel * dt, vx - pv[0]))
            vy = pv[1] + max(-accel * dt, min(accel * dt, vy - pv[1]))
            w = pv[2] + max(-2 * accel * dt, min(2 * accel * dt, w - pv[2]))
            sp = math.hypot(vx, vy)
        last_v = (vx, vy, w)
        cx = math.copysign(abs(vx) + BASE_DEADBAND, vx) if abs(vx) > 0.01 else 0.0
        cy = math.copysign(abs(vy) + BASE_DEADBAND, vy) if abs(vy) > 0.01 else 0.0
        cw = (w / 1.5 + math.copysign(BASE_DEADBAND_W, w)) if w != 0 else 0.0
        if prev is not None:
            moved = math.hypot(od[0] - prev[0], od[1] - prev[1])
            turned = abs(wrap(od[2] - prev[2]))
            if (sp > 0.08 and moved < 0.2 * sp * dt) or (sp <= 0.08 and abs(w) > 0.2 and turned < 0.2 * abs(w) * dt):
                still += dt
            else:
                still = 0.0
            if still >= stall_s and t > 0.5:
                status = "stalled"
                break
        prev = od.copy()
        await base_twist(cx, cy, cw)
        await wait(dt)
        t += dt
    await base_twist(0, 0, 0)
    await wait(0.05)
    od = await odom()
    _emit("drive_to", goal=[x, y, yaw], odom=od, status=status, sim_s=round(t, 2), **({"short_m": short} if short else {}))
    return od, status


async def drive_path(waypoints, tol_mid=0.06, **kw):
    """Drive through odom waypoints [(x, y, yaw or None), ...]: loose tolerance (tol_mid) at intermediate points,
    drive_to's tolerances at the last. Stops at the first stall or timeout. Returns (odom, status, index reached)."""
    od, st = await odom(), "arrived"
    for i, wp in enumerate(waypoints):
        last = i == len(waypoints) - 1
        yaw = wp[2] if len(wp) > 2 else None
        args = dict(kw) if last else {**kw, "tol": tol_mid, "tol_yaw": max(kw.get("tol_yaw", 0.03), 0.1)}
        od, st = await drive_to(float(wp[0]), float(wp[1]), yaw, **args)
        if st != "arrived":
            return od, st, i
    return od, st, len(waypoints) - 1


YAW_AXIS_BEHIND = 0.21     # the base turns about a point 0.21 m behind base:base's origin


async def drive_by(dx=0.0, dy=0.0, dyaw=0.0, **kw):
    """Drive relative to now: move the turning axis dx forward, dy left (m) and turn by dyaw (rad).
    With dx=dy=0 it turns in place (the origin swings 0.21 m * angle); turns over 95 deg run in 90 deg steps.
    Same return as drive_to. Do not turn next to counters with the arm out or while carrying."""
    if abs(dyaw) > math.radians(95):   # a half-turn in one go stalled and went the wrong way: 90 deg steps
        n = int(math.ceil(abs(dyaw) / math.radians(90)))
        res = None
        for i in range(n):
            res = await drive_by(dx / n, dy / n, dyaw / n, **kw)
            if res[1] != "arrived":
                return res
        return res
    od = await odom()
    c, s = math.cos(od[2]), math.sin(od[2])
    ax = od[:2] - YAW_AXIS_BEHIND * np.array([c, s]) + np.array([c * dx - s * dy, s * dx + c * dy])
    y2 = wrap(od[2] + dyaw)
    g = ax + YAW_AXIS_BEHIND * np.array([math.cos(y2), math.sin(y2)])
    return await drive_to(float(g[0]), float(g[1]), y2, **kw)


async def scan_around(step_deg=45.0, steps=8, cameras=("camera_left", "camera_right"), wmax=0.8):
    """Survey turn: turn in place by step_deg (sign = direction) `steps` times, grabbing camera points at the start
    and after each turn. Returns (points Nx3 in ODOM, colors Nx3, images list). Back away from furniture first."""
    from kinex.lib import images as _img
    Ps, Cs, ims = [], [], []
    for k in range(steps + 1):
        if k:
            _, st = await drive_by(0.0, 0.0, math.radians(step_deg), wmax=wmax, timeout=4.0)
            if st == "stalled":
                _emit("scan_around_stalled", step=k)
                break
        od = await odom()
        P, C = await scene_points(cameras)
        Ps.append(to_odom(P, od))
        Cs.append(C)
        for cam in cameras:
            ims.append((await _img.camera_frame(cam))[0])
    P, C = np.concatenate(Ps), np.concatenate(Cs)
    _emit("scan_around", views=len(Ps), points=int(len(P)))
    return P, C, ims


# ---------------------------------------------------------------- perception
async def cloud(camera):
    """(rgb HxWx3 uint8, points HxWx3 in base:base with NaN where depth is missing, image msg)."""
    from kinex.lib import frames, images
    im, dep = await images.camera_frame(camera)
    rgb = images.image_array(im)
    d = images.image_array(dep).astype(float) * 0.001
    p = device(camera).profile["color"]["projection"]
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    P = np.stack([(u - p["cx"]) / p["fx"] * d, (v - p["cy"]) / p["fy"] * d, d], -1).reshape(-1, 3)
    M = _T(await frames.lookup_transform("base:base", f"{camera}:base", im))
    P = P @ M[:3, :3].T + M[:3, 3]
    P[d.reshape(-1) <= 0.03] = np.nan
    return rgb, P.reshape(H, W, 3), im


async def scene_points(cameras=CAMERAS):
    """All cameras' valid points merged: (points Nx3 base:base, colors Nx3 uint8)."""
    Ps, Cs = [], []
    for cam in cameras:
        rgb, P, _ = await cloud(cam)
        ok = np.isfinite(P).all(-1)
        Ps.append(P[ok])
        Cs.append(rgb[ok])
    return np.concatenate(Ps), np.concatenate(Cs)


async def pixel_point(camera, u, v, r=2):
    """base:base point seen at pixel (u=column, v=row) of camera (median over a (2r+1)^2 patch), or None."""
    _, P, _ = await cloud(camera)
    u, v, r = int(round(float(u))), int(round(float(v))), int(r)
    patch = P[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].reshape(-1, 3)
    patch = patch[np.isfinite(patch).all(1)]
    return None if len(patch) == 0 else np.median(patch, 0)


def box3(box):
    """A box as (lo (3,), hi (3,)). Accepts [[xmin,ymin,zmin],[xmax,ymax,zmax]], [[xmin,ymin],[xmax,ymax]] (z open),
    [xmin, xmax, ymin, ymax] or [xmin, xmax, ymin, ymax, zmin, zmax]; raises ValueError naming the forms otherwise."""
    b = np.asarray(box, float)
    if b.shape == (2, 3):
        return b[0], b[1]
    if b.shape == (2, 2):
        return np.r_[b[0], -np.inf], np.r_[b[1], np.inf]
    if b.shape == (4,):
        return np.array([b[0], b[2], -np.inf]), np.array([b[1], b[3], np.inf])
    if b.shape == (6,):
        return np.array([b[0], b[2], b[4]]), np.array([b[1], b[3], b[5]])
    raise ValueError(f"box shape {b.shape}: use [[xmin,ymin,zmin],[xmax,ymax,zmax]], [[xmin,ymin],[xmax,ymax]], "
                     "[xmin,xmax,ymin,ymax] or [xmin,xmax,ymin,ymax,zmin,zmax]")


def crop(P, C=None, box=None):
    """Finite points (and colors) inside box (any form box3 takes; base:base); P may be Nx3 or HxWx3."""
    P = np.asarray(P, float).reshape(-1, 3)
    C = None if C is None else np.asarray(C).reshape(-1, 3)
    m = np.isfinite(P).all(1)
    if box is not None:
        lo, hi = box3(box)
        with np.errstate(invalid="ignore"):
            m &= np.all((P >= lo) & (P <= hi), axis=1)
    return (P[m], C[m]) if C is not None else P[m]


def near_edge(P, box, axis=0, pct=2.0, min_pts=20):
    """Low percentile of coordinate `axis` of the points in box: the edge nearest the robot (front of a rack,
    drawer, counter or door face when axis=0). None if too few points."""
    Q = crop(np.asarray(P, float).reshape(-1, 3), None, box)
    Q = Q[np.isfinite(Q).all(1)]
    return None if len(Q) < min_pts else float(np.percentile(Q[:, axis], pct))


def surface_z(P, box=None, zmin=0.3, zmax=1.6, bin_m=0.005, min_pts=200):
    """Height of the dominant horizontal surface (most points in one z bin) in box, or None."""
    Q = crop(P, None, box)
    z = Q[:, 2][(Q[:, 2] > zmin) & (Q[:, 2] < zmax)]
    if len(z) < min_pts:
        return None
    hist, edges = np.histogram(z, bins=np.arange(zmin, zmax + bin_m, bin_m))
    k = int(np.argmax(hist))
    sel = z[(z >= edges[k]) & (z <= edges[k + 1])]
    return float(np.median(sel))


def hsv(rgb):
    """Tuple (h degrees 0..360, s 0..1, v 0..1) of arrays for an RGB uint8 array (any leading shape)."""
    f = np.asarray(rgb, float) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx, mn = f.max(-1), f.min(-1)
    d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
    return h, s, mx


def color_mask(rgb, hue=None, sat=(0.0, 1.0), val=(0.0, 1.0)):
    """Boolean mask of pixels with hue in [lo, hi] degrees (lo > hi wraps through 0), sat and val in ranges."""
    h, s, v = hsv(rgb)
    m = (s >= sat[0]) & (s <= sat[1]) & (v >= val[0]) & (v <= val[1])
    if hue is not None:
        lo, hi = hue
        m &= ((h >= lo) & (h <= hi)) if lo <= hi else ((h >= lo) | (h <= hi))
    return m


def blob(P, mask=None, min_pts=15, radius=None):
    """Stats of points P[mask] (finite only): center (median), lo/hi (2/98 percentiles), top z, n,
    major horizontal axis (unit xy). radius drops points farther than it from the median in xy. None if too few."""
    Q = np.asarray(P if mask is None else P[mask], float).reshape(-1, 3)
    Q = Q[np.isfinite(Q).all(1)]
    if radius is not None and len(Q):
        med = np.median(Q, 0)
        Q = Q[np.hypot(Q[:, 0] - med[0], Q[:, 1] - med[1]) < radius]
    if len(Q) < min_pts:
        return None
    c = np.median(Q, 0)
    ev, evec = np.linalg.eigh(np.cov((Q[:, :2] - Q[:, :2].mean(0)).T)) if len(Q) > 2 else (None, np.eye(2))
    return {"center": c, "lo": np.percentile(Q, 2, 0), "hi": np.percentile(Q, 98, 0),
            "top": float(np.percentile(Q[:, 2], 98)), "n": int(len(Q)), "major_xy": evec[:, -1]}


def objects_on(P, C, surface, box, min_height=0.005, max_height=0.6, cell=0.01, min_pts=30, with_points=True):
    """Clusters of points standing on a surface at height `surface` inside box (any form box3 takes; xy used).

    Points between surface+min_height and surface+max_height are binned on an xy grid and grouped by
    8-connected cells. Returns a list sorted by size of dicts: center (xy median, z middle), lo, hi,
    top, n, rgb (median color), size (x/y/z extent), major_xy (long horizontal axis), points (Nx3; pass
    with_points=False before printing or finish() - they flooded replies to 30 KB). Drop the robot's points first
    (drop_robot): the arm otherwise comes back as the biggest object. Flat items need min_height ~0.005; keep
    max_height below the next shelf or cabinet (0.6 merged items with walls above them)."""
    lo3, hi3 = box3(box)
    lo2, hi2 = lo3[:2], hi3[:2]
    if C is None:
        C = np.zeros((np.asarray(P).reshape(-1, 3).shape[0], 3), np.uint8)
    P, C = crop(P, C)
    m = (P[:, 2] > surface + min_height) & (P[:, 2] < surface + max_height)
    m &= (P[:, 0] >= lo2[0]) & (P[:, 0] <= hi2[0]) & (P[:, 1] >= lo2[1]) & (P[:, 1] <= hi2[1])
    Q, QC = P[m], C[m]
    if len(Q) == 0:
        return []
    ij = np.floor((Q[:, :2] - lo2) / cell).astype(int)
    nx, ny = ij.max(0) + 1
    occ = {}
    for k, (i, j) in enumerate(map(tuple, ij)):
        occ.setdefault((i, j), []).append(k)
    label, out = {}, []
    for start in occ:
        if start in label:
            continue
        stack, idx = [start], []
        label[start] = True
        while stack:
            c = stack.pop()
            idx += occ[c]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    nb = (c[0] + di, c[1] + dj)
                    if nb in occ and nb not in label:
                        label[nb] = True
                        stack.append(nb)
        if len(idx) < min_pts:
            continue
        G, GC = Q[idx], QC[idx]
        lo, hi = np.percentile(G, 2, 0), np.percentile(G, 98, 0)
        ctr = np.array([np.median(G[:, 0]), np.median(G[:, 1]), (surface + hi[2]) / 2])
        evec = np.linalg.eigh(np.cov((G[:, :2] - G[:, :2].mean(0)).T))[1]
        o = {"center": ctr, "lo": lo, "hi": hi, "top": float(hi[2]), "n": int(len(G)),
             "rgb": np.median(GC, 0).astype(int), "size": hi - lo, "major_xy": evec[:, -1]}
        if with_points:
            o["points"] = G
        out.append(o)
    out.sort(key=lambda o: -o["n"])
    return out


def points_near(P, center, radius=0.04, zmin=None, zmax=None):
    """Number of points within radius (xy) of center with zmin < z < zmax. Left-the-support check only: a thin band
    just above the support at the old spot (zmin = surface + 0.005, zmax = surface + 0.03) going to ~0 means the object
    left; without zmax the raised hand and the held object above the spot are counted too. Confirm a hold in the wrist
    image (torso-cloud hold checks misled)."""
    P = np.asarray(P, float).reshape(-1, 3)
    m = np.isfinite(P).all(1) & (np.hypot(P[:, 0] - center[0], P[:, 1] - center[1]) < radius)
    if zmin is not None:
        m &= P[:, 2] > zmin
    if zmax is not None:
        m &= P[:, 2] < zmax
    return int(m.sum())


def fit_plane(P):
    """Least-squares plane through points: (unit normal (3,), centroid (3,)); vertical faces have normal z ~ 0."""
    Q = np.asarray(P, float).reshape(-1, 3)
    Q = Q[np.isfinite(Q).all(1)]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
    return n / np.linalg.norm(n), c


def fit_circle(xy):
    """Least-squares circle through 2D points: (center (2,), radius)."""
    xy = np.asarray(xy, float)
    A = np.c_[2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))]
    sol = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
    return sol[:2], float(math.sqrt(max(0.0, sol[2] + sol[0] ** 2 + sol[1] ** 2)))


def topdown_png(P, C, box, res=0.01, path=None):
    """Save a top-down color image of points in box (any box3 form; row 0 = max x, column 0 = max y); returns the
    PNG path for finish(file=[path]) - files written here are not readable by bash/read, only through finish."""
    import tempfile
    from PIL import Image
    lo, hi = box3(box)
    if not np.all(np.isfinite(np.r_[lo[:2], hi[:2]])):
        raise ValueError("topdown_png needs finite x and y limits in box")
    Q, QC = crop(P, C, box)
    H, W = int((hi[0] - lo[0]) / res) + 1, int((hi[1] - lo[1]) / res) + 1
    img = np.zeros((H, W, 3), np.uint8)
    r = ((hi[0] - Q[:, 0]) / res).astype(int)
    c = ((hi[1] - Q[:, 1]) / res).astype(int)
    order = np.argsort(Q[:, 2])
    img[r[order], c[order]] = QC[order]
    path = path or tempfile.NamedTemporaryFile(prefix="topdown-", suffix=".png", delete=False).name
    Image.fromarray(img).resize((W * 2, H * 2), Image.NEAREST).save(path)
    return path


# ---------------------------------------------------------------- composite moves
async def reset(lift=0.05, home=True, settle=0.2):
    """Open the gripper, raise the TCP by lift, return the arm to HOME (if home) and settle."""
    await open_gripper()
    h = await torso_h()
    p, R = tcp_fk(await arm_q(), h)
    try:
        await move_tcp(p + [0, 0, lift], R, straight=True, settle=0.0)
    except IKFailed as e:
        _emit("reset_lift_skipped", reason=str(e))
    if home:
        await arm_to(HOME, settle=settle)
    return await state()


async def pick(center, R=None, pre=0.10, below=0.0, lift=0.10, close_s=None, descend_s=None, max_miss=0.035,
               P=None, max_jump=None, max_short=None):
    """Top-down style pick: open, go `pre` m above center along the approach axis, straight to center
    (minus `below` along approach), close, lift straight up by `lift`. R defaults to rot_down().
    If the descent ends more than max_miss m from the grasp point (it stopped on the item's corner or a neighbour:
    a pick closed on air 9.7 cm off; 47 other picks ended within 3 cm, most within 1 cm), it backs out to the
    pre-pose and raises RuntimeError with the miss instead of closing: re-measure and retry. max_short (m, e.g. 0.01;
    0.005 refused good grasps stopped short by arm lag) applies the same refusal when the descent stopped that far short along the approach (closes 7-24 mm high
    fell or closed on air in 7 tasks; some held, so it is opt-in). The move to the
    pre-pose is a joint move (it swung 2-5.6 rad into open fridge doors and wall cabinets in 3 tasks); pass a torso
    cloud P to make it a clearance-checked straight line, or max_jump (rad) to refuse big joint moves. Returns the
    measured TCP after the lift; verify the hold afterwards (K.held_pixels clear of surfaces, the wrist image)."""
    R = rot_down() if R is None else np.asarray(R, float)
    a = R[:, 2]
    c = np.asarray(center, float) + below * a
    await open_gripper()
    if P is not None:
        await move_path([(c - pre * a, R)], P=P, ignore=c, max_err=0.05)
    else:
        await move_tcp(c - pre * a, R, max_err=0.05, max_jump=max_jump)
    pd, _ = await move_tcp(c, R, straight=True, duration=descend_s)
    miss = float(np.linalg.norm(c - np.asarray(pd, float)))
    short = float((c - np.asarray(pd, float)) @ a)
    if (max_miss is not None and miss > max_miss) or (max_short is not None and short > max_short):
        await move_tcp(c - pre * a, R, straight=True)
        _emit("pick", center=c, ok=False, miss_m=round(miss, 4), short_m=round(short, 4),
              note="descent did not reach the grasp point: re-measure, then retry")
        raise RuntimeError(f"pick: descent ended {miss:.3f} m from the grasp point ({short:.3f} m short along the "
                           "approach: contact?); not closed - re-measure the item and retry")
    await close_gripper(close_s)
    pm, _ = await move_tcp(c + np.array([0, 0, lift]), R, straight=True)
    _emit("pick", center=c, stop=np.asarray(pd, float), short_m=round(short, 4), tcp=pm)
    return pm


async def press(point, R, depth=0.02, pre=0.05, duration=0.6, correct=0, settle=0.3, back=0.22, direction=None,
                max_jump=2.5):
    """Press a button, switch, lever or lid, then back the hand off: closed gripper, go `pre` m before `point` along
    `direction` (default the approach R[:, 2]), a straight line to `depth` m past it, then straight back `back` m.
    Appliance buttons (microwave, coffee machine, blender) registered at the end of the stroke or during the ~0.2 m
    back-off, never while held; levers and lid presses registered during the push. The move to the pre-pose is a
    joint move: max_jump (rad, None = off) refuses it with IKFailed before moving (presses after 2.5-4.9 rad sweeps
    stalled 3-15 cm short in every recorded case; the largest sweep before a press that fired was 2.2 rad): then
    K.arm_to a checked K.ik pre-pose 5-10 cm out (or reset the arm) and press again. Depths that worked: lid button
    0.02 m, flush buttons 0.015-0.035 m, kettle switch 0.03 m, stiff lever 0.07 m past contact. Returns (TCP at the
    deepest point, short_m)."""
    R = np.asarray(R, float)
    d = R[:, 2] if direction is None else np.asarray(direction, float) / np.linalg.norm(direction)
    p = np.asarray(point, float)
    await close_gripper(wait_s=0)
    await move_tcp(p - pre * d, R, max_err=0.05, max_jump=max_jump)
    q_pre = await arm_q()
    pm, err = await move_tcp(p + depth * d, R, straight=True, duration=duration, correct=correct, settle=settle)
    _emit("press", point=p, depth=depth, tcp=pm, short_m=err)
    if back > 0:
        try:
            await move_tcp(pm - back * d, R, straight=True, correct=0)
        except IKFailed:          # the back-off must happen: fall back to the pre-pose joints
            await arm_to(q_pre, correct=0)
    return pm, err


async def retreat(back=0.12, up=0.12, toward=0.15, home=False, up_first=False, min_dist=0.3):
    """Open the gripper and move the hand at least min_dist m from where it released: back along -approach, up
    (up_first: lift first, e.g. under a rising door; up=0 under a microwave or shelf), then toward the robot, trying
    other directions if a leg cannot be planned; a hand pointing down first lifts 4 cm (a flat first leg dragged
    released items off edges in 5 tasks), then backs off horizontally toward the robot (up=0: flat, under a unit).
    Placements registered anywhere from landing to 0.3 m away (0.12-0.21 m was not enough in five tasks, enough in
    others), so 0.3 m is the safe default. Prints the distance reached."""
    await open_gripper()
    h = await _torso_ready()
    p, R = tcp_fk(await arm_q(), h)
    a = R[:, 2]
    pxy = p[:2] / max(1e-6, float(np.linalg.norm(p[:2])))
    inward = np.array([-pxy[0], -pxy[1], 0.0])
    if abs(a[2]) > 0.7:          # hand pointing down: lift clear of the item first, then back off horizontally
        lift = min(0.04, up) if up > 0 else 0.0   # a flat first leg dragged released items off edges (5 tasks)
        legs = ([np.array([0, 0, up]), inward * back] if up_first else
                [np.array([0, 0, lift]), inward * back, np.array([0, 0, up - lift])])
    else:
        legs = [np.array([0, 0, up]), -back * a] if up_first else [-back * a, np.array([0, 0, up])]
    legs.append(inward * toward)
    cur = p.copy()
    for leg in legs:
        if float(np.linalg.norm(leg)) < 1e-3:
            continue
        try:
            await move_tcp(cur + leg, R, straight=True, correct=0)
            cur = cur + leg
        except IKFailed as e:
            _emit("retreat_leg_skipped", reason=str(e)[:120])
    now = tcp_fk(await arm_q(), h)[0]
    for extra in (inward, np.array([0, 0, 1.0]), -a, np.array([pxy[1], -pxy[0], 0.0]), np.array([-pxy[1], pxy[0], 0.0])):
        gap = min_dist - float(np.linalg.norm(now - p))
        if gap <= 0.01:
            break
        try:
            await move_tcp(now + extra * (gap + 0.02), R, straight=True, correct=0)
        except IKFailed:
            continue
        now = tcp_fk(await arm_q(), h)[0]
    if home:
        await arm_to(HOME)
        now = tcp_fk(await arm_q(), h)[0]
    dist = float(np.linalg.norm(now - p))
    _emit("retreat", moved_m=dist, ok=dist >= min_dist - 0.02)
    return now


def axis_rot(axis, ang):
    """3x3 rotation by ang (rad) about axis."""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def plan_arc(q0, pivot, axis, angle, torso=0.0, steps=None, keep_hand=False, free_axis=None, partial=True,
             min_margin=0.03):
    """Joint waypoints swinging the TCP of posture q0 by angle (rad) about the line through pivot along axis
    (base:base), solved step by step with swivel control and a 0.6 rad jump guard - no device I/O, so candidate
    parks, hand rolls and torso heights can be compared offline. Returns (qs, angle actually reached); a step that
    leaves less than min_margin rad to a joint limit ends the arc (a door "reached 95 deg" with j2 pinned at its
    limit). Raises IKFailed when not even the first step solves (or any step, with partial=False)."""
    p0, R0 = tcp_fk(q0, torso)
    n = steps or max(2, int(abs(angle) / math.radians(4)) + 1)
    piv = np.asarray(pivot, float)
    q, qs = np.asarray(q0, float), []
    for i in range(1, n + 1):
        Rr = axis_rot(axis, angle * i / n)
        t_i = piv + Rr @ (p0 - piv)
        sd = q.copy()
        sd[2] *= 0.7 if abs(sd[2]) > 0.3 else 1.0  # swivel control: plain continuation wound j1/j3 to their limits
        try:
            if keep_hand:
                qn = ik(t_i, R0, sd, torso, fallback=False, free_axis=[0, 0, 1])
            else:
                qn = ik(t_i, Rr @ R0, sd, torso, fallback=False, free_axis=free_axis)
            if float(np.max(np.abs(qn - q))) > 0.6:
                raise IKFailed(f"arc breaks posture at step {i}/{n}", {"reason": "posture_change", "step": i})
            lim = float(np.min(np.minimum(qn - LIMITS[:, 0], LIMITS[:, 1] - qn)))
            if lim < min_margin:
                raise IKFailed(f"arc reaches a joint limit at step {i}/{n}", {"reason": "joint_limit", "step": i})
        except IKFailed:
            if partial and qs:
                break
            raise
        q = qn
        qs.append(q)
    return qs, angle * len(qs) / n


async def rotate_about(pivot, axis, angle, duration, steps=None, settle=0.2, correct=0, keep_hand=False,
                       partial=False, track=None, free_axis=None):
    """Swing the TCP by angle (rad) about the line through pivot along axis (base:base): pulling a hinged door by
    its handle (vertical axis at the hinge, hand turning with the door), pushing a door, lid or head shut
    (keep_hand=True keeps the approach and frees rotation about it - a turning hand hit j7 limits), turning a spout
    or knob. Plans with plan_arc first (use plan_arc alone for a dry run); partial=True runs the reachable part
    (the printed angle_deg says how far). track: a list receiving the measured TCP every 0.2 s (fit_circle on its xy
    re-estimates a hinge - accept only if the radius matches). Returns (measured TCP, final step's target)."""
    h = await _torso_ready()
    q0 = await arm_q()
    p0, R0 = tcp_fk(q0, h)
    qs, done = plan_arc(q0, pivot, axis, angle, h, steps, keep_hand, free_axis, partial)
    tgt = np.asarray(pivot, float) + axis_rot(axis, done) @ (p0 - np.asarray(pivot, float))
    n_all = steps or max(2, int(abs(angle) / math.radians(4)) + 1)
    T = duration * len(qs) / n_all
    if track is None:
        qm = await arm_path(qs, T, settle, correct=correct)
    else:
        await send_arm(qs, [T * (i + 1) / len(qs) for i in range(len(qs))])
        track.append(p0.copy())
        t = 0.0
        while t < T + settle - 1e-9:
            dt_ = min(0.2, T + settle - t)
            await wait(dt_)
            t += dt_
            track.append(tcp_fk(await arm_q(), h)[0])
        qm = await _correct(qs[-1], correct, 0.01)
    pm, _ = tcp_fk(qm, h)
    _emit("rotate_about", angle_deg=math.degrees(done), planned_deg=math.degrees(angle), target=tgt, reached=pm,
          err_m=float(np.linalg.norm(pm - tgt)))
    return pm, tgt


async def turn_wrist(angle, duration=1.5, settle=0.2, correct=1):
    """Rotate only joint 7 (the TCP's approach axis) by angle rad: turning a grasped knob or dial whose shaft is
    along the approach. With the hand pointing forward (+x), +angle turns clockwise as seen from the front (two
    tasks). Raises IKFailed without moving if j7 would leave its limits; returns measured q."""
    q0 = await arm_q()
    q1 = q0.copy()
    q1[6] += float(angle)
    if not (LIMITS[6, 0] + 0.02 <= q1[6] <= LIMITS[6, 1] - 0.02):
        raise IKFailed(f"turn_wrist: j7 {q0[6]:.2f}{angle:+.2f} rad leaves its limits; regrasp with the hand rolled by pi",
                       {"reason": "joint_limit", "j7": float(q0[6]), "angle": float(angle)})
    n = 10
    ss = [(i / n) ** 3 * (10 - 15 * (i / n) + 6 * (i / n) ** 2) for i in range(1, n + 1)]
    qm = await arm_path([q0 + s_ * (q1 - q0) for s_ in ss], duration, settle, correct=correct)
    _emit("turn_wrist", angle_deg=math.degrees(angle), j7=float(qm[6]), lag_rad=float(abs(qm[6] - q1[6])))
    return qm


async def orbit_about(pivot_xy, angle, duration=5.0, dt=0.1, k=2.5, max_joint_err=0.3):
    """Drive the base along a circle about the vertical axis through pivot_xy (base:base now) by angle rad, turning
    it by the same angle, while the arm holds its posture (call K.hold() first): a hand gripping a door handle then
    swings rigidly with the door. Finished door openings after an arm-only pull of 20-50 deg (two tasks).
    Stops if the arm is pushed more than max_joint_err rad off its held posture. Returns (status, odom)."""
    qh = await arm_q()
    od0 = await odom()
    Ho = to_odom(np.r_[np.asarray(pivot_xy, float)[:2], 0.0], od0)[:2]
    o0, y0 = od0[:2].copy(), float(od0[2])
    t, status, n = 0.0, "done", 0
    while t < duration + 1.0:
        od = await odom()
        s_ = min(1.0, t / duration)
        sm = s_ ** 3 * (10 - 15 * s_ + 6 * s_ ** 2)
        dsm = (30 * s_ ** 2 - 60 * s_ ** 3 + 30 * s_ ** 4) / duration if t < duration else 0.0
        th, thd = angle * sm, angle * dsm
        c, sn = math.cos(th), math.sin(th)
        rel0 = o0 - Ho
        pd = Ho + np.array([c * rel0[0] - sn * rel0[1], sn * rel0[0] + c * rel0[1]])
        rc = pd - Ho
        e = pd - od[:2]
        eyaw = wrap(y0 + th - od[2])
        vw = thd * np.array([-rc[1], rc[0]]) + k * e
        w = thd + k * eyaw
        cy, sy = math.cos(od[2]), math.sin(od[2])
        vb = np.array([cy * vw[0] + sy * vw[1], -sy * vw[0] + cy * vw[1]])
        vb[1] -= YAW_AXIS_BEHIND * w
        cx = math.copysign(abs(vb[0]) + BASE_DEADBAND, vb[0]) if abs(vb[0]) > 0.015 else 0.0
        cyy = math.copysign(abs(vb[1]) + BASE_DEADBAND, vb[1]) if abs(vb[1]) > 0.015 else 0.0
        cw = (w / 1.5 + math.copysign(BASE_DEADBAND_W, w)) if abs(w) > 0.02 else 0.0
        if float(np.max(np.abs(await arm_q() - qh))) > max_joint_err:
            status = "arm_strain"
            break
        if t >= duration and np.linalg.norm(e) < 0.02 and abs(eyaw) < 0.03:
            break
        await base_twist(cx, cyy, cw)
        await wait(dt)
        t += dt
        n += 1
    await base_twist(0, 0, 0)
    await wait(0.1)
    od = await odom()
    _emit("orbit_about", status=status, angle_deg=math.degrees(angle), odom=od, steps=n)
    return status, od


def door_angle(P, hinge, face_offset=0.0, s_range=(0.15, 0.7), zband=None, tol=0.02, thetas=None):
    """Angle (deg, atan2 of the hinge->free-edge direction in P's xy frame) of a vertical-axis door from points P:
    for each candidate angle, counts points within tol of the face line offset by face_offset from the hinge axis
    (+ = left of the hinge->free-edge direction) between s_range m along the door and inside zband (z lo, hi).
    Returns (angle_deg, count, top-5 [(angle, count)]). Drop the robot's points first (drop_robot). The strongest
    line can be a cabinet face or shelf edge, not the door: check it against the swing you expect and the top-5."""
    P = np.asarray(P, float).reshape(-1, 3)
    m = np.isfinite(P).all(1)
    if zband is not None:
        m &= (P[:, 2] > zband[0]) & (P[:, 2] < zband[1])
    d = P[m, :2] - np.asarray(hinge, float)[:2]
    thetas = np.arange(0.0, 360.0, 0.5) if thetas is None else np.asarray(thetas, float)
    scores = []
    for th in thetas:
        u = np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
        sv, off = d @ u, d @ np.array([-u[1], u[0]])
        scores.append(int(np.sum((sv > s_range[0]) & (sv < s_range[1]) & (np.abs(off - face_offset) < tol))))
    scores = np.array(scores)
    k = int(np.argmax(scores)) if len(scores) else 0
    top = sorted(zip(thetas.tolist(), scores.tolist()), key=lambda t_: -t_[1])[:5]
    if not len(scores) or scores[k] == 0:
        return float(thetas[k]) if len(thetas) else 0.0, 0, top
    near = (scores >= 0.98 * scores[k]) & (np.abs((thetas - thetas[k] + 180) % 360 - 180) < 5)  # plateau centre
    best = float(thetas[k] + np.mean((thetas[near] - thetas[k] + 180) % 360 - 180))
    return best, int(scores[k]), top


def surface_tilt(P, center_xy, radius, zlo, zhi, band=0.004, iters=3):
    """Plane of a flat top (lid, plate, tray) seen from above: points within radius (xy) of center_xy and zlo..zhi,
    refit on inliers within band m. Returns {n (up normal), c, tilt_deg, bump: points > 7 mm above the plane
    (center xy, top z, n) or None} or None. A seated blender lid read < 1 deg, a jammed one 9-12 deg."""
    Q = np.asarray(P, float).reshape(-1, 3)
    Q = Q[np.isfinite(Q).all(1)]
    L = Q[(np.hypot(Q[:, 0] - center_xy[0], Q[:, 1] - center_xy[1]) < radius) & (Q[:, 2] > zlo) & (Q[:, 2] < zhi)]
    if len(L) < 30:
        return None
    n, c = fit_plane(L)
    for _ in range(int(iters)):
        sel = L[np.abs((L - c) @ n) < band]
        if len(sel) < 20:
            break
        n, c = fit_plane(sel)
    n = -n if n[2] < 0 else n
    up = L[(L - c) @ n > 0.007]
    bump = None
    if len(up) >= 20:
        bump = {"center": [float((up[:, 0].min() + up[:, 0].max()) / 2), float((up[:, 1].min() + up[:, 1].max()) / 2)],
                "top": float(np.percentile(up[:, 2], 90)), "n": int(len(up))}
    return {"n": n, "c": c, "tilt_deg": float(np.degrees(np.arccos(min(1.0, float(n[2]))))), "bump": bump}


def face_png(P, C, box, res=0.001, path=None, scale=2, view="front"):
    """Rectified picture of the points in box (finite limits): view="front" looks along +x (image left = +y, up = +z:
    dials, knob markings, keypads, labels); view="side" looks along -y from the robot's left (image left = robot side
    image right = forward +x, up = +z: drawer and lever profiles). Nearer points drawn over farther. Returns the PNG path."""
    import tempfile
    from PIL import Image
    Q, Cc = crop(P, C, box)
    (x0, y0, z0), (x1, y1, z1) = box3(box)
    if not np.all(np.isfinite([x0, y0, z0, x1, y1, z1])):
        raise ValueError("face_png needs finite x, y and z limits in box")
    side = view == "side"
    W, H = int(((x1 - x0) if side else (y1 - y0)) / res) + 1, int((z1 - z0) / res) + 1
    img = np.full((H, W, 3), 255, np.uint8)
    order = np.argsort(Q[:, 1]) if side else np.argsort(-Q[:, 0])
    for i in order:
        c = int((Q[i, 0] - x0) / res) if side else int((y1 - Q[i, 1]) / res)
        r = int((z1 - Q[i, 2]) / res)
        img[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = Cc[i]
    path = path or tempfile.NamedTemporaryFile(prefix="face-", suffix=".png", delete=False).name
    Image.fromarray(img).resize((W * scale, H * scale), Image.NEAREST).save(path)
    return path



async def crop_png(camera, u0, v0, u1, v1, scale=4, path=None):
    """Zoomed crop (columns u0..u1, rows v0..v1) of a camera's current image as a PNG path for finish(file=): small
    controls, labels and markings are a few pixels wide in the 256x256 images."""
    import tempfile
    from PIL import Image
    from kinex.lib import images
    im, _ = await images.camera_frame(camera)
    a = images.image_array(im)[int(v0):int(v1), int(u0):int(u1)]
    if a.size == 0:
        raise ValueError(f"crop_png: empty crop {u0}:{u1} x {v0}:{v1}")
    path = path or tempfile.NamedTemporaryFile(prefix="crop-", suffix=".png", delete=False).name
    Image.fromarray(np.ascontiguousarray(a)).resize((a.shape[1] * scale, a.shape[0] * scale), Image.NEAREST).save(path)
    return path


def park_for(point, ahead=0.55, side=0.0, odom_now=None):
    """Odom pose (x, y, yaw) that keeps the current heading and puts `point` (base:base now) `ahead` m in front of and
    `side` m left of the arm base - for K.drive_to before reaching (fixtures at the start pose were often too close).
    odom_now: the current K.odom() (required)."""
    if odom_now is None:
        raise ValueError("park_for needs odom_now=await K.odom()")
    p = np.asarray(point, float)
    delta = np.array([p[0] - ahead, p[1] - side, 0.0])
    g = to_odom(delta, odom_now)
    return float(g[0]), float(g[1]), float(odom_now[2])


def reach_options(pos, torso_heights=(0.0, 0.15, 0.3), pitches=(0, 15, 30, 45, 60), yaw_deg=None, seed=None,
                  offsets=((0.0, 0.0),), max_s=40.0, rolls=(0.0,)):
    """Which (base offset, torso height, hand pitch) reach pos with a forward-pointing hand (rot_forward(pitch, yaw),
    yaw = bearing to pos unless given): list of {dx, dy, torso, pitch, q, margin} sorted by joint-limit margin.
    offsets: candidate base moves (dx forward, dy left, m) - the point is re-expressed as seen after them. pitches up
    to 90 cover hand-down; rolls (deg) turn the hand about its approach (closing axis vertical at 90). Stops after
    max_s s of wall time (large IK grids hit the 120 s exec timeout). Costs no sim time. Empty list = out of reach."""
    import time
    t0 = time.time()
    p0 = np.asarray(pos, float)
    out, tried = [], 0
    for dx, dy in offsets:
        p = p0 - np.array([dx, dy, 0.0])
        yaw = math.degrees(math.atan2(p[1], p[0])) if yaw_deg is None else yaw_deg
        for h in torso_heights:
            for pitch in pitches:
                for roll in rolls:
                    if time.time() - t0 > max_s:
                        _emit("reach_options_budget", tried=tried, found=len(out), note="time budget hit: narrow the grid")
                        out.sort(key=lambda o: -o["margin"])
                        return out
                    tried += 1
                    q = _reach_one(p, rot_forward(pitch, yaw) @ _rz(math.radians(roll)), h, yaw, seed)
                    if q is not None:
                        out.append({"dx": dx, "dy": dy, "torso": h, "pitch": pitch, "roll": roll, "q": q,
                                    "margin": _margin(q)})
    _emit("reach_options", tried=tried, found=len(out))
    out.sort(key=lambda o: -o["margin"])
    return out


def _rz(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def _reach_one(p, R, h, yaw, seed):
    for sd in ([seed] if seed is not None else [elbow_up_seed(math.radians(yaw)), level_seed(math.radians(yaw)),
                                                 np.array(FLIPPED_WRIST_2), np.array(HOME)]):
        try:
            return ik(p, R, sd, h, fallback=False)
        except IKFailed:
            continue
    return None


WRIST_CAM_IN_FLANGE = np.array([0.05, 0.0, 0.0])   # camera_wrist origin in the flange frame (profile)


async def view_from_above(target, height=0.2, close_yaw=math.pi / 2, duration=None, P=None, joint=False):
    """Move the hand (pointing down) by a straight line so the wrist CAMERA is `height` m above target (the TCP ends
    about 0.1 m lower), then return (rgb, points, image) from camera_wrist with the fingers' points set to NaN.
    Pass a torso-camera cloud P to have the line clearance-checked (joint moves to view poses hit cabinets, jars and
    knocked a jug over). If the straight line breaks posture (IKFailed), move nearer first or pass joint=True in free
    space only. Raises IKFailed or RuntimeError (missed by > 5 cm)."""
    h = await _torso_ready()
    R = rot_down(close_yaw)
    Rf = R @ _RZ_M90.T
    cam_minus_tcp = Rf @ (WRIST_CAM_IN_FLANGE - np.array([0.0, 0.0, TCP_OFFSET]))
    tcp = np.asarray(target, float) + np.array([0.0, 0.0, height]) - cam_minus_tcp
    if joint:     # old behaviour, only in free space: joint moves to view poses hit cabinets, jars and a jug
        await move_tcp(tcp, R, duration=duration, correct=1, max_err=0.05)
    else:
        await move_path([(tcp, R)], P=P, max_err=0.05)
    rgb, Pw, im = await cloud("camera_wrist")
    pm, Rm = tcp_fk(await arm_q(), h)
    cam = pm + Rm @ _RZ_M90.T @ (WRIST_CAM_IN_FLANGE - np.array([0.0, 0.0, TCP_OFFSET]))
    flat = Pw.reshape(-1, 3)
    with np.errstate(invalid="ignore"):
        near = np.linalg.norm(flat - cam, axis=1) < min(TCP_OFFSET + 0.03, 0.8 * height)   # finger points at the lens
    flat[near] = np.nan
    _emit("view_from_above", target=np.asarray(target, float), tcp=tcp, finger_pts_removed=int(near.sum()))
    return rgb, flat.reshape(Pw.shape), im


async def move_path(waypoints, speed=0.2, P=None, min_clear=0.02, ignore=None, ignore_r=0.1, settle=0.2, correct=1,
                    max_err=0.05, plan_only=False, qvmax=0.8):
    """Move the TCP through waypoints [(pos, R or None), ...] as straight lines (R None keeps the orientation),
    planned in full first. Timed by both TCP distance (speed m/s) and joint travel (qvmax rad/s): a 0.3 s line with
    a big wrist turn drifted 8.5 cm into a spout. With a cloud P (torso cameras, taken at the current posture) it
    refuses paths closer than min_clear (surface clearance; ignore/ignore_r spare the object to grasp or press).
    Raises RuntimeError if the TCP ends more than max_err from the last waypoint (None for contact moves; 19 and 31 cm
    misses went unnoticed before this check).
    plan_only=True moves nothing and returns (joint waypoints, clearance). Otherwise returns (measured TCP, clearance)."""
    h = await _torso_ready()
    q = q0 = await arm_q()
    p_prev, R_prev = tcp_fk(q0, h)
    qs, dist = [], 0.0
    for k, (pos, R) in enumerate(waypoints):
        R = R_prev if R is None else np.asarray(R, float)
        try:
            seg = line_qs(q, pos, R, h)
        except IKFailed as e:
            raise IKFailed(f"move_path leg {k + 1}/{len(waypoints)}: {e}", getattr(e, "details", {})) from None
        qs += seg
        dist += float(np.linalg.norm(np.asarray(pos, float) - p_prev))
        q, p_prev, R_prev = seg[-1], np.asarray(pos, float), R
    clear = None
    if P is not None:
        clear, where = clearance(qs, P, h, ignore=ignore, ignore_r=ignore_r, exclude_q=q0)
        if clear < min_clear and not plan_only:
            raise RuntimeError(f"move_path: arm passes {clear:.3f} m from a scene point at "
                               f"{np.round(where, 3).tolist()}: add a via point or change the approach")
    if plan_only:
        _emit("move_path_plan", waypoints=len(waypoints), dist_m=dist, clearance=clear, n=len(qs),
              ok=clear is None or clear >= min_clear)   # plan_only never raises on low clearance: check ok
        return qs, clear
    travel = float(np.sum(np.max(np.abs(np.diff(np.vstack([q0] + qs), axis=0)), axis=1)))
    T = max(0.4, dist / speed, travel / qvmax)
    qm = await arm_path(qs, T, settle, correct=correct)
    pm, _ = tcp_fk(qm, h)
    err = float(np.linalg.norm(pm - p_prev))
    _emit("move_path", waypoints=len(waypoints), dist_m=dist, duration=T, clearance=clear, reached=pm, err_m=err,
          ok=err < (max_err if max_err is not None else 0.05))   # max_err=None skips the raise, not the verdict
    if max_err is not None and err > max_err:
        raise RuntimeError(f"move_path ended {err:.3f} m from its last waypoint (reached {np.round(pm, 3).tolist()}): "
                           "contact or lag - look before the next move")
    return pm, clear


def api(pattern=""):
    """One line per public function whose name contains pattern: [await ]name(signature) - first docstring sentence
    (async functions must be awaited). `finish(K.api())` lists them all in one call instead of reading the source."""
    import inspect
    out = []
    for name, f in sorted(globals().items()):
        if name.startswith("_") or not inspect.isfunction(f) or f.__module__ != __name__ or pattern not in name:
            continue
        para = " ".join((inspect.getdoc(f) or "").split("\n\n")[0].split())
        mm = re.search(r"(?<!e\.g)(?<!i\.e)\.\s", para)
        doc = para if mm is None else para[:mm.start() + 1]
        doc = doc if len(doc) <= 240 else doc[:237] + "..."
        pre = "await " if inspect.iscoroutinefunction(f) else ""
        out.append(f"{pre}{name}{inspect.signature(f)} - {doc}")
    return out



async def held_pixels(rows=(110, 205), cols=(50, 206), near_mm=160):
    """Count of wrist-depth pixels nearer than near_mm in the band just above the fingertips: a held item fills it
    (open empty hand ~700, a held banana ~5700; a slipping tangerine fell 2433 -> 738 over five legs before it
    dropped). Anything within ~16 cm of the wrist camera counts: a counter, shelf, fridge face or door near the hand
    inflated readings 1.6-2.4x (a reference taken there made a firm hold read 'slipping'; a drop read 'held' one leg
    late). Take the reference and the checks with the hand >= 0.2 m clear of surfaces. Items rarely slip gradually
    (2 of 66 drops showed 'slipping' first): the grip itself must be centred."""
    from kinex.lib import images
    _, dep = await images.camera_frame("camera_wrist")
    D = np.asarray(images.image_array(dep))
    sub = D[rows[0]:rows[1], cols[0]:cols[1]]
    n = int(((sub > 0) & (sub < near_mm)).sum())
    _emit("held_pixels", n=n)
    return n


def _hold_status(px, ref_px, min_px, max_drop):
    # an empty hand reads ~700-860 whatever the reference (one read 'slipping'); thin items held at the fingertips
    # read about the same, so the absolute test applies only when the reference was well above it
    if min_px and px < min_px and (not ref_px or ref_px >= 1.5 * min_px):
        return "dropped"
    if ref_px:
        if px < 0.35 * ref_px:
            return "dropped"
        if px < (1.0 - max_drop) * ref_px:
            return "slipping"
        return None
    return "dropped" if px < min_px else None


async def place_down(support_z, hang, below=0.01, tol=0.015, speed=0.04, P=None, ring=(0.03, 0.10), min_pts=40):
    """Lower the held item straight down to its support and open only if it landed: TCP target support_z + hang -
    below (hang = grasp TCP height - item bottom, measured at the grasp), correct=0. Returns (status, gap_m), gap =
    stop - (support_z + hang): 'landed' (stop within tol above the expected contact, or lower) -> K.hold(), open;
    'short' (stopped more than tol above: on something else, tilted, or sagging) -> holds, keeps the grip;
    'unreachable' (no IK for the line) -> keeps the grip. It cannot tell "nothing underneath": a stop at the commanded
    depth reads 'landed' both on a slightly lower support (a success) and in free air (an insert that had stalled
    short: the item fell) - confirm the item is over the support (insert reached its end, ok:true) before calling.
    Opening after a stalled or short landing lost the item in 16 episodes; lowering to contact then opening worked.
    P (a fresh robot-free scene cloud, base:base) adds a support check before lowering: at least min_pts points at
    support_z +- 1.2 cm in a ring (ring m) around the TCP xy, else ('no_support', n) and nothing moves - 'landed' in
    free air (shelves starting behind a frame) and on an empty hand were read 5 times."""
    h = await _torso_ready()
    p, R = tcp_fk(await arm_q(), h)
    if P is not None:
        Q = np.asarray(P, float).reshape(-1, 3)
        Q = Q[np.isfinite(Q).all(1)]
        d = np.linalg.norm(Q[:, :2] - p[:2], axis=1)
        n = int(np.sum((d > ring[0]) & (d < ring[1]) & (np.abs(Q[:, 2] - float(support_z)) < 0.012)))
        if n < min_pts:
            _emit("place_down", ok=False, status="no_support", support_pts=n,
                  note="no support points around the item at support_z: not lowered - check the insert depth / support z")
            return "no_support", n
    target = np.array([p[0], p[1], float(support_z) + float(hang) - float(below)])
    try:
        pm, _ = await move_tcp(target, R, straight=True, speed=speed, correct=0)
    except IKFailed as e:
        await hold()
        _emit("place_down", ok=False, status="unreachable", note=f"no IK for the lowering line ({str(e)[:80]}): kept the grip")
        return "unreachable", None
    gap = float(pm[2] - (float(support_z) + float(hang)))
    await hold()
    if gap > tol:
        _emit("place_down", ok=False, status="short", gap_m=round(gap, 4),
              note="stopped above the support (tilted, on something else, or sag): not released - check, then re-plan")
        return "short", gap
    await open_gripper()
    _emit("place_down", ok=True, status="landed", gap_m=round(gap, 4))
    return "landed", gap


async def tuck(x=0.35, z=1.15, y=None, P=None):
    """Bring a held item close to the body for a base move, keeping the hand's orientation: a straight move of the
    TCP to (x, y (default: current), z), else the first of (x+0.05, z), (x+0.1, z), (x, z+0.1), (x+0.05, z+0.15)
    whose straight line plans (pitched or level side-grasp hands could not reach the closest points). Items carried
    with the hand high or 0.48 m out fell or hit fixtures. Under wall cabinets pass a lower z. Raises IKFailed."""
    h = await _torso_ready()
    q0 = await arm_q()
    p, R = tcp_fk(q0, h)
    yy = p[1] if y is None else y
    last = None
    for dx, dz in ((0.0, 0.0), (0.05, 0.0), (0.10, 0.0), (0.0, 0.10), (0.05, 0.15)):
        tgt = np.array([x + dx, yy, z + dz])
        try:
            line_qs(q0, tgt, R, h)
        except IKFailed as e:
            last = e
            continue
        pm, _ = await move_path([(tgt, R)], P=P, max_err=0.03)   # a stalled tuck reported ok at 4 cm (2 tasks)
        _emit("tuck", tcp=pm, tried_offset=[dx, dz])
        return pm
    raise IKFailed(f"tuck: no straight line to a tuck point keeps the hand rotation ({last}); re-orient first or "
                   "plan a via pose", {"reason": "tuck"})


async def roll_for_carry(sign=1.0, duration=1.5):
    """Turn joint 7 by 90 deg so the finger-closing axis turns toward vertical and a finger sits under an item held
    by a side grasp (round fruit fell off pitched side grasps twice; rolled, both fruits of the next episode held).
    Flips the sign if needed to stay inside the j7 limits. Place rolled; undo the roll (-sign) only after release
    (un-rolling above the spot dropped 2). Returns the sign."""
    q = await arm_q()
    if abs(q[6] + sign * math.pi / 2) > LIMITS[6, 1] - 0.05:
        sign = -sign
    await turn_wrist(sign * math.pi / 2, duration=duration)
    return sign


async def carry_to(x, y, yaw=None, vmax=0.3, accel=0.2, wmax=0.4, ref_px=None, min_px=1000, max_drop=0.25, **kw):
    """Gentle drive_to while holding an item, then a hold check; returns THREE values: (odom, status, held_px).

    A heading change over 0.35 rad is turned in place first (carry_turn), then the leg is driven at constant heading
    (a leg that turned while translating dropped an item and stalled off-line). status: status from drive_to, or 'slipping' (px < 75 % of ref_px) / 'dropped' (px < 35 % of ref_px, or
    < min_px without a reference; small items may never fill min_px, so pass ref_px = held_pixels() after the lift).
    On 'slipping' set the item down and re-grasp; on 'dropped' stop and look (it may be on a reachable surface).
    Held items fell in 13 episodes, mostly on legs at accel 0.4-0.5 or vmax 0.5-0.7 with no check between legs."""
    if yaw is not None:
        od0 = await odom()
        dy = wrap(float(yaw) - float(od0[2]))
        if abs(dy) > 0.35:
            od, st, px = await carry_turn(dy, accel=accel, wmax=wmax, ref_px=ref_px, min_px=min_px, max_drop=max_drop)
            if st != "arrived":
                _emit("carry_to", status=st, held_px=px, note="stopped after the turn")
                return od, st, px
    if "timeout" not in kw:      # the 10 s default cut long slow legs short (3 tasks)
        od1 = await odom()
        kw["timeout"] = max(10.0, math.hypot(x - od1[0], y - od1[1]) / max(vmax, 0.05) * 1.5 + 4.0)
    od, st = await drive_to(x, y, yaw, vmax=vmax, accel=accel, wmax=wmax, **kw)
    px = await held_pixels()
    st = _hold_status(px, ref_px, min_px, max_drop) or st
    _emit("carry_to", status=st, held_px=px)
    return od, st, px


async def carry_turn(dyaw, accel=0.2, wmax=0.4, ref_px=None, min_px=1000, max_drop=0.25, **kw):
    """Turn in place by dyaw holding an item, <= 95 deg per step with a hold check; returns THREE values (odom, status, px).

    Items held far out, by an end or unrolled fell in turns: tuck, centre the grip and keep the hand away from
    open doors on the swept side before turning."""
    n = max(1, int(math.ceil(abs(dyaw) / math.radians(95))))   # <= 95 deg per step: a quarter turn from a drifted heading is one step
    od, st, px = await odom(), "arrived", None
    for _ in range(n):
        od, st = await drive_by(0.0, 0.0, dyaw / n, accel=accel, wmax=wmax, **kw)
        px = await held_pixels()
        st = _hold_status(px, ref_px, min_px, max_drop) or st
        _emit("carry_turn", status=st, held_px=px)
        if st != "arrived":
            break
    return od, st, px
