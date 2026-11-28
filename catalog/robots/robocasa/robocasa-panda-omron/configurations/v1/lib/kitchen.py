"""PandaOmron kitchen toolkit (read skill kitchen-playbook): look, clouds, object finding, IK, arm/gripper/base moves.

Frames: every position is in base:base (chassis origin, x forward, y left, z up) unless a name says odom.
odom = the base pose (x, y, yaw) relative to where the episode started. The arm base sits at
(0, 0, 0.7 + torso) in base:base. TCP = flange * Rz(-90 deg) * (0, 0, 0.097): TCP z is the approach
axis (fingers point along it), TCP x is the finger-closing axis. Rotations are 3x3 numpy matrices.
Only waits advance the stepped simulation; reading cameras, FK and IK cost no sim time.
Every function that acts prints one JSON line {"op": ..., ...} saying what it measured.
"""
import json
import math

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


async def wait(seconds):
    """Advance sim time by seconds; raise EpisodeEnded (after printing it) if the episode ends."""
    try:
        return await world.wait(float(max(0.0, seconds)))
    except Exception as e:  # OperationError carries the world's message
        msg = str(e)
        if "episode" in msg and ("ended" in msg or "done" in msg):
            _emit("episode_ended", message=msg)
            raise EpisodeEnded(msg) from None
        _emit("wait_failed", message=msg)
        raise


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
    """Angle wrapped to (-pi, pi]."""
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
    """Positions in base:base of arm links plus the TCP (for clearance checks)."""
    off = np.array([0, 0, ARM_BASE_Z + torso])
    out = {l: _T(model().fk(list(map(float, q)), l))[:3, 3] + off for l in links}
    out["tcp"] = tcp_fk(q, torso)[0]
    return out


def body_points(q, torso=0.0, n_seg=5):
    """Sample points (base:base) along the arm's links and a box around the hand/fingers (for clearance checks)."""
    names = ["link2", "link3", "link4", "link5", "link6", "link7", "flange"]
    off = np.array([0, 0, ARM_BASE_Z + torso])
    L = [_T(model().fk(list(map(float, q)), l))[:3, 3] + off for l in names]
    pts = [a + s * (b - a) for a, b in zip(L[:-1], L[1:]) for s in np.linspace(0, 1, n_seg)]
    tcp, R = tcp_fk(q, torso)
    for d in (0.0, 0.04, 0.09):           # along -approach from the TCP
        for w in (-0.1, -0.05, 0.0, 0.05, 0.1):  # along the closing axis (hand body is ~0.2 m wide)
            if d == 0.0 and abs(w) > 0.045:
                continue
            for hh in (-0.03, 0.03):
                pts.append(tcp - d * R[:, 2] + w * R[:, 0] + hh * R[:, 1])
    return np.array(pts)


def drop_robot(P, C=None, q=None, torso=0.0, r=0.07):
    """Remove points within r of the arm+hand at posture q (the posture when the cloud was taken): the cameras
    see the robot's own arm and fingers. Returns P (and C if given)."""
    P = np.asarray(P, float).reshape(-1, 3)
    keep = np.isfinite(P).all(1)
    if q is not None:
        for b in body_points(q, torso):
            keep &= np.linalg.norm(P - b, axis=1) > r
    return (P[keep], np.asarray(C).reshape(-1, 3)[keep]) if C is not None else P[keep]


def clearance(qs, P, torso=0.0, ignore=None, ignore_r=0.06, exclude_q=None):
    """Smallest distance (m) from the arm+hand body over postures qs to scene points P (base:base), skipping
    points within ignore_r of `ignore` (e.g. the object being grasped) and, with exclude_q (the posture when the
    cloud was taken), the robot's own arm points. Returns (distance, closest scene point).
    Check a planned path before reaching into cabinets, fridges, ovens or under shelves; < 0.02 m means contact."""
    Q = drop_robot(P, None, exclude_q, torso)
    if ignore is not None:
        Q = Q[np.linalg.norm(Q - np.asarray(ignore, float), axis=1) > ignore_r]
    if len(Q) == 0:
        return float("inf"), None
    if len(Q) > 40000:
        Q = Q[np.random.default_rng(0).choice(len(Q), 40000, replace=False)]
    best, where = float("inf"), None
    for q in (qs if np.ndim(qs) == 2 else [qs]):
        B = body_points(q, torso)
        for b in B:
            d = np.linalg.norm(Q - b, axis=1)
            k = int(np.argmin(d))
            if d[k] < best:
                best, where = float(d[k]), Q[k]
    return best, where


def _flange_target(pos, R, torso):
    Rf = np.asarray(R, float) @ _RZ_M90.T
    pf = np.asarray(pos, float) - TCP_OFFSET * Rf[:, 2] - np.array([0, 0, ARM_BASE_Z + torso])
    return list(map(float, pf)) + quat_from_matrix(Rf)


class IKFailed(ValueError):
    """No arm posture near the seed reaches the TCP pose; .details has reason and errors."""

    def __init__(self, msg, details):
        super().__init__(msg)
        self.details = details


def ik(pos, R, seed, torso=0.0, pos_tol=2e-3, rot_tol=1e-2, accept_m=5e-3, accept_rad=0.03,
       allow_posture_change=False, free_axis=None, fallback=True):
    """Arm joints placing the TCP at pos with rotation R (base:base), nearest seed.

    Uses a larger search budget than the default and accepts a near miss (accept_m, accept_rad);
    a target reachable only by a distant posture raises IKFailed(reason='posture_change') unless
    allow_posture_change, which returns that posture (plan its sweep: it may hit things).
    free_axis=[0,0,1] leaves rotation about the TCP approach axis free. fallback=True retries from recorded
    seeds (elbow_up_seed and forward_seed facing the target, FLIPPED_WRIST, HOME) when the seed fails; the
    result may then be a distant posture (check the sweep). Every answer is verified with FK."""
    m = model()
    opts = {"position_tolerance_m": pos_tol, "rotation_tolerance_rad": rot_tol, "max_iterations": 400,
            "budget": {"max_attempts": 10, "attempt_time_s": 0.05, "max_time_s": 0.4}}
    if free_axis is not None:
        opts["free_axis"] = list(map(float, free_axis))
    names = list(getattr(m, "names", ARM))

    def vec(j):
        return None if j is None else np.array([j[n] for n in names] if isinstance(j, dict) else j, float)
    seed = np.clip(np.asarray(seed, float), LIMITS[:, 0] + 1e-4, LIMITS[:, 1] - 1e-4)
    target, first = _flange_target(pos, R, torso), None
    yaw = math.atan2(float(pos[1]), float(pos[0]))
    seeds = [seed, elbow_up_seed(yaw), forward_seed(yaw), np.array(FLIPPED_WRIST), np.array(HOME)] if fallback else [seed]
    def verified(q):  # the solver's answer checked with FK (a flipped hand or a miss is not a solution)
        p, Rq = tcp_fk(q, torso)
        ok_rot = (float(Rq[:, 2] @ R[:, 2]) > math.cos(2 * accept_rad)) if free_axis is not None else angle_between(Rq, R) < 2 * accept_rad
        return float(np.linalg.norm(p - np.asarray(pos, float))) < 2 * accept_m and ok_rot
    R = np.asarray(R, float)
    for k, s0 in enumerate(seeds):  # the given seed, then postures that solved reaches in recorded episodes
        try:
            q = np.asarray(m.ik(target, list(s0), **opts), float)
            if verified(q):
                return q
            first = first or {"reason": "fk_mismatch"}
            continue
        except ValueError as e:
            d = getattr(e, "details", None) or {}
            first = first or d
            bj = vec(d.get("best_joints"))
            pe, re_ = d.get("position_error_m", 1.0), d.get("rotation_error_rad", 1.0)
            if bj is not None and pe is not None and re_ is not None and pe < accept_m and re_ < accept_rad and verified(bj):
                return bj
            if k == 0 and d.get("reason") == "posture_change":
                if allow_posture_change and d.get("alternative_joints") is not None:
                    return vec(d["alternative_joints"])
                break
            continue
    d = first or {}
    hint = {"posture_change": "reachable only from a distant posture: ik(..., allow_posture_change=True) after "
                              "checking the sweep, or seed elbow_up_seed/forward_seed/FLIPPED_WRIST",
            "out_of_reach": "move the base or torso closer, or tilt the hand"}.get(d.get("reason"), "tilt the hand or seed differently")
    raise IKFailed(f"IK failed ({d.get('reason')}): pos_err={d.get('position_error_m')} rot_err={d.get('rotation_error_rad')}; {hint}",
                   {"reason": d.get("reason"), "position_error_m": d.get("position_error_m"),
                    "rotation_error_rad": d.get("rotation_error_rad"), "target": list(map(float, pos))})


# Postures that solved hard reaches in recorded episodes (IK seeds):
FLIPPED_WRIST = [0.84, 0.70, -0.08, -2.40, -2.36, 1.64, -0.78]  # level hand pointing forward at arm-base height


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
    """Joint waypoints for a straight TCP line from FK(q0) to (pos, R); orientation interpolated."""
    p0, R0 = tcp_fk(q0, torso)
    pos = np.asarray(pos, float)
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
    sec = int(t)
    return {"sec": sec, "nanosec": int(round((t - sec) * 1e9)) % 1000000000}


async def send_arm(qs, times):
    """Publish an arm trajectory (waypoints qs at cumulative times in s); does not wait."""
    pts, last = [], 0.0
    for q, t in zip(qs, times):
        q = np.clip(np.asarray(q, float), LIMITS[:, 0] + 1e-4, LIMITS[:, 1] - 1e-4)
        last = max(0.05, float(t), last + 0.01)  # strictly increasing, as the arm requires
        pts.append({"positions": [float(v) for v in q], "time_from_start": _dur(last)})
    await device("arm").topic("joint_target").publish({"joint_names": ARM, "points": pts})


LAST_BIAS = np.zeros(7)   # joint offset the last correction needed (add it to a following straight move: bias=)


async def _correct(q, rounds, tol, dt=0.25):
    """Re-command q plus the accumulated measured error (the arm settles short under load); returns measured q."""
    global LAST_BIAS
    qm = await arm_q()
    off = np.zeros(7)
    for _ in range(int(rounds)):
        e = np.asarray(q, float) - qm
        if float(np.max(np.abs(e))) < tol:
            break
        off += e
        await send_arm([np.asarray(q, float) + off], [0.15])
        await wait(dt)
        qm = await arm_q()
    LAST_BIAS = off
    return qm


async def arm_to(q, duration=None, vmax=1.0, settle=0.2, smooth=True, correct=2, tol=0.01):
    """Move the arm to joints q (min-jerk over duration, default max|dq|/vmax >= 0.4 s) and wait.
    Then up to `correct` rounds of 0.25 s re-command q + measured error (the arm stops 1-4 cm short
    otherwise). Prints the final lag and the worst joint; returns measured q. A lag that stays after
    correction means contact or a joint that barely moves (j6 near 3 rad stalled twice): look before pushing on."""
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
    lag0 = float(np.max(np.abs(await arm_q() - q)))
    qm = await _correct(q, correct, tol)
    err = float(np.max(np.abs(qm - q)))
    _emit("arm_to", duration=T, max_joint_move=dq, lag_before_rad=lag0, lag_rad=err,
          worst_joint=int(np.argmax(np.abs(qm - q))) + 1, ok=err < 0.03)
    return qm


async def arm_path(qs, duration, settle=0.2, correct=1, tol=0.01, bias=None, minjerk=False):
    """Run joint waypoints qs evenly over duration (e.g. from line_qs), wait, correct the end, report lag.
    bias (7,) is added to every commanded waypoint, e.g. K.LAST_BIAS after a correction near the same pose
    (carrying it into the next straight move kept a push on target; expect a few mm of extra sag).
    minjerk=True times the waypoints for a smooth start and stop (carrying open containers)."""
    n = len(qs)
    b = np.zeros(7) if bias is None else np.asarray(bias, float)
    ts = [duration * (i + 1) / n for i in range(n)]
    if minjerk:
        u = np.linspace(0, 1, 2001)
        prog = u ** 3 * (10 - 15 * u + 6 * u ** 2)
        ts = [duration * float(np.interp((i + 1) / n, prog, u)) for i in range(n)]
    await send_arm([np.asarray(q, float) + b for q in qs], ts)
    await wait(duration + settle)
    lag0 = float(np.max(np.abs(await arm_q() - np.asarray(qs[-1]))))
    qm = await _correct(qs[-1], correct, tol)
    err = float(np.max(np.abs(qm - np.asarray(qs[-1]))))
    _emit("arm_path", n=n, duration=duration, lag_before_rad=lag0, lag_rad=err, ok=err < 0.03)
    return qm


async def move_tcp(pos, R=None, duration=None, straight=False, speed=0.25, settle=0.2, seed=None,
                   free_axis=None, correct=1, bias=None, max_err=None):
    """Move the TCP to pos (base:base) with rotation R (default: keep current). straight=True follows a
    line at `speed` m/s (bias: joint offset added to its waypoints, see arm_path). Returns (measured TCP
    position, error m). Raises IKFailed if unreachable; with max_err (m) raises RuntimeError when the TCP ends
    farther than that (use it for free-space moves; contact moves legitimately stop short). correct=0 for presses."""
    h = await torso_h()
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
        if float(np.max(np.abs(q - q0))) > 2.5:
            _emit("move_tcp_warning", note="large joint jump; check the sweep", max_joint_move=float(np.max(np.abs(q - q0))))
        qm = await arm_to(q, duration, settle=settle, correct=correct)
    pm, _ = tcp_fk(qm, h)
    err = float(np.linalg.norm(pm - pos))
    _emit("move_tcp", target=pos, reached=pm, err_m=err, ok=err < 0.01)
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


async def torso_to(height, duration=None, settle=0.1, block=True):
    """Move the torso lift to height (0..0.34 m) and wait until it is there (block=False: only send it)."""
    h0 = await torso_h()
    height = float(min(TORSO_MAX, max(0.0, height)))
    T = float(duration) if duration else max(0.3, abs(height - h0) / 0.15)
    await device("torso").topic("joint_target").publish(
        {"joint_names": [TORSO], "points": [{"positions": [height], "time_from_start": _dur(T)}]})
    if not block:
        _emit("torso_sent", target=height, duration=T)
        return h0
    await wait(T + settle)
    h, extra = await torso_h(), 0.0
    while abs(h - height) > 0.005 and extra < 2.0:  # a reading taken mid-move misplaced later reaches
        await wait(0.1)
        extra += 0.1
        h = await torso_h()
    _emit("torso_to", target=height, reached=h, extra_wait=round(extra, 2), ok=abs(h - height) < 0.01)
    return h


async def grip(value, wait_s=None):
    """Gripper command -1 (open) .. +1 (closed); waits for the command to travel (0.5 s full stroke)."""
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
                   stall_s=0.6, accel=None):
    """Drive the base origin to odom pose (x, y, yaw) by closed-loop twists with deadband compensation.

    vmax m/s, wmax rad/s are real speeds; accel (m/s^2, rad/s^2) ramps speed changes, e.g. 0.3 while
    carrying an object (an unramped strafe/turn shook a held bowl loose). Stops on arrival, timeout, or a stall (commanded motion but
    no progress for stall_s: contact). Returns (odom, status) with status 'arrived'|'stalled'|'timeout'."""
    t, still, prev, last_v = 0.0, 0.0, None, (0.0, 0.0, 0.0)
    status = "timeout"
    od = await odom()
    while t < timeout:
        od = await odom()
        ex, ey = x - od[0], y - od[1]
        eyaw = 0.0 if yaw is None else wrap(yaw - od[2])
        dist = math.hypot(ex, ey)
        if dist < tol and abs(eyaw) < tol_yaw:
            status = "arrived"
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
            if (sp > 0.05 and moved < 0.2 * sp * dt) or (sp <= 0.05 and abs(w) > 0.1 and turned < 0.2 * abs(w) * dt):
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
    _emit("drive_to", goal=[x, y, yaw], odom=od, status=status, sim_s=round(t, 2))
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
    With dx=dy=0 it turns in place (the origin swings 0.21 m * angle). Same return as drive_to."""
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


def crop(P, C=None, box=None):
    """Finite points (and colors) inside box [[xmin,ymin,zmin],[xmax,ymax,zmax]] (base:base); P may be Nx3 or HxWx3."""
    P = np.asarray(P, float).reshape(-1, 3)
    C = None if C is None else np.asarray(C).reshape(-1, 3)
    m = np.isfinite(P).all(1)
    if box is not None:
        lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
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
    """(h in degrees 0..360, s 0..1, v 0..1) arrays of an RGB uint8 array (any leading shape)."""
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


def objects_on(P, C, surface, box, min_height=0.01, max_height=0.4, cell=0.01, min_pts=30):
    """Clusters of points standing on a surface at height `surface` inside xy box [[xmin,ymin],[xmax,ymax]].

    Points between surface+min_height and surface+max_height are binned on an xy grid and grouped by
    8-connected cells. Returns a list sorted by size of dicts: center (xy median, z middle), lo, hi,
    top, n, rgb (median color), size (x/y/z extent), major_xy (long horizontal axis), points (its Nx3 points). Drop the wrist camera's own
    finger points first (they merge with objects under the hand)."""
    lo2, hi2 = np.asarray(box[0], float)[:2], np.asarray(box[1], float)[:2]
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
        out.append({"center": ctr, "lo": lo, "hi": hi, "top": float(hi[2]), "n": int(len(G)),
                    "rgb": np.median(GC, 0).astype(int), "size": hi - lo, "major_xy": evec[:, -1], "points": G})
    out.sort(key=lambda o: -o["n"])
    return out


def points_near(P, center, radius=0.04, zmin=None):
    """Number of points within radius (xy) of center and above zmin: is something still there / now there?"""
    P = np.asarray(P, float).reshape(-1, 3)
    m = np.isfinite(P).all(1) & (np.hypot(P[:, 0] - center[0], P[:, 1] - center[1]) < radius)
    if zmin is not None:
        m &= P[:, 2] > zmin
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
    """Save a top-down color image of points in box (row 0 = max x, column 0 = max y); returns the PNG path."""
    import tempfile
    from PIL import Image
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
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


async def pick(center, R=None, pre=0.10, below=0.0, lift=0.10, close_s=None, descend_s=None):
    """Top-down style pick: open, go `pre` m above center along the approach axis, straight to center
    (minus `below` along approach), close, lift straight up by `lift`. R defaults to rot_down().
    Returns the measured TCP after the lift. The grip command is not a measured opening: verify the hold
    afterwards (look at the wrist camera / re-measure the object where it was)."""
    R = rot_down() if R is None else np.asarray(R, float)
    a = R[:, 2]
    c = np.asarray(center, float) + below * a
    await open_gripper()
    await move_tcp(c - pre * a, R, max_err=0.05)
    await move_tcp(c, R, straight=True, duration=descend_s)
    await close_gripper(close_s)
    pm, _ = await move_tcp(c + np.array([0, 0, lift]), R, straight=True)
    _emit("pick", center=c, tcp=pm)
    return pm


async def place(target, R=None, pre=0.10, release_s=None, retreat=0.10):
    """Go `pre` m above target, straight down to target (TCP position), open, retreat straight up."""
    R = tcp_fk(await arm_q(), await torso_h())[1] if R is None else np.asarray(R, float)
    t = np.asarray(target, float)
    await move_tcp(t + np.array([0, 0, pre]), R, max_err=0.05)
    await move_tcp(t, R, straight=True)
    await open_gripper(release_s)
    pm, _ = await move_tcp(t + np.array([0, 0, retreat]), R, straight=True)
    _emit("place", target=t, tcp=pm)
    return pm


async def push(start, direction, distance, R=None, speed=0.15, pre=0.08, close=True):
    """Push along `direction` (base:base) for `distance` m starting at `start`, gripper closed.
    Goes to start - pre*direction first. Returns (final TCP, error to goal)."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    s = np.asarray(start, float)
    R = rot_forward(30.0, math.degrees(math.atan2(d[1], d[0]))) if R is None else np.asarray(R, float)
    if close:
        await close_gripper()
    await move_tcp(s - pre * d, R, max_err=0.05)
    pm, err = await move_tcp(s + distance * d, R, straight=True, speed=speed)
    _emit("push", start=s, direction=d, distance=distance, tcp=pm, err_m=err)
    return pm, err


async def retreat(back=0.12, up=0.12, toward=0.10, home=False, up_first=False):
    """Open the gripper, back the TCP away along -approach by `back`, up by `up` (up_first: lift first, e.g.
    when a door or shelf lip rises toward the robot), then horizontally toward the robot by `toward`; HOME if asked.
    Several tasks' success registered only once the hand had moved well away after the release."""
    await open_gripper()
    h = await torso_h()
    p, R = tcp_fk(await arm_q(), h)
    a = R[:, 2]
    legs = [np.array([0, 0, up]), -back * a] if up_first else [-back * a, np.array([0, 0, up])]
    pxy = p[:2] / max(1e-6, float(np.linalg.norm(p[:2])))
    legs.append(np.array([-pxy[0], -pxy[1], 0.0]) * toward)
    try:
        cur = p.copy()
        for leg in legs:
            if float(np.linalg.norm(leg)) > 1e-3:
                cur = cur + leg
                await move_tcp(cur, R, straight=True, correct=0)
    except IKFailed as e:
        _emit("retreat_partial", reason=str(e))
    if home:
        await arm_to(HOME)
    p2, _ = tcp_fk(await arm_q(), h)
    _emit("retreat", moved_m=float(np.linalg.norm(p2 - p)))
    return p2


def axis_rot(axis, ang):
    """3x3 rotation by ang (rad) about axis."""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


async def rotate_about(pivot, axis, angle, duration, steps=None, settle=0.2, correct=0):
    """Swing the TCP (position and orientation) by angle (rad) about the line through pivot along axis
    (base:base): pulling a hinged door by its handle (vertical axis at the hinge; horizontal for oven or
    dishwasher doors). Solves IK per step without posture jumps; returns (measured TCP, final step's target)."""
    h = await torso_h()
    q0 = await arm_q()
    p0, R0 = tcp_fk(q0, h)
    n = steps or max(2, int(abs(angle) / math.radians(4)) + 1)
    piv = np.asarray(pivot, float)
    q, qs, tgt = q0, [], p0
    for i in range(1, n + 1):
        Rr = axis_rot(axis, angle * i / n)
        tgt = piv + Rr @ (p0 - piv)
        qn = ik(tgt, Rr @ R0, q, h, fallback=False)
        if float(np.max(np.abs(qn - q))) > 0.6:
            raise IKFailed(f"arc breaks posture at step {i}/{n}", {"reason": "posture_change", "step": i})
        q = qn
        qs.append(q)
    qm = await arm_path(qs, duration, settle, correct=correct)
    pm, _ = tcp_fk(qm, h)
    _emit("rotate_about", angle_deg=math.degrees(angle), target=tgt, reached=pm, err_m=float(np.linalg.norm(pm - tgt)))
    return pm, tgt
