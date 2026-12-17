"""Seeing and measuring with this robot's RGB-D cameras: a physical point from pixels (by one camera's depth, or by
triangulation from two views), a point's pixel, the depth points of a view or of every view, the surface and the
object at a place, a round dish's rim, and pictures marked for reading pixels.

A view's ray comes from its camera's calibrated geometry and from where the camera was when its image was taken,
so the wrist camera serves from any arm pose and the torso cameras from any base pose. Points are [x, y, z] in the
frame asked for. Measuring needs an upright frame, z up, such as base:base, the default: the base's frame where it
stands now, which moves with the base (kinex.lib.kitchen.to_odom carries a point across a drive). Reading a camera
or a frame never advances world time. The measuring is HexaShell's (https://github.com/HexaFuture/HexaShell,
Apache License 2.0), from depth alone: nothing here segments an image.
"""
from dataclasses import asdict, dataclass
from itertools import combinations

import math
import tempfile

import numpy as np

from kinex import device, lib, seconds, world

# The least angle between two views' rays, and the farthest the point may reproject from a view's pixel.
MIN_RAY_ANGLE_DEG, MAX_REPROJECTION_PX = 1., 3.
CAMERAS = ("camera_left", "camera_right", "camera_wrist")
UPRIGHT = "base:base"
# The robot's own depth points: within these distances (m) of the lines between its links' origins.
ARM_LINKS = ("arm/base", "arm/link1", "arm/link2", "arm/link3", "arm/link4", "arm/link5", "arm/link6", "arm/link7",
             "arm/flange", "gripper/tcp")
ARM_RADIUS_M, HAND_RADIUS_M = .10, .075
# The surface under a place: points within SURFACE_R (m, across) of it, in levels of LEVEL_M.
SURFACE_R, LEVEL_M, LEVEL_MIN = .22, .006, 25
# A dish: points from OVER_M to RISE_M over that surface within REACH_M (across) of the point given, on a grid of
# CELL_M; a cell whose points rise more than TALL_M over the surface is a neighbour, and parts of fewer than
# PART_MIN points are specks.
OVER_M, RISE_M, REACH_M, CELL_M, TALL_M, PART_MIN = .012, .22, .24, .02, .15, 30
# Its near side: points within STRIP_M of the line through the middle, within EDGE_M of the outermost one, and the
# rim there within TOP_M of the highest of them; outer: the rim's top from the points within OUTER_M of the outermost.
STRIP_M, EDGE_M, TOP_M, OUTER_M = .02, .025, .01, .01
# Dishes are this wide across the top (m) and this tall over what they stand on.
RADIUS_RANGE, HEIGHT_RANGE = (.04, .22), (.015, .15)
# Its outline from above: the part's outermost point in each SECTOR_DEG, and the circle (of RING_TRIES drawn through
# three of them) that the most of them lie within RING_M of; with fewer than RING_SHARE on it, the part's extent.
SECTOR_DEG, RING_M, RING_SHARE, RING_TRIES = 5., .01, .4, 300


async def _camera_pose(camera, frame, at):
    """The camera's optical frame in frame when at, an image or depth message, was taken (None: now)."""
    optical = getattr(getattr(at, "header", None), "frame_id", "") or f"{camera}:base"
    if at is not None and not seconds(at):  # tf reads time 0 as the latest: the start, once the world has run
        at = 1e-9 if (await world.now()).time_s else None
    return await lib.frames.lookup_transform(frame, optical, at)


async def triangulate(views, frame=UPRIGHT):
    """The point that two or more views of it show, in frame. No depth is used.

    A view is (camera, [u, v]) or (camera, [u, v], at): the pixel of the same physical point in that camera's
    image, and at the image message, or its world time in seconds, the pixel was read from, for where the camera
    was then (the wrist camera moves with the arm, every camera with the base); without at, the latest. Rays need
    parallax: two cameras, or the wrist camera from two arm poses. The result is {valid, reasons, point,
    ray_angle_deg, reprojection_errors_px}, with point, [x, y, z] in frame, only when valid: rays at least 1 deg
    apart, the point in front of every camera and within 3 px of every pixel. Low errors do not prove the pixels
    show one point. Reading geometry and frames never advances world time.

    Example: found = await lib.perception.triangulate([("camera_left", [131, 152]), ("camera_wrist", [120, 98])],
                                                      "arm:base")
    """
    if len(views) < 2:
        raise ValueError("triangulation needs two or more views")
    seen = []
    for camera, pixel, *at in views:
        at = at[0] if at else None
        geometry = await lib.images.camera_geometry(camera)
        ray = (await geometry.unproject([pixel]))[0]
        if not np.isfinite(ray).all():
            raise ValueError(f"{camera} has no ray at pixel {list(pixel)}")
        pose = await _camera_pose(camera, frame, at)
        ray = pose.rotation.apply(ray)
        seen.append((geometry, pose, np.asarray(pixel, dtype=float), ray / np.linalg.norm(ray)))
    angle = max(np.degrees(np.arccos(min(1., abs(a[3] @ b[3])))) for a, b in combinations(seen, 2))
    result = {"valid": False, "reasons": [], "ray_angle_deg": float(angle)}
    if angle < MIN_RAY_ANGLE_DEG:
        return {**result, "reasons": ["insufficient_parallax"]}
    # The point nearest every ray in the least-squares sense.
    projectors = [(np.eye(3) - np.outer(ray, ray), pose.translation) for _, pose, _, ray in seen]
    point = np.linalg.solve(sum(p for p, _ in projectors), sum(p @ origin for p, origin in projectors))
    errors, behind = [], False
    for geometry, pose, pixel, _ in seen:
        local = pose.inv().apply(point)
        behind = behind or bool(local[2] <= 0)
        error = np.linalg.norm((await geometry.project([local]))[0] - pixel) if local[2] > 0 else np.nan
        errors.append(float(error) if np.isfinite(error) else None)
    result["reasons"] = (["not_in_front_of_every_camera"] * behind
                         + ["inconsistent_reprojection"] * any(e is None or e > MAX_REPROJECTION_PX for e in errors))
    result.update(valid=not result["reasons"], reprojection_errors_px=errors)
    return {**result, "point": point.tolist()} if result["valid"] else result


async def locate(camera, pixel, frame=UPRIGHT, depth=None, window_px=2):
    """The point an RGB-D camera's depth shows at a pixel of its image, in frame.

    depth is the depth image from the same acquisition as the image the pixel was read from, the second of
    lib.images.camera_frame(camera); without it, the camera's current frame. Depth is registered to the image, so
    the pixel indexes both. The depth is the median of the valid samples (nonzero, within the profile's valid
    range) within window_px pixels of the pixel, which rides over a missing sample; the point lies on the pixel's
    ray at that depth, and the camera's pose is the one at the depth image's stamp. The result is {valid, reasons,
    pixel, depth_m, samples, spread_m}, plus point, [x, y, z] in frame, when valid: reasons name outside_image or
    no_depth. spread_m is the range of the samples used: a large one means the window straddles an edge, and the
    point may belong to either surface. Reading frames never advances world time.

    Example: image, depth = await lib.images.camera_frame("camera_wrist")
             found = await lib.perception.locate("camera_wrist", [128, 140], "arm:base", depth)
    """
    profile = device(camera).profile
    stream = profile.get("depth")
    if not isinstance(stream, dict):
        raise ValueError(f"{camera} has no depth")
    if stream.get("registration") != "color" or stream.get("quantity") != "z":
        raise ValueError(f"{camera}'s depth is not z registered to its image")
    if depth is None:
        _, depth = await lib.images.camera_frame(camera)
    values = lib.images.image_array(depth)
    u, v = (float(value) for value in pixel)
    result = {"valid": False, "reasons": [], "pixel": [u, v]}
    height, width = values.shape
    column, row = int(round(u)), int(round(v))
    if not (0 <= column < width and 0 <= row < height):
        return {**result, "reasons": ["outside_image"]}
    window = values[max(0, row - window_px):row + window_px + 1,
                    max(0, column - window_px):column + window_px + 1].astype(float).ravel()
    metres = window[window != stream.get("invalid_value", 0)] * stream["scale_m_per_unit"]
    bounds = stream.get("valid_range_m") or {}
    metres = metres[(metres >= bounds.get("min", 0.)) & (metres <= bounds.get("max", np.inf))]
    if not len(metres):
        return {**result, "reasons": ["no_depth"], "samples": 0}
    z = float(np.median(metres))
    ray = (await (await lib.images.camera_geometry(camera)).unproject([[u, v]]))[0]
    if not np.isfinite(ray).all():
        raise ValueError(f"{camera} has no ray at pixel {[u, v]}")
    pose = await _camera_pose(camera, frame, depth)
    point = pose.apply(ray * z)  # unproject's rays have Z = 1: depth is along the optical axis
    return {**result, "valid": True, "depth_m": z, "samples": int(len(metres)),
            "spread_m": float(np.ptp(metres)), "point": [float(value) for value in point]}


async def project(points, camera, frame=UPRIGHT, at=None):
    """Where points of frame appear in a camera's image: one [u, v] per point, NaN for one behind the camera or
    outside the image. at is the image the pixels are for, for where the camera was then; without it, now.

    Example: pixel = (await lib.perception.project([[.6, 0., .2]], "camera_left"))[0]
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    geometry = await lib.images.camera_geometry(camera)
    local = (await _camera_pose(camera, frame, at)).inv().apply(points)
    pixels = np.full((len(points), 2), np.nan)
    ahead = local[:, 2] > 1e-6
    if ahead.any():
        pixels[ahead] = await geometry.project(local[ahead])
    stream = geometry.streams["color"]
    inside = ((pixels[:, 0] >= -.5) & (pixels[:, 0] <= stream["width"] - .5)
              & (pixels[:, 1] >= -.5) & (pixels[:, 1] <= stream["height"] - .5))
    pixels[~inside] = np.nan
    return pixels


async def cloud(camera, frame=UPRIGHT, box=None, depth=None, robot=False):
    """The depth points of a camera's view in frame: {points: Nx3, pixels: Nx2 [u, v] of each, depth: the depth
    image they came from}. box, [u0, v0, u1, v1], keeps the pixels inside it. depth is a depth image to use, the
    second of lib.images.camera_frame(camera); without it, the camera's current one. The robot's own points are
    left out unless robot is true: those near its arm and hand, which hides part of every view.

    Example: seen = await lib.perception.cloud("camera_left", box=[90, 120, 170, 200])
    """
    stream = device(camera).profile.get("depth")
    if not isinstance(stream, dict) or stream.get("registration") != "color" or stream.get("quantity") != "z":
        raise ValueError(f"{camera} has no depth registered to its image")
    if depth is None:
        _, depth = await lib.images.camera_frame(camera)
    values = lib.images.image_array(depth).astype(float) * stream["scale_m_per_unit"]
    bounds = stream.get("valid_range_m") or {}
    valid = (values > 0) & (values >= bounds.get("min", 0.)) & (values <= bounds.get("max", np.inf))
    if box is not None:
        u0, v0, u1, v1 = (int(round(float(value))) for value in box)
        inside = np.zeros_like(valid)
        inside[max(0, v0):v1 + 1, max(0, u0):u1 + 1] = True
        valid &= inside
    rows, columns = np.nonzero(valid)
    pixels = np.c_[columns, rows].astype(float)
    if not len(pixels):
        return {"points": np.zeros((0, 3)), "pixels": pixels, "depth": depth}
    rays = await (await lib.images.camera_geometry(camera)).unproject(pixels)
    points = (await _camera_pose(camera, frame, depth)).apply(rays * values[rows, columns][:, None])
    if not robot:
        keep = ~await on_robot(points, frame, depth)
        points, pixels = points[keep], pixels[keep]
    return {"points": points, "pixels": pixels, "depth": depth}


async def scene(frame=UPRIGHT, cameras=CAMERAS, near=None, radius_m=.45):
    """Every camera's depth points in frame, the robot's own left out: an Nx3 array. near, [x, y] or [x, y, z],
    keeps the points within radius_m across of it.

    Example: points = await lib.perception.scene(near=[.6, .1])
    """
    parts = [(await cloud(camera, frame))["points"] for camera in cameras]
    points = np.concatenate(parts) if parts else np.zeros((0, 3))
    if near is not None:
        points = points[np.hypot(points[:, 0] - near[0], points[:, 1] - near[1]) < radius_m]
    return points


async def on_robot(points, frame=UPRIGHT, at=None):
    """Which points of frame lie on the robot's own arm or hand: a boolean per point, true within 0.10 m of the
    lines between the arm's links, or 0.075 m of the hand's. at is a message of the time the points were seen.

    Example: mine = await lib.perception.on_robot(points)
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    origins = [(await lib.frames.lookup_transform(frame, link, at)).translation for link in ARM_LINKS]
    mine = np.zeros(len(points), dtype=bool)
    for index, (a, b) in enumerate(zip(origins, origins[1:])):
        radius = HAND_RADIUS_M if index >= len(origins) - 2 else ARM_RADIUS_M
        way = b - a
        share = np.clip((points - a) @ way / max(float(way @ way), 1e-12), 0., 1.)
        mine |= np.linalg.norm(points - (a + share[:, None] * way), axis=1) < radius
    return mine


def surface_under(points, place):
    """The height of the surface under place, [x, y, z], among points of an upright frame: the lowest level
    within 0.22 m across of it, up to 0.25 m under it, that holds at least 25 points and a quarter of the fullest
    level's. None when too few points lie there.

    Example: z = lib.perception.surface_under(points, [.6, .1, .25])
    """
    points, p = np.asarray(points, dtype=float).reshape(-1, 3), np.asarray(place, dtype=float)
    near = points[(np.hypot(points[:, 0] - p[0], points[:, 1] - p[1]) < SURFACE_R)
                  & (points[:, 2] > p[2] - .25) & (points[:, 2] < p[2] + .01)]
    if len(near) < LEVEL_MIN:
        return None
    hist, edges = np.histogram(near[:, 2], bins=np.arange(p[2] - .25, p[2] + .01 + LEVEL_M, LEVEL_M))
    if hist.max() < LEVEL_MIN:
        return None
    k = int(np.nonzero(hist >= max(LEVEL_MIN, .25 * hist.max()))[0][0])
    band = near[(near[:, 2] >= edges[k] - LEVEL_M) & (near[:, 2] <= edges[k + 1] + LEVEL_M)]
    return float(np.median(band[:, 2]))


async def measure(camera, box, frame=UPRIGHT, cameras=CAMERAS):
    """The object a pixel box of a camera's image shows, measured from depth in an upright frame: {valid, reasons,
    center: [x, y, z] the middle of what the cameras see of it, top_z, on_z: the surface it stands on, size:
    [length, width, height], long_yaw: the heading of its long side from above (None when round), points}.

    box is [u0, v0, u1, v1] around the object in camera's image, read from a picture (annotate draws a grid). The
    object is what rises 0.012 m or more over the surface under the box's depth points; the other cameras add the
    points they see within its outline. Only seen surfaces are measured: from one side the far half is hidden, so
    the center comes out toward the camera and the size short. Measure again from close by, with the wrist camera
    over it, before a grasp. Fingers close across the narrow side at long_yaw + pi / 2. reasons name no_depth,
    no_surface or nothing_over_surface.

    Example: thing = await lib.perception.measure("camera_left", [96, 130, 140, 170])
    """
    seen = (await cloud(camera, frame, box))["points"]
    result = {"valid": False, "reasons": [], "points": int(len(seen))}
    if len(seen) < 20:
        return {**result, "reasons": ["no_depth"]}
    middle = np.median(seen, axis=0)
    on_z = surface_under(await scene(frame, cameras, middle), [middle[0], middle[1], float(seen[:, 2].max())])
    if on_z is None:
        on_z = surface_under(seen, [middle[0], middle[1], float(seen[:, 2].max())])
    if on_z is None:
        return {**result, "reasons": ["no_surface"]}
    over = seen[seen[:, 2] > on_z + OVER_M]
    if len(over) < 20:
        return {**result, "reasons": ["nothing_over_surface"], "on_z": on_z}
    low, high = np.percentile(over[:, :2], 1, axis=0) - .01, np.percentile(over[:, :2], 99, axis=0) + .01
    for other in cameras:
        if other == camera:
            continue
        more = (await cloud(other, frame))["points"]
        more = more[(more[:, 2] > on_z + OVER_M) & (more[:, 2] < float(over[:, 2].max()) + .02)
                    & np.all((more[:, :2] >= low) & (more[:, :2] <= high), axis=1)]
        over = np.concatenate([over, more])
    flat = over[:, :2] - over[:, :2].mean(axis=0)
    values, vectors = np.linalg.eigh(flat.T @ flat / len(flat))
    long_axis = vectors[:, 1]
    along, across = flat @ long_axis, flat @ np.array([-long_axis[1], long_axis[0]])
    spans = [np.percentile(along, [1, 99]), np.percentile(across, [1, 99])]
    length, width = (float(span[1] - span[0]) for span in spans)
    offset = (long_axis * float(np.mean(spans[0])) + np.array([-long_axis[1], long_axis[0]]) * float(np.mean(spans[1])))
    top = float(np.percentile(over[:, 2], 99))
    center = over[:, :2].mean(axis=0) + offset
    is_round = width > .85 * length
    yaw = math.atan2(long_axis[1], long_axis[0])
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    return {**result, "valid": True, "points": int(len(over)),
            "center": [float(center[0]), float(center[1]), (top + on_z) / 2], "top_z": top, "on_z": on_z,
            "size": [length, width, top - on_z], "long_yaw": None if is_round else float(yaw)}


@dataclass
class Rim:
    """The rim of a round open dish in an upright frame: the middle of its outline from above, half its width
    across, the rim's height on the near side, the surface it stands on, the outer edge of the rim on the near
    side, and the unit direction from the near side to the middle."""
    center: tuple
    radius: float
    top: float
    on_z: float
    edge: tuple
    toward: tuple
    points: int


def rim_of(points, place, side, outer=False):
    """The rim of the round open dish (a bowl, a deep plate, a pot) at place among points of an upright frame:
    (rim, "") with rim a dict of center [x, y], radius, top, on_z, edge [x, y, z], toward [x, y] and points, or
    (None, why). place is [x, y, z], a point on the dish such as its measured center at its top; side is [x, y],
    where the hand comes from, and the rim's edge is its outer edge on that side. outer takes the outermost rim
    there, not the highest: the bottom dish of a stack.

    The surface is the lowest level well covered with points; the dish is the connected part rising over it,
    taller neighbours left out; its outline from above is the circle through most of the part's outermost points.

    Example: rim, why = lib.perception.rim_of(await lib.perception.scene(near=[.6, .1]), [.6, .1, .3], [0., 0.])
    """
    points, p = np.asarray(points, dtype=float).reshape(-1, 3), np.asarray(place, dtype=float)
    zs = surface_under(points, p)
    if zs is None:
        return None, "no surface found under it (too few depth points around it)"
    at = p
    for _ in range(2):
        q, why = _dish_at(points, at, zs)
        if q is None:
            return None, why
        c, radius = _outline(q, at)
        if float(np.max(np.hypot(q[:, 0] - at[0], q[:, 1] - at[1]))) < REACH_M - CELL_M:
            break
        at = np.array([c[0], c[1], p[2]])  # it reaches the edge of what was looked at (a point near its rim)
    if not RADIUS_RANGE[0] < radius < RADIUS_RANGE[1]:
        return None, f"what stands there is {200 * radius:.0f} cm across: not a dish"
    q = q[np.hypot(q[:, 0] - c[0], q[:, 1] - c[1]) < radius + EDGE_M]  # without what stands beside it
    u = c - np.asarray(side, dtype=float)[:2]
    if float(np.linalg.norm(u)) < .05:
        return None, "the hand's side is over the dish's middle"
    u = u / float(np.linalg.norm(u))
    rel = q[:, :2] - c
    along, across = rel @ u, rel @ np.array([-u[1], u[0]])
    strip, a_strip = q[np.abs(across) < STRIP_M], along[np.abs(across) < STRIP_M]
    if len(strip) < 10:
        return None, "the near side of its rim is not seen (if the arm hides it from the cameras, move the hand away)"
    outmost = float(np.percentile(a_strip, 1))
    near = a_strip < outmost + (OUTER_M if outer else EDGE_M)
    top = float(np.percentile(strip[near, 2], 98))
    at_top = a_strip[near & (strip[:, 2] > top - TOP_M)]
    edge_along = float(np.percentile(at_top, 1)) if len(at_top) else outmost
    height = top - zs
    if not HEIGHT_RANGE[0] < height < HEIGHT_RANGE[1]:
        return None, f"its near rim stands {100 * height:.1f} cm over the surface: not a dish"
    e = c + u * edge_along
    return asdict(Rim((float(c[0]), float(c[1])), float(radius), top, zs, (float(e[0]), float(e[1]), top),
                      (float(u[0]), float(u[1])), int(len(q)))), ""


def _outline(q, p):
    """Middle (x, y) and radius of the dish's outline from above in its part q, else of the part's extent."""
    rel = q[:, :2] - np.asarray(p, dtype=float)[:2]
    dist = np.hypot(rel[:, 0], rel[:, 1])
    sector = np.floor((np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) + 180.) / SECTOR_DEG).astype(int)
    order = np.lexsort((-dist, sector))  # by sector, the farthest first
    first = np.r_[True, sector[order][1:] != sector[order][:-1]]
    rim = q[order[first], :2]
    best = (0, None)
    if len(rim) >= 12:
        rng = np.random.default_rng(0)
        for _ in range(RING_TRIES):
            fit = _circle(rim[rng.choice(len(rim), 3, replace=False)])
            if fit is None or not RADIUS_RANGE[0] < fit[1] < RADIUS_RANGE[1]:
                continue
            if float(np.hypot(*(np.asarray(p, dtype=float)[:2] - fit[0]))) > fit[1] + RING_M:
                continue
            on = int(np.sum(np.abs(np.hypot(*(rim - fit[0]).T) - fit[1]) < RING_M))
            if on > best[0]:
                best = (on, fit)
    if best[1] is not None and best[0] >= RING_SHARE * len(rim):
        c, r = best[1]
        fit = _circle(rim[np.abs(np.hypot(*(rim - c).T) - r) < RING_M])
        if fit is not None:
            return fit
    lo, hi = np.percentile(q[:, :2], 1, axis=0), np.percentile(q[:, :2], 99, axis=0)
    return (lo + hi) / 2., float(np.mean(hi - lo) / 2.)


def _circle(xy):
    """The circle through points (x, y) by least squares: (middle, radius), or None (in a line)."""
    a = np.c_[2. * xy, np.ones(len(xy))]
    sol, _, rank, _ = np.linalg.lstsq(a, (xy ** 2).sum(axis=1), rcond=None)
    if rank < 3:
        return None
    c = sol[:2]
    r2 = float(sol[2] + c @ c)
    return (c, float(np.sqrt(r2))) if r2 > 0. else None


def _dish_at(points, p, zs):
    """The points of the dish at p standing on the surface at zs, or (None, why)."""
    dish = points[(points[:, 2] > zs + OVER_M) & (points[:, 2] < zs + RISE_M)
                  & (np.hypot(points[:, 0] - p[0], points[:, 1] - p[1]) < REACH_M)]
    if len(dish) < 60:
        return None, f"too few depth points over the surface at z {zs:.3f} around it"
    cells = {}
    for k, key in enumerate(map(tuple, np.floor(dish[:, :2] / CELL_M).astype(int))):
        cells.setdefault(key, []).append(k)
    low = {key: idx for key, idx in cells.items() if float(np.max(dish[idx, 2])) <= zs + TALL_M}
    if sum(len(idx) for idx in low.values()) < 60:
        return None, "only something taller than a dish there"
    q = _part_at(dish, low, p)
    return (None, "only specks of depth points over the surface there") if q is None else (q, "")


def _part_at(dish, cells, p):
    """The points of the part of cells that is the dish at p: of the parts of PART_MIN points or more, the widest
    whose outline from above holds p or that has a cell next to its cell; else the nearest. None: only specks."""
    here = tuple(np.floor(np.asarray(p, dtype=float)[:2] / CELL_M).astype(int))
    best, width, near, seen = None, 0., None, set()
    for start in cells:
        if start in seen or len(cells[start]) < 2:
            continue
        part, stack = {start}, [start]
        seen.add(start)
        while stack:
            a = stack.pop()
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    b = (a[0] + di, a[1] + dj)
                    if b in cells and b not in seen and len(cells[b]) >= 2:
                        seen.add(b)
                        part.add(b)
                        stack.append(b)
        q = dish[sorted(k for c in part for k in cells[c])]
        if len(q) < PART_MIN:
            continue
        lo, hi = np.percentile(q[:, :2], 1, axis=0), np.percentile(q[:, :2], 99, axis=0)
        around = bool(np.all(lo - CELL_M <= p[:2]) and np.all(p[:2] <= hi + CELL_M))
        at = any(abs(c[0] - here[0]) <= 1 and abs(c[1] - here[1]) <= 1 for c in part)
        if (around or at) and float(np.mean(hi - lo)) > width:
            best, width = q, float(np.mean(hi - lo))
        d = float(np.min(np.hypot(q[:, 0] - p[0], q[:, 1] - p[1])))
        if near is None or d < near[0]:
            near = (d, q)
    if best is not None:
        return best
    return None if near is None else near[1]


def annotate(image, grid=None, marks=(), boxes=(), crop=None, zoom=1):
    """A camera image marked for reading pixels, written as a PNG: its path, for finish(file=...).

    grid draws lines every that many pixels with their pixel numbers. marks are [u, v] or [u, v, label]: a cross
    at a pixel, such as a point project gave. boxes are [u0, v0, u1, v1] or with a label. crop, [u0, v0, u1, v1],
    keeps that region and zoom enlarges the picture by that whole factor; the numbers drawn stay the full image's
    pixels, so a pixel read from the picture is passed on as it is.

    Example: file = lib.perception.annotate(image, grid=32, marks=[[131, 152, "target"]], crop=[64, 96, 192, 224], zoom=3)
    """
    from PIL import Image, ImageDraw
    pixels = lib.images.image_array(image) if hasattr(image, "encoding") else np.asarray(image)
    height, width = pixels.shape[:2]
    u0, v0, u1, v1 = (0, 0, width - 1, height - 1) if crop is None else (
        int(np.clip(round(float(value)), 0, limit)) for value, limit in zip(crop, (width - 1, height - 1) * 2))
    zoom = max(1, int(zoom))
    picture = Image.fromarray(np.ascontiguousarray(pixels[v0:v1 + 1, u0:u1 + 1])).convert("RGB")
    picture = picture.resize((picture.width * zoom, picture.height * zoom), Image.NEAREST)
    draw = ImageDraw.Draw(picture)

    def at(u, v):
        return (float(u) - u0 + .5) * zoom, (float(v) - v0 + .5) * zoom
    if grid:
        step = max(1, int(grid))
        for u in range(-(-u0 // step) * step, u1 + 1, step):
            x = at(u, 0)[0]
            draw.line([(x, 0), (x, picture.height)], fill=(255, 255, 0), width=1)
            draw.text((x + 2, 2), str(u), fill=(255, 255, 0))
        for v in range(-(-v0 // step) * step, v1 + 1, step):
            y = at(0, v)[1]
            draw.line([(0, y), (picture.width, y)], fill=(255, 255, 0), width=1)
            draw.text((2, y + 2), str(v), fill=(255, 255, 0))
    for box in boxes:
        (a, b), (c, d) = at(box[0], box[1]), at(box[2], box[3])
        draw.rectangle([a, b, c, d], outline=(0, 255, 0), width=2)
        if len(box) > 4:
            draw.text((a + 3, b + 3), str(box[4]), fill=(0, 255, 0))
    for mark in marks:
        if not np.isfinite([mark[0], mark[1]]).all():
            continue
        x, y = at(mark[0], mark[1])
        draw.line([(x - 6, y), (x + 6, y)], fill=(255, 0, 0), width=2)
        draw.line([(x, y - 6), (x, y + 6)], fill=(255, 0, 0), width=2)
        if len(mark) > 2:
            draw.text((x + 8, y - 6), str(mark[2]), fill=(255, 0, 0))
    with tempfile.NamedTemporaryFile(prefix="kinex-picture-", suffix=".png", delete=False) as file:
        picture.save(file, format="PNG")
    return file.name


def tile(images):
    """Images side by side in one picture, written as a PNG: its path. images are camera images, pixel arrays or
    paths of pictures annotate wrote, shown at their own heights.

    Example: file = lib.perception.tile([left, right, wrist])
    """
    from PIL import Image
    pictures = [Image.open(image).convert("RGB") if isinstance(image, str) else Image.fromarray(np.ascontiguousarray(
        lib.images.image_array(image) if hasattr(image, "encoding") else np.asarray(image))).convert("RGB")
        for image in images]
    sheet = Image.new("RGB", (sum(p.width for p in pictures) + 4 * (len(pictures) - 1),
                              max(p.height for p in pictures)), (0, 0, 0))
    x = 0
    for picture in pictures:
        sheet.paste(picture, (x, 0))
        x += picture.width + 4
    with tempfile.NamedTemporaryFile(prefix="kinex-picture-", suffix=".png", delete=False) as file:
        sheet.save(file, format="PNG")
    return file.name
