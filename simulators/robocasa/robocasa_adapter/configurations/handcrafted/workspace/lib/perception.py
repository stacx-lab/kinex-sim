"""Locating a physical point in 3D from camera pixels: by triangulation from two or more calibrated views, or from
one RGB-D camera's depth at the pixel.

A view's ray comes from its camera's calibrated geometry and from where the camera was when its image was taken,
so the wrist camera serves from any arm pose and the torso cameras from any base pose.
"""
from itertools import combinations

import numpy as np

from kinex import device, lib, seconds, world

# The least angle between two views' rays, and the farthest the point may reproject from a view's pixel.
MIN_RAY_ANGLE_DEG, MAX_REPROJECTION_PX = 1., 3.


async def triangulate(views, frame="world:base"):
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
        optical = getattr(getattr(at, "header", None), "frame_id", "") or f"{camera}:base"
        if at is not None and not seconds(at):  # tf reads time 0 as the latest: the start, once the world has run
            at = 1e-9 if (await world.now()).time_s else None
        geometry = await lib.images.camera_geometry(camera)
        ray = (await geometry.unproject([pixel]))[0]
        if not np.isfinite(ray).all():
            raise ValueError(f"{camera} has no ray at pixel {list(pixel)}")
        pose = await lib.frames.lookup_transform(frame, optical, at)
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


async def locate(camera, pixel, frame="world:base", depth=None, window_px=2):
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
    optical = getattr(getattr(depth, "header", None), "frame_id", "") or f"{camera}:base"
    at = depth
    if not seconds(depth):  # tf reads time 0 as the latest: the start, once the world has run
        at = 1e-9 if (await world.now()).time_s else None
    pose = await lib.frames.lookup_transform(frame, optical, at)
    point = pose.apply(ray * z)  # unproject's rays have Z = 1: depth is along the optical axis
    return {**result, "valid": True, "depth_m": z, "samples": int(len(metres)),
            "spread_m": float(np.ptp(metres)), "point": [float(value) for value in point]}
