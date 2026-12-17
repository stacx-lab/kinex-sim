"""Seeing and measuring with this station's three RGB cameras, without depth: a physical point from its pixels in
two views (triangulation) or from one pixel and a known height, a point's pixel, and pictures marked for reading
pixels.

A view's ray comes from its camera's calibrated geometry and from where the camera was when its image was taken,
so a wrist camera serves from any arm pose. Points are [x, y, z] in the frame asked for, world:base by default: the
table's frame, z up, the table top at z 0.765. Reading a camera or a frame never advances world time. Nothing here
segments an image: the pixels come from whoever reads the pictures.
"""
from itertools import combinations

import tempfile

import numpy as np

from kinex import lib, seconds, world

# The least angle between two views' rays, and the farthest the point may reproject from a view's pixel.
MIN_RAY_ANGLE_DEG, MAX_REPROJECTION_PX = 1., 3.


async def triangulate(views, frame="world:base"):
    """The point that two or more views of it show, in frame.

    A view is (camera, [u, v]) or (camera, [u, v], at): the pixel of the same physical point in that camera's
    image, and at the image message, or its world time in seconds, the pixel was read from, for where the camera
    was then (a wrist camera moves with its arm); without at, the latest. Rays need parallax: the head camera and a
    wrist camera, or one wrist camera from two arm poses. The result is {valid, reasons, point, ray_angle_deg,
    reprojection_errors_px}, with point, [x, y, z] in frame, only when valid: rays at least 1 deg apart, the point
    in front of every camera and within 3 px of every pixel. Low errors do not prove the pixels show one point.
    Reading geometry and frames never advances world time.

    Example: found = await lib.perception.triangulate([("head_camera", [229, 305]), ("left_camera", [185, 323])],
                                                      "left_arm:base")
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


async def _camera_pose(camera, frame, at):
    """The camera's optical frame in frame when at, an image message, was taken (None: now)."""
    optical = getattr(getattr(at, "header", None), "frame_id", "") or f"{camera}:base"
    if at is not None and not seconds(at):  # tf reads time 0 as the latest: the start, once the world has run
        at = 1e-9 if (await world.now()).time_s else None
    return await lib.frames.lookup_transform(frame, optical, at)


async def project(points, camera, frame="world:base", at=None):
    """Where points of frame appear in a camera's image: one [u, v] per point, NaN for one behind the camera or
    outside the image. at is the image the pixels are for, for where the camera was then; without it, now.

    Example: pixel = (await lib.perception.project([[.1, -.1, .8]], "head_camera"))[0]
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


async def at_height(camera, pixel, z, frame="world:base", at=None):
    """The point a pixel shows on the level plane at height z of frame, an upright frame: where the pixel's ray
    meets it. Use it when the height is known: a point on the table top (z 0.765 in world:base), or on top of a
    thing of known height. The result is {valid, reasons, pixel, point, range_m, m_per_px}: reasons name
    no_ray or parallel_or_behind (the ray never meets the plane ahead of the camera), and m_per_px says how far a
    one-pixel slip moves the point. A pixel on something taller than z gives a point behind it.

    Example: spot = await lib.perception.at_height("head_camera", [412, 233], .765)
    """
    geometry = await lib.images.camera_geometry(camera)
    u, v = (float(value) for value in pixel)
    result = {"valid": False, "reasons": [], "pixel": [u, v]}
    rays = await geometry.unproject([[u, v], [u + 1., v], [u, v + 1.]])
    if not np.isfinite(rays[0]).all():
        return {**result, "reasons": ["no_ray"]}
    pose = await _camera_pose(camera, frame, at)

    def meet(ray):
        way = pose.rotation.apply(ray)
        if abs(way[2]) < 1e-9:
            return None
        along = (float(z) - pose.translation[2]) / way[2]
        return None if along <= 0 else pose.translation + along * way
    point = meet(rays[0])
    if point is None:
        return {**result, "reasons": ["parallel_or_behind"]}
    slips = [np.linalg.norm(other - point) for other in map(meet, rays[1:]) if np.isfinite(rays[1:]).all() and other is not None]
    return {**result, "valid": True, "point": [float(value) for value in point],
            "range_m": float(np.linalg.norm(point - pose.translation)),
            "m_per_px": float(max(slips)) if slips else None}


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
