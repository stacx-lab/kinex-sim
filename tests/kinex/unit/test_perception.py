"""The rigs' shipped kinex.lib.perception, RoboDojo's and RoboCasa's: triangulation from camera geometry and frame
lookups, and RoboCasa's location from depth, with geometry, frames, devices and frames' images stood in."""
import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.kinex.geometry import available

pytestmark = pytest.mark.skipif(not available(), reason="needs Kinex Python; set KINEX_PYTHON")
SIMULATORS = Path(__file__).resolve().parents[3] / "simulators"
MODULE = SIMULATORS / "robodojo/robodojo_adapter/configurations/hexashell/workspace/lib/perception.py"
ROBOCASA = SIMULATORS / "robocasa/robocasa_adapter/configurations/handcrafted/workspace/lib/perception.py"
POINT = np.array([.1, -.2, .8])


def looking(origin, target):
    """A camera at origin whose optical +z points at target, +x level."""
    from scipy.spatial.transform import RigidTransform, Rotation
    z = (target - origin) / np.linalg.norm(target - origin)
    x = np.cross(z, [0., 0., 1.])
    x /= np.linalg.norm(x)
    return RigidTransform.from_components(origin, Rotation.from_matrix(np.c_[x, np.cross(z, x), z]))


class Pinhole:
    async def unproject(self, pixels):
        u, v = np.asarray(pixels, float).T
        inside = (0 <= u) & (u < 640) & (0 <= v) & (v < 480)
        return np.where(inside[:, None], np.c_[(u - 320) / 300, (v - 240) / 300, np.ones_like(u)], np.nan)

    async def project(self, points):
        x, y, z = np.asarray(points, float).T
        return np.c_[300 * x / z + 320, 300 * y / z + 240]


def stamped(frame_id, sec=3):
    return SimpleNamespace(frame_id=frame_id, stamp=SimpleNamespace(sec=sec, nanosec=0))


def load(module_path, monkeypatch, cameras, lookups):
    """The library at module_path, its frames and geometry stood in by cameras' poses and a pinhole."""
    import kinex.lib.frames
    import kinex.lib.images

    async def lookup_transform(target, source, stamp=None, timeout_s=5):
        lookups.append((target, source, stamp))
        return cameras[source.replace(":", "/")]

    async def camera_geometry(camera):
        return Pinhole()
    monkeypatch.setattr(kinex.lib.frames, "lookup_transform", lookup_transform)
    monkeypatch.setattr(kinex.lib.images, "camera_geometry", camera_geometry)
    spec = importlib.util.spec_from_file_location("perception", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    clock = SimpleNamespace(time_s=0.)

    async def now():
        return clock
    monkeypatch.setattr(module, "world", SimpleNamespace(now=now))
    return module, clock


@pytest.fixture
def perception(monkeypatch):
    cameras = {"head_camera/base": looking(np.array([0., -.41, 1.31]), POINT),
               "left_camera/base": looking(np.array([-.3, -.25, .97]), POINT)}
    lookups = []
    module, clock = load(MODULE, monkeypatch, cameras, lookups)
    return module, cameras, lookups, clock


def pixel(camera):
    local = camera.inv().apply(POINT)
    return list(300 * local[:2] / local[2] + [320, 240])


def test_two_views_triangulate_the_point_in_the_frame_asked(perception):
    module, cameras, lookups, _ = perception
    image = SimpleNamespace(header=SimpleNamespace(frame_id="left_camera/base", stamp=SimpleNamespace(sec=3, nanosec=0)))
    found = asyncio.run(module.triangulate([("head_camera", pixel(cameras["head_camera/base"])),
                                            ("left_camera", pixel(cameras["left_camera/base"]), image)], "world:base"))
    assert found["valid"] and found["reasons"] == [] and found["point"] == pytest.approx(POINT, abs=1e-9)
    assert found["reprojection_errors_px"] == pytest.approx([0., 0.], abs=1e-6) and found["ray_angle_deg"] > 1
    # The camera's pose is looked up where its image says, when it was taken.
    assert lookups == [("world:base", "head_camera:base", None), ("world:base", "left_camera/base", image)]


def test_views_without_parallax_or_of_different_points_give_no_point(perception):
    module, cameras, _, _ = perception
    head = pixel(cameras["head_camera/base"])
    same = asyncio.run(module.triangulate([("head_camera", head), ("head_camera", head, 3.2)]))
    assert same == {"valid": False, "reasons": ["insufficient_parallax"], "ray_angle_deg": 0.}
    off = asyncio.run(module.triangulate([("head_camera", head),
                                          ("left_camera", list(np.add(pixel(cameras["left_camera/base"]), [25, 0])))]))
    assert not off["valid"] and off["reasons"] == ["inconsistent_reprojection"] and "point" not in off
    assert max(off["reprojection_errors_px"]) > module.MAX_REPROJECTION_PX
    with pytest.raises(ValueError, match="needs two or more views"):
        asyncio.run(module.triangulate([("head_camera", head)]))
    with pytest.raises(ValueError, match="head_camera has no ray at pixel"):
        asyncio.run(module.triangulate([("head_camera", [700, 10]), ("left_camera", head)]))


def test_a_view_from_world_time_zero_is_the_start_once_the_world_has_run(perception):
    """tf reads time 0 as the latest; the start is still exact until the world runs, then 1 ns after it."""
    module, cameras, lookups, clock = perception
    views = [("head_camera", pixel(cameras["head_camera/base"]), 0.), ("left_camera", pixel(cameras["left_camera/base"]))]
    asyncio.run(module.triangulate(views))
    clock.time_s = 1.2
    asyncio.run(module.triangulate(views))
    assert [stamp for _, source, stamp in lookups if source == "head_camera:base"] == [None, 1e-9]


# RoboCasa's library: the same triangulation for its cameras, and location from one RGB-D camera's depth.
DEPTH = {"width": 640, "height": 480, "quantity": "z", "scale_m_per_unit": .001, "invalid_value": 0,
         "valid_range_m": {"min": .03, "max": 10.}, "registration": "color"}


def depth_image(millimetres, frame_id="camera_wrist/base", sec=3):
    """A 16UC1 depth message of an HxW array of millimetres."""
    values = np.asarray(millimetres, dtype="<u2")
    return SimpleNamespace(header=stamped(frame_id, sec), encoding="16UC1", is_bigendian=False,
                           height=values.shape[0], width=values.shape[1], step=2 * values.shape[1],
                           data=values.tobytes())


@pytest.fixture
def robocasa(monkeypatch):
    cameras = {"camera_left/base": looking(np.array([-.2, -.6, 1.2]), POINT),
               "camera_wrist/base": looking(np.array([.3, -.3, 1.1]), POINT)}
    lookups, frames = [], []
    module, clock = load(ROBOCASA, monkeypatch, cameras, lookups)
    profiles = {"camera_wrist": {"depth": DEPTH}, "camera_left": {}}
    monkeypatch.setattr(module, "device", lambda name: SimpleNamespace(profile=profiles[name]))

    async def camera_frame(camera, timeout_s=None, eye=None):
        return None, frames[-1]
    import kinex.lib.images
    monkeypatch.setattr(kinex.lib.images, "camera_frame", camera_frame)
    return module, cameras, lookups, frames, clock


def test_robocasa_views_triangulate_as_robodojo_s(robocasa):
    module, cameras, _, _, _ = robocasa
    found = asyncio.run(module.triangulate([("camera_left", pixel(cameras["camera_left/base"])),
                                            ("camera_wrist", pixel(cameras["camera_wrist/base"]))]))
    assert found["valid"] and found["point"] == pytest.approx(POINT, abs=1e-9)


def test_depth_at_a_pixel_locates_its_point_at_the_depth_image_s_stamp(robocasa):
    module, cameras, lookups, frames, _ = robocasa
    camera = cameras["camera_wrist/base"]
    u, v = pixel(camera)
    z = camera.inv().apply(POINT)[2]
    field = np.full((480, 640), 1000, dtype=int)
    field[int(round(v)) - 2:int(round(v)) + 3, int(round(u)) - 2:int(round(u)) + 3] = round(z * 1000)
    field[int(round(v)), int(round(u))] = 0  # a missing sample: its neighbours give the depth
    depth = depth_image(field)
    found = asyncio.run(module.locate("camera_wrist", [u, v], "world:base", depth))
    assert found["valid"] and found["reasons"] == [] and found["samples"] == 24 and found["spread_m"] == 0.
    assert found["depth_m"] == pytest.approx(z, abs=5e-4) and found["point"] == pytest.approx(POINT, abs=1e-3)
    assert lookups == [("world:base", "camera_wrist/base", depth)]  # where the camera was when it saw the point
    # Without a depth image, the camera's current frame.
    frames.append(depth)
    assert asyncio.run(module.locate("camera_wrist", [u, v]))["point"] == pytest.approx(found["point"])


def test_depth_gives_no_point_outside_the_image_or_where_it_has_no_samples(robocasa):
    module, _, _, _, _ = robocasa
    field = np.zeros((480, 640), dtype=int)
    field[0, 0] = 20  # nearer than the valid range
    depth = depth_image(field)
    assert asyncio.run(module.locate("camera_wrist", [700, 10], depth=depth)) == {
        "valid": False, "reasons": ["outside_image"], "pixel": [700., 10.]}
    none = asyncio.run(module.locate("camera_wrist", [1, 1], depth=depth))
    assert none == {"valid": False, "reasons": ["no_depth"], "pixel": [1., 1.], "samples": 0}
    with pytest.raises(ValueError, match="camera_left has no depth"):
        asyncio.run(module.locate("camera_left", [1, 1], depth=depth))


def test_a_depth_image_from_world_time_zero_is_the_start_once_the_world_has_run(robocasa):
    module, _, lookups, _, clock = robocasa
    depth = depth_image(np.full((480, 640), 800), sec=0)
    asyncio.run(module.locate("camera_wrist", [320, 240], depth=depth))
    clock.time_s = 1.2
    asyncio.run(module.locate("camera_wrist", [320, 240], depth=depth))
    assert [stamp for _, _, stamp in lookups] == [None, 1e-9]
