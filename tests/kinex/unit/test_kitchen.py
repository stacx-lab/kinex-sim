"""RoboCasa's hexashell configuration's shipped libraries, kinex.lib.perception and kinex.lib.kitchen, with the
devices, frames and camera geometry stood in: measuring from depth, and the goals a motion sends."""
import asyncio
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.kinex.geometry import available

pytestmark = pytest.mark.skipif(not available(), reason="needs Kinex Python; set KINEX_PYTHON")
LIB = (Path(__file__).resolve().parents[3]
       / "simulators/robocasa/robocasa_adapter/configurations/hexashell/workspace/lib")
WIDTH, HEIGHT, FOCAL = 64, 48, 60.


def load(name):
    spec = importlib.util.spec_from_file_location(name, LIB / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def transform(translation, rotation=None):
    from scipy.spatial.transform import RigidTransform, Rotation
    return RigidTransform.from_components(translation, rotation or Rotation.identity())


class Pinhole:
    streams = {"color": {"width": WIDTH, "height": HEIGHT}}

    async def unproject(self, pixels):
        u, v = np.asarray(pixels, float).T
        return np.c_[(u - WIDTH / 2) / FOCAL, (v - HEIGHT / 2) / FOCAL, np.ones_like(u)]

    async def project(self, points):
        x, y, z = np.asarray(points, float).T
        return np.c_[FOCAL * x / z + WIDTH / 2, FOCAL * y / z + HEIGHT / 2]


def depth_image(metres):
    """A 16UC1 millimetre depth image message of an array of metres."""
    data = np.rint(np.asarray(metres) * 1000).astype("<u2")
    return SimpleNamespace(encoding="16UC1", is_bigendian=0, height=data.shape[0], width=data.shape[1],
                           step=data.shape[1] * 2, data=data.tobytes(),
                           header=SimpleNamespace(frame_id="camera_wrist/base", stamp=SimpleNamespace(sec=2, nanosec=0)))


@pytest.fixture
def perception(monkeypatch):
    """The library with one camera looking straight down from 1 m over the origin of an upright frame, and the
    robot's links far from what it sees."""
    import kinex.lib.frames
    import kinex.lib.images
    from scipy.spatial.transform import Rotation
    module = load("perception")
    down = transform([0., 0., 1.], Rotation.from_euler("x", 180, degrees=True))  # optical z down, x along +x
    frames = {"camera_wrist/base": down, **{link: transform([5., 5., 5.]) for link in module.ARM_LINKS}}
    profile = {"depth": {"registration": "color", "quantity": "z", "scale_m_per_unit": .001, "invalid_value": 0,
                         "valid_range_m": {"min": .02, "max": 10.}}}
    state = SimpleNamespace(depth=depth_image(np.full((HEIGHT, WIDTH), 1.)), frames=frames)

    async def lookup_transform(target, source, stamp=None, timeout_s=5):
        return state.frames[source.replace(":", "/")]

    async def camera_geometry(camera):
        return Pinhole()

    async def camera_frame(camera, timeout_s=None, eye=None):
        return None, state.depth

    async def now():
        return SimpleNamespace(time_s=3.)
    monkeypatch.setattr(kinex.lib.frames, "lookup_transform", lookup_transform)
    monkeypatch.setattr(kinex.lib.images, "camera_geometry", camera_geometry)
    monkeypatch.setattr(kinex.lib.images, "camera_frame", camera_frame)
    monkeypatch.setattr(module, "device", lambda name: SimpleNamespace(profile=profile))
    monkeypatch.setattr(module, "world", SimpleNamespace(now=now))
    return module, state


def test_depth_points_are_placed_in_the_frame_and_project_back_to_their_pixels(perception):
    module, state = perception
    seen = asyncio.run(module.cloud("camera_wrist"))
    assert seen["points"].shape == (WIDTH * HEIGHT, 3) and seen["depth"] is state.depth
    assert np.allclose(seen["points"][:, 2], 0., atol=1e-9)  # the floor, 1 m under the camera
    # Pixel (u, v) looks along +x for u and, the camera looking down, along -y for v.
    corner = seen["points"][np.all(seen["pixels"] == [WIDTH - 1, 0], axis=1)][0]
    assert corner[0] > 0 and corner[1] > 0
    assert np.allclose(asyncio.run(module.project(seen["points"], "camera_wrist")), seen["pixels"], atol=1e-6)
    boxed = asyncio.run(module.cloud("camera_wrist", box=[10, 5, 19, 9]))
    assert len(boxed["points"]) == 50 and boxed["pixels"].min(axis=0).tolist() == [10, 5]
    located = asyncio.run(module.locate("camera_wrist", [WIDTH / 2, HEIGHT / 2], depth=state.depth))
    assert located["valid"] and located["point"] == pytest.approx([0., 0., 0.], abs=1e-9)
    # A point behind the camera or outside its image has no pixel.
    assert np.isnan(asyncio.run(module.project([[0., 0., 2.], [5., 0., 0.]], "camera_wrist"))).all()


def test_the_robots_own_points_are_left_out_of_a_cloud(perception):
    module, state = perception
    # The hand hangs 0.5 m under the camera: its last two links 0.1 m apart on the optical axis.
    state.frames.update({"arm/flange": transform([0., 0., .55]), "gripper/tcp": transform([0., 0., .45])})
    metres = np.full((HEIGHT, WIDTH), 1.)
    metres[20:28, 28:36] = .5
    state.depth = depth_image(metres)
    seen = asyncio.run(module.cloud("camera_wrist"))
    assert len(seen["points"]) == WIDTH * HEIGHT - 64 and seen["points"][:, 2].max() < .01
    assert len(asyncio.run(module.cloud("camera_wrist", robot=True))["points"]) == WIDTH * HEIGHT
    assert asyncio.run(module.on_robot([[0., 0., .5], [0., 0., .3], [.2, 0., .5]])).tolist() == [True, False, False]


def bowl(center=(.6, .1), radius=.08, height=.06, table=.2):
    """Depth points of a table top and of a bowl standing on it: its wall, rim and inside, densely."""
    rng = np.random.default_rng(1)
    flat = np.c_[rng.uniform(center[0] - .3, center[0] + .3, 6000), rng.uniform(center[1] - .3, center[1] + .3, 6000)]
    flat = flat[np.hypot(*(flat - center).T) > radius]
    points = [np.c_[flat, np.full(len(flat), table)]]
    angles = rng.uniform(0, 2 * math.pi, 4000)
    z = rng.uniform(.015, height, 4000)
    r = radius - .02 * (1 - z / height)  # the wall flares to the rim
    points.append(np.c_[center[0] + r * np.cos(angles), center[1] + r * np.sin(angles), table + z])
    inner = rng.uniform(0, radius - .025, 2000)
    angles = rng.uniform(0, 2 * math.pi, 2000)
    points.append(np.c_[center[0] + inner * np.cos(angles), center[1] + inner * np.sin(angles), np.full(2000, table + .015)])
    return np.concatenate(points)


def test_a_dishs_rim_is_found_on_the_side_the_hand_comes_from(perception):
    module, _ = perception
    points = bowl()
    assert module.surface_under(points, [.6, .1, .27]) == pytest.approx(.2, abs=.004)
    rim, why = module.rim_of(points, [.6, .1, .26], [0., 0.])
    assert why == "" and rim["center"] == pytest.approx([.6, .1], abs=.006)
    assert rim["radius"] == pytest.approx(.08, abs=.008) and rim["top"] == pytest.approx(.26, abs=.006)
    assert rim["on_z"] == pytest.approx(.2, abs=.004)
    toward = np.array([.6, .1]) / np.hypot(.6, .1)
    assert rim["toward"] == pytest.approx(toward, abs=.02)
    # The edge is the rim's outer edge nearest the hand's side.
    assert rim["edge"][:2] == pytest.approx(np.array([.6, .1]) - .08 * toward, abs=.01) and rim["edge"][2] == rim["top"]
    assert module.rim_of(points[points[:, 2] < .21], [.6, .1, .26], [0., 0.])[0] is None  # a bare table
    assert module.rim_of(points, [.6, .1, .26], [.6, .1])[1] == "the hand's side is over the dish's middle"
    assert module.surface_under(points[:10], [.6, .1, .27]) is None


def test_an_object_is_measured_over_the_surface_it_stands_on(perception, monkeypatch):
    module, _ = perception
    rng = np.random.default_rng(2)
    table = np.c_[rng.uniform(.3, .9, 5000), rng.uniform(-.3, .3, 5000), np.full(5000, .2)]
    # A box 0.12 x 0.04 x 0.05 m, its long side turned 30 degrees: its top and its sides.
    local = np.c_[rng.uniform(-.06, .06, 3000), rng.uniform(-.02, .02, 3000), rng.uniform(0, .05, 3000)]
    local[:1500, 2] = .05
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    thing = np.c_[.6 + c * local[:, 0] - s * local[:, 1], .05 + s * local[:, 0] + c * local[:, 1], .2 + local[:, 2]]
    everything = np.concatenate([table, thing])

    async def cloud(camera, frame=module.UPRIGHT, box=None, depth=None, robot=False):
        near = everything[np.hypot(everything[:, 0] - .6, everything[:, 1] - .05) < .1] if box else everything
        return {"points": near if camera == "camera_left" else np.zeros((0, 3)), "pixels": None, "depth": None}
    monkeypatch.setattr(module, "cloud", cloud)
    found = asyncio.run(module.measure("camera_left", [10, 10, 20, 20]))
    assert found["valid"] and found["on_z"] == pytest.approx(.2, abs=.004)
    assert found["center"] == pytest.approx([.6, .05, .225], abs=.006) and found["top_z"] == pytest.approx(.25, abs=.003)
    assert found["size"] == pytest.approx([.12, .04, .05], abs=.008)
    assert found["long_yaw"] == pytest.approx(math.radians(30), abs=.05)

    async def empty(camera, frame=module.UPRIGHT, box=None, depth=None, robot=False):
        return {"points": np.zeros((0, 3)), "pixels": None, "depth": None}
    monkeypatch.setattr(module, "cloud", empty)
    assert asyncio.run(module.measure("camera_left", [0, 0, 5, 5])) == {
        "valid": False, "reasons": ["no_depth"], "points": 0}


def test_pictures_are_marked_with_full_image_pixels(perception):
    from PIL import Image
    module, _ = perception
    pixels = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    file = module.annotate(pixels, grid=16, marks=[[40, 20, "target"], [float("nan"), 0]], boxes=[[30, 10, 50, 30]],
                           crop=[24, 8, 55, 39], zoom=3)
    picture = np.asarray(Image.open(file))
    assert picture.shape == (96, 96, 3)
    # The mark's cross lies at its pixel within the crop, enlarged: (40 - 24 + 0.5) * 3, (20 - 8 + 0.5) * 3.
    assert picture[37, 49].tolist() == [255, 0, 0] and picture[2, 90].tolist() == [0, 0, 0]
    sheet = np.asarray(Image.open(module.tile([file, pixels])))
    assert sheet.shape == (96, 96 + 4 + WIDTH, 3)


class Goal:
    """A device's action: records its goals and gives the result the test set, raising for an aborted one."""

    def __init__(self, sent, name, results):
        self.sent, self.name, self.results = sent, name, results

    def __call__(self, **fields):
        self.sent.append((self.name, fields))
        return self._result()

    async def _result(self):
        from kinex import RPCError
        result = self.results.get(self.name, {"stop_reason": "reached", "steps": 4})
        result = result.pop(0) if isinstance(result, list) else result
        if result["stop_reason"] not in ("reached", "angle"):
            raise RPCError(f"{self.name} was aborted", code="goal_aborted", details={"result": result})
        return result


@pytest.fixture
def kitchen(monkeypatch, perception):
    """The library with an arm whose TCP stands 0.1 m past its flange, a lift at 0.1 m and a base at
    (1, 2, 90 degrees) in base/odom."""
    from scipy.spatial.transform import Rotation
    module = load("kitchen")
    sent, results = [], {}
    joints = np.array([0., -1., 0., -2.2, 0., 1.5, .7])
    state = SimpleNamespace(tcp=transform([.4, 0., .5], Rotation.from_euler("y", 180, degrees=True)), reach=.8,
                            grasped=True, sent=sent, results=results)
    tool = transform([0., 0., .1])
    frames = {("arm/base", "gripper/tcp"): lambda: state.tcp, ("arm/flange", "gripper/tcp"): lambda: tool,
              ("arm/base", "base/base"): lambda: transform([-.2, 0., -.6]),
              ("base/base", "base/base"): lambda: transform([0., 0., 0.]),
              ("base/base", "arm/base"): lambda: transform([.2, 0., .6]),
              ("base/base", "gripper/tcp"): lambda: transform([.2, 0., .6]) * state.tcp,
              ("arm/base", "arm/base"): lambda: transform([0., 0., 0.])}

    async def lookup_transform(target, source, stamp=None, timeout_s=5):
        return frames[(target.replace(":", "/"), source.replace(":", "/"))]()

    class Arm:
        names = [f"robot0_joint{i}" for i in range(1, 8)]

        def fk(self, positions, link=None):
            # A stand-in arm: its flange where the TCP is, less the tool, shifted by its first joint.
            return transform([float(positions[0]), 0., 0.]) * state.tcp * tool.inv()

        def ik(self, target, seed, link=None, **options):
            if np.linalg.norm(module.pose(target).translation) > state.reach:
                error = module.lib.kinematics.IKError("out of reach")
                error.details = {"reason": "out_of_reach"}
                raise error
            return np.asarray(seed, float)

    class Topic:
        def __init__(self, message):
            self.message = message

        async def next(self):
            return self.message() if callable(self.message) else self.message
    odometry = SimpleNamespace(pose=SimpleNamespace(pose=SimpleNamespace(
        position=SimpleNamespace(x=1., y=2.), orientation=SimpleNamespace(z=math.sin(math.pi / 4), w=math.cos(math.pi / 4)))))
    topics = {"arm": {"joint_state": SimpleNamespace(position=joints, effort=[8., 40., 0., -80., 0., 6., 0.])},
              "torso": {"joint_state": SimpleNamespace(position=[.1])},
              "gripper": {"grasped": lambda: SimpleNamespace(data=state.grasped)}, "base": {"odometry": odometry}}

    def device(name):
        return SimpleNamespace(profile={"home": dict(zip(Arm.names, joints + [.5, 0, 0, 0, 0, 0, 0]))},
                               topic=lambda topic: Topic(topics[name][topic]),
                               action=lambda action: Goal(sent, f"{name}/{action}", results))

    class IKError(ValueError):
        pass

    async def now():
        return SimpleNamespace(time_s=3., used_s=3., max_s=37.5)
    monkeypatch.setattr(module, "device", device)
    monkeypatch.setattr(module, "world", SimpleNamespace(now=now))
    monkeypatch.setattr(module, "lib", SimpleNamespace(
        frames=SimpleNamespace(lookup_transform=lookup_transform), perception=perception[0],
        kinematics=SimpleNamespace(joint_model=lambda name: Arm(), IKError=IKError)))
    return module, state


def test_the_hand_points_as_its_angles_say(kitchen):
    from scipy.spatial.transform import Rotation
    module, _ = kitchen
    down = Rotation.from_quat(module.hand_rotation(90, 0)).as_matrix()
    assert down[:, 2] == pytest.approx([0, 0, -1], abs=1e-9)  # the TCP's +z, its approach, straight down
    assert down[:, 0] == pytest.approx([0, 1, 0], abs=1e-9)  # the fingers close along y at yaw 0
    level = Rotation.from_quat(module.hand_rotation(0, 90)).as_matrix()
    assert level[:, 2] == pytest.approx([0, 1, 0], abs=1e-9) and level[:, 0] == pytest.approx([-1, 0, 0], abs=1e-9)
    rolled = Rotation.from_quat(module.hand_rotation(0, 0, 90)).as_matrix()
    assert rolled[:, 2] == pytest.approx([1, 0, 0], abs=1e-9) and rolled[:, 0] == pytest.approx([0, 0, 1], abs=1e-9)


def test_a_move_checks_its_reach_and_returns_its_goals_result(kitchen):
    module, state = kitchen
    goal = [.5, 0., .5, 0., 1., 0., 0.]
    assert asyncio.run(module.move(goal, speed_m_s=.05)) == {"stop_reason": "reached", "steps": 4}
    assert state.sent == [("arm/move", {"pose": goal, "speed_m_s": .05})]
    # A pose out of reach is not tried: no goal is sent.
    far = [.9, 0., .5, 0., 1., 0., 0.]
    refused = asyncio.run(module.move(far))
    assert refused == {"stop_reason": "unreachable", "reason": "out_of_reach", "at": refused["at"], "steps": 0}
    assert 0 < refused["at"] < 1  # the share of the straight line there at which the arm's reach ends
    assert len(state.sent) == 1
    # A goal the arm aborts is a result, not an error.
    state.results["arm/move"] = {"stop_reason": "blocked", "steps": 9, "position_error_m": .04}
    blocked = asyncio.run(module.move(far, check=False))
    assert blocked["stop_reason"] == "blocked" and blocked["position_error_m"] == .04 and "aborted" in blocked["message"]
    # Along the base's axes: forward in base:base is +x of this arm/base.
    del state.results["arm/move"]
    state.reach = 2.
    asyncio.run(module.move_by([0., 0., .1], frame="base:base"))
    assert state.sent[-1][1]["pose"] == pytest.approx([.4, 0., .6, 0., 1., 0., 0.], abs=1e-9)
    assert asyncio.run(module.in_arm([.6, 0., .9, 0., 0., 0., 1.])) == pytest.approx([.4, 0., .3, 0., 0., 0., 1.])


def test_an_arc_is_sent_as_poses_round_its_axis(kitchen):
    module, state = kitchen
    asyncio.run(module.arc([.4, .3, .5], math.radians(90)))
    name, goal = state.sent[-1]
    poses = np.array(goal["poses"])
    assert name == "arm/move" and len(poses) == 30 and "speed_m_s" not in goal
    assert np.allclose(np.linalg.norm(poses[:, :2] - [.4, .3], axis=1), .3) and np.allclose(poses[:, 2], .5)
    assert poses[-1, :3] == pytest.approx([.7, .3, .5], abs=1e-9)  # counter-clockwise seen from above
    with pytest.raises(ValueError, match="angle_rad"):
        asyncio.run(module.arc([0., 0., 0.], 0.))
    asyncio.run(module.push([.4, .3, .5], -.5, axis=[0, 1, 0], press_m=.02))
    assert state.sent[-1] == ("arm/push", {"center": [.4, .3, .5], "axis": [0., 1., 0.], "angle_rad": -.5,
                                           "press_m": .02})
    asyncio.run(module.home())
    assert len(state.sent[-1][1]["poses"]) == 10 and state.sent[-1][1]["poses"][-1][0] == pytest.approx(.9)


def test_a_light_grasp_eases_the_fingers_under_where_they_stopped(kitchen):
    module, state = kitchen
    state.results["gripper/grasp"] = {"stop_reason": "reached", "steps": 9, "width_m": .034, "holding": True}
    state.results["gripper/release"] = {"stop_reason": "reached", "steps": 3, "width_m": .033, "holding": True}
    eased = asyncio.run(module.grasp(light=True))
    assert state.sent == [("gripper/grasp", {}), ("gripper/release", {"opening": pytest.approx(.3)})]
    assert eased["steps"] == 12 and eased["light_gap_m"] == pytest.approx(.024) and eased["holding"]
    # Too thin to ease, or nothing held: the squeeze stays.
    state.results["gripper/grasp"] = {"stop_reason": "reached", "steps": 9, "width_m": .01, "holding": True}
    assert asyncio.run(module.grasp(light=True))["light_gap_m"] is None and len(state.sent) == 3
    state.results["gripper/grasp"] = {"stop_reason": "reached", "steps": 9, "width_m": .002, "holding": False}
    assert "light_gap_m" not in asyncio.run(module.grasp(light=True)) and len(state.sent) == 4
    assert asyncio.run(module.grasped()) is True


def test_the_base_drives_from_where_it_is_and_points_cross_a_drive_in_odom(kitchen):
    module, state = kitchen
    assert asyncio.run(module.base_pose()) == pytest.approx([1., 2., math.pi / 2])
    asyncio.run(module.drive_by(forward=.5, left=.2, turn_rad=.1))  # facing +y: forward is +y, left is -x
    assert state.sent[-1] == ("base/drive", {"pose": pytest.approx([.8, 2.5, math.pi / 2 + .1])})
    asyncio.run(module.drive_to(yaw=0.))
    assert state.sent[-1][1]["pose"] == pytest.approx([1., 2., 0.])
    asyncio.run(module.turn_about([1.5, 2.], -.4))
    assert state.sent[-1] == ("base/drive", {"about": [1.5, 2.], "turn_rad": -.4})
    asyncio.run(module.lift(.25, speed_m_s=.05))
    assert state.sent[-1] == ("torso/move", {"height_m": .25, "speed_m_s": .05})
    kept = asyncio.run(module.to_odom([[.5, 0., .3]]))
    assert kept[0] == pytest.approx([1., 2.5, .3])
    assert asyncio.run(module.from_odom(kept))[0] == pytest.approx([.5, 0., .3])
    assert asyncio.run(module.from_odom(kept, "arm:base"))[0] == pytest.approx([.3, 0., -.3])


def test_the_state_reads_every_device(kitchen):
    module, _ = kitchen
    now = asyncio.run(module.state())
    assert now["tcp"][:3] == pytest.approx([.4, 0., .5]) and now["base"] == pytest.approx([1., 2., math.pi / 2])
    assert now["elbow_bend_rad"] == pytest.approx(module.ELBOW_STRAIGHT + 2.2) and now["lift_m"] == .1
    assert now["torque_share"] == pytest.approx([.1, .5, 0., 1., 0., .5, 0.]) and now["grasped"] is True
    assert (now["used_s"], now["max_s"]) == (3., 37.5)


def test_a_rim_pick_pinches_inside_the_rims_near_edge(kitchen, monkeypatch):
    module, state = kitchen
    points = bowl()

    async def scene(frame="base:base", cameras=(), near=None, radius_m=.45):
        return points
    monkeypatch.setattr(module.lib.perception, "scene", scene)
    state.grasped, state.reach = False, 2.
    plan = asyncio.run(module.rim_pick([.6, .1, .26], dry_run=True))
    toward = np.array([.6, .1]) / np.hypot(.6, .1)
    assert plan["why"] == "" and state.sent == [] and plan["tries"] == 0
    assert plan["pinch"][:2] == pytest.approx(np.array([.6, .1]) - (.08 - .012) * toward, abs=.012)
    assert plan["pinch"][2] == pytest.approx(plan["rim"]["top"] - .015)
    # It opens while it goes above the pinch point, comes down slowly, closes and lifts.
    state.results["gripper/grasp"] = {"stop_reason": "reached", "steps": 9, "width_m": .012, "holding": True}

    def held():
        return SimpleNamespace(data=any(name == "gripper/grasp" for name, _ in state.sent))
    monkeypatch.setattr(module, "grasped", lambda: asyncio.sleep(0, held().data))
    got = asyncio.run(module.rim_pick([.6, .1, .26]))
    assert [name for name, _ in state.sent] == ["gripper/release", "arm/move", "arm/move", "gripper/grasp", "arm/move"]
    assert state.sent[2][1]["speed_m_s"] == module.RIM_DOWN_SPEED and "speed_m_s" not in state.sent[1][1]
    assert got["holding"] and got["tries"] == 1 and got["width_m"] == .012 and got["steps"] == 4 * 4 + 9
    # A dish out of reach is not tried: the hint says how to drive so that it stands 0.6 m ahead.
    state.sent.clear()
    state.reach = .1
    missed = asyncio.run(module.rim_pick([.6, .1, .26]))
    assert not missed["holding"] and missed["why"].startswith("out of reach") and state.sent == []
    assert missed["hint"] == {"forward": pytest.approx(0., abs=.01), "left": pytest.approx(.1, abs=.01)}
    with pytest.raises(ValueError, match="pitch_deg"):
        asyncio.run(module.rim_pick([.6, .1, .26], pitch_deg=80))
