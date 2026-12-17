"""RoboDojo's hexashell configuration's shipped libraries, kinex.lib.arms and kinex.lib.perception, with the devices,
frames and camera geometry stood in: the goals and plans a motion sends, and measuring without depth."""
import asyncio
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.kinex.geometry import available

pytestmark = pytest.mark.skipif(not available(), reason="needs Kinex Python; set KINEX_PYTHON")
LIB = Path(__file__).resolve().parents[3] / "simulators/robodojo/robodojo_adapter/configurations/hexashell/workspace/lib"


def load(name):
    spec = importlib.util.spec_from_file_location(name, LIB / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def transform(translation, rotation=None):
    from scipy.spatial.transform import RigidTransform, Rotation
    return RigidTransform.from_components(translation, rotation or Rotation.identity())


@pytest.fixture
def arms(monkeypatch):
    """The library with each arm's base 0.3 m to its side of the world's origin and turned a quarter turn, as
    the station's are, and devices that record what they are sent."""
    from scipy.spatial.transform import Rotation
    module = load("arms")
    quarter = Rotation.from_euler("z", 90, degrees=True)
    bases = {"left": transform([-.3, -.45, .765], quarter), "right": transform([.3, -.45, .765], quarter)}
    state = SimpleNamespace(sent=[], asked=[], results={}, plans={}, tcp={
        "left": transform([-.3, -.2, .92], Rotation.from_quat(module.hand_rotation(0, 0))),
        "right": transform([.3, -.2, .92], Rotation.from_quat(module.hand_rotation(0, 0)))})

    async def lookup_transform(target, source, stamp=None, timeout_s=5):
        target, source = target.replace(":", "/"), source.replace(":", "/")
        side = (target if target.endswith("_arm/base") else source).partition("_")[0]
        if source.endswith("gripper/tcp"):
            world = state.tcp[source.partition("_")[0]]
            return world if target == "world/base" else bases[side].inv() * world
        if target.endswith("_arm/base") and source == "world/base":
            return bases[side].inv()
        if target == source:
            return transform([0., 0., 0.])
        raise KeyError((target, source))

    class Goal:
        def __init__(self, name):
            self.name = name

        def __call__(self, **fields):
            state.sent.append((self.name, fields))
            return self.result()

        async def result(self):
            from kinex import RPCError
            result = state.results.get(self.name, {"stop_reason": "reached", "steps": 5})
            if result["stop_reason"] != "reached":
                raise RPCError(f"{self.name} was aborted", code="goal_aborted", details={"result": result})
            return result

    def service(name):
        async def call(**fields):
            state.asked.append((name, fields))
            reply = dict(state.plans.get(name, {"reachable": True, "reason": "", "path": "line", "steps": 9}))
            if "other" in fields:
                reply.setdefault("other", {"reachable": True, "reason": "", "path": "line", "steps": 14})
                reply.setdefault("clash", "")
            return reply
        return call

    class Topic:
        def __init__(self, message):
            self.message = message

        async def next(self):
            return self.message

    def device(name):
        topics = {"grasped": SimpleNamespace(data=name.startswith("left")),
                  "joint_state": SimpleNamespace(position=[.4] if "gripper" in name else [0.] * 6)}
        return SimpleNamespace(action=lambda action: Goal(f"{name}/{action}"),
                               service=lambda operation: service(f"{name}/{operation}"),
                               topic=lambda topic: Topic(topics[topic]))

    async def now():
        return SimpleNamespace(time_s=2., used_s=2., max_s=75.)
    monkeypatch.setattr(module, "device", device)
    monkeypatch.setattr(module, "world", SimpleNamespace(now=now))
    monkeypatch.setattr(module, "lib", SimpleNamespace(frames=SimpleNamespace(lookup_transform=lookup_transform)))
    return module, state


def test_the_hand_points_as_its_angles_say(arms):
    from scipy.spatial.transform import Rotation
    module, _ = arms
    down = Rotation.from_quat(module.hand_rotation(90, 0)).as_matrix()
    assert down[:, 0] == pytest.approx([0, 0, -1], abs=1e-9) and down[:, 1] == pytest.approx([-1, 0, 0], abs=1e-9)
    assert Rotation.from_quat(module.hand_rotation(0, 0)).as_matrix()[:, 0] == pytest.approx([0, 1, 0], abs=1e-9)
    assert Rotation.from_quat(module.hand_rotation(0, 90)).as_matrix()[:, 0] == pytest.approx([-1, 0, 0], abs=1e-9)
    for angles in ((30., 40., -20.), (0., -120., 90.), (75., 10., 0.)):
        assert module.hand_angles(module.hand_rotation(*angles)) == pytest.approx(angles, abs=1e-6)
    assert module.hand_angles(module.hand_rotation(90, 35, 0)) == pytest.approx([90., 35., 0.], abs=1e-5)
    with pytest.raises(ValueError, match="left"):
        asyncio.run(module.tcp("middle"))


def test_a_move_is_sent_in_its_arms_base_and_returns_its_goals_result(arms):
    module, state = arms
    target = [-.2, -.2, .85, *module.hand_rotation(90, 0)]
    assert asyncio.run(module.move("left", target, path="line", gentle=True)) == {"stop_reason": "reached", "steps": 5}
    name, goal = state.sent[-1]
    assert name == "left_arm/move" and set(goal) == {"pose", "path", "gentle"} and goal["gentle"] is True
    # The left base stands at (-0.3, -0.45, 0.765), turned a quarter turn: world +y is its +x.
    assert goal["pose"][:3] == pytest.approx([.25, -.1, .085], abs=1e-9)
    assert asyncio.run(module.in_arm("left", goal["pose"], "left_arm:base")) == pytest.approx(goal["pose"])
    # A goal the arm aborts is a result, not an error.
    state.results["left_arm/move"] = {"stop_reason": "unreachable", "reason": "out of the left arm's reach",
                                      "nearby": [{"change": "pitch", "pose": [0] * 7}]}
    refused = asyncio.run(module.move("left", target))
    assert refused["stop_reason"] == "unreachable" and refused["nearby"][0]["change"] == "pitch"
    del state.results["left_arm/move"]
    asyncio.run(module.move_by("left", [0., 0., .08]))
    assert state.sent[-1][1]["pose"][:3] == pytest.approx([.25, 0., .235], abs=1e-9)  # up from where the hand is
    with pytest.raises(ValueError, match="options"):
        asyncio.run(module.move("left", target, speed=1))
    plan = asyncio.run(module.plan("right", [.2, -.2, .85, *module.hand_rotation(90, 0)], symmetric=True))
    assert plan["reachable"] and state.asked[-1][0] == "right_arm/plan" and state.asked[-1][1]["symmetric"] is True


def test_both_arms_are_planned_together_before_either_moves(arms):
    module, state = arms
    left, right = [-.2, -.2, .85, *module.hand_rotation(90, 0)], [.2, -.2, .85, *module.hand_rotation(90, 0)]
    got = asyncio.run(module.both(left=left, right=right, together=True))
    assert set(got) == {"left", "right"} and got["left"]["stop_reason"] == "reached"
    asked, request = state.asked[-1]
    assert asked == "left_arm/plan" and request["other"]["pose"][:3] == pytest.approx([.25, .1, .085], abs=1e-9)
    # Together, both take the steps of the longer plan (14, less the two a plan counts to settle).
    assert [(name, goal["steps"], goal["together"]) for name, goal in state.sent] == [
        ("left_arm/move", 12, True), ("right_arm/move", 12, True)]
    state.sent.clear()
    asyncio.run(module.both(left=left, right=right))
    assert all("steps" not in goal and "together" not in goal for _, goal in state.sent) and len(state.sent) == 2
    # When the arms would meet, or one cannot get there, nothing moves.
    state.sent.clear()
    state.plans["left_arm/plan"] = {"reachable": True, "reason": "", "steps": 9, "clash": "the arms would come within 4 cm"}
    refused = asyncio.run(module.both(left=left, right=right))
    assert refused["stop_reason"] == "unreachable" and refused["clash"].startswith("the arms") and state.sent == []
    state.plans["left_arm/plan"] = {"reachable": False, "reason": "out of reach", "nearby": []}
    assert asyncio.run(module.both(left=left, right=right))["left"]["reason"] == "out of reach" and state.sent == []
    assert set(asyncio.run(module.both(right=right))) == {"right"} and state.sent[-1][0] == "right_arm/move"
    with pytest.raises(ValueError, match="at least one arm"):
        asyncio.run(module.both())


def test_the_grippers_home_and_state(arms):
    module, state = arms
    asyncio.run(module.grasp("left"))
    asyncio.run(module.release("right", .5))
    assert state.sent[-2:] == [("left_gripper/grasp", {}), ("right_gripper/release", {"opening": .5})]
    assert asyncio.run(module.grasped("left")) is True and asyncio.run(module.grasped("right")) is False
    assert set(asyncio.run(module.home())) == {"left", "right"}
    assert [name for name, _ in state.sent[-2:]] == ["left_arm/home", "right_arm/home"]
    assert list(asyncio.run(module.home("right"))) == ["right"]
    now = asyncio.run(module.state())
    assert now["left"]["tcp"][:3] == pytest.approx([-.3, -.2, .92]) and now["left"]["angles"] == pytest.approx([0, 0, 0], abs=1e-6)
    assert now["left"]["opening"] == .4 and now["left"]["grasped"] and (now["used_s"], now["max_s"]) == (2., 75.)


class Pinhole:
    streams = {"color": {"width": 640, "height": 480}}

    async def unproject(self, pixels):
        u, v = np.asarray(pixels, float).T
        return np.c_[(u - 320) / 300, (v - 240) / 300, np.ones_like(u)]

    async def project(self, points):
        x, y, z = np.asarray(points, float).T
        return np.c_[300 * x / z + 320, 300 * y / z + 240]


@pytest.fixture
def perception(monkeypatch):
    """The library with a camera looking straight down from 1.3 m over the world's origin."""
    import kinex.lib.frames
    import kinex.lib.images
    from scipy.spatial.transform import Rotation
    module = load("perception")
    down = transform([0., 0., 1.3], Rotation.from_euler("x", 180, degrees=True))

    async def lookup_transform(target, source, stamp=None, timeout_s=5):
        return down

    async def camera_geometry(camera):
        return Pinhole()

    async def now():
        return SimpleNamespace(time_s=0.)
    monkeypatch.setattr(kinex.lib.frames, "lookup_transform", lookup_transform)
    monkeypatch.setattr(kinex.lib.images, "camera_geometry", camera_geometry)
    monkeypatch.setattr(module, "world", SimpleNamespace(now=now))
    return module


def test_a_pixel_and_a_known_height_give_a_point_without_depth(perception):
    point = [.1, -.2, .765]
    pixel = asyncio.run(perception.project([point], "head_camera"))[0]
    assert pixel == pytest.approx([320 + 300 * .1 / .535, 240 + 300 * .2 / .535])
    found = asyncio.run(perception.at_height("head_camera", pixel, .765))
    assert found["valid"] and found["point"] == pytest.approx(point, abs=1e-9)
    assert found["range_m"] == pytest.approx(math.sqrt(.1 ** 2 + .2 ** 2 + .535 ** 2))
    assert found["m_per_px"] == pytest.approx(.535 / 300, rel=1e-6)
    # A plane above the camera is never met ahead of it; a point outside the image has no pixel.
    assert asyncio.run(perception.at_height("head_camera", pixel, 2.))["reasons"] == ["parallel_or_behind"]
    assert np.isnan(asyncio.run(perception.project([[5., 0., .765], [0., 0., 2.]], "head_camera"))).all()


def test_pictures_are_marked_with_full_image_pixels(perception):
    from PIL import Image
    pixels = np.zeros((48, 64, 3), np.uint8)
    file = perception.annotate(pixels, grid=16, marks=[[40, 20, "target"]], crop=[24, 8, 55, 39], zoom=3)
    picture = np.asarray(Image.open(file))
    assert picture.shape == (96, 96, 3) and picture[37, 49].tolist() == [255, 0, 0]
    assert np.asarray(Image.open(perception.tile([file, pixels]))).shape == (96, 96 + 4 + 64, 3)
