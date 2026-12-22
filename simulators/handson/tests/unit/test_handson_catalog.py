import ast
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from kinex_sim.catalog import resolve, simulator, tasks
from kinex_sim.catalog.robots import catalog_profiles, changes, setup

ROOT = Path(__file__).resolve().parents[4]
HANDSON = ROOT / ".runtime/handson/handson/handson/evaluation/camera_contracts.py"


def test_catalog_holds_core_50_and_transfer_16_on_one_rig():
    entries = list(tasks(name="handson").values())
    prefixes = [re.match(r"t\d\d|eval_(comb|gen|flex)\d\d", t["native_task"]).group() for t in entries]
    assert prefixes == [f"t{i:02d}" for i in range(1, 51)] + [
        f"eval_{group}{i:02d}" for group, count in (("comb", 6), ("flex", 3), ("gen", 7))
        for i in range(1, count + 1)]
    for task in entries:
        assert task["robot"] == "handson/handson-rokae-wuji"
        assert task["id"] == "handson/" + task["native_task"].replace("_", "-")
    assert resolve("handson")[2]["native_task"] == "t24_place_ball_in_bowl"


def test_each_finger_ends_at_upstreams_fingertip_centre():
    """The rig's <side>_finger<n>_tip links are the fingertip centres upstream's task checks use
    (_wuji_fingertip_positions): fixed to the distal link at the offset of every copy of its tables, unturned."""
    source = ROOT / ".runtime/handson/handson/handson/sim/isaaclab"
    if not source.is_dir():
        pytest.skip("needs kinex-sim prepare handson")
    copies = []
    for path in sorted(source.glob("*.py")):
        if "FINGERTIP_LOCAL_OFFSETS" not in path.read_text():
            continue
        table = {}
        for node in ast.parse(path.read_text()).body:
            if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id.endswith("FINGERTIP_LOCAL_OFFSETS")):
                table.update({key.value: (value.elts[0].value, ast.literal_eval(value.elts[1].args[0]))
                              for key, value in zip(node.value.keys, node.value.values)})
        copies.append(table)
    assert len(copies) >= 7 and all(table == copies[0] for table in copies)  # the shared base and frozen bases
    devices = ROOT / "simulators/handson/rigs/handson-rokae-wuji/devices"
    for side in ("right", "left"):
        tips = [f"{side}_finger{n}_tip" for n in range(1, 6)]
        profile = yaml.safe_load((devices / f"{side}_hand/profile.yaml").read_text())
        assert profile["model"]["tip_links"] == tips
        joints = {joint.find("child").get("link"): joint
                  for joint in ET.parse(devices / f"{side}_hand/hand.urdf").getroot().findall("joint")}
        for tip in tips:
            link, offset = copies[0][tip]
            joint = joints[tip]
            assert (joint.get("type"), joint.find("parent").get("link")) == ("fixed", link)
            np.testing.assert_allclose(np.fromstring(joint.find("origin").get("xyz"), sep=" "), offset, atol=1e-12)
            assert joint.find("origin").get("rpy") == "0 0 0"


def test_v14_adds_only_global_libraries_and_skills_to_basic(tmp_path, monkeypatch):
    from handson_adapter.backend import HandsOnSim

    from kinex_sim.catalog import robots

    monkeypatch.setattr(robots, "changes", lambda *args: {})
    exports = {}
    for name in (None, "basic", "v14"):
        directory = tmp_path / str(name)
        result = robots.setup("handson", directory, configuration=name, project=ROOT)
        assert result["configuration"] == name
        assert HandsOnSim(configuration=name).cameras == HandsOnSim().cameras
        root = directory / ".kinex"
        exports[name] = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert exports[None] == exports["basic"]
    extra = {f"lib/{module}.py" for module in ("bimanual", "pathcheck", "sight", "wuji")}
    extra.update(f"skills/{skill}/SKILL.md" for skill in (
        "actuate-controls", "moving-parts", "playbook", "precision-contact",
        "rgb-survey", "shared-loads", "wuji-grasps"))
    assert set(exports["v14"]) - set(exports["basic"]) == extra
    assert {k: v for k, v in exports["v14"].items() if k not in extra} == exports["basic"]


@pytest.mark.skipif(not HANDSON.is_file(), reason="HandsOn is not prepared")
def test_a_handson_workspace_holds_the_cameras_its_task_and_seed_render(tmp_path):
    nominal = catalog_profiles(ROOT, "handson/handson-rokae-wuji")

    def profiles(task, seed):
        directory = tmp_path / f"{task}-{seed}"
        setup(f"handson/{task}", directory, seed=seed, project=ROOT)
        return {name: yaml.safe_load((directory / ".kinex/devices" / name / "profile.yaml").read_text())
                for name in ("head_camera", "left_camera", "right_arm", "left_arm")}
    first, second = profiles("t24-place-ball-in-bowl", 0), profiles("t24-place-ball-in-bowl", 1)
    # Each seed draws its own mounts, a few millimetres from the nominal ones, on the same parents.
    for camera in ("head_camera", "left_camera"):
        assert first[camera]["frames"] != second[camera]["frames"] != nominal[camera]["frames"]
        assert first[camera]["frames"]["base"]["parent"] == nominal[camera]["frames"]["base"]["parent"]
        offset = [a - b for a, b in zip(first[camera]["frames"]["base"]["translation_m"],
                                        nominal[camera]["frames"]["base"]["translation_m"])]
        assert 0 < max(map(abs, offset)) < .005
        assert first[camera]["color"] == nominal[camera]["color"]
    # The head camera renders through its calibrated lens; the wrist cameras are undistorted pinholes.
    assert first["head_camera"]["color"]["distortion"]["model"] == "opencv_brown_conrady"
    assert first["left_camera"]["color"]["distortion"] == {"model": "none"}
    assert first["right_arm"] == second["right_arm"] == {**nominal["right_arm"], "loaded": True}
    # Upstream holds a single-arm task's left arm and hand at home in some tasks; there they take no commands.
    held = profiles("eval-gen01-cover-lunchbox", 0)
    assert list(held["left_arm"]["operations"]) == ["joint_state", "pose_state"]
    assert held["left_arm"]["operations"]["joint_state"] == nominal["left_arm"]["operations"]["joint_state"]
    assert held["right_arm"]["operations"] == nominal["right_arm"]["operations"]
    assert list(first["left_arm"]["operations"]) == ["joint_state", "pose_target", "pose_state", "stop"]
    # t05 renders its wrists through its own profile.
    assert profiles("t05-fill-cup", 0)["left_camera"]["color"]["projection"]["fx"] == pytest.approx(269.564, abs=1e-3)
    assert first["left_camera"]["color"]["projection"]["fx"] == pytest.approx(272.135, abs=1e-3)


@pytest.mark.skipif(not HANDSON.is_file(), reason="HandsOn is not prepared")
def test_every_handson_task_renders_the_lenses_of_the_catalog_rig():
    """A task's cameras may change their pinhole, never whether they have a lens: the lens decides the geometry
    operations of the rig's profile."""
    root, _, config = simulator("handson", ROOT)
    profiles = catalog_profiles(root, "handson/handson-rokae-wuji")
    models = {name: profiles[name]["color"]["distortion"] for name in ("head_camera", "left_camera", "right_camera")}
    for identifier, task in tasks(ROOT, "handson").items():
        by_device = changes(root, config, task, 0, profiles)
        assert {name: by_device[name]["color"]["distortion"] for name in models} == models, identifier
