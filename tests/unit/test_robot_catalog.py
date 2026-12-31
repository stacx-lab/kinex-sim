import copy
import json
from pathlib import Path
import re
import shutil
from unittest.mock import patch

import pytest
import yaml

from kinex_sim.catalog.robots import SHIPPED, configuration_directory, list_robots, merge, setup
from kinex_sim.catalog import resolve_many, simulator, tasks


PROJECT = Path(__file__).resolve().parents[2]
ROS_TYPES = {
    "now": "custom_interfaces/srv/Now", "wait": "custom_interfaces/srv/Wait", "stop": "std_srvs/srv/Trigger",
    "joint_state": "sensor_msgs/msg/JointState", "joint_target": "trajectory_msgs/msg/JointTrajectory",
    "pose_state": "sensor_msgs/msg/MultiDOFJointState", "pose_target": "trajectory_msgs/msg/MultiDOFJointTrajectory",
    "target": "std_msgs/msg/Float64", "grasped": "std_msgs/msg/Bool",
    "velocity": "geometry_msgs/msg/Twist", "odometry": "nav_msgs/msg/Odometry",
    "image": "sensor_msgs/msg/Image", "depth": "sensor_msgs/msg/Image", "camera_info": "sensor_msgs/msg/CameraInfo",
    **dict.fromkeys(("geometry", "unproject", "project", "plan"), "custom_interfaces/srv/Json"),
    **dict.fromkeys(("move", "push", "drive", "home", "grasp", "release"), "custom_interfaces/action/Json"),
}

STANDARD = {
    "world": {"now", "wait", "stop"},
    "joint": {"joint_state", "joint_target", "stop"},
    "gripper": {"joint_state", "target", "stop"},
    "locomotion": {"velocity", "odometry", "stop"},
    "rgb": {"image", "camera_info"},
    "rgbd": {"image", "camera_info", "depth"},
}
POSE = {"joint_state", "pose_state", "pose_target", "stop"}
MOVE = {"joint_state", "pose_state", "move", "stop"}
GRIP = {"joint_state", "grasp", "release", "stop"}


def expected_operations(sim, configuration, name, kind):
    """Public controls for the selected device, independent of what its profile actually exports."""
    if sim == "robotwin" and configuration == "goal":
        return STANDARD[kind] | {"joint": MOVE, "gripper": GRIP}.get(kind, set())
    if sim == "handson" and name.endswith("_arm"):
        return POSE
    if sim == "robolab" and configuration == "abs_ik" and name == "arm":
        return POSE
    if sim == "libero":
        if configuration == "osc" and name == "arm":
            return POSE
        if configuration == "visual" and kind != "world":
            return {"joint": MOVE - {"joint_state"}, "gripper": GRIP, "rgb": {"image"}}[kind]
    if sim == "robocasa" and configuration == "handcrafted":
        return {"arm": MOVE, "gripper": GRIP}.get(name, STANDARD[kind])
    if sim == "robocasa" and configuration == "hexashell":
        return {"arm": MOVE | {"push"}, "gripper": GRIP | {"grasped"},
                "base": {"drive", "odometry", "stop"}, "torso": {"joint_state", "move", "stop"}}.get(name, STANDARD[kind])
    if sim == "robodojo":
        if configuration == "hexashell":
            return {"joint": MOVE | {"home", "plan"}, "gripper": GRIP | {"grasped"}}.get(kind, STANDARD[kind])
        if kind == "joint":
            return STANDARD[kind] | {"pose_state"}
    return STANDARD[kind]


CATALOG = tasks(PROJECT)
SIMULATORS = sorted({entry["simulator"] for entry in CATALOG.values()})
PRIVATE_TERMS = re.compile(
    r"simulat|upstream|native|kinex-sim|render|paused|stepped|realtime|evaluat|polic|reset|" + "|".join(SIMULATORS),
    re.IGNORECASE)


def task_of(robot):
    return next(entry["id"] for entry in CATALOG.values() if entry["robot"] == robot)


def configured_robots():
    for robot in list_robots(PROJECT):
        manifest = simulator(robot.split("/")[0], PROJECT)[2]
        yield robot, None
        for name in manifest.get("configurations", {}):
            if name != "basic":  # already exercised by the default export
                yield robot, name


@pytest.mark.parametrize("identifier,configuration", list(configured_robots()))
def test_every_rig_exports_loaded_profiles_on_kinex_sim_endpoints(tmp_path, identifier, configuration):
    task = task_of(identifier)
    with patch.dict("sys.modules", {"rclpy": None, "mujoco": None}), \
            patch("kinex_sim.catalog.robots.changes", lambda *args: {}):
        result = setup(task, tmp_path, project=PROJECT, domain_id=83, configuration=configuration)
    root = tmp_path / ".kinex"
    profiles = {path.parent.name: yaml.safe_load(path.read_text())
                for path in root.glob("devices/*/profile.yaml")}
    assert result["robot"] == identifier and result["task"] == task
    assert result["loaded"] and result["configuration"] == configuration
    sim, robot = identifier.split("/")
    assert yaml.safe_load((root / "workspace.yaml").read_text())["identity"]["id"] == robot
    assert json.loads((root / "kinex.json").read_text())["python"] == {"provider": "ros-jazzy"}
    config = simulator(sim, PROJECT)[2]
    overrides = config["configurations"][configuration]["devices"] if configuration else {}
    assert config["devices"] | overrides | {"world": "world"} == {
        name: profile["type"] for name, profile in profiles.items()}
    # Kinex shows the device description even when it omits the standard world services.
    assert "kinex.OperationError" in profiles["world"]["description"]
    assert "after the episode ends" in profiles["world"]["description"]
    # Besides its profiles, the content its standard devices or its configuration ship, never both.
    source = configuration_directory(PROJECT, identifier, configuration) / "workspace"
    shipped = {name for name in SHIPPED if (source / name).is_dir()}
    assert {path.name for path in root.iterdir()} == {"devices", "kinex.json", "workspace.yaml", *shipped}
    if sim in ("robodojo", "robocasa"):
        has_perception = configuration in ("hexashell", "handcrafted")
        assert (root / "lib/perception.py").is_file() == has_perception
    visual = sim == "libero" and configuration == "visual"
    if visual:
        assert not (root / "programs").exists()
        # Grippers keep their models; arms have none.
        assert {path.parent.name for path in root.rglob("*.urdf")} == {
            name for name, profile in profiles.items() if profile["type"] == "gripper"}
        assert not {"lib", "skills"} & {path.name for path in root.iterdir()}
    if identifier == "robotwin/robotwin-aloha-agilex":  # its goal configuration alone ships a library
        assert sorted(path.name for path in root.glob("lib/*.py")) == (["mover.py"] if configuration == "goal" else [])
    for name, profile in profiles.items():
        assert profile["name"] == name and profile["loaded"] is True  # Kinex activates them when it starts
        assert profile["runtime"]["domain_id"] == 83
        kind = profile["type"]
        operations = expected_operations(sim, configuration, name, kind)
        if "pose_state" in operations and not visual:
            assert len(profile["model"]["tip_links"]) == 1
        if kind == "locomotion":
            assert profile["modes"]["drive"]["accepts"] == ["drive" if "drive" in operations else "velocity"]
        if visual and name != "world":
            # The rig's calibration stays; the arm's model and the cameras' camera_info go.
            assert "translation_m" in profile["frames"]["base"]
            if kind == "joint":
                assert not {"model", "home", "limits"} & profile.keys()
                assert profile["frames"]["flange"] == {"parent": f"{name}:base"}
                assert profile["runtime"]["observation"] == "pose_state"
            if kind == "gripper":
                assert {"model", "grip"} <= profile.keys() and "translation_m" in profile["frames"]["tcp"]
            if kind == "rgb":
                assert profile["color"]["projection"]["model"] == "pinhole"
        if not visual and kind in ("rgb", "rgbd") and profile["color"]["distortion"]["model"] != "none":
            assert profile["color"]["distortion"]["model"] == "opencv_brown_conrady" and profile["color"]["fov"]
            operations = operations | {"geometry", "unproject", "project"}
        expected = {op: (f"/{name}/{op}", ROS_TYPES[op]) for op in operations}
        assert {op: (spec["endpoint"], spec["type"]) for op, spec in profile["operations"].items()} == expected
        # Device descriptions reach the agent, which must not see simulator or evaluator details.
        for text in [profile["description"], *(op["description"] for op in profile["operations"].values())]:
            assert text and not PRIVATE_TERMS.search(text), (name, text)
        assert all("parent" in frame for frame in profile["frames"].values())
        # Every operation is an endpoint of kinex-sim's world node, so no device declares a node of its own.
        assert profile["runtime"]["nodes"] == []
        assert ("model" in profile) == (kind == "gripper" or (not visual and kind == "joint"))
        # An RGB camera states its layout; an RGB-D camera, which has none, states its depth stream.
        assert ("layout" in profile, "depth" in profile) == (kind == "rgb", kind == "rgbd")
        if "model" in profile:
            assert profile["model"]["format"] == "urdf"
            assert "joint_state" in profile["operations"]
            assert (root / "devices" / name / profile["model"]["path"]).is_file()
    assert not any(root.rglob("*.pyc")) and not any(path.is_symlink() for path in root.rglob("*"))


def test_setup_rejects_an_invalid_domain_or_an_occupied_workspace(tmp_path):
    with pytest.raises(ValueError, match="domain ID"):
        setup("libero", tmp_path, domain_id=-1)
    setup("libero", tmp_path)
    with pytest.raises(ValueError, match="already contains"):
        setup("libero", tmp_path)


def test_native_gripper_commands_drive_their_fingers_through_mimics():
    """Native gripper commands (normalized 0..1 openings, RoboCasa's integrated -1..1) live
    on a virtual joint spanning open to closed; the URDF fingers mimic it."""
    import xml.etree.ElementTree as ET
    for path in (PROJECT / "simulators").glob("*/rigs/*/devices/*/profile.yaml"):
        profile = yaml.safe_load(path.read_text())
        grip = profile.get("grip")
        if profile["type"] != "gripper" or (grip["open"], grip["closed"]) not in ((1., 0.), (-1., 1.)):
            continue
        robot = ET.parse(path.parent / profile["model"]["path"]).getroot()
        joints = {joint.get("name"): joint for joint in robot.iter("joint")}
        drive = joints[grip["joint"]]
        limit = drive.find("limit")
        assert drive.find("mimic") is None
        assert (float(limit.get("lower")), float(limit.get("upper"))) == (
            min(grip["open"], grip["closed"]), max(grip["open"], grip["closed"]))
        followers = [j for j in joints.values()
                     if j.find("mimic") is not None and j.find("mimic").get("joint") == grip["joint"]]
        assert len(followers) == 2 and all(j.get("type") == "prismatic" for j in followers)


def test_every_catalog_id_resolves_to_its_own_task_and_rig():
    robots = set(list_robots(PROJECT))
    for name in SIMULATORS:
        entries = [task for task in CATALOG.values() if task["simulator"] == name]
        ids = [task["id"] for task in entries]
        assert resolve_many(name, ids, PROJECT)[2] == entries
        for task in entries:
            assert task["robot"] in robots and task["robot"].startswith(name + "/"), task["id"]


def test_cli_filters_tasks_by_rig(capsys):
    from kinex_sim.cli.main import main
    assert main(["tasks", "list", "--simulator", "libero", "--robot",
                 "libero/libero-panda-floor", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["tasks"] == 10
    assert set(result["robots"].values()) == {"libero/libero-panda-floor"}
    assert main(["tasks", "list", "--robot", "libero/missing"]) == 1


def test_setup_takes_the_launch_seed_and_names_its_task(tmp_path, monkeypatch):
    import kinex_sim.catalog.robots as robots
    from kinex_sim.catalog import resolve
    task = resolve("robotwin", PROJECT)[2]
    result = setup(task["id"], tmp_path / "default", project=PROJECT)
    assert (result["task"], result["seed"], result["robot"]) == (task["id"], 0, task["robot"])
    assert setup(task["id"], tmp_path / "chosen", seed=3, project=PROJECT)["seed"] == 3
    # A catalog entry's seed is the default that launch and setup take.
    monkeypatch.setattr(robots, "resolve", lambda *args: (lambda r: (*r[:2], dict(r[2], seed=5)))(resolve(*args)))
    assert setup(task["id"], tmp_path / "catalog", project=PROJECT)["seed"] == 5
    with pytest.raises(ValueError, match="Unknown task"):
        setup("robotwin/no-such-task", tmp_path / "unknown", project=PROJECT)


def test_setup_applies_episode_changes_after_configuration_without_leaking_between_seeds(tmp_path):
    """Exercise both overlays together even on a checkout without native simulator assets."""
    from kinex_sim.catalog.robots import catalog_profiles

    rig = "robodojo/robodojo-arx-x5"
    original = catalog_profiles(PROJECT, rig, "depth")["head_camera"]

    def changes(root, config, task, seed, profiles):
        assert task["native_task"] == "pack_objects_into_box"
        assert profiles["head_camera"] == original
        assert profiles["head_camera"]["type"] == "rgbd"
        return {"head_camera": {"description": f"seed {seed}", "operations": {"depth": None}}}

    with patch("kinex_sim.catalog.robots.changes", changes):
        for seed in (0, 25):
            path = tmp_path / str(seed)
            setup("robodojo", path, configuration="depth", seed=seed, project=PROJECT)
            camera = yaml.safe_load((path / ".kinex/devices/head_camera/profile.yaml").read_text())
            assert camera["description"] == f"seed {seed}"
            assert "depth" not in camera["operations"] and "image" in camera["operations"]
    assert catalog_profiles(PROJECT, rig, "depth")["head_camera"] == original


def test_rig_builders_write_configurations_as_patches_that_merge_back(monkeypatch):
    """A configuration's profiles.yaml holds patches of the rig's profiles, here an RGB camera made RGB-D."""
    monkeypatch.syspath_prepend(str(PROJECT / "tools/robots"))
    import rigs
    intrinsics, base = (640, 480, 288.1, 288.1, 319.5, 239.5), rigs.frame("world:base", (0, 0, 1), (0, 0, 0, 1))
    rgb = rigs.camera("camera", "An RGB camera.", intrinsics, base)
    rgbd = rigs.camera("camera", "An RGB-D camera.", intrinsics, base, (0.0001, 10.))
    change = rigs.patch(rgb, rgbd)
    # The layout goes; the new depth stream arrives whole, its null fps included; the calibration stays put.
    assert change["layout"] is None and change["depth"]["fps"] is None and "color" not in change
    assert rgbd["depth"]["valid_range_m"] == {"min": 0.001, "max": 10.0}  # the millimetre encoding's floor
    merged = copy.deepcopy(rgb)
    merge(merged, change)
    assert merged == rgbd
    with pytest.raises(ValueError, match="cannot set fps to null"):
        rigs.patch({"fps": 30}, {"fps": None})


def test_setup_ships_the_content_of_the_standard_devices_or_of_the_configuration(tmp_path):
    """Kinex workspace content a rig ships, and a configuration's files over it; never over a workspace's own."""
    project = tmp_path / "project"
    (project / "src/kinex_sim").mkdir(parents=True)  # what project_root takes for a checkout
    (project / "pixi.toml").touch()
    simulator = project / "simulators/toy"
    simulator.mkdir(parents=True)
    (simulator / "simulator.toml").write_text(
        'name = "toy"\nros_package = "toy_adapter"\ndefault_task = "reach"\ntask_catalog = "tasks.toml"\n[devices]\n'
        '[configurations.retry]\ndescription = "Ships a retrying grasp"\ndevices = {}\n')
    (simulator / "tasks.toml").write_text('[[tasks]]\nid = "toy/reach"\nrobot = "toy/rig"\nnative_task = "reach"\n')
    source, rig = PROJECT / "simulators/robodojo/rigs/robodojo-arx-x5", simulator / "rigs/rig"
    (rig / "devices/world").mkdir(parents=True)
    shutil.copy(source / "workspace.yaml", rig)
    shutil.copy(source / "devices/world/profile.yaml", rig / "devices/world")
    configs = simulator / "toy_adapter/configurations"
    standard = configs / "basic/workspace"
    overlay = configs / "retry/workspace"
    files = {standard / "lib/grasp.py": "base", standard / "lib/reach.py": "reach",
             standard / "skills/reach/SKILL.md": "", overlay / "lib/grasp.py": "retrying",
             overlay / "programs/retry.py": "retry"}
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (standard / "programs").mkdir()
    (standard / "programs/reach.py").symlink_to("../lib/reach.py")

    def shipped(directory, **options):
        setup("toy/reach", directory, project=project, **options)
        root = directory / ".kinex"
        assert not any(path.is_symlink() for path in root.rglob("*")) and not (root / "configurations").exists()
        return {str(path.relative_to(root)): path.read_text()
                for name in SHIPPED for path in (root / name).rglob("*") if path.is_file()}

    assert shipped(tmp_path / "plain") == {
        "lib/grasp.py": "base", "lib/reach.py": "reach", "programs/reach.py": "reach", "skills/reach/SKILL.md": ""}
    assert shipped(tmp_path / "retry", configuration="retry") == {
        "lib/grasp.py": "retrying", "programs/retry.py": "retry"}
    (tmp_path / "own/.kinex/programs").mkdir(parents=True)
    with pytest.raises(ValueError, match="already contains programs"):
        setup("toy/reach", tmp_path / "own", project=project)
    with pytest.raises(ValueError, match="toy has no configuration 'depth'"):
        setup("toy/reach", tmp_path / "other", project=project, configuration="depth")


@pytest.mark.parametrize("invalid", ["{", "[]"])
def test_setup_with_bad_config_leaves_the_workspace_retryable(tmp_path, invalid):
    target = tmp_path / ".kinex"
    target.mkdir()
    config = target / "kinex.json"
    config.write_text(invalid)
    with pytest.raises(ValueError):
        setup("libero/libero-spatial-01", tmp_path)
    assert list(target.iterdir()) == [config] and config.read_text() == invalid
    config.write_text('{"custom": 1}')
    setup("libero/libero-spatial-01", tmp_path)
    assert json.loads(config.read_text()) == {"custom": 1, "python": {"provider": "ros-jazzy"}}


@pytest.mark.parametrize("method, destination", [("rename", "devices"), ("replace", "kinex.json")])
def test_setup_rolls_back_only_its_own_exports(tmp_path, monkeypatch, method, destination):
    target = tmp_path / ".kinex"
    target.mkdir()
    config = target / "kinex.json"
    config.write_text('{"custom": 2}')
    own = target / "python"
    own.mkdir()
    move = getattr(Path, method)

    def fail_during_export(path, dest):
        if dest == target / destination:
            assert (target / "workspace.yaml").is_file()
            raise OSError("no space")
        return move(path, dest)

    with monkeypatch.context() as m:
        m.setattr(Path, method, fail_during_export)
        with pytest.raises(OSError, match="no space"):
            setup("libero/libero-spatial-01", tmp_path)
    assert set(target.iterdir()) == {config, own} and config.read_text() == '{"custom": 2}'
    setup("libero/libero-spatial-01", tmp_path)
    assert (target / "devices").is_dir() and own.is_dir()
