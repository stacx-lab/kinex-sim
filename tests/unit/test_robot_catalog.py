import copy
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import pytest
import yaml

from kinex_sim.catalog.robots import SHIPPED, configuration_directory, list_robots, merge, setup
from kinex_sim.core.commands import VELOCITY_TIMEOUT_S


PROJECT = Path(__file__).resolve().parents[2]
# The operations kinex-sim serves for each device type.
OPERATIONS = {
    "joint": {"joint_state": "sensor_msgs/msg/JointState",
              "joint_target": "trajectory_msgs/msg/JointTrajectory", "stop": "std_srvs/srv/Trigger"},
    "gripper": {"joint_state": "sensor_msgs/msg/JointState", "target": "std_msgs/msg/Float64",
                "stop": "std_srvs/srv/Trigger"},
    "locomotion": {"velocity": "geometry_msgs/msg/Twist", "odometry": "nav_msgs/msg/Odometry",
                   "stop": "std_srvs/srv/Trigger"},
    "rgb": {"image": "sensor_msgs/msg/Image", "camera_info": "sensor_msgs/msg/CameraInfo"},
    "rgbd": {"image": "sensor_msgs/msg/Image", "depth": "sensor_msgs/msg/Image",
             "camera_info": "sensor_msgs/msg/CameraInfo"},
}
# A joint device commanded by the pose of its one tip link serves pose_target in place of joint_target.
POSE = {"joint_state": "sensor_msgs/msg/JointState", "pose_state": "sensor_msgs/msg/MultiDOFJointState",
        "pose_target": "trajectory_msgs/msg/MultiDOFJointTrajectory", "stop": "std_srvs/srv/Trigger"}
# One that reports its tip's pose serves pose_state besides. Devices commanded by their backend's goals serve
# Json actions in place of target topics: an arm its move, a gripper its grasp and release.
TIP = {**OPERATIONS["joint"], "pose_state": POSE["pose_state"]}
JSON = "custom_interfaces/action/Json"
MOVE = {**POSE, "pose_target": None, "move": JSON}
GRIP = {**OPERATIONS["gripper"], "target": None, "grasp": JSON, "release": JSON}
# RoboCasa's hexashell configuration: every actuator takes its goals and no targets on a topic, the arm besides its
# move a push, the gripper says whether it holds something, the base drives to poses and the lift moves to heights.
HEXASHELL = {"arm": {**MOVE, "push": JSON}, "gripper": {**GRIP, "grasped": "std_msgs/msg/Bool"},
             "base": {**OPERATIONS["locomotion"], "velocity": None, "drive": JSON},
             "torso": {**OPERATIONS["joint"], "joint_target": None, "move": JSON}}
# RoboDojo's hexashell configuration: an arm besides its move a home and the plan of a move, a Json service, and a
# gripper that says whether it holds something.
HEXADOJO = {"arm": {**MOVE, "home": JSON, "plan": "custom_interfaces/srv/Json"},
            "gripper": {**GRIP, "grasped": "std_msgs/msg/Bool"}}
# The world node also serves the geometry of a camera rendered through a lens.
GEOMETRY = {op: "custom_interfaces/srv/Json" for op in ("geometry", "unproject", "project")}
WORLD = {"now": ("/world/now", "custom_interfaces/srv/Now"),
         "wait": ("/world/wait", "custom_interfaces/srv/Wait"),
         "stop": ("/world/stop", "std_srvs/srv/Trigger")}


def manifest(simulator):
    import tomllib
    return tomllib.loads((PROJECT / "simulators" / simulator / "simulator.toml").read_text())


def kinds(simulator, configuration=None):
    """The device kinds a simulator serves in a configuration it declares, or in its standard devices."""
    config = manifest(simulator)
    return config["devices"] | (config["configurations"][configuration]["devices"] if configuration else {})


def configured(robots):
    """Each robot in its standard devices and in every configuration its simulator declares."""
    return [(robot, configuration) for robot in robots
            for configuration in (None, *manifest(robot.split("/")[0]).get("configurations", {}))]


def task_of(robot):
    """The first catalog task on a robot: setup exports a task's workspace."""
    from kinex_sim.catalog import tasks
    return next(task["id"] for task in tasks(PROJECT).values() if task["robot"] == robot)


def export(identifier, directory, **options):
    """A robot's workspace through its first task, without the simulator's task and seed changes."""
    with patch.dict("sys.modules", {"rclpy": None, "mujoco": None}), \
            patch("kinex_sim.catalog.robots.changes", lambda *args: {}):
        result = setup(task_of(identifier), directory, project=PROJECT, **options)
    root = Path(directory) / ".kinex"
    profiles = {path.parent.name: yaml.safe_load(path.read_text())
                for path in root.glob("devices/*/profile.yaml")}
    return result, root, profiles


@pytest.mark.parametrize("identifier", list_robots(PROJECT))
def test_basic_is_the_default_for_every_rig(identifier):
    from kinex_sim.catalog import check_configuration

    config = manifest(identifier.split("/")[0])
    default = configuration_directory(PROJECT, identifier, None)
    assert default.name == "basic"
    for name in ("default", "basic"):
        assert configuration_directory(PROJECT, identifier, name) == default
        resolved = check_configuration(config, name)
        assert resolved == (name if name in config.get("configurations", {}) else None)


@pytest.mark.parametrize("identifier,configuration", configured(list_robots(PROJECT)))
def test_every_rig_exports_loaded_profiles_on_kinex_sim_endpoints(tmp_path, identifier, configuration):
    import json
    result, root, profiles = export(identifier, tmp_path, domain_id=83, configuration=configuration)
    assert result["loaded"] and result["configuration"] == configuration
    assert json.loads((root / "kinex.json").read_text())["python"] == {"provider": "ros-jazzy"}
    assert kinds(identifier.split("/")[0], configuration) | {"world": "world"} == {
        name: profile["type"] for name, profile in profiles.items()}
    # Besides its profiles, the content its standard devices or its configuration ship, never both.
    source = configuration_directory(PROJECT, identifier, configuration) / "workspace"
    shipped = {name for name in SHIPPED if (source / name).is_dir()}
    assert sorted(path.name for path in root.iterdir()) == sorted({"devices", "kinex.json", "workspace.yaml", *shipped})
    if identifier in ("robodojo/robodojo-arx-x5", "robocasa/robocasa-panda-omron"):
        has_perception = configuration == "hexashell" or (identifier.startswith("robocasa/") and configuration == "handcrafted")
        assert (root / "lib/perception.py").is_file() == has_perception
    visual = configuration == "visual"
    if visual:
        assert not (root / "programs").exists()
        # Grippers keep their models; arms have none.
        assert {path.parent.name for path in root.rglob("*.urdf")} == {
            name for name, profile in profiles.items() if profile["type"] == "gripper"}
        assert not {"lib", "skills"} & {path.name for path in root.iterdir()}
    for name, profile in profiles.items():
        assert profile["name"] == name and profile["loaded"] is True  # Kinex activates them when it starts
        assert profile["runtime"]["domain_id"] == 83
        operations = OPERATIONS.get(profile["type"])
        if "pose_state" in profile["operations"]:
            assert profile["type"] == "joint"
            if not visual:
                assert len(profile["model"]["tip_links"]) == 1
            operations = next(kind for key, kind in (("move", MOVE), ("pose_target", POSE), ("pose_state", TIP))
                              if key in profile["operations"])
        if "grasp" in profile["operations"]:
            operations = GRIP
        if (identifier, configuration) == ("robocasa/robocasa-panda-omron", "hexashell"):
            operations = HEXASHELL.get(name, operations)
            if profile["type"] == "locomotion":  # its drive mode accepts its goal, the one operation that moves it
                assert profile["modes"]["drive"]["accepts"] == ["drive"]
        elif profile["type"] == "locomotion":
            assert profile["modes"]["drive"]["accepts"] == ["velocity"]
        if (identifier, configuration) == ("robodojo/robodojo-arx-x5", "hexashell"):
            operations = HEXADOJO.get(name.partition("_")[2], operations)
        if identifier.startswith("robodojo/"):
            assert (not {"move", "grasp"} & set(profile["operations"])) == (
                configuration != "hexashell" or profile["type"] not in ("joint", "gripper"))
        if visual and name != "world":
            # The rig's calibration stays; the arm's model and the cameras' camera_info go.
            assert "translation_m" in profile["frames"]["base"]
            if profile["type"] == "joint":
                assert not {"model", "home", "limits"} & profile.keys()
                assert profile["frames"]["flange"] == {"parent": f"{name}:base"}
                assert profile["runtime"]["observation"] == "pose_state"
                operations = {**MOVE, "joint_state": None}
            if profile["type"] == "gripper":
                assert {"model", "grip"} <= profile.keys() and "translation_m" in profile["frames"]["tcp"]
            if profile["type"] == "rgb":
                assert profile["color"]["projection"]["model"] == "pinhole"
                operations = {"image": OPERATIONS["rgb"]["image"]}
        operations = operations and {op: kind for op, kind in operations.items() if kind}
        lens = not visual and profile["type"] in ("rgb", "rgbd") and profile["color"]["distortion"]["model"] != "none"
        if lens:
            assert profile["color"]["distortion"]["model"] == "opencv_brown_conrady" and profile["color"]["fov"]
            operations = {**operations, **GEOMETRY}
        expected = WORLD if name == "world" else {
            op: (f"/{name}/{op}", kind) for op, kind in operations.items()}
        assert {op: (spec["endpoint"], spec["type"]) for op, spec in profile["operations"].items()} == expected
        assert all(isinstance(op["description"], str) and op["description"]
                   for op in profile["operations"].values())
        # Each description is whole on one line, as a line search finds it.
        lines = (root / "devices" / name / "profile.yaml").read_text().splitlines()
        found = {yaml.safe_load(line.split("description: ", 1)[1]) for line in lines if "description: " in line}
        assert {profile["description"], *(op["description"] for op in profile["operations"].values())} <= found
        assert all("parent" in frame for frame in profile["frames"].values())
        # Every operation is an endpoint of kinex-sim's world node, so no device declares a node of its own.
        assert profile["runtime"]["nodes"] == []
        assert ("model" in profile) == (profile["type"] == "gripper" or (not visual and profile["type"] == "joint"))
        # An RGB camera states its layout; an RGB-D camera, which has none, states its depth stream.
        assert ("layout" in profile, "depth" in profile) == (profile["type"] == "rgb", profile["type"] == "rgbd")
        if "model" in profile:
            assert profile["model"]["format"] == "urdf"
            assert "joint_state" in profile["operations"]
            assert (root / "devices" / name / profile["model"]["path"]).is_file()
    assert not any(root.rglob("*.pyc")) and not any(path.is_symlink() for path in root.rglob("*"))
    assert result["robot"] == identifier and result["task"] == task_of(identifier)
    with pytest.raises(ValueError, match="already contains"), \
            patch("kinex_sim.catalog.robots.changes", lambda *args: {}):
        setup(task_of(identifier), tmp_path, project=PROJECT)
    with pytest.raises(ValueError, match="domain ID"):
        setup(task_of(identifier), tmp_path / "other", project=PROJECT, domain_id=-1)


def test_native_gripper_commands_drive_their_fingers_through_mimics(tmp_path):
    """Native gripper commands (normalized 0..1 openings, RoboCasa's integrated -1..1) live
    on a virtual joint spanning open to closed; the URDF fingers mimic it."""
    import xml.etree.ElementTree as ET
    for identifier in list_robots(PROJECT):
        _, root, profiles = export(identifier, tmp_path / identifier.replace("/", "-"))
        for name, profile in profiles.items():
            grip = profile.get("grip")
            if profile["type"] != "gripper" or (grip["open"], grip["closed"]) not in ((1., 0.), (-1., 1.)):
                continue
            robot = ET.parse(root / "devices" / name / profile["model"]["path"]).getroot()
            joints = {joint.get("name"): joint for joint in robot.iter("joint")}
            drive = joints[grip["joint"]]
            limit = drive.find("limit")
            assert drive.find("mimic") is None
            assert (float(limit.get("lower")), float(limit.get("upper"))) == (
                min(grip["open"], grip["closed"]), max(grip["open"], grip["closed"]))
            followers = [j for j in joints.values()
                         if j.find("mimic") is not None and j.find("mimic").get("joint") == grip["joint"]]
            assert len(followers) == 2 and all(j.get("type") == "prismatic" for j in followers)


@pytest.mark.parametrize("variant,base", [
    ("tabletop", [-.66, 0, .912]), ("kitchen", [-.66, 0, .912]),
    ("living-room", [-.51, 0, .42]), ("study", [-.75, 0, .912]),
    ("floor", [-.6, 0, 0]),
])
def test_rigs_carry_their_calibration_in_profiles(tmp_path, variant, base):
    project = Path(__file__).resolve().parents[2]
    identifier = f"libero/libero-panda-{variant}"
    with patch.dict("sys.modules", {"rclpy": None, "mujoco": None}):
        setup(task_of(identifier), tmp_path, project=project)
    root = tmp_path / ".kinex"
    assert yaml.safe_load((root / "workspace.yaml").read_text())["identity"]["id"] == identifier.split("/")[1]
    arm = yaml.safe_load((root / "devices/arm/profile.yaml").read_text())
    assert arm["frames"]["base"]["translation_m"] == base
    assert arm["frames"]["base"]["parent"] == "world:base"
    camera = yaml.safe_load((root / "devices/camera_agentview/profile.yaml").read_text())
    assert camera["frames"]["base"]["parent"] == "world:base"
    assert (root / "devices/arm/arm.urdf").is_file()


def test_every_task_names_an_exportable_rig_of_its_simulator():
    from kinex_sim.catalog import tasks
    robots = list_robots(PROJECT)
    for task in tasks(PROJECT).values():
        assert task["robot"] in robots and task["robot"].split("/")[0] == task["simulator"], task["id"]


def test_every_libero_task_names_an_exportable_rig():
    from collections import Counter
    from kinex_sim.catalog import tasks
    project = Path(__file__).resolve().parents[2]
    counts = Counter(task["robot"] for task in tasks(project, "libero").values())
    assert counts == {f"libero/libero-panda-{name}": count for name, count in
                      (("tabletop", 20), ("floor", 10), ("kitchen", 50),
                       ("living-room", 32), ("study", 18))}
    assert set(counts) <= set(list_robots(project))


def test_cli_filters_tasks_by_rig(capsys):
    import json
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


HANDSON = PROJECT / ".runtime/handson/handson/handson/evaluation/camera_contracts.py"


@pytest.mark.skipif(not HANDSON.is_file(), reason="HandsOn is not prepared")
def test_a_handson_workspace_holds_the_cameras_its_task_and_seed_render(tmp_path):
    rig = PROJECT / "simulators/handson/rigs/handson-rokae-wuji/devices"
    nominal = {name: yaml.safe_load((rig / name / "profile.yaml").read_text()) for name in
               ("head_camera", "left_camera", "right_arm", "left_arm")}

    def profiles(task, seed):
        directory = tmp_path / f"{task}-{seed}"
        setup(f"handson/{task}", directory, seed=seed, project=PROJECT)
        return {name: yaml.safe_load((directory / ".kinex/devices" / name / "profile.yaml").read_text())
                for name in nominal}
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
    from kinex_sim.catalog import resolve, tasks
    from kinex_sim.catalog.robots import changes
    rig = PROJECT / "simulators/handson/rigs/handson-rokae-wuji/devices"
    models = {name: yaml.safe_load((rig / name / "profile.yaml").read_text())["color"]["distortion"]
              for name in ("head_camera", "left_camera", "right_camera")}
    for identifier in tasks(PROJECT, "handson"):
        root, config, task = resolve(identifier, PROJECT)
        by_device = changes(root, config, task, 0)
        assert {name: by_device[name]["color"]["distortion"] for name in models} == models, identifier


def test_a_workspace_hook_changes_profiles_by_json_merge_patch():
    from kinex_sim.catalog.robots import merge
    profile = {"operations": {"state": {"type": "a"}, "target": {"type": "b"}}, "frames": {"base": {"parent": None}}}
    merge(profile, {"operations": {"target": None, "state": {"type": "c"}}, "description": "held"})
    assert profile == {"operations": {"state": {"type": "c"}}, "frames": {"base": {"parent": None}},
                       "description": "held"}


def test_every_gripper_stop_keeps_its_grip_target_as_the_rig_builders_say():
    """Every catalog gripper documents Kinex's grip contract in the builders' own words: a stop keeps the applied
    target, so a held object stays gripped. Builder output and the catalog cannot drift apart."""
    sys.path.insert(0, str(PROJECT / "tools/robots"))
    try:
        import rigs
    finally:
        sys.path.remove(str(PROJECT / "tools/robots"))
    grippers = [path for path in sorted((PROJECT / "simulators").glob("*/rigs/*/devices/*/profile.yaml"))
                if yaml.safe_load(path.read_text())["type"] == "gripper"]
    assert len(grippers) >= 10
    for path in grippers:
        stop = yaml.safe_load(path.read_text())["operations"]["stop"]
        assert stop["description"] == rigs.GRIP_STOP, path


def test_every_world_serves_the_operations_the_rig_builders_declare():
    """Every catalog world, the hand-maintained LIBERO ones included, declares rigs.world()'s operations: now,
    wait and stop, the ones Kinex's world device guide states."""
    sys.path.insert(0, str(PROJECT / "tools/robots"))
    try:
        import rigs
    finally:
        sys.path.remove(str(PROJECT / "tools/robots"))
    worlds = sorted((PROJECT / "simulators").glob("*/rigs/*/devices/world/profile.yaml"))
    assert len(worlds) >= 10
    for path in worlds:
        operations = yaml.safe_load(path.read_text())["operations"]
        assert operations == rigs.world("")["operations"], path
        assert list(operations) == ["now", "wait", "stop"]


def test_profiles_read_as_any_robots_in_the_rig_builders_words():
    """A profile is what an agent reads: no description says a simulator serves the device, and the operations
    every rig shares are described as the builders' templates word them, the hand-maintained LIBERO ones too."""
    import re
    sys.path.insert(0, str(PROJECT / "tools/robots"))
    try:
        import rigs
    finally:
        sys.path.remove(str(PROJECT / "tools/robots"))
    simulators = "|".join(path.name for path in (PROJECT / "simulators").iterdir() if (path / "simulator.toml").is_file())
    told = re.compile(rf"simulat|upstream|native|kinex-sim|render|paused|stepped|realtime|evaluat|polic|reset|{simulators}",
                      re.IGNORECASE)
    lens, pinhole = (640, 480, 300., 300., 320., 240.), None
    for identifier, configuration in configured(list_robots(PROJECT)):
        from kinex_sim.catalog.robots import catalog_profiles
        for name, profile in catalog_profiles(PROJECT, identifier, configuration).items():
            operations = profile["operations"]
            texts = [profile["description"], *(operation["description"] for operation in operations.values())]
            assert not [text for text in texts if told.search(text)], (identifier, configuration, name)
            kind = profile["type"]
            if kind == "joint":
                tip = (profile["model"]["tip_links"] or [None])[0] if "model" in profile else "flange"
                written = rigs.joint(name, "", [], [], None, tip=tip, tip_pose=True)
            elif kind == "locomotion":
                written = rigs.locomotion(name, "", {}, None, timeout_s=VELOCITY_TIMEOUT_S)
            elif kind in ("rgb", "rgbd"):
                written = rigs.camera(name, "", lens, pinhole, (.1, 10.))
            else:
                continue
            for operation in ("joint_state", "joint_target", "pose_state", "velocity", "odometry", "image", "depth",
                              "camera_info"):
                if operation in operations:
                    text, template = operations[operation]["description"], written["operations"][operation]["description"]
                    if operation == "pose_state" and "joint_state" not in operations:
                        # Without joint_state the arm states its frames: pose_state's, the move target, and the
                        # base axes once, in the arm's description.
                        assert text.startswith("Measured ") and f" in {name}/base" in text
                        assert "joint_state" not in text
                        assert "gripper/tcp" in operations["move"]["description"]
                        assert all(axis in profile["description"] for axis in ("+x", "+y", "+z"))
                        continue
                    if operation == "joint_state" and not text.startswith(template):  # one without velocities
                        written = rigs.joint(name, "", [], [], None, tip=tip, tip_pose=True, velocities=False)
                        template = written["operations"][operation]["description"]
                    # A joint_state that carries effort says so after the template's words.
                    effort = operation == "joint_state" and text.startswith(template + " Effort ")
                    assert text == template or effort, (identifier, configuration, name, operation)


@pytest.mark.parametrize("task", ["robodojo/pack-objects-into-box", "robocasa/pick-place-counter-to-cabinet"])
def test_default_and_basic_select_the_standard_devices_of_robodojo_and_robocasa(tmp_path, task):
    """No configuration, default and basic export one workspace: basic names the standard devices, joint and grip
    targets on topics, and changes and ships nothing; the action configuration replaces those targets."""
    def exported(name, configuration):
        result = setup(task, tmp_path / name, project=PROJECT, configuration=configuration)
        root = tmp_path / name / ".kinex"
        return result["configuration"], {
            path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}

    actions = "hexashell" if task.startswith("robodojo/") else "handcrafted"
    (selected, standard), (named, default), (basic, by_name), (_, goals) = (
        exported(str(configuration), configuration) for configuration in (None, "default", "basic", actions))
    assert (selected, named, basic) == (None, None, "basic") and standard == default == by_name != goals
    assert not [path for path in standard if path.split("/")[0] in SHIPPED] and "lib/perception.py" in goals
    arms = [path for path in standard if path.endswith("arm/profile.yaml")]
    for path in arms:
        operations = [set(yaml.safe_load(files[path])["operations"]) for files in (standard, goals)]
        assert "joint_target" in operations[0] and "move" not in operations[0]
        assert "move" in operations[1] and "joint_target" not in operations[1]
    assert arms


def test_rig_builders_write_configurations_as_patches_that_merge_back():
    """A configuration's profiles.yaml holds patches of the rig's profiles, here an RGB camera made RGB-D."""
    sys.path.insert(0, str(PROJECT / "tools/robots"))
    try:
        import rigs
    finally:
        sys.path.remove(str(PROJECT / "tools/robots"))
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
                for path in root.rglob("*") if path.is_file() and path.parts[-2] != "world"}
    assert shipped(tmp_path / "plain") == {
        "workspace.yaml": (source / "workspace.yaml").read_text(), "kinex.json": '{\n  "python": {\n    '
        '"provider": "ros-jazzy"\n  }\n}\n', "lib/grasp.py": "base", "lib/reach.py": "reach",
        "programs/reach.py": "reach", "skills/reach/SKILL.md": ""}
    # A configuration ships its own content, not the standard devices'.
    retry = shipped(tmp_path / "retry", configuration="retry")
    assert {name: text for name, text in retry.items() if name.split("/")[0] in SHIPPED} == {
        "lib/grasp.py": "retrying", "programs/retry.py": "retry"}
    (tmp_path / "own/.kinex/programs").mkdir(parents=True)
    with pytest.raises(ValueError, match="already contains programs"):
        setup("toy/reach", tmp_path / "own", project=project)
    with pytest.raises(ValueError, match="toy has no configuration 'depth'"):
        setup("toy/reach", tmp_path / "other", project=project, configuration="depth")


@pytest.mark.parametrize("invalid", ["{", "[]"])
def test_setup_with_bad_config_leaves_the_workspace_retryable(tmp_path, invalid):
    import json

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
