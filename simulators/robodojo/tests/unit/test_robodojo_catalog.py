import hashlib
import json

import pytest

from kinex_sim.assets import AssetStore
from kinex_sim.catalog import resolve, simulator, tasks
from robodojo_adapter import assets


def test_catalog_pairs_the_base_tasks_with_the_dual_x5_rig():
    entries = list(tasks(name="robodojo").values())
    random = {t["native_task"]: t for t in entries if t["native_task"].endswith("_random")}
    base = {t["native_task"]: t for t in entries if t not in random.values()}
    assert (len(base), len(random)) == (42, 12)
    for native, variant in random.items():
        paired = base[native.removesuffix("_random")]
        assert (variant["id"], variant["max_steps"]) == (paired["id"] + "-random", paired["max_steps"])
    for task in entries:
        assert (task["robot"], task["env_cfg_type"]) == ("robodojo/robodojo-arx-x5", "arx_x5")
        assert resolve(task["id"])[2] == task
    assert resolve("robodojo")[2]["native_task"] == "pack_objects_into_box"
    assert resolve("play_Xylophone")[2]["id"] == "robodojo/play-xylophone"
    assert resolve("make_toast_random")[2]["id"] == "robodojo/make-toast-random"


@pytest.mark.parametrize("configuration", ["basic", "depth", "hexashell", "v10", "visual"])
def test_device_inputs_match_the_configured_backend(configuration):
    from kinex_sim.catalog.robots import catalog_profiles
    from robodojo_adapter.backend import RoboDojoSim

    sim = RoboDojoSim(configuration=configuration)
    profiles = catalog_profiles(simulator("robodojo")[0], "robodojo/robodojo-arx-x5", configuration)
    inputs = {(device, name): op for device, profile in profiles.items()
              for name, op in profile["operations"].items() if op["direction"] == "input"}
    actions = {key: op["type"] for key, op in inputs.items() if op["transport"] == "action"}
    services = {key for key, op in inputs.items() if op["type"] == "custom_interfaces/srv/Json"}
    topics = {key for key, op in inputs.items() if op["transport"] == "topic"}
    targets = {(f"{side}_{part}", name) for side in ("left", "right")
               for part, name in (("arm", "joint_target"), ("gripper", "target"))
               if getattr(sim.configuration, part).targets}
    assert actions == {(action.device, action.name): action.type for action in sim.actions}
    assert services == set(sim.services)
    assert topics == targets
    assert set(sim.grasped) == {name for name, profile in profiles.items() if "grasped" in profile["operations"]}


def test_manifest_runs_isaac_in_a_native_worker_with_pinned_forks():
    _, _, config = simulator("robodojo")
    assert (config["environment"], config["native_environment"]) == ("robodojo", "robodojo-native")
    assert config["native_backend"] == "robodojo_adapter.backend:RoboDojoSim"
    assert [(n["path"], len(n["source_revision"])) for n in config["nested_sources"]] == [
        ("third_party/IsaacLab", 40), ("third_party/curobo", 40)]


def entry(name, data, lfs):
    value = {"rfilename": name, "size": len(data)}
    if lfs:
        value["lfs"] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    else:
        value["blobId"] = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    return value


def test_files_verify_by_lfs_sha256_or_git_blob_and_seeds_must_match_exactly(tmp_path):
    files = {"Assets/Robots/x5/robot_config.yml": (b"urdf_path: x\n", False),
             "Assets/Object/mesh.usd": (b"\x00usd", True)}
    entries = [entry(name, data, lfs) for name, (data, lfs) in files.items()]
    seed = tmp_path / "seed"
    for name, (data, _) in files.items():
        path = seed / assets.relative(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    assert all(assets.verified(seed / assets.relative(e["rfilename"]), e) for e in entries)
    (seed / "Object/mesh.usd").write_bytes(b"\x01usd")
    store = AssetStore(tmp_path / "store")
    with pytest.raises(ValueError, match="differs from its pin"):
        store.adopt("robodojo", "assets", "rev", seed, verify=assets.verify_tree(entries))
    (seed / "Object/mesh.usd").write_bytes(b"\x00usd")
    (seed / "stray.txt").write_text("unpinned")
    with pytest.raises(ValueError, match="1 extra"):
        store.adopt("robodojo", "assets", "rev", seed, verify=assets.verify_tree(entries))
    (seed / "stray.txt").unlink()
    data = store.adopt("robodojo", "assets", "rev", seed, verify=assets.verify_tree(entries),
                       subdirectory="Assets")
    assert (data / "Assets/Robots/x5/robot_config.yml").is_file()
    for unsafe in ("../x", "Other/file", "Assets/../../x"):
        with pytest.raises(ValueError, match="unsafe"):
            assets.relative(unsafe)
    assert json.dumps(entries)


def test_the_v10_configuration_is_the_basic_devices_with_a_library_and_skills():
    """v10 changes no profile, as basic, the standard devices by name, so its devices take joint and grip targets on
    topics, and ships its library modules and skills; the backend runs it as basic."""
    from robodojo_adapter.backend import RoboDojoSim
    root, _, manifest = simulator("robodojo")
    assert manifest["configurations"]["v10"]["devices"] == manifest["configurations"]["basic"]["devices"] == {}
    folder = root / "simulators/robodojo/robodojo_adapter/configurations"
    assert (folder / "v10/profiles.yaml").read_bytes() == (folder / "basic/profiles.yaml").read_bytes() == b"{}\n"
    assert not (folder / "basic/workspace").exists()
    assert set(manifest["configurations"]) == {"basic", "depth", "hexashell", "v10", "visual"}
    assert {path.name for path in folder.iterdir() if path.is_dir() and path.name != "__pycache__"} == set(manifest["configurations"])
    assert sorted(path.stem for path in (folder / "v10/workspace/lib").glob("*.py")) == [
        "axialmotion", "contactmarks", "contactpath", "entrypoints", "fitcheck", "fixedaxis", "gripmarks",
        "landmarks", "liftmarks", "stages", "stageview", "stepbudget", "stereomarks", "tabletop", "trackmarks",
        "wrists"]
    shipped = sorted((folder / "v10/workspace/skills").glob("*/SKILL.md"))
    assert len(shipped) == 7
    assert all(path.read_text().startswith("---\nname: " + path.parent.name) for path in shipped)
    for name in (None, "default", "basic", "v10"):
        sim = RoboDojoSim(configuration=name)
        assert sim.configuration.arm.targets and sim.configuration.gripper.targets
        assert not sim.configuration.camera.depth
        assert sim.configuration.controller is None and sim.actions == sim.services == ()
    for name in ("goals", "v5", "v8", "v13"):
        with pytest.raises(ValueError, match="has no configuration"):
            RoboDojoSim(configuration=name)


def test_the_depth_configuration_is_the_basic_devices_with_rgbd_cameras():
    """depth leaves the arms and grippers as basic's, the standard devices', joint and grip targets on topics, and
    makes the three cameras RGB-D; it ships nothing, as basic."""
    import yaml
    from kinex_sim.catalog.robots import catalog_profiles
    from robodojo_adapter.backend import RoboDojoSim
    root, _, manifest = simulator("robodojo")
    cameras = {"head_camera": "rgbd", "left_camera": "rgbd", "right_camera": "rgbd"}
    assert manifest["configurations"]["depth"]["devices"] == cameras
    folder = root / "simulators/robodojo/robodojo_adapter/configurations"
    basic, depth = (yaml.safe_load((folder / name / "profiles.yaml").read_text()) for name in ("basic", "depth"))
    assert {name: change for name, change in depth.items() if name not in cameras} == basic
    assert set(depth) == set(basic) | set(cameras)
    assert not (folder / "depth/workspace").exists()
    as_basic, as_depth = (catalog_profiles(root, "robodojo/robodojo-arx-x5", name) for name in ("basic", "depth"))
    for name, profile in as_depth.items():
        if name in cameras:
            assert profile["type"] == "rgbd" and "depth" in profile["operations"]
        else:
            assert profile == as_basic[name]
    sim = RoboDojoSim(configuration="depth")
    assert sim.configuration.arm.targets and sim.configuration.gripper.targets
    assert sim.configuration.camera.depth
    assert sim.configuration.controller is None and sim.actions == sim.services == ()


def test_configurations_reproduce_the_catalog_from_the_rigs_measured_geometry(monkeypatch):
    """Exercise the real profile templates with saved measurements, without booting Isaac."""
    from kinex_sim.catalog.robots import catalog_profiles
    from robodojo_adapter.configurations import CONFIGURATIONS

    root, _, manifest = simulator("robodojo")
    monkeypatch.syspath_prepend(str(root / "tools/robots"))
    import rigs

    assert CONFIGURATIONS.keys() == manifest["configurations"].keys()
    rig = "robodojo/robodojo-arx-x5"
    basic = catalog_profiles(root, rig, "basic")
    depth = catalog_profiles(root, rig, "depth")
    for name, config in CONFIGURATIONS.items():
        expected = catalog_profiles(root, rig, name)
        for side in ("left", "right"):
            base = basic[f"{side}_arm"]["frames"]["base"]
            profiles = config.profiles(rigs, side, base, .04)
            assert profiles == {key: expected[key] for key in profiles}
        for key in ("head_camera", "left_camera", "right_camera"):
            camera = basic[key]
            color = camera["color"]
            projection = color["projection"]
            intrinsics = (color["width"], color["height"], *(projection[k] for k in ("fx", "fy", "cx", "cy")))
            limits = depth[key]["depth"]["valid_range_m"]
            view = camera["description"].removesuffix(".").replace("RGB", "{}")
            assert config.camera.profile(rigs, key, view, intrinsics, camera["frames"]["base"],
                                         (limits["min"], limits["max"])) == expected[key]


def test_setup_ships_the_configurations_own_workspace_files(tmp_path):
    from kinex_sim.catalog.robots import setup
    source = simulator("robodojo")[1] / "robodojo_adapter/configurations"
    for name in ("hexashell", "v10"):
        setup("robodojo", tmp_path / name, configuration=name)
        content = source / name / "workspace"
        for path in content.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                shipped = tmp_path / name / ".kinex" / path.relative_to(content)
                assert shipped.read_bytes() == path.read_bytes() and not shipped.is_symlink()


def test_saved_layouts_use_pinned_numeric_order(tmp_path):
    directory = tmp_path / "assets" / assets.REVISION / "data" / assets.LAYOUTS / "0"
    directory.mkdir(parents=True)
    for name in ("task_10.json", "task_2.json", "task_random_0.json"):
        (directory / name).write_text(name)
    index = assets.instances(tmp_path, [{"id": "robodojo/task", "native_task": "task"}])
    assert index["robodojo/task"] == [
        {"layout_id": i, "layout_file": name, "layout_sha256": hashlib.sha256(name.encode()).hexdigest()}
        for i, name in enumerate(("task_2.json", "task_10.json"))]


def test_visual_axis_descriptions_match_both_bases_in_the_head_view():
    from kinex_sim.catalog.robots import catalog_profiles
    from robodojo_adapter.configurations.hexashell.kinematics import quat_matrix

    basic = catalog_profiles(simulator("robodojo")[0], "robodojo/robodojo-arx-x5", "basic")

    def rotation(device):
        return quat_matrix(basic[device]["frames"]["base"]["rotation_xyzw"])

    for arm in ("left_arm", "right_arm"):
        # Optical coordinates are right, down, forward. Base X points away and Y points left.
        axes = rotation("head_camera").T @ rotation(arm)
        assert axes[2, 0] > .4 and axes[1, 0] < -.8 and axes[0, 1] < -.99
        assert rotation(arm)[2, 2] == pytest.approx(1.)
