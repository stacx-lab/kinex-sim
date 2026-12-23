import hashlib

import pytest

from kinex_sim.assets import AssetStore
from kinex_sim.catalog import resolve, simulator, tasks
from kinex_sim.catalog.robots import catalog_profiles
from robodojo_adapter import assets

RIG = "robodojo/robodojo-arx-x5"


def test_catalog_pairs_the_base_tasks_with_the_dual_x5_rig():
    entries = list(tasks(name="robodojo").values())
    random = {t["native_task"]: t for t in entries if t["native_task"].endswith("_random")}
    base = {t["native_task"]: t for t in entries if t not in random.values()}
    assert (len(base), len(random)) == (42, 12)
    for native, variant in random.items():
        paired = base[native.removesuffix("_random")]
        assert (variant["id"], variant["max_steps"]) == (paired["id"] + "-random", paired["max_steps"])
    for task in entries:
        assert (task["robot"], task["env_cfg_type"]) == (RIG, "arx_x5")
    assert resolve("robodojo")[2]["native_task"] == "pack_objects_into_box"
    assert resolve("play_Xylophone")[2]["id"] == "robodojo/play-xylophone"
    assert resolve("make_toast_random")[2]["id"] == "robodojo/make-toast-random"


@pytest.mark.parametrize("configuration", ["basic", "depth", "hexashell", "v10"])
def test_device_inputs_match_the_configured_backend(configuration):
    from robodojo_adapter.backend import RoboDojoSim

    sim = RoboDojoSim(configuration=configuration)
    profiles = catalog_profiles(simulator("robodojo")[0], RIG, configuration)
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


def test_the_v10_configuration_is_the_basic_devices_with_a_library_and_skills():
    from robodojo_adapter.configurations import select

    root, directory, _ = simulator("robodojo")
    assert select(None) == select("default") == select("basic") == select("v10")
    assert catalog_profiles(root, RIG, "v10") == catalog_profiles(root, RIG, "basic")
    folder = directory / "robodojo_adapter/configurations/v10/workspace"
    assert sorted(path.stem for path in (folder / "lib").glob("*.py")) == [
        "axialmotion", "contactmarks", "contactpath", "entrypoints", "fitcheck", "fixedaxis", "gripmarks",
        "landmarks", "liftmarks", "stages", "stageview", "stepbudget", "stereomarks", "tabletop", "trackmarks",
        "wrists"]
    shipped = sorted((folder / "skills").glob("*/SKILL.md"))
    assert len(shipped) == 7
    assert all(path.read_text().startswith("---\nname: " + path.parent.name) for path in shipped)
    with pytest.raises(ValueError, match="has no configuration"):
        select("unknown")


def test_the_depth_configuration_is_the_basic_devices_with_rgbd_cameras():
    from robodojo_adapter.backend import RoboDojoSim

    root = simulator("robodojo")[0]
    basic = catalog_profiles(root, RIG, "basic")
    depth = catalog_profiles(root, RIG, "depth")
    cameras = {"head_camera", "left_camera", "right_camera"}
    assert {key for key in basic if basic[key] != depth[key]} == cameras
    for name in cameras:
        assert depth[name]["type"] == "rgbd" and "depth" in depth[name]["operations"]
    assert RoboDojoSim(configuration="depth").configuration.camera.depth


def test_configurations_reproduce_the_catalog_from_the_rigs_measured_geometry(monkeypatch):
    """Exercise the real profile templates with saved measurements, without booting Isaac."""
    from robodojo_adapter.configurations import CONFIGURATIONS

    root, _, manifest = simulator("robodojo")
    monkeypatch.syspath_prepend(str(root / "tools/robots"))
    import rigs

    assert CONFIGURATIONS.keys() == manifest["configurations"].keys()
    basic = catalog_profiles(root, RIG, "basic")
    depth = catalog_profiles(root, RIG, "depth")
    for name, config in CONFIGURATIONS.items():
        expected = catalog_profiles(root, RIG, name)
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


def test_saved_layouts_use_pinned_numeric_order(tmp_path):
    directory = tmp_path / "assets" / assets.REVISION / "data" / assets.LAYOUTS / "0"
    directory.mkdir(parents=True)
    for name in ("task_10.json", "task_2.json", "task_random_0.json"):
        (directory / name).write_text(name)
    index = assets.instances(tmp_path, [{"id": "robodojo/task", "native_task": "task"}])
    assert index["robodojo/task"] == [
        {"layout_id": i, "layout_file": name, "layout_sha256": hashlib.sha256(name.encode()).hexdigest()}
        for i, name in enumerate(("task_2.json", "task_10.json"))]
