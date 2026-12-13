import hashlib
import json

import pytest

from kinex_sim.assets import AssetStore
from kinex_sim.catalog import resolve, simulator, tasks
from kinex_sim_robodojo import assets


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


def test_manifest_runs_isaac_in_a_native_worker_with_pinned_forks():
    _, _, config = simulator("robodojo")
    assert (config["environment"], config["native_environment"]) == ("robodojo", "robodojo-native")
    assert config["native_backend"] == "kinex_sim_robodojo.backend:RoboDojoSim"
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
    topics, and ships its library modules and skills; the backend runs it as basic. Goals take the targets' place
    in the goals configuration."""
    from kinex_sim_robodojo.backend import RoboDojoSim
    root, _, manifest = simulator("robodojo")
    assert manifest["configurations"]["v10"]["devices"] == manifest["configurations"]["basic"]["devices"] == {}
    folder = root / "catalog/robots/robodojo/robodojo-arx-x5/configurations"
    assert (folder / "v10/profiles.yaml").read_bytes() == (folder / "basic/profiles.yaml").read_bytes() == b"{}\n"
    assert sorted(path.name for path in (folder / "basic").iterdir()) == ["profiles.yaml"]
    assert sorted(path.name for path in (folder / "goals").iterdir()) == ["lib", "profiles.yaml"]
    assert sorted(path.stem for path in (folder / "v10/lib").glob("*.py")) == [
        "axialmotion", "contactmarks", "contactpath", "entrypoints", "fitcheck", "fixedaxis", "gripmarks",
        "landmarks", "liftmarks", "stages", "stageview", "stepbudget", "stereomarks", "tabletop", "trackmarks",
        "wrists"]
    shipped = sorted((folder / "v10/skills").glob("*/SKILL.md"))
    assert len(shipped) == 7
    assert all(path.read_text().startswith("---\nname: " + path.parent.name) for path in shipped)
    for name in (None, "basic", "v10"):
        sim = RoboDojoSim(configuration=name)
        assert sim.targets and not sim.depth and not sim.hexa and sim.actions == ()
    sim = RoboDojoSim(configuration="goals")
    assert not sim.targets and not sim.depth and not sim.hexa
    assert sorted({action.name for action in sim.actions}) == ["grasp", "move", "release"]
    for name in ("v5", "v8", "v13"):
        with pytest.raises(ValueError, match="has no configuration"):
            RoboDojoSim(configuration=name)


def test_the_depth_configuration_is_the_basic_devices_with_rgbd_cameras():
    """depth leaves the arms and grippers as basic's, the standard devices', joint and grip targets on topics, and
    makes the three cameras RGB-D; it ships nothing, as basic."""
    import yaml
    from kinex_sim.catalog.robots import catalog_profiles
    from kinex_sim_robodojo.backend import RoboDojoSim
    root, _, manifest = simulator("robodojo")
    cameras = {"head_camera": "rgbd", "left_camera": "rgbd", "right_camera": "rgbd"}
    assert manifest["configurations"]["depth"]["devices"] == cameras
    folder = root / "catalog/robots/robodojo/robodojo-arx-x5/configurations"
    basic, depth = (yaml.safe_load((folder / name / "profiles.yaml").read_text()) for name in ("basic", "depth"))
    assert {name: change for name, change in depth.items() if name not in cameras} == basic
    assert set(depth) == set(basic) | set(cameras)
    assert sorted(path.name for path in (folder / "depth").iterdir()) == ["profiles.yaml"]
    as_basic, as_depth = (catalog_profiles(root, "robodojo/robodojo-arx-x5", name) for name in ("basic", "depth"))
    for name, profile in as_depth.items():
        if name in cameras:
            assert profile["type"] == "rgbd" and "depth" in profile["operations"]
        else:
            assert profile == as_basic[name]
    sim = RoboDojoSim(configuration="depth")
    assert sim.targets and sim.depth and not sim.hexa and sim.actions == ()
