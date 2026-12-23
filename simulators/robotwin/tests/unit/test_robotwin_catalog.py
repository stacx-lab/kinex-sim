import io
import zipfile

import pytest

from kinex_sim.assets import AssetStore
from kinex_sim.catalog import resolve, selected_task, simulator, tasks
from robotwin_adapter import assets


def test_catalog_pairs_every_evaluation_task_with_the_aloha_rig_clean_and_hard():
    entries = list(tasks(name="robotwin").values())
    clean, hard = entries[:50], entries[50:]
    assert len(hard) == 50 and len({t["native_task"] for t in clean}) == 50
    for task, randomized in zip(clean, hard):
        assert task["id"] == "robotwin/" + task["native_task"].replace("_", "-") + "-aloha-agilex"
        # Hard's step limit is Clean's step_lim at the demonstrations' 0.06 s row period, in 0.04 s steps.
        assert randomized == dict(task, id=task["id"] + "-hard", task_config="demo_randomized",
                                  max_steps=task["max_steps"] * 3 // 2)
        assert (task["robot"], task["embodiment"], task["task_config"]) == (
            "robotwin/robotwin-aloha-agilex", "aloha-agilex", "demo_clean")
    default = resolve("robotwin")[2]
    assert default["id"] == "robotwin/handover-block-aloha-agilex"
    assert resolve("robotwin", task="handover_block")[2] == default
    with pytest.raises(ValueError, match="Ambiguous"):  # RoboTwin 2.0-Plus runs the same native tasks
        resolve("handover_block")


def test_launches_and_checks_name_the_catalog_task_where_native_tasks_repeat():
    from kinex_sim.runs.api import launch_arguments
    _, _, config = simulator("robotwin")
    hard = resolve("robotwin/handover-block-aloha-agilex-hard")[2]
    assert selected_task(config, hard) == "handover-block-aloha-agilex-hard"
    args = launch_arguments(config, hard, {"execution_mode": "stepped"}, configuration="goal")
    assert {"task:=handover-block-aloha-agilex-hard", "configuration:=goal",
            f"max_steps:={hard['max_steps']}"} <= set(args)
    realtime = launch_arguments(config, hard, {"execution_mode": "realtime"})
    assert not any(arg.startswith("max_steps:=") for arg in realtime)
    assert resolve("robotwin", task=selected_task(config, hard))[2] == hard


def test_a_mixed_batch_mounts_textures_only_for_hard_and_keeps_clean_independent(tmp_path, monkeypatch):
    runtime, packs = tmp_path / "robotwin", tmp_path / "packs"
    (runtime / "envs").mkdir(parents=True)
    (runtime / "envs/handover_block.py").touch()
    (packs / "embodiments/aloha-agilex").mkdir(parents=True)
    (packs / "embodiments/aloha-agilex/config.yml").touch()
    (packs / "objects").mkdir()
    (packs / "background_texture").mkdir()
    calls = []

    def package(store, name):
        calls.append(name)
        return packs

    monkeypatch.setattr(assets, "package", package)
    store = AssetStore(tmp_path / "store")
    prepare = assets.prepare_batch(runtime, store)
    clean = "handover-block-aloha-agilex"
    hard = clean + "-hard"
    prepare(clean)
    assert calls == list(assets.ARCHIVES)
    assets.check_task(runtime, "handover_block")
    with pytest.raises(RuntimeError, match="--task " + hard):
        assets.check_task(runtime, hard)
    prepare(hard)
    prepare(clean)
    prepare(hard)
    assert calls == [*assets.ARCHIVES, "background_texture"]
    assets.prepare(runtime, clean, store)  # a later Clean-only prepare must keep Hard ready
    assets.check_task(runtime, hard)
    (runtime / "assets/background_texture").unlink()
    assets.check_task(runtime, clean)
    with pytest.raises(RuntimeError, match="--task " + hard):
        assets.check_task(runtime, hard)


def test_seed_adoption_verifies_archive_and_every_extracted_file(tmp_path):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as bundle:
        bundle.writestr("pack/a.txt", "alpha")
        bundle.writestr("pack/sub/b.bin", b"\x00\x01")
        bundle.writestr("__MACOSX/pack/._a.txt", "metadata")
    archive = tmp_path / "pack.zip"
    archive.write_bytes(payload.getvalue())
    seed = tmp_path / "pack-extracted"
    (seed / "sub").mkdir(parents=True)
    (seed / "a.txt").write_text("alpha")
    (seed / "sub/b.bin").write_bytes(b"\x00\x02")
    digest = assets.sha256(archive)
    verify = assets.verify_seed(archive, "pack", archive.stat().st_size, digest)
    store = AssetStore(tmp_path / "store")
    with pytest.raises(ValueError, match="differs"):
        store.adopt("robotwin", "pack", digest, seed, verify=verify, subdirectory="pack")
    (seed / "sub/b.bin").write_bytes(b"\x00\x01")
    (seed / "extra").write_text("not in the archive")
    with pytest.raises(ValueError, match="exactly"):
        store.adopt("robotwin", "pack", digest, seed, verify=verify, subdirectory="pack")
    (seed / "extra").unlink()
    data = store.adopt("robotwin", "pack", digest, seed, verify=verify, subdirectory="pack")
    assert (data / "pack/sub/b.bin").read_bytes() == b"\x00\x01" and not seed.exists()
    with pytest.raises(ValueError, match="pinned"):
        assets.verify_seed(archive, "pack", 1, digest)(data / "pack")


@pytest.mark.parametrize("task_config", ["demo_clean", "demo_randomized"])
def test_every_task_has_the_seeds_upstream_evaluates(task_config):
    """simulators/robotwin/seeds.json for Clean and seeds-demo_randomized.json for Hard, from tools/robotwin_seeds.py:
    per task, the seeds upstream's evaluation runs under the configuration for eval seed 0, in order, from its first
    candidate 100000; a launch's seed k is the k-th."""
    import json
    from robotwin_adapter.backend import SEEDS, native_seed, seed_table
    assert seed_table() == SEEDS and SEEDS.name == "seeds.json"
    table = json.loads(seed_table(task_config).read_text())
    assert (table["eval_seed"], table["planner"]) == (0, "curobo v0.7.8")
    assert table["source_revision"] == simulator("robotwin")[2]["source_revision"]
    assert table.get("task_config", "demo_clean") == task_config
    for task in {entry["native_task"] for entry in tasks(name="robotwin").values()
                 if entry["task_config"] == task_config}:
        entry = table["tasks"][task]
        seeds = entry["seeds"]
        assert len(seeds) >= 10 and seeds == sorted(set(seeds)) and seeds[0] >= 100000 and entry["next"] > seeds[-1]
        assert native_seed(task, 3, task_config) == seeds[3]
    with pytest.raises(ValueError, match="needs tools/robotwin_seeds.py --count"):
        native_seed("handover_block", len(table["tasks"]["handover_block"]["seeds"]), task_config)


def test_hard_reads_the_seeds_screened_under_its_own_configuration(tmp_path, monkeypatch):
    from robotwin_adapter import backend
    assert backend.seed_table("demo_randomized").name == "seeds-demo_randomized.json"
    monkeypatch.setattr(backend, "seed_table", lambda task_config, simulator: tmp_path / f"{task_config}.json")
    with pytest.raises(ValueError, match="needs tools/robotwin_seeds.py --count 1 --task-config demo_randomized"):
        backend.native_seed("handover_block", 0, "demo_randomized")
    (tmp_path / "demo_randomized.json").write_text('{"tasks": {"handover_block": {"seeds": [100003]}}}')
    assert backend.native_seed("handover_block", 0, "demo_randomized") == 100003


def test_scene_context_names_the_objects_and_arm_a_goal_refers_to(tmp_path):
    import json
    from types import SimpleNamespace
    from robotwin_adapter.backend import scene_context

    def model(name, identifier, raw, seen):
        folder = tmp_path / "description/objects_description" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"base{identifier}.json").write_text(json.dumps({"raw_description": raw, "seen": seen}))

    model("001_bottle", 3, "bottle", ["a bottle", "green bottle with white cap"])
    model("040_rack", 1, "rack", ["rack", "metal rack"])
    model("057_toycar", 2, "toycar", ["toy car", "small red toy car"])
    bottle = SimpleNamespace(qpose_tag=1, model_id=3)
    assert scene_context("adjust_bottle", bottle, tmp_path) == {
        "assigned_arm": "right", "target_side": "right",
        "bottle": {"name": "bottle", "description": "green bottle with white cap"}}
    pair = SimpleNamespace(selected_modelname_A="057_toycar", selected_model_id_A=2,
                           selected_modelname_B="040_rack", selected_model_id_B=1)
    assert scene_context("place_a2b_left", pair, tmp_path)["objects"] == {
        "A": {"name": "toycar", "description": "small red toy car"},
        "B": {"name": "rack", "description": "metal rack"}}
    assert scene_context("handover_block", SimpleNamespace(), tmp_path) == {}


def test_robotwin_refuses_upstream_task_name_fallback(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from robotwin_adapter import backend
    # Upstream's build_instruction: an episode info without placeholders yields the task name.
    evaluation = SimpleNamespace(
        resolve_eval_instruction=lambda overrides, args: "unseen",
        build_instruction=lambda args, info, kind, count, seed: (
            f"Open {info['info']['{A}']}." if info["info"] else args["task_name"]))
    monkeypatch.setitem(sys.modules, "eval_policy_xpolicylab", evaluation)
    monkeypatch.setattr(sys, "path", list(sys.path))
    sim = backend.RoboTwinSim()
    sim.expert_error = "AssertionError: target_pose cannot be None for move action."
    args = {"task_name": "open_laptop"}
    assert sim._instruction(tmp_path, args, {"info": {"{A}": "the laptop"}}, 100000) == "Open the laptop."
    with pytest.raises(RuntimeError, match="open_laptop native seed 100000.*target_pose cannot be None"):
        sim._instruction(tmp_path, args, {"info": {}}, 100000)


def test_expert_dry_run_builds_the_evaluated_scene(tmp_path, monkeypatch):
    """Upstream sets eval_mode before its expert check: the mode's texture pool shifts the seed's later draws,
    so a dry run without it plans, and words its instruction for, another scene."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from robotwin_adapter import backend
    setups = []

    class Task:
        def setup_demo(self, **arguments):
            setups.append(arguments)
            if len(setups) == 2:
                raise InterruptedError  # the evaluation setup: nothing later is under test

        def play_once(self):
            return {"info": {}}

    @contextmanager
    def in_runtime(simulator):
        yield tmp_path

    modules = {"envs.utils.action": None, "envs.handover_block": SimpleNamespace(handover_block=Task)}
    monkeypatch.setattr(backend.importlib, "import_module", modules.__getitem__)
    monkeypatch.setattr(backend, "in_runtime", in_runtime)
    monkeypatch.setattr(backend, "task_args", lambda *a, **k: {"task_name": "handover_block"})
    monkeypatch.setattr(backend, "check_task", lambda root, spec: None)
    with pytest.raises(InterruptedError):
        backend.RoboTwinSim().load("handover-block-aloha-agilex-hard", 0)
    assert [s["eval_mode"] for s in setups] == [True, True] and setups[0] == setups[1]


def test_the_goal_configuration_gives_the_arms_and_grippers_goals_beside_their_targets():
    """basic changes no profile: the standard devices, by name. goal keeps every target topic and gives each arm its
    move and its flange's pose_state and each gripper its grasp and release, and ships kinex.lib.mover alone."""
    import ast
    import yaml
    from kinex_sim.catalog.robots import catalog_profiles, configuration_directory
    from robotwin_adapter.backend import RoboTwinSim
    from robotwin_adapter.configurations import CONFIGURATIONS
    from robotwin_adapter.configurations.goal.configuration import JSON
    root, _, manifest = simulator("robotwin")
    assert set(manifest["configurations"]) == set(CONFIGURATIONS) == {"basic", "goal"}
    assert all(entry["devices"] == {} for entry in manifest["configurations"].values())
    robot = "robotwin/robotwin-aloha-agilex"
    basic_folder, folder = (configuration_directory(root, robot, name) for name in ("basic", "goal"))
    assert not (basic_folder / "profiles.yaml").exists()  # the standard devices, unchanged
    assert sorted(path.name for path in folder.iterdir() if path.name != "__pycache__") == [
        "__init__.py", "configuration.py", "mover.py", "profiles.yaml", "workspace"]
    library = folder / "workspace/lib/mover.py"
    assert sorted(path.name for path in (folder / "workspace").rglob("*.py")) == ["mover.py"] and not library.is_symlink()
    assert "move" in {node.name for node in ast.parse(library.read_text()).body if isinstance(node, ast.AsyncFunctionDef)}
    standard, basic, goal = (catalog_profiles(root, robot, name) for name in (None, "basic", "goal"))
    assert basic == standard
    changed = yaml.safe_load((folder / "profiles.yaml").read_text())
    assert sorted(changed) == ["left_arm", "left_gripper", "right_arm", "right_gripper"]
    for name in set(standard) - set(changed):  # the world and the cameras
        assert goal[name] == standard[name]
    shared = " A new goal or target replaces this device's command."
    for side in ("left", "right"):
        arm, gripper = f"{side}_arm", f"{side}_gripper"
        assert list(standard[arm]["operations"]) == ["joint_state", "joint_target", "stop"]
        assert list(goal[arm]["operations"]) == ["joint_state", "joint_target", "stop", "pose_state", "move"]
        move, pose = goal[arm]["operations"]["move"], goal[arm]["operations"]["pose_state"]
        assert (move["transport"], move["direction"], move["endpoint"], move["type"]) == (
            "action", "input", f"/{arm}/move", JSON)
        assert f"of {gripper}/tcp in {arm}/base" in move["description"]
        assert (pose["endpoint"], pose["type"], pose["description"]) == (
            f"/{arm}/pose_state", "sensor_msgs/msg/MultiDOFJointState",
            f"Measured flange pose in {arm}/base, stamped with joint_state.")
        assert goal[arm]["description"] == standard[arm]["description"] + (
            f" It is moved by goals of {gripper}/tcp, which it reaches through its joints.{shared}")
        assert list(standard[gripper]["operations"]) == ["joint_state", "target", "stop"]
        assert list(goal[gripper]["operations"]) == ["joint_state", "target", "stop", "grasp", "release"]
        for name in ("grasp", "release"):
            action = goal[gripper]["operations"][name]
            assert (action["transport"], action["endpoint"], action["type"]) == ("action", f"/{gripper}/{name}", JSON)
        assert goal[gripper]["description"] == standard[gripper]["description"] + shared
        # Nothing else changes: the same joints, frames, model, targets and stop.
        for device in (arm, gripper):
            assert {key: value for key, value in goal[device].items() if key not in ("operations", "description")} == {
                key: value for key, value in standard[device].items() if key not in ("operations", "description")}
            for name, operation in standard[device]["operations"].items():
                assert goal[device]["operations"][name] == operation
    # The backend serves the goals the profiles name.
    assert sorted((action.device, action.name, action.type) for action in RoboTwinSim(configuration="goal").actions) == [
        (f"{side}_{device}", name, JSON) for side in ("left", "right")
        for device, name in (("arm", "move"), ("gripper", "grasp"), ("gripper", "release"))]


def test_the_goal_profiles_state_the_goals_own_numbers_in_the_rig_builders_words():
    """A goal's description states its bounds and stop reasons from the module that executes it, and the catalog
    holds what the rig builder writes: neither can drift from the other."""
    import sys
    import yaml
    from kinex_sim.catalog.robots import catalog_profiles, configuration_directory
    from robotwin_adapter.backend import RoboTwinSim
    from robotwin_adapter.configurations.goal import mover
    root = simulator("robotwin")[0]
    robot = "robotwin/robotwin-aloha-agilex"
    standard, goal = (catalog_profiles(root, robot, name) for name in (None, "goal"))
    text = goal["left_arm"]["operations"]["move"]["description"]
    for words in (f"within {mover.REACH_M:g} m of the pose's position",
                  f"within {mover.VELOCITY:g} rad/s and {mover.ACCELERATION:g} rad/s^2",
                  f"one point per {RoboTwinSim.period:g} s step",
                  f"within {mover.ARRIVED_RAD:g} rad of the solution ({mover.PASSING_RAD:g} rad with arrive false",
                  f"gain less than {mover.GAIN_RAD:g} rad, at most {mover.SETTLE_TRIES * mover.SETTLE_STEPS} steps",
                  "stop_reason: done | blocked (settling ended with a joint still more than "
                  f"{mover.PASSING_RAD:g} rad from the solution) | unreachable | ended | invalid",
                  "A blocked goal aborts, and succeeds when it declared contact",
                  "kinex.lib.mover"):
        assert words in text, words
    grasp, release = (goal["left_gripper"]["operations"][name]["description"] for name in ("grasp", "release"))
    assert f"still moving after {mover.GRIP_STEPS} steps (late)" in grasp
    assert f"still moving after {mover.GRIP_STEPS} steps (late)" in release
    # The TCP the goals move is the rig's measured one: upstream's gripper centre ahead of the flange, turned as it.
    for side in ("left", "right"):
        tcp = standard[f"{side}_gripper"]["frames"]["tcp"]
        assert tcp["parent"] == f"{side}_gripper:base" and tcp["translation_m"] == pytest.approx(mover.TCP, abs=1e-6)
        assert tcp["rotation_xyzw"] == pytest.approx([0., 0., 0., 1.], abs=1e-6)
        assert standard[f"{side}_gripper"]["frames"]["base"]["parent"] == f"{side}_arm:flange"
    sys.path.insert(0, str(root / "tools/robots"))
    try:
        import build_robotwin
        import rigs
    finally:
        sys.path.remove(str(root / "tools/robots"))
    for side in ("left", "right"):
        base, tcp = standard[f"{side}_arm"]["frames"]["base"], standard[f"{side}_gripper"]["frames"]["tcp"]
        for built, catalog in ((build_robotwin.arm(side, base, RoboTwinSim.period), standard[f"{side}_arm"]),
                               (build_robotwin.arm(side, base, RoboTwinSim.period, True), goal[f"{side}_arm"]),
                               (build_robotwin.gripper(side, tcp), standard[f"{side}_gripper"]),
                               (build_robotwin.gripper(side, tcp, True), goal[f"{side}_gripper"])):
            assert yaml.safe_load(rigs.yaml_text(built)) == catalog
    for name, profiles in build_robotwin.configurations(standard, RoboTwinSim.period).items():
        written = yaml.safe_load(rigs.yaml_text({device: rigs.patch(standard[device], profile)
                                                 for device, profile in profiles.items()}))
        folder = configuration_directory(root, robot, name)
        assert written == yaml.safe_load((folder / "profiles.yaml").read_text()), name
