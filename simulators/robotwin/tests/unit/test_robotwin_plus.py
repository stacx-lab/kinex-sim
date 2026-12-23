from contextlib import nullcontext
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from kinex_sim.catalog import resolve, selected_task, simulator, tasks

CONFIGS = {"demo_clean", "demo_background_plus", "demo_camera", "demo_language_plus", "demo_light",
           "demo_objects_plus", "demo_robot_state", "demo_vision_noise"}


def test_plus_catalogs_every_task_under_each_configuration_with_robotwin_limits():
    plus, twin = tasks(name="robotwin-plus"), tasks(name="robotwin")
    clean = {entry["native_task"]: entry["max_steps"] for entry in twin.values()
             if entry["task_config"] == "demo_clean"}
    assert len(plus) == 400 and {entry["task_config"] for entry in plus.values()} == CONFIGS
    for config in CONFIGS:
        assert sorted(e["native_task"] for e in plus.values() if e["task_config"] == config) == sorted(clean)
    # Upstream Plus's _eval_step_limit.yml repeats RoboTwin's evaluation horizons.
    assert all(entry["max_steps"] == clean[entry["native_task"]] for entry in plus.values())
    assert all(entry["robot"] == "robotwin/robotwin-aloha-agilex" and "seed" not in entry for entry in plus.values())
    _, config, task = resolve("robotwin-plus/adjust-bottle-aloha-agilex-light")
    assert selected_task(config, task) == "adjust-bottle-aloha-agilex-light"
    # The adapter, its device configurations and their texts are RoboTwin's.
    twin = simulator("robotwin")[2]
    for key in ("python_path", "ros_package", "environment", "devices", "configurations", "asset_preparer",
                "asset_checker"):
        assert config[key] == twin[key], key


def test_plus_names_its_own_catalog_in_asset_checks_and_seed_tables(tmp_path, monkeypatch):
    from robotwin_adapter import assets, backend
    clean, light = (resolve(f"robotwin-plus/adjust-bottle-aloha-agilex-{name}")[2] for name in ("clean", "light"))
    assert set(assets.packs(clean)) == {"embodiments", "objects"}
    assert set(assets.packs(light)) == {"embodiments", "objects", "background_texture"}
    with pytest.raises(RuntimeError, match="kinex-sim prepare robotwin-plus --task adjust-bottle-aloha-agilex-light"):
        assets.check_task(tmp_path, light)
    assert backend.seed_table("demo_clean", "robotwin-plus").parts[-2:] == ("robotwin-plus", "seeds-demo_clean.json")
    assert backend.seed_table("demo_light", "robotwin-plus").parts[-2:] == ("robotwin-plus", "seeds-demo_light.json")
    monkeypatch.setattr(backend, "seed_table", lambda task_config, simulator: tmp_path / f"{task_config}.json")
    with pytest.raises(ValueError, match="--simulator robotwin-plus --task-config demo_light"):
        backend.native_seed("adjust_bottle", 0, "demo_light", "robotwin-plus")


def test_plus_loads_from_its_own_tree(tmp_path, monkeypatch):
    from robotwin_adapter import backend
    from robotwin_adapter.plus import RoboTwinPlusSim
    trees, arguments = [], []

    def in_runtime(simulator):
        trees.append(simulator)
        return nullcontext(tmp_path)

    def task_args(root, task, **options):
        arguments.append((root, task, options))
        raise InterruptedError  # the scene: nothing later is under test

    modules = {"envs.utils.action": None, "envs.adjust_bottle": SimpleNamespace(adjust_bottle=None)}
    monkeypatch.setattr(backend.importlib, "import_module", modules.__getitem__)
    monkeypatch.setattr(backend, "in_runtime", in_runtime)
    monkeypatch.setattr(backend, "task_args", task_args)
    monkeypatch.setattr(backend, "check_task", lambda root, spec: trees.append(root.name))
    monkeypatch.setattr(backend, "native_seed", lambda *selection: selection)
    sim = RoboTwinPlusSim()
    with pytest.raises(InterruptedError):
        sim.load("adjust-bottle-aloha-agilex-light", 0)
    assert trees == ["robotwin-plus", "robotwin-plus"]
    assert sim.native_seed == ("adjust_bottle", 0, "demo_light", "robotwin-plus")
    assert arguments == [(tmp_path, "adjust_bottle", {"task_config": "demo_light", "embodiment": "aloha-agilex",
                                                      "config_directory": "task_config"})]


def test_plus_cameras_of_a_control_step_share_one_observation(monkeypatch):
    from robotwin_adapter import plus
    observations = []

    def get_obs():
        observations.append(len(observations))
        return {"observation": {name: {"rgb": np.full((2, 2, 3), len(observations), np.uint8)}
                                for name in ("head_camera", "left_camera")}}

    monkeypatch.setattr(plus, "in_runtime", lambda simulator: nullcontext())
    sim = plus.RoboTwinPlusSim()
    sim.env, sim.steps = SimpleNamespace(get_obs=get_obs), 0
    assert sim.render("head_camera").max() == sim.render("left_camera").max() == 1 and len(observations) == 1
    sim.steps = 1
    assert sim.render("left_camera").max() == 2 and len(observations) == 2


@pytest.mark.parametrize("mode,pool", [("seen", ["seen a", "seen b"]),
                                       ("language_plus", ["r1", "r2", "r3"]), ("r2", ["r2"])])
def test_plus_draws_its_evaluation_instruction_pool(tmp_path, monkeypatch, mode, pool):
    from robotwin_adapter.plus import RoboTwinPlusSim
    language = SimpleNamespace(
        generate_episode_descriptions=lambda task, infos, count: [{"seen": ["seen a", "seen b"]}],
        load_plus_instructions=lambda task: {"r1_distraction": ["r1"], "r2_commonsense": ["r2"],
                                             "r3_reasoning": ["r3"]})
    monkeypatch.setitem(sys.modules, "generate_episode_instructions", language)
    args = {"task_name": "adjust_bottle", "language": {"mode": mode}}
    np.random.seed(7)
    drawn = RoboTwinPlusSim()._instruction(tmp_path, args, {"info": {}}, 100000)
    np.random.seed(7)
    assert drawn == str(np.random.choice(pool))
