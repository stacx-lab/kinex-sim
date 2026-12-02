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
    assert config["ros_source"] == "simulators/robotwin" and selected_task(config, task) == \
        "adjust-bottle-aloha-agilex-light"
    assert simulator("robotwin-plus")[2]["python_path"] == "simulators/robotwin"


def test_plus_mounts_background_textures_and_reads_its_own_seed_tables():
    from kinex_sim_robotwin import assets, backend
    for name in ("adjust-bottle-aloha-agilex-clean", "adjust-bottle-aloha-agilex-vision-noise"):
        assert set(assets.packs(name, "robotwin-plus")[1]) == {"embodiments", "objects", "background_texture"}
    assert set(assets.packs("adjust_bottle")[1]) == {"embodiments", "objects"}
    table = backend.seed_table("demo_light", "robotwin-plus")
    assert table.parts[-2:] == ("robotwin-plus", "seeds-demo_light.json")
    if not table.is_file():
        with pytest.raises(ValueError, match="--simulator robotwin-plus --task-config demo_light"):
            backend.native_seed("adjust_bottle", 0, "demo_light", "robotwin-plus")


@pytest.mark.parametrize("mode,pool", [("seen", ["seen a", "seen b"]),
                                       ("language_plus", ["r1", "r2", "r3"]), ("r2", ["r2"])])
def test_plus_draws_its_evaluation_instruction_pool(tmp_path, monkeypatch, mode, pool):
    from kinex_sim_robotwin.plus import RoboTwinPlusSim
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
