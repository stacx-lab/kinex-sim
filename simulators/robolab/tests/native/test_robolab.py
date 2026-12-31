"""DROID workers against an independent RoboLab rollout on the same GPU, sequentially."""
import ast
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from kinex_sim.catalog import resolve, tasks
from robolab_adapter.assets import task_file
from robolab_adapter.worker import RoboLabWorker


def test_catalog_horizons():
    from robolab.constants import PACKAGE_DIR
    for task in tasks(name="robolab").values():
        name = task["native_task"]
        path = Path(task_file(Path(PACKAGE_DIR), name))
        tree = ast.parse(path.read_text())
        definition, = (c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == name)
        seconds, = (ast.literal_eval(a.value) for a in definition.body if isinstance(a, ast.AnnAssign)
                    and a.target.id == "episode_length_s")
        assert task["max_steps"] == seconds * 15, name


def native(**options):
    return RoboLabWorker(python=sys.executable, env=os.environ, **options)


@pytest.mark.parametrize("config", ["basic", "abs_ik"])
def test_episode(tmp_path, config):
    task = resolve("robolab")[2]
    sim = native(configuration=config, max_steps=10, early_stop=True)
    try:
        sim.configure_spectators(320, 180, ["viewport"])
        sim.load(task["native_task"], 0, instruction_type=["vague"])
        assert sim.period == pytest.approx(1 / 15)
        assert sim.description["instruction"] == "Put the fruit in the bowl"
        q = sim.state()[0]
        goal = q.copy()
        goal[0] += .05
        goal[-1] = 1.
        pose = sim.tip_pose("arm")
        pose[2] += .025
        trace = []
        for _ in range(10):
            assert not sim.done
            sim.step(goal, {"arm": pose})
            trace.append([*sim.state()[0], sim.success, sim.reward])
        assert sim.done and sim.steps == 10 and sim.time_s == pytest.approx(10 / 15)
        assert sim.state()[0][-1] > .5
        if config == "basic":
            assert sim.state()[0][0] > q[0] + .02
        else:
            assert abs(sim.tip_pose("arm")[2] - pose[2]) < .01
        for camera in sim.cameras:
            image = sim.render(camera)
            assert image.shape == (720, 1280, 3) and image.dtype == np.uint8 and image.std() > 1.
            assert sim.intrinsics(camera)[:2] == (1280, 720)
        viewport = sim.render_spectators()["viewport"]
        assert viewport.shape == (180, 320, 3) and viewport.std() > 1.
        assert sim.steps == 10
        np.testing.assert_array_equal(image, sim.render(camera))
    finally:
        sim.close()

    np.savez(tmp_path / "targets.npz", joints=goal, pose=pose)
    subprocess.run([sys.executable, str(Path(__file__).with_name("upstream_episode.py")),
                    str(tmp_path), config], check=True)
    with np.load(tmp_path / "episode.npz") as upstream:
        assert upstream["horizon"] == task["max_steps"]
        np.testing.assert_allclose(trace, upstream["trace"], atol=2e-3)
        np.testing.assert_array_equal(np.array(trace)[:, -2:], upstream["trace"][:, -2:])


@pytest.mark.skipif(os.getenv("KINEX_SIM_ALL_TASKS") != "1", reason="full RoboLab-120 sweep")
@pytest.mark.parametrize("task", tasks(name="robolab").values(), ids=lambda task: task["id"])
def test_task(task):
    sim = native(max_steps=task["max_steps"])
    try:
        sim.load(task["native_task"], 1)
        assert sim.description["instruction"]
        sim.step(sim.state()[0])
        assert sim.steps == 1
    finally:
        sim.close()
