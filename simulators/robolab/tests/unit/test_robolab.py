"""The public catalog, DROID action conventions and evaluator boundary, without Kit."""
from types import SimpleNamespace

import numpy as np
import pytest

from kinex_sim.catalog import resolve, tasks
from kinex_sim.core.devices import device_inventory
from kinex_sim.runs.api import scene_argument
from robolab_adapter import assets
from robolab_adapter.backend import CAMERAS, RoboLabSim


def test_robolab_catalog_and_default():
    catalog = tasks(name="robolab")
    _, manifest, task = resolve("robolab")
    assert len(catalog) == len({t["native_task"] for t in catalog.values()}) == 120
    assert {t["robot"] for t in catalog.values()} == {"robolab/robolab-droid"}
    assert task == catalog["robolab/banana-in-bowl"]
    assert task["native_task"] == RoboLabSim.default_task
    assert task["max_steps"] == 750
    assert set(manifest["configurations"]) == {"basic", "abs_ik"}
    assert scene_argument(manifest, {"init_pose_noise": [.1, 30]}) == 'scene:={"init_pose_noise":[0.1,30]}'
    with pytest.raises(ValueError, match="takes no --init-pose-noise"):
        scene_argument(resolve("abc")[1], {"init_pose_noise": [.1]})


@pytest.mark.parametrize("name", [None, "basic", "abs_ik"])
def test_robolab_layout_and_commands(name):
    sim = RoboLabSim(configuration=name)
    layout = sim.control.layout(np.array([[-2., 2.]] * 7))
    devices = device_inventory(layout, CAMERAS)
    assert {d.name: d.kind for d in devices} == resolve("robolab")[1]["devices"]
    arm, gripper = layout.groups
    assert gripper.scalar and gripper.indices == (7,)
    assert arm.pose_control == (name == "abs_ik")
    q = np.linspace(0., 1., 8)
    if not arm.pose_control:
        np.testing.assert_array_equal(sim.control.command(sim, q, None), q)
        return
    assert arm.tip == "flange"
    sim.obs = {"proprio_obs": {"ee_pos": [[1., 2., 3.]], "ee_quat": [[.5, -.5, .5, -.5]]}}
    np.testing.assert_allclose(sim.tip_pose("arm"), [1, 2, 3, -.5, .5, -.5, .5])
    np.testing.assert_allclose(sim.control.command(sim, q, {"arm": None}),
                               [1, 2, 3, .5, -.5, .5, -.5, 1.])
    np.testing.assert_allclose(sim.control.command(sim, q, {"arm": [.3, .4, .5, 0, 0, 1, 0]}),
                               [.3, .4, .5, 0, 0, 0, 1, 1.])


def test_robolab_uses_accepted_outcomes_and_grades_partial_completion():
    sim = RoboLabSim(early_stop=True)
    sim._score({"success": None}, {"score": .25}, terminated=True)
    assert not sim.done and sim.reward == .25 and sim.stop is None
    sim._score({"success": False, "step": 4}, {"score": .5, "info": "dropped"}, True)
    assert sim.done and not sim.success and sim.reward == .5
    assert sim.stop == ("failure", "dropped") and sim.measures()["robolab_step"] == 4
    for early in (False, True):
        sim = RoboLabSim(early_stop=early)
        sim._score({"success": True, "step": 7}, {"score": .25}, True)
        assert sim.success and sim.reward == 1. and sim.done == early
    sim = RoboLabSim(early_stop=True)
    sim._score({"success": False, "step": 750}, {}, terminated=False)
    assert sim.stop is None


def test_robolab_rejects_lfs_pointers_and_unknown_controls(tmp_path):
    pointer = tmp_path / "robot.usd"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="Git LFS"):
        assets._check(pointer)
    with pytest.raises(ValueError, match="configuration"):
        RoboLabSim(configuration="unsupported")
    with pytest.raises(ValueError, match="nonnegative"):
        RoboLabSim().load("banana-in-bowl", -1)


def test_robolab_intrinsics_use_pixel_centers():
    data = SimpleNamespace(intrinsic_matrices=[[[500., 0., 640.], [0., 500., 360.], [0., 0., 1.]]])
    sim = RoboLabSim()
    sim.env = SimpleNamespace(scene={"left": SimpleNamespace(data=data, image_shape=(720, 1280))})
    assert sim.intrinsics("left") == (1280, 720, 500, 500, 639.5, 359.5)


def test_task_paths_and_external_assets(tmp_path):
    table = tmp_path / "robolab/tasks/_metadata/task_table.csv"
    table.parent.mkdir(parents=True)
    table.write_text("task_name,scene\nBananaTask (benchmark/banana.py),banana.usda\n"
                     "CrateTask (benchmark/crate.py),bananas_5_in_crate.usda\n")
    assert assets.task_file(tmp_path, "BananaTask") == str(tmp_path / "robolab/tasks/benchmark/banana.py")
    assert [url for _, url, _ in assets._dependencies(tmp_path, "BananaTask")] == [assets.RUBBER_URL]
    assert [url for _, url, _ in assets._dependencies(tmp_path, "CrateTask")] == [
        assets.RUBBER_URL, assets.KLT_URL]
