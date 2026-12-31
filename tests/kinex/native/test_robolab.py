"""DROID's exported FK and optical frames against the native scene at two postures."""
import os
import sys

import h5py
import numpy as np
import pytest

from robolab_adapter.backend import CAMERAS
from robolab_adapter.worker import RoboLabWorker
from tests.kinex.geometry import Rig, compose, requires_kinex, rt, xyzq

pytestmark = requires_kinex


@pytest.mark.parametrize("variation", [None, "both"])
def test_droid_geometry(tmp_path, variation, monkeypatch):
    monkeypatch.setenv("KINEX_SIM_RUN_DIR", str(tmp_path))
    rig = Rig("robolab", tmp_path)
    sim = RoboLabWorker(python=sys.executable, env=os.environ, configuration="basic")
    try:
        sim.load(sim.default_task, 0, camera_pose_variation=variation)
        if variation:
            mounts = sim.initialization["camera_mounts"]
            assert set(mounts) == {"left_camera", "wrist_camera"}
            for name, mount in mounts.items():
                nominal = rig.profiles[name]["frames"]["base"]
                distance = np.linalg.norm(np.subtract(nominal["translation_m"], mount["translation_m"]))
                assert 1e-5 < distance <= (.022 if name == "wrist_camera" else .301)
                nominal.update(mount)
        target = sim.state()[0]
        for offset in (0., .1):
            target[0] += offset
            for _ in range(10):
                sim.step(target)
            flange = rig.flange("arm", sim.state()[0][:7])
            measured = xyzq(sim.tip_pose("arm"))
            for a, b in zip(flange, measured):
                np.testing.assert_allclose(a, b, atol=2e-4)
            for name, source in CAMERAS.items():
                actual = rt(*sim.camera_pose(source))
                expected = rig.mount(name)
                if name == "wrist_camera":
                    expected = compose(flange, expected)
                for a, b in zip(expected, actual):
                    np.testing.assert_allclose(a, b, atol=2e-3)
    finally:
        sim.close()
    if variation:
        with h5py.File(tmp_path / "robolab/run_0.hdf5") as data:
            recorded = data["data/demo_0/initial_state/cameras/over_shoulder_left_camera"]
            initial = rt(recorded["position"][0], recorded["orientation"][0])
            for a, b in zip(initial, rig.mount("left_camera")):
                np.testing.assert_allclose(a, b, atol=1e-5)
