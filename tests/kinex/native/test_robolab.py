"""DROID's exported FK and optical frames against the native scene at two postures."""
import os
import sys

import numpy as np

from robolab_adapter.backend import CAMERAS
from robolab_adapter.worker import RoboLabWorker
from tests.kinex.geometry import Rig, compose, requires_kinex, rt, xyzq

pytestmark = requires_kinex


def test_droid_geometry(tmp_path):
    rig = Rig("robolab", tmp_path)
    sim = RoboLabWorker(python=sys.executable, env=os.environ, configuration="basic")
    try:
        sim.load(sim.default_task, 0)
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
