"""A native backend served from another interpreter behaves like an in-process one."""
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from kinex_sim.core import ActionLayout, CommandGroup
from kinex_sim.core.worker import WorkerBackend, WorkerError, WorkerLost, decode, encode

ROOT = Path(__file__).resolve().parents[2]


def worker(backend="ToyBackend", **options):
    toy = type("ToyWorker", (WorkerBackend,), {"target": f"tests.toy_backend:{backend}"})
    return toy(python=sys.executable, env=dict(os.environ, PYTHONPATH=str(ROOT)), **options)


def test_round_trip_keeps_layout_state_and_errors():
    sim = worker(max_steps=2)
    try:
        assert sim._process.pid != os.getpid()
        assert sim.layout.joint_names == ("slide", "finger", "rotate")
        assert [d.name for d in sim.devices] == ["axes", "finger"]
        assert sim.task == "toy" and sim.period == pytest.approx(.1)
        assert sim.description == {"instruction": "Move the toy's axes (toy, seed 0)."}
        sim.step(np.array([.5, -.25, 1.]))
        positions, velocities = sim.state()
        np.testing.assert_array_equal(positions, [.5, -.25, 1.])
        assert positions.flags.writeable and velocities.shape == (3,)
        assert sim.steps == 1 and sim.time_s == pytest.approx(.1) and not sim.done
        sim.step(np.zeros(3))
        assert sim.done
        with pytest.raises(AttributeError):
            sim.missing_method
    finally:
        sim.close()
    assert sim._process.returncode == 0


def test_a_configuration_reaches_the_native_backend():
    for options, kind in (({}, "rgb"), ({"configuration": "depth"}, "rgbd")):
        sim = worker("DepthToy", **options)
        try:
            assert [device.kind for device in sim.devices if device.name == "camera"] == [kind]
        finally:
            sim.close()


def test_loads_with_scene_options_and_backend_methods_reach_the_worker():
    sim = worker("SceneToy")
    try:
        with pytest.raises(ValueError, match="unknown task"):
            sim.load("missing", 3)
        with pytest.raises(WorkerError, match="TypeError"):
            sim.load("toy", 3, style=2)  # a keyword the backend does not declare
        sim.load("toy", 3, layout=4)
        assert sim.seed == 3 and sim.measures() == {"layout": 4}
        assert sim.description == {"instruction": "Move the toy's axes (toy, seed 3)."}  # the load's
    finally:
        sim.close()


def test_a_backends_camera_rate_reaches_the_proxy():
    slow, plain = worker("SlowCameraToy"), worker()
    try:
        assert slow.camera_rate_hz == 2. and plain.camera_rate_hz == 30.
    finally:
        slow.close()
        plain.close()


def test_trajectory_rates_reach_a_worker_that_requests_them():
    sim = worker("FollowingToy")
    try:
        assert sim.follows_trajectories
        sim.step(np.zeros(3), rates={"axes": np.array([.1, .2])})
        assert sim.steps == 1
    finally:
        sim.close()


def test_an_interrupted_call_ends_the_worker():
    """Part of the reply may have been read, so no later call could find its own."""
    sim = worker()

    class Interrupted:
        send, close = sim._connection.send, sim._connection.close

        def recv(self):
            raise KeyboardInterrupt
    sim._connection = Interrupted()
    with pytest.raises(KeyboardInterrupt):
        sim.step(np.array([.5, -.25, 1.]))
    assert sim._process.returncode is not None  # killed, unless it left first
    with pytest.raises(WorkerLost, match="closed"):
        sim.state()


def test_worker_death_is_reported():
    sim = worker()
    sim._process.kill()
    sim._process.wait()
    with pytest.raises(WorkerLost, match=r"exited \(exit -9\)"):
        sim.state()
    with pytest.raises(WorkerLost, match=r"closed \(exit -9\)"):
        sim.state()


def test_encoding_is_numpy_version_neutral():
    layout = ActionLayout(("a", "b"), (CommandGroup("arm", (0, 1), (np.float64(-1), -2.), (1., 2.)),))
    value = encode({"layout": layout, "image": np.ones((2, 3, 3), np.uint8), "focal": np.float32(1.5)})
    assert type(value["focal"]) is float and type(value["layout"].groups[0].lower[0]) is float
    decoded = decode(value)
    assert decoded["layout"] == layout
    assert decoded["image"].dtype == np.uint8 and decoded["image"].shape == (2, 3, 3)


def test_worker_dies_with_its_proxy_process():
    import subprocess
    import time
    script = ("import sys, time; sys.path.insert(0, %r)\n"
              "from tests.unit.test_worker import worker\n"
              "print(worker()._process.pid, flush=True); time.sleep(60)") % str(ROOT)
    parent = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True,
                              env=dict(os.environ, PYTHONPATH=str(ROOT)))
    try:
        child = int(parent.stdout.readline())
    finally:
        parent.kill()
        parent.wait()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            return
        # A killed worker stays a zombie of init only briefly; check its state.
        try:
            if open(f"/proc/{child}/stat").read().split()[2] == "Z":
                return
        except (FileNotFoundError, ProcessLookupError):  # it exited meanwhile
            return
        time.sleep(.05)
    raise AssertionError("worker outlived its proxy process")


def test_action_reports_cross_the_worker_boundary():
    sim = worker("PairPoseToy")
    try:
        sim.start("left/move", {"x": .7, "y": -.5})
        assert sim.goals["left/move"]["feedback"]["x"] == pytest.approx(.6)
        sim.step(sim.state()[0])
        sim.end("left/move", "canceled")
        report = sim.goals["left/move"]
        assert report["status"] == "aborted" and report["result"]["message"] == "canceled"
        assert report["commands"]["left"] == pytest.approx([.6, -.5])
    finally:
        sim.close()
