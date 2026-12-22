"""Spectator queues during stepping and final frame delivery at shutdown."""
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from kinex_sim_runtime import conversions as conv, publishing
from kinex_sim_runtime.devices import Camera
from kinex_sim_runtime.publishing import Spectator
from kinex_sim_runtime.sim_node import SimNode

from kinex_sim.recording import finalize
from kinex_sim.runtime.world import WorldRuntime
from tests.toy_backend import ToyBackend


def frame(*_):
    return np.zeros((2, 2, 3), dtype=np.uint8)


def test_camera_reuses_one_capture_per_world_tick():
    captures = []
    camera = Camera.__new__(Camera)
    camera.spec, camera.frame, camera.latest = SimpleNamespace(source='top'), 'camera_top/base', None
    camera.node = SimpleNamespace(sim=SimpleNamespace(render=lambda source: captures.append(source) or frame()))
    image = camera.render(conv.stamp(1.))
    for _ in range(10):
        assert camera.render(conv.stamp(1.)) is image
    assert captures == ['top'] and image.header.frame_id == 'camera_top/base'
    camera.render(conv.stamp(1.1))
    assert len(captures) == 2


def test_slow_writer_keeps_only_latest_pending_frame():
    spectator = Spectator.__new__(Spectator)
    spectator.view, spectator.frame = SimpleNamespace(name='overview', width=2, height=2), 'spectator_overview'
    spectator._lock, spectator._pending = threading.Lock(), None
    spectator._ready = SimpleNamespace(trigger=lambda: None)
    entered, release = threading.Event(), threading.Event()
    published = []

    def publish(image):
        if not entered.is_set():
            entered.set()
            assert release.wait(5.)
        published.append(conv.seconds(image.header.stamp))

    spectator.info = SimpleNamespace(publish=lambda _: None)
    spectator.image = SimpleNamespace(publish=publish)
    sim = SimpleNamespace(spectator_intrinsics=lambda _: (1., 1., .5, .5))
    spectator.submit(conv.stamp(0.), sim, frame())
    writer = threading.Thread(target=spectator._flush)
    writer.start()
    try:
        assert entered.wait(5.)
        # A blocked DDS write must not prevent the owner from submitting frames.
        for t in range(1, 101):
            spectator.submit(conv.stamp(float(t)), sim, frame())
        assert conv.seconds(spectator._pending[1].header.stamp) == 100.
    finally:
        release.set()
        writer.join(timeout=5.)
    assert not writer.is_alive()
    spectator._flush()
    assert published == [0., 100.]


def test_final_waits_for_a_sample_already_on_the_grid(monkeypatch):
    calls = []
    publisher = publishing.ObservationPublisher.__new__(publishing.ObservationPublisher)
    publisher.node = SimpleNamespace(world=SimpleNamespace(time_s=1.))
    publisher.spectators = [SimpleNamespace(_flush=lambda: calls.append("flush"))]
    publisher.sync = True
    publisher.sampled_ns, publisher.acknowledged_ns = 1_000_000_000, 900_000_000

    def delayed_ack(_):
        calls.append("wait")
        publisher._acknowledged(SimpleNamespace(clock=conv.stamp(1.)))

    monkeypatch.setattr(publishing, "time", SimpleNamespace(sleep=delayed_ack, monotonic=lambda: 0.))
    publisher.final()
    assert calls == ["flush", "wait"]
    assert publisher.acknowledged_ns == publisher.sampled_ns


@pytest.mark.parametrize("on_grid", [True, False])
def test_final_times_out_only_for_an_unacknowledged_synchronous_frame(on_grid):
    publisher = publishing.ObservationPublisher.__new__(publishing.ObservationPublisher)
    publisher.node = SimpleNamespace(world=SimpleNamespace(time_s=1.))
    publisher.spectators = [SimpleNamespace(_flush=lambda: None)]
    publisher.sync = True
    publisher.sampled_ns = 1_000_000_000 if on_grid else 900_000_000
    publisher.acknowledged_ns = 900_000_000
    samples = []

    def sample(stamp):
        publisher.sampled_ns = publishing.stamp_ns(stamp)
        samples.append(publisher.sampled_ns)

    publisher._sample = sample
    with pytest.raises(publishing.FinalFrameTimeout, match="1000000000 ns"):
        publisher.final(timeout_s=0.)
    publisher.sync = False
    publisher.final(timeout_s=0.)
    publisher.sync = True
    publisher.acknowledged_ns = publisher.sampled_ns
    publisher.final(timeout_s=0.)
    assert samples == ([] if on_grid else [1_000_000_000])


def test_final_timeout_fails_the_recording_and_preserves_native_evaluation(tmp_path, monkeypatch):
    class EvaluatedToy(ToyBackend):
        finalizes = True

        def finalize(self):
            self.success = True

    def timeout():
        raise publishing.FinalFrameTimeout("missing final frame")

    monkeypatch.setenv("KINEX_SIM_RUN_DIR", str(tmp_path))
    errors = []
    node = SimpleNamespace(observations=SimpleNamespace(final=timeout),
                           get_logger=lambda: SimpleNamespace(error=errors.append))
    world = WorldRuntime(EvaluatedToy(), "stepped", lambda: None, final=lambda: SimNode._final(node))
    world.close()
    episode = json.loads((tmp_path / "episode-results.jsonl").read_text())
    assert episode["reason"] == "stopped" and episode["final_checked"] and episode["success"]
    assert "error" not in episode and errors == ["missing final frame"]

    # The recorder can still exit cleanly after the world stopped waiting for the last frame.
    metadata = tmp_path / "recording.json"
    metadata.write_text('{"state":"complete"}')
    run = {"run_file": str(tmp_path / "run.json"), "recording_dir": str(tmp_path)}
    finalize(run, 0)
    assert run["recording_state"] == "failed" and run["error"] == "missing final frame"
    assert json.loads(metadata.read_text()) == {"state": "failed", "error": run["error"]}
