"""World services and device endpoints against a synthetic backend."""
import json
import signal
import time

import numpy as np
import pytest
from custom_interfaces.srv import Wait
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from std_srvs.srv import Trigger
from kinex_sim.clients import WorldClockClient
from kinex_sim.runtime.waits import ENDED
from kinex_sim_runtime.devices import STREAM_QOS
from tests.ros.support import Graph, seconds



@pytest.fixture
def stepped(tmp_path):
    graph = Graph(tmp_path)
    yield graph
    graph.close()


def ticks(graph):
    return round(seconds(graph.last["clock"].clock) / .1)


def budget(graph):
    """world/now's (used_s, max_s): the episode's budget in seconds of world time."""
    now = graph.now()
    return now.used_s, now.max_s


def test_the_run_log_states_the_task_description(tmp_path):
    """The world logs the task description as one line, which `kinex-sim describe` reads back."""
    from kinex_sim.runtime.description import stated
    graph = Graph(tmp_path, task="succeeds")
    try:
        graph.logs[0].flush()
        # Its instructions, and the episode the world initialized: stepped, with no step limit and no recording.
        assert stated(graph.logs[0].name) == {
            "task": "succeeds", "seed": 0, "instruction": "Move the toy's axes (succeeds, seed 0).",
            "episode": {"execution_mode": "stepped", "period_s": .1, "max_steps": None, "early_stop": False,
                        "configuration": None, "scene": {}, "initialization": {}, "recording": None}}
    finally:
        graph.close()


def test_now_reports_time_and_a_stepped_episodes_budget(tmp_path):
    """Kinex's world budget: the control steps taken and the step limit, times the 0.1 s control period."""
    graph = Graph(tmp_path, max_steps=3)
    try:
        assert (graph.now().time_s, *budget(graph)) == (0., 0., pytest.approx(.3))
        assert graph.wait(.2).success
        assert (graph.now().time_s, *budget(graph)) == (pytest.approx(.2), pytest.approx(.2), pytest.approx(.3))
        graph.wait(1.)
        assert budget(graph) == (pytest.approx(.3), pytest.approx(.3))
    finally:
        graph.close()


def test_stepped_pause_validation_and_rounding(stepped):
    graph = stepped
    result = graph.wait(0.)
    assert result.success and result.waited_s == 0 and result.time_s == 0
    pub = graph.node.create_publisher(Float64, "finger/target", 1)
    graph.until(lambda: pub.get_subscription_count() > 0)
    pub.publish(Float64(data=-.5))
    graph.spin(.3)
    assert ticks(graph) == 0  # commands do not step the world
    for duration in (-1., float("nan")):
        assert not graph.wait(duration).success
    assert graph.wait(None).success and ticks(graph) == 0  # without end, and no goal to end it: at once
    result = graph.wait(.21)
    assert result.success and result.waited_s == pytest.approx(.3)
    graph.until(lambda: ticks(graph) == 3)
    graph.spin(.3)
    assert ticks(graph) == 3 and seconds(graph.last["clock"].clock) == pytest.approx(.3)
    assert WorldClockClient(graph.node).wait(float(np.float32(.1)), timeout_s=5.).success  # a hair over a step
    assert graph.node.count_publishers("/clock") == 1


def test_waits_are_sequential_and_stop_ends_them(stepped):
    graph = stepped
    assert set(Wait.Request.get_fields_and_field_types()) == {"seconds"}
    pending = graph.wait_client.call_async(Wait.Request(seconds=1e8))
    graph.spin(.2)
    assert "sequential" in graph.wait(0.).message
    assert graph.call(graph.stop_client, Trigger.Request()).success
    graph.until(pending.done)
    assert not pending.result().success and "cancelled" in pending.result().message
    graph.spin(.1)
    stopped = ticks(graph)
    graph.spin(.2)
    assert ticks(graph) == stopped  # nothing is left advancing the stepped world
    assert graph.wait(0.).success
    assert graph.call(graph.stop_client, Trigger.Request()).success


def test_realtime_runs_autonomously(tmp_path):
    graph = Graph(tmp_path, mode="realtime")
    try:
        graph.spin(.3)
        before = ticks(graph)
        graph.spin(.3)
        assert ticks(graph) > before
        start = time.monotonic()
        result = graph.wait(.5)
        assert result.success and .5 <= result.waited_s < .8  # it ran on between the reading of its time and the wait
        assert time.monotonic() - start < 2.
    finally:
        graph.close()


def test_terminal_tick_and_runtime_unavailable(tmp_path):
    graph = Graph(tmp_path, max_steps=2)
    try:
        result = graph.wait(.2)
        assert result.success and result.waited_s == pytest.approx(.2)
        assert result.message == f"ok; {ENDED}"
        later = graph.wait(.1)
        assert not later.success and later.message == ENDED
        graph.stop(graph.owner)
        graph.until(lambda: not graph.wait_client.service_is_ready(), 15.)
        with pytest.raises(TimeoutError, match="unavailable"):
            WorldClockClient(graph.node).wait(.1, timeout_s=.2)
    finally:
        graph.close()


@pytest.mark.parametrize("task,signals", [("succeeds", 1), ("hangs", 2)])
def test_a_world_stopped_during_a_step_records_a_stopped_episode(tmp_path, monkeypatch, task, signals):
    """The first signal lets the step finish; the second ends one that does not."""
    monkeypatch.setenv("KINEX_SIM_RUN_DIR", str(tmp_path))
    graph = Graph(tmp_path, mode="realtime", backend="slow_toy", task=task)
    try:
        graph.until(lambda: "clock" in graph.last and ticks(graph) == 2)
        for _ in range(signals):
            graph.spin(.3)
            graph.owner.send_signal(signal.SIGINT)
        assert graph.owner.wait(10.) == 0
    finally:
        graph.close()
    record, = (json.loads(line) for line in (tmp_path / "episode-results.jsonl").read_text().splitlines())
    assert (record["reason"], record["success"], "error" in record) == ("stopped", True, False)
    assert record["step"] == (3 if task == "succeeds" else 2)


@pytest.mark.parametrize("task", ["succeeds", "stumbles"])
def test_an_early_stop_run_ends_without_saying_why(tmp_path, task):
    graph = Graph(tmp_path, max_steps=5, task=task, early_stop=True)
    try:
        result = graph.wait(1.)
        assert not result.success and result.waited_s == pytest.approx(.2)
        assert result.message == ENDED
    finally:
        graph.close()


def test_scene_options_reach_load_and_the_episode_record(tmp_path, monkeypatch):
    monkeypatch.setenv("KINEX_SIM_RUN_DIR", str(tmp_path))
    graph = Graph(tmp_path, backend="scene_toy", max_steps=1, scene={"layout": 4})
    try:
        assert graph.wait(.1).message == f"ok; {ENDED}"
    finally:
        graph.close()
    record, = (json.loads(line) for line in (tmp_path / "episode-results.jsonl").read_text().splitlines())
    assert record["layout"] == 4 and record["reason"] == "timeout"


def test_a_step_that_fails_ends_the_episode_and_the_world_goes_on_answering(tmp_path):
    graph = Graph(tmp_path, task="fails")
    try:
        result = graph.wait(1.)
        assert not result.success and result.waited_s == pytest.approx(.1)
        assert result.message == ENDED
        assert graph.wait(.1).message == ENDED
    finally:
        graph.close()


def test_wall_timeout_leaves_the_admitted_wait_to_stop(stepped):
    graph = stepped
    with pytest.raises(TimeoutError, match="remains pending"):
        WorldClockClient(graph.node).wait(100000., timeout_s=.2)
    graph.spin(.1)
    before = ticks(graph)
    graph.spin(.1)
    assert ticks(graph) > before
    assert graph.call(graph.stop_client, Trigger.Request()).success


def test_runtime_loss_interrupts_an_inflight_wait(tmp_path):
    graph = Graph(tmp_path, mode="realtime")
    try:
        future = graph.wait_client.call_async(Wait.Request(seconds=1e6))
        graph.spin(.2)
        assert not future.done()
        graph.stop(graph.owner)
        # Graceful stop resolves waits before DDS teardown when delivery is possible.
        # A destroyed participant cannot promise a response; client wall timeouts bound it.
        graph.until(lambda: not graph.wait_client.service_is_ready())
        if future.done():
            assert not future.result().success
    finally:
        graph.close()


def test_device_endpoints_share_the_world_node(stepped):
    graph = stepped
    states = []
    graph.node.create_subscription(JointState, "finger/joint_state", states.append, STREAM_QOS)
    pub = graph.node.create_publisher(Float64, "finger/target", 1)
    graph.until(lambda: pub.get_subscription_count() > 0)
    subscriptions = graph.node.get_subscriptions_info_by_topic("/finger/target")
    assert {s.node_name for s in subscriptions} == {"world"}
    pub.publish(Float64(data=-.5))
    graph.spin(.1)
    assert graph.wait(.1).success
    graph.until(lambda: bool(states) and list(states[-1].position) == [-.5])
    assert states[-1].name == ["finger"]


def test_no_task_judge_or_reset_interfaces(stepped):
    graph = stepped
    graph.spin(.2)
    topics = {name for name, _ in graph.node.get_topic_names_and_types()}
    assert not {"/task/status", "/task/instruction", "/joint_states", "/action"} & topics
    services = {name for name, _ in graph.node.get_service_names_and_types()}
    assert {"/world/now", "/world/wait", "/world/stop"} <= services and "/world/reset" not in services
