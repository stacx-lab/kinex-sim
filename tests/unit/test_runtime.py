"""Backend conformance and shared timing without ROS, MuJoCo or ABC."""
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
from types import SimpleNamespace

import pytest

from kinex_sim.core import CommandError
from kinex_sim.core.worker import WorkerError, WorkerLost
from tests.toy_backend import PairPoseToy, ToyBackend
from kinex_sim.runtime.waits import ENDED
from kinex_sim.runtime.world import WorldRuntime





def world(mode="stepped", max_steps=None, backend=ToyBackend, task="toy", early_stop=False, **kwargs):
    published = []
    sim = backend(max_steps, early_stop)
    sim.load(task, 0)
    runtime = WorldRuntime(sim, mode, lambda: published.append(sim.steps), early_stop, **kwargs)
    return runtime, published


def wait(runtime, duration):
    """Admit a world wait of duration on the owner thread; the future completes with its result and how long it
    waited as waited_s."""
    result = Future()

    def admit():
        start = runtime.time_s
        runtime.wait(duration, lambda done: result.set_result(SimpleNamespace(
            **vars(done), waited_s=done.time_s - start)))
    runtime.submit(admit).add_done_callback(lambda admitted: admitted.exception() and result.set_exception(admitted.exception()))
    return result


def finish(runtime):
    runtime.drain()
    while runtime.tick():
        pass


@pytest.mark.parametrize("duration", [-1., float("nan"), -float("inf")])
def test_bad_wait_does_not_step(duration):
    runtime, _ = world()
    future = wait(runtime, duration)
    finish(runtime)
    with pytest.raises(ValueError, match="seconds"):
        future.result()
    assert runtime.steps == 0


@pytest.mark.parametrize("duration", [float("inf"), 1e308])
def test_a_wait_without_end_returns_at_once_while_no_goal_executes(duration):
    """Infinite seconds wait for a goal's end alone: with none executing, nothing would end the wait."""
    runtime, _ = world()
    future = wait(runtime, duration)
    finish(runtime)
    assert future.result().success and runtime.steps == 0


def test_zero_rounding_and_sequential_waits():
    runtime, published = world()
    zero = wait(runtime, 0.)  # nothing left to wait for: an observation barrier
    runtime.drain()
    assert zero.result().success and zero.result().waited_s == 0 and runtime.steps == 0
    first = wait(runtime, 0.21)
    second = wait(runtime, 0.1)
    runtime.drain()
    with pytest.raises(ValueError, match="sequential"):
        second.result()
    runtime.tick()
    runtime.tick()
    assert not first.done()
    runtime.tick()
    assert first.result().waited_s == pytest.approx(.3)
    assert published[-1] == 3  # completion follows observation publication
    assert not runtime.tick()


def test_a_wait_computed_from_the_worlds_own_time_is_due_on_its_step():
    """A loop of deadlines a control period apart takes one step a tick, whatever floating point adds."""
    runtime, _ = world()
    for tick in range(1, 40):
        done = Future()
        runtime.wait(tick * .1 - runtime.time_s, done.set_result)
        finish(runtime)
        assert done.result().success and runtime.steps == tick


def test_wait_completion_after_publication():
    runtime, published = world()
    future = wait(runtime, .1)
    future.add_done_callback(lambda _: published.append("completed"))
    finish(runtime)
    assert published == [1, "completed"]


def test_terminal_tick_completes_a_due_wait_and_fails_an_unfinished_one():
    runtime, _ = world(max_steps=2)
    early = wait(runtime, .1)
    finish(runtime)
    due = wait(runtime, .1)
    finish(runtime)
    assert early.result().message == "ok"
    assert due.result().success and due.result().message == f"ok; {ENDED}"
    assert not runtime.tick()
    with pytest.raises(CommandError):
        runtime.commands.set_group("finger", [0.])
    zero = wait(runtime, 0.)
    future = wait(runtime, .1)
    runtime.drain()
    assert zero.result().success and zero.result().message == f"ok; {ENDED}"
    assert not future.result().success and future.result().message == ENDED
    runtime, _ = world(max_steps=2)
    late = wait(runtime, .3)
    finish(runtime)
    assert not late.result().success and late.result().waited_s == pytest.approx(.2)
    assert late.result().message == ENDED


@pytest.mark.parametrize("task, early_stop, max_steps, end_step", [
    ("succeeds", True, 5, 2),
    ("succeeds", True, 2, 2),  # its first success on the limit's own step
    ("succeeds", False, 3, 3),  # a run without early stop goes on after success
    ("stumbles", True, 5, 2),  # a stop of the backend's own
    ("stumbles", False, 3, 3),
])
def test_a_wait_reply_says_only_that_the_episode_ended(task, early_stop, max_steps, end_step):
    runtime, _ = world(max_steps=max_steps, task=task, early_stop=early_stop)
    pending = wait(runtime, 1.)
    finish(runtime)
    assert runtime.steps == end_step
    assert not pending.result().success and pending.result().message == ENDED


@pytest.mark.parametrize("task, early_stop, reason, cause, first_success_step", [
    ("succeeds", True, "success", None, 2),
    ("succeeds", False, "timeout", None, 2),  # the step at which an early-stop run would have ended
    ("stumbles", True, "failure", "toy_stumbled", None),
    ("stumbles", False, "timeout", None, None),
])
def test_records_say_why_the_episode_ended(tmp_path, monkeypatch, task, early_stop, reason, cause, first_success_step):
    monkeypatch.setenv('KINEX_SIM_RUN_DIR', str(tmp_path))
    runtime, _ = world(max_steps=4, task=task, early_stop=early_stop)
    wait(runtime, 1.)
    finish(runtime)
    runtime.close()
    outcome, = records(tmp_path)
    assert (outcome['reason'], outcome.get('cause'), outcome['first_success_step'], outcome['early_stop']) == (
        reason, cause, first_success_step, early_stop)


class FinalizedToy(ToyBackend):
    """A toy whose native evaluator's final check finds the task done."""
    finalizes = True

    def finalize(self):
        self.success, self.reward = True, 1.


@pytest.mark.parametrize("backend, stopped_at_end", [(FinalizedToy, False), (ToyBackend, False),
                                                     (FinalizedToy, True)])
def test_a_stopped_episode_gets_the_backends_final_check(tmp_path, monkeypatch, backend, stopped_at_end):
    monkeypatch.setenv('KINEX_SIM_RUN_DIR', str(tmp_path))
    runtime, _ = world(max_steps=2 if stopped_at_end else None, backend=backend)
    wait(runtime, 1. if stopped_at_end else .05)
    finish(runtime)
    runtime.close()
    outcome, = records(tmp_path)
    # Only an episode stopped before it ended is checked, by a backend that has a final check; one that ended keeps
    # its own verdict.
    checked = backend is FinalizedToy and not stopped_at_end
    assert (outcome['final_checked'], outcome['success'], outcome['reason']) == (
        checked, checked, 'timeout' if stopped_at_end else 'stopped')


def replied(runtime, duration):
    """A world wait as the world node admits it: its reply names the commands refused since the previous one."""
    return wait(runtime, duration)


def refuse(runtime, endpoint, reason, times=1):
    for _ in range(times):
        runtime.submit(lambda: runtime.refuse(endpoint, CommandError(reason)))


def test_a_wait_reply_names_the_commands_refused_since_the_previous_reply():
    runtime, _ = world()
    plain = replied(runtime, 0.)
    refuse(runtime, "/arm/joint_target", "arm_joint1=9.0000 outside [-1.0000, 1.0000]", times=2)
    refuse(runtime, "/finger/target", "finger target has non-finite values")
    named = replied(runtime, .1)
    finish(runtime)
    assert plain.result().message == "ok"
    # Refusals not yet reported end a wait at once, before it steps: waited 0 s, nothing charged.
    assert not named.result().success and (named.result().waited_s, runtime.time_s) == (0., 0.)
    assert named.result().message == (
        "ended early by a refused command; refused since the previous wait reply: /arm/joint_target: "
        "arm_joint1=9.0000 outside [-1.0000, 1.0000] (2 commands); /finger/target: finger target has non-finite values")
    again = replied(runtime, 0.)
    runtime.drain()
    assert again.result().message == "ok"  # named once
    for kind in range(7):
        refuse(runtime, f"/device{kind}/target", "device target has non-finite values", times=kind + 1)
    many = replied(runtime, 0.)
    runtime.drain()
    message = many.result().message
    assert "/device4/target" in message and "/device5/target" not in message
    assert message.endswith("(5 commands); and 13 more")  # devices 5 and 6: 6 + 7 commands


def test_only_a_stepped_world_has_an_episode_budget():
    """Kinex's world budget [used_s, max_s]: in stepped mode the control steps taken and the step limit times the
    control period, max_s inf without a limit; realtime has none, so both are NaN."""
    import math
    runtime, _ = world(max_steps=3)
    assert runtime.budget() == (0., pytest.approx(.3))
    wait(runtime, .2)
    finish(runtime)
    assert runtime.budget() == (pytest.approx(.2), pytest.approx(.3))
    wait(runtime, 1.)
    finish(runtime)
    assert runtime.budget() == (pytest.approx(.3), pytest.approx(.3))  # at the horizon: all of it used
    unbounded, _ = world()
    assert unbounded.budget() == (0., math.inf)
    realtime, _ = world(mode="realtime", max_steps=3)
    assert all(math.isnan(value) for value in realtime.budget())


def test_a_refusal_ends_the_pending_wait_there():
    runtime, _ = world(max_steps=20)
    pending = replied(runtime, 1.)
    runtime.drain()
    runtime.tick()
    refuse(runtime, "/arm/joint_target", "trajectory start is in the past")
    finish(runtime)
    assert not pending.result().success and runtime.steps == 1 and not runtime.ended
    assert pending.result().message == ("ended early by a refused command; refused since the previous "
                                        "wait reply: /arm/joint_target: trajectory start is in the past")
    assert (pending.result().time_s, pending.result().waited_s) == (pytest.approx(.1), pytest.approx(.1))
    after = replied(runtime, .2)  # reported: the next wait runs its full duration
    finish(runtime)
    assert after.result().success and after.result().message == "ok" and runtime.steps == 3
    stopped = replied(runtime, 1.)
    runtime.drain()
    runtime.close()
    assert stopped.result().message == "runtime stopped"  # no refusal: the stop ends it


def test_realtime_runs_without_waits_and_wait_does_not_add_extra_ticks():
    now = [0.]
    runtime, _ = world("realtime", clock=lambda: now[0])
    assert runtime.tick() and not runtime.tick()
    future = wait(runtime, .2)
    runtime.drain()
    now[0] = .2
    assert runtime.tick() and runtime.tick() and not runtime.tick()
    assert future.result().waited_s == pytest.approx(.2)
    now[0] = .4
    assert runtime.tick()


def test_cross_thread_requests_and_owner_enforcement():
    runtime, _ = world()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = list(pool.map(lambda _: runtime.submit(lambda: runtime.steps), range(40)))
        pending = wait(runtime, .3)
        with pytest.raises(RuntimeError, match="owner thread"):
            pool.submit(runtime.tick).result()
    finish(runtime)
    assert [f.result() for f in futures] == [0] * 40 and pending.result().success
    assert runtime.steps == 3
    runtime.close()
    assert runtime.sim.closed
    with pytest.raises(RuntimeError, match="closed"):
        runtime.submit(lambda: None).result()


def test_shutdown_resolves_pending_and_fails_queued_requests():
    runtime, _ = world()
    admitted = wait(runtime, 1.)
    runtime.drain()
    runtime.tick()
    queued = runtime.submit(lambda: None)
    runtime.close()
    assert not admitted.result().success and admitted.result().waited_s == .1
    with pytest.raises(RuntimeError, match="stopped"):
        queued.result()


def test_the_episode_is_recorded_once_when_it_ends(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv('KINEX_SIM_RUN_DIR', str(tmp_path))
    runtime, _ = world(max_steps=1)
    pending = wait(runtime, 1.)
    runtime.drain()
    assert runtime.tick()
    assert not pending.result().success
    assert not runtime.tick()
    runtime.close()  # stopping a run whose episode has ended adds no second record
    outcome, = [json.loads(line) for line in (tmp_path / 'episode-results.jsonl').read_text().splitlines()]
    assert outcome['done'] and not outcome['success']
    assert (outcome['reason'], outcome['step']) == ('timeout', 1)


def test_stopping_records_the_open_episode(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv('KINEX_SIM_RUN_DIR', str(tmp_path))
    runtime, _ = world()
    wait(runtime, .2)
    finish(runtime)
    assert not (tmp_path / 'episode-results.jsonl').exists()
    runtime.close()
    outcome, = [json.loads(line) for line in (tmp_path / 'episode-results.jsonl').read_text().splitlines()]
    assert (outcome['reason'], outcome['step'], outcome['seed'], outcome['done']) == ('stopped', 2, 0, False)


def test_operator_judge_reads_results_without_ros(tmp_path, monkeypatch):
    import json
    import os
    from kinex_sim.cli.main import main
    from kinex_sim.runs.api import judge
    from kinex_sim.runs.records import SCHEMA
    run = tmp_path / 'run.json'
    run.write_text(json.dumps({'schema': SCHEMA, 'uid': os.getuid(), 'id': 'test', 'state': 'stopped'}))
    assert judge(str(run))['state'] == 'pending'
    outcome = {'success': True, 'reward': 1., 'step': 2}
    (tmp_path / 'episode-results.jsonl').write_text(json.dumps(outcome) + '\n')
    assert judge(str(run))['episodes'] == [outcome]
    assert main(['judge', str(run), '--json']) == 0


def test_a_world_stopped_by_an_error_records_it(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv('KINEX_SIM_RUN_DIR', str(tmp_path))
    runtime, _ = world()
    pending = wait(runtime, 1.)
    runtime.drain()
    runtime.close(error="WorkerError: native worker exited (exit -9)")
    assert pending.result().message == "runtime stopped"  # all a worker sees
    outcome, = [json.loads(line) for line in (tmp_path / 'episode-results.jsonl').read_text().splitlines()]
    assert (outcome['reason'], outcome['error']) == ('stopped', "WorkerError: native worker exited (exit -9)")


class MeasuredToy(ToyBackend):
    """A backend with its own measure of the episode, which fails once the position goes negative."""
    measured = 0

    def measures(self):
        self.measured += 1
        if self.position.min() < 0:
            raise RuntimeError("cannot measure a negative position")
        return {"progress": self.steps / 4}


def records(folder):
    import json
    return [json.loads(line) for line in (folder / 'episode-results.jsonl').read_text().splitlines()]


def test_records_add_a_backends_measures(tmp_path, monkeypatch):
    monkeypatch.setenv('KINEX_SIM_RUN_DIR', str(tmp_path))
    runtime, _ = world(max_steps=1, backend=MeasuredToy)
    wait(runtime, .1)
    finish(runtime)
    runtime.close()
    outcome, = records(tmp_path)
    assert (outcome['reason'], outcome['progress'], runtime.sim.measured) == ('timeout', .25, 1)


def test_a_world_stopped_by_an_error_records_no_measures(tmp_path, monkeypatch):
    monkeypatch.setenv('KINEX_SIM_RUN_DIR', str(tmp_path))
    runtime, _ = world(backend=MeasuredToy)
    runtime.close(error="WorkerError: native worker exited (exit -9)")
    outcome, = records(tmp_path)
    assert 'progress' not in outcome and runtime.sim.measured == 0  # the error may have broken the backend
    assert outcome['error'] == "WorkerError: native worker exited (exit -9)"


def test_a_step_that_fails_ends_the_episode_and_the_world_goes_on_answering(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('KINEX_SIM_RUN_DIR', str(tmp_path))
    runtime, published = world(backend=MeasuredToy, task="fails")
    pending = wait(runtime, 1.)
    finish(runtime)
    assert runtime.steps == 1 and published == [1]  # the failed step publishes nothing
    assert not pending.result().success and pending.result().waited_s == pytest.approx(.1)
    assert pending.result().message == ENDED
    zero, later = wait(runtime, 0.), wait(runtime, .1)
    runtime.drain()
    assert zero.result().message == f"ok; {ENDED}"
    assert later.result().message == ENDED
    with pytest.raises(CommandError):
        runtime.commands.set_group("finger", [0.])
    runtime.close()  # stopping adds no second record
    outcome, = records(tmp_path)
    assert (outcome['reason'], outcome['done'], outcome['step']) == ('error', True, 1)
    assert outcome['error'] == "FloatingPointError: the toy's physics failed"
    assert 'progress' not in outcome and runtime.sim.measured == 0  # the failure may have broken the backend
    assert "Traceback" in capsys.readouterr().err


def test_a_failed_step_in_a_worker_names_the_native_exception_in_the_record(tmp_path, monkeypatch):
    monkeypatch.setenv('KINEX_SIM_RUN_DIR', str(tmp_path))
    class Native(ToyBackend):
        def step(self, action):
            raise WorkerError("native AssertionError: the base's orientation is not a unit quaternion")
    runtime, _ = world(backend=Native)
    pending = wait(runtime, .1)
    finish(runtime)
    assert pending.result().message == ENDED
    outcome, = records(tmp_path)
    assert outcome['error'] == "WorkerError: native AssertionError: the base's orientation is not a unit quaternion"


def test_a_lost_worker_is_no_failed_step(tmp_path, monkeypatch):
    """It stops the world, whose record names the exit, also while a goal executes."""
    monkeypatch.setenv('KINEX_SIM_RUN_DIR', str(tmp_path))
    class Lost(PairPoseToy):
        def step(self, action):
            raise WorkerLost("native worker exited (exit -9)")
    runtime, _ = world(backend=Lost)
    runtime.start("left/move", {"x": .7, "y": -.5}, lambda *_: None, lambda _: None)
    wait(runtime, .1)
    runtime.drain()
    with pytest.raises(WorkerLost, match="exit -9"):
        runtime.tick()
    assert not runtime.ended and not (tmp_path / 'episode-results.jsonl').exists()


def test_a_worker_found_lost_by_a_request_stops_the_world():
    runtime, _ = world()

    def lost():
        raise WorkerLost("native worker exited (exit -9)")
    request = runtime.submit(lost)
    with pytest.raises(WorkerLost):
        runtime.drain()
    assert isinstance(request.exception(), WorkerLost)


class CheckedToy(MeasuredToy):
    """A backend with a final check, in which, or in its measures, a second signal can arrive."""
    finalizes = True
    signalled = None

    def finalize(self):
        self.interrupt("finalize")

    def measures(self):
        self.interrupt("measures")
        return super().measures()

    def interrupt(self, where):
        if where == self.signalled:
            raise KeyboardInterrupt


@pytest.mark.parametrize("signalled,checked", [("finalize", False), ("measures", True)])
def test_a_second_signal_while_the_world_closes_keeps_the_record(tmp_path, monkeypatch, signalled, checked):
    monkeypatch.setenv('KINEX_SIM_RUN_DIR', str(tmp_path))
    runtime, _ = world(backend=CheckedToy, task="succeeds")
    wait(runtime, .2)
    finish(runtime)
    runtime.sim.signalled = signalled
    with contextlib.suppress(KeyboardInterrupt):
        runtime.close()
    outcome, = records(tmp_path)
    assert (outcome['reason'], outcome['success'], outcome['final_checked']) == ('stopped', True, checked)
    assert runtime.sim.closed


def test_a_measure_that_fails_is_the_records_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('KINEX_SIM_RUN_DIR', str(tmp_path))
    runtime, _ = world(backend=MeasuredToy)
    runtime.sim.position[:] = -1.
    runtime.close()
    outcome, = records(tmp_path)
    assert outcome['reason'] == 'stopped' and 'progress' not in outcome
    assert outcome['error'] == "measures: RuntimeError: cannot measure a negative position"
    assert "Traceback" in capsys.readouterr().err and runtime.sim.closed


def test_a_held_world_takes_no_step_until_released():
    """A synchronous recording holds the world until the recorder has every spectator frame sampled so far."""
    hold = [True]
    runtime, published = world(held=lambda: hold[0])
    pending = wait(runtime, .1)
    runtime.drain()
    assert not runtime.tick() and not pending.done() and runtime.time_s == 0.
    hold[0] = False
    assert runtime.tick() and pending.result().success and runtime.steps == 1


@pytest.mark.parametrize("task,stopped,finals", [("toy", False, 1), ("toy", True, 1), ("fails", False, 0)])
def test_the_final_state_is_published_when_the_episode_ends_or_stops(task, stopped, finals):
    """A recording's final frame: once at the episode's end, or when the world stops an open episode; never after a
    failed step, whose backend may be broken."""
    calls = []
    runtime, _ = world(task=task, max_steps=None if stopped else 2, final=lambda: calls.append(runtime.steps))
    wait(runtime, .2 if stopped else 1.)
    finish(runtime)
    runtime.close()
    assert len(calls) == finals
    if finals:
        assert calls == [2]
