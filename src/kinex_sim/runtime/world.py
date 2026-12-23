"""Main-thread episode execution, request admission and observation ordering."""
from concurrent.futures import Future
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import traceback

from kinex_sim.core import CommandBuffer
from kinex_sim.core.worker import WorkerLost
from .waits import ENDED, WaitScheduler, control_steps

# Why a wait with time left ends at once: a refusal its reply must name. The rest of the wait is never stepped, so a
# stepped run never charges it.
REFUSED = "ended early by a refused command"

# A wait's reply names at most this many kinds of refused command (endpoint and reason), then counts the rest.
REFUSALS_LISTED = 5


class WorldRuntime:
    """Run the one episode a backend has loaded; publish() runs on the same owner thread.

    submit() is the only cross-thread entry point: queued functions run on the
    owner thread between steps, so callback threads never touch native state.
    mode: a stepped world steps only while a wait is pending; a realtime one steps on, as fast as its simulator runs.
    early_stop: the backend was created to end the episode where its simulator's evaluator does, such as at a
    success or a task failure; otherwise only its step limit ends it.
    held: while it returns true, the world takes no step, as a synchronous recording holds it until the recorder
    has every spectator frame sampled so far. final: publishes the state the episode ends in, once it has ended or
    the world stops, as a recording's final frame does.
    A world stopped before its episode ended has a backend with a native final check (finalizes) make it on the
    state the episode is left in (finalize()), as upstream does at the step limit, before the record.
    """
    def __init__(self, sim, mode, publish, early_stop=False, held=None, final=None):
        self.sim, self.mode, self.publish, self.early_stop = sim, mode, publish, early_stop
        self.held, self.final = held, final
        self.final_checked = False
        self.stopping = self.interrupted = False  # stop()
        self.ended = False  # whether the episode has ended; only its record says why
        self._owner = threading.get_ident()
        self._requests = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._closed = False
        self._judged = False
        self.time_s, self.steps = sim.time_s, sim.steps
        # The step at which the backend first reported success: where an early-stop run ends at a success, so a
        # run without early stop also records it.
        self.first_success_step = None
        self.commands = CommandBuffer(sim.layout, sim.state()[0])
        self.waits = WaitScheduler()
        self.refused = {}  # (endpoint, reason) -> commands refused since the last wait reply
        self.finished = False  # whether a goal has ended since the last wait reply
        self.goals = {}  # operation -> (complete, feedback) of the goal a backend's action is executing

    def stop(self):
        """A signal to stop: the first is read between ticks, the second interrupts what runs. Owner thread."""
        if self.stopping and not self.interrupted:
            self.interrupted = True
            raise KeyboardInterrupt
        self.stopping = True

    def _assert_owner(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("native simulator access must stay on its owner thread")

    def submit(self, request):
        """Run request() on the owner thread; the future carries its result."""
        future = Future()
        with self._lock:
            if self._closed:
                future.set_exception(RuntimeError("runtime is closed"))
            else:
                self._requests.put((request, future))
        return future

    def refuse(self, endpoint, reason):
        """A device refused a command published on endpoint: the pending wait ends now, and its reply, or the next
        wait's, names the refusal. Owner thread."""
        self._assert_owner()
        key = (endpoint, str(reason))
        self.refused[key] = self.refused.get(key, 0) + 1
        self.waits.interrupt(self.time_s, REFUSED)

    def wait(self, seconds, complete):
        """Admit the world's wait, for seconds of world time; complete receives its WaitResult, which names the
        commands refused since the previous one. A goal's end ends the wait, as a refusal does, and one admitted
        while either awaits its reply ends at once (WaitScheduler.admit). So does one for infinite seconds while
        no goal executes: nothing would end it. Owner thread."""
        self._assert_owner()
        endless = control_steps(seconds, self.sim.period) == math.inf
        at_once = ((False, REFUSED) if self.refused else
                   (True, "ok") if self.finished or endless and not self.goals else None)
        self.waits.admit(seconds, self.time_s, self.steps, self.sim.period, self.ended,
                         lambda result: complete(self._reply(result)), at_once)

    def start(self, operation, goal, complete, feedback):
        """Start a goal of one of the backend's actions (SimulatorBackend), given as its Goal's fields, in place of
        the operation's active one and of other actions' goals that command its groups: feedback(fields) with the
        Feedback it gives, complete(status, result fields) once it ends. Owner thread."""
        self._assert_owner()
        self.end(operation, "replaced by a newer goal")
        self.goals[operation] = complete, feedback
        self.sim.start(operation, goal)
        for group in self.sim.goals[operation]["commands"]:
            for other in [other for other in self.goals if other != operation and group in self.sim.goals[other]["commands"]]:
                self.end(other, "replaced by a newer goal", group)
        if self.ended:
            self.sim.end(operation, ENDED)
        self._follow([operation])
        self._settle_wait()

    def _follow(self, operations, keep=None):
        """Take what the backend's goals of operations command as their groups' commands, but for the group keep,
        and deliver their feedback and ends."""
        for operation in list(operations):
            (complete, feedback), goal = self.goals[operation], self.sim.goals[operation]
            for group, values in goal["commands"].items():
                if group != keep:
                    self.commands.take(group, values)
            if goal["status"]:
                del self.goals[operation]
                complete(goal["status"], goal["result"])
                self.finished = True
            elif goal["feedback"]:
                feedback(goal["feedback"])

    def _settle_wait(self):
        # The reply consumes every finished goal id. Settle once all ends on this step are known.
        self.waits.settle(self.time_s, self.steps, self.ended, goal_finished=self.finished)

    def end(self, operation, reason, keep=None):
        """End an operation's active goal, if it has one: its groups take the commands the backend leaves them,
        but for the group keep. Owner thread."""
        if operation in self.goals:
            self.sim.end(operation, reason)
            self._follow([operation], keep)
            if not self.ended:  # between steps, e.g. a cancellation. _end finishes all remaining goals together.
                self._settle_wait()

    def release(self, group, reason):
        """End the goals that command a group, whose command another now gives. Owner thread."""
        for operation in [operation for operation in self.goals if group in self.sim.goals[operation]["commands"]]:
            self.end(operation, reason, group)

    def hold(self, group):
        """Stop a command group where it is, as its device's stop does: a base at zero velocity, a pose group that
        takes only pose targets at its measured tip pose, any other group at its measured positions (a gripper or
        a keep_target group keeps its applied target instead). The goals that command it end. Owner thread."""
        self._assert_owner()
        self.release(group, "stopped")
        spec = next(g for g in self.sim.layout.groups if g.name == group)
        if spec.velocity:
            values = [0.] * len(spec.indices)
        elif spec.pose_control:
            values = self.sim.tip_pose(group)
        else:
            values = self.sim.state()[0][list(spec.indices)]
        self.commands.stop(group, values)

    def budget(self):
        """The episode budget in seconds of world time, Kinex's [used_s, max_s]: in stepped mode the control steps
        taken and the step limit that ends the episode (inf without one). Realtime has no budget, since world time
        passes whether or not the agent spends it: NaN for both. Owner thread."""
        self._assert_owner()
        if self.mode != "stepped":
            return math.nan, math.nan
        limit = self.sim.max_steps
        return self.steps * self.sim.period, limit * self.sim.period if limit else math.inf

    def _reply(self, result):
        """A wait's result with the commands refused since the previous reply added to its message: a client
        publishing commands on topics learns of a refusal no other way."""
        self.finished = False
        if not self.refused:
            return result
        refused, self.refused = list(self.refused.items()), {}
        named = [f"{endpoint}: {reason}" + (f" ({count} commands)" if count > 1 else "")
                 for (endpoint, reason), count in refused[:REFUSALS_LISTED]]
        rest = sum(count for _, count in refused[REFUSALS_LISTED:])
        if rest:
            named.append(f"and {rest} more")
        return replace(result, message=f"{result.message}; refused since the previous wait reply: " + "; ".join(named))

    def drain(self, timeout=0.):
        self._assert_owner()
        try:
            item = self._requests.get(timeout=timeout) if timeout else self._requests.get_nowait()
        except queue.Empty:
            return
        # Bound admission work so a request flood cannot starve the physics loop.
        for index in range(64):
            request, future = item
            try:
                future.set_result(request())
            except Exception as error:
                future.set_exception(error)
                if isinstance(error, WorkerLost):
                    raise
            if index == 63:
                return
            try:
                item = self._requests.get_nowait()
            except queue.Empty:
                return

    def tick(self):
        self._assert_owner()
        if (self.ended or self.mode == "stepped" and not self.waits.pending
                or self.held is not None and self.held()):
            return False
        # Only trajectory-following backends need a second sample for the step's mean velocities.
        start = self.time_s if self.sim.follows_trajectories else None
        action = self.commands.action(self.time_s + self.sim.period, start)
        poses = self.commands.poses()  # pose groups' tip targets for the same step
        rates = {"rates": self.commands.rates()} if start is not None else {}
        try:
            if poses:
                self.sim.step(action, poses, **rates)
            else:
                self.sim.step(action, **rates)
        except Exception as failure:
            if self.interrupted:
                raise KeyboardInterrupt from failure  # native code turned the interrupt into an error of its own
            if isinstance(failure, WorkerLost):
                raise
            # A step that fails, as BEHAVIOR's physics can when the robot is driven into furniture, ends the episode;
            # the world goes on answering.
            print("episode ended by an error:", file=sys.stderr, flush=True)
            traceback.print_exc()
            self._end("error", f"{type(failure).__name__}: {failure}"[:500])
        else:
            self.time_s, self.steps = self.sim.time_s, self.sim.steps
            if self.sim.success and self.first_success_step is None:
                self.first_success_step = self.steps
            self.publish()
            self._follow(self.goals)
            if self.sim.done:
                reason, cause = self._reason()
                self._end(reason, cause=cause)
        # Publications precede completion, including a successful terminal tick.
        self._settle_wait()
        return True

    def _reason(self):
        """Why a backend that reports done ended the episode: the stop it names, a success in an early-stop run,
        or its step limit."""
        return self.sim.stop or ("success" if self.early_stop and self.sim.success else "timeout", None)

    def _end(self, reason, error=None, cause=None):
        self.commands.close()
        self.ended = True
        for operation in list(self.goals):
            self.end(operation, ENDED)
        if self.final is not None and reason != "error":
            self.final()  # the state the episode ended in, before its record
        self._record_terminal(reason, error=error, cause=cause)

    def _outcome(self, reason):
        return {"task": self.sim.task, "seed": self.sim.seed,
                "step": self.steps, "time_s": self.time_s, "reward": self.sim.reward,
                "success": bool(self.sim.success), "first_success_step": self.first_success_step,
                "done": self.ended, "early_stop": self.early_stop, "reason": reason,
                "final_checked": self.final_checked}

    def _record_terminal(self, reason, *, error=None, cause=None):
        if self._judged:
            return
        self._judged = True
        result = self._outcome(reason)
        if cause is not None:
            result["cause"] = cause
        if error is None and not self.interrupted:
            # The backend's own measures (BEHAVIOR: q_score). A world stopped by an error or a second signal records
            # none, since either may have broken the backend; a measure that fails is the record's error.
            try:
                result.update(self.sim.measures())
            except BaseException as failure:  # a second signal too: the record is still written
                traceback.print_exc()
                error = f"measures: {type(failure).__name__}: {failure}"[:500]
        if error:
            result["error"] = error
        folder = os.environ.get("KINEX_SIM_RUN_DIR")
        if folder:
            with (Path(folder) / "episode-results.jsonl").open("a") as stream:
                stream.write(json.dumps(result, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        print("episode terminal: " + json.dumps(result), flush=True)

    def idle_s(self):
        """How long a world that took no step waits for a request."""
        if not self.ended and self.held is not None and self.waits.pending and self.held():
            return 0.002  # the recorder's acknowledgement arrives on the executor
        return 0.05

    def close(self, error=None):
        """Stop: interrupt the pending wait, fail queued requests and record the open episode as stopped (with the
        error that stopped the world, if one did)."""
        self._assert_owner()
        with self._lock:
            self._closed = True
        self.waits.interrupt(self.time_s, "runtime stopped")
        while True:
            try:
                _, future = self._requests.get_nowait()
            except queue.Empty:
                break
            future.set_exception(RuntimeError("runtime stopped"))
        try:
            if error is None and not self.interrupted and not self.ended:
                if self.final is not None:
                    self.final()  # the state the stopped episode is left in
                if self.sim.finalizes:
                    self.sim.finalize()
                    self.final_checked = True
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"[:500]
            raise
        finally:
            self._record_terminal("stopped", error=error)
            self.commands.close()
            self.sim.close()
