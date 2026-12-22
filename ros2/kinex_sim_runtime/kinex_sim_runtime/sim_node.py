"""The world node: ROS callbacks queue work; the main thread owns the simulator and publishers."""
import contextlib
import faulthandler
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
import traceback

import rclpy
from custom_interfaces.srv import Now, Wait
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.task import Future
from std_srvs.srv import Trigger
from unique_identifier_msgs.msg import UUID

from kinex_sim.core import load_backend
from kinex_sim.runtime.description import episode_record, logged, task_description
from kinex_sim.runtime.world import WorldRuntime
from .devices import Goals, Requests, device
from .publishing import ObservationPublisher


class SimNode(Node):
    def __init__(self):
        super().__init__("world")
        self.sim = None
        self.executor_error = None
        p = self._read_parameters()
        # A configuration the simulator declares selects its alternative devices; other backends never see one.
        options = {"configuration": p["configuration"]} if p["configuration"] else {}
        self.sim = load_backend(p["backend"])(max_steps=p["max_steps"] or None, early_stop=p["early_stop"],
                                              **options)
        if p["spectator_rate_hz"]:
            # The views a recording asked for (comma-separated; empty: every view the simulator offers). The
            # simulator sets up only these, so views nobody records cost no rendering.
            selected = [name for name in p["spectator_select"].split(",") if name]
            self.sim.configure_spectators(p["spectator_width"], p["spectator_height"], selected or None)
            unknown = sorted(set(selected) - {view.name for view in self.sim.spectators})
            if unknown:
                raise ValueError(f"this simulator offers no spectator views {unknown}")
        # A run is one episode: the launch's task, seed and scene options, loaded once.
        self.sim.load(p["task"] or self.sim.default_task, p["seed"], **p["scene"])
        # A run's recorder (the supervisor's, which KINEX_SIM_RECORDING_READY names) gets the state the episode ends
        # in and, in a stepped run, every frame: the world steps once the recorder holds every frame sampled so far.
        recording = bool(p["spectator_rate_hz"] and os.environ.get("KINEX_SIM_RECORDING_READY"))
        sync = recording and p["mode"] == "stepped"
        self.world = WorldRuntime(self.sim, p["mode"], lambda: self.observations.publish(),
                                  early_stop=p["early_stop"],
                                  held=(lambda: self.observations.held()) if sync else None,
                                  final=(lambda: self.observations.final()) if recording else None)
        # Action goals by id, each with the future of its end (done) and end(reason); those a server is still
        # accepting, by the id of their request, which have no goal id yet; and the ids of those that have ended
        # since the last wait reply, which names them (devices.Goals).
        self.goals, self.starting, self.ended = {}, {}, []
        self.devices = [device(spec, self) for spec in self.sim.devices]
        self.actions = [Goals(action, self) for action in getattr(self.sim, "actions", ())]
        self.requests = [Requests(service, self) for service in getattr(self.sim, "services", ())]
        self.declare_parameter("spectator_views", [v.name for v in self.sim.spectators],
                               ParameterDescriptor(read_only=True), ignore_override=True)
        self.observations = ObservationPublisher(self, p["spectator_rate_hz"], sync=sync)
        recording = ({"rate_hz": p["spectator_rate_hz"], "width": p["spectator_width"],
                      "height": p["spectator_height"], "views": [v.name for v in self.sim.spectators], "sync": sync}
                     if recording else None)
        # The run log states the episode's task description, which `kinex-sim describe` reads back: its
        # instructions and the episode the world initialized.
        self.get_logger().info(logged(task_description(p["task"], self.sim, episode_record(
            self.sim, mode=p["mode"], early_stop=p["early_stop"], configuration=p["configuration"],
            scene=p["scene"], recording=recording))))
        # World waits are sequential; stop cancels the pending one.
        services = ReentrantCallbackGroup()
        self.create_service(Now, "world/now", self._now, callback_group=services)
        self.create_service(Wait, "world/wait", self._wait, callback_group=services)
        self.create_service(Trigger, "world/stop", self._stop, callback_group=services)
        self.observations.publish()
        scene = "".join(f" {name}={value}" for name, value in sorted({**options, **p["scene"]}.items()))
        self.get_logger().info(f"task={self.sim.task} seed={self.sim.seed}{scene} mode={p['mode']} "
                               f"period={self.sim.period:.4f}s")

    def _read_parameters(self):
        defaults = {"backend": "", "task": "", "seed": 0, "scene": "", "configuration": "",
                    "mode": "realtime", "max_steps": 0, "early_stop": False, "spectator_rate_hz": 0.,
                    "spectator_width": 960, "spectator_height": 720, "spectator_select": ""}
        for name, value in defaults.items():
            self.declare_parameter(name, value, ParameterDescriptor(read_only=True))
        params = {name: self.get_parameter(name).value for name in defaults}
        # The scene options the launch gave, as one JSON object; load receives them as keyword arguments.
        params["scene"] = json.loads(params["scene"]) if params["scene"] else {}
        if not isinstance(params["scene"], dict):
            raise ValueError("scene must be a JSON object of scene options")
        if params["mode"] not in ("realtime", "stepped"):
            raise ValueError("mode must be realtime or stepped")
        if params["max_steps"] < 0:
            raise ValueError("max_steps must be nonnegative")
        if not math.isfinite(params["spectator_rate_hz"]) or params["spectator_rate_hz"] < 0:
            raise ValueError("spectator_rate_hz must be finite and nonnegative")
        if params["spectator_width"] < 16 or params["spectator_height"] < 16:
            raise ValueError("spectator_width and spectator_height must be at least 16 pixels")
        return params

    async def request(self, function):
        """Run function on the owner thread. Awaiting a ROS future releases the executor worker."""
        ready = Future(executor=self.executor)

        def complete(future):
            try:
                ready.set_result(future.result())
            except Exception as error:
                ready.set_exception(error)
        self.world.submit(function).add_done_callback(complete)
        return await ready

    async def _wait(self, request, response):
        """Wait seconds of world time, or until a goal ends: the reply names the goals ended since the last one."""
        ready = Future(executor=self.executor)

        def complete(result):
            ended, self.ended = self.ended, []
            ready.set_result((result, ended))
        try:
            await self.request(lambda: self.world.wait(request.seconds, complete))
            result, ended = await ready
            response.success, response.message, response.time_s = result.success, result.message, result.time_s
            response.ended = [UUID(uuid=list(goal)) for goal in ended]
        except Exception as error:
            response.success, response.message = False, str(error)
        return response

    async def _now(self, request, response):
        response.time_s, (response.used_s, response.max_s) = await self.request(
            lambda: (self.world.time_s, self.world.budget()))
        return response

    async def _stop(self, request, response):
        try:
            await self.request(lambda: self.world.waits.interrupt(self.world.time_s, "cancelled"))
            response.success = True
        except Exception as error:
            response.success, response.message = False, str(error)
        return response

    def run(self):
        ready = os.environ.get("KINEX_SIM_RECORDING_READY")
        while ready and not self.world.stops and not Path(ready).is_file():
            if self.executor_error is not None:
                raise RuntimeError("ROS executor failed") from self.executor_error
            time.sleep(.02)
        while not self.world.stops:
            if self.executor_error is not None:
                raise RuntimeError("ROS executor failed") from self.executor_error
            self.world.drain()
            if not self.world.tick():
                self.world.drain(self.world.idle_s())


def main():
    # SIGUSR1 writes every thread's Python stack to stderr (graph.log): a world that stops answering can be located.
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    # The world, not rclpy, handles SIGINT and SIGTERM: it closes the episode while ROS still runs, so a recording's
    # final frame and its acknowledgement still travel, and shuts ROS down. It finishes its step first: native code can
    # turn an interrupt into an error of its own. Only a startup, or a step still running at the second signal, is
    # interrupted.
    def stop(*_):
        if hasattr(node, 'world'):
            node.world.stops += 1
            if node.world.stops != 2:
                return
        raise KeyboardInterrupt
    node = SimNode.__new__(SimNode)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    executor = MultiThreadedExecutor(num_threads=4)
    spinner, error = None, None
    try:
        node.__init__()
        executor.add_node(node)

        def spin():
            try:
                executor.spin()
            except ExternalShutdownException:
                pass
            except Exception as error:
                node.executor_error = error
        spinner = threading.Thread(target=spin, daemon=True)
        spinner.start()
        node.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as failure:
        # A world that stops on an error says why in its log (graph.log, an operator artifact) and in the episode's
        # record; a client only sees its pending wait end with "runtime stopped". The traceback goes out before
        # cleanup, which waits on the native worker and may be killed.
        error = f"{type(failure).__name__}: {failure}"[:500]
        print("world stopped by an error:", file=sys.stderr, flush=True)
        traceback.print_exc()
        if not hasattr(node, 'world') and os.environ.get("KINEX_SIM_RUN_DIR"):
            # The launch names why the world could not start (docs/README.md), such as a seed out of range.
            (Path(os.environ["KINEX_SIM_RUN_DIR"]) / "launch-failure.json").write_text(json.dumps({"error": error}))
    finally:
        with contextlib.suppress(KeyboardInterrupt):
            if hasattr(node, 'world'):
                node.world.close(error=error)
            elif getattr(node, 'sim', None) is not None:
                node.sim.close()
        executor.shutdown(timeout_sec=5.)
        if spinner is not None:
            spinner.join(timeout=5.)
        if hasattr(node, '_handle'):
            node.destroy_node()
        rclpy.try_shutdown()
    if error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
