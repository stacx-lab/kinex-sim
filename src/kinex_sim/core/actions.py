"""Execution of device actions on the native thread. Only reports cross the worker boundary."""

from abc import ABC, abstractmethod


class Refused(ValueError):
    """An invalid goal. A typed action can supply its own Result fields."""

    def __init__(self, message, *, result=None):
        super().__init__(message)
        self.result = result if result is not None else {"stop_reason": "invalid", "message": message}


def running(commands, feedback=None):
    """Commands for the next native step and optional Feedback fields."""
    return {"status": None, "commands": commands, "feedback": feedback, "result": None}


def finished(success, commands, result):
    """Commands to leave in place and the action's Result fields."""
    return {"status": "succeeded" if success else "aborted", "commands": commands, "feedback": None, "result": result}


class ActionExecutor(ABC):
    """One episode's actions. Implement prepare, advance and, for a custom hold or result, interrupt.

    prepare validates a goal and returns its private state. advance runs once immediately and once after
    each step, returning running or finished. The world arbitrates commands by group and owns ROS callbacks.
    """

    def __init__(self, sim):
        self.sim = sim
        self.active = {}  # operation -> private state, e.g. a motion or a generator
        self.goals = {}  # operation -> latest report, including goals that ended immediately

    @abstractmethod
    def prepare(self, operation, goal):
        """Return private state or raise Refused before commanding anything."""

    @abstractmethod
    def advance(self, operation, state, **observations):
        """Return running(commands, feedback) or finished(success, commands, result)."""

    def start(self, operation, goal):
        self.end(operation, "replaced by a newer goal")
        try:
            state = self.prepare(operation, goal)
        except Refused as error:
            self.goals[operation] = finished(False, {}, error.result)
            return
        self.active[operation] = state
        self._advance(operation)

    def _advance(self, operation, **observations):
        report = self.advance(operation, self.active[operation], **observations)
        self.goals[operation] = report
        if report["status"] is not None:
            del self.active[operation]

    def stepped(self, **observations):
        for operation in list(self.active):
            self._advance(operation, **observations)

    def end(self, operation, reason):
        if operation in self.active:
            self.goals[operation] = self.interrupt(operation, self.active.pop(operation), reason)

    def replace_group(self, group):
        """After validation, release a shared controller before writing the new goal's first command.

        The world settles the previous goal once it sees the new report. Its later end is a no-op.
        """
        for operation in list(self.active):
            if group in self.goals[operation]["commands"]:
                self.end(operation, "replaced by a newer goal")

    def interrupt(self, operation, state, reason):
        """By default a Json action keeps its last commands."""
        return finished(False, self.goals[operation]["commands"], {"stop_reason": "ended", "message": reason})

    def commands(self):
        """The groups under goal control. A controller that maintains its own holds can include those too."""
        return {group: value for op in self.active for group, value in self.goals[op]["commands"].items()}

    def apply(self, action, poses=None):
        """Overlay goal commands on a native step's writable targets, even when stepped without a world."""
        commands = self.commands()
        for group in self.sim.layout.groups:
            if group.name in commands:
                if group.pose_control:
                    poses[group.name] = commands[group.name]
                else:
                    action[list(group.indices)] = commands[group.name]


class ActionBackend:
    """Optional mixin. Set executor to the configuration's ActionExecutor at reset."""

    executor: ActionExecutor | None = None

    @property
    def goals(self):
        return self.executor.goals if self.executor is not None else {}

    def start(self, operation, goal):
        self.executor.start(operation, goal)

    def end(self, operation, reason):
        self.executor.end(operation, reason)
