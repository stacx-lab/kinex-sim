"""X5 device choices shared by the native worker and the offline rig builder."""
from dataclasses import dataclass
from typing import Callable, Literal

from .. import move

SIDES = ("left", "right")


@dataclass(frozen=True)
class Operation:
    """One extra operation and the function that implements it for a side of the rig."""

    name: str
    transport: Literal["action", "service", "topic"]
    type: str
    description: str
    handler: Callable


@dataclass(frozen=True)
class Device:
    """The standard joint or gripper interface, with optional controller operations."""

    description: str
    targets: bool
    operations: tuple[Operation, ...] = ()
    stop: str | None = None
    publish_joint_state: bool = True

    def profile(self, rigs, side, part, base, values):
        name = f"{side}_{part}"
        description = self.description % values
        if part == "arm":
            profile = rigs.joint(name, description, [f"joint{i}" for i in range(1, 7)], [0.] * 6, base,
                                 tip_pose=True, targets=self.targets)
        else:
            profile = rigs.gripper(name, description, name,
                                   rigs.frame(f"{side}_arm:flange", (0, 0, 0), (0, 0, 0, 1)),
                                   rigs.frame(f"{name}:base", move.TCP, (0, 0, 0, 1)), targets=self.targets)
        if not self.operations and self.stop is None:
            return profile
        # Keep the catalog order: state and queries, stop, then actions.
        ops = profile["operations"]
        stop = ops.pop("stop")
        if self.stop:
            stop["description"] = self.stop
        for op in self.operations:
            if op.transport == "action":
                continue
            output = op.transport == "topic"
            ops[op.name] = rigs.operation(op.description % values, op.transport, "output" if output else "input",
                                          f"/{name}/{op.name}", op.type,
                                          rigs.qos(durability="transient_local") if output else None)
        ops["stop"] = stop
        for op in self.operations:
            if op.transport == "action":
                rigs.action(profile, op.name, op.type, op.description % values)
        return profile


@dataclass(frozen=True)
class Camera:
    depth: bool
    publish_geometry: bool = True

    def profile(self, rigs, name, view, intrinsics, base, clipping):
        kind = "RGB-D" if self.depth else "RGB"
        return rigs.camera(name, view.format(kind) + ".", intrinsics, base, clipping if self.depth else None)


@dataclass(frozen=True)
class Configuration:
    arm: Device
    gripper: Device
    camera: Camera
    controller: Callable | None = None
    parameters: dict | None = None

    def profiles(self, rigs, side, base, period):
        values = {**(self.parameters or {}), "side": side, "period": f"{period:g}"}
        return {f"{side}_{part}": device.profile(rigs, side, part, base, values)
                for part, device in (("arm", self.arm), ("gripper", self.gripper))}

    def operations(self, transport):
        for side in SIDES:
            for part, device in (("arm", self.arm), ("gripper", self.gripper)):
                for op in device.operations:
                    if op.transport == transport:
                        yield side, f"{side}_{part}", op

    def handlers(self, transport):
        return {f"{device}/{op.name}": (side, op.handler)
                for side, device, op in self.operations(transport)}
