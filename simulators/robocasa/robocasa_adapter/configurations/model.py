"""PandaOmron controls and their workspace operations."""
from dataclasses import dataclass, field
from typing import Callable

from kinex_sim.core import Action

JSON = 'custom_interfaces/action/Json'


@dataclass(frozen=True)
class Operation:
    handler: Callable
    description: str | Callable


@dataclass(frozen=True)
class Configuration:
    initialize: Callable
    commands: Callable
    actions: dict[str, Operation] = field(default_factory=dict)
    effort_groups: tuple[str, ...] = ()
    grasped: Callable | None = None

    def targets(self, device):
        return not any(key.startswith(device + '/') for key in self.actions)

    def endpoints(self):
        return tuple(Action(*key.split('/'), JSON) for key in self.actions)

    def add_actions(self, rigs, devices, **values):
        for key, operation in self.actions.items():
            device, name = key.split('/')
            text = operation.description
            if callable(text):
                text = text(**values)
            rigs.action(devices[device], name, JSON, text)
        return devices
