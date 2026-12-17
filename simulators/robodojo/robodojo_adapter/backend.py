"""Bind the selected X5 devices to a native RoboDojo episode."""
import numpy as np

from kinex_sim.core import Action
from kinex_sim.core.actions import ActionBackend, Refused

from .configurations import select
from .native.environment import Environment


class RoboDojoSim(ActionBackend, Environment):
    def __init__(self, *, max_steps=None, early_stop=False, configuration=None):
        devices = select(configuration)
        super().__init__(devices, max_steps, early_stop)
        self.actions = tuple(Action(device, op.name, op.type) for _, device, op in devices.operations("action"))
        self.services = tuple((device, op.name) for _, device, op in devices.operations("service"))
        self._grasped = {device: (side, op.handler) for side, device, op in devices.operations("topic")
                         if op.name == "grasped"}

    def reset(self, task, seed, randomize=True):
        super().reset(task, seed, randomize)
        factory = self.configuration.controller
        self.executor = factory(self) if factory else None

    def call(self, operation, request):
        try:
            return self.executor.call(operation, request)
        except Refused as error:
            raise ValueError(str(error)) from None

    @property
    def grasped(self):
        return {device: read(self.executor, side) for device, (side, read) in self._grasped.items()}

    def step(self, action):
        if self.done:
            raise RuntimeError("episode is done")
        action = np.array(action, dtype=float)
        if self.executor is not None:
            self.executor.apply(action)
        self.advance(action)
        if self.executor is not None:
            self.executor.stepped()
