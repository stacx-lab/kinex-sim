"""Stand in for a device action with an explicit outcome for each test."""
from dataclasses import dataclass


@dataclass
class Goal:
    result: dict
    status: str = "succeeded"

    def __await__(self):
        return self._wait().__await__()

    async def _wait(self):
        from kinex import RPCError
        if self.status != "succeeded":
            raise RPCError(f"goal was {self.status}", code=f"goal_{self.status}")
        return self.result


def action(state, name):
    def send(**fields):
        state.sent.append((name, fields))
        return state.results.get(name, Goal({"stop_reason": "reached", "steps": 4}))
    return send
