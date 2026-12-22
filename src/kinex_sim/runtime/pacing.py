"""Realtime pacing: at most one control period per period of wall time. Time lost to a slow step is not made up."""
import math
import time

MODES = ("realtime", "stepped")


class Pacer:
    def __init__(self, mode, period, clock=time.monotonic):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not math.isfinite(period) or period <= 0:
            raise ValueError("control period must be finite and positive")
        self.mode, self.period, self._clock = mode, period, clock
        self.next_tick = clock()

    def ready(self, pending=False):
        return self._clock() >= self.next_tick if self.mode == "realtime" else pending

    def advanced(self):
        self.next_tick = max(self.next_tick + self.period, self._clock())

    def wait_s(self, pending=False, idle=0.05):
        if self.mode == "realtime":
            return min(idle, max(0., self.next_tick - self._clock()))
        return 0. if pending else idle
