"""Panda controllers by CLI selection."""
from .basic import configuration as basic
from .osc import configuration as osc

CONFIGURATIONS = {None: basic, "osc": osc}
