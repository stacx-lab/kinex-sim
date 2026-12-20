"""Panda controllers by CLI selection."""
from .basic import configuration as basic
from .osc import configuration as osc
from .visual import configuration as visual

CONFIGURATIONS = {None: basic, "osc": osc, "visual": visual}
