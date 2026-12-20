"""Named device sets for the dual X5 rig."""
from .basic.configuration import configuration as BASIC
from .depth.configuration import configuration as DEPTH
from .hexashell.configuration import configuration as HEXASHELL
from .v10.configuration import configuration as V10
from .visual.configuration import configuration as VISUAL

CONFIGURATIONS = {"basic": BASIC, "depth": DEPTH, "hexashell": HEXASHELL, "v10": V10, "visual": VISUAL}


def select(name):
    if name is None or name == "default":
        return BASIC
    try:
        return CONFIGURATIONS[name]
    except KeyError:
        raise ValueError(f"RoboDojo has no configuration {name!r}") from None
