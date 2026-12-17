"""Controller selection for RoboCasa."""
from .basic.configuration import configuration as BASIC
from .goals.configuration import configuration as GOALS
from .hexashell.configuration import configuration as HEXASHELL
from .v10.configuration import configuration as V10

CONFIGURATIONS = {"basic": BASIC, "goals": GOALS, "hexashell": HEXASHELL, "v10": V10}


def select(name):
    if name is None:
        return BASIC
    try:
        return CONFIGURATIONS[name]
    except KeyError:
        raise ValueError(f"RoboCasa has no configuration {name!r}") from None
