"""Named device sets for the RoboTwin ALOHA AgileX rig: basic, the standard devices, and goal."""
CONFIGURATIONS = ("basic", "goal")


def select(name):
    """The goal configuration's module, or None for basic's standard devices (also no configuration or default)."""
    if name in (None, "default", "basic"):
        return None
    if name == "goal":
        from .goal import configuration
        return configuration
    raise ValueError(f"RoboTwin has no configuration {name!r}")
