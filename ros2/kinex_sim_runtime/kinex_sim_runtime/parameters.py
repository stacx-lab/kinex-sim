"""World parameters shared by the node and its launch files. No ROS imports."""

DEFAULTS = {"backend": "", "task": "", "seed": 0, "scene": "", "configuration": "",
            "mode": "realtime", "max_steps": 0, "spectator_rate_hz": 0.,
            "spectator_width": 960, "spectator_height": 720, "spectator_select": "",
            "early_stop": False}


def launch_value(name, value):
    """A nonempty launch argument in the type the node declares."""
    kind = type(DEFAULTS[name])
    if kind is bool:
        return {"true": True, "false": False}[value.lower()]
    return kind(value)
