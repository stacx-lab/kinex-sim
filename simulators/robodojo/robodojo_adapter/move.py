"""TCP geometry for RoboDojo's ARX X5 arms."""
import numpy as np

from kinex_sim import manipulation

# The TCP, <gripper>/tcp: RoboEnv's parallel-gripper geometry, the pad centre in the flange frame, turned as the
# flange is.
TCP = np.array([.15007, -.000002, -.00144])


def tcp(pose):
    """The TCP pose of a flange pose."""
    return manipulation.tcp(pose, TCP)


def flange(pose):
    """The flange pose of a TCP pose."""
    return manipulation.flange(pose, TCP)
