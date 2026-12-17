"""Common PandaOmron frames and native controller scales."""
import numpy as np
from scipy.spatial.transform import Rotation

# The arm's device base, which is also OSC's reference frame (its robot0_right_center site), and its flange.
ARM_BASE, FLANGE = 'robot0_link0', 'robot0_right_hand'
# The gripper's TCP, its rig's gripper/tcp: robosuite's gripper0_right_eef, fixed in the flange's frame.
TCP = 'gripper0_right_eef'
FINGERS = ('gripper0_right_finger_joint1', 'gripper0_right_finger_joint2')


def matrix(pose):
    """[x, y, z, qx, qy, qz, qw] as a float64 4x4 transform."""
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = Rotation.from_quat(pose[3:]).as_matrix(), pose[:3]
    return result


def pose_of(transform):
    """A 4x4 transform as [x, y, z, qx, qy, qz, qw]."""
    return np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_quat()]


def placement(element):
    """A MuJoCo body's or site's world pose as a float64 4x4 transform."""
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = element.xmat.reshape(3, 3), element.xpos
    return result


def normalized(controller, change):
    """The input a part controller's scale_action maps to change; its clip stays upstream's per-step limit."""
    low, high, out_low, out_high = (controller.input_min, controller.input_max,
                                    controller.output_min, controller.output_max)
    return (change - (out_high + out_low) / 2) * (high - low) / (out_high - out_low) + (high + low) / 2
