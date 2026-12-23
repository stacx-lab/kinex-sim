"""Command buffer; no ROS, no MuJoCo."""

import numpy as np
import pytest

from kinex_sim.core.commands import CommandBuffer, CommandError
from kinex_sim.core.backend import ActionLayout, CommandGroup

def test_trajectory_interpolates_then_holds():
    layout = ActionLayout(("joint",), (CommandGroup("arm", (0,), (-1.,), (1.,)),))
    b = CommandBuffer(layout, [0.])
    b.set_trajectory("arm", 10.0, [1.0, 2.0], [[0.4], [0.8]])
    assert b.action(10.5)[0] == pytest.approx(0.2)  # from held 0 toward first point
    assert b.action(11.5)[0] == pytest.approx(0.6)
    assert b.action(20.0)[0] == pytest.approx(0.8)
    b.set_group("arm", [0.1])  # direct command replaces the held target
    assert b.action(30.0)[0] == pytest.approx(0.1)


def test_a_step_gives_the_velocity_of_the_joint_trajectories_it_samples():
    layout = ActionLayout(("joint", "finger"), (
        CommandGroup("arm", (0,), (-1.,), (1.,)),
        CommandGroup("gripper", (1,), (0.,), (1.,), scalar=True)))
    b = CommandBuffer(layout, [0., 0.])
    b.set_trajectory("arm", 10., [1., 2.], [[.4], [.6]])
    b.action(10.5, 10.)
    assert set(b.rates()) == {"arm"} and b.rates()["arm"] == pytest.approx([.4])
    b.action(11.25, 10.75)  # a step across the corner averages the two segment velocities
    assert b.rates()["arm"] == pytest.approx([.3])
    b.action(12.5, 11.5)  # held for the second half of this step
    assert b.rates()["arm"] == pytest.approx([.1])
    b.action(13., 12.5)
    assert b.rates() == {}
    b.set_trajectory("arm", 20., [0.], [[.5]])  # an immediate target has no defined rate
    b.set_trajectory("gripper", 20., [1.], [[1.]])
    b.action(20.04, 20.)
    assert b.rates() == {} and b.action(21., 20.96)[1] == pytest.approx(1.)
    b.set_trajectory("arm", 30., [1.], [[.4]])
    b.action(30.5)  # without the step's start, no rates
    assert b.rates() == {}


def test_velocity_groups_start_at_rest_and_expire():
    from kinex_sim.core.devices import device_inventory
    layout = ActionLayout(("arm", "x", "y", "yaw"), (
        CommandGroup("arm", (0,), (-1.,), (1.,)),
        CommandGroup("base", (1, 2, 3), (-1.,)*3, (1.,)*3, velocity=True)))
    assert [d.kind for d in device_inventory(layout, {})] == ["joint", "locomotion"]
    b = CommandBuffer(layout, [0.3, 5., 6., 7.])  # measured odometry is never a command
    assert b.action(0.05).tolist() == [0.3, 0., 0., 0.]
    b.set_group("base", [0.5, 0., -0.2], time_s=1.0)
    assert b.action(1.5).tolist() == [0.3, 0.5, 0., -0.2]
    assert b.action(1.55).tolist() == [0.3, 0., 0., 0.]  # 0.5 s without a new command
    b.set_group("base", [0.5, 0., 0.], time_s=2.0)
    b.stop("base", [0.] * 3)
    assert b.action(2.05)[1] == 0.
    with pytest.raises(CommandError):
        b.set_group("base", [0.5, 0., 0.])  # velocity commands carry their world time
    with pytest.raises(CommandError):
        b.set_group("base", [1.5, 0., 0.], time_s=3.0)
    with pytest.raises(CommandError):
        b.set_trajectory("base", 3.0, [1.0], [[0.1, 0., 0.]])
    with pytest.raises(ValueError):
        ActionLayout(("x", "y", "yaw"), (CommandGroup("bad", (0, 1, 2), (-1.,)*3, (1.,)*3,
                                                      scalar=True, velocity=True),))


def test_pose_groups_hold_no_target_until_commanded_then_track_tip_poses():
    from kinex_sim.core.devices import device_inventory
    layout = ActionLayout(("j1", "j2", "finger"), (
        CommandGroup("arm", (0, 1), (-1.,)*2, (1.,)*2, tip="palm"),
        CommandGroup("hand", (2,), (0.,), (1.,))))
    assert [d.kind for d in device_inventory(layout, {})] == ["joint", "joint"]
    measured = np.array([0.1, 0.2, 0.3, 0., 0., 0., 1.])
    turned = [0.5, 0.2, 0.3, 0., 0., 1., 0.]  # half a turn about z from measured
    b = CommandBuffer(layout, [0.4, -0.4, 0.5])
    assert b.poses() == {"arm": None} and b.action(0.1).tolist() == [0.4, -0.4, 0.5]
    b.stop("arm", measured)  # never commanded: the simulator keeps holding it as it was
    assert b.poses() == {"arm": None}
    b.set_pose_trajectory("arm", 1.0, [2.0], [[0.5, 0.2, 0.3, 0., 0., 2., 0.]], lambda: measured)
    b.action(2.0)
    halfway = b.poses()["arm"]
    assert halfway[:3] == pytest.approx([0.3, 0.2, 0.3])  # from the measured tip, linearly
    assert halfway[3:] == pytest.approx([0., 0., np.sqrt(.5), np.sqrt(.5)])  # slerp of a unit quaternion
    b.action(3.0)
    assert b.poses()["arm"] == pytest.approx(turned)  # then holds the last pose
    b.set_pose_trajectory("arm", 4.0, [1.0], [measured], lambda: pytest.fail("a held target needs no measure"))
    b.action(4.5)
    b.stop("arm", measured)  # commanded: holds the measured tip
    assert b.action(5.0)[:2].tolist() == [0.4, -0.4] and b.poses()["arm"] == pytest.approx(measured)
    for bad in ([0.] * 7, [0.] * 6, [float("nan")] + [0.] * 6):
        with pytest.raises(CommandError):
            b.set_pose_trajectory("arm", 6.0, [1.0], [bad], lambda: measured)
    with pytest.raises(CommandError, match="pose targets, not joint"):
        b.set_trajectory("arm", 6.0, [1.0], [[0., 0.]])
    with pytest.raises(CommandError, match="joint targets, not pose"):
        b.set_pose_trajectory("hand", 6.0, [1.0], [measured], lambda: measured)
    b.close()
    with pytest.raises(CommandError):
        b.set_pose_trajectory("arm", 7.0, [1.0], [measured], lambda: measured)
    with pytest.raises(ValueError):
        ActionLayout(("j",), (CommandGroup("bad", (0,), (0.,), (1.,), scalar=True, tip="palm"),))


def test_a_joint_group_with_a_tip_takes_joint_targets_not_pose_targets():
    layout = ActionLayout(("j1", "j2"), (CommandGroup("arm", (0, 1), (-1.,)*2, (1.,)*2, tip="flange",
                                                       joint_targets=True),))
    tip = np.array([0., 0., 0., 0., 0., 0., 1.])
    b = CommandBuffer(layout, [0., 0.])
    assert b.poses() == {}  # a joint group: the action carries its joints
    with pytest.raises(CommandError, match="joint targets, not pose"):
        b.set_pose_trajectory("arm", .5, [.2], [tip], lambda: tip)
    b.set_trajectory("arm", 0., [1.], [[.4, .2]])
    assert b.action(.5).tolist() == pytest.approx([.2, .1])
    with pytest.raises(ValueError):
        ActionLayout(("j",), (CommandGroup("bad", (0,), (0.,), (1.,), joint_targets=True),))  # needs a tip
