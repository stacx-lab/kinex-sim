"""Shared move, grasp and release policies with a TCP 15 cm from the flange."""
from functools import partial

import numpy as np
import pytest

from kinex_sim.core.actions import Refused
from kinex_sim.manipulation import GRIP_STEPS, Motion, grip, motion

motion_at_tcp = partial(Motion, radius=.15)
move_goal = partial(motion, radius=.15)

UPRIGHT = (0., 0., 0., 1.)


def pose(x, y, quaternion=UPRIGHT):
    return np.array([x, y, 0., *quaternion])


def test_a_motion_steps_from_the_measured_pose_in_its_gear():
    half_turn = (0., 0., 1., 0.)
    # A turn about the TCP takes half the step, sweeping the flange 0.15 m away 2 cm; the TCP moves the rest.
    step = motion_at_tcp(pose(0., 0.), pose(1., 0., half_turn), "standard").reference()
    assert step[:3] == pytest.approx([.02, 0., 0.]) and 2 * np.arccos(step[6]) == pytest.approx(.1334, abs=1e-4)
    turn = motion_at_tcp(pose(0., 0.), pose(0., 0., half_turn), "precision").reference()  # in place, about the TCP
    assert turn[:3] == pytest.approx([0., 0., 0.]) and 2 * np.arccos(turn[6]) == pytest.approx(.0333, abs=1e-4)
    assert motion_at_tcp(pose(0., 0.), pose(1., 0.), "precision").reference() == pytest.approx(pose(.01, 0.))
    assert motion_at_tcp(pose(0., 0.), pose(.02, 0.), "precision").reference() == pytest.approx(pose(.01, 0.))
    assert motion_at_tcp(pose(0., 0.), pose(.005, 0.), "approach").reference() == pytest.approx(pose(.005, 0.))


def test_a_motion_is_judged_after_each_step_and_ends_reached_stalled_or_at_max_steps():
    arrive = motion_at_tcp(pose(0., 0.), pose(.2, 0.), "standard")
    assert [arrive.observe(pose(x, 0.)) for x in (0., .1, .171)] == [None, None, "reached"]  # within 3 cm
    fine = motion_at_tcp(pose(0., 0.), pose(.2, 0.), "precision")
    assert [fine.observe(pose(x, 0.)) for x in (0., .171)] == [None, None]  # not within 5 mm
    there = motion_at_tcp(pose(.2, 0.), pose(.2, 0.), "standard")  # never judged before its first step
    assert [there.observe(pose(.2, 0.)) for _ in range(2)] == [None, "reached"]
    assert arrive.succeeded("reached") and not arrive.succeeded("stalled")
    assert arrive.result("reached") == {
        "stop_reason": "reached", "pose": [.171, 0., 0., 0., 0., 0., 1.], "position_error_m": pytest.approx(.029),
        "orientation_error_rad": 0., "steps": 2,
        "message": "reached: 0.029 m and 0.000 rad from the pose after 2 steps"}
    assert arrive.feedback() == {"position_error_m": pytest.approx(.029), "orientation_error_rad": 0., "steps": 2}
    # A TCP still short of its pose after its goal's max_steps steps ends there, and the goal has succeeded.
    late = motion_at_tcp(pose(0., 0.), pose(.2, 0.), "standard", max_steps=3)
    assert [late.observe(pose(.02 * step, 0.)) for step in range(4)] == [None] * 3 + ["max_steps"]
    assert late.succeeded("max_steps") and late.result("max_steps")["message"] == (
        "reached max_steps: 0.140 m and 0.000 rad from the pose after 3 steps")
    # One that gains nothing over four steps has stalled.
    blocked = motion_at_tcp(pose(0., 0.), pose(1., 0.), "standard")
    assert [blocked.observe(pose(min(.04 * step, .08), 0.)) for step in range(6)] == [None] * 5 + ["stalled"]
    assert blocked.result("unreachable", "no IK")["message"] == "no IK: 0.920 m and 0.000 rad from the pose after 5 steps"


def test_a_motion_that_moves_away_from_its_pose_twice_running_is_diverging():
    drift = motion_at_tcp(pose(0., 0.), pose(1., 0.), "standard")
    # Its distance grows by more than 1 cm on each of two steps running; a single slip is forgiven.
    assert [drift.observe(pose(x, 0.)) for x in (0., .04, .02, .06, .04, .02)] == [None] * 5 + ["diverging"]
    turning = motion_at_tcp(pose(0., 0.), pose(1., 0.), "standard")  # an angle counts for a tenth of its radians
    quarter, half = (0., 0., np.sqrt(.5), np.sqrt(.5)), (0., 0., 1., 0.)
    assert [turning.observe(pose(.04 * step, 0., q)) for step, q in enumerate((UPRIGHT, quarter, half))][-1] == "diverging"


def test_motion_limits_belong_to_each_controller():
    start = pose(0., 0.)
    goal = {"pose": list(pose(1., 0.))}
    long_move = motion(goal, start, radius=.02, step_limit=60)
    short_move = motion(goal, start, radius=.15)
    assert (long_move.radius, long_move.max_steps) == (.02, 60)
    assert (short_move.radius, short_move.max_steps) == (.15, 24)
    with pytest.raises(Refused, match="from 1 to 60"):
        motion(dict(goal, max_steps=61), start, radius=.02, step_limit=60)


def test_a_move_goal_takes_uni_robot_agents_move_parameters_or_says_why_it_is_none():
    start = pose(0., 0.)
    motion = move_goal({"pose": [1., 0., 0., 0., 0., 0., 2.], "profile": "approach"}, start)
    assert motion.goal == pytest.approx(pose(1., 0.)) and motion.tolerance == pytest.approx([.02, .05])
    assert (motion.reach, motion.max_steps) == (.04, 24)
    assert move_goal({"pose": list(pose(1., 0.))}, start).profile == "standard"
    tight = move_goal({"pose": list(start), "profile": "approach", "position_tolerance_m": .001,
                         "orientation_tolerance_rad": .5, "max_steps": 6}, start)
    assert tight.tolerance == pytest.approx([.001, .5]) and (tight.reach, tight.max_steps) == (.04, 6)
    for bad, reason in (({}, "a move goal is {pose, profile, position_tolerance_m, orientation_tolerance_rad, max_steps}"),
                        ({"pose": list(start), "speed": 1}, "a move goal is"),
                        ({"pose": list(start), "profile": "fast"}, "profile is one of standard, approach, precision"),
                        ({"pose": list(start), "position_tolerance_m": .0005}, "position_tolerance_m is a number from 0.001 to 0.1"),
                        ({"pose": list(start), "orientation_tolerance_rad": True}, "orientation_tolerance_rad is a number"),
                        ({"pose": list(start), "max_steps": 25}, "max_steps is an integer from 1 to 24"),
                        ({"pose": list(start), "max_steps": 6.}, "max_steps is an integer"),
                        ({"pose": [0.] * 7}, "goal pose needs a unit quaternion"),
                        ({"pose": [0.] * 6}, "goal pose needs 7 values")):
        with pytest.raises(ValueError, match=reason):
            move_goal(bad, start)


def test_a_grasp_closes_until_the_fingers_stop_and_a_release_opens_to_its_opening():
    span = (.185, 1.)  # the fingers stop short of the closed command, which squeezes
    grasp = grip("grasp", {}, span)
    assert grasp.command == [0.] and grasp.target == .185
    held = [grasp.observe(opening) for opening in (1., .8, .6, .5, .5, .5, .5, .5, .5, .5, .5)]
    assert held == [None] * 10 + ["stalled"] and grasp.succeeded("stalled")  # stopped on what is between them
    assert grasp.result("stalled") == {"stop_reason": "stalled", "opening": .5, "steps": 10,
                                       "message": "stalled: opening 0.500 after 10 steps"}
    empty = grip("grasp", {}, span)
    assert [empty.observe(opening) for opening in (1., .6, .2)] == [None, None, "reached"]
    release = grip("release", {}, span)
    assert release.command == [1.] and release.observe(.99) == "reached" and release.feedback() == {"opening": .99, "steps": 0}
    assert not release.succeeded("stalled") and not release.succeeded("late")
    part = grip("release", {"opening": .1}, span)  # below what the fingers reach: judged at the stop
    assert part.command == [.1] and part.target == .185
    slow = grip("release", {}, span)
    assert [slow.observe(.02 * step) for step in range(GRIP_STEPS + 1)][-1] == "late"
    for name, bad, reason in (("grasp", {"opening": 0.}, "a grasp goal has no fields"),
                              ("release", {"opening": 2.}, "a release goal is {opening}"),
                              ("release", {"width": .1}, "a release goal is {opening}")):
        with pytest.raises(ValueError, match=reason):
            grip(name, bad, span)
