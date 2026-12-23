"""The goal configuration's goals without a simulator: the solve's choice among kinds and starts, the joint path,
settling, results and the gripper's longer bound, and how the backend starts, follows and ends them and runs a step."""
from types import SimpleNamespace

import numpy as np
import pytest

from kinex_sim.core import ActionLayout, CommandGroup
from robotwin_adapter.backend import RoboTwinSim
from robotwin_adapter.configurations.basic.configuration import SIDES, SUBSTEPS
from robotwin_adapter.configurations.goal import mover
from robotwin_adapter.configurations.goal.configuration import GoalActions

UPRIGHT = [0., 0., 0., 1.]


def test_the_tcp_is_upstreams_gripper_centre_ahead_of_the_flange():
    down = np.array([0., .3, .2, 0., np.sqrt(.5), 0., np.sqrt(.5)])  # the flange's +x turned to point down
    assert mover.tcp(down) == pytest.approx(np.r_[0., .3, .2 - .12, down[3:]])  # gripper_bias along the flange's x
    assert mover.flange(mover.tcp(down)) == pytest.approx(down)


def test_a_rest_to_rest_quintic_takes_what_its_farthest_joint_needs():
    assert mover.rest_to_rest_s(1.) == pytest.approx(1.3873, abs=1e-3)  # 1 rad within 3 rad/s and 3 rad/s^2
    path = mover.quintic(np.zeros(6), np.r_[1., np.zeros(5)], .04)
    assert len(path) == 35 and path[-1] == pytest.approx(np.r_[1., np.zeros(5)])
    steps = np.diff([0., *[p[0] for p in path]])
    assert steps.max() <= 3. * .04 * 1.2  # about the velocity bound, the quintic's peak in the middle
    assert steps[0] < steps[10] > steps[-1]  # rest to rest
    assert len(mover.quintic(np.zeros(6), np.zeros(6), .04)) == 1


def test_a_usual_posture_lies_within_the_demonstrations_ranges_on_limited_joints():
    mean = np.asarray(mover.USUAL["left"]["mean"])
    assert mover.usual(mean, "left")
    folded = mean.copy()
    folded[1] = -1.  # joint2 below its range by more than the margin: the elbow folded the other way
    assert not mover.usual(folded, "left")
    folded[1] = -.1  # within the margin
    assert mover.usual(folded, "left")
    spun = mean.copy()
    spun[0] = 9.  # joint1's range spans more than a turn: not limited
    assert mover.usual(spun, "left")


def test_the_solve_prefers_a_usual_posture_and_relaxes_the_orientation_last():
    measured, home = np.asarray(mover.USUAL["left"]["mean"]) + .1, np.zeros(6)
    unusual = measured.copy()
    unusual[1] = -2.
    usual = measured + .2
    # From the measured joints the exact pose is usual: taken at once.
    assert mover.choose(lambda kind, start: usual, measured, home, "left")[1:] == ("exact", "measured")
    # The exact solve from the measured joints is unusual, from the usual posture usual: that one.
    picks = {("exact", "measured"): unusual, ("exact", "usual posture"): usual}
    labels = {"measured": 0, "usual posture": 1, "home": 2}

    def solve(kind, start):
        label = ["measured", "usual posture", "home"][min(range(3), key=lambda i: np.abs(start - [measured, np.asarray(mover.USUAL["left"]["mean"]), home][i]).max())]
        return picks.get((kind, label))

    joints, kind, start = mover.choose(solve, measured, home, "left")
    assert kind == "exact" and start == "usual posture" and joints is usual and labels[start] == 1
    # No exact solution: the free roll's, before the position's.
    picks = {("free roll", "measured"): usual, ("position", "measured"): usual}
    assert mover.choose(solve, measured, home, "left")[1] == "free roll"
    # Only unusual solutions: the first found.
    picks = {("exact", "home"): unusual}
    joints, kind, start = mover.choose(solve, measured, home, "left")
    assert joints is unusual and (kind, start) == ("exact", "home")
    assert mover.choose(lambda kind, start: None, measured, home, "left") == (None, None, None)


def test_a_goal_is_a_pose_whether_the_arm_arrives_and_whether_it_meets_something():
    pose, arrive, contact = mover.parse({"pose": [.1, 0., .2, *UPRIGHT]})
    assert arrive is True and contact is False and pose[:3] == pytest.approx([.1, 0., .2])
    assert mover.parse({"pose": [.1, 0., .2, *UPRIGHT], "arrive": False})[1] is False
    assert mover.parse({"pose": [.1, 0., .2, *UPRIGHT], "contact": True})[2] is True
    for goal, error in (({"pose": [0.] * 7}, "unit"), ({"pose": [.1, 0., .2, *UPRIGHT], "arrive": 1}, "true or false"),
                        ({"pose": [.1, 0., .2, *UPRIGHT], "contact": "yes"}, "contact is true or false"),
                        ({"pose": [.1, 0., .2, *UPRIGHT], "profile": "standard"}, "a move goal is"), ({}, "a move goal is")):
        with pytest.raises(ValueError, match=error):  # Refused, the executor's invalid goal
            mover.parse(goal)


def test_a_joint_move_runs_its_path_then_settles_and_reports_how_far_it_ended():
    path = mover.quintic(np.zeros(6), np.full(6, .5), .04)
    target = np.array([.3, 0., .2, *UPRIGHT])
    motion = mover.JointMove(target, True, path, "free roll", "measured")
    assert motion.observe(np.zeros(6), np.array([0., 0., .2, *UPRIGHT])) is None and motion.command is path[0]
    for point in path[:-1]:  # the arm follows its path a step behind
        assert motion.observe(point, target) is None
    assert motion.command is motion.goal
    # After the path's last step it checks, then every second step while it gains; within 0.005 rad it is done.
    assert motion.observe(np.full(6, .48), target) is None  # 0.02 rad behind
    assert motion.observe(np.full(6, .49), target) is None  # no check between
    assert motion.observe(np.full(6, .497), target) == "done"
    result = motion.result("done")
    assert result["stop_reason"] == "done" and result["ik"] == "free roll" and result["position_error_m"] == 0.
    assert motion.succeeded("done") and not motion.succeeded("blocked") and not motion.succeeded("ended")


def test_a_joint_move_that_stalls_outside_its_joint_tolerance_aborts_even_close_to_the_tcp_goal():
    path = mover.quintic(np.zeros(6), np.full(6, .5), .04)
    target = np.array([.3, 0., .2, *UPRIGHT])
    motion = mover.JointMove(target, True, path, "exact", "measured")
    motion.observe(np.zeros(6), target)
    for point in path[:-1]:
        motion.observe(point, target)
    stuck, short = np.full(6, .2), np.array([.299, 0., .2, *UPRIGHT])
    assert [motion.observe(stuck, short) for _ in range(3)] == [None, None, "blocked"]
    assert motion.result("blocked")["position_error_m"] == pytest.approx(.001)


def test_a_goal_that_declared_contact_succeeds_when_blocked():
    """An approach meant to meet an object: the same stall ends blocked, and the goal succeeds instead of aborting."""
    path = mover.quintic(np.zeros(6), np.full(6, .5), .04)
    target = np.array([.3, 0., .2, *UPRIGHT])
    motion = mover.JointMove(target, True, path, "exact", "measured", contact=True)
    motion.observe(np.zeros(6), target)
    for point in path[:-1]:
        motion.observe(point, target)
    stuck, short = np.full(6, .2), np.array([.28, 0., .2, *UPRIGHT])
    assert [motion.observe(stuck, short) for _ in range(3)] == [None, None, "blocked"]
    assert motion.succeeded("blocked") and motion.succeeded("done") and not motion.succeeded("ended")
    assert motion.result("blocked")["position_error_m"] == pytest.approx(.02)


def test_a_pose_passed_through_settles_to_the_coarser_bound():
    path = mover.quintic(np.zeros(6), np.full(6, .5), .04)
    target = np.array([.3, 0., .2, *UPRIGHT])
    motion = mover.JointMove(target, False, path, "exact", "measured")
    motion.observe(np.zeros(6), target)
    for point in path[:-1]:
        motion.observe(point, target)
    assert motion.observe(np.full(6, .48), target) == "done"  # within 0.03 rad


def test_the_movers_gripper_has_thirty_steps():
    active = mover.grip("release", {}, (.182, 1.))
    active.observe(.2)
    for step in range(1, mover.GRIP_STEPS):
        assert active.observe(.2 + .03 * step) is None or step >= 26
    grasp = mover.grip("grasp", {}, (.182, 1.))
    assert grasp.grasp and grasp.target == pytest.approx(.182)


# The backend's goals and step, on a robot that records its commands ---------------------------------------------


class Robot:
    """Upstream's robot as the backend's step commands it: every call, in order, and each arm's drive targets."""

    def __init__(self):
        self.calls, self.drive = [], {}

    def set_arm_joints(self, position, velocity, side):
        self.calls.append(("arm", side, tuple(np.round(position, 9)), tuple(np.round(velocity, 9))))
        self.drive[side] = np.array(position, dtype=float)

    def set_gripper(self, value, side):
        self.calls.append(("grip", side, float(value)))


def backend(configuration=None):
    """A backend without a scene: its layout, a recording robot, and joints and openings a test sets. The arms in
    following take their drive targets in a step's physics, and the openings in arriving are measured from then on.
    The stand-in solve puts every joint at the flange's x for any kind and start, and the TCP is 0.12 m ahead of a
    flange at the first joint's x."""
    sim = RoboTwinSim(configuration=configuration)
    robot = Robot()

    def physics():
        robot.calls.append(("physics",))
        for arm in sim.following:
            sim.measured[arm] = robot.drive[arm.removesuffix("_arm")].copy()
        sim.openings.update(sim.arriving)
    sim.env = SimpleNamespace(robot=robot, check_success=lambda: False, take_action_cnt=0,
                              scene=SimpleNamespace(step=physics))
    tip = {} if sim.goal is None else {"tip": "flange", "joint_targets": True}
    sim.layout = ActionLayout(
        tuple(f"{side}_{name}" for side in SIDES for name in (*(f"joint{i}" for i in range(1, 7)), "gripper")),
        tuple(group for offset, side in zip((0, 7), SIDES) for group in (
            CommandGroup(f"{side}_arm", tuple(range(offset, offset + 6)), (-10.,) * 6, (10.,) * 6, **tip),
            CommandGroup(f"{side}_gripper", (offset + 6,), (0.,), (1.,), scalar=True))))
    sim.steps, sim.done, sim.success = 0, False, False
    sim.following, sim.arriving = set(), {}
    sim.measured = {f"{side}_arm": np.zeros(6) for side in SIDES}
    sim.openings = {f"{side}_gripper": 1. for side in SIDES}
    sim._spans = {f"{side}_gripper": np.array([.182, 1.]) for side in SIDES}
    if sim.goal is not None:
        sim.executor = actions = GoalActions(sim)
        actions.joints = lambda group: sim.measured[group].copy()
        actions.opening = lambda group: sim.openings[group]
        actions.tcp_pose = lambda group: np.array([sim.measured[group][0] + .12, 0., 0., *UPRIGHT])
        actions.target = lambda side, flange: flange
        actions.solve = lambda side, target, kind, start, measured: np.full(6, target[0])
    return sim, robot


def test_a_backend_serves_goals_in_the_goal_configuration_only():
    for name in (None, "basic"):
        assert RoboTwinSim(configuration=name).actions == ()
    assert sorted((action.device, action.name, action.type) for action in RoboTwinSim(configuration="goal").actions) == [
        (f"{side}_{device}", operation, "custom_interfaces/action/Json") for side in SIDES
        for device, operation in (("arm", "move"), ("gripper", "grasp"), ("gripper", "release"))]
    for name in ("goals", "mover", "mover-joint", "goals-swing", "hexashell", "hexashell-joint", "depth", "v10"):
        with pytest.raises(ValueError, match="RoboTwin has no configuration"):
            RoboTwinSim(configuration=name)


def test_immediate_targets_set_the_arm_drives_once_and_the_grippers_every_substep():
    """Basic's step, and a goal step while no goal runs: each arm's drive targets once with zero velocity, then the
    native gripper setter for both grippers before each of the ten physics substeps."""
    action = np.r_[np.linspace(.1, .6, 6), .25, np.linspace(-.6, -.1, 6), .75]
    expected = [("arm", side, tuple(np.round(action[offset:offset + 6], 9)), (0.,) * 6)
                for side, offset in zip(SIDES, (0, 7))]
    expected += SUBSTEPS * [("grip", "left", .25), ("grip", "right", .75), ("physics",)]
    for configuration in (None, "basic", "goal"):
        sim, robot = backend(configuration)
        sim.step(action)
        assert robot.calls == expected, configuration
        assert (sim.steps, sim.env.take_action_cnt, sim.done, sim.goals) == (1, 1, False, {})
    assert np.array_equal(action, np.r_[np.linspace(.1, .6, 6), .25, np.linspace(-.6, -.1, 6), .75])  # the caller's


@pytest.mark.parametrize("configuration", ["basic", "goal"])
def test_timed_targets_drive_each_substep_and_clear_velocity_on_hold(configuration):
    from kinex_sim.runtime.world import WorldRuntime

    sim, robot = backend(configuration)
    sim.state = lambda: (np.zeros(14), np.zeros(14))
    world = WorldRuntime(sim, "realtime", lambda: None)
    world.commands.set_trajectory("left_arm", 0., [.06], [np.full(6, .06)])
    world.commands.set_trajectory("right_arm", 0., [0.], [np.full(6, .3)])

    def drives(side):
        return [call[2:] for call in robot.calls if call[:2] == ("arm", side)]

    # The last .02 s of the ramp occupies half of the second frame.
    for start, velocity in ((0., 1.), (.04, .5)):
        robot.calls.clear()
        assert world.tick()
        positions, velocities = zip(*drives("left"))
        expected = start + np.arange(1, SUBSTEPS + 1) * sim.period / SUBSTEPS * velocity
        assert np.array(positions) == pytest.approx(np.repeat(expected[:, None], 6, axis=1))
        assert np.all(np.array(velocities) == velocity)
        assert drives("right") == [((.3,) * 6, (0.,) * 6)]
    robot.calls.clear()
    assert world.tick()
    assert drives("left") == [((.06,) * 6, (0.,) * 6)]

    world.commands.set_trajectory("left_arm", world.time_s, [1.], [np.ones(6)])
    assert world.tick()
    world.hold("left_arm")
    robot.calls.clear()
    assert world.tick()
    assert drives("left") == [((0.,) * 6, (0.,) * 6)]


def test_the_goal_configuration_switches_each_device_between_goals_and_targets():
    from kinex_sim.runtime.world import WorldRuntime

    sim, robot = backend("goal")
    sim.state = lambda: (np.r_[np.zeros(6), 1., np.zeros(6), 1.], np.zeros(14))
    sim.executor.move = lambda group, goal: mover.JointMove(np.array([.1, 0., 0., *UPRIGHT]), True, [np.full(6, .4)],
                                                            "exact", "measured")
    world = WorldRuntime(sim, "realtime", lambda: None)
    result = []
    world.commands.set_trajectory("left_arm", 0., [.04], [np.full(6, .2)])
    for op in ("left_arm/move", "right_gripper/grasp"):
        world.start(op, {}, lambda status, fields: result.append((status, fields["stop_reason"])), lambda _: None)
    world.commands.set_trajectory("right_arm", 0., [.08], [np.full(6, .08)])
    assert world.tick()
    assert ("arm", "left", (.4,) * 6, (0.,) * 6) in robot.calls
    assert ("arm", "right", (.04,) * 6, (1.,) * 6) in robot.calls
    robot.calls.clear()
    world.commands.set_trajectory("left_arm", world.time_s, [.04], [np.full(6, .3)])
    world.release("left_arm", "replaced by a command")
    assert result == [("aborted", "ended")] and "right_gripper/grasp" in world.goals
    world.commands.set_group("right_gripper", [.7])
    world.release("right_gripper", "replaced by a command")
    assert result == [("aborted", "ended")] * 2
    assert world.tick()
    assert ("arm", "left", (.3,) * 6, (-2.5,) * 6) in robot.calls
    assert ("grip", "right", .7) in robot.calls


def test_a_move_runs_its_joint_path_as_joint_targets_then_settles_and_holds_its_solution():
    """A move sends one immediate target per frame while the other arm takes the world's targets.
    Once the arm is there it succeeds and holds the solution."""
    sim, robot = backend("goal")
    sim.following = {"left_arm"}
    sim.start("left_arm/move", {"pose": [.42, 0., 0., *UPRIGHT]})
    solution = np.full(6, mover.flange(np.array([.42, 0., 0., *UPRIGHT]))[0])  # the stand-in solve: .3
    path = mover.quintic(np.zeros(6), solution, sim.period)
    started = sim.goals["left_arm/move"]
    assert started["status"] is None and started["commands"]["left_arm"] == pytest.approx(path[0])
    assert started["feedback"] == {"position_error_m": pytest.approx(.3), "orientation_error_rad": 0., "steps": 0}
    action = np.r_[np.zeros(6), 1., np.full(6, .1), 1.]  # the world's action, targets for both arms
    for point in path:
        robot.calls.clear()
        sim.step(action)
        assert robot.calls[:2] == [("arm", "left", tuple(np.round(point, 9)), (0.,) * 6),
                                   ("arm", "right", (.1,) * 6, (0.,) * 6)]
    done = sim.goals["left_arm/move"]
    assert (done["status"], done["result"]["stop_reason"], done["result"]["ik"], sim.executor.active) == (
        "succeeded", "done", "exact", {})
    assert done["commands"]["left_arm"] == pytest.approx(solution) and done["result"]["steps"] == len(path)
    assert done["result"]["message"] == f"done: 0.000 m and 0.000 rad from the pose after {len(path)} steps"


def test_a_blocked_move_aborts_unless_it_declared_contact():
    """An arm that does not follow its path settles no nearer: blocked. The move aborts and the arm holds its
    measured joints, unless the goal declared contact: then it succeeds and the arm holds the solution."""
    for contact, status in ((False, "aborted"), (True, "succeeded")):
        sim, _ = backend("goal")
        sim.start("left_arm/move", {"pose": [.42, 0., 0., *UPRIGHT], "contact": contact})
        steps = 0
        while sim.goals["left_arm/move"]["status"] is None:
            sim.step(np.r_[np.zeros(6), 1., np.zeros(6), 1.])
            steps += 1
        ended = sim.goals["left_arm/move"]
        assert (ended["status"], ended["result"]["stop_reason"]) == (status, "blocked")
        held = np.full(6, .3) if contact else np.zeros(6)
        assert ended["commands"]["left_arm"] == pytest.approx(held)
        assert steps == len(mover.quintic(np.zeros(6), np.full(6, .3), sim.period)) + 2  # two settling checks


def test_a_move_that_cannot_be_taken_or_reached_ends_as_it_starts_and_an_end_holds_the_arm():
    sim, _ = backend("goal")
    sim.measured["left_arm"] = np.full(6, .05)
    sim.start("left_arm/move", {"pose": [.42, 0., 0., *UPRIGHT], "profile": "standard"})
    assert sim.goals["left_arm/move"] == {
        "status": "aborted", "feedback": None, "commands": {},
        "result": {"stop_reason": "invalid", "message": "a move goal is {pose, arrive, contact}, not ['pose', 'profile']"}}
    solve, sim.executor.solve = sim.executor.solve, lambda side, target, kind, start, measured: None  # no posture
    sim.start("left_arm/move", {"pose": [2., 0., 0., *UPRIGHT]})
    lost = sim.goals["left_arm/move"]
    assert (lost["status"], lost["feedback"], lost["commands"], sim.executor.active) == ("aborted", None, {}, {})
    assert lost["result"] == {"stop_reason": "unreachable", "pose": pytest.approx([.17, 0., 0., *UPRIGHT]),
                              "message": "unreachable: no arm posture puts the TCP within 0.015 m of the pose"}
    sim.executor.solve = solve
    sim.start("left_arm/move", {"pose": [.42, 0., 0., *UPRIGHT]})
    sim.step(np.r_[np.zeros(6), 1., np.zeros(6), 1.])
    sim.measured["left_arm"] = np.full(6, .07)
    sim.end("left_arm/move", "stopped")
    ended = sim.goals["left_arm/move"]
    assert (ended["status"], ended["result"]["stop_reason"], sim.executor.active) == ("aborted", "ended", {})
    assert ended["result"]["message"].startswith("stopped: ") and ended["result"]["steps"] == 1
    assert ended["commands"]["left_arm"] == pytest.approx(np.full(6, .07))
    sim.end("left_arm/move", "stopped")  # none runs: nothing to end
    assert sim.goals["left_arm/move"] is ended


def test_a_grasp_and_a_release_command_the_grip_and_end_by_the_measured_opening():
    sim, robot = backend("goal")
    action = np.r_[np.zeros(6), 1., np.zeros(6), 1.]
    sim.start("left_gripper/grasp", {})
    assert sim.goals["left_gripper/grasp"]["commands"] == {"left_gripper": [0.]}
    sim.arriving = {"left_gripper": .19}  # the fingers at their stop: nothing is between them
    sim.step(action)
    assert ("grip", "left", 0.) in robot.calls and ("grip", "right", 1.) in robot.calls
    closed = sim.goals["left_gripper/grasp"]
    assert (closed["status"], closed["commands"]) == ("succeeded", {"left_gripper": [0.]})
    assert closed["result"] == {"stop_reason": "reached", "opening": .19, "steps": 1,
                                "message": "reached: opening 0.190 after 1 steps"}
    sim.start("left_gripper/release", {"opening": .6})
    sim.arriving = {"left_gripper": .59}
    sim.step(action)
    opened = sim.goals["left_gripper/release"]
    assert (opened["status"], opened["result"]["stop_reason"], opened["commands"]) == (
        "succeeded", "reached", {"left_gripper": [.6]})
    sim.start("left_gripper/release", {"opening": 2.})
    assert sim.goals["left_gripper/release"]["result"]["stop_reason"] == "invalid"
    # Fingers that creep open neither arrive nor stall: the release is late after the goal's steps.
    sim.openings["right_gripper"] = .2
    sim.start("right_gripper/release", {})
    for step in range(1, mover.GRIP_STEPS + 1):
        sim.arriving = {"right_gripper": .2 + .01 * step}
        sim.step(action)
    late = sim.goals["right_gripper/release"]
    assert (late["status"], late["result"]["stop_reason"], late["result"]["steps"]) == ("aborted", "late", mover.GRIP_STEPS)
    assert late["commands"] == {"right_gripper": [1.]}
