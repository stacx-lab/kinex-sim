"""The hexashell configuration's arms without Isaac: the chain and its inverse kinematics, lines and swings and
their steps, and the goals on a stand-in pair of arms whose joints follow their targets."""
import math
from pathlib import Path

import numpy as np
import pytest
from robodojo_adapter import move
from robodojo_adapter.configurations.hexashell import controller as G
from robodojo_adapter.configurations.hexashell import kinematics as H
from robodojo_adapter.configurations.hexashell.arm import held_way
from robodojo_adapter.configurations.hexashell.configuration import configuration
from robodojo_adapter.configurations.hexashell.gripper import finger_gap
from robodojo_adapter.configurations.hexashell.parameters import STOP_LAG_M

URDF = Path(__file__).resolve().parents[4] / "simulators/robodojo/rigs/robodojo-arx-x5/devices/left_arm/arm.urdf"
JOINTS = H.urdf_joints(URDF, [f"joint{i}" for i in range(1, 7)])
TABLE = .765


def chain(side="left"):
    x = -.3 if side == "left" else .3
    return H.ArmChain(side, H.homogeneous(H.rot_z(math.pi / 2), (x, -.45, TABLE)), JOINTS, move.TCP, TABLE)


class Station:
    """Two arms whose joints go at most 0.2 rad a step toward their targets, and grippers whose reading goes a
    fifth of the range a step toward the opening asked and stops on what is between the fingers (width, as a
    reading). floor: a height the grasp point cannot go below, as something under the hand."""

    def __init__(self, config=configuration, executor=G.Arms):
        self.q = {side: np.zeros(6) for side in G.SIDES}
        self.grip = dict.fromkeys(G.SIDES, 1.)
        self.width = dict.fromkeys(G.SIDES, 0.)
        self.floor = {}
        self.configuration = config
        self.arms = executor(self, {side: chain(side) for side in G.SIDES})

    def joints(self, side):
        return self.q[side].copy()

    def reading(self, side):
        return self.grip[side]

    def step(self):
        for side, values in self.arms.commands().items():
            name = side.partition("_")[0]
            if side.endswith("_arm"):
                new = self.q[name] + np.clip(values - self.q[name], -.2, .2)
                if self.arms.chains[name].grasp_pose(new)[2, 3] >= self.floor.get(name, -1.):
                    self.q[name] = new
            else:
                moved = self.grip[name] + float(np.clip(values[0] - self.grip[name], -.2, .2))
                self.grip[name] = max(self.width[name], moved) if values[0] < self.grip[name] else moved
        self.arms.stepped()

    def run(self, operation, goal, limit=200):
        self.arms.start(operation, goal)
        for _ in range(limit):
            if self.arms.goals[operation]["status"]:
                break
            self.step()
        report = self.arms.goals[operation]
        assert report["status"] in ("succeeded", "aborted")
        return report["result"]

    def pose(self, side, xyz, pitch, yaw, roll=0.):
        """A world pose, by its point and the hand's angles, as the arm's goals take it: in its base."""
        world = H.homogeneous(H.rotation_of(pitch, yaw, roll), xyz)
        return [float(v) for v in H.seven(np.linalg.inv(self.arms.chains[side].base) @ world)]


def test_the_hand_points_as_its_angles_say_and_poses_convert_both_ways():
    down = H.rotation_of(90, 0, 0)
    assert down[:, 0] == pytest.approx([0, 0, -1], abs=1e-12)  # the hand's x, its pointing direction
    assert down[:, 1] == pytest.approx([-1, 0, 0], abs=1e-12)  # the fingers close along world x at yaw 0
    assert H.rotation_of(0, 0, 0)[:, 0] == pytest.approx([0, 1, 0], abs=1e-12)  # level, away from the robot
    assert H.rotation_of(0, 90, 0)[:, 0] == pytest.approx([-1, 0, 0], abs=1e-12)  # to the robot's left
    for angles in ((30., 40., -20.), (0., -120., 90.), (75., 10., 0.)):
        assert H.angles_of(H.rotation_of(*angles)) == pytest.approx(angles, abs=1e-9)
    assert H.angles_of(H.rotation_of(90, 35, 0)) == pytest.approx((90., 35., 0.), abs=1e-6)
    pose = H.homogeneous(H.rotation_of(40, -70, 15), (.1, -.2, .9))
    assert np.allclose(H.matrix(H.seven(pose)), pose, atol=1e-12)
    half = H.homogeneous(H.rotation_of(0, 180, 0) @ H.rot_x(math.pi), (0, 0, 0))  # a half turn's quaternion
    assert np.allclose(H.matrix(H.seven(half)), half, atol=1e-9)
    assert H.angle_between(down, H.finger_flip(down)) == pytest.approx(math.pi)


def test_the_arm_starts_level_over_the_table_and_its_kinematics_invert():
    arm = chain()
    start = arm.grasp_pose(np.zeros(6))
    assert H.angles_of(start[:3, :3]) == pytest.approx((0., 0., 0.), abs=1e-6)
    assert start[0, 3] == pytest.approx(-.3, abs=1e-3) and start[2, 3] > TABLE + .1
    target = H.homogeneous(H.rotation_of(90, 0, 0), (-.2, -.2, .85))
    best, found = H.solve(arm, target, np.zeros(6))
    assert best.reached and best.clear and any(best is one for one in found) and np.allclose(arm.grasp_pose(best.q), target, atol=2e-3)
    assert arm.within_range(best.q) and not arm.clearance_problems(best.q)
    jac, pose = arm.jacobian(best.q)  # the Jacobian is the grasp point's
    step = np.full(6, 1e-6)
    assert np.allclose(arm.grasp_pose(best.q + step)[:3, 3] - pose[:3, 3], jac[:3] @ step, atol=1e-9)
    # Out of reach: the closest miss, not a solution.
    far, _ = H.solve(arm, H.homogeneous(H.rotation_of(90, 0, 0), (-.2, .6, .85)), np.zeros(6))
    assert not far.reached and far.pos_err > .1
    # Pointing down, the fingertips reach 1.3 cm beyond the grasp point: it clears the table from 1.5 cm up.
    assert arm.lowest_z(H.rotation_of(90, 0, 0)) == pytest.approx(TABLE + .015)
    low, _ = H.solve(arm, H.homogeneous(H.rotation_of(90, 0, 0), (-.2, -.2, TABLE + .005)), np.zeros(6))
    assert low.problems == ["fingertips into the table"]
    assert len(arm.link_points(np.zeros(6))) == len(arm.link_points(best.q))


def test_a_line_keeps_the_grasp_point_on_it_and_a_swing_curves():
    arm = chain()
    start = np.zeros(6)
    target = H.homogeneous(H.rotation_of(90, 0, 0), (-.2, -.2, .85))
    goal, _ = H.solve(arm, target, start)
    path, why = H.line_path(arm, start, goal.q, arm.grasp_pose(goal.q))
    assert why == "" and path.kind == "line" and np.allclose(path.waypoints[-1], goal.q)
    a, b = arm.grasp_pose(start)[:3, 3], target[:3, 3]
    for q in path.waypoints:
        p = arm.grasp_pose(q)[:3, 3]
        t = float((p - a) @ (b - a)) / float((b - a) @ (b - a))
        assert np.linalg.norm(p - (a + t * (b - a))) < 1e-3
    gentle, fast = H.actions_for(path, H.GENTLE), H.actions_for(path, H.FAST)
    assert np.allclose(gentle[-1], goal.q) and np.allclose(fast[-1], goal.q) and len(fast) <= len(gentle)
    for actions, limit in ((gentle, H.GENTLE.line_m), (fast, H.FAST.cruise_m)):
        points = [a] + [arm.grasp_pose(q)[:3, 3] for q in actions]
        assert max(np.linalg.norm(np.diff(points, axis=0), axis=1)) <= limit + 2e-3
    swing, why = H.swing_path(arm, start, goal.q)
    off, dip = H.swing_curve(arm, start, goal.q)
    assert why == "" and swing.kind == "swing" and off > 0 and dip >= 0
    assert max(np.max(np.abs(np.diff([start, *H.actions_for(swing, H.GENTLE)], axis=0)), axis=1)) <= H.GENTLE.joint + 1e-9
    # The same path in more steps, for two arms in step; never fewer.
    assert len(H.stretch(gentle, start, len(gentle) + 5)) == len(gentle) + 5
    assert np.allclose(H.stretch(gentle, start, len(gentle) + 5)[-1], goal.q) and H.stretch(gentle, start, 2) is gentle
    # A line through the table is refused with the share of the way where it goes in.
    under = H.homogeneous(H.rotation_of(90, 0, 0), (-.2, -.2, TABLE - .05))
    q_under = H.refine(arm, under, goal.q).q
    assert "runs into the table" in H.line_path(arm, goal.q, q_under, under)[1]


def test_a_move_plans_its_steps_and_reaches_its_pose():
    station = Station()
    goal = station.pose("left", (-.2, -.2, .85), 90, 0)
    plan = station.arms.call("left_arm/plan", {"pose": goal})
    assert plan["reachable"] and plan["path"] == "line" and plan["reason"] == "" and plan["nearby"] == []
    assert plan["pose"] == pytest.approx(goal, abs=2e-3) and not plan["near_other_arm"]
    assert np.allclose(station.q["left"], 0)  # a plan moves nothing
    result = station.run("left_arm/move", {"pose": goal})
    assert result["stop_reason"] == "reached" and result["path"] == "line" and not result["flipped"]
    assert result["steps"] == plan["steps"] - 2 == result["planned"] == result["sent"]
    assert result["position_error_m"] < 2e-3 and result["lag_m"] < 1e-3 and result["held"] == ""
    assert result["pose"] == pytest.approx(goal, abs=2e-3) and station.arms.goals["left_arm/move"]["status"] == "succeeded"
    assert station.run("left_arm/move", {"pose": goal, "gentle": True})["steps"] <= 1  # already there
    # A pose a few mm too low for the fingertips is raised to the lowest height that clears the table.
    low = station.run("left_arm/move", {"pose": station.pose("left", (-.2, -.2, TABLE + .012), 90, 0)})
    assert low["stop_reason"] == "reached" and low["raised_m"] == pytest.approx(.003)
    assert station.arms.tcp("left")[2, 3] == pytest.approx(TABLE + .015, abs=1e-3)
    home = station.run("left_arm/home", {})
    assert home["stop_reason"] == "reached" and home["lifted_first"] is True and np.allclose(station.q["left"], 0, atol=.01)


def test_a_pose_out_of_reach_moves_nothing_and_names_what_is_reachable():
    station = Station()
    far = station.run("left_arm/move", {"pose": station.pose("left", (-.2, .6, .85), 90, 0)})
    assert far["stop_reason"] == "unreachable" and far["reason"].startswith("out of the left arm's reach")
    assert far["steps"] == 0 and np.allclose(station.q["left"], 0) and "pose" not in far
    assert station.arms.goals["left_arm/move"]["status"] == "aborted"
    # Straight down too far forward: a flatter pitch at the same point gets there.
    steep = station.arms.call("left_arm/plan", {"pose": station.pose("left", (-.3, .12, .85), 90, 0)})
    assert not steep["reachable"] and {a["change"] for a in steep["nearby"]} >= {"pitch"}
    offered = next(a for a in steep["nearby"] if a["change"] == "pitch")
    assert station.arms.call("left_arm/plan", {"pose": offered["pose"]})["reachable"]
    # Below the table top.
    under = station.arms.call("left_arm/plan", {"pose": station.pose("left", (-.2, -.2, TABLE - .01), 90, 0)})
    assert not under["reachable"] and "table top" in under["reason"]
    assert under["nearby"][0]["change"] == "lowest_height"
    for goal in ({}, {"pose": [0] * 6}, {"pose": [0] * 7}, {"pose": far.get("pose", [0, 0, .2, 0, 0, 0, 1]), "path": "arc"},
                 {"pose": [0, 0, .2, 0, 0, 0, 1], "speed": 1}, {"pose": [0, 0, .2, 0, 0, 0, 1], "steps": 0}):
        station.arms.start("left_arm/move", goal)
        report = station.arms.goals["left_arm/move"]
        assert report["result"]["stop_reason"] == "invalid" and report["commands"] == {}, goal
    with pytest.raises(G.Refused):
        station.arms.call("left_arm/plan", {"pose": [0] * 6})


def test_an_arm_that_meets_something_stops_and_says_which_way_it_was_held():
    station = Station()
    assert station.run("left_arm/move", {"pose": station.pose("left", (-.2, -.2, .90), 90, 0)})["stop_reason"] == "reached"
    station.floor["left"] = .86  # something under the hand
    down = station.run("left_arm/move", {"pose": station.pose("left", (-.2, -.2, .78), 90, 0)})
    assert down["stop_reason"] == "stalled" and down["sent"] < down["planned"] and down["held"] == "up"
    assert down["fingertips_resting"] and down["lag_m"] > STOP_LAG_M
    assert station.arms.tcp("left")[2, 3] >= .86 - 1e-9
    # It holds where it stopped, not pushing on: its command is where it is.
    assert np.allclose(station.arms.command["left"], station.q["left"])
    # A press meant to meet resistance is sent to its end, and its lag is its success.
    press = station.run("left_arm/move", {"pose": station.pose("left", (-.2, -.2, .84), 90, 0), "contact": True})
    assert press["stop_reason"] == "blocked" and press["sent"] == press["planned"] and press["contact"]
    assert station.arms.goals["left_arm/move"]["status"] == "succeeded"
    assert held_way([0, 0, -.02], [0, 0, -.1]) == "up" and held_way([0, 0, .02], [0, 0, .1]) == "down"
    assert held_way([.02, 0, 0], [.1, 0, 0]) == "back" and held_way([0, .02, 0], [.1, 0, 0]) == "sideways"


def test_a_gripper_is_judged_by_its_reading_and_a_slip_stops_the_carry():
    station = Station()
    station.run("left_arm/move", {"pose": station.pose("left", (-.2, -.2, .82), 90, 0)})
    empty = station.run("left_gripper/grasp", {})
    assert empty["stop_reason"] == "reached" and not empty["holding"] and empty["reading"] == pytest.approx(0, abs=1e-9)
    assert station.run("left_gripper/release", {})["reading"] == pytest.approx(1.)
    station.width["left"] = .3  # something between the fingers: the reading stops on it
    caught = station.run("left_gripper/grasp", {})
    assert caught["holding"] and caught["reading"] == pytest.approx(.3) and not caught["fingers_blocked"]
    assert caught["width_m"] == pytest.approx(finger_gap(.3, True)) and station.arms.carrying("left")
    assert station.arms.commands()["left_gripper"] == [0.]  # it keeps squeezing
    lifted = station.run("left_arm/move", {"pose": station.pose("left", (-.2, -.2, .90), 90, 0)})
    assert lifted["stop_reason"] == "reached" and lifted["holding"] and not lifted["dropped"]
    # What it holds slips out on the way: the rest of the carry is not sent.
    station.arms.start("left_arm/move", {"pose": station.pose("left", (-.05, -.3, .90), 90, 0)})
    station.step()
    station.width["left"], station.grip["left"] = 0., 0.
    while not station.arms.goals["left_arm/move"]["status"]:
        station.step()
    slipped = station.arms.goals["left_arm/move"]["result"]
    assert slipped["stop_reason"] == "dropped" and slipped["dropped"] and slipped["sent"] < slipped["planned"]
    assert not station.arms.carrying("left")
    # Fingers that hardly close are blocked; an open that stops short of what it held may still be on it.
    station.run("left_gripper/release", {})
    station.width["left"] = .9
    assert station.run("left_gripper/grasp", {})["fingers_blocked"]
    station.width["left"] = .3
    station.run("left_gripper/release", {})
    assert station.run("left_gripper/grasp", {})["holding"]
    station.grip["left"], real = .3, station.step

    def held(self=station):  # the fingers stay on it: the reading cannot open past it
        real()
        self.grip["left"] = min(self.grip["left"], .35)
    station.step = held
    stuck = station.run("left_gripper/release", {})
    assert stuck["stop_reason"] == "caught" and stuck["opened_short"]
    assert station.arms.goals["left_gripper/release"]["status"] == "aborted"
    for operation, goal in (("left_gripper/grasp", {"opening": 0}), ("left_gripper/release", {"opening": 2})):
        station.arms.start(operation, goal)
        assert station.arms.goals[operation]["result"]["stop_reason"] == "invalid"


def test_two_arms_move_in_the_same_steps_and_are_told_when_they_would_meet():
    station = Station()
    left, right = station.pose("left", (-.25, -.15, .90), 60, 0), station.pose("right", (.25, -.2, .85), 90, 0)
    plan = station.arms.call("left_arm/plan", {"pose": left, "other": {"pose": right}})
    assert plan["reachable"] and plan["other"]["reachable"] and plan["clash"] == ""
    steps = max(plan["steps"], plan["other"]["steps"]) - 2
    for side, pose in (("left", left), ("right", right)):
        station.arms.start(f"{side}_arm/move", {"pose": pose, "steps": steps, "together": True})
    count = 0
    while not all(station.arms.goals[f"{side}_arm/move"]["status"] for side in G.SIDES):
        station.step()
        count += 1
    results = {side: station.arms.goals[f"{side}_arm/move"]["result"] for side in G.SIDES}
    assert {r["stop_reason"] for r in results.values()} == {"reached"} and count == steps
    assert results["left"]["planned"] == results["right"]["planned"] == steps
    # Both to the same place: they would meet on the way.
    crossed = station.arms.call("left_arm/plan", {"pose": station.pose("left", (.0, -.2, .85), 90, 0),
                                                 "other": {"pose": station.pose("right", (.0, -.2, .85), 90, 0)}})
    assert "come within" in crossed["clash"]
    # One arm stopping early stops the other that moves together with it.
    station = Station()
    for side, x in (("left", -.2), ("right", .2)):
        assert station.run(f"{side}_arm/move", {"pose": station.pose(side, (x, -.2, .95), 90, 0)})["stop_reason"] == "reached"
    station.floor["left"] = .90
    for side, x in (("left", -.2), ("right", .2)):
        station.arms.start(f"{side}_arm/move", {"pose": station.pose(side, (x, -.2, .78), 90, 0), "together": True,
                                                "gentle": True})
    for _ in range(60):
        station.step()
    results = {side: station.arms.goals[f"{side}_arm/move"]["result"] for side in G.SIDES}
    assert results["left"]["stop_reason"] == "stalled" and results["right"]["stop_reason"] == "partner"
    assert results["right"]["sent"] < results["right"]["planned"] and station.arms.tcp("right")[2, 3] > .80


def test_a_goal_ended_holds_the_arm_where_it_is():
    station = Station()
    station.arms.start("left_arm/move", {"pose": station.pose("left", (-.2, -.2, .85), 90, 0)})
    for _ in range(3):
        station.step()
    station.arms.end("left_arm/move", "stopped")
    report = station.arms.goals["left_arm/move"]
    assert report["status"] == "aborted" and report["result"]["stop_reason"] == "ended"
    assert report["result"]["message"] == "stopped" and np.allclose(report["commands"]["left_arm"], station.q["left"])
    at = station.q["left"].copy()
    for _ in range(5):
        station.step()
    assert np.allclose(station.q["left"], at)


@pytest.mark.parametrize("replacement", ["home", "move"])
def test_replacing_an_arm_goal_preserves_the_first_command(replacement):
    station = Station()
    arms = station.arms
    move = {"pose": station.pose("left", (-.2, -.2, .85), 90, 0)}
    arms.start("left_arm/move", move)
    for _ in range(4):
        station.step()
    arms.start("left_arm/home", {"unexpected": True})
    assert arms.goals["left_arm/home"]["result"]["stop_reason"] == "invalid"
    assert "left_arm/move" in arms.active
    old, new = "left_arm/move", "left_arm/home"
    if replacement == "move":
        arms.start(new, {})
        station.step()
        old, new = new, old
    assert old in arms.active
    arms.start(new, move if replacement == "move" else {})
    first = arms.goals[new]["commands"]["left_arm"].copy()
    arms.end(old, "replaced by a newer goal")  # the world settles the old goal
    assert arms.goals[old]["status"] == "aborted"
    assert not np.allclose(first, station.joints("left"))
    assert arms.commands()["left_arm"] == pytest.approx(first)


def test_backend_binds_plan_grasp_and_grasped_to_one_controller_per_reset(monkeypatch):
    from robodojo_adapter.backend import RoboDojoSim
    from robodojo_adapter.native.environment import Environment

    # Supply the native measurements, leaving the real configuration, URDF loader and dispatch in place.
    sim = RoboDojoSim(configuration="hexashell")
    monkeypatch.setattr(Environment, "reset", lambda *args: None)
    monkeypatch.setattr(Environment, "urdf", URDF)
    monkeypatch.setattr(sim, "joint_names", lambda side: [f"joint{i}" for i in range(1, 7)])
    monkeypatch.setattr(sim, "arm_base", lambda side: chain(side).base)
    monkeypatch.setattr(sim, "joints", lambda side: np.zeros(6))
    readings = {"left": 1., "right": 1.}
    monkeypatch.setattr(sim, "reading", readings.get)
    sim.reset(sim.default_task, 0)
    initial = sim.executor
    goal = {"pose": Station().pose("left", (-.2, -.2, .85), 90, 0)}
    assert sim.call("left_arm/plan", goal)["reachable"] and not sim.goals
    sim.start("left_gripper/grasp", {})
    readings["left"] = .3
    for _ in range(3):
        sim.executor.stepped()
    assert sim.goals["left_gripper/grasp"]["result"]["holding"]
    assert sim.grasped == {"left_gripper": True, "right_gripper": False}

    sim.reset(sim.default_task, 1)
    assert sim.executor is not initial and not sim.goals
    assert sim.grasped == {"left_gripper": False, "right_gripper": False}


@pytest.fixture
def visual():
    from robodojo_adapter.configurations.visual.configuration import VisualArms, configuration as visual_config
    return Station(visual_config, VisualArms)


@pytest.mark.parametrize("side", G.SIDES)
def test_visual_recomputes_from_measured_joints_and_turns_about_fixed_base_axes(visual, side):
    arms, name = visual.arms, f"{side}_arm/move"
    base = arms.chains[side].base
    initial = np.linalg.inv(base) @ arms.tcp(side)
    arms.start(name, {"delta_m": [.03, 0., .03]})
    assert "pose" not in arms.goals[name]["feedback"]
    # An uncommanded sideways displacement after acceptance must be corrected.
    visual.q[side][0] += .05
    arms.stepped()
    assert arms.goals[name]["feedback"]["steps"] == 1
    assert arms.command[side][0] < visual.q[side][0]
    for _ in range(11):
        if name not in arms.active:
            break
        visual.step()
    result = arms.goals[name]["result"]
    assert result["stop_reason"] == "reached" and "pose" not in result
    lifted = np.linalg.inv(base) @ arms.tcp(side)
    assert lifted[:3, 3] - initial[:3, 3] == pytest.approx([.03, 0., .03], abs=.002)
    for turn in ([.08, -.06, .04], [.04, .1, -.07]):
        before = np.linalg.inv(base) @ arms.tcp(side)
        assert visual.run(name, {"rotvec_rad": turn})["stop_reason"] == "reached"
        after = np.linalg.inv(base) @ arms.tcp(side)
        assert after[:3, 3] == pytest.approx(before[:3, 3], abs=.002)
        assert H.angle_between(after[:3, :3], H.exp_so3(np.array(turn)) @ before[:3, :3]) <= .035


def test_visual_refuses_absolute_or_large_moves_and_holds_on_stall_stop_and_drop(visual):
    arms, name = visual.arms, "left_arm/move"
    for goal in ({}, {"pose": [0] * 7}, {"delta_m": [.04, .04, 0]}, {"rotvec_rad": [0, 0, .36]},
                 {"delta_m": [0, True, 0]}, {"rotvec_rad": [0, 0, float("nan")]}):
        assert visual.run(name, goal)["stop_reason"] == "invalid"
    visual.floor["left"] = 10.
    goal = {"delta_m": [0, 0, .03]}
    assert visual.run(name, goal)["stop_reason"] == "stalled"
    assert np.array_equal(arms.command["left"], visual.q["left"])
    arms.start(name, goal)
    arms.end(name, "stopped")
    assert arms.goals[name]["result"]["stop_reason"] == "ended"
    assert "pose" not in arms.goals[name]["result"]
    assert np.array_equal(arms.command["left"], visual.q["left"])
    visual.width["left"] = .22
    assert visual.run("left_gripper/grasp", {})["holding"] and arms.carrying("left")
    arms.start(name, goal)
    visual.width["left"] = 0.
    visual.step()
    visual.step()
    assert arms.goals[name]["result"]["stop_reason"] == "dropped"
    assert not arms.carrying("left")
    assert visual.run("left_gripper/release", {"opening": .7})["reading"] == pytest.approx(.7)


def test_visual_holds_a_partial_turn_at_the_elbow_limit(visual):
    name = "left_arm/move"
    assert visual.run(name, {"delta_m": [.04, 0., 0.]})["stop_reason"] == "reached"
    # Turning about the grip center here would require the elbow to go below its lower limit.
    result = visual.run(name, {"rotvec_rad": [.08, -.06, .04]})
    assert result["stop_reason"] == "stalled" and result["steps"] <= 12
    assert visual.arms.goals[name]["status"] == "aborted"
    assert visual.q["left"][2] == pytest.approx(visual.arms.chains["left"].low[2])
    assert np.array_equal(visual.arms.command["left"], visual.q["left"])
