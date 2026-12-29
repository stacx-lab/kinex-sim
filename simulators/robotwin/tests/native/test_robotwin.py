"""Pinned RoboTwin acceptance: timing, native gripper mapping, episodes, rendering and every task.

Each load builds the scene and runs upstream's expert dry run, so the every-task
sweep runs only with KINEX_SIM_ALL_TASKS=1.
"""
import json
import os

import numpy as np
import pytest
import yaml

from kinex_sim.catalog import tasks
from kinex_sim.catalog.robots import setup
from robotwin_adapter.backend import RoboTwinSim, in_runtime

CATALOG = tasks(name="robotwin")
SELECTED = list(CATALOG) if os.environ.get("KINEX_SIM_ALL_TASKS") else [
    "robotwin/handover-block-aloha-agilex", "robotwin/shake-bottle-aloha-agilex",
    "robotwin/adjust-bottle-aloha-agilex-hard",
]


def physics(sim):
    entities = [sim.env.robot.left_entity, sim.env.robot.right_entity]
    return np.concatenate([np.r_[e.get_qpos(), e.get_qvel()] for e in entities])


@pytest.fixture(scope="module")
def sim():
    sim = RoboTwinSim(max_steps=40)
    sim.configure_spectators()
    sim.load("handover_block", 3)
    # Seed 3 is upstream's fourth evaluated scene, not its native seed 3.
    from robotwin_adapter.backend import native_seed
    assert sim.measures() == {"native_seed": native_seed("handover_block", 3)} and not sim.success
    yield sim
    sim.close()


@pytest.fixture(scope="module", autouse=True)
def start(sim):
    """The physics the episode starts from."""
    return physics(sim)


def test_native_period_layout_and_gripper_mapping(sim):
    assert sim.period == pytest.approx(.04) and sim.steps == 0 and sim.time_s == 0
    assert sim.layout.joint_names[6] == "left_gripper" and sim.layout.joint_names[13] == "right_gripper"
    assert [d.kind for d in sim.devices] == ["joint", "gripper", "joint", "gripper", "rgbd", "rgbd", "rgbd"]
    target = sim.state()[0]
    target[[6, 13]] = .5
    for _ in range(25):
        sim.step(target)
    assert sim.steps == 25 and sim.time_s == pytest.approx(1.)
    robot = sim.env.robot
    lower, upper = robot.left_gripper_scale
    # Upstream's normalized command: finger drive target = lower + v * (upper - lower).
    assert robot.left_gripper[0][0].get_drive_target()[0] == pytest.approx(lower + .5 * (upper - lower), abs=1e-6)
    assert sim.state()[0][6] == pytest.approx(.5, abs=.02)
    finger = robot.left_entity.get_qpos()[robot.left_entity.get_active_joints().index(robot.left_gripper[0][0])]
    assert sim.state()[0][6] == pytest.approx((finger - lower) / (upper - lower))


def test_rendering_and_spectators_leave_physics_unchanged(sim):
    before = physics(sim)
    images = {camera: sim.render(camera) for camera in sim.cameras}
    for camera, image in images.items():
        assert image.shape == (240, 320, 3) and image.std() > 1
        depth = sim.render_depth(camera)
        assert depth.dtype == np.float32 and (depth > 0).mean() > .9
    for view in sim.spectators:
        frame = sim.render_spectators()[view.name]
        assert frame.shape == (720, 960, 3) and frame.std() > 1
        fx, fy, cx, cy = sim.spectator_intrinsics(view.name)
        assert fx == pytest.approx(fy) and (cx, cy) == pytest.approx((479.5, 359.5))
    np.testing.assert_array_equal(before, physics(sim))


def test_profile_intrinsics_and_depth_range_match_rendering(tmp_path, sim):
    setup("robotwin", tmp_path)
    for camera in sim.cameras:
        profile = yaml.safe_load((tmp_path / ".kinex/devices" / camera / "profile.yaml").read_text())
        color = profile["color"]
        pinhole = [color["projection"][k] for k in ("fx", "fy", "cx", "cy")]
        assert [color["width"], color["height"], *pinhole] == pytest.approx(sim.intrinsics(camera))
        depth = sim.render_depth(camera)
        span = profile["depth"]["valid_range_m"]
        assert (depth > 0).mean() > .9 and span["min"] <= depth[depth > 0].min()


def test_a_seed_repeats_its_episode_which_ends_at_its_step_limit(sim, start):
    while not sim.done:
        sim.step(sim.state()[0])
    assert sim.steps == 40
    with pytest.raises(RuntimeError, match="done"):
        sim.step(sim.state()[0])
    again = RoboTwinSim(cameras=())
    try:
        again.load("handover_block", 3)
        np.testing.assert_allclose(start, physics(again), atol=1e-6)
    finally:
        again.close()


def test_a_failed_expert_leaves_only_an_instruction_without_placeholders():
    """handover_block has one such instruction; lift_pot has none, so its episode refuses to start."""
    sim = RoboTwinSim()
    sim.expert_error = "ValueError: no grasp"
    with in_runtime() as root:
        def drawn(task):
            return sim._instruction(root, {"task_name": task, "eval_instruction": "seen"}, {"info": {}}, 100000)
        assert drawn("handover_block").startswith("Grab the red block")
        with pytest.raises(RuntimeError, match="lift_pot native seed 100000: .*ValueError: no grasp"):
            drawn("lift_pot")


@pytest.mark.parametrize("task", SELECTED)
def test_catalog_task_loads_and_steps(task):
    sim = RoboTwinSim(cameras=())
    try:
        entry = CATALOG[task]
        sim.load(task.split("/", 1)[1], entry.get("seed", 0))
        limit = int(sim.env.step_lim)
        if entry["task_config"] == "demo_randomized":
            limit = 3 * limit // 2
        assert entry["max_steps"] == limit and sim.max_steps is None
        assert sim.task == entry["native_task"]
        if sim.task == "adjust_bottle":
            assert sim.description["context"]["assigned_arm"] in {"left", "right"}
        assert not sim.done and sim.description["instruction"]
        sim.step(sim.state()[0])
        assert sim.steps == 1 and np.isfinite(sim.state()[0]).all()
        assert sim.reward == float(sim.success)
    finally:
        sim.close()


def test_a_scene_changes_once_when_a_hand_comes_near(event="target"):
    """The scene option event: the target is knocked aside as the open hand comes to it. The episode has more steps and
    its own verdict, and a scene without the event is refused."""
    import transforms3d as t3d
    from kinex_sim.catalog import simulator
    from kinex_sim.catalog.robots import catalog_profiles
    from robotwin_adapter.backend import seed_table
    from robotwin_adapter.events import EXTRA_S, NEAR_M, bounds, gap

    scenes = json.loads(seed_table("demo_randomized").with_name("events-demo_randomized.json").read_text())["tasks"]
    task, seed, entry = next((t, int(s), e[event]) for t, seeds in scenes.items() for s, e in seeds.items() if event in e)
    sim = RoboTwinSim(cameras=(), configuration="goal", max_steps=100)
    try:
        name = f"{task.replace('_', '-')}-aloha-agilex-hard"
        with pytest.raises(ValueError, match="has no event nothing"):
            sim.load(name, seed, event="nothing")
        sim.load(name, seed, event=event)
        assert sim.max_steps == 100 + round(EXTRA_S / sim.period)
        change, before = sim.event, np.array(sim.event.target.get_pose().p)
        sim.step(sim.state()[0])
        assert sim.measures()["event"]["fired"] is None and not sim.success
        # The nearer hand moves to over the target.
        low, high = bounds(change.target)
        side = "left" if (low + high)[0] < 0 else "right"
        there = np.r_[(low + high)[:2] / 2, high[2] + .06]
        x, y, z, w = catalog_profiles(simulator("robotwin")[0], "robotwin/robotwin-aloha-agilex", "goal")[
            f"{side}_arm"]["frames"]["base"]["rotation_xyzw"]
        pose = np.array(sim.tcp_pose(f"{side}_arm"), float)
        pose[:3] += t3d.quaternions.quat2mat([w, x, y, z]).T @ (there - change._hands()[side])
        sim.start(f"{side}_arm/move", {"pose": pose.tolist()})
        distance = np.inf
        while change.fired is None and sim.steps < 90:
            distance = min(gap(at, bounds(change.target)) for at in change._hands().values())
            sim.step(sim.state()[0])
        after = np.array(change.fired["to"])
        assert distance >= NEAR_M and np.linalg.norm((after - before)[:2] - entry["shift"][:2]) < 1e-3
        for _ in range(10):  # It comes once.
            sim.step(sim.state()[0])
        assert np.linalg.norm(np.array(change.target.get_pose().p) - after) < .01
        assert sim.measures()["event"]["solved_step"] is None and not sim.success
    finally:
        sim.close()


# The goal configuration -----------------------------------------------------------------------------------------


class World:
    """The world's part in a goal: each step commands a group what its goal commands it, or left it commanded when
    it ended; from then on the group keeps that command until another goal of its device replaces it."""

    def __init__(self, sim):
        self.sim, self.command, self.taken = sim, sim.state()[0], dict(sim.goals)

    def step(self, count=1):
        for _ in range(count):
            for operation, goal in self.sim.goals.items():
                if goal["status"] is None or self.taken.get(operation) is not goal:
                    self.taken[operation] = goal
                    for group, values in goal["commands"].items():
                        indices = next(g.indices for g in self.sim.layout.groups if g.name == group)
                        self.command[list(indices)] = values
            self.sim.step(self.command)

    def run(self, operation, goal, limit=60):
        """Start a goal and step until it has ended: its report."""
        self.sim.start(operation, goal)
        for _ in range(limit):
            if self.sim.goals[operation]["status"] is not None:
                break
            self.step()
        return self.sim.goals[operation]


@pytest.fixture(scope="module")
def goal():
    sim = RoboTwinSim(configuration="goal")
    sim.load("handover_block", 3)
    yield sim
    sim.close()


def test_the_basic_configuration_serves_targets_and_no_goals(sim):
    assert sim.actions == () and sim.goals == {}
    assert all(group.targets and group.tip is None for group in sim.layout.groups)


def test_the_goal_configuration_serves_goals_beside_targets_on_the_rigs_tcp(goal):
    """The goal configuration's arms and grippers take goals beside their targets. The TCP the goals move, through
    the rig's <arm>/base, is upstream's gripper centre, and the fingers stop short of the closed command."""
    import transforms3d as t3d
    from kinex_sim.catalog import simulator
    from kinex_sim.catalog.robots import catalog_profiles
    from robotwin_adapter.configurations.goal import mover
    sim = goal
    assert sorted((action.device, action.name) for action in sim.actions) == [
        (f"{side}_{device}", name) for side in ("left", "right")
        for device, name in (("arm", "move"), ("gripper", "grasp"), ("gripper", "release"))]
    arm, gripper = (next(group for group in sim.layout.groups if group.name == name)
                    for name in ("left_arm", "left_gripper"))
    assert (arm.tip, arm.joint_targets, arm.targets, gripper.targets) == ("flange", True, True, True)
    # The fingers stop short of the closed command, upstream's gripper_scale of their joint limits.
    assert sim._spans["left_gripper"] == pytest.approx([.182, 1.], abs=1e-3)
    profiles = catalog_profiles(simulator("robotwin")[0], "robotwin/robotwin-aloha-agilex", "goal")
    for side in ("left", "right"):
        base = profiles[f"{side}_arm"]["frames"]["base"]
        x, y, z, w = base["rotation_xyzw"]
        tcp = sim.tcp_pose(f"{side}_arm")
        native = getattr(sim.env.robot, f"get_{side}_tcp_pose")()  # x, y, z, qw, qx, qy, qz in the world
        position = np.asarray(base["translation_m"]) + t3d.quaternions.quat2mat([w, x, y, z]) @ tcp[:3]
        rotation = t3d.quaternions.qmult([w, x, y, z], [tcp[6], *tcp[3:6]])
        assert position == pytest.approx(native[:3], abs=1e-4)
        assert abs(float(np.dot(rotation, native[3:]))) == pytest.approx(1., abs=1e-6)
        assert tcp == pytest.approx(mover.tcp(np.asarray(sim.tip_pose(f"{side}_arm"))))


def test_the_moves_ik_solves_a_pose_from_far_starts_and_its_move_ends_done_there(goal):
    """A move's IK, Kinex's search on upstream's planner model: the arm's own TCP pose lifted 5 cm solves each way
    (exact, free roll, position) from the measured joints, from home and from the usual posture, the TCP within a
    millimetre of it; a move goal to it runs the joints there and ends done."""
    from robotwin_adapter.configurations.goal import mover
    from robotwin_adapter.configurations.basic.configuration import pose_matrix
    sim, side, group = goal, "left", "left_arm"
    pose = np.asarray(sim.tcp_pose(group), dtype=float)
    pose[2] += .05
    target = sim.executor.target(side, mover.flange(pose))
    want = target[:3, :3] @ mover.TCP + target[:3, 3]
    model, link = sim._kinematics[side]
    entity, indexes = sim._arms[side]
    measured = sim.executor.joints(group)

    def tcp(joints):
        full = np.asarray(entity.get_qpos(), dtype=float).copy()
        full[indexes] = joints
        model.compute_forward_kinematics(full)
        frame = pose_matrix(model.get_link_pose(link))
        return frame[:3, :3] @ mover.TCP + frame[:3, 3]

    for start in (measured, np.zeros(6), np.asarray(mover.USUAL[side]["mean"])):
        for kind in mover.KINDS:
            joints = sim.executor.solve(side, target, kind, start, measured)
            assert joints is not None and np.linalg.norm(tcp(joints) - want) < 1e-3, (kind, start)
    sim.start(f"{group}/move", {"pose": pose.tolist()})
    for _ in range(80):
        if sim.goals[f"{group}/move"]["status"] is not None:
            break
        sim.step(sim.state()[0])
    result = sim.goals[f"{group}/move"]["result"]
    assert result["stop_reason"] == "done" and result["ik"] == "exact" and result["position_error_m"] < .01


def test_a_grasp_on_nothing_closes_to_the_finger_stop_and_a_release_opens(goal):
    """A grasp on nothing closes the fingers to their stop (reached), and a release opens them, fully or to an
    opening; the gripper keeps what its goal commanded."""
    sim, world = goal, World(goal)
    closed = world.run("left_gripper/grasp", {})
    assert (closed["status"], closed["result"]["stop_reason"]) == ("succeeded", "reached")
    assert closed["result"]["opening"] == pytest.approx(.182, abs=.02) and closed["commands"] == {"left_gripper": [0.]}
    opened = world.run("left_gripper/release", {})
    assert (opened["status"], opened["result"]["stop_reason"]) == ("succeeded", "reached")
    assert opened["result"]["opening"] > .95
    part = world.run("left_gripper/release", {"opening": .5})
    assert part["result"]["stop_reason"] == "reached" and part["result"]["opening"] == pytest.approx(.5, abs=.02)
    world.step(5)
    assert sim.state()[0][6] == pytest.approx(.5, abs=.03) and part["commands"] == {"left_gripper": [.5]}
    world.run("left_gripper/release", {})


@pytest.mark.parametrize("configuration", [None, "goal"])
def test_joint_targets_track_a_timed_trajectory(configuration):
    """Each arm drive should stay within 5 mrad of a 1.5 s rest-to-rest motion at every control tick."""
    from kinex_sim.runtime.world import WorldRuntime

    sim = RoboTwinSim(cameras=(), configuration=configuration)
    try:
        sim.load("handover_block", 3)
        world = WorldRuntime(sim, "realtime", lambda: None)
        start = sim.state()[0][7:13]
        delta = np.array([.18, 0., 0., .18, .18, .18])

        def target(t):
            s = min(t / 1.5, 1.)
            return start + delta * s ** 3 * (10 - 15 * s + 6 * s ** 2)

        times = [k * sim.period for k in range(1, 39)]
        world.commands.set_trajectory("right_arm", 0., times, [target(t) for t in times])
        for _ in range(len(times) + 5):
            assert world.tick() and not world.ended
            assert sim.state()[0][7:13] == pytest.approx(target(world.time_s), abs=.005)
    finally:
        sim.close()
