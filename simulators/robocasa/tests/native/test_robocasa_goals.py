"""The hexashell configuration's goals on a pinned kitchen: the arm's move and push, the gripper's grasp and release,
the base's drive, the torso's move, the arm's guards, and what the devices report besides."""
import math

import numpy as np
import pytest

from kinex_sim.core import CommandBuffer
from kinex_sim.runtime.world import WorldRuntime
from robocasa_adapter.configurations.hexashell import parameters as G, motion
from robocasa_adapter.backend import RoboCasaSim


class World:
    """The world's part: the goals' commands taken as their groups', and the backend stepped."""

    def __init__(self, sim):
        self.sim, self.buffer = sim, CommandBuffer(sim.layout, sim.state()[0])

    def take(self, operation):
        for group, values in self.sim.goals[operation]['commands'].items():
            self.buffer.take(group, values)

    def step(self, count=1):
        for _ in range(count):
            self.sim.step(self.buffer.action(self.sim.time_s + self.sim.period), self.buffer.poses())

    def run(self, operation, goal, limit=600):
        self.sim.start(operation, goal)
        self.take(operation)
        for _ in range(limit):
            if self.sim.goals[operation]['status']:
                break
            self.step()
            self.take(operation)
        report = self.sim.goals[operation]
        assert report['status'] in ('succeeded', 'aborted'), operation
        assert (report['status'] == 'succeeded') == (report['result']['stop_reason'] in ('reached', 'angle'))
        return report['result']


@pytest.fixture(scope='module')
def world():
    sim = RoboCasaSim(cameras=('robot0_eye_in_hand',), configuration='hexashell')
    try:
        sim.reset('PickPlaceCounterToCabinet', 3)
        yield World(sim)
    finally:
        sim.close()


def test_every_actuator_takes_goals_and_no_targets(world):
    sim = world.sim
    assert [f'{a.device}/{a.name}' for a in sim.actions] == [
        'arm/move', 'arm/push', 'gripper/grasp', 'gripper/release', 'base/drive', 'torso/move']
    assert all(a.type == 'custom_interfaces/action/Json' for a in sim.actions)
    assert not any(group.targets for group in sim.layout.groups)
    assert {d.name: d.kind for d in sim.devices} == {
        'arm': 'joint', 'gripper': 'gripper', 'torso': 'joint', 'base': 'locomotion', 'camera_wrist': 'rgbd'}
    # The handcrafted configuration serves its own three goals, and the standard devices, basic by name, none.
    assert [f'{a.device}/{a.name}' for a in RoboCasaSim(cameras=(), configuration='handcrafted').actions] == [
        'arm/move', 'gripper/grasp', 'gripper/release']
    assert RoboCasaSim(cameras=(), configuration='basic').actions == RoboCasaSim(cameras=()).actions == ()
    # gripper/tcp is the grip site upstream's OSC tracks, and base/odom the frame the base's joints are read in.
    assert np.allclose(sim.tcp_in_site, np.eye(4), atol=1e-9)
    assert np.allclose(sim.executor.base.pose(), sim.state()[0][-3:], atol=1e-9)
    # The depth image is registered to the image, in metres.
    depth = sim.render_depth('robot0_eye_in_hand')
    assert depth.shape == (256, 256) and np.isfinite(depth).all() and depth.max() > 0


def test_the_library_states_the_elbow_and_the_torque_limits_the_goals_measure(world):
    """kinex.lib.kitchen names the elbow's straight angle and the arm's torque limits, which a program cannot
    measure: they are the ones the goals take from the model."""
    import ast
    from kinex_sim.project import project_root
    source = (project_root() / 'simulators/robocasa/robocasa_adapter/configurations/hexashell/workspace/lib/kitchen.py')
    stated = {node.targets[0].elts[0].id: [ast.literal_eval(v) for v in node.value.elts]
              for node in ast.parse(source.read_text()).body if isinstance(node, ast.Assign)
              and isinstance(node.targets[0], ast.Tuple) and node.targets[0].elts[0].id == 'ELBOW_STRAIGHT'}
    straight, limits = stated['ELBOW_STRAIGHT']
    arm = world.sim.executor.arm
    assert straight == pytest.approx(arm.elbow.straight, abs=2e-3) and list(limits) == list(arm.torque_max)


def test_a_move_reaches_its_pose_on_a_straight_line_at_the_speed_asked(world):
    sim = world.sim
    world.step(10)  # the arm holds its start pose
    start = sim.tcp_pose().copy()
    goal = start.copy()
    goal[:3] += (.10, 0., -.05)
    track = []
    sim.start('arm/move', {'pose': goal.tolist()})
    while not sim.goals['arm/move']['status']:
        assert sim.goals['arm/move']['feedback']['elbow_bend_rad'] > 0
        world.step()
        track.append(sim.tcp_pose()[:3].copy())
    result = sim.goals['arm/move']['result']
    assert result['stop_reason'] == 'reached' and result['steps'] == len(track) <= 20
    assert result['position_error_m'] < G.ARRIVED[0] and result['orientation_error_rad'] < G.ARRIVED[1]
    assert np.allclose(result['pose'], sim.tcp_pose(), atol=1e-9)
    # On the line, within 5 mm, and never faster than the arm's speed (with the lag's catch-up).
    way = (goal[:3] - start[:3]) / np.linalg.norm(goal[:3] - start[:3])
    off = [np.linalg.norm((p - start[:3]) - ((p - start[:3]) @ way) * way) for p in track]
    assert max(off) < .005
    assert max(np.linalg.norm(np.diff(track, axis=0), axis=1)) / sim.period < 1.3 * G.ARM_SPEED
    # It holds the pose it reached, and closes what was left of the lag.
    world.step(10)
    assert np.linalg.norm(sim.tcp_pose()[:3] - goal[:3]) < .003
    slow = world.run('arm/move', {'pose': start.tolist(), 'speed_m_s': .05})
    assert slow['stop_reason'] == 'reached' and slow['steps'] > 2 * result['steps']
    # Through several poses in one motion, rest to rest.
    through = world.run('arm/move', {'poses': [goal.tolist(), start.tolist()]})
    assert through['stop_reason'] == 'reached' and through['steps'] < 2 * result['steps'] + 5


def test_a_malformed_goal_ends_as_it_starts_and_moves_nothing(world):
    sim = world.sim
    before = sim.tcp_pose().copy()
    for operation, goal in (('arm/move', {}), ('arm/move', {'pose': [0] * 7}), ('arm/move', {'pose': [0] * 6}),
                            ('arm/move', {'pose': before.tolist(), 'speed_m_s': 2.}),
                            ('arm/move', {'pose': before.tolist(), 'profile': 'standard'}),
                            ('arm/push', {'center': [1, 0, 0], 'angle_rad': 0}),
                            ('gripper/grasp', {'opening': 0}), ('gripper/release', {'opening': 2}),
                            ('base/drive', {}), ('base/drive', {'pose': [9., 0., 0.]}),
                            ('base/drive', {'pose': [0, 0, 0], 'about': [1, 0], 'turn_rad': .1}),
                            ('torso/move', {'height_m': 1.}), ('torso/move', {})):
        sim.start(operation, goal)
        report = sim.goals[operation]
        assert report['status'] == 'aborted' and report['commands'] == {}, (operation, goal)
        assert report['result']['stop_reason'] == 'invalid' and report['result']['message']
    world.step(3)
    assert np.allclose(sim.tcp_pose(), before, atol=2e-3)


def test_a_pose_out_of_reach_stops_the_arm_before_its_elbow_straightens(world):
    sim = world.sim
    home = sim.tcp_pose().copy()
    far = home.copy()
    far[0] += 1.
    result = world.run('arm/move', {'pose': far.tolist()})
    assert result['stop_reason'] in ('strained', 'stretched') and result['gave_way_m'] > 0
    # The arm gave way and holds: its elbow is still bent, and no motor strains.
    assert result['elbow_bend_rad'] > G.STRETCH_STOP
    world.step(5)
    assert not sim.executor.arm.straining() and sim.executor.arm.routine is None
    assert world.run('arm/move', {'pose': home.tolist()})['stop_reason'] == 'reached'


def test_a_newer_goal_and_an_end_stop_the_goal_where_the_hand_is(world):
    sim = world.sim
    home = sim.tcp_pose().copy()
    goal = home.copy()
    goal[1] += .15
    sim.start('arm/move', {'pose': goal.tolist()})
    world.step(4)
    sim.end('arm/move', 'stopped')
    report = sim.goals['arm/move']
    assert report['status'] == 'aborted' and set(report['result']) == {'stop_reason', 'pose', 'message'}
    assert (report['result']['stop_reason'], report['result']['message']) == ('ended', 'stopped')
    assert np.allclose(report['result']['pose'], sim.tcp_pose(), atol=1e-9)
    stopped = sim.tcp_pose().copy()
    assert .005 < np.linalg.norm(stopped[:3] - home[:3]) < .14
    world.step(15)  # it holds near where it was stopped, coasting to rest
    assert np.linalg.norm(sim.tcp_pose()[:3] - stopped[:3]) < .03
    # Alternating actions must complete the previous client exactly once and retire its feedback.
    runtime = WorldRuntime(sim, 'stepped', lambda: None)
    completed = []
    move = {'pose': home.tolist()}
    push = {'center': (home[:3] + (.3, 0., 0.)).tolist(), 'angle_rad': .2}
    for operation, goal in [('arm/move', move), ('arm/push', push), ('arm/move', move)]:
        runtime.start(operation, goal,
                      lambda status, result, op=operation: completed.append((op, status, result['message'])),
                      lambda feedback: None)
        assert list(runtime.goals) == [operation]
        assert sim.executor.arm.routine is sim.executor.active[operation]
        world.step(2)
    assert completed == [(op, 'aborted', 'replaced by a newer goal') for op in ('arm/move', 'arm/push')]
    runtime.end('arm/move', 'stopped')
    assert world.run('arm/move', {'pose': home.tolist()})['stop_reason'] == 'reached'


def test_a_push_in_the_open_meets_nothing(world):
    sim = world.sim
    home = sim.tcp_pose().copy()
    result = world.run('arm/push', {'center': [float(v) for v in home[:3] + (.3, 0., 0.)], 'angle_rad': .3})
    assert result['stop_reason'] == 'no_touch' and not result['touched']
    assert .08 < result['touch_m'] <= G.TOUCH_MAX + .02 and result['angle_rad'] == 0
    assert world.run('arm/move', {'pose': home.tolist()})['stop_reason'] == 'reached'


def test_the_gripper_closes_and_opens_by_its_measured_fingers(world):
    sim = world.sim
    closed = world.run('gripper/grasp', {})
    assert closed['stop_reason'] == 'reached' and closed['steps'] <= G.GRIP_STEPS_MAX
    assert closed['width_m'] < G.HOLD_MIN_M and closed['opening'] == 0 and not closed['holding']
    assert sim.grasped == {'gripper': False} and sim.state()[0][7] == 1.
    half = world.run('gripper/release', {'opening': .5})
    assert half['opening'] == .5 and half['width_m'] == pytest.approx(.04, abs=.005) and not half['holding']
    # Openings are set in steps of 0.1; fully open leaves the fingers at their stops.
    assert world.run('gripper/release', {'opening': .46})['opening'] == pytest.approx(.5)
    opened = world.run('gripper/release', {})
    assert opened['opening'] == 1 and opened['width_m'] == pytest.approx(G.FINGER_STROKE_M, abs=.005)
    assert sim.finger_width() == pytest.approx(opened['width_m'], abs=1e-3)


def test_the_torso_moves_to_a_height_and_carries_the_arm(world):
    sim = world.sim
    held = sim.tcp_pose().copy()
    up = world.run('torso/move', {'height_m': .2})
    assert up['stop_reason'] == 'reached' and up['height_m'] == pytest.approx(.2, abs=G.TORSO_TOL)
    assert sim.state()[0][8] == pytest.approx(.2, abs=G.TORSO_TOL)
    world.step(10)
    assert np.linalg.norm(sim.tcp_pose()[:3] - held[:3]) < .01  # the hand keeps its pose in arm/base
    down = world.run('torso/move', {'height_m': 0., 'speed_m_s': .05})
    assert down['stop_reason'] == 'reached' and down['steps'] > up['steps']
    sim.start('torso/move', {'height_m': .3})
    for _ in range(15):
        world.take('torso/move')
        world.step()
    sim.end('torso/move', 'stopped')
    world.take('torso/move')
    height = sim.state()[0][8]
    assert .01 < height < .2 and sim.goals['torso/move']['result']['stop_reason'] == 'ended'
    world.step(20)
    assert sim.state()[0][8] == pytest.approx(height, abs=.02)  # it holds where it was stopped
    assert world.run('torso/move', {'height_m': 0.})['stop_reason'] == 'reached'


def test_the_base_drives_to_poses_and_round_points_and_stops_at_what_blocks_it(world):
    sim = world.sim
    held = sim.tcp_pose().copy()
    start = sim.state()[0][-3:].copy()
    back = world.run('base/drive', {'pose': [start[0] - .3, start[1] + .1, start[2] + .3]})
    assert back['stop_reason'] == 'reached' and back['position_error_m'] < G.BASE_TOL[0]
    assert np.allclose(sim.state()[0][-3:], [start[0] - .3, start[1] + .1, start[2] + .3], atol=.012)
    assert np.allclose(back['pose'], sim.state()[0][-3:], atol=1e-6)
    world.step(5)  # the goal ends within its tolerance, still settling; friction then rests the base
    assert np.allclose(sim.state()[1][-3:], 0, atol=.02)
    assert np.allclose(sim.state()[0][-3:], [start[0] - .3, start[1] + .1, start[2] + .3], atol=.015)
    # Round a floor point: the base keeps its distance from it and turns by the angle.
    about, before = np.array([start[0] + .5, start[1]]), sim.state()[0][-3:].copy()
    round_ = world.run('base/drive', {'about': about.tolist(), 'turn_rad': .3})
    after = sim.state()[0][-3:]
    assert round_['stop_reason'] == 'reached' and after[2] - before[2] == pytest.approx(.3, abs=.02)
    assert np.linalg.norm(after[:2] - about) == pytest.approx(np.linalg.norm(before[:2] - about), abs=.015)
    world.step(5)
    assert np.linalg.norm(sim.tcp_pose()[:3] - held[:3]) < .02  # the arm rode along, holding its pose in arm/base
    # Into the counter ahead: the drive ends short of its pose, and the base rests.
    ahead = world.run('base/drive', {'pose': [start[0] + 2., start[1], start[2]]})
    assert ahead['stop_reason'] in ('blocked', 'pushed', 'arm_strained', 'arm_stretched')
    assert ahead['position_error_m'] > .5
    world.step(10)
    assert np.allclose(sim.state()[1][-3:], 0, atol=.05)
    assert world.run('base/drive', {'pose': start.tolist()})['stop_reason'] == 'reached'


def test_the_arm_reports_its_motor_torques(world):
    sim = world.sim
    assert sim.effort_groups == ('arm',) and RoboCasaSim(cameras=(), configuration='handcrafted').effort_groups == ()
    efforts = sim.efforts()
    assert efforts.shape == (len(sim.layout.joint_names),) and np.isnan(efforts[7:]).all()
    arm = sim.executor.arm
    assert np.all(np.abs(efforts[:7]) <= arm.torque_max) and np.abs(efforts[:7]).max() > 1  # it holds its weight
    assert list(arm.torque_max) == [80., 80., 80., 80., 80., 12., 12.]


def test_paths_run_rest_to_rest_within_the_arm_speeds():
    start, goal = np.eye(4), np.eye(4)
    goal[:3, 3] = (.3, 0., 0.)
    goal[:3, :3] = motion.rotation([0., 0., math.pi / 2])
    path = motion.path_through(start, [goal])
    steps = np.linalg.norm(np.diff([start[:3, 3], *(pose[:3, 3] for pose in path)], axis=0), axis=1)
    turns = [motion.turn_between(a[:3, :3], b[:3, :3]) for a, b in zip([start, *path], path)]
    assert np.allclose(path[-1], goal) and steps.max() <= G.ARM_SPEED * G.DT + 1e-9
    assert max(turns) <= G.ARM_TURN * G.DT + 1e-9 and steps[0] < steps.max() / 2 and steps[-1] < steps.max() / 2
    assert len(motion.path_through(start, [goal], speed=.05)) > 3 * len(path)
    # Through a pose and back is one motion that ends where it began.
    there = np.eye(4)
    there[:3, 3] = (.1, 0., 0.)
    both = motion.path_through(start, [there, start])
    assert np.allclose(both[-1], start) and max(pose[0, 3] for pose in both) == pytest.approx(.1, abs=.01)
    assert motion.path_through(start, [start]) == []
    # Where the way leaves the elbow little room, it slows to SLOWEST of the speed.
    slow = motion.path_through(start, [there], room=lambda pose: G.SLOWEST_ROOM)
    assert len(slow) > len(motion.path_through(start, [there]))
    assert np.linalg.norm(slow[len(slow) // 2][:3, 3] - slow[len(slow) // 2 - 1][:3, 3]) <= G.SLOWEST * G.ARM_SPEED * G.DT + 1e-9
