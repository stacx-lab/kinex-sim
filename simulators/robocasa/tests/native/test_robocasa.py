"""Pinned RoboCasa acceptance on representative tasks: upstream splits and seeds, kitchen ids, rollout parity with
upstream's composite controller, the handcrafted configuration's goals, the joint controls of basic, the default, which
v10 runs, and rendering."""
import random

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kinex_sim.catalog import resolve
from robocasa_adapter.backend import ROBOT, RoboCasaSim, controller_config


TARGET_KITCHENS = [(i, i) for i in range(1, 11)]


def kitchen(sim):
    meta = sim.env.get_ep_meta()
    return meta['layout_id'], meta['style_id']


@pytest.mark.parametrize('task,horizon', [
    ('PickPlaceCounterToCabinet', 750),   # atomic
    ('WashLettuce', 1650),                # composite
    ('PrepareVeggieDip', 7200),           # composite without a dataset horizon: the longest one
])
def test_representative_tasks_load_and_step_without_a_split(task, horizon):
    sim = RoboCasaSim(cameras=())
    try:
        sim.reset(task, 3)
        # Without a launch's step limit the episode has none; a stepped launch gives the catalog's, the horizon.
        assert sim.steps == 0 and sim.time_s == 0 and sim.period == .05 and sim.max_steps is None
        assert resolve('robocasa', task=task)[2].get('max_steps') == horizon
        layout, style = kitchen(sim)  # create_env(split=None): every kitchen and object
        assert 1 <= layout <= 60 and 1 <= style <= 60 and sim.env.obj_instance_split is None
        assert sim.measures() == {'split': None, 'layout_id': layout, 'style_id': style}
        assert sim.description == {'instruction': sim.env.get_ep_meta()['lang']} and sim.description['instruction']
        sim.step(sim.state()[0])
        assert sim.steps == 1 and sim.time_s == pytest.approx(.05)
        assert np.isfinite(np.concatenate(sim.state())).all()
        assert sim.reward == float(sim.success)
    finally:
        sim.close()


def test_success_is_scored_as_upstream_gym_wrapper_scores_it(monkeypatch):
    """Upstream's evaluation (robocasa/wrappers/gym_wrapper.py) scores _check_success called again after
    env.step, past the kitchen's state update; predicates that count calls count twice per step, as there."""
    sim = RoboCasaSim(cameras=())
    try:
        sim.reset('PickPlaceCounterToCabinet', 3)
        events, check, update = [], sim.env._check_success, sim.env.update_state

        def checked():
            events.append(('check', bool(check())))
            return events[-1][1]
        monkeypatch.setattr(sim.env, '_check_success', checked)
        monkeypatch.setattr(sim.env, 'update_state', lambda: (events.append(('update', None)), update())[1])
        for _ in range(3):
            events.clear()
            sim.step(sim.state()[0])
            assert [kind for kind, _ in events] == ['check', 'update', 'check']  # the reward, then upstream's
            assert sim.success == events[-1][1] and sim.reward == float(sim.success)
    finally:
        sim.close()


@pytest.mark.parametrize('task,split,seed', [('CloseFridge', 'target', 3), ('PrepareVeggieDip', 'pretrain', 5)])
def test_split_and_seed_select_the_episode_upstream_create_env_does(task, split, seed):
    import robocasa  # noqa: F401
    from robocasa.utils.env_utils import create_env

    def episode(env):
        meta = env.get_ep_meta()
        return (meta['layout_id'], meta['style_id'], meta['lang'],
                [cfg['info']['mjcf_path'].split('/')[-2] for cfg in meta['object_cfgs']], env.obj_instance_split)
    random.seed(seed)  # kinex-sim also seeds the process generators, which upstream leaves as they are
    np.random.seed(seed)
    native = create_env(task, split=split, seed=seed)
    try:
        native.reset()
        expected = episode(native)
    finally:
        native.close()
    sim = RoboCasaSim(cameras=())
    try:
        sim.reset(task, seed, split=split)
        assert episode(sim.env) == expected and expected[-1] == split
        if split == 'target':
            assert kitchen(sim) in TARGET_KITCHENS
        else:
            assert min(kitchen(sim)) >= 11
        assert sim.measures() == {'split': split, 'layout_id': expected[0], 'style_id': expected[1]}
    finally:
        sim.close()


def test_kitchen_ids_override_the_split_and_failed_resets_keep_the_episode(monkeypatch):
    sim = RoboCasaSim(cameras=(), max_steps=2)
    try:
        # The split's kitchens without the task's exclusions: DeliverStraw has no target kitchen 1.
        sim.reset('DeliverStraw', 0, split='target')
        assert kitchen(sim) in [(i, i) for i in (2, 4, 7, 8, 9, 10)]
        # An id not given ranges over the split's group, as upstream's collect_demos --layout does.
        sim.reset('CloseFridge', 5, split='target', layout_id=4)
        assert kitchen(sim)[0] == 4 and 1 <= kitchen(sim)[1] <= 10 and sim.env.obj_instance_split == 'target'
        scene = dict(split='target', layout_id=12, style_id=3)  # ids given override the split's kitchens
        sim.reset('PrepareVeggieDip', 5, **scene)
        meta, qpos = sim.env.get_ep_meta(), sim.data.qpos.copy()
        assert kitchen(sim) == (12, 3) and sim.env.obj_instance_split == 'target'
        assert sim.measures() == scene
        sim.step(sim.state()[0])
        sim.reset('PrepareVeggieDip', 5, **scene)
        assert {k: sim.env.get_ep_meta()[k] for k in ('layout_id', 'style_id', 'lang')} == {
            k: meta[k] for k in ('layout_id', 'style_id', 'lang')}
        np.testing.assert_array_equal(qpos, sim.data.qpos)
        previous, rngs = sim.env, (random.getstate(), np.random.get_state()[1].copy())

        def kept():
            assert sim.env is previous and sim.steps == 0 and sim.measures() == scene
            assert random.getstate() == rngs[0]
            np.testing.assert_array_equal(np.random.get_state()[1], rngs[1])
            np.testing.assert_array_equal(qpos, sim.data.qpos)
        with monkeypatch.context() as patch:
            patch.setattr(RoboCasaSim, '_index', lambda _: (_ for _ in ()).throw(ValueError('failure')))
            with pytest.raises(ValueError, match='failure'):
                sim.reset('PrepareVeggieDip', 6, **scene)
        kept()
        for options in ({'layout_id': 0}, {'layout_id': 61}, {'style_id': True}, {'layout_id': '3'}):
            with pytest.raises(ValueError, match='must be an upstream id in 1-60'):
                sim.reset('PrepareVeggieDip', 6, **options)
        with pytest.raises(ValueError, match='split must be one of target, pretrain, all'):
            sim.reset('PrepareVeggieDip', 6, split='test')
        # A kitchen the task excludes fails before it is built.
        with pytest.raises(ValueError, match=r'DeliverStraw excludes layout 1 \(it excludes layouts \[1, 3,'):
            sim.reset('DeliverStraw', 0, layout_id=1)
        with pytest.raises(ValueError, match=r'PrepareVeggieDip excludes style 13 \(it excludes styles \[13, 29'):
            sim.reset('PrepareVeggieDip', 0, style_id=13)
        kept()
        for _ in range(2):
            sim.step(sim.state()[0])
        assert sim.done and sim.time_s == pytest.approx(.1)
        with pytest.raises(RuntimeError, match='done'):
            sim.step(sim.state()[0])
    finally:
        sim.close()


def test_the_v10_configuration_runs_as_basic():
    """v10 is basic's devices with a library in the workspace: basic's controllers, targets and no goals. So are
    the standard devices, which basic names."""
    assert controller_config('v10') == controller_config('basic') == controller_config() != controller_config('handcrafted')
    for configuration in (None, 'basic', 'v10'):
        sim = RoboCasaSim(cameras=(), configuration=configuration)
        assert sim.control.targets('arm') and sim.control.targets('gripper') and sim.actions == ()


def test_basic_joint_controls_follow_the_device_semantics():
    sim = RoboCasaSim(cameras=(), configuration='basic')
    try:
        sim.reset(sim.default_task, 0)
        home = sim.state()[0]
        np.testing.assert_allclose(home[:7], sim.robot.init_qpos, atol=.1)  # native reset noise
        action = home.copy()
        action[0] += .1     # arm joint 1, radians
        action[8] = .1      # torso lift, metres
        action[7] = 1.      # gripper closes
        for _ in range(10):
            sim.step(action)
        q = sim.state()[0]
        assert q[7] == 1.  # the integrated command reaches the limit exactly
        for _ in range(30):
            sim.step(action)
        q = sim.state()[0]
        assert abs(q[0] - action[0]) < .02 and abs(q[8] - .1) < .01
        action[7] = .5  # an intermediate target holds within one native increment
        for _ in range(5):
            sim.step(action)
        assert abs(sim.state()[0][7] - .5) <= .1
        # Base: the native command is body-frame velocity, also after the body turned.
        action[9:] = (0., 0., 1.)
        for _ in range(100):
            if sim.state()[0][11] >= np.pi / 2:
                break
            sim.step(action)
        assert sim.state()[0][11] >= np.pi / 2
        action[9:] = 0.
        for _ in range(10):
            sim.step(action)
        start = sim.state()[0][9:]
        action[9:] = (-.5, 0., 0.)  # backward, away from the counter it was facing
        for _ in range(10):
            sim.step(action)
        q, v = sim.state()
        moved = q[9:11] - start[:2]
        heading = np.array([np.cos(q[11]), np.sin(q[11])])
        sideways = heading[0] * moved[1] - heading[1] * moved[0]
        assert moved @ heading < -.05 and abs(sideways) < .2 * np.linalg.norm(moved)
        assert v[9] < -.1 and abs(v[10]) < .3 * abs(v[9])
    finally:
        sim.close()


def test_basic_rgbd_rendering_is_registered_and_never_advances_the_world():
    from robosuite.utils.camera_utils import get_real_depth_map
    sim = RoboCasaSim(configuration='basic')
    sim.configure_spectators(320, 240)
    try:
        sim.reset(sim.default_task, 0)
        assert {device.kind for device in sim.devices if device.name.startswith('camera_')} == {'rgbd'}
        qpos, steps = sim.data.qpos.copy(), sim.steps
        for camera in sim.cameras:
            rgb, depth = sim.render(camera), sim.render_depth(camera)
            assert rgb.shape == (256, 256, 3) and rgb.dtype == np.uint8
            assert depth.shape == (256, 256) and depth.dtype == np.float32 and (depth > 0).mean() > .9
            # Native multisampled depth agrees away from edges; ours samples pixel centres.
            _, buffer = sim.env.sim.render(camera_name=camera, width=256, height=256, depth=True)
            native = get_real_depth_map(sim.env.sim, buffer)[::-1]
            assert np.median(np.abs(native - depth)[depth > 0]) < .005
        assert sim.render_spectators()['third_person'].shape == (240, 320, 3)
        assert sim.steps == steps
        np.testing.assert_array_equal(qpos, sim.data.qpos)
        with pytest.raises(KeyError):
            sim.render('robot0_agentview_center')
    finally:
        sim.close()


def world(env, kind, name):
    """A body's or site's world pose, from MuJoCo, as a 4x4 transform."""
    element = getattr(env.sim.data._data, kind)(name)
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = element.xmat.reshape(3, 3), element.xpos
    return result


def pose(matrix):
    return np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()]


def upstream(task, seed):
    """An independent upstream kitchen, built as the backend builds it, with create_env's composite controller."""
    import robocasa  # noqa: F401
    import robosuite
    from robosuite.controllers import load_composite_controller_config
    random.seed(seed)
    np.random.seed(seed)
    env = robosuite.make(
        task, robots=ROBOT, controller_configs=load_composite_controller_config(controller=None, robot=ROBOT),
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False, camera_names=[],
        camera_widths=256, camera_heights=256, camera_depths=False, ignore_done=True, translucent_robot=False,
        seed=seed)
    env.reset()
    env.sim.forward()
    return env


def test_handcrafted_targets_step_as_upstream_composite_controller_steps_a_policy():
    """In the handcrafted configuration a policy's deltas, mapped onto flange pose and torso targets as the page documents, step as
    upstream steps those deltas: in its arm mode from the grip site measured in the arm base, and while the base
    drives in its base mode from the previous target; clipped deltas included. The targets come from MuJoCo and
    the mapping, not from the backend's frames.

    Upstream takes the same goals, and the robot follows them alike. MuJoCo solves every contact together, so
    rounding moves the rest of the kitchen as it moves upstream's own: a 1e-14 change of upstream's torso input
    moves a distractor settling in this kitchen's cabinet by 4e-6 in one step."""
    task, seed = 'PickPlaceCounterToCabinet', 3
    sim, native = RoboCasaSim(cameras=(), configuration='handcrafted'), None
    try:
        sim.reset(task, seed)
        native = upstream(task, seed)
        model = sim.model
        robot = [j for j in range(model.njnt) if model.joint(j).name.startswith(('mobilebase0', 'robot0', 'gripper0'))]
        qpos, qvel = model.jnt_qposadr[robot], model.jnt_dofadr[robot]
        np.testing.assert_array_equal(sim.data.qpos, native.sim.data._data.qpos)
        np.testing.assert_array_equal(sim.data.qvel, native.sim.data._data.qvel)
        osc, torso = (native.robots[0].part_controllers[part] for part in ('right', 'torso'))
        ours = sim.robot.part_controllers
        grip = np.linalg.inv(world(native, 'body', 'robot0_right_hand')) @ world(native, 'site', osc.ref_name)
        rng, site = np.random.default_rng(0), None
        for k in range(24):
            delta = rng.uniform(-.4, .4, 6) if k != 5 else np.r_[1.5, -.2, .3, .4, 1.2, -.3]  # k=5 saturates
            lift = .5 if k < 8 else -.3  # up, then down, within the torso's travel
            base = np.zeros(3) if k < 12 else np.r_[-.4, rng.uniform(-.2, .2), rng.uniform(-.3, .3)]
            closing = 1. if k % 10 < 5 else -1.
            scaled = np.clip(delta, -1, 1) * [.05, .05, .05, .5, .5, .5]
            if not base.any():  # arm mode: from the grip site measured in the arm base
                site = np.linalg.inv(world(native, 'body', 'robot0_link0')) @ world(native, 'site', osc.ref_name)
            moved = np.eye(4)
            moved[:3, :3] = Rotation.from_rotvec(scaled[3:]).as_matrix() @ site[:3, :3]
            moved[:3, 3] = site[:3, 3] + scaled[:3]
            site = moved
            action = sim.state()[0]
            action[7], action[8], action[9:] = closing, action[8] + .05 * lift, base
            sim.step(action, {'arm': pose(site @ np.linalg.inv(grip))})
            native.step(np.r_[delta, closing, base, lift, 1. if base.any() else -1.])
            native.sim.forward()
            np.testing.assert_allclose(ours['right'].goal_pos, osc.goal_pos, atol=1e-9, rtol=0)
            np.testing.assert_allclose(ours['right'].goal_ori, osc.goal_ori, atol=1e-9, rtol=0)
            np.testing.assert_allclose(ours['torso'].goal_qpos, torso.goal_qpos, atol=1e-9, rtol=0)
            np.testing.assert_allclose(sim.data.qpos[qpos], native.sim.data._data.qpos[qpos], atol=1e-7, rtol=0)
            np.testing.assert_allclose(sim.data.qvel[qvel], native.sim.data._data.qvel[qvel], atol=1e-6, rtol=0)
            assert sim.success == bool(native._check_success()) and sim.reward == float(sim.success)
    finally:
        sim.close()
        if native is not None:
            native.close()


def test_handcrafted_arm_tracks_flange_poses_and_its_cameras_are_rgbd():
    """The flange poses the arm's goals command, which the world passes as a pose group's: upstream's OSC tracks
    them. The arm and gripper take no targets on topics."""
    sim = RoboCasaSim(configuration='handcrafted')
    try:
        sim.reset(sim.default_task, 0)
        assert [(group.tip, group.targets) for group in sim.layout.groups] == [
            ('flange', False), (None, False), (None, True), (None, True)]
        assert {device.name: device.kind for device in sim.devices} == {
            'arm': 'joint', 'gripper': 'gripper', 'torso': 'joint', 'base': 'locomotion',
            'camera_left': 'rgbd', 'camera_right': 'rgbd', 'camera_wrist': 'rgbd'}
        assert sim.render('robot0_eye_in_hand').shape == (256, 256, 3)
        depth = sim.render_depth('robot0_eye_in_hand')
        assert depth.shape == (256, 256) and (depth > 0).mean() > .9
        osc = sim.robot.part_controllers['right']
        arm_base = world(sim.env, 'body', 'robot0_link0')
        flange = np.linalg.inv(arm_base) @ world(sim.env, 'body', 'robot0_right_hand')
        np.testing.assert_allclose(sim.tip_pose('arm'), pose(flange), atol=1e-12)
        # The state's base channels are odometry; a held base commands zero velocity.
        action = np.r_[sim.state()[0][:9], 0., 0., 0.]
        # Uncommanded, the arm idles as upstream's does, on zero deltas.
        start = sim.tip_pose('arm')
        for _ in range(20):
            sim.step(action)
        assert np.linalg.norm(sim.tip_pose('arm')[:3] - start[:3]) < .002

        def error(target):
            measured = sim.tip_pose('arm')
            turned = (Rotation.from_quat(measured[3:]).inv() * Rotation.from_quat(target[3:])).magnitude()
            return np.linalg.norm(measured[:3] - target[:3]), np.degrees(turned)
        # 6 cm forward, turned 15 degrees about the flange's z axis: OSC's goal leads the grip site by at most 5 cm
        # per axis, from where its reference saw the site one 2 ms substep earlier, and the hand gets there.
        # (Further up, this kitchen's wall cabinet stops the arm.)
        start = sim.tip_pose('arm')
        rotation = Rotation.from_quat(start[3:]) * Rotation.from_euler('z', 15, degrees=True)
        target = np.r_[start[:3] + [.06, 0, 0], rotation.as_quat()]
        leads = []
        for _ in range(80):
            site = np.linalg.inv(world(sim.env, 'body', 'robot0_link0')) @ world(sim.env, 'site', osc.ref_name)
            sim.step(action, {'arm': target})
            leads.append(osc.goal_pos - site[:3, 3])
        assert np.abs(leads).max() < .051 and leads[0][0] == pytest.approx(.05, abs=.001)
        assert error(target)[0] < .002 and error(target)[1] < .5
        # Driving the base switches to upstream's base mode, whose goal stays put in the moving arm base.
        settled = sim.tip_pose('arm')
        action[9:] = (-.5, 0., 0.)
        for _ in range(10):
            sim.step(action, {'arm': target})
            assert np.linalg.norm(sim.tip_pose('arm')[:3] - settled[:3]) < .005
        assert sim.state()[0][9] < -.08
        action[9:] = 0.
        for _ in range(20):
            sim.step(action, {'arm': target})
        assert error(target)[0] < .002 and error(target)[1] < .5
        # The torso's goal leads the measured lift by at most 5 cm, upstream's delta clip; the lift gets there and
        # the hand returns to its target in the risen arm base.
        action[8] = .3
        lift = sim.robot.part_controllers['torso']
        for _ in range(60):
            measured = sim.state()[0][8]
            sim.step(action, {'arm': target})
            assert lift.goal_qpos[0] - measured <= .05 + 1e-12
        assert abs(sim.state()[0][8] - .3) < .005
        assert error(target)[0] < .002 and error(target)[1] < .5
    finally:
        sim.close()
    with pytest.raises(ValueError, match="RoboCasa has no configuration 'depth'"):
        RoboCasaSim(configuration='depth')


def follow(sim, operation, steps=80):
    """Step a held robot while a goal executes, as the world does; the goal's report once it has ended."""
    action = np.r_[sim.state()[0][:9], 0., 0., 0.]
    for _ in range(steps):
        goal = sim.goals[operation]
        if goal['status']:
            return goal
        commands = goal['commands']
        if 'gripper' in commands:
            action[7] = commands['gripper'][0]
        sim.step(action, {'arm': commands.get('arm')})
    raise AssertionError(f'{operation} did not end in {steps} steps')


def test_handcrafted_actions_move_the_tcp_and_grip_the_fingers():
    """The arm's move steps gripper/tcp toward its pose in its gear's waypoints, which OSC tracks, and the
    gripper's grasp and release run the fingers until they arrive; the goals report as the world reads them."""
    sim = RoboCasaSim(cameras=(), configuration='handcrafted')
    try:
        sim.reset(sim.default_task, 0)
        assert [f'{action.device}/{action.name}' for action in sim.actions] == [
            'arm/move', 'gripper/grasp', 'gripper/release']
        # The TCP is the rig's gripper/tcp: robosuite's gripper0_right_eef in the arm base.
        tcp = np.linalg.inv(world(sim.env, 'body', 'robot0_link0')) @ world(sim.env, 'body', 'gripper0_right_eef')
        np.testing.assert_allclose(sim.tcp_pose(), pose(tcp), atol=1e-9)
        start = sim.tcp_pose()
        goal = np.r_[start[:3] + [-.05, 0., 0.], start[3:]]
        sim.start('arm/move', {'pose': goal.tolist(), 'profile': 'precision'})
        first = sim.goals['arm/move']
        assert first['status'] is None and first['feedback']['steps'] == 0
        # The first waypoint is a precision step, 1 cm, from the measured TCP, commanded as its flange's pose.
        waypoint = matrix(first['commands']['arm']) @ np.linalg.inv(matrix(sim.tip_pose('arm'))) @ tcp
        assert np.linalg.norm(waypoint[:3, 3] - start[:3]) == pytest.approx(.01, abs=1e-6)
        done = follow(sim, 'arm/move')
        assert done['status'] == 'succeeded' and done['result']['stop_reason'] == 'reached'
        assert done['result']['position_error_m'] <= .005 and 'recovered' not in done['result']
        assert np.linalg.norm(sim.tcp_pose()[:3] - goal[:3]) <= .005
        # It holds its last waypoint, a precision step at most from where the TCP was before the last step.
        tool = np.linalg.inv(matrix(sim.tip_pose('arm'))) @ matrix(sim.tcp_pose())
        held = (matrix(done['commands']['arm']) @ tool)[:3, 3]
        assert np.linalg.norm(held - goal[:3]) <= .01
        # A newer goal replaces it; one that ends early holds the measured flange pose.
        sim.start('arm/move', {'pose': np.r_[goal[:3] + [.1, 0., 0.], goal[3:]].tolist()})
        sim.end('arm/move', 'stopped')
        ended = sim.goals['arm/move']
        assert ended['status'] == 'aborted' and ended['result']['stop_reason'] == 'ended'
        assert ended['result']['message'].startswith('stopped: ')
        assert ended['commands']['arm'] == pytest.approx(sim.tip_pose('arm'))
        # An invalid goal commands nothing.
        sim.start('arm/move', {'pose': [0., 0., 0.], 'max_steps': 61})
        assert sim.goals['arm/move'] == {'status': 'aborted', 'feedback': None, 'commands': {}, 'result': {
            'stop_reason': 'invalid', 'message': 'max_steps is an integer from 1 to 60'}}
        for profile in ([], {}, 42):
            sim.start('arm/move', {'pose': goal.tolist(), 'profile': profile})
            report = sim.goals['arm/move']
            assert report['status'] == 'aborted' and report['commands'] == {}
            assert report['result']['stop_reason'] == 'invalid'
        # A grasp commands the grip closed (+1) and ends once the empty fingers have met; a release opens them.
        sim.start('gripper/grasp', {})
        assert sim.goals['gripper/grasp']['commands'] == {'gripper': [1.]}
        closed = follow(sim, 'gripper/grasp')
        assert closed['status'] == 'succeeded' and closed['result']['opening'] < .06 and sim.opening() < .06
        sim.start('gripper/release', {'opening': .5})
        assert sim.goals['gripper/release']['commands'] == {'gripper': [0.]}
        half = follow(sim, 'gripper/release')
        assert half['status'] == 'succeeded' and abs(half['result']['opening'] - .5) <= .02
        sim.start('gripper/release', {})
        opened = follow(sim, 'gripper/release')
        assert opened['status'] == 'succeeded' and opened['result']['opening'] > .94
        assert opened['commands'] == {'gripper': [-1.]}
        assert not RoboCasaSim(cameras=(), configuration='basic').actions and not RoboCasaSim(cameras=()).actions
    finally:
        sim.close()


def matrix(values):
    """[x, y, z, qx, qy, qz, qw] as a 4x4 transform."""
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = Rotation.from_quat(values[3:]).as_matrix(), values[:3]
    return result
