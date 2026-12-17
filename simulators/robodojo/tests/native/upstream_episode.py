"""Run by test_robodojo.py, each mode in a process of its own: one episode of a task, traced frame by frame.

  backend   RoboDojoSim in the basic configuration with early stop takes joint and grip targets: the left TCP goes
            in a straight line through the nearest object and back while its gripper closes, and the right arm
            swings. Writes the targets it sent.
  upstream  Upstream's own evaluation replays those targets: the configuration of src/eval_client/main.py,
            EvalEnv.reset and EvalEnv.run_eval, with XPolicyLab's policy loop (policy/ACT/deploy.py) as the policy.

argv: mode, task, seed, the step limit (0 for the task's own), the frames to act for, the backend's output, and in
upstream mode the output to write. A policy that has acted for its frames before the step limit returns, as
upstream allows one to; the backend then makes upstream's final check (finalize). Each output is JSON:
  actions  the 14 targets of each frame (backend)
  trace    the state after the reset and after each frame: every robot's joints, every rigid and articulated
           object's pose, and EvalEnv's and its reward manager's counters
  verdict  layout_id, success and score as each side reports them
"""
import json
import os
import sys
import types

import numpy as np

from robodojo_adapter import backend, move
from robodojo_adapter.native.environment import SIDES, boot

mode, task, seed, limit, frames = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])


def numeric(value):
    return value.detach().cpu().numpy().astype(float) if hasattr(value, "detach") else np.asarray(value, float)


def state(env):
    layout, rewards = env.scene_manager.layout_manager, env.reward_manager
    objects = {}
    for name, kind in sorted(layout.instance_type_by_env[0].items()):
        if kind in ("rigid", "articulation"):
            position, rotation = layout.get_instance_pose(0, inst_name=name)
            if position is not None:
                objects[name] = [*numeric(position).tolist(), *numeric(rotation).tolist()]
    return {"joints": [numeric(robot.data.joint_pos[0]).tolist() for robot in env.robot_manager.robot_key],
            "objects": objects,
            "evaluation": {"actions": int(env.take_action_cnt[0]), "success": bool(env.success[0]),
                           "ended": bool(env.end_flag[0]), "checks": len(rewards.check_list[0]),
                           "final_checks": len(rewards.final_check_list[0]),
                           "queries": [int(query[2]) for query in rewards.query_list[0]],
                           "score": float(rewards._gated_score_lst[0]) if rewards._gated_score_lst else None}}


def targets(sim):
    """The targets of each frame, from the measured state as an agent computes them."""
    home = sim.state()[0]
    start = sim.tcp_pose("left_arm")
    base = sim._link("left", "base_link")
    layout = sim.env.scene_manager.layout_manager
    places = []
    for name, kind in layout.instance_type_by_env[0].items():
        if kind == "rigid":
            position, _ = layout.get_instance_pose(0, inst_name=name)
            if position is not None:
                places.append((np.linalg.inv(base) @ np.r_[numeric(position), 1.])[:3])
    reach = [place for place in places if .15 < np.linalg.norm(place[:2]) < .55]
    goal = min(reach, key=lambda place: np.linalg.norm(place - start[:3])) if reach else start[:3] + [.1, 0., -.05]
    # Through the object, 3 cm above its origin and 6 cm past it, so the fingers push it.
    along = (goal - start[:3])[:2] / np.linalg.norm((goal - start[:3])[:2])
    goal = goal + np.r_[.06 * along, .03]
    out = max(1, frames // 2)
    left = home[:6]
    for frame in range(frames):
        action = home.copy()
        if frame < out:
            pose = np.r_[start[:3] + (goal - start[:3]) * (frame + 1) / out, start[3:]]
            try:
                left = sim.joint_step("left_arm", move.flange(pose))
            except ValueError:
                pass  # no IK solution for this frame: the arm keeps its last target
            action[:6] = left
        else:
            action[:6] = left + (home[:6] - left) * (frame + 1 - out) / (frames - out)
        action[6] = 1. if frame < out // 2 else 0.
        action[7] = home[7] + .3 * np.sin(2 * np.pi * frame / max(frames, 1))
        action[13] = .5 + .5 * np.cos(2 * np.pi * frame / max(frames, 1))
        yield action


def run_backend(path):
    sim = backend.RoboDojoSim(max_steps=limit or None, early_stop=True, configuration="basic")
    sim.reset(task, seed)
    trace, actions = [state(sim.env)], []
    for action in targets(sim):
        if sim.done:
            break
        sim.step(action)
        actions.append([float(value) for value in action])
        trace.append(state(sim.env))
    if not sim.done:
        sim.finalize()
    result = {"actions": actions, "trace": trace, "final": state(sim.env),
              "verdict": {"layout_id": sim.initialization["layout_id"], "success": bool(sim.success),
                          "score": float(sim.reward), "stop": sim.stop}}
    with open(path, "w") as file:
        json.dump(result, file)
    sim.close()


def configuration(name):
    """The environment configuration, as main() of upstream's src/eval_client/main.py builds it for one environment
    of a policy that does not evaluate in batches."""
    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    from omegaconf import OmegaConf
    from task.RoboDojo import task_registry
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization, resolve_random_task_num_envs

    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "arx_x5.yml"))
    eval_cfg.update(task_name=name, num_envs=1, device_id=0, eval_batch=False, policy_name="kinex_parity",
                    additional_info="", seed=0, physx_monitor_enabled=False)
    run = os.environ["ROBODOJO_RUN_ID"]
    deploy_cfg = {"policy_name": "kinex_parity", "port": 0, "host": "localhost", "protocol": "ws",
                  "policy_server_url": "ws://localhost:0", "evaluation_id": run, "trial_id": f"{name}-{run}",
                  "action_case_id": f"{name}_case", "repeat_index": None}
    env_cfg = OmegaConf.create({
        **{part: load_yaml(os.path.join(ENV_CONFIG_PATH, part, eval_cfg["config"][part] + ".yml"))
           for part in ("sim", "scene", "camera", "robot")},
        "task_env": load_yaml(task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"),
                                                             name)),
        "eval_cfg": eval_cfg, "deploy_cfg": deploy_cfg})
    num_envs = resolve_random_task_num_envs(name, 1, env_cfg.sim)
    OmegaConf.update(env_cfg, "sim.scene.num_envs", num_envs, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", num_envs, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, _ = process_config(env_cfg, task_name=name)
    OmegaConf.update(env_cfg, "camera.default_frequency", eval_cfg["observation"].get("collect_freq", 0),
                     force_add=True)
    env_cfg.sim.seed = [0 for _ in range(num_envs)]
    return env_cfg


def eval_one_episode(TASK_ENV, model_client):
    """XPolicyLab's policy/ACT/deploy.py, without its check of the action chunk's shape."""
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        if not actions:  # the replayed policy has acted for its frames: it returns, as a policy may
            return
        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break
            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)


class Replay:
    """The policy's model: chunks of the backend's targets as upstream's action dictionaries."""
    chunk = 5

    def __init__(self, actions):
        self.actions, self.env, self.trace, self.resets = list(actions), None, [], 0

    def call(self, func_name=None, **_):
        if func_name == "reset":
            self.resets += 1
            if self.resets == 2:  # EvalEnv.reset's, then the policy's own as its episode starts
                self.trace.append(state(self.env))
        if func_name != "get_action":
            return None
        manager, chunk = self.env.robot_manager, []
        for action in self.actions[:self.chunk]:
            entry = {}
            for side, offset in zip(SIDES, (0, 7)):
                robot = manager.get_robot_by_arm_name(f"{side}_arm")
                entry[manager.process_name(robot.arm_name)] = list(action[offset:offset + 6])
                entry[manager.process_name(robot.gripper_name)] = [action[offset + 6]]
            chunk.append(entry)
        del self.actions[:self.chunk]
        return chunk


def run_upstream(source, path):
    with open(source) as file:
        actions = json.load(file)["actions"]
    app = boot()
    for name in ("XPolicyLab", "XPolicyLab.policy", "XPolicyLab.policy.kinex_parity",
                 "XPolicyLab.policy.kinex_parity.deploy"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["XPolicyLab.policy.kinex_parity.deploy"].eval_one_episode = eval_one_episode
    import src.eval_client.eval_env as eval_env
    model = Replay(actions)
    env = model.env = eval_env.create_eval_env(configuration(task), app, model_client=model)
    if limit:
        env.step_lim = limit
    for _ in range(seed + 1):  # upstream's evaluation runs the layouts in order
        env.env_seeds = env.seed_manager.get_seeds(max_count=1)
    take_action = env.take_action

    def traced(action):
        take_action(action)
        model.trace.append(state(env))

    env.take_action = traced
    env.reset(seed=env.env_seeds)
    env.run_eval()
    result = {"trace": model.trace, "final": state(env), "verdict": env.eval_result["details"][0]}
    with open(path, "w") as file:
        json.dump(result, file)
    env.close()
    app.close()


if mode == "backend":
    run_backend(sys.argv[6])
else:
    run_upstream(sys.argv[6], sys.argv[7])
