"""Replay the test's ROS targets through RoboLab's own DROID registrations."""
import os
from pathlib import Path
import sys
import traceback

import numpy as np

from robolab_adapter.assets import local_material_layers
from robolab_adapter.backend import launch_app


def replay(directory, config):
    launch_app()
    local_material_layers()
    import torch
    from robolab.constants import set_output_dir
    from robolab.core.environments import create_env, end_episode, get_envs
    from robolab.core.events.reset_pose import make_init_pose_event
    from robolab.core.logging.results import get_current_subtask_info
    from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs
    from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs
    from robolab.registrations.droid.camera_presets import WRIST_LEFT_RIGHT

    set_output_dir(str(directory))
    task = "BananaInBowlTask"
    register = auto_register_droid_envs if config == "basic" else auto_register_droid_abs_ik_envs
    register(task=task, cameras=WRIST_LEFT_RIGHT, randomize_background=True, background_seed=0)
    scene, = get_envs(task=task)
    events = make_init_pose_event(.05, 30, ["banana"], (.2, .85, -.38, .38))
    env, cfg = create_env(scene, device="cuda:0", seed=0, num_envs=1, instruction_type=["vague"], events=events)
    try:
        env.run_index = 5
        env.reset()
        env.reset()
        for name in ("banana", "bowl"):
            data = env.scene.rigid_objects[name].data
            moved = not torch.allclose(data.root_pos_w[0, :2], data.default_root_state[0, :2], atol=1e-5)
            assert moved == (name == "banana")
        env.recorder_manager.set_hdf5_file("run_5.hdf5")
        env.recorder_manager.set_episode_index(0, env_ids=[0])
        with np.load(directory / "targets.npz") as data:
            command = data["joints"]
            if config == "abs_ik":
                command = np.r_[data["pose"][[0, 1, 2, 6, 3, 4, 5]], command[-1]]
        action = torch.tensor(command[None], device=env.device, dtype=torch.float32)
        trace = []
        for _ in range(10):
            obs, *_ = env.step(action)
            p = obs["proprio_obs"]
            success = env.get_env_results()[0]["success"] is True
            score = (get_current_subtask_info(env) or {}).get("score") or 0.
            trace.append([*p["arm_joint_pos"][0].tolist(), *p["gripper_pos"][0].tolist(),
                          success, 1. if success else score])
        np.savez(directory / "episode.npz", trace=trace, horizon=env.max_episode_length,
                 background=Path(cfg.scene.dome_light.spawn.texture_file).name)
    finally:
        end_episode(env)
        env.close()


if __name__ == "__main__":
    try:
        replay(Path(sys.argv[1]), sys.argv[2])
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
