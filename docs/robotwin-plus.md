# RoboTwin 2.0-Plus

[RoboTwin 2.0-Plus](https://github.com/Robot-Robustness/RoboTwin2.0-Plus) evaluates the
50 RoboTwin tasks on the ALOHA AgileX robot under eight configurations: clean, vision
noise, lighting, camera, robot state, background, objects and language. Kinex-Sim
catalogs each task under each configuration as its own ID, 400 in all, such as
`robotwin-plus/adjust-bottle-aloha-agilex-light`. A native task name is ambiguous across
configurations: select the catalog ID.

```bash
kinex-sim prepare robotwin-plus
kinex-sim tasks list --simulator robotwin-plus
kinex-sim launch robotwin-plus/handover-block-aloha-agilex-vision-noise --execution-mode stepped
```

Plus shares [RoboTwin](robotwin.md)'s backend package and ROS package
(`ros_source`), robot rig (`robot_namespace`), Pixi environment and asset store; its
source, patches, runtime tree (`.runtime/robotwin-plus`) and seed tables are its own. The
manifest pins the source to `8f077616e5c3c1cb29b88db2323212d51243438a`;
`patches/robotwin-plus` holds RoboTwin's two patches (runtime, expert plan failures) for
the Plus tree. Every Plus task
mounts the background textures (about 11 GB) beside the object and embodiment packs.

## Episodes

Control, devices, step limits (`task_config/_eval_step_limit.yml`, equal to RoboTwin Clean's),
success and the reset sequence are RoboTwin's, on the Plus tree with its configuration
files in `task_config/`; `--config goal` selects RoboTwin's
[goal configuration](robotwin.md#goal-configuration), goals for the arms and grippers
beside their joint and grip targets. As upstream's `script/eval_policy.py` does after the
evaluation setup, the [task description](devices.md#task-description)'s `instruction` is
drawn from the dry run's `seen` descriptions, or, under `demo_language_plus`, from the
task's R1, R2 and R3 pools. Its `context` is RoboTwin's.

Camera images are those upstream's policy receives (`get_obs`), with the configuration's
sensor noise, lighting, camera, background and object perturbations; all cameras of a
control step share one observation. Depth is the scene's rendered depth, without sensor
noise, so under vision noise it does not follow image effects such as zoom.

## Seeds

Seed k is upstream evaluation's k-th screened native seed under the task's
configuration, from `simulators/robotwin-plus/seeds-CONFIG.json`. The tables of
`demo_clean`, `demo_background_plus`, `demo_camera`, `demo_language_plus` and `demo_light`
hold one seed per task; `demo_objects_plus`, `demo_robot_state` and `demo_vision_noise`
are not yet screened. A launch is refused until its configuration's table is screened:

```bash
pixi run --frozen -e robotwin-screen python tools/robotwin_seeds.py --simulator robotwin-plus \
    --task-config demo_vision_noise --gpus 0,1,2,4
```

The screen mirrors Plus's admission (expert check, then the evaluation setup) on the
pinned tree, unpatched, under the same conditions as RoboTwin's: idle GPUs, one task each.
