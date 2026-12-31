"""Episode settings shared by both DROID controllers. Import Kit modules only after startup."""
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

from .configurations.basic.configuration import CAMERAS

# The three sweeps in policies/pi0_family/run_camera_pose_variation.py use
# metres and radians. The external camera in that experiment is the left one.
CAMERA_RANGES = {
    "wrist_camera": (.015, .015, 0., .05, .05, .05),
    "left_camera": (.2, .2, .1, .2, .2, .2),
}
CAMERA_VARIATIONS = {"external": ("left_camera",), "wrist": ("wrist_camera",),
                     "both": ("wrist_camera", "left_camera")}
TABLE_MATERIALS = ("Oak", "Walnut_Planks", "Bamboo", "Black_Matte")
# Older DROID lighting experiments predate the complete lighting selections.
LEGACY_LIGHTS = {
    "Directional": ("TopDownDirectionalLightCfg", "top_down_directional_light", 200),
    "RedLight": ("RedSphereLightCfg", "red_sphere_light", 100),
    "GreenLight": ("GreenSphereLightCfg", "green_sphere_light", 100),
    "BlueLight": ("BlueSphereLightCfg", "blue_sphere_light", 100),
}


def validate(*, noise, objects, workspace, randomize_background, background_seed,
             background, lighting_selection, lighting_intensity, table_material, camera_pose_variation):
    """Reject contradictory requests before starting Kit or opening a recorder."""
    if noise is None and (objects is not None or workspace is not None):
        raise ValueError("--init-pose-objects and --init-pose-workspace require --init-pose-noise")
    if noise is not None:
        if len(noise) not in (1, 2) or not all(map(isfinite, noise)) or noise[0] < 0:
            raise ValueError("--init-pose-noise takes a nonnegative displacement and optional yaw")
        if len(noise) == 2 and not 0 <= noise[1] <= 180:
            raise ValueError("--init-pose-noise yaw must be between 0 and 180 degrees")
    if workspace is not None and (len(workspace) != 4 or not all(map(isfinite, workspace))
                                  or workspace[0] >= workspace[1] or workspace[2] >= workspace[3]):
        raise ValueError("--init-pose-workspace requires increasing X and Y bounds")
    if background_seed is not None and not randomize_background:
        raise ValueError("--background-seed requires --randomize-background")
    if background is not None and (not background or Path(background).name != background or randomize_background):
        raise ValueError("--background needs a bundled filename and excludes --randomize-background")
    if lighting_selection is not None and (randomize_background or background is not None
                                            or lighting_intensity is not None):
        raise ValueError("--lighting-selection includes its background and intensities")
    if lighting_intensity is not None and (not isfinite(lighting_intensity) or lighting_intensity < 0):
        raise ValueError("--lighting-intensity must be finite and nonnegative")
    if table_material is not None and table_material not in TABLE_MATERIALS:
        raise ValueError(f"Unknown --table-material {table_material!r}, choose from {TABLE_MATERIALS}")
    if camera_pose_variation is not None and camera_pose_variation not in CAMERA_VARIATIONS:
        raise ValueError(f"Unknown --camera-pose-variation {camera_pose_variation!r}")


def _reset_camera(env, env_ids, pose_range, camera_names):
    from robolab.core.events.reset_camera import reset_camera_pose_uniform

    # TiledCamera caches poses across resets. Refresh the base before sampling
    # and the result before RoboLab records camera.data in record_post_reset.
    for name in camera_names:
        env.scene[name]._update_poses(env_ids)
    reset_camera_pose_uniform(env, env_ids, pose_range, camera_names)
    for name in camera_names:
        env.scene[name]._update_poses(env_ids)


def reset_events(noise, objects, workspace, camera_pose_variation):
    from isaaclab.managers import EventTermCfg
    from robolab.eval.runner import init_pose_event_from_args

    events = init_pose_event_from_args(SimpleNamespace(
        init_pose_noise=noise, init_pose_objects=objects, init_pose_workspace=workspace)) or {}
    for name in CAMERA_VARIATIONS.get(camera_pose_variation, ()):
        keys = ("x", "y", "z", "roll", "pitch", "yaw")
        ranges = {key: (-v, v) for key, v in zip(keys, CAMERA_RANGES[name])}
        events[f"randomize_{name}"] = EventTermCfg(
            func=_reset_camera, mode="reset",
            params={"camera_names": [CAMERAS[name]], "pose_range": ranges})
    return events or None


def scene_config(scene, seed, background, lighting_selection, lighting_intensity):
    """Apply the fixed-background and legacy lighting sweeps to a fresh RoboLab config."""
    if background is None and lighting_selection not in LEGACY_LIGHTS and lighting_intensity is None:
        return scene
    from robolab.core.environments import parse_env_cfg
    from robolab.variations import lighting
    from robolab.variations.backgrounds import find_background_files

    cfg = parse_env_cfg(scene, device="cuda:0", seed=seed, num_envs=1, use_fabric=True,
                        env_spacing=None, eye=None, lookat=None)
    dome = cfg.scene.dome_light.spawn
    if background is not None:
        path = find_background_files(filename=background)
        if not path:
            raise ValueError(f"Unknown RoboLab background {background!r}")
        dome.texture_file = path
    if lighting_selection in LEGACY_LIGHTS:
        cls, field, intensity = LEGACY_LIGHTS[lighting_selection]
        cfg.scene.sphere_light = getattr(getattr(lighting, cls)(), field)
        dome.intensity = intensity
    elif lighting_intensity is not None:
        # The lighting-intensity sweep uses the HDR dome alone.
        cfg.scene.sphere_light = None
        dome.intensity = lighting_intensity
    return cfg


def set_table_material(env, name):
    """Bind the selected material to the episode's tabletop before the initial resets."""
    from isaaclab.sim import find_matching_prims
    from pxr import UsdShade

    root, = find_matching_prims(env.scene.cfg.scene.prim_path)
    top = root.GetPrimAtPath("table/table_01/top")
    material = UsdShade.Material(root.GetPrimAtPath(f"table/Looks/{name}"))
    if not top or not material or not UsdShade.MaterialBindingAPI.Apply(top).Bind(
            material, UsdShade.Tokens.weakerThanDescendants):
        raise ValueError(f"Could not bind table material {name!r} to {root.GetPath()}")


def prepare_camera_reset(env, variation):
    # RoboLab's initial-pose reader uses row zero. Discard the warmup draw
    # before the episode reset, while no HDF5 stream is open.
    env.recorder_manager.clear()
    # Isaac Lab 2.3.2 TiledCamera omits Camera's USD sync. Without it, the next
    # render restores the nominal mounts. Persist only the final reset's draw.
    for name in CAMERA_VARIATIONS[variation]:
        env.scene[CAMERAS[name]]._view._sync_usd_on_fabric_write = True
    env.cfg.num_rerenders_on_reset = max(2, env.cfg.num_rerenders_on_reset)


def camera_mounts(env, variation):
    """Read USD's local mounts directly. Fabric world poses can lag the reset by a frame."""
    from isaaclab.utils.math import convert_camera_frame_orientation_convention

    result = {}
    for name in CAMERA_VARIATIONS[variation]:
        # An early physics artifact can trigger another reset. Keep the episode's
        # calibration fixed once it has been handed to the client.
        env.event_manager.get_term_cfg(f"randomize_{name}").params["camera_names"] = []
        view = env.scene[CAMERAS[name]]._view
        pos, quat = view.get_local_poses()
        rot = convert_camera_frame_orientation_convention(quat, origin="opengl", target="ros")
        result[name] = {"translation_m": pos[0].tolist(), "rotation_xyzw": rot[0, [1, 2, 3, 0]].tolist()}
    return result
