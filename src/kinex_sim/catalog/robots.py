"""Discover measured rigs and export an offline Kinex workspace.

A simulator owns its rigs, plus a directory per device configuration in its adapter.
Read fresh rig profiles, merge the selected configuration, then apply the task and
seed hook to that result. Only workspace content is copied from the adapter.
"""
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import shutil
import tempfile

import yaml

from kinex_sim.catalog import adapter_hook, check_configuration, resolve, simulator, yaml_text
from kinex_sim.project import project_root
from kinex_sim.runs.domains import check_domain

# Kinex workspace content a rig or configuration may ship besides its profiles: its function library
# (kinex.lib.<module>), saved programs and skills.
SHIPPED = ("lib", "programs", "skills")
CACHE_FILES = ("__pycache__", "*.pyc")
IGNORED = shutil.ignore_patterns(*CACHE_FILES)
WITHOUT_MODEL = shutil.ignore_patterns(*CACHE_FILES, "*.urdf")


def list_robots(project=None):
    root = project_root(project) / "simulators"
    return sorted(f"{path.parents[2].name}/{path.parent.name}"
                  for path in root.glob("*/rigs/*/workspace.yaml"))


def rig_directory(root, identifier):
    name, rig = identifier.split("/")
    return root / "simulators" / name / "rigs" / rig


def merge(profile, changes):
    """Change a profile in place by a JSON merge patch (RFC 7386): mappings merge key by key, None removes,
    other values replace. Unlike RFC 7386, a mapping new to the profile is assigned whole, nulls included:
    profiles keep null facts, such as a camera's fps."""
    for key, value in changes.items():
        if value is None:
            profile.pop(key, None)
        elif isinstance(value, dict) and isinstance(profile.get(key), dict):
            merge(profile[key], value)
        else:
            profile[key] = value


def apply(profiles, changes, source):
    """Merge profile changes by device into profiles by device; source names them in errors."""
    unknown = set(changes) - set(profiles)
    if unknown:
        raise ValueError(f"{source} changes unknown devices {sorted(unknown)}")
    for name, change in changes.items():
        merge(profiles[name], change)


def configuration_directory(root, identifier, configuration):
    """Resolve the device set without importing the simulator or its native dependencies."""
    name, _ = identifier.split("/")
    _, folder, manifest = simulator(name, root)
    selected = check_configuration(manifest, configuration) or "basic"
    directory = folder / manifest["ros_package"] / "configurations" / selected
    if not directory.is_dir():
        raise ValueError(f"robot {identifier} has no configuration {selected!r}")
    return directory


def catalog_profiles(root, identifier, configuration=None):
    """A catalog robot's device profiles by device name, in a configuration of its simulator."""
    return _profiles(rig_directory(root, identifier), configuration_directory(root, identifier, configuration))


def _profiles(rig, selected):
    """Load a fresh copy for each export so task and seed changes stay local to the episode."""
    profiles = {path.parent.name: yaml.safe_load(path.read_text())
                for path in sorted((rig / "devices").glob("*/profile.yaml"))}
    patch = selected / "profiles.yaml"
    if patch.is_file():
        apply(profiles, yaml.safe_load(patch.read_text()) or {}, f"configuration {selected.name!r}")
    return profiles


def changes(root, config, task, seed, profiles=None):
    """The simulator's profile changes for a task and seed, by device, given the robot's profiles (default: its
    catalog profiles); none without a workspace hook."""
    if not config.get("workspace"):
        return {}
    hook = adapter_hook(root, config, "workspace")
    return hook(root / ".runtime" / config["name"], task["native_task"], seed,
                catalog_profiles(root, task["robot"]) if profiles is None else profiles)


@contextmanager
def _workspace_export(target, exported):
    """Stage a complete export and publish it only after every file has been written."""
    present = [name for name in exported if (target / name).exists() or (target / name).is_symlink()]
    if present:
        raise ValueError(f"workspace already contains {', '.join(present)}; export into a new directory")
    config_file = (target / "kinex.json").resolve()
    config_value = {}
    if config_file.exists():
        # Replacing a file only needs directory permissions. Respect read-only settings as well.
        with config_file.open("r+") as stream:
            config_value = json.load(stream)
        if not isinstance(config_value, dict):
            raise ValueError("kinex.json must contain a JSON object")
    config_value.setdefault("python", {"provider": "ros-jazzy"})
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = target.is_dir()
    with tempfile.TemporaryDirectory(prefix=".kinex-export-", dir=target if existing else target.parent) as temporary:
        staging = Path(temporary) / ".kinex"
        staging.mkdir()
        settings = staging / "kinex.json"
        settings.write_text(json.dumps(config_value, indent=2) + "\n")
        if config_file.exists():
            shutil.copymode(config_file, settings)
        yield staging
        if not existing:
            staging.rename(target)
        else:
            # Merge into a user's workspace. Leave their settings intact until all new paths are in place.
            with ExitStack() as rollback:
                for name in exported:
                    (staging / name).rename(target / name)
                    rollback.callback((target / name).rename, staging / name)
                settings.replace(config_file)
                rollback.pop_all()


def setup(selection, directory=None, *, seed=None, project=None, domain_id=0, configuration=None,
          camera_pose_variation=None):
    """Export the devices and client files for the requested task, seed and configuration.

    Resolve the seed as launch does. Mark all devices loaded so Kinex activates them at startup.
    """
    check_domain(domain_id)
    root, config, task = resolve(selection, project)
    configuration = check_configuration(config, configuration)
    seed = seed if seed is not None else task.get("seed", 0)
    identifier = task["robot"]
    if identifier not in list_robots(root):
        raise ValueError(f"task {task['id']} names an unknown robot {identifier!r}")
    rig = rig_directory(root, identifier)
    selected = configuration_directory(root, identifier, configuration)
    source = selected / "workspace"
    profiles = _profiles(rig, selected)
    apply(profiles, changes(root, config, task, seed, profiles), f"{config['name']}'s workspace hook")
    if camera_pose_variation is not None:
        # Reset events sample the extrinsics in Kit. Only a matching live world knows them.
        from kinex_sim.runs.api import describe
        if "camera_pose_variation" not in config.get("scene_options", ()):
            raise ValueError(f"{config['name']} takes no --camera-pose-variation")
        live = describe(domain_id, project=root)
        episode = live["episode"]
        mounts = episode["initialization"].get("camera_mounts")
        if (episode["task_id"] != task["id"] or live["seed"] != seed
                or (episode["configuration"] or "basic") != (configuration or "basic")
                or episode["scene"].get("camera_pose_variation") != camera_pose_variation or not mounts):
            raise ValueError("Camera calibration requires the same live task, seed, configuration and variation")
        apply(profiles, {name: {"frames": {"base": mount}} for name, mount in mounts.items()},
              "sampled camera mounts")
    shipped = [name for name in SHIPPED if (source / name).is_dir()]
    target = Path(directory or Path.cwd()).resolve() / ".kinex"
    with _workspace_export(target, ("workspace.yaml", "devices", *shipped)) as staging:
        shutil.copy(rig / "workspace.yaml", staging)
        for name in shipped:
            shutil.copytree(source / name, staging / name, ignore=IGNORED)
        for name, value in profiles.items():
            # A configuration can omit a device's model while sharing its rig.
            device = staging / "devices" / name
            shutil.copytree(rig / "devices" / name, device, ignore=IGNORED if "model" in value else WITHOUT_MODEL)
            value["loaded"] = True
            value["runtime"] = {**value["runtime"], "domain_id": domain_id}
            (device / "profile.yaml").write_text(yaml_text(value))
    return {"task": task["id"], "seed": seed, "configuration": configuration, "robot": identifier,
            "workspace": str(target), "loaded": True}
