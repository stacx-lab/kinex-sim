"""Discover measured rigs and export an offline Kinex workspace.

A simulator owns its rigs, plus a directory per device configuration in its adapter.
Read fresh rig profiles, merge the selected configuration, then apply the task and
seed hook to that result. Only workspace content is copied from the adapter.
"""
import importlib
from pathlib import Path
import json
import shutil
import sys
import tempfile

import yaml

from kinex_sim.catalog import check_configuration, resolve, simulator, yaml_text
from kinex_sim.project import project_root
from kinex_sim.runs.domains import check_domain

# Kinex workspace content a rig or configuration may ship besides its profiles: its function library
# (kinex.lib.<module>), saved programs and skills.
SHIPPED = ("lib", "programs", "skills")
IGNORED = shutil.ignore_patterns("__pycache__", "*.pyc")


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
    module, function = config["workspace"].split(":")
    path = str(root / config["python_path"])
    added = path not in sys.path
    if added:
        sys.path.insert(0, path)
    try:
        hook = getattr(importlib.import_module(module), function)
    finally:
        if added:
            sys.path.remove(path)
    return hook(root / ".runtime" / config["name"], task["native_task"], seed,
                catalog_profiles(root, task["robot"]) if profiles is None else profiles)


def setup(selection, directory=None, *, seed=None, project=None, domain_id=0, configuration=None):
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
    exported = ["workspace.yaml", "devices", *(name for name in SHIPPED if (source / name).is_dir())]
    target = Path(directory or Path.cwd()).resolve() / ".kinex"
    present = [name for name in exported if (target / name).exists()]
    if present:
        raise ValueError(f"workspace already contains {', '.join(present)}; export into a new directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".kinex-export-", dir=target.parent) as temporary:
        staging = Path(temporary)
        shutil.copy(rig / "workspace.yaml", staging)
        shutil.copytree(rig / "devices", staging / "devices", ignore=IGNORED)
        for name in SHIPPED:
            if (source / name).is_dir():
                shutil.copytree(source / name, staging / name, ignore=IGNORED)
        for name, value in profiles.items():
            value["loaded"] = True
            value["runtime"] = {**value["runtime"], "domain_id": domain_id}
            (staging / "devices" / name / "profile.yaml").write_text(yaml_text(value))
        target.mkdir(exist_ok=True)
        for name in exported:
            (staging / name).rename(target / name)
    config_file = target / "kinex.json"
    config_value = json.loads(config_file.read_text()) if config_file.exists() else {}
    config_value.setdefault("python", {"provider": "ros-jazzy"})
    config_file.write_text(json.dumps(config_value, indent=2) + "\n")
    return {"task": task["id"], "seed": seed, "configuration": configuration, "robot": identifier,
            "workspace": str(target), "loaded": True}
