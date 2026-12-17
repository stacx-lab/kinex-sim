"""Declarative simulator and task discovery; never import native backends."""
import importlib
from pathlib import Path
import sys
import tomllib

import yaml

from kinex_sim.project import project_root


def yaml_text(value):
    """A profile or manifest as YAML, every string on one line, so a line search finds whole descriptions."""
    return yaml.safe_dump(value, sort_keys=False, width=float("inf"))


def simulator(name, project=None):
    root = project_root(project)
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Invalid simulator: {name}")
    directory = root / "simulators" / name
    manifest = directory / "simulator.toml"
    if not manifest.is_file():
        raise ValueError(f"Unknown simulator: {name}")
    config = tomllib.loads(manifest.read_text())
    return root, directory, config


# The name every simulator's standard devices answer to: --config default is no --config.
DEFAULT = "default"


def check_configuration(config, name):
    """A configuration the simulator's manifest declares (configurations), or None: its standard devices, which no
    name and DEFAULT both select."""
    declared = config.get("configurations", {})
    if name == DEFAULT:
        return None
    if name is not None and name not in declared:
        raise ValueError(f"{config['name']} has no configuration {name!r} "
                         f"(its configurations: {', '.join(declared) or 'none'})")
    return name


def tasks(project=None, name=None):
    root = project_root(project)
    names = [name] if name else sorted(p.parent.name for p in (root / "simulators").glob("*/simulator.toml"))
    result = {}
    for item in names:
        _, directory, config = simulator(item, root)
        for task in tomllib.loads((directory / config["task_catalog"]).read_text())["tasks"]:
            if task["id"] in result or not task["id"].startswith(item + "/"):
                raise ValueError(f"Invalid or duplicate task ID: {task['id']}")
            # The step limit of a stepped episode, upstream's evaluation horizon; absent where upstream has none.
            limit = task.get("max_steps")
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError(f"{task['id']}: max_steps must be a positive integer")
            result[task["id"]] = dict(task, simulator=item)
    return result


def adapter_hook(root, config, key):
    """Load a catalog hook without installing the adapter or importing its simulator."""
    module, function = config[key].split(":")
    path = str(root / config["python_path"])
    added = path not in sys.path
    if added:
        sys.path.insert(0, path)
    try:
        return getattr(importlib.import_module(module), function)
    finally:
        if added:
            sys.path.remove(path)


def instances(name, project=None):
    """Saved instances by task ID in native seed order, from an already prepared asset store."""
    from kinex_sim.assets import asset_root

    root, _, config = simulator(name, project)
    if "instance_catalog" not in config:
        return {}
    read_instances = adapter_hook(root, config, "instance_catalog")
    return read_instances(asset_root(root) / name, tasks(root, name).values())


def resolve(selection, project=None, task=None):
    name, separator, slug = selection.partition("/")
    if not separator and task is None:
        root = project_root(project)
        if not (root / "simulators" / name / "simulator.toml").is_file():
            matches = [entry for entry in tasks(root).values()
                       if selection in (entry["native_task"], entry["id"].split("/", 1)[1])]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous task {selection!r}; use simulator/task")
            if matches:
                return resolve(matches[0]["id"], root)
    root, _, config = simulator(name, project)
    if task is not None and separator:
        raise ValueError("Select a task either in the ID or with --task")
    target = task if task is not None else (slug if separator else config["default_task"])
    if target.startswith(name + "/"):
        target = target[len(name) + 1:]
    entries = tasks(root, name)
    for entry in entries.values():
        if target in (entry["id"].split("/", 1)[1], entry["native_task"]):
            return root, config, entry
    raise ValueError(f"Unknown task {target!r}; run kinex-sim tasks list --simulator {name}")


def selected_task(config, task):
    """The name a simulator's backend, asset preparer and checker receive for a catalog task: its native task, or
    its catalog ID without the simulator prefix where native tasks repeat (task_selector = "catalog")."""
    return task["id"].split("/", 1)[1] if config.get("task_selector") == "catalog" else task["native_task"]


def preparation_tasks(selection, project=None, task=None):
    """A bare simulator prepares its entire catalog; explicit selections narrow it."""
    root, config, selected = resolve(selection, project, task)
    entries = ([selected] if task is not None or selection != config["name"] else
               list(tasks(root, config["name"]).values()))
    return root, config, entries
