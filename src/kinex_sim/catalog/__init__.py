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
    """Use basic by default. Only pass a named basic to backends that declare it."""
    declared = config.get("configurations", {})
    if name == DEFAULT or (name == "basic" and name not in declared):
        return None
    if name is not None and name not in declared:
        raise ValueError(f"{config['name']} has no configuration {name!r} "
                         f"(its configurations: {', '.join(declared) or 'none'})")
    return name


def _entries(name, directory, config):
    result = {}
    for task in tomllib.loads((directory / config["task_catalog"]).read_text())["tasks"]:
        if task["id"] in result or not task["id"].startswith(name + "/"):
            raise ValueError(f"Invalid or duplicate task ID: {task['id']}")
        # The step limit of a stepped episode, upstream's evaluation horizon; absent where upstream has none.
        limit = task.get("max_steps")
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError(f"{task['id']}: max_steps must be a positive integer")
        result[task["id"]] = dict(task, simulator=name)
    return result


def tasks(project=None, name=None):
    root = project_root(project)
    names = [name] if name else sorted(p.parent.name for p in (root / "simulators").glob("*/simulator.toml"))
    result = {}
    for item in names:
        _, directory, config = simulator(item, root)
        result.update(_entries(item, directory, config))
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

    root, directory, config = simulator(name, project)
    if "instance_catalog" not in config:
        return {}
    read_instances = adapter_hook(root, config, "instance_catalog")
    return read_instances(asset_root(root) / name, _entries(name, directory, config).values())


def resolve_many(selection, requested, project=None, *, all_tasks=False):
    """Resolve one task name or a list in request order from a fresh catalog.
    A bare simulator selects its default, or the whole catalog when preparing it."""
    if isinstance(requested, str):
        requested = [requested]
    name, separator, slug = selection.partition("/")
    if not separator and not requested:
        root = project_root(project)
        if not (root / "simulators" / name / "simulator.toml").is_file():
            matches = [entry for entry in tasks(root).values()
                       if selection in (entry["native_task"], entry["id"].split("/", 1)[1])]
            # Within a simulator aliases select the first catalog entry, just as with --task. Native tasks that a
            # variant shares with the simulator whose adapter it runs (RoboTwin 2.0-Plus) stay the latter's.
            names = {entry["simulator"] for entry in matches}
            if len(names) > 1:
                variants = {item for item in names
                            if Path(simulator(item, root)[2].get("python_path", "")).name in names - {item}}
                matches = [entry for entry in matches if entry["simulator"] not in variants]
            if len({entry["simulator"] for entry in matches}) > 1:
                raise ValueError(f"Ambiguous task {selection!r}; use simulator/task")
            if matches:
                name, separator, slug = matches[0]["id"].partition("/")
    root, directory, config = simulator(name, project)
    if requested and separator:
        raise ValueError("Select a task either in the ID or with --task")
    entries = _entries(name, directory, config)
    # Match either spelling, preserving the catalog's first match if aliases overlap.
    aliases = {}
    for entry in entries.values():
        aliases.setdefault(entry["id"].split("/", 1)[1], entry)
        aliases.setdefault(entry["native_task"], entry)
    selected = []
    for target in requested or [slug if separator else config["default_task"]]:
        target = target.removeprefix(name + "/")
        if target not in aliases:
            raise ValueError(f"Unknown task {target!r}; run kinex-sim tasks list --simulator {name}")
        selected.append(aliases[target])
    if all_tasks and not requested and selection == config["name"]:
        return root, config, list(entries.values())
    return root, config, selected


def resolve(selection, project=None, task=None):
    root, config, entries = resolve_many(selection, task, project)
    return root, config, entries[0]


def selected_task(config, task):
    """The name passed to launch and provisioning commands for a task: its native task, or
    its catalog ID without the simulator prefix where native tasks repeat (task_selector = "catalog")."""
    return task["id"].split("/", 1)[1] if config.get("task_selector") == "catalog" else task["native_task"]


def asset_task(config, task):
    """Pass catalog-aware asset hooks the resolved entry so batches need no further catalog reads."""
    return task if config.get("task_selector") == "catalog" else task["native_task"]


def preparation_tasks(selection, project=None, task=None):
    """A bare simulator prepares its entire catalog; explicit selections narrow it."""
    return resolve_many(selection, task, project, all_tasks=True)
