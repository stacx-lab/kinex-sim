"""Idempotent preparation and read-only readiness reports."""
from contextlib import contextmanager
import hashlib
import json
import shutil
import subprocess
import sys

from kinex_sim.assets import file_lock
from kinex_sim.catalog import preparation_tasks, resolve, selected_task
from kinex_sim.storage import local_environment
from .environment import activated, native_activated, overlay_command


@contextmanager
def workspace_lock(root, name, *, shared=False):
    try:
        with file_lock(root / ".runtime" / f"prepare-{name}.lock", shared=shared, blocking=False) as handle:
            yield handle
    except BlockingIOError:
        raise ValueError(f"{name} is running or being prepared; stop its runs before preparing, "
                         "or wait for preparation to finish before launching") from None


def lock_identity(path):
    """pixi.lock as what it locks: each platform's name replaced by the platform it names, since some pixi versions
    rename platforms (p1 becomes linux-64-glibc-2-31) without changing a package."""
    import yaml
    lock = yaml.load(path.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    names = {platform["name"]: json.dumps({k: v for k, v in platform.items() if k != "name"}, sort_keys=True)
             for platform in lock.get("platforms") or []}
    for environment in (lock.get("environments") or {}).values():
        environment["packages"] = {names.get(name, name): packages
                                   for name, packages in (environment.get("packages") or {}).items()}
    lock["platforms"] = sorted(names.values())
    return json.dumps(lock, sort_keys=True, default=str).encode()


def build_identity(root, config):
    """Inputs of a simulator's ROS build."""
    files = [(root, root / name) for name in
             ("pyproject.toml", "pixi.toml", "pixi.lock", f"simulators/{config['name']}/simulator.toml")]
    for base in (root / "ros2", root / config.get("ros_source", f"simulators/{config['name']}")):
        files += [(base, p) for p in base.rglob("*") if p.name in
                  ("setup.py", "setup.cfg", "package.xml", "CMakeLists.txt")
                  or p.suffix in (".msg", ".srv")
                  or (p.parent.name == "launch" and p.suffix == ".py")]
    digest = hashlib.sha256()
    for base, path in sorted(files):
        digest.update(str(path.relative_to(base)).encode())
        digest.update(lock_identity(path) if path.name == "pixi.lock" else path.read_bytes())
    return {"schema": 4, "package": config["ros_package"], "build_hash": digest.hexdigest()}


def native(config):
    """Configuration of the simulator's native interpreter; the ROS environment by default."""
    return {**config, "environment": config.get("native_environment") or config["environment"]}


def environment_interpreter(python, env):
    return json.loads(subprocess.check_output(
        [str(python), "-c", "import json; from kinex_sim.provisioning.workspace import interpreter; "
         "print(json.dumps(interpreter()))"], env=env, text=True))


def doctor(selection, *, project=None, task=None, all_tasks=False):
    if all_tasks:
        root, config, selected = preparation_tasks(selection, project, task)
    else:
        root, config, entry = resolve(selection, project, task)
        selected = [entry]
    issues = []
    source = root / config["source"]
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
        if config["source_revision"] != revision:
            issues.append("Upstream is not at the pinned revision")
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=source, text=True)
        if dirty:
            issues.append("Upstream has tracked modifications; store changes as patches")
        from .source import fingerprint, nested_sources
        for nested in nested_sources(config):
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root / nested["source"],
                                           text=True).strip()
            if head != nested["source_revision"]:
                issues.append(f"{nested['source']} is not at its pinned revision")
        prepared = json.loads((root / ".runtime" / config["name"] / ".prepared.json").read_text())
        if prepared != fingerprint(root, config, revision):
            issues.append("Generated upstream source or patches are stale")
    except (OSError, ValueError, subprocess.CalledProcessError):
        issues.append("Pinned upstream or prepared source is missing")
    workspace = root / ".workspaces" / config["name"]
    try:
        built = json.loads((workspace / "project.json").read_text())
        if built != build_identity(root, config):
            issues.append("ROS build is stale")
    except (OSError, ValueError, KeyError):
        issues.append("ROS build is missing")
    try:
        python, env = activated(root, config)
        command = [python, "-m", "kinex_sim.provisioning.check", config["name"]]
        for entry in selected:
            command += ["--task", selected_task(config, entry)]
        command = overlay_command(root, config, command)
        result = subprocess.run(command, env=env, cwd=root, capture_output=True, text=True, timeout=30)
        if result.returncode:
            issues.append((result.stderr or result.stdout).strip()[-1500:])
        if config.get("native_environment"):
            native_python, native_env = native_activated(root, config)
            command = [native_python, "-m", "kinex_sim.provisioning.check", config["name"], "--native"]
            for entry in selected:
                command += ["--task", selected_task(config, entry)]
            result = subprocess.run(command, env=native_env, cwd=root, capture_output=True, text=True,
                                    timeout=120)
            if result.returncode:
                issues.append((result.stderr or result.stdout).strip()[-1500:])
        marker = json.loads((workspace / "interpreter.json").read_text())
        if marker != environment_interpreter(python, env):
            issues.append("Build interpreter differs from the simulator environment")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        issues.append(str(error))
    task_option = "" if all_tasks else f" --task {selected_task(config, selected[0])}"
    return {"simulator": config["name"], "task": selected[0]["id"] if len(selected) == 1 else None,
            "tasks": [entry["id"] for entry in selected], "ready": not issues,
            "issues": issues, "next_steps": [] if not issues else
            [f"kinex-sim prepare {config['name']}{task_option}"]}


def prepare(selection, *, project=None, task=None, runtime_only=False, assets_only=False):
    """Install a simulator, optionally separating the build from asset preparation."""
    if runtime_only and assets_only:
        raise ValueError("Select only one preparation stage")
    root, config, selected = preparation_tasks(selection, project, task)
    all_tasks = task is None and selection == config["name"]
    with workspace_lock(root, config["name"]):
        def run(command, **kwargs):
            subprocess.run(list(map(str, command)), cwd=root, stdout=sys.stderr, stderr=sys.stderr,
                           check=True, **kwargs)
        if not assets_only:
            from .source import sync_source
            for environment in dict.fromkeys((config["environment"], native(config)["environment"])):
                run(["pixi", "install", "--locked", "--manifest-path", root / "pixi.toml",
                     "-e", environment], env=local_environment(root))
            sync_source(root, config, runtime_only)
        python, env = activated(root, config)
        # Upstream source and assets are prepared by the interpreter that imports them.
        source_python, source_env = (native_activated(root, config) if config.get("native_environment")
                                     else (python, env))
        command = [source_python, "-m", "kinex_sim.provisioning.source", config["name"], "--project", root]
        if not all_tasks:
            command += ["--task", selected_task(config, selected[0])]
        if runtime_only:
            command.append("--runtime-only")
        if assets_only:
            command.append("--assets-only")
        run(command, env=source_env)
        if not assets_only:
            workspace = root / ".workspaces" / config["name"]
            marker = workspace / "project.json"
            identity = build_identity(root, config)
            previous = json.loads(marker.read_text()) if marker.is_file() else None
            interpreter_marker = workspace / "interpreter.json"
            old_interpreter = json.loads(interpreter_marker.read_text()) if interpreter_marker.exists() else None
            if workspace.exists() and (previous != identity or old_interpreter != environment_interpreter(python, env)):
                print(f"[prepare] rebuilding generated workspace for {config['name']}", file=sys.stderr)
                shutil.rmtree(workspace)
            run([python, "-m", "kinex_sim.provisioning.workspace", "--project", root,
                 "--simulator", config["name"]], env=env)
            marker.write_text(json.dumps(identity, indent=2) + "\n")
    if runtime_only:
        return {"simulator": config["name"], "runtime_installed": True, "ready": False}
    result = doctor(selection, project=root, task=task, all_tasks=all_tasks)
    if not result["ready"]:
        raise ValueError("Preparation checks failed: " + "; ".join(result["issues"]))
    return result
