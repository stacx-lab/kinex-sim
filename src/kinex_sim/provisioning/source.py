"""Materialize a pinned upstream plus ordered patches outside the source checkout."""
import argparse
from functools import partial
import hashlib
import importlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from kinex_sim.assets import asset_root, file_lock, link_asset
from kinex_sim.project import project_root
from kinex_sim.catalog import asset_task, preparation_tasks, simulator
from kinex_sim.storage import local_environment


def run(*args, cwd):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def nested_sources(config):
    """Pinned upstreams exported into the generated tree, such as forks that are git submodules."""
    return config.get("nested_sources", [])


def sync_source(root, config, runtime_only=False):
    """Clone the pinned checkout and any nested pinned checkouts."""
    for nested in nested_sources(config):
        _sync(root, root / nested["source"], nested["source_url"], nested["source_revision"])
    omit = config.get("bundled_assets", {}) if runtime_only else ()
    return _sync(root, root / config["source"], config["source_url"], config["source_revision"], omit)


def _sync(root, source, url, revision, omit=()):
    """Clone a pinned checkout without relying on a parent git repository."""
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        temporary = source.with_name(source.name + ".clone")
        if temporary.exists():
            shutil.rmtree(temporary)
        try:
            options = ["--filter=blob:none"] if omit else []
            run("git", "clone", "--no-checkout", *options, url, str(temporary), cwd=root)
            if omit:
                run("git", "sparse-checkout", "set", "--no-cone", "/*",
                    *(f"!/{name}/" for name in omit), cwd=temporary)
            run("git", "checkout", "--detach", revision, cwd=temporary)
            temporary.rename(source)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    if run("git", "status", "--porcelain", "--untracked-files=no", cwd=source):
        raise ValueError("upstream has local changes; preserve them before preparing")
    if run("git", "rev-parse", "HEAD", cwd=source) != revision:
        run("git", "fetch", "origin", revision, cwd=source)
        run("git", "checkout", "--detach", revision, cwd=source)
    return source


def fingerprint(root, config, revision):
    patch_dir = root / config["patches"]
    series = patch_dir / "series"
    names = [line.strip() for line in series.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    patches = [patch_dir / name for name in names]
    result = {"revision": revision, "patches": [
        {"file": name, "sha256": hashlib.sha256(patch.read_bytes()).hexdigest()}
        for name, patch in zip(names, patches)
    ]}
    if nested_sources(config):
        result["nested"] = [{"path": nested["path"], "revision": nested["source_revision"]}
                            for nested in nested_sources(config)]
    return result


def _export(source, revision, destination, *paths):
    # A pinned tree can be several GiB. Extract into staging as Git writes the archive.
    command = ["git", "archive", revision, "--", *paths]
    with subprocess.Popen(command, cwd=source, stdout=subprocess.PIPE) as archive:
        read_error = None
        try:
            with tarfile.open(fileobj=archive.stdout, mode="r|") as contents:
                contents.extractall(destination, filter="data")
        except tarfile.ReadError as error:
            read_error = error  # Git may have failed before writing a complete archive.
        # Drain any padding after the end marker before waiting on the pipe.
        while archive.stdout.read(64 * 1024):
            pass
    if archive.returncode:
        raise subprocess.CalledProcessError(archive.returncode, command)
    if read_error:
        raise read_error


def _export_runtime(source, revision, destination, bundles):
    if not bundles:
        return _export(source, revision, destination)
    # git archive prefetches every blob even with exclusions. The index was checked
    # against the pinned revision above. Export only its non-asset entries.
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--", ".", *(f":(exclude){path}" for path in bundles)], cwd=source)
    subprocess.run(["git", "checkout-index", "-z", "--stdin", f"--prefix={destination.resolve()}/"],
                   input=paths, cwd=source, check=True)


def materialize(root, name):
    _, _, config = simulator(name, root)
    source = root / config["source"]
    revision = run("git", "rev-parse", "HEAD", cwd=source)
    if config["source_revision"] != revision:
        raise ValueError("upstream must be initialized at the pinned revision")
    if run("git", "status", "--porcelain", "--untracked-files=no", cwd=source):
        raise ValueError("upstream has tracked changes; store them as patches, then restore it")
    for nested in nested_sources(config):
        checkout = root / nested["source"]
        if run("git", "rev-parse", "HEAD", cwd=checkout) != nested["source_revision"]:
            raise ValueError(f"{nested['source']} must be initialized at its pinned revision")
        if run("git", "status", "--porcelain", "--untracked-files=no", cwd=checkout):
            raise ValueError(f"{nested['source']} has tracked changes; store them as patches")
    patch_dir = root / config["patches"]
    identity = fingerprint(root, config, revision)
    patches = [patch_dir / entry["file"] for entry in identity["patches"]]
    destination = root / ".runtime" / config["name"]
    marker = destination / ".prepared.json"
    if destination.exists():
        if marker.exists() and json.loads(marker.read_text()) == identity:
            return destination, config
        raise ValueError(f"stale or incomplete generated source: remove {destination} and retry")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "source"
        staging.mkdir()
        # Bundles are restored separately only when populating a missing asset store.
        _export_runtime(source, revision, staging, config.get("bundled_assets"))
        for nested in nested_sources(config):
            target = staging / nested["path"]
            if target.exists() and any(target.iterdir()):
                raise ValueError(f"nested source path is occupied: {nested['path']}")
            target.mkdir(parents=True, exist_ok=True)
            _export(root / nested["source"], nested["source_revision"], target)
        # Patches apply to the assembled tree, including nested sources.
        # Prevent git apply from discovering an enclosing repository.
        run("git", "init", "-q", cwd=staging)
        for patch in patches:
            run("git", "apply", "--check", str(patch.resolve()), cwd=staging)
            run("git", "apply", str(patch.resolve()), cwd=staging)
        (staging / ".prepared.json").write_text(json.dumps(identity, indent=2) + "\n")
        staging.rename(destination)
    return destination, config


def store_bundles(root, config, destination):
    """Link the generated tree to the store's copy of each revision's bundled assets, which outlives the tree and may be
    shared by several checkouts."""
    for path, cached in config.get("bundled_assets", {}).items():
        stored = asset_root(root) / config["name"] / f"{cached}-{config['source_revision']}"
        if not stored.is_dir():
            with (file_lock(stored.with_name(f".{stored.name}.lock")),
                  tempfile.TemporaryDirectory(prefix=f".{stored.name}-", dir=stored.parent) as temporary):
                if not stored.is_dir():
                    _export(root / config["source"], config["source_revision"], temporary, path)
                    (Path(temporary) / path).rename(stored)
        link_asset(stored, destination / path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator")
    parser.add_argument("--project", type=Path)
    parser.add_argument("--task", help="download assets only for this task; default: all cataloged tasks")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--runtime-only", action="store_true")
    stage.add_argument("--assets-only", action="store_true")
    args = parser.parse_args()
    root = project_root(args.project)
    os.environ.update(local_environment(root))
    _, _, selected = preparation_tasks(args.simulator, root, args.task)
    with file_lock(root / ".runtime" / f"{args.simulator}.lock"):
        destination, config = materialize(root, args.simulator)
        if not args.assets_only:
            # Exclude upstream policy/training extras; the environment owns dependencies.
            editables = [(destination / package, {}) for package in config.get("install", ["."])]
            # Exported trees carry no git metadata; a nested source may pin its build version.
            editables += [(destination / nested["path"] / package, nested.get("build_environment", {}))
                          for nested in nested_sources(config) for package in nested.get("install", [])]
            for editable, environment in editables:
                subprocess.run(["uv", "pip", "install", "--python", sys.executable,
                                "--no-deps", "-e", str(editable)], check=True,
                               env={**os.environ, **environment})
        if args.runtime_only:
            return
        store_bundles(root, config, destination)
        # A newly installed editable .pth is only loaded by the next interpreter.
        sys.path.insert(0, str(destination))
        sys.path.insert(0, str(root / config["python_path"]))
        module, function = config["asset_preparer"].split(":")
        adapter = importlib.import_module(module)
        prepare_task = partial(getattr(adapter, function), destination)
        for index, task in enumerate(selected, 1):
            print(f"[prepare] task {index}/{len(selected)}: {task['id']}", flush=True)
            try:
                # Mount once, under the first task's error reporting and this invocation's lock.
                if index == 1 and len(selected) > 1 and hasattr(adapter, "prepare_batch"):
                    prepare_task = adapter.prepare_batch(destination)
                prepare_task(asset_task(config, task))
            except Exception as error:
                raise RuntimeError(f"Asset preparation failed for {task['id']}: {error}") from error


if __name__ == "__main__":
    main()
