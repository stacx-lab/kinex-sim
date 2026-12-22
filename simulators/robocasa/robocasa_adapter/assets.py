"""Overlay the six kitchen asset packs on the generated RoboCasa tree."""
import json
from pathlib import Path
import shlex

from kinex_sim.assets import AssetStore, link_asset
from kinex_sim.assets.robocasa import ARCHIVES, URL, package, url, verify_receipt
from kinex_sim.storage import write_json

__all__ = ["ARCHIVES", "URL", "package", "url", "verify_receipt", "overlay", "prepare", "check_task", "MARKER"]
MARKER = ".asset_links.json"


def overlay(source, destination, mounted):
    """Link source at destination, descending into directories the upstream tree has.

    Upstream tracks some fixture files that an archive repeats; its own copies stay.
    """
    if destination.is_dir() and not destination.is_symlink():
        for child in sorted(source.iterdir()):
            overlay(child, destination / child.name, mounted)
    elif destination.is_symlink() or not destination.exists():
        link_asset(source, destination)
        mounted.append(destination)


def prepare(runtime, task, store=None):
    runtime = Path(runtime)
    try:
        return check_task(runtime, task)  # one preparation serves every task
    except RuntimeError:
        pass
    store = store or AssetStore()
    assets, mounted = runtime / "robocasa/models/assets", []
    for name, (_, root, parent) in ARCHIVES.items():
        overlay(package(store, name) / root, assets / parent / root, mounted)
    # Both upstreams warn on every import until a private macro module exists.
    for source in ("robocasa", "robosuite/robosuite"):
        (runtime / source / "macros_private.py").touch()
    write_json(runtime / MARKER, sorted(str(path.relative_to(runtime)) for path in mounted))
    check_task(runtime, task)
    print(f"[assets] RoboCasa kitchen assets ready; cache: {store.root}", flush=True)


def check_task(runtime, task):
    """Fail before constructing an environment; never download during a load."""
    runtime = Path(runtime)
    try:
        mounted = json.loads((runtime / MARKER).read_text())
        if mounted and all((runtime / path).exists() for path in mounted):
            return
    except (OSError, ValueError):
        pass
    raise RuntimeError("RoboCasa assets are not prepared. Run: "
                       f"kinex-sim prepare robocasa --task {shlex.quote(task)}")
