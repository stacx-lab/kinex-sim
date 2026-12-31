"""Resolve RoboLab's LFS assets and cache the remaining NVIDIA dependencies."""
from functools import cache
import json
from pathlib import Path
import re

from kinex_sim.assets import AssetStore, link_asset
from kinex_sim.assets.cache import sha256

ROBOT = "robots/franka_robotiq_2f_85_flattened.usd"
RUBBER_URL = "https://omniverse-content-production.s3.us-west-2.amazonaws.com/Materials/2023_1/Base/Plastics/"
RUBBER = {
    "Rubber_Textured.mdl": "c9bcb7378897899c987f1629470929bf2e857196d3342c773f45c689f6e935d7",
    "Rubber_Textured/Rubber_Textured_BaseColor.png": "25e715d7c65ba33a1c920d0e5c8ba119f3737c0dec183bc1cbec67b25fa19054",
    "Rubber_Textured/Rubber_Textured_Normal.png": "c9897ec963a360ff3c62b15013c88a8f7aa7534bbfea92251bf80e2a0933ff6a",
    "Rubber_Textured/Rubber_Textured_ORM.png": "e6368c9d99e2759151dc6205f107e6a87516884ab084ed3264efe4f63536b199",
}
KLT_URL = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Props/KLT_Bin/"
CRATES = {"bananas_5_in_crate.usda", "bottles_crate.usda"}
LABEL = "7ed4642ab31d970e22c7edf62508347c6fbb14bfdf47487696a6a9a681359f22"
KLT = {
    "small_KLT_visual_collision.usd": "2e6172432c1b5ee2b7ea047229e070ccf1d49b69d01b4796c0445531af392bb9",
    "small_KLT_visual.usd": "2810154bdae1532dea35603024a0fefd94eaf3909cecc5edbe09b6cb510e3a2b",
    "Materials/Textures/FOF_Map_Labels_D.png": LABEL,
    "Materials/Textures/FOF_Mesh_Labels_D.png": LABEL,
    "Materials/Textures/FOF_Map_Magenta_Box_D.png": "191e3e8f6b583dc35232f5079d18b421f97dd09d79b374b03b1b1745dd9d8477",
}


@cache
def _tasks(runtime):
    folder = runtime / "robolab/tasks"
    metadata = json.loads((folder / "_metadata/task_metadata.json").read_text())
    return {row["task_name"]: (folder / row["filename"], row["scene"]) for row in metadata}


@cache
def backgrounds(runtime):
    folder = runtime / "assets/backgrounds"
    catalog = json.loads((folder / "backgrounds.json").read_text())
    return tuple(folder / item["path"] for group in catalog["folders"].values()
                 for item in group["backgrounds"])


def task_file(runtime, task):
    # Explicit paths avoid importing all 120 scenes to look up a single class.
    return str(_tasks(runtime)[task][0])


def _check(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing RoboLab asset: {path}")
    with path.open("rb") as stream:
        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"Unresolved Git LFS pointer: {path}. Install Git LFS and fetch the pinned assets.")


def _dependencies(runtime, task):
    yield runtime / "assets/Plastics", RUBBER_URL, RUBBER
    if _tasks(runtime)[task][1] in CRATES:
        yield runtime / "assets/KLT_Bin", KLT_URL, KLT


def check_task(runtime, task):
    assets = runtime / "assets"
    script, filename = _tasks(runtime)[task]
    scene = assets / "scenes" / filename
    for path in (script, scene, assets / "fixtures/franka_table.usd", assets / ROBOT,
                 assets / "GreyBin/Plastic_B.mdl", assets / "GreyBin/Textures/T_Plastic_Normal_1k.png",
                 assets / "GreyBin/Textures/T_Plastic_ORM_1k.png",
                 *backgrounds(runtime)):
        _check(path)
    for relative in set(re.findall(r"prepend payload = @([^@\n]+\.usd[ac]?)@", scene.read_text())):
        _check(scene.parent / relative)
    for directory, _, files in _dependencies(runtime, task):
        for relative, digest in files.items():
            path = directory / relative
            if sha256(path) != digest:
                raise ValueError(f"RoboLab asset checksum mismatch: {path}")


@cache
def _download(base, relative, digest):
    # The preparer visits every task in one process. Fetch each shared file once.
    name = Path(relative).name
    data = AssetStore().ensure("robolab", name, base + relative, whole=True,
                               checksum=digest, contains=(name,))
    return data / name


def prepare(runtime, task):
    for directory, base, files in _dependencies(runtime, task):
        for relative, digest in files.items():
            link_asset(_download(base, relative, digest), directory / relative)
    # The grey bin's MDL looks for ./Textures relative to the shader.
    assets = runtime / "assets"
    link_asset(assets / "fixtures/materials/Plastic_B.mdl", assets / "GreyBin/Plastic_B.mdl")
    link_asset(assets / "fixtures/textures", assets / "GreyBin/Textures")
    check_task(runtime, task)


@cache
def local_material_layers():
    """Keep the patched layers alive for Kit. Never write into the shared USD depot."""
    from pxr import Sdf, UsdUtils
    from robolab.constants import ASSET_DIR

    assets = Path(ASSET_DIR)

    def local(url):
        if not url.startswith(("http://", "https://")):
            return url
        if url == RUBBER_URL + "Rubber_Textured.mdl":
            return str(assets / "Plastics/Rubber_Textured.mdl")
        if "/Assets/DigitalTwin/Materials/Base/Plastics/" in url:
            return str(assets / "GreyBin" / url.split("/Plastics/")[-1])
        if url.endswith(".mdl") and "/Materials/" in url:
            return str(assets / "materials" / url.split("/Materials/")[-1])
        return url

    # These binary USDs still name remote materials, even in scenes with local overrides.
    layers = []
    for path in (assets / ROBOT, assets / "fixtures/grey_bin.usd", *(assets / "fixtures").glob("table_*.usd")):
        layer = Sdf.Layer.FindOrOpen(str(path))
        UsdUtils.ModifyAssetPaths(layer, local)
        layers.append(layer)
    return layers
