"""RoboCasa archives shared by RoboCasa and BiDex. Each adapter owns its mounts.

Upstream publishes stable Box URLs without checksums. A seed supplies the extracted
archives under robocasa/<root>/ and their per-file SHA256 receipts in robocasa/<name>.json.
"""
from concurrent.futures import ThreadPoolExecutor
import json

from .cache import seed_root, sha256, url_key

URL = "https://utexas.box.com/shared/static/{pack}.zip"
# name: (Box pack ID, archive root directory, its parent below robocasa/models/assets)
ARCHIVES = {
    "textures": ("4i85ileasdvstmlln5sbvzptz7keuoy1", "textures", "."),
    "generative_textures": ("ebaad09k82tmfmlq6ohdkmrh8izl9vn5", "generative_textures", "."),
    "fixtures_lightwheel": ("idbncsadpnaz1jfl4i6m8qejawk7p9pi", "fixtures", "."),
    "objaverse": ("03eionyo8fk3a9dsksq9jb8du5lqfw8h", "objaverse", "objects"),
    "aigen_objs": ("nwi1vrn5pgbo95kushkasa3nx1i012ff", "aigen_objs", "objects"),
    "objects_lightwheel": ("vckqvvkh1z8t69k8qcpcmee6k66stii4", "lightwheel", "objects"),
}


def url(name):
    return URL.format(pack=ARCHIVES[name][0])


def verify_receipt(files, root):
    """Require exactly the receipt's files below root, each with its recorded sha256."""
    expected = {entry["path"]: entry["sha256"] for entry in files}

    def verify(directory):
        found = {f"{root}/{path.relative_to(directory)}" for path in directory.rglob("*")
                 if path.is_file()}
        if found != set(expected):
            raise ValueError(f"{directory} does not contain exactly the receipt's {root} files")
        with ThreadPoolExecutor(8) as pool:
            digests = pool.map(lambda path: sha256(directory.parent / path), expected)
            for path, digest in zip(expected, digests):
                if digest != expected[path]:
                    raise ValueError(f"{directory.parent / path} differs from its receipt")
    return verify


def package(store, name):
    """The archive's data directory, adopting a seed or downloading as needed."""
    root, address = ARCHIVES[name][1], url(name)
    key = url_key(address)
    data = store.cached("robocasa", name, key)
    if data is not None:
        return data
    seed = seed_root()
    if seed is not None:
        receipt = seed / "robocasa" / f"{name}.json"
        if not receipt.is_file():
            raise ValueError(f"asset seed lacks {receipt}; seeded preparation never downloads")
        receipt = json.loads(receipt.read_text())
        if receipt["url"] != address:
            raise ValueError(f"seed receipt for {name} names another archive: {receipt['url']}")
        return store.adopt("robocasa", name, key, seed / "robocasa" / root, subdirectory=root,
                           url=address, verify=verify_receipt(receipt["files"], root))
    return store.ensure("robocasa", name, address)
