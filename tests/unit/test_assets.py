"""Cache integrity, concurrency, source-independent reuse, and ABC mounting."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import shutil
import tarfile
import threading
import urllib.request
import zipfile

import pytest

from kinex_sim.assets import AssetStore, asset_root, link_asset
from tests.asset_helpers import package, ensure


def test_asset_root_override(monkeypatch, tmp_path):
    monkeypatch.delenv("KINEX_SIM_ASSET_ROOT", raising=False)
    monkeypatch.setattr("kinex_sim.assets.cache.project_root", lambda: tmp_path)
    assert asset_root() == tmp_path / ".runtime/assets"
    monkeypatch.setenv("KINEX_SIM_ASSET_ROOT", str(tmp_path / "disk"))
    assert asset_root() == tmp_path / "disk"


def test_checksum_failure_never_publishes_and_can_retry(tmp_path):
    pkg = package(tmp_path)
    store = AssetStore(tmp_path / "cache")
    with pytest.raises(ValueError, match="SHA-256"):
        ensure(store, {**pkg, "sha256": "0" * 64})
    assert not list(store.root.rglob("complete.json"))
    assert (ensure(store, pkg) / "robot/mesh.obj").read_bytes() == b"mesh bytes"


def test_concurrent_requests_download_once(tmp_path, monkeypatch):
    pkg = package(tmp_path)
    store = AssetStore(tmp_path / "cache")
    original = urllib.request.urlopen
    calls = []

    def download(*args, **kwargs):
        calls.append(args[0].full_url)
        return original(*args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", download)
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda _: ensure(store, pkg), range(4)))
    assert len(calls) == 1 and len(set(paths)) == 1


def test_incomplete_cache_is_repaired(tmp_path):
    pkg = package(tmp_path)
    store = AssetStore(tmp_path / "cache")
    data = ensure(store, pkg)
    (data / "robot/mesh.obj").unlink()
    assert (ensure(store, pkg) / "robot/mesh.obj").read_bytes() == b"mesh bytes"


def test_versions_coexist(tmp_path):
    store = AssetStore(tmp_path / "cache")
    first = ensure(store, package(tmp_path))
    second = ensure(store, package(tmp_path, contents=b"new mesh"))
    assert first != second
    assert (first / "robot/mesh.obj").read_bytes() == b"mesh bytes"
    assert (second / "robot/mesh.obj").read_bytes() == b"new mesh"


def test_links_replace_links_but_never_local_contents(tmp_path):
    store = AssetStore(tmp_path / "cache")
    source = ensure(store, package(tmp_path)) / "robot"
    linked = tmp_path / "runtime/assets/robot"
    link_asset(source, linked)
    link_asset(source, linked)
    assert linked.is_symlink() and linked.resolve() == source
    local = tmp_path / "runtime/assets/local"
    shutil.copytree(source, local)
    with pytest.raises(ValueError, match="occupied"):
        link_asset(source, local)
    assert not local.is_symlink()


def test_unpinned_zip_records_observed_hash(tmp_path):
    archive = tmp_path / "objects.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("objects/mesh.obj", b"mesh")
    store = AssetStore(tmp_path / "cache")
    data = store.ensure("abc", "external_objects", archive.as_uri())
    marker = json.loads((data.parent / "complete.json").read_text())
    assert not marker["verified"]
    assert marker["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert (data / "objects/mesh.obj").read_bytes() == b"mesh"


class Mirror(BaseHTTPRequestHandler):
    """Serves its server's content, dropping the connection after `cut` bytes, with or without byte ranges."""
    def do_GET(self):
        mirror, start = self.server, 0
        mirror.ranges.append(self.headers["Range"])
        if mirror.resumable and self.headers["Range"]:
            start = int(self.headers["Range"].removeprefix("bytes=").removesuffix("-"))
        if start and start >= len(mirror.content):
            return self.send_error(416)
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(mirror.content) - start))
        self.end_headers()
        self.wfile.write(mirror.content[start:mirror.cut])

    def log_message(self, *args):
        pass


@pytest.fixture
def mirror():
    """A local file server of a zip archive; url names it."""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("objects/mesh.obj", bytes(range(256)) * 40)
    with ThreadingHTTPServer(("127.0.0.1", 0), Mirror) as server:
        server.content, server.cut, server.resumable, server.ranges = archive.getvalue(), None, True, []
        server.url = f"http://127.0.0.1:{server.server_port}/objects.zip"
        threading.Thread(target=server.serve_forever, args=(.01,), daemon=True).start()
        yield server
        server.shutdown()


@pytest.mark.parametrize("resumable", [True, False])
def test_a_cut_off_download_is_resumed_and_never_published(tmp_path, mirror, resumable):
    store = AssetStore(tmp_path / "cache")
    mirror.cut, mirror.resumable = 5000, resumable
    with pytest.raises(ValueError, match="5000 of"):
        store.ensure("robocasa", "objects", mirror.url)
    assert not list(store.root.rglob("complete.json"))
    mirror.cut = None
    data = store.ensure("robocasa", "objects", mirror.url)
    assert (data / "objects/mesh.obj").read_bytes() == bytes(range(256)) * 40
    assert mirror.ranges == [None, "bytes=5000-"]
    assert not list(store.root.rglob("*.download"))


def test_a_complete_download_is_unpacked_without_another(tmp_path, mirror, monkeypatch):
    """Preparation can be interrupted while it unpacks."""
    store = AssetStore(tmp_path / "cache")
    with monkeypatch.context() as patch:
        patch.setattr(zipfile.ZipFile, "extractall", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            store.ensure("robocasa", "objects", mirror.url)
    assert (store.ensure("robocasa", "objects", mirror.url) / "objects/mesh.obj").is_file()
    assert mirror.ranges == [None, f"bytes={len(mirror.content)}-"]


def test_a_download_that_is_no_archive_is_refused_and_not_resumed(tmp_path, mirror):
    store, content = AssetStore(tmp_path / "cache"), mirror.content
    mirror.content = b"<html>sign in</html>"
    with pytest.raises(ValueError, match="neither a zip nor a tar"):
        store.ensure("robocasa", "objects", mirror.url)
    mirror.content = content
    assert (store.ensure("robocasa", "objects", mirror.url) / "objects/mesh.obj").is_file()


def test_published_packages_are_readable_by_other_users(tmp_path):
    store = AssetStore(tmp_path / "cache")
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "a.bin").write_bytes(b"abc")
    for data in (ensure(store, package(tmp_path)),
                 store.adopt("sim", "pack", "rev1", seed, verify=lambda _: None)):
        assert data.parent.stat().st_mode & 0o777 == 0o755


def test_a_whole_file_is_kept_as_it_is(tmp_path):
    source = tmp_path / "eval_dataset.h5"
    source.write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(600))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    data = AssetStore(tmp_path / "cache").ensure("bidex", "eval_dataset", source.as_uri(),
                                                 checksum=digest, contains=["eval_dataset.h5"], whole=True)
    assert [path.name for path in data.iterdir()] == ["eval_dataset.h5"]
    assert (data / "eval_dataset.h5").read_bytes() == source.read_bytes()


@pytest.mark.parametrize("archive_type", ["tar", "zip"])
def test_archive_cannot_escape_cache(tmp_path, archive_type):
    archive = tmp_path / "bad.archive"
    if archive_type == "tar":
        with tarfile.open(archive, "w") as bundle:
            info = tarfile.TarInfo("../../escape")
            info.size = 1
            bundle.addfile(info, io.BytesIO(b"x"))
    else:
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("../../escape", b"x")
    store = AssetStore(tmp_path / "cache")
    with pytest.raises((tarfile.FilterError, ValueError)):
        store.ensure("abc", "bad", archive.as_uri())
    assert not list(store.root.rglob("complete.json"))
    assert not list(store.root.rglob("escape"))


def test_adoption_moves_a_verified_seed_without_copying(tmp_path):
    seed = tmp_path / "seed/pack"
    (seed / "nested").mkdir(parents=True)
    (seed / "nested/a.bin").write_bytes(b"abc")
    inode = (seed / "nested/a.bin").stat().st_ino
    store = AssetStore(tmp_path / "store")

    def reject(path):
        raise ValueError("checksum mismatch")
    with pytest.raises(ValueError, match="mismatch"):
        store.adopt("sim", "pack", "rev1", seed, verify=reject)
    assert (seed / "nested/a.bin").is_file() and store.cached("sim", "pack", "rev1") is None
    checked = []
    data = store.adopt("sim", "pack", "rev1", seed, verify=checked.append, subdirectory="pack")
    assert checked == [seed] and not seed.exists()
    assert (data / "pack/nested/a.bin").stat().st_ino == inode
    assert store.cached("sim", "pack", "rev1") == data
    # A complete package is reused; the seed is no longer needed.
    assert store.adopt("sim", "pack", "rev1", seed, verify=reject) == data
    with pytest.raises(ValueError, match="not a directory"):
        store.adopt("sim", "other", "rev1", seed, verify=checked.append)


def test_complete_store_hit_needs_no_writable_lock(tmp_path, monkeypatch):
    store = AssetStore(tmp_path / "cache")
    pkg = package(tmp_path)
    data = ensure(store, pkg)

    def refuse(*args, **kwargs):
        pytest.fail("complete cache hit attempted a write or download")

    monkeypatch.setattr("kinex_sim.assets.cache.file_lock", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    assert ensure(store, pkg) == data
