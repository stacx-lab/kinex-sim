"""Real git fixture: ordered patches apply only to the generated copy."""
import json
import shutil
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from kinex_sim.catalog import preparation_tasks
from kinex_sim.provisioning import setup, source as prepare


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def test_patches_do_not_change_upstream(tmp_path):
    source = tmp_path / "third_party/fake"
    source.mkdir(parents=True)
    git(source, "init", "-q")
    (source / "value.txt").write_text("before\n")
    git(source, "add", "value.txt")
    git(source, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "fixture")
    revision = git(source, "rev-parse", "HEAD")
    adapter = tmp_path / "simulators/fake"
    adapter.mkdir(parents=True)
    (adapter / "simulator.toml").write_text(
        f'name="fake"\nsource="third_party/fake"\npatches="patches/fake"\nsource_revision="{revision}"\n')
    (tmp_path / "src/kinex_sim").mkdir(parents=True)
    (tmp_path / "pixi.toml").write_text("")
    patches = tmp_path / "patches/fake"
    patches.mkdir(parents=True)
    (patches / "series").write_text("# ordered\nfix.patch\nsecond.patch\n")
    (patches / "fix.patch").write_text(
        "diff --git a/value.txt b/value.txt\n--- a/value.txt\n+++ b/value.txt\n"
        "@@ -1 +1 @@\n-before\n+after\n")
    (patches / "second.patch").write_text(
        "diff --git a/value.txt b/value.txt\n--- a/value.txt\n+++ b/value.txt\n"
        "@@ -1 +1 @@\n-after\n+final\n")
    destination, _ = prepare.materialize(tmp_path, "fake")
    assert (destination / "value.txt").read_text() == "final\n"
    assert (source / "value.txt").read_text() == "before\n"
    assert git(source, "status", "--porcelain") == ""
    assert json.loads((destination / ".prepared.json").read_text())["revision"] == revision
    assert prepare.materialize(tmp_path, "fake")[0] == destination
    (patches / "series").write_text("second.patch\nfix.patch\n")
    with pytest.raises(ValueError, match="stale"):
        prepare.materialize(tmp_path, "fake")
    (patches / "series").write_text("fix.patch\nsecond.patch\n")
    (patches / "fix.patch").write_text("changed patch\n")
    with pytest.raises(ValueError, match="stale"):
        prepare.materialize(tmp_path, "fake")
    shutil.rmtree(destination)
    with pytest.raises(subprocess.CalledProcessError):
        prepare.materialize(tmp_path, "fake")
    assert not destination.exists()  # Interrupted/failed export cannot poison a retry.
    (patches / "series").write_text("")
    recovered, _ = prepare.materialize(tmp_path, "fake")
    assert (recovered / "value.txt").read_text() == "before\n"


@pytest.fixture
def project(tmp_path):
    (tmp_path / "src/kinex_sim").mkdir(parents=True)
    (tmp_path / "pixi.toml").touch()
    adapter = tmp_path / "simulators/fake"
    adapter.mkdir(parents=True)
    (adapter / "simulator.toml").write_text(
        'name="fake"\nsource="third_party/fake"\npython_path="simulators/fake"\n'
        'default_task="first_native"\ntask_catalog="tasks.toml"\n'
        'asset_preparer="fake_assets:prepare"\nenvironment="fake"\n')
    (adapter / "tasks.toml").write_text(
        '[[tasks]]\nid="fake/first-task"\nnative_task="first_native"\n'
        '[[tasks]]\nid="fake/second-task"\nnative_task="second_native"\n')
    return tmp_path


def test_batch_checks_read_one_fresh_catalog_in_request_order(project, monkeypatch):
    from kinex_sim.catalog import resolve_many

    original = Path.read_text
    reads = []

    def read(path, *args, **kwargs):
        reads.append(path.name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    _, _, entries = resolve_many("fake", ["second_native", "fake/first-task", "second-task"], project)
    assert [entry["native_task"] for entry in entries] == ["second_native", "first_native", "second_native"]
    assert reads.count("tasks.toml") == 1
    entries[0]["id"] = "changed"
    assert preparation_tasks("fake", project)[2][1]["id"] == "fake/second-task"
    with pytest.raises(ValueError, match="Unknown task 'missing'"):
        resolve_many("fake", ["first_native", "missing"], project)


def test_bare_native_names_are_ambiguous_across_simulators(project):
    from kinex_sim.catalog import resolve
    other = project / "simulators/other"
    other.mkdir()
    (other / "simulator.toml").write_text('name="other"\ntask_catalog="tasks.toml"\n')
    (other / "tasks.toml").write_text('[[tasks]]\nid="other/task"\nnative_task="first_native"\n')
    with pytest.raises(ValueError, match="Ambiguous task"):
        resolve("first_native", project)
    assert resolve("fake/first_native", project)[2]["id"] == "fake/first-task"


def test_a_slug_and_a_native_name_can_resolve_to_the_same_first_entry(project):
    from kinex_sim.catalog import resolve_many

    catalog = project / "simulators/fake/tasks.toml"
    catalog.write_text(catalog.read_text().replace("first_native", "second-task"))
    _, _, entries = resolve_many("fake", ["second-task", "fake/second-task", "second_native"], project)
    assert [task["id"] for task in entries] == ["fake/first-task", "fake/first-task", "fake/second-task"]


@pytest.mark.parametrize("task,expected", [(None, ["first_native", "second_native"]),
                                        ("second_native", ["second_native"])])
def test_source_prepares_catalog_or_explicit_task_once(project, monkeypatch, task, expected):
    _, config, entries = preparation_tasks("fake", project, task)
    assert [entry["native_task"] for entry in entries] == expected
    calls, installs = [], []
    monkeypatch.setattr(prepare, "materialize", lambda *args: (project / ".runtime/fake", config))
    monkeypatch.setattr(prepare.subprocess, "run", lambda command, **kw: installs.append(command))
    plugin = SimpleNamespace(prepare=lambda runtime, task: calls.append(task))
    monkeypatch.setattr(prepare.importlib, "import_module", lambda name: plugin)
    argv = ["source", "fake", "--project", str(project)]
    if task is not None:
        argv += ["--task", task]
    monkeypatch.setattr(sys, "argv", argv)
    # Source activation is a child-process concern; keep the test environment isolated.
    monkeypatch.setattr(prepare, "local_environment", lambda root: {})
    prepare.main()
    assert calls == expected
    assert len(installs) == 1


def test_shared_packs_mount_once_per_batch_and_retry_checks_every_task(project, monkeypatch):
    from robotwin_adapter import assets

    runtime, packs = project / ".runtime/fake", project / "packs"
    (runtime / "envs").mkdir(parents=True)
    (runtime / "envs/first_native.py").touch()
    (packs / "objects").mkdir(parents=True)
    (packs / "embodiments/aloha-agilex").mkdir(parents=True)
    (packs / "embodiments/aloha-agilex/config.yml").touch()
    calls = []

    def package(store, name):
        calls.append(name)
        return packs

    # RoboTwin uses the resolved catalog entries even when a batch contains only Clean tasks.
    manifest = project / "simulators/fake/simulator.toml"
    manifest.write_text(manifest.read_text() + 'task_selector="catalog"\n')
    catalog = manifest.with_name("tasks.toml")
    catalog.write_text(catalog.read_text().replace("[[tasks]]", '[[tasks]]\ntask_config="demo_clean"'))
    _, config, entries = preparation_tasks("fake", project)
    monkeypatch.setattr(assets, "package", package)
    monkeypatch.setattr(prepare, "materialize", lambda *args: (runtime, config))
    monkeypatch.setattr(prepare, "local_environment", lambda root: {})
    monkeypatch.setitem(sys.modules, "fake_assets", assets)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["source", "fake", "--project", str(project), "--assets-only"])
    with pytest.raises(RuntimeError, match="fake/second-task"):
        prepare.main()
    assert calls == list(assets.ARCHIVES)
    assets.check_task(runtime, entries[0])
    (runtime / "envs/second_native.py").touch()
    prepare.main()
    assert calls == list(assets.ARCHIVES) * 2
    assets.check_task(runtime, entries[1])
    (packs / "embodiments/aloha-agilex/config.yml").unlink()
    with pytest.raises(RuntimeError, match="fake/first-task"):
        prepare.main()


@pytest.mark.parametrize("selection,task,expected", [("fake", None, None),
                                                   ("fake", "second-task", "second_native"),
                                                   ("fake/second-task", None, "second_native")])
def test_prepare_builds_once_and_checks_every_selected_task(project, monkeypatch, selection, task, expected):
    calls, checks = [], []
    monkeypatch.setattr("kinex_sim.provisioning.source.sync_source", lambda *args: None)
    monkeypatch.setattr(setup, "activated", lambda *args: (sys.executable, {}))
    monkeypatch.setattr(setup, "build_identity", lambda *args: {"test": True})
    monkeypatch.setattr(setup.subprocess, "check_output", lambda *args, **kw: '{}')

    def run(command, **kwargs):
        calls.append(command)
        if "kinex_sim.provisioning.workspace" in command:
            (project / ".workspaces/fake").mkdir(parents=True)

    def doctor(selection, **kwargs):
        checks.append(kwargs)
        return {"ready": True}

    monkeypatch.setattr(setup.subprocess, "run", run)
    monkeypatch.setattr(setup, "doctor", doctor)
    assert setup.prepare(selection, project=project, task=task)["ready"]
    source, = [command for command in calls if "kinex_sim.provisioning.source" in command]
    assert (source[source.index("--task") + 1] if "--task" in source else None) == expected
    assert len([command for command in calls if "kinex_sim.provisioning.workspace" in command]) == 1
    assert checks[0]["all_tasks"] == (expected is None)


def test_source_sync_without_parent_git_and_dirty_source_preservation(tmp_path):
    origin = tmp_path / 'origin'
    origin.mkdir()
    git(origin, 'init', '-q')
    (origin / 'value').write_text('original')
    git(origin, 'add', 'value')
    git(origin, '-c', 'user.name=Test', '-c', 'user.email=test@example.com', 'commit', '-qm', 'initial')
    revision = git(origin, 'rev-parse', 'HEAD')
    root = tmp_path / 'project'
    root.mkdir()
    config = {'source': 'third_party/fake', 'source_url': str(origin), 'source_revision': revision}
    source = prepare.sync_source(root, config)
    assert git(source, 'rev-parse', 'HEAD') == revision
    assert prepare.sync_source(root, config) == source
    (source / 'value').write_text('local edit')
    with pytest.raises(ValueError, match='local changes'):
        prepare.sync_source(root, config)
    assert (source / 'value').read_text() == 'local edit'


def test_nested_sources_are_pinned_exported_and_patched_together(tmp_path):
    def repository(path, text):
        path.mkdir(parents=True)
        git(path, "init", "-q")
        (path / "value.txt").write_text(text)
        git(path, "add", "value.txt")
        git(path, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "fixture")
        return git(path, "rev-parse", "HEAD")
    revision = repository(tmp_path / "third_party/main", "main\n")
    fork = repository(tmp_path / "third_party/fork", "fork\n")
    adapter = tmp_path / "simulators/fake"
    adapter.mkdir(parents=True)
    (adapter / "simulator.toml").write_text(
        f'name="fake"\nsource="third_party/main"\npatches="patches/fake"\nsource_revision="{revision}"\n'
        f'[[nested_sources]]\npath="vendor/fork"\nsource="third_party/fork"\nsource_url="unused"\n'
        f'source_revision="{fork}"\n')
    (tmp_path / "src/kinex_sim").mkdir(parents=True)
    (tmp_path / "pixi.toml").write_text("")
    patches = tmp_path / "patches/fake"
    patches.mkdir(parents=True)
    (patches / "series").write_text("nested.patch\n")
    # Patches apply to the assembled tree, so they may edit nested sources.
    (patches / "nested.patch").write_text(
        "diff --git a/vendor/fork/value.txt b/vendor/fork/value.txt\n--- a/vendor/fork/value.txt\n"
        "+++ b/vendor/fork/value.txt\n@@ -1 +1 @@\n-fork\n+patched\n")
    destination, config = prepare.materialize(tmp_path, "fake")
    assert (destination / "value.txt").read_text() == "main\n"
    assert (destination / "vendor/fork/value.txt").read_text() == "patched\n"
    assert json.loads((destination / ".prepared.json").read_text())["nested"] == [
        {"path": "vendor/fork", "revision": fork}]
    assert prepare.fingerprint(tmp_path, config, revision)["nested"][0]["revision"] == fork
    (tmp_path / "third_party/fork/value.txt").write_text("dirty\n")
    shutil.rmtree(destination)
    with pytest.raises(ValueError, match="tracked changes"):
        prepare.materialize(tmp_path, "fake")


LOCK = """version: 7
platforms:
- name: linux-64
  virtual-packages: [__glibc=2.28]
- name: p1
  subdir: linux-64
  virtual-packages: [__glibc=2.31]
environments:
  handson:
    packages:
      p1:
      - conda: https://prefix.dev/conda-forge/linux-64/bzip2-1.0.8-hda65f42_10.conda
packages: []
"""


def test_an_action_definition_is_a_build_input(tmp_path):
    for name in ("pyproject.toml", "pixi.toml", "pixi.lock", "simulators/toy/simulator.toml", "ros2/action/Json.action"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("{}")
    config = {"name": "toy", "ros_package": "toy", "python_path": "simulators/toy"}
    built = setup.build_identity(tmp_path, config)
    (tmp_path / "ros2/action/Json.action").write_text("string request")
    assert setup.build_identity(tmp_path, config) != built


def test_a_lock_whose_platforms_are_only_renamed_keeps_the_build_identity(tmp_path):
    from kinex_sim.provisioning.setup import lock_identity
    path = tmp_path / "pixi.lock"
    path.write_text(LOCK)
    identity = lock_identity(path)
    path.write_text(LOCK.replace("p1", "linux-64-glibc-2-31"))  # what host pixi 0.83 writes
    assert lock_identity(path) == identity
    path.write_text(LOCK.replace("1.0.8-hda65f42_10", "1.0.9-h0"))  # a package that changed
    assert lock_identity(path) != identity
    path.write_text(LOCK.replace("__glibc=2.31", "__glibc=2.35"))  # a platform that changed
    assert lock_identity(path) != identity


@pytest.mark.parametrize("stage", ["--runtime-only", "--assets-only"])
def test_separate_install_and_asset_stages(project, monkeypatch, stage):
    commands = []
    monkeypatch.setattr("kinex_sim.provisioning.source.sync_source", lambda *args: commands.append(["sync"]))
    monkeypatch.setattr(setup, "activated", lambda *args: (sys.executable, {}))
    monkeypatch.setattr(setup, "build_identity", lambda *args: {"test": True})
    monkeypatch.setattr(setup, "doctor", lambda *args, **kwargs: {"ready": True})

    def run(command, **kwargs):
        commands.append(command)
        if "kinex_sim.provisioning.workspace" in command:
            (project / ".workspaces/fake").mkdir(parents=True)

    monkeypatch.setattr(setup.subprocess, "run", run)
    runtime = stage == "--runtime-only"
    result = setup.prepare("fake", project=project, runtime_only=runtime, assets_only=not runtime)
    assert result["ready"] is not runtime
    assert (["sync"] in commands) is runtime
    assert any("pixi" in c for c in commands) is runtime
    assert any("kinex_sim.provisioning.workspace" in c for c in commands) is runtime
    source, = [c for c in commands if "kinex_sim.provisioning.source" in c]
    assert stage in source
    installs, tasks = [], []
    config = preparation_tasks("fake", project)[1]
    monkeypatch.setattr(prepare, "materialize", lambda *args: (project / ".runtime/fake", config))
    monkeypatch.setattr(prepare.subprocess, "run", lambda *args, **kwargs: installs.append(args))
    plugin = SimpleNamespace(prepare=lambda path, task: tasks.append(task))
    monkeypatch.setattr(prepare.importlib, "import_module", lambda name: plugin)
    monkeypatch.setattr(prepare, "local_environment", lambda root: {})
    monkeypatch.setattr(sys, "argv", ["source", "fake", "--project", str(project), stage])
    prepare.main()
    assert bool(installs) is runtime
    assert tasks == ([] if runtime else ["first_native", "second_native"])


def test_runtime_checkout_omits_bundled_models_which_the_store_keeps_once(tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    (origin / "package/models").mkdir(parents=True)
    (origin / "package/init.py").write_text("code")
    (origin / "package/models/large.mesh").write_text("model")
    git(origin, "init", "-q")
    git(origin, "config", "uploadpack.allowFilter", "true")
    git(origin, "add", ".")
    git(origin, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "initial")
    revision = git(origin, "rev-parse", "HEAD")
    config = {"source": "third_party/fake", "source_url": origin.as_uri(), "source_revision": revision,
              "name": "fake", "bundled_assets": {"package/models": "assets"}}
    source = prepare.sync_source(tmp_path, config, runtime_only=True)
    assert not (source / "package/models").exists()
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    prepare._export_runtime(source, revision, runtime, config["bundled_assets"])
    model = git(origin, "rev-parse", "HEAD:package/models/large.mesh")
    assert f"?{model}" in git(source, "rev-list", "HEAD", "--objects", "--missing=print").splitlines()
    assert (runtime / "package/init.py").read_text() == "code"
    assert not (runtime / "package/models").exists()

    export, stored = prepare._export, tmp_path / f".runtime/assets/fake/assets-{revision}"

    def interrupted(*args):
        export(*args)
        raise KeyboardInterrupt
    monkeypatch.setattr(prepare, "_export", interrupted)
    with pytest.raises(KeyboardInterrupt):
        prepare.store_bundles(tmp_path, config, runtime)
    assert not stored.exists() and not (runtime / "package/models").exists()
    monkeypatch.setattr(prepare, "_export", export)
    prepare.store_bundles(tmp_path, config, runtime)
    assert (runtime / "package/models").resolve() == stored
    assert (stored / "large.mesh").read_text() == "model"
    monkeypatch.setattr(prepare, "_export", None)  # a regenerated tree, linked to another revision's, exports nothing
    (runtime / "package/models").unlink()
    (runtime / "package/models").symlink_to(tmp_path)
    prepare.store_bundles(tmp_path, config, runtime)
    assert (runtime / "package/models/large.mesh").read_text() == "model"


@pytest.mark.parametrize("output", ["echo truncated", "tar -cf - --files-from /dev/null"])
def test_export_reports_git_failure_regardless_of_archive_contents(tmp_path, monkeypatch, output):
    import os

    script = tmp_path / "git"
    script.write_text(f"#!/bin/sh\n{output}\nexit 42\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    with pytest.raises(subprocess.CalledProcessError) as error:
        prepare._export(tmp_path, "HEAD", tmp_path)
    assert error.value.returncode == 42
