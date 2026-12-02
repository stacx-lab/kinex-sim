import io
import zipfile

import pytest

from kinex_sim.assets import AssetStore
from kinex_sim.catalog import resolve, selected_task, simulator, tasks
from kinex_sim_robotwin import assets


def test_catalog_pairs_every_evaluation_task_with_the_aloha_rig_clean_and_hard():
    entries = list(tasks(name="robotwin").values())
    clean, hard = entries[:50], entries[50:]
    assert len(hard) == 50 and len({t["native_task"] for t in clean}) == 50
    for task, randomized in zip(clean, hard):
        assert task["id"] == "robotwin/" + task["native_task"].replace("_", "-") + "-aloha-agilex"
        assert randomized == dict(task, id=task["id"] + "-hard", task_config="demo_randomized")
        assert (task["robot"], task["embodiment"], task["task_config"]) == (
            "robotwin/robotwin-aloha-agilex", "aloha-agilex", "demo_clean")
        assert resolve(task["id"])[2] == task and resolve(randomized["id"])[2] == randomized
        # Native names keep selecting Clean.
        assert resolve("robotwin", task=task["native_task"])[2] == task
    assert resolve("robotwin")[2]["id"] == "robotwin/handover-block-aloha-agilex"


def test_launches_and_checks_name_the_catalog_task_where_native_tasks_repeat():
    from kinex_sim.runs.api import launch_arguments
    _, _, config = simulator("robotwin")
    hard = resolve("robotwin/handover-block-aloha-agilex-hard")[2]
    assert selected_task(config, hard) == "handover-block-aloha-agilex-hard"
    assert "task:=handover-block-aloha-agilex-hard" in launch_arguments(config, hard, {"execution_mode": "stepped"})
    assert resolve("robotwin", task=selected_task(config, hard))[2] == hard


def test_hard_tasks_need_the_background_textures(tmp_path):
    runtime = tmp_path / "robotwin"
    for path in ("assets/embodiments/aloha-agilex", "assets/objects", "envs"):
        (runtime / path).mkdir(parents=True)
    (runtime / "assets/embodiments/aloha-agilex/config.yml").write_text("{}")
    (runtime / "envs/handover_block.py").write_text("")
    (runtime / ".asset_tasks.json").write_text('{"handover_block": ["assets/embodiments", "assets/objects"]}')
    assert assets.packs("handover-block-aloha-agilex")[1] == assets.ARCHIVES
    assets.check_task(runtime, "handover-block-aloha-agilex")
    assets.check_task(runtime, "handover_block")
    with pytest.raises(RuntimeError, match="--task handover-block-aloha-agilex-hard"):
        assets.check_task(runtime, "handover-block-aloha-agilex-hard")
    (runtime / "assets/background_texture").mkdir()
    (runtime / ".asset_tasks.json").write_text(
        '{"handover_block": ["assets/background_texture", "assets/embodiments", "assets/objects"]}')
    assert assets.packs("handover-block-aloha-agilex-hard") == (
        "handover_block", {**assets.ARCHIVES, **assets.BACKGROUND})
    assets.check_task(runtime, "handover-block-aloha-agilex-hard")


def test_seed_adoption_verifies_archive_and_every_extracted_file(tmp_path):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as bundle:
        bundle.writestr("pack/a.txt", "alpha")
        bundle.writestr("pack/sub/b.bin", b"\x00\x01")
        bundle.writestr("__MACOSX/pack/._a.txt", "metadata")
    archive = tmp_path / "pack.zip"
    archive.write_bytes(payload.getvalue())
    seed = tmp_path / "pack-extracted"
    (seed / "sub").mkdir(parents=True)
    (seed / "a.txt").write_text("alpha")
    (seed / "sub/b.bin").write_bytes(b"\x00\x02")
    digest = assets._sha256(archive)
    verify = assets.verify_seed(archive, "pack", archive.stat().st_size, digest)
    store = AssetStore(tmp_path / "store")
    with pytest.raises(ValueError, match="differs"):
        store.adopt("robotwin", "pack", digest, seed, verify=verify, subdirectory="pack")
    (seed / "sub/b.bin").write_bytes(b"\x00\x01")
    (seed / "extra").write_text("not in the archive")
    with pytest.raises(ValueError, match="exactly"):
        store.adopt("robotwin", "pack", digest, seed, verify=verify, subdirectory="pack")
    (seed / "extra").unlink()
    data = store.adopt("robotwin", "pack", digest, seed, verify=verify, subdirectory="pack")
    assert (data / "pack/sub/b.bin").read_bytes() == b"\x00\x01" and not seed.exists()
    with pytest.raises(ValueError, match="pinned"):
        assets.verify_seed(archive, "pack", 1, digest)(data / "pack")


def test_every_task_has_the_seeds_upstream_evaluates():
    """simulators/robotwin/seeds.json, from tools/robotwin_seeds.py: per task, the seeds upstream's evaluation runs
    for eval seed 0, in order, from its first candidate 100000; a launch's seed k is the k-th."""
    import json
    from kinex_sim.catalog import simulator
    from kinex_sim_robotwin.backend import SEEDS, native_seed
    table = json.loads(SEEDS.read_text())
    assert (table["eval_seed"], table["planner"]) == (0, "curobo v0.7.8")
    assert table["source_revision"] == simulator("robotwin")[2]["source_revision"]
    for task in {entry["native_task"] for entry in tasks(name="robotwin").values()}:
        entry = table["tasks"][task]
        seeds = entry["seeds"]
        assert len(seeds) >= 10 and seeds == sorted(set(seeds)) and seeds[0] >= 100000 and entry["next"] > seeds[-1]
        assert native_seed(task, 3) == seeds[3]
    with pytest.raises(ValueError, match="needs tools/robotwin_seeds.py --count"):
        native_seed("handover_block", len(table["tasks"]["handover_block"]["seeds"]))


def test_hard_reads_the_seeds_screened_under_its_own_configuration(tmp_path, monkeypatch):
    from kinex_sim_robotwin import backend
    assert backend.seed_table("demo_randomized").name == "seeds-demo_randomized.json"
    monkeypatch.setattr(backend, "seed_table",
                        lambda task_config="demo_clean", simulator="robotwin": tmp_path / f"{task_config}.json")
    with pytest.raises(ValueError, match="needs tools/robotwin_seeds.py --count 1 --task-config demo_randomized"):
        backend.native_seed("handover_block", 0, "demo_randomized")
    (tmp_path / "demo_randomized.json").write_text('{"tasks": {"handover_block": {"seeds": [100003]}}}')
    assert backend.native_seed("handover_block", 0, "demo_randomized") == 100003


def test_scene_context_names_the_objects_and_arm_a_goal_refers_to(tmp_path):
    import json
    from types import SimpleNamespace
    from kinex_sim_robotwin.backend import scene_context

    def model(name, identifier, raw, seen):
        folder = tmp_path / "description/objects_description" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"base{identifier}.json").write_text(json.dumps({"raw_description": raw, "seen": seen}))

    model("001_bottle", 3, "bottle", ["a bottle", "green bottle with white cap"])
    model("040_rack", 1, "rack", ["rack", "metal rack"])
    model("057_toycar", 2, "toycar", ["toy car", "small red toy car"])
    bottle = SimpleNamespace(qpose_tag=1, model_id=3)
    assert scene_context("adjust_bottle", bottle, tmp_path) == {
        "assigned_arm": "right", "target_side": "right",
        "bottle": {"name": "bottle", "description": "green bottle with white cap"}}
    pair = SimpleNamespace(selected_modelname_A="057_toycar", selected_model_id_A=2,
                           selected_modelname_B="040_rack", selected_model_id_B=1)
    assert scene_context("place_a2b_left", pair, tmp_path)["objects"] == {
        "A": {"name": "toycar", "description": "small red toy car"},
        "B": {"name": "rack", "description": "metal rack"}}
    assert scene_context("handover_block", SimpleNamespace(), tmp_path) == {}
