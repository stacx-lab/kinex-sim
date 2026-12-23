import pytest

from kinex_sim.catalog import resolve, tasks
from kinex_sim.catalog.robots import catalog_profiles
from kinex_sim.project import project_root


TASKS = list(tasks(name="libero").values())


def test_official_catalog_has_unique_ids_and_contiguous_suite_indices():
    sizes = {'libero_spatial': 10, 'libero_object': 10, 'libero_goal': 10,
             'libero_10': 10, 'libero_90': 90}
    assert len(TASKS) == sum(sizes.values())
    for suite, size in sizes.items():
        selected = [t for t in TASKS if t['suite'] == suite]
        assert [t['task_index'] for t in selected] == list(range(size))
        assert len({t['task_name'] for t in selected}) == size
    assert resolve('libero')[2]['id'] == 'libero/libero-spatial-01'


@pytest.mark.parametrize("variant,base,count", [
    ("tabletop", [-.66, 0, .912], 20), ("kitchen", [-.66, 0, .912], 50),
    ("living-room", [-.51, 0, .42], 32), ("study", [-.75, 0, .912], 18),
    ("floor", [-.6, 0, 0], 10),
])
def test_task_rigs_use_their_calibrated_mounts(variant, base, count):
    identifier = f"libero/libero-panda-{variant}"
    assert sum(t["robot"] == identifier for t in TASKS) == count
    profiles = catalog_profiles(project_root(), identifier)
    arm = profiles["arm"]["frames"]["base"]
    assert arm["translation_m"] == base and arm["parent"] == "world:base"
    assert profiles["camera_agentview"]["frames"]["base"]["parent"] == "world:base"
