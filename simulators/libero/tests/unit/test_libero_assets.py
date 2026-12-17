"""LIBERO's bundled assets move into the shared cache, from a fresh or a regenerated tree."""
import shutil

from libero_adapter import assets

TASK = 'libero-spatial-01'


def generated(runtime):
    """The bundled assets and task files as `git archive` exports them."""
    (runtime / 'libero/libero/assets/scenes').mkdir(parents=True)
    (runtime / 'libero/libero/assets/scenes/floor.xml').write_text('floor')
    for path in assets.task_files(runtime, TASK):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name)


def test_preparation_caches_bundled_assets_once_and_links_them(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, '_logging_config', lambda: tmp_path / 'macros_private.py')
    runtime = tmp_path / '.runtime/libero'
    linked, cache = runtime / 'libero/libero/assets', tmp_path / '.runtime/assets/libero/assets'
    generated(runtime)
    assets.prepare(runtime, TASK)
    assets.prepare(runtime, TASK)  # every task's preparation repeats it
    assert linked.is_symlink() and linked.resolve() == cache
    assert (cache / 'scenes/floor.xml').read_text() == 'floor'
    shutil.rmtree(runtime)  # a new pin regenerates the source
    generated(runtime)
    (cache / 'scenes/floor.xml').write_text('cached')
    assets.prepare(runtime, TASK)
    assert linked.is_symlink() and (linked / 'scenes/floor.xml').read_text() == 'cached'


def test_libero_links_operator_store(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, '_logging_config', lambda: tmp_path / 'macros_private.py')
    monkeypatch.setenv('KINEX_SIM_ASSET_ROOT', str(tmp_path / 'mounted'))
    runtime = tmp_path / '.runtime/libero'
    generated(runtime)
    cache = tmp_path / 'mounted/libero/assets'
    cache.mkdir(parents=True)
    (cache / 'sentinel').touch()
    assets.prepare(runtime, TASK)
    assert (runtime / 'libero/libero/assets').resolve() == cache
    assert list(cache.iterdir()) == [cache / 'sentinel']
