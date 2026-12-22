"""LIBERO's bundled assets move into the shared cache, from a fresh or a regenerated tree."""
import errno
import os
import shutil

import pytest

from libero_adapter import assets

TASK = 'libero-spatial-01'
STORED = 'libero/assets-abc123'


def generated(runtime):
    """The bundled assets and task files as `git archive` exports them."""
    (runtime / 'libero/libero/assets/scenes').mkdir(parents=True)
    (runtime / 'libero/libero/assets/scenes/floor.xml').write_text('floor')
    for path in assets.task_files(runtime, TASK):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name)
    (runtime / '.prepared.json').write_text('{"revision": "abc123"}')


def test_preparation_caches_bundled_assets_once_and_links_them(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, '_logging_config', lambda: tmp_path / 'macros_private.py')
    runtime = tmp_path / '.runtime/libero'
    linked, cache = runtime / 'libero/libero/assets', tmp_path / '.runtime/assets' / STORED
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


def test_an_interrupted_copy_leaves_the_source_and_no_partial_store(tmp_path, monkeypatch):
    """As with a store on another disk."""
    monkeypatch.setattr(assets, '_logging_config', lambda: tmp_path / 'macros_private.py')
    runtime = tmp_path / '.runtime/libero'
    generated(runtime)
    source = runtime / 'libero/libero/assets'
    (source / 'scenes/wall.xml').write_text('wall')
    copyfile, copied = shutil.copyfile, []

    def interrupted(*args, **kwargs):
        if copied:
            raise KeyboardInterrupt
        copied.append(copyfile(*args, **kwargs))

    def other_disk(*args):
        raise OSError(errno.EXDEV, 'another disk')
    with monkeypatch.context() as patch:
        patch.setattr(os, 'rename', other_disk)
        patch.setattr(shutil, 'copyfile', interrupted)
        with pytest.raises(KeyboardInterrupt):
            assets.prepare(runtime, TASK)
    assets.prepare(runtime, TASK)
    assert sorted(path.name for path in (source / 'scenes').iterdir()) == ['floor.xml', 'wall.xml']


def test_libero_links_operator_store(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, '_logging_config', lambda: tmp_path / 'macros_private.py')
    monkeypatch.setenv('KINEX_SIM_ASSET_ROOT', str(tmp_path / 'mounted'))
    runtime = tmp_path / '.runtime/libero'
    generated(runtime)
    cache = tmp_path / 'mounted' / STORED
    cache.mkdir(parents=True)
    (cache / 'sentinel').touch()
    assets.prepare(runtime, TASK)
    assert (runtime / 'libero/libero/assets').resolve() == cache
    assert list(cache.iterdir()) == [cache / 'sentinel']
