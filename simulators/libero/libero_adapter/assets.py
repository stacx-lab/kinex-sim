"""Pinned, bundled assets and noninteractive LIBERO configuration."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile

from kinex_sim.assets import asset_root, file_lock, link_asset
from kinex_sim.catalog import resolve
from kinex_sim.project import project_root
from kinex_sim.storage import write_json

PRIVATE_MACROS = '''# Managed by kinex-sim prepare libero. Keep logs in the managed run.
import robosuite.macros as macros
macros.FILE_LOGGING_LEVEL = None
'''


def _logging_config():
    spec = importlib.util.find_spec('robosuite')
    return Path(spec.origin).parent / 'macros_private.py'


def task_spec(task):
    return resolve('libero', task=task)[2]


def task_files(runtime, task):
    spec = task_spec(task)
    package = Path(runtime) / 'libero/libero'
    name, suite = spec['task_name'], spec['suite']
    return (package / 'bddl_files' / suite / f'{name}.bddl',
            package / 'init_files' / suite / f'{name}.pruned_init')


def prepare(runtime, task):
    runtime = Path(runtime)
    config = _logging_config()
    if not config.exists():
        config.write_text(PRIVATE_MACROS)
    elif config.read_text() != PRIVATE_MACROS:
        raise ValueError(f'Unexpected robosuite logging configuration: {config}')
    # The upstream bundles these assets. Keep one copy of each revision's in the store, which outlives regenerated
    # source and may be on another disk or shared by several checkouts.
    source = runtime / 'libero/libero/assets'
    revision = json.loads((runtime / '.prepared.json').read_text())['revision']
    destination = asset_root(runtime.parent.parent) / f'libero/assets-{revision}'
    if not destination.is_dir():
        with (file_lock(destination.with_name(f'.{destination.name}.lock')),
              tempfile.TemporaryDirectory(prefix=f'.{destination.name}-', dir=destination.parent) as temporary):
            if not destination.is_dir():
                shutil.copytree(source, Path(temporary) / 'assets').rename(destination)
    if not source.is_symlink():
        shutil.rmtree(source)
    link_asset(destination, source)
    files = task_files(runtime, task)
    marker = runtime / '.asset_tasks.json'
    receipts = json.loads(marker.read_text()) if marker.exists() else {}
    receipts[task] = {str(p.relative_to(runtime)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in files}
    write_json(marker, receipts)
    check_task(runtime, task)


def check_task(runtime, task):
    runtime = Path(runtime)
    try:
        receipt = json.loads((runtime / '.asset_tasks.json').read_text())[task]
        if _logging_config().read_text() != PRIVATE_MACROS:
            raise ValueError('unmanaged robosuite logging configuration')
        if not (runtime / 'libero/libero/assets').is_dir():
            raise ValueError('missing model assets')
        for path in task_files(runtime, task):
            if hashlib.sha256(path.read_bytes()).hexdigest() != receipt[str(path.relative_to(runtime))]:
                raise ValueError('asset checksum mismatch')
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f'LIBERO assets unavailable; run kinex-sim prepare libero --task {task}') from error


def configure():
    """Write configuration before importing LIBERO (which otherwise prompts)."""
    root = project_root()
    runtime = root / '.runtime/libero'
    package = runtime / 'libero/libero'
    directory = Path(os.environ.get('ROS_HOME', root / '.cache/kinex-sim/ros')) / 'libero'
    directory.mkdir(parents=True, exist_ok=True)
    datasets = directory / 'datasets'
    datasets.mkdir(exist_ok=True)
    paths = {key: str(package / suffix) for key, suffix in {
        'benchmark_root': '.', 'bddl_files': 'bddl_files', 'init_states': 'init_files',
        'assets': 'assets'}.items()}
    paths['datasets'] = str(datasets)
    # JSON is valid YAML; reuse atomic, private publication with unique temp files.
    target = directory / 'config.yaml'
    if not target.exists() or json.loads(target.read_text()) != paths:
        write_json(target, paths)
    os.environ['LIBERO_CONFIG_PATH'] = str(directory)
    return runtime
