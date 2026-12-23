"""Per-task progress for simulators that share assets across a batch."""
import json

from kinex_sim.storage import write_json


def task_registrar(runtime, store, mounted, check_task):
    """Keep the existing task list and publish each addition before checking it."""
    marker = runtime / ".asset_tasks.json"
    tasks = json.loads(marker.read_text()) if marker.exists() else {}

    def register(task, paths=mounted):
        key = task["id"] if isinstance(task, dict) else task
        tasks[key] = paths
        write_json(marker, tasks)
        check_task(runtime, task)
        print(f"[assets] {key} ready; cache: {store.root}", flush=True)

    return register
