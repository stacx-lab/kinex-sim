"""Per-task progress for simulators that mount one set of assets for a whole batch."""
import json

from kinex_sim.storage import write_json


def task_registrar(runtime, store, mounted, check_task):
    """Keep the existing task list and publish each addition before checking it."""
    marker = runtime / ".asset_tasks.json"
    tasks = json.loads(marker.read_text()) if marker.exists() else {}

    def register(task):
        tasks[task] = mounted
        write_json(marker, tasks)
        check_task(runtime, task)
        print(f"[assets] {task} ready; cache: {store.root}", flush=True)

    return register
