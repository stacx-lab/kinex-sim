"""The world node's BEHAVIOR backend: a proxy for OmniGibson in its Python 3.11 worker."""
from kinex_sim.core.worker import WorkerBackend


class BehaviorWorker(WorkerBackend):
    simulator = "behavior"
