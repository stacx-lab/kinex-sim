"""The world node's RoboLab backend: a proxy for Isaac Sim 5.1 in its Python 3.11 worker."""
from kinex_sim.core.worker import WorkerBackend


class RoboLabWorker(WorkerBackend):
    simulator = "robolab"
