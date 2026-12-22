"""The world node's RoboDojo backend: a proxy for Isaac Sim 5.1 in its Python 3.11 worker."""
from kinex_sim.core.worker import WorkerBackend


class RoboDojoWorker(WorkerBackend):
    simulator = "robodojo"
