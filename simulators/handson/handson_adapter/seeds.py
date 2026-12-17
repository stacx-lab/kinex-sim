"""HandsOn's seeds, without Isaac: a launch's seed is a candidate of upstream's evaluation protocol.

Upstream's protocol, handson-eval-v1 (handson/evaluation/leaderboard.py), gives every task one public, ordered list
of candidates, candidate i with the seed public_seed(task, i). A launch's seed i runs candidate i at that seed, as
upstream's evaluator runs `--seed public_seed(task, i)`. Upstream's suite makes a task's trials of its first
candidates whose reset succeeds, skipping one that its reset rejects; a launch of a rejected candidate fails, and
skipping it is the caller's, as it is the suite's.
"""
PROTOCOL = "handson-eval-v1"


def native_seed(task, seed):
    """The seed upstream's evaluator takes for a launch's seed, the task's candidate number."""
    from handson.evaluation.leaderboard import PROTOCOL as protocol, public_seed
    if protocol != PROTOCOL:
        raise ValueError(f"upstream's evaluation protocol is {protocol}, not {PROTOCOL}")
    if isinstance(seed, bool) or int(seed) != seed or seed < 0:
        raise ValueError(f"a HandsOn seed is a {PROTOCOL} candidate number, 0, 1, 2, ...; got {seed}")
    return public_seed(task, int(seed))
