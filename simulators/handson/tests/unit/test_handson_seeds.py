"""HandsOn's seeds, without Isaac: a launch's seed is a handson-eval-v1 candidate number, run at the public seed
upstream's protocol gives that candidate."""
from pathlib import Path
import sys

import pytest

from kinex_sim_handson.seeds import PROTOCOL, native_seed

SOURCE = Path(__file__).resolve().parents[4] / ".runtime/handson/handson"


@pytest.fixture
def upstream():
    """Upstream's protocol module, which needs only the standard library; skipped before kinex-sim prepare handson."""
    if not (SOURCE / "handson/evaluation/leaderboard.py").is_file():
        pytest.skip("needs kinex-sim prepare handson")
    sys.path.insert(0, str(SOURCE))
    try:
        from handson.evaluation import leaderboard
        yield leaderboard
    finally:
        sys.path.remove(str(SOURCE))


def test_a_launch_seed_is_a_candidate_run_at_its_public_seed(upstream):
    upstream.verify_public_universe()  # the candidate seeds upstream's protocol published
    # The protocol skips a reset that raises RecordingOriginStabilityError, which the backend reports as rejected.
    assert (upstream.PROTOCOL, upstream.RESET_REJECTION) == (PROTOCOL, "RecordingOriginStabilityError(")
    for task in ("t24_place_ball_in_bowl", "eval_gen01_cover_lunchbox"):
        assert [native_seed(task, k) for k in range(25)] == [upstream.public_seed(task, k) for k in range(25)]
    for seed in (-1, 1.5, True):
        with pytest.raises(ValueError, match="candidate number"):
            native_seed("t24_place_ball_in_bowl", seed)
