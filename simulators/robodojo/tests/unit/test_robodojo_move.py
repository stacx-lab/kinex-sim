"""TCP geometry of RoboDojo's ARX X5."""
import numpy as np
import pytest

from robodojo_adapter import move


def test_the_tcp_is_the_pad_centre_ahead_of_the_flange():
    down = np.array([0., .3, .2, 0., np.sqrt(.5), 0., np.sqrt(.5)])  # the flange's +x turned to point down
    assert move.tcp(down) == pytest.approx(np.r_[-.00144, .3 - .000002, .2 - .15007, down[3:]])
    assert move.flange(move.tcp(down)) == pytest.approx(down)
