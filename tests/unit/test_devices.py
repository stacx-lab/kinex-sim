import pytest
from kinex_sim.core import Backend
from kinex_sim.core.devices import DeviceSpec, SampleSchedule, SpectatorView, device_inventory
from tests.toy_backend import ToyBackend


def test_inventory_is_backend_shaped_and_collision_checked():
    inventory = device_inventory(ToyBackend.layout, {'camera_overview': 'top'})
    assert [(d.name, d.kind, d.source) for d in inventory] == [
        ('axes', 'joint', 'axes'), ('finger', 'gripper', 'finger'), ('camera_overview', 'rgb', 'top')]
    with pytest.raises(ValueError, match='unique'):
        device_inventory(ToyBackend.layout, {'axes': 'top'})
    for name in ('invalid/name', 'world'):
        with pytest.raises(ValueError, match='name'):
            DeviceSpec(name, 'rgb', 'top')
    with pytest.raises(ValueError, match='kind'):
        DeviceSpec('overview', 'spectator', 'top')
    with pytest.raises(ValueError, match='dimensions'):
        SpectatorView('overview', 'top', 0, 720)


def test_spectator_views_keep_only_the_selected_ones():
    backend = Backend()
    backend.SPECTATORS = (('front', 'base'), ('head', 'head_camera'))
    backend.configure_spectators(640, 480)
    assert backend.spectators == (SpectatorView('front', 'base', 640, 480),
                                  SpectatorView('head', 'head_camera', 640, 480))
    backend.configure_spectators(640, 480, ['head', 'missing'])
    assert backend.spectators == (SpectatorView('head', 'head_camera', 640, 480),)


def test_sampling_uses_sim_time_and_skips_gaps():
    schedule = SampleSchedule(10)
    assert schedule.due(0)
    assert not schedule.due(0)
    assert not schedule.due(.034)
    assert schedule.due(.102)
    assert not schedule.due(.136)
    assert schedule.due(3.04)
    assert not schedule.due(3.05)
    assert not SampleSchedule(0).due(0)
    for rate in (-1, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            SampleSchedule(rate)
