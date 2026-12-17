"""The hexashell configuration's kinex.lib.kitchen through Kinex's own communication, on a launched graph: the
goals its functions send, their results, and the topics it reads. Needs Kinex Python (KINEX_PYTHON)."""
import asyncio
import importlib.util
import math

import pytest

from tests.kinex.geometry import PROJECT, available

RIG = 'robocasa/robocasa-panda-omron'


def test_the_kitchen_library_commands_the_graph_through_kinex(tmp_path):
    if not available():
        pytest.skip('needs Kinex Python; set KINEX_PYTHON')
    from kinex.communication import ambient, communication
    from kinex_sim.catalog.robots import catalog_profiles
    from tests.ros.support import Graph
    spec = importlib.util.spec_from_file_location(
        'kitchen', PROJECT / 'simulators/robocasa/robocasa_adapter/configurations/hexashell/workspace/lib/kitchen.py')
    kitchen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kitchen)
    # The exported profiles' operations, as Kinex's catalog names them.
    catalog = {f'{name}.{operation}': fields
               for name, profile in catalog_profiles(PROJECT, RIG, 'hexashell').items()
               for operation, fields in profile['operations'].items()}
    graph = Graph(tmp_path, backend='robocasa', mode='stepped', startup_s=120., configuration='hexashell')

    async def program():
        async with communication(catalog, domain_id=graph.lease.domain) as io, asyncio.timeout(240):
            with ambient(io):
                assert await kitchen.base_pose() == pytest.approx([0., 0., 0.], abs=1e-6)
                assert await kitchen.grasped() is False
                closed = await kitchen.grasp()
                assert closed['stop_reason'] == 'reached' and closed['width_m'] < .004 and not closed['holding']
                assert (await kitchen.release(.5))['opening'] == .5
                # Back from the counter, then up: the lift carries the arm.
                driven = await kitchen.drive_by(forward=-.25, turn_rad=.3)
                assert driven['stop_reason'] == 'reached'
                assert await kitchen.base_pose() == pytest.approx([-.25, 0., .3], abs=.02)
                lifted = await kitchen.lift(.1)
                assert lifted['stop_reason'] == 'reached' and lifted['height_m'] == pytest.approx(.1, abs=.004)
                # A goal the device aborts is a result; one it cannot take says why.
                refused = await kitchen.lift(.1, speed_m_s=5.)
                assert refused['stop_reason'] == 'invalid' and 'speed_m_s' in refused['message']
                far = await kitchen.drive_to(x=2.)
                assert far['stop_reason'] in ('blocked', 'pushed', 'arm_strained', 'arm_stretched')
                assert far['position_error_m'] > .3
                # The arm's joint_state carries the torques the library's state reads as shares of their limits.
                arm = await io.device('arm').topic('joint_state').next()
                assert len(arm.effort) == 7 and all(
                    abs(torque) <= limit for torque, limit in zip(arm.effort, kitchen.TORQUE_LIMITS))
                assert math.isfinite(kitchen.ELBOW_STRAIGHT - arm.position[3])
    try:
        asyncio.run(program())
    finally:
        graph.close()
