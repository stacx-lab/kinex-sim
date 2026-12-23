"""Kinex borrows endpoints from a Kinex-Sim camera profile."""
import asyncio
import copy
from pathlib import Path

import pytest
import yaml

pytest.importorskip("kinex.host.device")
from kinex.communication import communication, qos
from kinex.host.device import DeviceHost


def test_catalog_camera_borrows_kinex_sim_endpoints_and_checks_readiness():
    from sensor_msgs.msg import CameraInfo, Image

    profile = Path(__file__).resolve().parents[3] / "simulators/libero/rigs/libero-panda-tabletop/devices/camera_agentview/profile.yaml"
    definition = yaml.safe_load(profile.read_text())
    assert definition["runtime"]["nodes"] == []
    definition["runtime"].update(domain_id=201, ready_timeout_s=.15)
    operations = definition["operations"]

    async def run():
        absent = DeviceHost()
        try:
            with pytest.raises(TimeoutError):
                await absent.load(copy.deepcopy(definition))
        finally:
            await absent.run("unload", {})
        async with communication({}, domain_id=201) as backend:
            image = Image(width=1, height=1, encoding="rgb8", step=3, data=[1, 2, 3])
            image.header.frame_id = "camera_agentview/base"
            publisher = backend.bridge.node.create_publisher(Image, operations["image"]["endpoint"], qos(operations["image"]))
            backend.bridge.node.create_publisher(CameraInfo, operations["camera_info"]["endpoint"], qos(operations["camera_info"]))
            definition["runtime"]["ready_timeout_s"] = 5
            host = DeviceHost()
            try:
                await host.load(definition)
                observation = host.io.device("camera_agentview").topic("image")
                assert observation.latest is None  # reading a topic subscribes to it
                async with asyncio.timeout(3):
                    while not publisher.get_subscription_count():
                        await asyncio.sleep(.02)
                publisher.publish(image)
                assert list((await observation.next(timeout_s=3)).data) == [1, 2, 3]

                async def stream():  # frames for the snapshot's own subscription
                    while True:
                        publisher.publish(image)
                        await asyncio.sleep(.05)
                streaming = asyncio.create_task(stream())
                try:
                    sample = await host.run("$sample", {})
                finally:
                    streaming.cancel()
                assert (sample["frame_id"], sample["width"]) == ("camera_agentview/base", 1)
                assert Path(sample["file"]).is_file() and "depth_file" not in sample
            finally:
                await host.run("unload", {})
            assert backend.bridge.context.ok()
    asyncio.run(run())
