"""Keep the standard target topics and enable registered image-plane depth on every camera."""
from ..basic.configuration import ARM, GRIPPER
from ..model import Camera, Configuration

configuration = Configuration(ARM, GRIPPER, Camera(depth=True))
