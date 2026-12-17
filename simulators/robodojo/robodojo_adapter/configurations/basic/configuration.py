"""Native joint and gripper target topics with RGB cameras."""
from ..model import Camera, Configuration, Device

ARM = Device("ARX X5 six-joint %(side)s arm.", targets=True)
GRIPPER = Device("ARX X5 %(side)s parallel two-finger gripper. A closed grip squeezes past the finger stop. "
                 "The TCP is the pad centre and approaches along +x.", targets=True)
RGB = Camera(depth=False)

configuration = Configuration(ARM, GRIPPER, RGB)
