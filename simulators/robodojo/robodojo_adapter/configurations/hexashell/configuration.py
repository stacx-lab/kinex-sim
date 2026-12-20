"""One controller coordinates both arms and grippers for the lifetime of an episode."""
from ...move import TCP
from ..basic.configuration import RGB
from ..model import SIDES, Configuration
from .arm import ARM
from .controller import Arms
from .descriptions import NUMBERS
from .gripper import GRIPPER
from .kinematics import ArmChain, urdf_joints


def controller(sim, executor=Arms):
    chains = {}
    for side in SIDES:
        base = sim.arm_base(side)
        joints = urdf_joints(sim.urdf, sim.joint_names(side))
        chains[side] = ArmChain(side, base, joints, TCP, table_z=float(base[2, 3]))
    return executor(sim, chains)


configuration = Configuration(ARM, GRIPPER, RGB, controller=controller, parameters=NUMBERS)
