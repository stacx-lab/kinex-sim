"""Control rates, tolerances and limits.

Adapted from HexaShell (Apache 2.0), benches/arm.py and benches/robocasa/control.py.
"""
import math

#: control period of the environment (20 Hz)
DT = 0.05
ARM_SPEED = 0.25  # m/s of the grasp point
ARM_ACCEL = 1.0  # m/s^2
ARM_TURN = math.radians(60.0)  # rad/s of the hand
MIN_SPEED = 0.01  # m/s: the slowest a motion may ask for
FEEDFORWARD = 0.75
DAMP = 0.15  # s
REST = (0.01, math.radians(3.0))  # m/s, rad/s: the hand is still
KI = 0.1
I_ZONE = (0.015, math.radians(4.0))
I_MAX = (0.03, math.radians(10.0))
BEHIND = (0.02, math.radians(8.0))  # behind the plan by this much while not keeping up: blocked
FAR_BEHIND = (0.06, math.radians(20.0))  # after the plan, this far from the goal and not closing in: blocked
VERY_FAR = (0.12, math.radians(40.0))  # this far behind the plan: blocked, keeping up or not
KEEP_UP = 0.3  # share of the planned speed
CLOSING = 0.95
BLOCKED_STEPS = 5
#: a motion or a hold stops when the elbow straightens to less than this (rad) short of straight, or would within
#: STRETCH_AHEAD (s) at the speed the wrist moves out
STRETCH_STOP = math.radians(15.0)
STRETCH_AHEAD = 0.15
#: a motion goes slower where its way from there to SLOW_AHEAD (m) on leaves the elbow less room than SLOW_ROOM:
#: down to SLOWEST of the arm's speeds at SLOWEST_ROOM and less
SLOW_ROOM = math.radians(50.0)
SLOWEST_ROOM = math.radians(40.0)
SLOWEST = 0.4
SLOW_AHEAD = 0.1
ROOM_SAMPLES = 32
#: a motor at this share of its torque limit strains; with the elbow bent less than STRAIN_BEND short of straight
#: the arm then gives way: the hand goes GIVE_WAY_M toward the shoulder, then holds until the joints rest
STRAIN = 0.99
STRAIN_BEND = math.radians(90.0)
GIVE_WAY_M = 0.05
GIVE_WAY_STEPS = 20
#: a stretched elbow gives way back along its joints toward where the motion started, until it is this much more
#: bent, at GIVE_WAY_SPEED of the arm's speeds; when that would bend it less than GIVE_WAY_MIN, the hand is pulled in
GIVE_WAY_BEND = math.radians(20.0)
GIVE_WAY_MIN = math.radians(5.0)
GIVE_WAY_SPEED = 0.6
#: a motion ends once the hand is within this of its goal (the RoboCasa settle of HexaShell: no wait for rest),
#: or when its lag shrank by less than STALL_SHARE over STALL_STEPS steps
ARRIVED = (0.01, math.radians(3.0))
SETTLE_STEPS = 40
STALL_STEPS, STALL_SHARE = 5, 0.9
#: the gripper's level moves this far per step; the fingers are still below FINGERS_STILL (m/s)
GRIP_STEP = 0.2
FINGERS_STILL = 0.02
GRIP_STEPS_MAX = 20
FINGER_STROKE_M = 0.08
#: fingers that stop closing farther apart than this hold something (m); a light hold is empty within EASED_EMPTY_M
#: of the gap the fingers are set at
HOLD_MIN_M = 0.004
EASED_EMPTY_M = 0.002
#: push: cycles of PRESS_CHUNK steps, each holding one goal. The touch first goes TOUCH_STEP a cycle along the push
#: until two cycles running advance less than TOUCH_MOVED each (TOUCH_MAX at most); then each goal lies the press
#: past the hand, deeper by PRESS_GROW every 4 cycles while the part turns less than PRESS_SLOW in 4; the part's
#: angle grows by at most PRESS_FOLLOW a cycle and shrinks by at most PRESS_BACK; stalled after PRESS_STALL cycles
#: at the deepest press without PRESS_GAIN; the hand's track adds a point every TRACK_STEP, and the circle fitted
#: to it moves the hinge line by FIT_SHIFT at most, to a radius of FIT_RADIUS at least; the hand turns no further
#: while it is TURN_LAG from its asked turn; it slid off when its distance from the hinge changed by SLID_M
PRESS_CHUNK = 4
PRESS_RANGE = (0.01, 0.05)
PRESS_GROW = 0.005
PRESS_SLOW = math.radians(6.0)
PRESS_FOLLOW = math.radians(8.0)
PRESS_BACK = math.radians(5.0)
PRESS_STALL = 12
PRESS_GAIN = math.radians(2.0)
PRESS_CYCLES = 200
TOUCH_STEP = 0.01
TOUCH_MOVED = 0.004
TOUCH_MAX = 0.12
TRACK_STEP = 0.003
FIT_PULL = 0.03
FIT_SHIFT = 0.15
FIT_RADIUS = 0.05
TURN_LAG = math.radians(15.0)
SLID_M = 0.03
TILT_MAX = math.radians(60.0)
#: the base: a trapezoidal path of its three joints, then a settle on the joint error
BASE_SPEED = 0.4
BASE_ACCEL = 0.8
BASE_TURN = 1.0
BASE_TURN_ACCEL = 2.0
BASE_GAIN = 4.0
BASE_SETTLE_GAIN = 10.0
BASE_SETTLE_STEPS = 20
BASE_TOL = (0.01, math.radians(1.0))
BASE_STUCK = (0.002, math.radians(0.5), 10)  # moved less than this over that many steps: blocked
BASE_OFF = (0.03, math.radians(3.0), 3)  # this far off the planned pose for that many steps: pushed
BASE_MIN_SPEED = 1e-3
DRIVE_MAX_M = 4.0
BASE_JOINTS = ('mobilebase0_joint_mobile_forward', 'mobilebase0_joint_mobile_side', 'mobilebase0_joint_mobile_yaw')
#: the torso: its target moves at most TORSO_SPEED; it has arrived within TORSO_TOL, at rest
TORSO_SPEED = 0.1
TORSO_MIN_SPEED = 0.01
TORSO_TOL = 0.003
TORSO_STALL = (0.001, 10)  # gained less than this (m) over that many steps after its target arrived: stalled
#: indices among the arm's joints of the Panda's joints 2 (shoulder), 4 (elbow), 6 (wrist) and 7
SHOULDER_J, ELBOW_J, WRIST_J, LAST_J = 1, 3, 5, 6

ARM_FIELDS = {'move': ('pose', 'poses', 'speed_m_s'),
              'push': ('center', 'axis', 'angle_rad', 'direction', 'press_m', 'tilt_rad')}
