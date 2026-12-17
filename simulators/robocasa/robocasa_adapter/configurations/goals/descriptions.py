"""The move and grip action contracts exported to the workspace."""
from kinex_sim import manipulation

# The most steps a move goal may take, its default: upstream's OSC covers about a third of a waypoint per 0.05 s
# step, so a goal has 3 s.
MOVE_STEPS = 60

# What the devices' goals do (kinex_sim.manipulation, run by the backend), each a Json action's objects. A gear is
# named with its step in cm and its tolerances in m and rad.
GEARS = ", ".join(f"{name} {100 * step:g} cm within {reach:g} m and {turn:g} rad"
                  for name, (step, reach, turn) in manipulation.PROFILES.items())
(POSITION, ORIENTATION), ENDS = manipulation.LIMITS.values(), "A newer goal or a stop ends it."
MOVE = ("Move gripper/tcp in a straight line to a pose: {{pose: [x, y, z, qx, qy, qz, qw] of gripper/tcp in arm/base, "
        "profile, position_tolerance_m, orientation_tolerance_rad, max_steps}}. Each {period:g} s step commands a "
        "waypoint, a flange pose, which its operational-space controller tracks ({osc}); it covers about a "
        "third of the waypoint in the step. profile is the gear, the most a waypoint lies from the TCP and how "
        f"near the pose the TCP has reached it: {GEARS}; standard by default. A turn about the TCP takes part of the "
        "step: it sweeps the flange, {radius:.3f} m away, at most half the step. position_tolerance_m "
        f"({POSITION[0]:g} to {POSITION[1]:g}) and orientation_tolerance_rad ({ORIENTATION[0]:g} to "
        f"{ORIENTATION[1]:g}) replace the gear's tolerances. max_steps (1 to {MOVE_STEPS}, {MOVE_STEPS} by default) "
        "bounds the goal's steps. The goal succeeds once the TCP is within the tolerance of the pose (reached) or has "
        "taken max_steps steps (max_steps, the result's errors saying how far it is from the pose), and aborts when "
        "the TCP stalls, as against an obstacle or short of a pose the arm cannot reach, or moves away from the pose "
        "on two steps running (diverging). Result: {{stop_reason: reached | stalled | diverging | max_steps | ended, "
        "pose of the TCP, position_error_m, orientation_error_rad, steps}}; feedback: the errors and steps. Once it "
        f"ends the arm holds its last waypoint if it succeeded, else the measured flange pose. {ENDS}")
OPENING = "the fingers' measured opening, 0 touching to 1 at their stops, which the grip joint does not state"
GRASP = (f"Close the fingers and keep squeezing: {{}}, no fields. The goal succeeds once the fingers have closed "
         f"(reached: nothing is between them) or have stopped short (stalled, as on an object), and aborts if they "
         f"are still moving after {manipulation.GRIP_STEPS} steps (late). Result: {{stop_reason: reached | stalled | late | "
         f"ended, opening, steps}}, opening {OPENING}; feedback: opening and steps. {ENDS}")
RELEASE = (f"Open the fingers: {{opening}}, a measured opening from 0 (closed) to 1 (open), fully open by default; "
           f"it commands the grip joint to 1 - 2 x opening. The goal succeeds once the opening is reached and aborts "
           f"when the fingers stall or are still moving after {manipulation.GRIP_STEPS} steps (late). Result and feedback: "
           f"as grasp's. {ENDS}")
