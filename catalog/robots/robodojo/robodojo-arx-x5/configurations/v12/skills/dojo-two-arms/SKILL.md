---
name: dojo-two-arms
description: Load whenever both arms move or another agent moves. Using both ARX X5 arms at once on the RoboDojo station - who does what (reach), staggering and zone rules that prevented arm-arm collisions, the execute arm-gap floor and arms_gap, timed grips in one execute, relays through the table and checked handovers, a free arm as a camera watcher, waiting for another agent (opponent, demonstrator) with wait_still.
---
# Two arms

## Facts
- Both arms move under one wait: `D.execute({"left": pl, "right": pr})` runs them together; parallel
  stages roughly halve a sequence.
- Arm-arm contact ended or crippled 5 episodes: arms at adjacent pegs (TCPs 6.5 cm apart), wrists
  colliding with TCPs 13 cm apart, one arm stretched across the midline while the other carried, two arms
  at the front of a box together, and a carry into an idle arm parked over the target. TCPs ≥19.5 cm
  apart never collided.
- `D.execute` refuses (ValueError, nothing sent) plans whose arm bodies (shoulder to gripper middle, not
  the finger pads or a held object) come closer than they already are and within `min_gap` (0.06 m);
  `D.arms_gap(plans, q_now)` (q_now = {"left": q, "right": q}, both arms) reports the closest approach;
  a two-arm execute prints it (`arms_gap_m`, with a note under 0.12 m). It is a floor, not proof: a
  camera move run beside the other arm's carry passed the 6 cm floor and the wrists hit; wrists touched once
  with their points 8.6 cm apart, so where both arms work close, keep `arms_gap` ≥ 0.10–0.12 m by staggering or a
  tilt (one arm leaned 22° turned a 5.6 cm pair into 13.4 cm). Pass `min_gap=0` only for the final
  approach of a deliberate handover. Moves sent with `D.send` are not checked. The floor caught real
  crossings (0.9–4 cm) and fired in 3 episodes that still succeeded after staggering; sequencing the
  arms cost 0 sim s.
- In a two-arm execute check BOTH plans against the scene: twice the arm nobody checked (a look move, a
  park move run beside a push) knocked the objects over. `D.keep_out` boxes are checked for every arm.
- Reach decides roles: each arm covers its own half plus ~0.1 m past the midline near the robot-side edge of the table; check
  every pose with `D.reachable` before assigning (dojo-motion).

## Rules that worked
- One arm at a time in a shared area (tower, box opening, peg board): a zone "mutex" — the second arm
  enters when the first has left (release ~40% into the vacating move), or starts 0.15–0.4 s later (0.35–0.4 s into a shared area) with
  `D.delay(plan, q_now, s)` inside the same execute. Lock the whole area when one arm reaches across it.
  Zero collisions in 20+ two-arm jobs with that rule.
- Pair jobs so the arms do not cross: picks and releases ≥20 cm apart (TCP gaps of 6.5–13 cm collided,
  ≥19.5 cm never), otherwise staggered in time, no midline crossing next to a job
  in the middle, never two put-downs at one spot together. Park an idle arm home or to its own side,
  never over the other arm's target.
- Cross-side objects: relay through the table: the giver puts it down on free table near the midline
  that both arms reach straight down (`D.reachable`), ≥10 cm from other objects and outside the
  receiver's elbow sweep, already turned for the receiver's grasp, and retreats; re-measure it from the
  head with BOTH arms out of view before the receiver approaches (aiming at the release point or at an
  arm-hidden blob gave 4 empty closes) — then it worked every time (6 tasks). An object out of the
  working arm's reach can also be slid toward the centre by the other arm (pinch, lift 4 mm, slide in
  ≥1.8 s, open) and re-located (1/1). Mid-air handovers work
  when the receiver closes on a part away from the giver's pads and is in band before the giver opens
  (4/4; the 3 failures closed on an edge or out of band) — dojo-grasping.
- Time gripper commands inside a round: `D.execute(plans, grips={"right": [(t_release, 1.0)]})` waits
  for the fingers and reports `opening`/`held` per arm.
- A free arm is the camera for what the other arm holds (insertion, hanging, pouring, slots):
  `q = D.look_at(side, point, dist)` then a joint move that keeps it out of the working arm's path.

- Ordered placements with two arms: the next arm carries its object to just above its target and waits,
  then opens ~0.1 s after the release that completes the item before it (order by timing, not by sending
  arms home; 0 s lost, 2 tasks).

## Another agent moves (opponent, demonstrator)
- Stay still while it moves when the task says so (moving during a demonstration scores 0).
- `r = await D.wait_still("head_camera", roi=region, moved_first=True)` (stub-checked helper of the
  procedure that worked by hand) waits until consecutive frames
  stop changing (at most `max_px` changed pixels for `need` frames; moved_first counts quiet frames only
  after the motion started; check `r["still"]`; a short pause of the agent can look like the end); compare
  frame to frame, never to an old reference image (an opponent's rest pose after its move differed from
  its first rest pose; a reference check waited 12 s for nothing). Record what changed after each still
  phase (which object went where) in the memo as it happens.
