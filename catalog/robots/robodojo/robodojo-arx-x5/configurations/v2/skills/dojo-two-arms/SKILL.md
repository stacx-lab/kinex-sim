---
name: dojo-two-arms
description: Using both ARX X5 arms at once on the RoboDojo station - who does what (reach), staggering and zone rules that prevented arm-arm collisions, the execute min_gap guard and arms_gap, relays through the table and mid-air handovers, a free arm as a camera watcher, and lockstep stages under one world wait.
---
# Two arms

## Facts
- Both arms move under one wait: `D.execute({"left": pl, "right": pr})` runs them together; the
  episode budget is shared, so parallel stages roughly halve a sequence (two picks 3.3 s together).
- Arm-arm collisions ended or crippled 3 episodes: arms working at adjacent pegs (TCPs 6.5 cm apart,
  twice), wrists colliding with TCPs 13 cm apart, one arm stretched across the midline while the other
  carried, two arms entering the front of a box together. TCPs ≥19.5 cm apart never collided.
- `D.execute` checks (a floor, not proof of safety) the arms' bodies (shoulder to gripper middle, not the finger pads) along the
  plans — and against the other arm standing still — and refuses (ValueError, nothing sent) when they
  would come closer than they already are (moving apart is allowed) and within `min_gap` (0.06 m between body points: shoulder, elbow, forearm, wrist, flange, gripper middle). `D.arms_gap(plans, q_now)` reports the closest approach. Pass
  `min_gap=0` only for the final approach of a deliberate handover. Plan zones so the TCPs stay
  ≥ ~19.5 cm apart outside handovers; collisions happened with TCPs 6.5–13 cm apart.
- Reach decides roles: each arm covers its own half plus ~0.1 m past the midline near the front; check
  every pose with `D.reachable` before assigning (dojo-motion).

## Rules that worked
- One arm at a time in a shared area (a tower, a box opening, a peg board): a zone "mutex" — the second
  arm starts its approach when the first has left (release the zone ~40% into the vacating move), or
  start it 0.35–0.4 s later with `D.delay(plan, q_now, s)` inside the same execute. Zero collisions
  in 10 two-arm jobs with that rule vs 3 collisions without.
- Pair jobs so the arms do not cross: picks and releases of the two arms ≥13 cm apart, no crossing of
  the midline next to a job in the middle, never two put-downs at the same spot together.
- Cross-side objects: relay through the table (giver puts it down upright near the midline 0.15–0.18 m
  ahead of the bases and retreats; receiver re-measures with its wrist camera and grasps next round) —
  worked every time it was used; tilted cross-side reaches dropped objects.
- Mid-air handover: see dojo-grasping (receiver closes and its reading is checked before the giver
  opens; receiver waits ≥12 cm away until the giver has let go when the handover is through the table).
- A free arm is the best camera for what the other arm holds (insertion, hanging, pouring): park its
  wrist camera 6–20 cm from the part (`q = D.look_at(side, point, dist)`, then a joint move that keeps
  it out of the working arm's path).
- Write each round as plans for both arms and one execute; time gripper commands inside it with
  `D.execute(plans, grips={"right": [(t_release, 1.0)]})` — it waits until the fingers have settled and
  reports `opening`/`held` per arm (an arm opened over its basket 0.12 s after the other arm's release
  completed the basket to its left).
