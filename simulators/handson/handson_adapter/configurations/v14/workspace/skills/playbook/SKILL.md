---
name: playbook
description: Start here for ROKAE/Wuji manipulation. Select a contact skill, run one checked stage, recover from misses and verify completion.
---
**Choose by the hardest remaining operation.** `shared-loads` for stabilizing while the other hand works, lifting, presentation and exchange; `actuate-controls` for aiming, pressing, settings and delivery; `precision-contact` for tools, scooping, turning, seating and release; `moving-parts` for pushes, hooks, hinges and passage. Use `wuji-grasps` for contact shapes, reach and clearance and `rgb-survey` for metric measurements. Combine them **before pickup** if a grip must survive another operation.

**Completion rule.** Any “episode has ended” or a clock at the limit → no more reads or commands. An ending wait may reject even on success, or be acknowledged at a limit. Neither flag alone identifies the verdict. A **normal reply below the limit means the check hasn't passed**, even after a quiet wait, convincing image or full stroke. A final answer ends interaction. Before answering, name what is still unverified and do the next safe check, or identify a concrete blocker. Don't add an input to diagnose a possible one-shot result.

### Work backward from the last contact

**Could I get the same final picture without doing the work?** At the first survey name what must move relative to what, where the effect should appear, and what must stay put. Read the exact hands, allowed contacts, fixed locations, order, count, holding and dwell requirements. Save a view of both support and destination while the relation is still adjustable. Reserve an exit and time for a supported recovery and inspection.

- **Holding for a second operation?** Before picking or sliding, check what's missing: clearance across the face, distance along the working line, or room beyond the far side. Compare two allowed holds **at work**: `pad inset | free patch | final gap | body behind tip | reaction | exit`. A slide can center the face without reducing a long unsupported gap. If already transporting a free part, first fit an opposed grip off the work patch and plan to present it near the working end. If the site is fixed, leave it there: compare a pin with side opposition or change the operator's approach. Respect support and order; secure the chosen hold before final alignment.
- **Flat sides:** dry alternative `g=wuji.tripod(side,F,(W,L))`, world section pose F at pad height, X thumb→partners, Z toward palm; full width and usable side length in metres. Compare both axes, not just two yaws of a pin. Check `g['palm']` at pickup and work, `g['open']` through descent and `g['occupied']` for working clearance **only**. Check free closure separately (`wuji-grasps`), both hands and exit (`shared-loads`, `pathcheck.workroom`). Don't replace a proven hold for a cleaner fit.
- **Before lifting with a tool**, mark its working edge, the cargo independently, and the support. Watch the nearest and farthest load marks on the first short rise. In a wrist image a rigid rider stays at its old pixel; a planted mark generally doesn't (`sight.ride` or reproject the old point). Test both hypotheses, not just hand arrival. If only one end rises, is that the intended pivot? Don't start a free carry on one-end purchase.
- **Before a turn**, label the two ends and an asymmetric face detail. Price the full arc, the last reachable purchase, and space for the whole footprint at landing. A short pivot edge needs the **long** span to land. A common rise is not rotation. Near upright compare sideways motion of top **minus** base. If already opening, protect the crossing; refit the actual base and support before another change. Don't reverse a possible completed turn.
- **Before release**, check the destination, depth and outer corners with the load still adjustable. Open only where appropriate. Verify separation on a first small exit and again when clear. A steady center can hide a tilting edge or a rider caught on a finger.

### Read before waiting

Check readiness. If needed load `world` first, then the required `head_camera`, `left_camera`, `right_camera`, `left_arm`, `right_arm`, `left_hand`, `right_hand`. Save the undisturbed layout with both hands, neighbors and settings.

```python
import asyncio
from kinex import finish, world
from kinex.lib import bimanual as b
async def main():
    st, imgs = await b.observe()
    finish(st,file=imgs)  # images LIST: head, left, right
asyncio.run(main())
```

- World +X away, +Y left, +Z up; metres, radians, seconds unless labeled. `kinex.pose([x,y,z,qx,qy,qz,qw])` needs a unit quaternion. SciPy RigidTransform `A*B` applies B first. Use `P.translation[2]`, `P.rotation`, `P.apply(x)`, `P is not None`; don't index or truth-test P. Browse signatures with `lib`, import from `kinex.lib`.
- `now,used,limit=st['clock']` or `await world.now()`. Reads and planning don't advance this world. Budget each separate wait at 30 ticks/s (.12 can use .133). One `asyncio.run(main())` for all device work in an exec. `finish` ends that program, not interaction.
- Check raw pixel bounds even if a wrapper hides diagnostics. Use `sight.baseline` on critical stereo picks: a small ray gap needn't imply stable depth. A wrist camera move moves fingers. Check initial entanglement even with an empty hand. Screen all links including unused digits and both end poses **and the path between**, including from the previous target. Compare retreat in current shape → turn in free space → re-enter with a combined move (`wuji.sweep`). Don't straighten trapped fingers blindly.

### Execute one stage, then decide

Inside async main, with `held` a measured state and `P,q` checked targets for this stage:

```python
st = await b.stage(.65,palms={'left':P},hands={'left':q},settle=.20,watch=held)
_, imgs = await b.observe(('head','left'),())  # no new wait; () requests no sides
finish(st,file=imgs)
```

`stage` returns a state, **not** the printed log: `st[side]['palm']` world pose, `['arm']`, `['hand']` ordered joints. `watch` reads previous sides too, not extra commands. Uncommanded hands can drift. Keep clock, status, measured−target mm, degrees and hand residuals rad visible even in wrappers. `ok` means feedback, not arrival. For another bilateral read use `st,imgs=await b.observe()`. Save raw views before fallible processing; keep unequal sizes separate. A measured joint just outside target bounds is still useful feedback, not a valid command. Keep the last valid target; validate changes against `b.bounds`.

- Specify both sides together for simultaneous actions. Only for clear continuous transit, add e.g. `via=[(.3,{'left':P0},{'left':q0})]` with identical keys and times from start. One wait through duration + settle. For onset reduce settle when safe and inspect the next interval separately. **Separate calls with checks** for approach → close → test rise → turn → contact → work → required release → retreat.
- Manual equivalent: `m=arm.profile['frames']['base']`; world palm = `pose([*m['translation_m'],*m['rotation_xyzw']])` times `pose((await arm.topic('pose_state').next()).transforms[0])`. Command via inverse mount. `pose_target`: `joint_names=['palm']`, nested translation and rotation dicts. `joint_target`: 20 names and positions in model order. Publish all active sides before `world.wait(longest_duration+settle)`, then read. Replacement can start at the previous **target**, not the attained pose.
- **Fault, unexpected contact or lost feedback:** first `device_stop` affected devices. Check acknowledgments, clock, both hands and scene before recovery. A later exception can hide a completed wait. `wait_returned` or an advanced clock in an error log does **not** mean the images arrived. Don't replay the program. Reacquire missing observations without repeating the wait. Verify raw frames if the same clock shows conflicting motion or a viewpoint changes but images repeat.

### If still active: find the first broken link

Keep one line: `ticks left | actual support | hand vs target | tool vs hand | work vs support | missing effect`. Reconstruct when the conditions held **together**, not their separate best values.

1. **Palm missed.** Check limits and previous target before retargeting. A pause can worsen the miss. `await b.probe(side,targets)` screens elbow room too; even a retreat can require changing bend through full extension. Split translation and turn near a limit. Don't chain a missed loaded turn.
2. **Hand tracked, work did not.** Compare both ends and an off-axis mark to rigid carry (`b.follow`, `sight.recheck`). Subtract support motion (`pathcheck.progress`); for a digit separate palm from finger (`wuji.advance`). Continue small productive gains. After two flat increments change the geometry, purchase, support or view; earlier if margin is shrinking.
3. **Work moved, effect uncertain.** Compare the saved relation at first load or separation. What did the destination do? Check face, count, signed depth, output, release and clearance. Was registration present at onset? Is the holding contact still active? If a change is pending and it's safe to hold, `st,imgs=await b.observe(('head',),after=.2); finish(st,file=imgs)` takes one no-command sample. Earlier targets stay active. Measure what changed; no fixed wait proves success.
4. **Known miss.** Correct a measured reversible shortfall if allowed. Keep a good release or ongoing hold intact. Don't wait out a static miss, repeat a possible input, or disturb a settled result just for data. If no safe continuation remains, say exactly why and what was not established.
