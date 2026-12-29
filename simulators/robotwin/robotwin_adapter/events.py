"""One change of a scene on the way: the scene option ``event``.

    target       the object to be taken is knocked aside while an open hand comes near it
    destination  the thing it is to be put on is knocked aside while the object is on its way there
    occupied     an unrelated object stands at the destination while the object is on its way there
    dropped      the object is back on the table below while it is on its way there
    bystander    an unrelated object, away from both hands, is knocked aside while an open hand comes near the target

events-<task configuration>.json lists which of them a scene can have and what takes part, by the entity ids and names of the scene
that the seed determines. The rest is decided here from the simulator's own poses, alike for whoever moves the arms: when the
change comes, at most once per episode, and whether the task is solved after it. The native check takes a passing moment for
success, which an object that is knocked over or carried past can bring about. Here the object also has to stand still and the
hands have to have let go of it. What stands at an occupied destination must not be pushed away or over: the native check would
be content with an object that was put in its place. The native verdict is recorded beside.
"""
from collections import deque
import json
import math

import numpy as np

KINDS = ("target", "destination", "occupied", "dropped", "bystander")
EXTRA_S = 30.  # World time that such an episode's step limit is longer by.
# A hand comes near: farther than MOVED_M from where it began, not closed, and within NEAR_M of the target.
MOVED_M, NEAR_M, OPEN = .05, .10, .3
# An object is on its way: held this far above where it stood, with this share of the way left. Halfway there, the hand and what
# it holds often leave no room at the destination, so that is occupied as soon as the object has set out. A destination is
# knocked aside before halfway when either comes within CLOSE_M of its new place first, but not before the object has set out.
LIFTED_M, HALFWAY, SET_OUT, CLOSE_M = .03, .5, .9, .03
ROOM_M = .01  # Free space around an object where it is set down.
STILL_M, STILL_S = .002, .4
# With "occupied" the object may stand on the bare table instead, this far from the destination. What took the destination has
# been pushed away when it is farther than PUSHED_M from where it was set down, or tilted.
BESIDE_M, LEVEL_M, TILT_DEG, PUSHED_M = (.10, .25), .01, 15., .03
SIDES = ("left", "right")


def scene_events(path, task, seed):
    """{kind: entry} of one episode of the table at ``path``."""
    if not path.is_file():
        raise ValueError(f"no scene has events: {path.name} is missing")
    return json.loads(path.read_text())["tasks"].get(task, {}).get(str(seed), {})


def body(entity):
    """The rigid body of an entity, or None if it has none that touches anything."""
    import sapien

    return next((c for c in entity.components if isinstance(c, sapien.physx.PhysxRigidBaseComponent)
                 and len(c.collision_shapes)), None)


def bounds(entity):
    """Lowest and highest corner of an entity's collision shapes."""
    return np.asarray(body(entity).compute_global_aabb_tight(), float)


def gap(point, box):
    low, high = box
    return float(np.linalg.norm(np.maximum(np.maximum(low - point, point - high), 0)))


def meet(a, b):
    return bool((a[0] < b[1]).all() and (b[0] < a[1]).all())


def turned(q, degrees):
    """The quaternion (w, x, y, z) turned about the vertical."""
    w, x, y, z = q
    c, s = math.cos(math.radians(degrees) / 2), math.sin(math.radians(degrees) / 2)
    return [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]


def upright(q):
    """The vertical in the frame of a pose."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)])


def tilt(a, b):
    """Degrees between the verticals of two poses."""
    return math.degrees(math.acos(np.clip(upright(a) @ upright(b), -1, 1)))


class Event:
    """The change ``kind`` of a loaded scene and its verdict. ``entry``: "target": id, "destination": id or [x, y] on the
    table, "moved": id and "shift": [x, y, degrees] of what is knocked aside or set down, "names": {id: name}."""

    def __init__(self, sim, kind, entry):
        if kind not in KINDS:
            raise ValueError(f"unknown event {kind}; known: {', '.join(KINDS)}")
        entities = {int(e.per_scene_id): e for e in sim.env.scene.get_entities()}
        wrong = [i for i, name in entry["names"].items() if int(i) not in entities or entities[int(i)].name != name]
        if wrong:
            raise ValueError(f"the event table was made for another scene: entities {', '.join(wrong)} differ")
        self.sim, self.kind, place = sim, kind, entry["destination"]
        self.target = entities[entry["target"]]
        self.destination = entities[place] if isinstance(place, int) else np.asarray(place, float)
        self.moved = entities[entry["moved"]] if "moved" in entry else self.target
        self.shift = entry.get("shift", (0., 0., 0.))
        self.table = .74 + float(sim.env.table_z_bias)
        pose = self.target.get_pose()
        self.rest, self.base = (np.array(pose.p, float), np.array(pose.q, float)), bounds(self.target)[0][2]
        self.began, self.way = self._hands(), None  # Way: distance to the destination where the object was taken.
        self.waits = "no hand came near" if kind in ("target", "bystander") else "not taken"
        self.track = deque(maxlen=round(STILL_S / sim.period) + 1)
        self.fired = self.solved = self.pushed = None  # Pushed: the step that would have solved it but for what was pushed away.
        self.taken = False  # A finger was on the object since the change.
        self.over = False  # The task was done before the change came.
        self.neighbours = self._close() if kind == "destination" else set()  # Near the new place from the start.

    # What the simulator says ------------------------------------------------------------------------------

    def _hands(self):
        robot = self.sim.env.robot
        return {side: np.asarray(getattr(robot, f"get_{side}_tcp_pose")()[:3], float) for side in SIDES}

    def _touched(self):
        """Whether a finger presses on the target."""
        fingers = set(self.sim.env.robot.gripper_name)
        for contact in self.sim.env.scene.get_contacts():
            pair = [b.entity for b in contact.bodies]
            if self.target in pair and any(e.name in fingers for e in pair) and any(
                    np.linalg.norm(p.impulse) > 0 for p in contact.points):
                return True
        return False

    def goal(self):
        """Middle of the destination, and the height of what is there to stand on."""
        if isinstance(self.destination, np.ndarray):
            return self.destination[:2], self.table
        low, high = bounds(self.destination)
        return (low[:2] + high[:2]) / 2, high[2]

    # The change --------------------------------------------------------------------------------------------

    def _due(self, touched):
        box = bounds(self.target)
        if self.kind in ("target", "bystander"):
            state, hands = self.sim.state()[0], self._hands()
            opening = {"left": state[6], "right": state[13]}
            if not any(opening[side] > OPEN and np.linalg.norm(at - self.began[side]) >= MOVED_M and gap(at, box) < NEAR_M
                       for side, at in hands.items()):
                return False
            if self.kind == "bystander" and min(gap(at, bounds(self.moved)) for at in hands.values()) < NEAR_M:
                self.waits = "a hand was near the bystander"
                return False
            return True
        if box[0][2] < self.base + LIFTED_M or not touched:
            self.way = None
            return False
        left = float(np.linalg.norm((box[0][:2] + box[1][:2]) / 2 - self.goal()[0]))
        self.way = left if self.way is None else self.way
        self.waits = "not far enough on its way"
        if self.kind == "destination" and HALFWAY * self.way < left <= SET_OUT * self.way:
            return bool(self._close() - (self.neighbours - {self.target}))
        return left <= (SET_OUT if self.kind == "occupied" else HALFWAY) * self.way

    def _within(self, box, room):
        """What is in a box or this close to it, but for the table. The robot's links are entities too."""
        box = box[0] - room, box[1] + room
        return {e for e in self.sim.env.scene.get_entities()
                if e.name not in ("table", "ground", "wall") and body(e) is not None and meet(box, bounds(e))}

    def _close(self):
        _, box, but = self._spot()
        return self._within(box, CLOSE_M) - but

    def free(self, box, but=()):
        """Whether nothing is in a box but the table and these entities."""
        return not self._within(box, ROOM_M) - set(but)

    def new_pose(self, pose=None):
        """Where the moved object will be, or None while something is in the way there."""
        import sapien

        pose, box, but = self._spot(pose)
        if not self.free(box, but):
            self.waits = "the new place is not free"
            return None
        return sapien.Pose(np.asarray(pose.p) + [0, 0, .001], pose.q)

    def _spot(self, pose=None):
        """Pose of the moved object after the change, its box there, and what may be in that box."""
        import sapien

        now = self.moved.get_pose()
        if pose is None:
            at, q = np.array(now.p, float), turned(now.q, self.shift[2])
            if self.kind == "dropped":
                at, q = np.r_[at[:2], self.rest[0][2]], self.rest[1]
            at[:2] += self.shift[:2]
            pose = sapien.Pose(at, q)
        self.moved.set_pose(pose)
        low, high = bounds(self.moved)
        self.moved.set_pose(now)
        but = {self.moved}
        if self.kind == "occupied":  # Its middle over the destination's, its base on it.
            middle, height = self.goal()
            by = np.r_[middle - (low + high)[:2] / 2, height - low[2]]
            low, high, pose = low + by, high + by, sapien.Pose(np.asarray(pose.p) + by, pose.q)
            but |= set() if isinstance(self.destination, np.ndarray) else {self.destination}
        return pose, (low, high), but

    def fire(self, pose):
        before, self.put = self.moved.get_pose(), pose
        self.moved.set_pose(pose)
        physics = body(self.moved)
        for name in ("set_linear_velocity", "set_angular_velocity"):
            if hasattr(physics, name):  # A static destination has none.
                getattr(physics, name)([0, 0, 0])
        self.taken = self.kind != "dropped" and self._touched()
        self.fired = {"step": self.sim.steps, "from": np.round(before.p, 4).tolist(), "to": np.round(pose.p, 4).tolist()}

    # The verdict -----------------------------------------------------------------------------------------------

    def _beside(self):
        """Whether the object stands upright on the bare table beside an occupied destination."""
        box, middle = bounds(self.target), self.goal()[0]
        away = np.linalg.norm((box[0][:2] + box[1][:2]) / 2 - middle)
        return (BESIDE_M[0] <= away <= BESIDE_M[1] and abs(box[0][2] - self.table) <= LEVEL_M
                and tilt(self.target.get_pose().q, self.rest[1]) <= TILT_DEG)

    def _pushed(self):
        """Whether what took the destination was pushed away or over."""
        now = self.moved.get_pose()
        return self.kind == "occupied" and (np.linalg.norm(np.asarray(now.p) - self.put.p) > PUSHED_M
                                            or tilt(now.q, self.put.q) > TILT_DEG)

    def _placed(self):
        """Whether the object is where it belongs. The bare table counts only once the destination is occupied."""
        return bool(self.sim.env.check_success()) or bool(self.fired) and self.kind == "occupied" and self._beside()

    def _settled(self, touched):
        return (len(self.track) == self.track.maxlen and not touched
                and max(np.linalg.norm(p - self.track[-1]) for p in self.track) < STILL_M)

    def stepped(self):
        """After every frame: the change when it is due, then whether the task is solved."""
        self.track.append(np.asarray(self.target.get_pose().p, float))
        touched = self._touched()
        if self.fired is None:
            if self._due(touched) and (pose := self.new_pose()) is not None:
                self.fire(pose)
            elif self._placed() and self._settled(touched):
                self.over = True
            return
        self.taken = self.taken or touched
        if self.solved is None and self.taken and self._placed() and self._settled(touched):
            if not self._pushed():
                self.solved = self.sim.steps
            elif self.pushed is None:
                self.pushed = self.sim.steps

    def record(self):
        period = self.sim.period
        return {"kind": self.kind, "fired": self.fired, "solved_step": self.solved, "placed_after_pushing_step": self.pushed,
                "waits": None if self.fired else f"done before it came: {self.waits}" if self.over else self.waits,
                "solved_after_s": None if self.solved is None else round((self.solved - self.fired["step"]) * period, 3)}
