"""Changes on the way without a simulator: when each comes, where it puts things and what counts as solved after it."""
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest

from robotwin_adapter import events
from robotwin_adapter.backend import RoboTwinSim

FLAT = [1., 0., 0., 0.]


class Thing:
    """An upright box that stands at ``at`` with its base on ``z``."""

    def __init__(self, number, name, at, size=(.06, .06, .10), z=.74):
        self.per_scene_id, self.name, self.size = number, name, np.asarray(size)
        self.pose = SimpleNamespace(p=np.array([*at, z]), q=FLAT)

    def get_pose(self):
        return self.pose

    def set_pose(self, pose):
        self.pose = pose

    def set_linear_velocity(self, _):
        self.stopped = True

    set_angular_velocity = set_linear_velocity


class World:
    """A cup to be put on a coaster, a toy beside, two hands over the table."""

    period, steps = .04, 0

    def __init__(self):
        self.cup = Thing(1, "cup", (.20, 0.))
        self.coaster = Thing(2, "coaster", (-.20, 0.), (.10, .10, .01))
        self.toy = Thing(3, "toy", (.30, .20))
        self.hands = {"left": np.array([-.30, -.20, .94]), "right": np.array([.30, -.20, .94])}
        self.openings, self.pressed, self.native = {"left": 1., "right": 1.}, False, False
        table = Thing(0, "table", (0., 0.), (1.2, .7, .74), 0.)
        robot = SimpleNamespace(gripper_name=["finger"], get_left_tcp_pose=lambda: [*self.hands["left"], *FLAT],
                                get_right_tcp_pose=lambda: [*self.hands["right"], *FLAT])
        self.env = SimpleNamespace(scene=self, robot=robot, table_z_bias=0., check_success=lambda: self.native)
        self.entities = [table, self.cup, self.coaster, self.toy]

    def get_entities(self):
        return self.entities

    def get_contacts(self):
        finger = SimpleNamespace(entity=SimpleNamespace(name="finger"))
        points = [SimpleNamespace(impulse=[0., 0., .1])]
        return [SimpleNamespace(bodies=[SimpleNamespace(entity=self.cup), finger], points=points)] if self.pressed else []

    def state(self):
        joints = np.zeros(14)
        joints[6], joints[13] = self.openings["left"], self.openings["right"]
        return joints, np.zeros(14)

    def run(self, event, frames=1, cup=None):
        """Frames with the cup where it is, or moved to ``cup`` in equal parts."""
        start = self.cup.pose.p.copy()
        for i in range(1, frames + 1):
            if cup is not None:
                self.cup.pose = SimpleNamespace(p=start + (np.asarray(cup) - start) * i / frames, q=FLAT)
            self.steps += 1
            event.stepped()


@pytest.fixture
def world(monkeypatch):
    def bounds(thing):
        half = thing.size[:2] / 2
        return np.array([[*(thing.pose.p[:2] - half), thing.pose.p[2]], [*(thing.pose.p[:2] + half), thing.pose.p[2] + thing.size[2]]])

    monkeypatch.setattr(events, "bounds", bounds)
    monkeypatch.setattr(events, "body", lambda thing: thing)
    monkeypatch.setitem(sys.modules, "sapien", SimpleNamespace(
        Pose=lambda p, q: SimpleNamespace(p=np.array(p, float), q=list(q))))
    return World()


def entry(**more):
    return {"target": 1, "destination": 2, "names": {"1": "cup", "2": "coaster", "3": "toy"}, **more}


def carry(world, event, to, frames=20):
    """The cup is held 10 cm over the table on its way to ``to``."""
    world.pressed = True
    world.run(event, 5, [*world.cup.pose.p[:2], .84])
    world.run(event, frames, [*to, .84])


def test_a_target_is_knocked_aside_once_by_an_open_hand_that_comes_near(world):
    event = events.Event(world, "target", entry(moved=1, shift=[.05, .04, 20.]))
    world.hands["right"] = np.array([.32, .02, .80])  # within 10 cm, but closed
    world.openings["right"] = .1
    world.run(event, 5)
    assert event.fired is None and event.record()["waits"] == "no hand came near"
    world.openings["right"] = 1.
    world.run(event)
    assert event.fired["step"] == 6 and world.cup.pose.p == pytest.approx([.25, .04, .741]) and world.cup.stopped
    assert world.cup.pose.q == pytest.approx([np.cos(np.radians(10)), 0, 0, np.sin(np.radians(10))])
    world.run(event, 20)
    assert world.cup.pose.p == pytest.approx([.25, .04, .741])  # once


def test_a_hand_that_has_not_moved_does_not_count(world):
    world.hands["right"] = np.array([.28, 0., .80])
    event = events.Event(world, "target", entry(moved=1, shift=[.05, .04, 0.]))
    world.run(event, 5)
    assert event.fired is None
    world.hands["right"] = np.array([.28, .06, .80])
    world.run(event)
    assert event.fired


def test_a_bystander_moves_only_while_both_hands_are_away_from_it(world):
    event = events.Event(world, "bystander", entry(moved=3, shift=[0., .07, 0.]))
    world.hands["right"] = np.array([.28, .10, .80])  # Between the cup and the toy.
    world.run(event, 3)
    assert event.fired is None and event.record()["waits"] == "a hand was near the bystander"
    world.hands["right"] = np.array([.22, .02, .80])
    world.run(event)
    assert event.fired and world.toy.pose.p == pytest.approx([.30, .27, .741]) and world.cup.pose.p[0] == .20


def test_the_change_waits_until_its_place_is_free(world):
    event = events.Event(world, "target", entry(moved=1, shift=[.07, 0., 0.]))
    finger = Thing(9, "finger", (.29, 0.), (.02, .02, .08), .78)
    world.entities.append(finger)
    world.hands["right"] = np.array([.29, 0., .80])
    world.run(event, 3)
    assert event.fired is None and event.record()["waits"] == "the new place is not free"
    finger.pose.p[2] = 1.
    world.run(event)
    assert event.fired


def test_things_change_when_half_of_the_way_is_left(world):
    event = events.Event(world, "destination", entry(moved=2, shift=[0., .07, 0.]))
    world.run(event, 5)
    assert event.record()["waits"] == "not taken"
    carry(world, event, (.02, 0.), 9)
    assert event.fired is None and event.record()["waits"] == "not far enough on its way"
    world.run(event, 2, [-.02, 0., .84])
    assert event.fired and world.coaster.pose.p == pytest.approx([-.20, .07, .741])


def test_a_destination_is_occupied_once_the_object_has_set_out(world):
    event = events.Event(world, "occupied", entry(moved=3))
    carry(world, event, (.18, 0.), 9)
    assert event.fired is None and event.record()["waits"] == "not far enough on its way"
    world.run(event, 2, [.15, 0., .84])
    assert event.fired


def test_a_change_comes_before_what_is_held_takes_its_room(world):
    world.coaster.size[2] = .12  # Halfway there the cup is where this will be.
    world.cup.pose.p[0] = .02
    world.toy.pose.p[:2] = -.13, .10  # Beside the new place from the start.
    event = events.Event(world, "destination", entry(moved=2, shift=[.07, 0., 0.]))
    carry(world, event, (-.01, 0.), 6)
    assert event.fired is None and event.record()["waits"] == "not far enough on its way"
    world.run(event, 2, [-.03, 0., .84])  # Not halfway yet, 2 cm before it.
    assert event.fired and world.coaster.pose.p == pytest.approx([-.13, 0., .741])


def test_a_change_does_not_come_before_the_object_has_set_out(world):
    world.coaster.size[2] = .12
    world.cup.pose.p[0] = -.02  # Within 3 cm of the new place as soon as it is lifted.
    event = events.Event(world, "destination", entry(moved=2, shift=[.055, 0., 0.]))
    world.pressed = True
    world.run(event, 5, [-.02, 0., .84])
    world.run(event, 2, [-.03, 0., .84])
    assert event.fired is None
    world.run(event, 1, [-.04, 0., .84])
    assert event.fired


def test_what_kept_a_change_from_coming_stays_known(world):
    world.entities.append(Thing(9, "post", (-.20, .10), (.02, .02, .08)))
    event = events.Event(world, "destination", entry(moved=2, shift=[0., .07, 0.]))
    carry(world, event, (-.20, 0.))
    world.pressed = False
    world.run(event, 3)
    assert event.fired is None and event.record()["waits"] == "the new place is not free"


def test_an_object_drops_onto_the_table_below(world):
    event = events.Event(world, "dropped", entry())
    carry(world, event, (.02, 0.))
    assert event.fired is None
    world.run(event, 1, [-.01, 0., .84])
    assert event.fired and world.cup.pose.p == pytest.approx([-.01, 0., .741])
    world.pressed, world.native = False, True  # The native check is content by chance.
    world.run(event, 20)
    assert event.solved is None  # Nobody took it since.
    world.pressed = True
    world.run(event, 5, [-.20, 0., .75])
    world.pressed = False
    world.run(event, 20)
    assert event.solved and event.record()["solved_after_s"] == pytest.approx((event.solved - event.fired["step"]) * .04)


def test_solved_needs_a_still_object_that_nobody_holds(world):
    event = events.Event(world, "destination", entry(moved=2, shift=[0., .07, 0.]))
    carry(world, event, (-.05, 0.))
    world.native = True
    world.run(event, 5, [-.20, .07, .75])
    assert event.solved is None  # It has just come to a rest and is still held.
    world.run(event, 20)
    assert event.solved is None
    world.pressed = False
    world.run(event)
    assert event.solved == world.steps


@pytest.mark.parametrize(("at", "z", "solved"), [((-.05, .02), .74, True), ((.15, 0.), .74, False), ((-.15, 0.), .74, False),
                                                 ((-.05, .02), .79, False)])
def test_beside_an_occupied_destination_counts_on_the_bare_table(world, at, z, solved):
    event = events.Event(world, "occupied", entry(moved=3))
    carry(world, event, (-.02, 0.))
    assert event.fired and world.toy.pose.p == pytest.approx([-.20, 0., .751])  # on the coaster
    world.run(event, 5, [*at, z])
    world.pressed = False
    world.run(event, 20)
    assert (event.solved is not None) == solved


@pytest.mark.parametrize(("by", "q", "solved"), [((.02, 0., 0.), FLAT, True), ((.04, 0., 0.), FLAT, False),
                                                 ((0., 0., 0.), [np.cos(np.radians(10)), np.sin(np.radians(10)), 0., 0.], False)])
def test_what_took_the_destination_must_not_be_pushed_away_or_over(world, by, q, solved):
    event = events.Event(world, "occupied", entry(moved=3))
    carry(world, event, (-.02, 0.))
    world.toy.pose = SimpleNamespace(p=world.toy.pose.p + by, q=q)
    world.native, world.pressed = True, False
    world.run(event, 20)
    assert (event.solved is not None) == solved and (event.record()["placed_after_pushing_step"] is None) == solved


def test_an_object_beside_a_free_destination_is_not_placed(world):
    world.cup.pose.p[:2] = (-.05, .02)
    event = events.Event(world, "occupied", entry(moved=3))
    world.run(event, 20)
    assert not event.over and event.record()["waits"] == "not taken"


def test_a_task_that_was_done_before_is_over(world):
    event = events.Event(world, "destination", entry(moved=2, shift=[0., .07, 0.]))
    world.native = True
    world.run(event, 20)
    assert event.over and event.fired is None and event.record()["waits"] == "done before it came: not taken"


def test_a_table_for_another_scene_is_refused(world):
    with pytest.raises(ValueError, match="entities 3 differ"):
        events.Event(world, "bystander", entry(moved=3, shift=[0., 0., 0.]) | {"names": {"1": "cup", "3": "bottle"}})
    with pytest.raises(ValueError, match="unknown event"):
        events.Event(world, "gone", entry())


def test_a_launch_names_an_event_that_the_scene_has(tmp_path):
    path = tmp_path / "events-demo_randomized.json"
    with pytest.raises(ValueError, match="no scene has events"):
        events.scene_events(path, "place_empty_cup", 0)
    path.write_text(json.dumps({"tasks": {"place_empty_cup": {"3": {"target": entry()}}}}))
    assert list(events.scene_events(path, "place_empty_cup", 3)) == ["target"]
    assert events.scene_events(path, "place_empty_cup", 4) == {}
    with pytest.raises(ValueError, match="event"):  # Clean's scenes have none.
        RoboTwinSim().load("handover-block-aloha-agilex", 0, event="target")
