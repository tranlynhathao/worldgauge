"""The judge on a scene made by hand: a road along the camera's axis with cars on it."""

from dataclasses import replace

import numpy as np
import pytest

from worldgauge.detect import Detection
from worldgauge.judge import Finding, Look, Rules, _cheapest, judge
from worldgauge.scene import Lens, Object, Scene

LENS = np.array([958.57, 759.57, 1920, 1080, 0, 0.001056, 0, 0, 0, 0, 1])
FRAMES = range(5, 121, 10)


class Road(Scene):
    """Camera 1.5 m above the ground at the origin, looking along x; z is up."""

    def __init__(self, things: dict[str, tuple[str, float, float]]):
        self.camera = Lens.of(LENS).camera()
        self._things = things

    def camera_pose(self, frame: int) -> np.ndarray:
        pose = np.eye(4)
        pose[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        pose[:3, 3] = 0, 0, 1.5
        return pose

    def objects(self, frame: int) -> list[Object]:
        out = []
        for key, (kind, ahead, left) in self._things.items():
            size = np.array([4.5, 1.9, 1.6]) if kind == "Automobile" else np.array([0.6, 0.6, 1.7])
            pose = np.eye(4)
            pose[:3, 3] = ahead, left, size[2] / 2
            out.append(Object(id=key, kind=kind, moving=False, size=size, pose=pose))
        return out


def drawn(scene: Scene, *, without: str = "", moved=None, frames=FRAMES):
    """What a perfect detector finds in a video that shows this scene, or a changed one, or one that changes from
    frame to frame."""
    kinds = {"Automobile": "car", "Person": "person"}
    seen = {}
    for frame in frames:
        things = moved(frame) if callable(moved) else moved
        shown = scene if things is None else Road(things)
        of = {o.id: o.kind for o in shown.objects(frame)}
        seen[frame] = [
            Detection(kinds[of[key]], 0.9, sight.outline)
            for key, sight in shown.look(frame).items()
            if sight.outline is not None and sight.visible > 0 and key != without
        ]
    return seen


THINGS = {"car": ("Automobile", 15.0, 3.0), "walker": ("Person", 12.0, -4.0), "far": ("Automobile", 25.0, -3.0)}


def test_all_is_well_when_all_is_drawn():
    road = Road(THINGS)
    verdict = judge(road, drawn(road))
    assert {f.object for f in verdict.findings} == set(THINGS)
    assert all(f.drawn == 1 for f in verdict.findings)
    assert verdict.strangers == []
    for f in verdict.findings:
        shift = f.shift(doubt=5)
        assert (shift.right, shift.beyond) == pytest.approx((0, 0), abs=1e-6)


def test_who_is_left_out_is_named():
    road = Road(THINGS)
    verdict = judge(road, drawn(road, without="walker"))
    assert {f.object: f.drawn for f in verdict.findings} == {"car": 1, "far": 1, "walker": 0}


def test_a_shift_is_measured_in_metres():
    road = Road(THINGS)
    verdict = judge(road, drawn(road, moved=THINGS | {"car": ("Automobile", 15.0, 2.5)}))
    [car] = [f for f in verdict.findings if f.object == "car"]
    shift = car.shift(doubt=5)
    assert shift.right == pytest.approx(0.5, abs=0.1)  # half a metre less to the left
    assert shift.beyond == pytest.approx(0, abs=0.2)


def test_doubt_grows_with_distance():
    road = Road(THINGS)
    doubts = {f.object: f.shift(doubt=100).doubt for f in judge(road, drawn(road)).findings}
    assert doubts["car"] < doubts["far"]


def test_a_car_from_nowhere_is_a_stranger():
    road = Road(THINGS)
    verdict = judge(road, drawn(road, moved=THINGS | {"new": ("Automobile", 14.0, -9.0)}))
    assert {s.frame for s in verdict.strangers} == set(FRAMES)
    assert {s.found.kind for s in verdict.strangers} == {"car"}


def test_what_another_object_hides_is_not_asked_about():
    road = Road({"near": ("Automobile", 10.0, 0.0), "behind": ("Automobile", 30.0, 0.0)})
    verdict = judge(road, drawn(road, without="behind"))
    assert [f.object for f in verdict.findings] == ["near"]
    assert Rules().share > 0


def test_a_hidden_car_does_not_take_what_was_seen_of_the_one_before_it():
    behind = {"near": ("Automobile", 15.0, 0.0), "hidden": ("Automobile", 19.0, 0.0)}
    road = Road(behind)
    # The video draws a single car, closer to where the hidden one stands.
    verdict = judge(road, drawn(road, moved={"near": ("Automobile", 18.0, 0.0)}))
    [near] = verdict.findings
    assert near.object == "near" and near.drawn == 1
    assert near.shift().beyond == pytest.approx(3, abs=0.4)


def test_the_one_in_plain_view_comes_before_the_one_half_hidden_behind_it():
    road = Road({"near": ("Automobile", 15.0, 0.0), "behind": ("Automobile", 20.0, 1.2)})
    visible = {key: sight.visible for key, sight in road.look(5).items()}
    assert visible["near"] == 1 and 0.1 < visible["behind"] < Rules().share
    # The video draws a single car between the two, which fits the one behind a little better.
    verdict = judge(road, drawn(road, moved={"one": ("Automobile", 18.0, 0.7)}))
    assert {f.object: f.state for f in verdict.findings} == {"near": "drawn"}


def test_somebody_drawn_half_a_metre_beside_their_place_is_not_missing():
    road = Road(THINGS)
    verdict = judge(road, drawn(road, moved=THINGS | {"walker": ("Person", 12.0, -4.5)}))
    [walker] = [f for f in verdict.findings if f.object == "walker"]
    assert walker.drawn == 1 and walker.shift(doubt=5).right == pytest.approx(0.5, abs=0.1)
    assert verdict.strangers == []


def test_somebody_drawn_much_farther_away_is_somebody_else():
    road = Road(THINGS)
    verdict = judge(road, drawn(road, moved=THINGS | {"walker": ("Person", 24.0, -8.0)}))
    assert {f.object: f.drawn for f in verdict.findings} == {"car": 1, "far": 1, "walker": 0}


PAIR = {"left": ("Person", 12.0, 0.4), "right": ("Person", 12.0, -0.4)}


def test_two_who_were_both_drawn_a_little_to_the_side_are_both_found():
    road = Road(PAIR)
    # The one on the left now stands half in the place of the one on the right.
    moved = {"left": ("Person", 12.0, -0.1), "right": ("Person", 12.0, -0.9)}
    assert [f.drawn for f in judge(road, drawn(road, moved=moved)).findings] == [1, 1]


def test_one_who_was_drawn_stands_for_one_of_two():
    road = Road(PAIR)
    verdict = judge(road, drawn(road, moved={"one": ("Person", 12.0, 0.1)}))
    assert {f.object: f.drawn for f in verdict.findings} == {"left": 1, "right": 0}


def test_nobody_turns_into_their_neighbour_halfway():
    road = Road(PAIR)
    # The only one drawn walks from the place of the left one to that of the right one.
    first, then = (drawn(road, moved={"one": ("Person", 12.0, left)}) for left in (0.15, -0.1))
    seen = {frame: (first if frame < 70 else then)[frame] for frame in FRAMES}
    left, right = judge(road, seen).findings
    assert (left.state, right.state) == ("drawn", "unclear") and left.drawn == 1
    assert right.rival == "left" and left.rival is None


def test_somebody_a_few_steps_from_their_place_is_found_if_they_stay_there():
    road = Road({"walker": ("Person", 12.0, -4.0)})
    beside = drawn(road, moved={"walker": ("Person", 12.0, -5.4)})
    [walker] = judge(road, beside).findings
    assert walker.state == "drawn" and walker.shift(doubt=5).right == pytest.approx(1.4, abs=0.2)
    passing = {frame: found if frame < 40 else [] for frame, found in beside.items()}
    [walker] = judge(road, passing).findings
    assert walker.state == "missing"


def test_what_is_too_faint_to_be_sure_of_is_left_open():
    road = Road({"walker": ("Person", 12.0, -4.0)})
    seen = {frame: [replace(d, score=0.3) for d in found] for frame, found in drawn(road).items()}
    [walker] = judge(road, seen).findings
    assert walker.state == "unclear" and all(look.there is None for look in walker.looks)
    seen[65] = drawn(road)[65]  # one lucky frame is not enough
    assert judge(road, seen).findings[0].state == "unclear"
    seen[75] = drawn(road)[75]  # seen well twice, the others are the same one
    assert judge(road, seen).findings[0].state == "drawn"


def test_nothing_is_said_where_the_second_model_disagrees():
    road = Road({"walker": ("Person", 12.0, -4.0)})
    found, nothing = drawn(road), dict.fromkeys(FRAMES, ())
    for share, there, missing in ((0.4, True, None), (0.02, None, False)):
        filled = {frame: {"walker": share} for frame in FRAMES}
        shown = {frame: [replace(d, shown=share) for d in some] for frame, some in found.items()}
        assert {look.there for look in judge(road, shown, filled=filled).findings[0].looks} == {there}
        assert {look.there for look in judge(road, nothing, filled=filled).findings[0].looks} == {missing}


def test_who_both_models_see_in_some_frames_is_there_in_the_others():
    road = Road({"walker": ("Person", 12.0, -4.0)})
    for confirmed, state in ((1, "unclear"), (3, "drawn")):
        shown = {
            frame: [replace(d, shown=0.4 if i < confirmed else 0.0) for d in found]
            for i, (frame, found) in enumerate(drawn(road).items())
        }
        assert judge(road, shown).findings[0].state == state


EVERY = range(1, 121, 2)


def test_somebody_who_walks_through_the_place_of_another_is_not_them():
    road = Road({"stands": ("Person", 12.0, 0.0)})
    # Somebody crosses the road at a metre and a half a second, right through where the other should stand.
    passing = drawn(road, moved=lambda f: {"walks": ("Person", 12.0, (f - 60) / 16)}, frames=EVERY)
    [stands] = judge(road, passing).findings
    assert not any(look.there for look in stands.looks)
    assert [look.there for look in stands.looks if abs(look.frame - 60) < 6] == [None] * 6
    assert [look.there for look in stands.looks if abs(look.frame - 60) > 40] == [False] * 20


def test_whoever_is_not_seen_for_a_moment_is_neither_there_nor_missing():
    road = Road({"walker": ("Person", 12.0, -4.0)})
    seen = drawn(road, frames=EVERY)
    for frame in range(41, 47, 2):
        seen[frame] = []
    [walker] = judge(road, seen).findings
    assert [look.frame for look in walker.looks if look.there is None] == [41, 43, 45]
    assert walker.state == "drawn"


def test_two_figures_seen_at_the_same_time_are_not_the_same_one():
    road = Road({"walker": ("Person", 12.0, -4.0)})
    # Something faint flickers in the place, and somebody stands two steps beside it all the time.
    seen = drawn(road, moved={"walker": ("Person", 12.0, -5.6)}, frames=EVERY)
    place = {frame: found[0].box for frame, found in drawn(road, frames=EVERY).items()}
    beside = {frame: found[0].box for frame, found in seen.items()}
    for frame in EVERY:
        if frame % 5 == 0:
            seen[frame] = [*seen[frame], Detection("person", 0.3, place[frame])]
    [walker] = judge(road, seen).findings
    assert walker.state == "drawn"
    assert all((look.found.box == beside[look.frame]).all() for look in walker.looks)


def test_a_rider_and_what_they_ride_are_one():
    road = Road({"rider": ("Rider", 12.0, -4.0)})
    seen = {}
    for frame in FRAMES:
        left, top, right, bottom = road.look(frame)["rider"].outline
        middle = (top + bottom) / 2
        seen[frame] = [
            Detection("person", 0.9, np.array([left, top, right, middle])),
            Detection("bicycle", 0.6, np.array([left, middle, right, bottom])),
        ]
    [rider] = judge(road, seen).findings
    assert rider.state == "drawn"
    assert all(look.found.box == pytest.approx(look.outline) and look.found.score == 0.9 for look in rider.looks)


def test_who_is_in_plain_view_for_a_second_is_asked_about():
    road = Road({"walker": ("Person", 12.0, -4.0)})
    for frames, asked in (
        (range(1, 29, 2), 0),
        (range(1, 31, 2), 1),
        (range(5, 25, 10), 0),
        (range(5, 35, 10), 1),
    ):
        assert len(judge(road, drawn(road, frames=frames)).findings) == asked


@pytest.mark.parametrize(
    ("looks", "state"),
    [
        ("++++++++", "drawn"),
        ("+++???", "drawn"),
        ("+++-", "drawn"),
        ("++--", "at times"),
        ("+------", "at times"),
        ("+-------", "missing"),
        ("---?", "missing"),
        ("--??", "unclear"),
        ("+????", "unclear"),
        ("+-???", "unclear"),
    ],
)
def test_a_verdict_needs_most_of_the_looks(looks: str, state: str):
    known = {"+": Detection("person", 0.9, np.zeros(4)), "-": None, "?": None}
    every = [Look(i, np.zeros(4), 10, known[c], None, clear=c != "?") for i, c in enumerate(looks)]
    assert Finding("walker", "Person", every).state == state


def test_the_legs_of_somebody_are_not_somebody_else():
    road = Road(PAIR)
    seen = drawn(road, moved={"one": ("Person", 12.0, 0.2)})
    for frame, [whole] in seen.items():
        left, top, right, bottom = whole.box
        legs = np.array([left + (right - left) / 3, top + (bottom - top) / 3, right + (right - left) / 3, bottom])
        seen[frame] = [whole, Detection("person", 0.4, legs)]
    assert {f.object: f.drawn for f in judge(road, seen).findings} == {"left": 1, "right": 0}


def test_the_cheapest_pairs_are_found():
    from scipy.optimize import linear_sum_assignment

    rng = np.random.default_rng(0)
    for _ in range(300):
        rows, extra = rng.integers(1, 9), rng.integers(0, 12)
        cost = rng.random((rows, extra + rows))
        cost[:, :extra][rng.random((rows, extra)) < rng.random()] = np.inf
        chosen = _cheapest(cost)
        assert len(set(chosen)) == rows
        best = cost[linear_sum_assignment(np.where(np.isinf(cost), 1e6, cost))].sum()
        assert cost[np.arange(rows), chosen].sum() == pytest.approx(best)
