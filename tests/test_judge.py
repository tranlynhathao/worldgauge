"""The judge on a scene made by hand: a road along the camera's axis with cars on it."""

import numpy as np
import pytest

from worldgauge.detect import Detection
from worldgauge.judge import Rules, judge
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


def drawn(scene: Scene, *, without: str = "", moved: dict[str, tuple[str, float, float]] | None = None):
    """What a perfect detector finds in a video that shows this scene, or a changed one."""
    shown = Road(moved) if moved else scene
    kinds = {"Automobile": "car", "Person": "person"}
    seen = {}
    for frame in FRAMES:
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
