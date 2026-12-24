"""Following road users from frame to frame."""

import numpy as np

from worldgauge.detect import Detection
from worldgauge.track import LOST, follow

FRAMES = range(1, 121, 2)


def person(x: float, score: float = 0.9, kind: str = "person") -> Detection:
    return Detection(kind, score, np.array([x, 300.0, x + 20, 350.0]))


def test_somebody_who_walks_keeps_their_number():
    # At eight pixels a frame an outline does not touch the last one, but it is where the last steps lead.
    found = [[person(100 + 0.15 * f * f)] for f in range(1, 60, 2)]
    assert {int(n) for [n] in follow(range(1, 60, 2), found)} == {0}


def test_two_who_stand_side_by_side_are_told_apart():
    found = [[person(100), person(130)] if f % 4 == 1 else [person(130), person(100)] for f in FRAMES]
    left, right = follow(FRAMES, found)[0]
    assert left != right
    for f, numbers in zip(FRAMES, follow(FRAMES, found), strict=True):
        assert list(numbers) == ([left, right] if f % 4 == 1 else [right, left])


def test_nobody_is_followed_through_a_meeting_of_two():
    # One walks through the other, and nothing tells which of them comes out on which side.
    numbers = follow(FRAMES, [[person(300 + 2 * (f - 60)), person(300 - 2 * (f - 60))] for f in FRAMES])
    assert not {*numbers[0].tolist()} & {*numbers[-1].tolist()}


def test_who_is_seen_faintly_for_a_while_is_still_the_same():
    found = [[person(100, 0.3 if 40 < f < 60 else 0.9)] for f in FRAMES]
    assert {int(n) for [n] in follow(FRAMES, found)} == {0}


def test_whoever_comes_back_much_later_is_somebody_else():
    for gap, same in ((LOST - 2, True), (LOST + 2, False)):
        found = [[] if 41 <= f < 41 + gap else [person(100)] for f in FRAMES]
        numbers = [int(n[0]) for n in follow(FRAMES, found) if len(n)]
        assert (numbers[0] == numbers[-1]) is same


def test_a_person_does_not_turn_into_a_car():
    first, second = follow((1, 3), [[person(100)], [person(100, kind="car")]])
    assert first[0] != second[0]
