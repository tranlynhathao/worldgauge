"""Decoys in a scene made by hand, and what the judge says of them."""

import numpy as np
import pytest
from test_judge import FRAMES, THINGS, Road, drawn

from worldgauge import decoy
from worldgauge.judge import judge

CROWD = THINGS | {"parked": ("Automobile", 21.0, 8.0), "other": ("Person", 14.5, -4.0)}


def among(things: dict, seed: int = 0) -> decoy.Decoyed:
    return decoy.among(Road(things), FRAMES, np.random.default_rng(seed))


def test_a_decoy_stands_where_nobody_does():
    for seed in range(20):
        made = among(CROWD, seed)
        assert made.steps.keys() <= CROWD.keys() and len(made.steps) >= 3
        things = made.objects(5)
        for one in things:
            for other in things:
                if one.id < other.id and decoy.MARK in one.id + other.id:
                    gap = np.abs(one.pose[:2, 3] - other.pose[:2, 3]) - (one.size + other.size)[:2] / 2
                    assert gap.max() >= decoy.SPACE - 1e-9


def test_a_decoy_goes_the_way_of_its_original():
    road = Road(THINGS)
    made = decoy.Decoyed(road, {"walker": (3.0, 1.5)})
    [walker] = [o for o in road.objects(5) if o.id == "walker"]
    [copy] = [o for o in made.objects(5) if o.id == decoy.MARK + "walker"]
    assert copy.kind == walker.kind and (copy.size == walker.size).all()
    assert copy.pose[:3, 3] - walker.pose[:3, 3] == pytest.approx((3, 1.5, 0))


def test_decoys_hide_nobody():
    road = Road(THINGS)
    before = decoy.Decoyed(road, {"walker": (-4.0, 0.0), "car": (-6.0, 0.0)})
    sights = before.look(5)
    for key, sight in road.look(5).items():
        assert sights[key].visible == sight.visible
    assert all((before.boxes(5)[key] == place).all() for key, place in road.boxes(5).items())
    assert decoy.MARK + "walker" in sights and decoy.MARK + "walker" in before.boxes(5)


def test_the_judge_is_not_fooled_by_decoys_in_a_perfect_video():
    for seed in range(10):
        made = among(CROWD, seed)
        states = {f.object: f.state for f in judge(made, drawn(Road(CROWD))).findings}
        assert all(states[key] == "drawn" for key in CROWD)
        assert not any(state == "drawn" for key, state in states.items() if key.startswith(decoy.MARK))


def test_somebody_who_stands_in_for_a_decoy_fools_the_judge():
    made = decoy.Decoyed(Road(THINGS), {"walker": (5.0, 0.0)})
    seen = drawn(Road(THINGS | {"invented": ("Person", 17.0, -4.0)}))
    assert {f.object: f.state for f in judge(made, seen).findings}[decoy.MARK + "walker"] == "drawn"


def test_the_report_tells_how_many_finds_are_wrong():
    def rows(kind: str, **states: int) -> list[dict]:
        names = [state.replace("_", " ") for state, count in states.items() for _ in range(count)]
        where = [{"clip": f"drive{i % 3}_0", "chunk": 0, "weather": "Sunny"} for i in range(len(names))]
        return [
            w | {"object": str(i), "kind": kind, "state": s}
            for i, (w, s) in enumerate(zip(where, names, strict=True))
        ]

    decoys = rows("Person", drawn=2, missing=80, unclear=18) + rows("Automobile", unclear=9)
    told = decoy.report(decoys, [*rows("Rider", drawn=100, missing=40), {"stranger": "car"}])
    assert told["people"]["called drawn"][0] == 0.02
    assert told["people"]["called drawn"][1] <= 0.02 <= told["people"]["called drawn"][2]
    # Forty are missing and one in eighty of those who are is called missing for every two called drawn.
    assert told["people"]["wrong among the drawn"] == pytest.approx(40 * 2 / 80 / 100)
    assert told["vehicles"]["called drawn"][0] == 0 and "wrong among the drawn" not in told["vehicles"]
