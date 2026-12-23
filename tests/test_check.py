import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from worldgauge.check import Case, compare, draw, estimate, in_the_open, report
from worldgauge.cosmos import Store, Video


def _cases(rng, clips=60, per_clip=40):
    """Looks of which 40 % show the person; the detector finds 70 % of those and imagines 2 % of the others."""
    cases, there = [], {}
    for clip in range(clips):
        for frame in range(per_clip):
            real = rng.random() < 0.4
            found = bool(rng.random() < (0.7 if real else 0.02))
            case = Case(Video(f"clip{clip}", 0, "Sunny"), "1", "Person", frame, found)
            cases.append(case)
            there[case] = real
    return cases, there


def test_cases_are_drawn_from_both_groups_and_some_come_twice():
    cases, _ = _cases(np.random.default_rng(1))
    drawn = draw(cases, people=100, vehicles=50, twice=10, seed=3)
    assert len(drawn) == 110 and len(set(drawn)) == 100
    assert sum(c.found for c in set(drawn)) == 50
    assert drawn == draw(cases, people=100, vehicles=50, twice=10, seed=3)
    places = {}
    for i, case in enumerate(drawn):
        places.setdefault(case, []).append(i)
    assert all(first < 50 <= second for first, second in (p for p in places.values() if len(p) == 2))


def test_the_estimate_corrects_for_what_the_detector_misses():
    cases, there = _cases(np.random.default_rng(2))
    checked = [(c, "yes" if there[c] else "no") for c in draw(cases, 600, 0, 0, seed=4)]
    truth = np.mean(list(there.values()))
    result = estimate(cases, checked, people=True)
    assert result.drawn.value == pytest.approx(truth, abs=0.05)
    assert result.drawn.low < truth < result.drawn.high
    assert result.noticed.value == pytest.approx(0.7, abs=0.07)
    # The detector alone would have said much less.
    assert np.mean([c.found for c in cases]) < result.drawn.low


def test_two_ways_are_compared_by_the_looks_they_stand_for():
    rng = np.random.default_rng(9)
    cases, there = _cases(rng, clips=100, per_clip=60)
    checked = [(c, "yes" if there[c] else "no") for c in draw(cases, 1500, 0, 0, seed=10)]
    # The other way finds 90 % of what is there and imagines 10 % of the rest, whatever the detector says.
    other = {c: bool(rng.random() < (0.9 if there[c] else 0.1)) for c in cases}
    said = {"other": other, "detector": {c: c.found for c in cases}}
    result = compare(cases, checked, said, people=True)
    truth = {way: np.mean([answers[c] == there[c] for c in cases]) for way, answers in said.items()}
    assert result["other"]["noticed"].value == pytest.approx(0.9, abs=0.04)
    assert result["detector"]["noticed"].value == pytest.approx(0.7, abs=0.05)
    assert result["detector"]["right"].value > result["other"]["right"].value
    for way in said:
        assert result[way]["agreed"].value == pytest.approx(truth[way], abs=0.04)
    assert (
        result["detector"]["better"].low < truth["detector"] - truth["other"] < result["detector"]["better"].high
    )


def test_unsure_answers_are_counted_and_left_out():
    cases, there = _cases(np.random.default_rng(5))
    checked = [(c, "yes" if there[c] else "no") for c in draw(cases, 100, 0, 0, seed=6)]
    unsure = [(c, "unsure") for c, _ in checked[:7]]
    assert estimate(cases, unsure + checked[7:], people=True).unsure == 7


def test_one_that_stands_beside_its_place_is_counted_only_when_asked_for():
    cases, there = _cases(np.random.default_rng(7))
    checked = [(c, "yes" if there[c] else "beside") for c in draw(cases, 100, 0, 0, seed=8)]
    assert estimate(cases, checked, people=True).drawn.value < 0.6
    assert estimate(cases, checked, people=True, counted=("yes", "beside")).drawn.value == 1


def test_the_report_uses_the_first_answer_and_compares_it_with_the_second():
    cases, there = _cases(np.random.default_rng(9))
    drawn = draw(cases, 100, 0, 10, seed=10)
    numbered = {f"{i:03}": c for i, c in enumerate(drawn)}
    answers, seen = {}, set()
    for number, case in numbered.items():
        answers[number] = "unsure" if case in seen else "yes" if there[case] else "no"
        seen.add(case)
    vehicles = [Case(Video("clip0", 0, "Sunny"), "2", "Automobile", f, True) for f in range(4)]
    numbered |= {f"v{i}": c for i, c in enumerate(vehicles)}
    answers |= dict.fromkeys(("v0", "v1", "v2", "v3"), "yes")
    result = report(cases + vehicles, numbered, answers)
    assert (result["judged"], result["twice"], result["same"]) == (104, 10, 0)
    assert result["vehicles"]["found"] == 1
    assert result["people"]["in place"]["drawn"][0] == estimate(
        cases, [(c, "yes" if there[c] else "no") for c in set(drawn)], people=True
    ).drawn.value.__round__(3)


def test_only_what_stood_close_and_in_plain_view_is_kept():
    row = {"clip": "a", "chunk": 0, "weather": "Rainy", "kind": "Person", "looks": [[5, True], [15, False]]}
    judged = [
        row | {"object": "near", "metres": 12.0},
        row | {"object": "far", "metres": 50.0},
        {"stranger": "car"},
    ]
    beams = {"clip": "a", "chunk": 0, "towards": 100}
    witness = [beams | {"object": o, "frame": 5, "before": 20} for o in ("near", "far")]
    witness += [beams | {"object": "near", "frame": 15, "before": 60}]
    assert in_the_open(judged, witness, 30) == {Case(Video("a", 0, "Rainy"), "near", "Person", 5, True)}


def test_a_file_that_many_want_is_fetched_once(tmp_path):
    store, fetched = Store(tmp_path), []

    def fetch():
        fetched.append(1)
        time.sleep(0.05)
        return b"labels"

    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(lambda _: store._kept("pose/clip.tar", fetch), range(8)))
    assert len(fetched) == 1 and all(p.read_bytes() == b"labels" for p in paths)
