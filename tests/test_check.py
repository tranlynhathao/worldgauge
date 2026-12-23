import numpy as np
import pytest

from worldgauge.check import Case, draw, estimate
from worldgauge.cosmos import Video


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


def test_unsure_answers_are_counted_and_left_out():
    cases, there = _cases(np.random.default_rng(5))
    checked = [(c, "yes" if there[c] else "no") for c in draw(cases, 100, 0, 0, seed=6)]
    unsure = [(c, "unsure") for c, _ in checked[:7]]
    assert estimate(cases, unsure + checked[7:], people=True).unsure == 7
