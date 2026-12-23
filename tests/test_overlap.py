import numpy as np
import pytest

from worldgauge.overlap import score

pytest.importorskip("scipy")

_ROAD, _PERSON, _CAR = 0, 11, 13


def _box(top: int, bottom: int, left: int, right: int) -> np.ndarray:
    box = np.zeros((40, 60), bool)
    box[top:bottom, left:right] = True
    return box


def test_a_vehicle_counts_by_how_much_of_its_box_is_filled():
    classes = np.full((40, 60), _ROAD)
    classes[10:20, 10:20] = _CAR
    assert score(classes, _box(10, 20, 10, 30), "Automobile") == pytest.approx(0.5)
    assert score(classes, _box(30, 35, 10, 30), "Automobile") == 0


def test_a_person_counts_by_how_much_of_the_patches_lies_in_the_box():
    classes = np.full((40, 60), _ROAD)
    classes[10:20, 10:14] = _PERSON
    classes[10:20, 40:44] = _PERSON  # someone else, who does not touch the box
    assert score(classes, _box(5, 25, 8, 20), "Person") == 1
    assert score(classes, _box(5, 25, 12, 20), "Person") == pytest.approx(0.5)
    assert score(classes, _box(5, 25, 20, 30), "Person") == 0
    assert score(classes, _box(5, 25, 8, 20), "Rider") == 0


def test_a_box_that_is_hidden_altogether_scores_nothing():
    assert score(np.full((40, 60), _CAR), np.zeros((40, 60), bool), "Automobile") == 0
