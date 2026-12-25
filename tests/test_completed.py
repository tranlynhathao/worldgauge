"""Whether those who were put back into the videos are counted, and nobody else."""

from pathlib import Path

import pytest

STREETS = [{"name": "lane", "clip": "a_1", "chunk": 0}, {"name": "square", "clip": "b", "chunk": 1}]


def row(one, state, looks=(), *, clip="a_12_34", chunk=0, kind="Person", **more):
    looks = [[2 * k + 1, there] for k, there in enumerate(looks)]
    return {"clip": clip, "chunk": chunk, "weather": "Rainy", "object": one, "kind": kind, "state": state} | {
        "looks": looks,
        **more,
    }


@pytest.fixture
def completed(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "rebuild")
    from completed import completed

    return completed


def test_only_those_who_were_put_back_count(completed):
    before = [
        row("gone", "missing"),
        row("there", "drawn"),
        row("one of two", "unclear", rival="there"),
        row("hidden", "unclear", rival="gone"),
        row("car", "missing", kind="Automobile"),
        {"clip": "a_12_34", "chunk": 0, "weather": "Rainy", "stranger": "Person"},
        row("far", "missing", clip="b_5", chunk=1, kind="Rider"),
    ]
    after = [
        row("gone", "drawn", [True, True, None, False]),
        row("there", "drawn", [True]),
        row("one of two", "missing", [False, False]),
        row("hidden", "drawn", [True]),
        row("car", "missing", [False]),
        {"clip": "a_12_34", "chunk": 0, "weather": "Rainy", "stranger": "Person"},
        row("far", "at times", [True, False], clip="b_5", chunk=1, kind="Rider"),
        row("far", "drawn", [True], clip="b_5", chunk=0, kind="Rider"),  # another part of the drive
    ]
    assert completed(STREETS, before, after) == {
        "lane": {"Rainy": {"gone": ["drawn", 2, 4], "one of two": ["missing", 0, 2]}},
        "square": {"Rainy": {"far": ["at times", 1, 2]}},
    }
