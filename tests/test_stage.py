"""The pictures of a road user at the same moment in every weather."""

import numpy as np
import pytest
from PIL import Image
from test_judge import FRAMES, THINGS, Road

from worldgauge import stage
from worldgauge.scene import HEIGHT, WIDTH


def verdict(state: str, *otherwise: int, box: list[float] | None = None) -> dict:
    """What `judge` says of somebody who was found in every frame or in none, but for a few."""
    looks = [[frame, (state == "drawn") is not (frame in otherwise)] for frame in FRAMES]
    return {
        "state": state,
        "looks": looks,
        "boxes": [(box or [0, 0, 0, 0]) if there else None for _, there in looks],
    }


def test_the_moment_is_one_in_which_the_verdicts_hold():
    frame, *_ = stage.moment(Road(THINGS), "walker", [verdict("drawn", 5, 15), verdict("missing", 25)])
    assert frame == 35


def test_the_picture_has_room_for_whoever_was_found_beside_their_place():
    _, outline, part = stage.moment(Road(THINGS), "walker", [verdict("drawn", box=[-1, 0, -1, 0])])
    high = outline[3] - outline[1]
    assert part[0] < outline[0] - high and part[2] > outline[2]
    assert part[2] - part[0] == pytest.approx((part[3] - part[1]) / 2)


def test_the_picture_stays_inside_the_video():
    road = Road({"walker": ("Person", 4.0, 5.2)})
    _, outline, part = stage.moment(road, "walker", [verdict("missing")])
    assert outline[0] < 40 and part[0] >= 0 and part[1] >= 0 and part[2] <= WIDTH and part[3] <= HEIGHT


def test_every_weather_is_a_picture_in_the_row(tmp_path):
    colours, videos = [(200, 30, 30), (30, 30, 200)], [tmp_path / "a.mp4", tmp_path / "b.mp4"]
    for colour, video in zip(colours, videos, strict=True):
        stage.film([np.full((HEIGHT, WIDTH, 3), colour, np.uint8)] * 6, video)
    asked = {"walker": {"Rainy": verdict("missing"), "Sunny": verdict("drawn")}}
    made = stage._moments(Road(THINGS), videos, asked, ["car", "walker"], tmp_path)
    row = np.asarray(Image.open(tmp_path / "1.webp").convert("RGB")).astype(int)
    assert row.shape == (240, 240, 3)
    assert np.abs(row[120, [60, 180]] - colours).max() < 12
    left, top, right, bottom = made["walker"]["box"]
    assert 0 < left < right < 1 and 0 < top < bottom < 1
    assert (left + right) / 2 == pytest.approx(0.5, abs=0.01)
