"""What the viewer gets to know of a road user: what the LiDAR measured, and one moment in every weather."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from test_judge import FRAMES, THINGS, Road

from worldgauge import stage
from worldgauge.archive import Entry, save_index
from worldgauge.cli import _plan
from worldgauge.cosmos import Store
from worldgauge.lidar import Sweep
from worldgauge.scene import HEIGHT, WIDTH, Object


class Walk(Road):
    """Whoever is on foot walks to the left, a metre and a half a second."""

    chunk = 0

    def objects(self, frame: int) -> list[Object]:
        things = super().objects(frame)
        for thing in things:
            if thing.kind == "Person":
                thing.pose[1, 3] += frame / 16
        return things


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


def sweep(road: Road, frame: int, key: str) -> Sweep:
    """The LiDAR hits somebody all over their height, and a wall that is far behind them."""
    [thing] = [o for o in road.objects(frame) if o.id == key]
    up = np.linspace(-0.4, 0.45, 40)
    body = np.array([(-0.1, y, z * thing.size[2]) for y in np.linspace(-0.15, 0.15, 9) for z in up])
    eye = road.camera_pose(frame)
    wall = np.array([(x, y, 40.0) for x in np.linspace(-30, 30, 200) for y in np.linspace(-9, 3, 40)])
    points = np.r_[body @ thing.pose[:3, :3].T + thing.pose[:3, 3], wall @ eye[:3, :3].T + eye[:3, 3]]
    return Sweep(frame, eye[:3, 3], points, np.full(len(points), 0.4))


def test_the_row_shows_what_was_measured_and_then_every_video(tmp_path):
    colours, videos = [(200, 30, 30), (30, 30, 200)], [tmp_path / "a.mp4", tmp_path / "b.mp4"]
    for colour, video in zip(colours, videos, strict=True):
        stage.film([np.full((HEIGHT, WIDTH, 3), colour, np.uint8)] * 121, video)
    road, asked = Walk(THINGS), {"walker": {"Rainy": verdict("missing", 5), "Sunny": verdict("drawn", 5)}}
    sweeps = [sweep(road, frame, "walker") for frame in range(0, 121, 3)]
    made = stage._moments(road, sweeps, videos, asked, ["car", "walker"], tmp_path)
    row = np.asarray(Image.open(tmp_path / "1.webp").convert("RGB")).astype(int)
    assert row.shape == (480, 720, 3)
    assert np.abs(row[240, [360, 600]] - colours).max() < 12
    left, top, right, bottom = made["walker"]["box"]
    assert 0 < left < right < 1 and 0 < top < bottom < 1
    assert (left + right) / 2 == pytest.approx(0.5, abs=0.01)
    light = row[:, :240].min(-1)
    inside = light[round(480 * top) : round(480 * bottom), round(240 * left) : round(240 * right)]
    assert (inside > 150).mean() > 0.2 and (light > 150).sum() == (inside > 150).sum()
    assert 40 < light[: round(480 * top) - 12].max() < 120  # and what is behind them is dim


def test_somebody_who_moved_since_the_sweep_is_shown_where_they_are_now():
    road, part = Walk(THINGS), np.array([700, 150, 900, 550.0])

    def middle(taken: int, frame: int) -> np.ndarray:
        picture = stage.portrait(road, [sweep(road, taken, "walker")], "walker", frame, part)
        return np.argwhere(np.asarray(picture).min(-1) > 150).mean(0)

    assert middle(3, 6) == pytest.approx(middle(6, 6), abs=2)
    assert np.abs(middle(3, 3) - middle(6, 6)).max() > 8  # as they do walk


def test_the_points_on_people_stay_with_their_sweep():
    road, ids = Walk(THINGS), ["car", "walker"]
    sweeps = [sweep(road, frame, key) for frame in (3, 6) for key in ids]
    made = stage._cloud(road, ids, sweeps, {"walker"})
    parts = [tuple(part[:2]) for part in made.about["parts"]]
    assert parts == [(1, -1), (2, 3), (2, 6)]
    assert sum(n for *_, n in made.about["parts"]) == len(made.cloud) == made.about["count"]
    rows = np.repeat([row for row, _, _ in made.about["parts"]], [n for *_, n in made.about["parts"]])
    assert (made.cloud["object"] == rows).all()
    assert made.hits["walker"][3] == 360


def test_the_plan_is_the_one_of_this_half_of_the_clip(tmp_path):
    names = [f"hdmap/{clip}_{chunk}.mp4" for clip in ("a_1_2", "b_1_2") for chunk in (0, 1)]
    save_index((Entry(name, 1, 0, 0, 0) for name in names), tmp_path / "plans.csv.gz")
    (tmp_path / "condition").mkdir()
    for name in names:
        (tmp_path / "condition" / name.removeprefix("hdmap/")).write_text(name)
    asked = (
        SimpleNamespace(plans=tmp_path / "plans.csv.gz"),
        Store(tmp_path),
        SimpleNamespace(clip="b_1_2", chunk=1),
    )
    assert _plan(*asked).read_text() == "hdmap/b_1_2_1.mp4"
