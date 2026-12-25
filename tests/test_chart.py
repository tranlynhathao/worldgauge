"""The street from above: the lines of a map as triangles, what stands still, and the files of the viewer."""

import base64
import io
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pytest
from test_judge import Road
from test_viewer import said

from worldgauge import chart
from worldgauge.lidar import Sweep, still

READ = """
import { readFileSync } from 'node:fs';
const { Chart } = await import(process.argv[1]);
const { about, bytes, origin, way, asked } = JSON.parse(readFileSync(0, 'utf8'));
const gl = new Proxy({}, { get: (_, name) => name === 'getExtension' ? () => null : () => ({}) });
const chart = new Chart({ gl, programs: {}, program: () => ({}), texture: () => ({}) });
chart.load(about, Uint8Array.from(Buffer.from(bytes, 'base64')).buffer, { width: 8, height: 8 }, origin, way,
  new ArrayBuffer(0), { low: [0, 0, 0], step: 1 });
chart.begin(); chart.band([[0, 0], [10, 0]], 2, [1, 1, 1, 1]); chart.arc([5, 0], 1, 2, 0, 2*Math.PI, [1, 0, 0, 1]);
console.log(JSON.stringify({ heights: asked.map(p => chart.ground(...p)), flat: chart.flat, points: chart.points,
  parts: chart.parts, standing: chart.standing.map(p => p.kind) }));
"""


def area(triangles: np.ndarray) -> float:
    a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    return float(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2)


def line(*places: tuple[float, float]) -> np.ndarray:
    return np.array([[*place, 0.0] for place in places])


def tar(*labels: dict) -> bytes:
    """A file of the map, as the dataset has them."""
    raw, out = (
        json.dumps({"labels": [{"labelData": {"shape3d": label}} for label in labels]}).encode(),
        io.BytesIO(),
    )
    with tarfile.open(fileobj=out, mode="w") as files:
        (info := tarfile.TarInfo("clip.json")).size = len(raw)
        files.addfile(info, io.BytesIO(raw))
    return out.getvalue()


def test_a_line_is_as_wide_as_it_should_be_even_where_it_bends():
    assert area(chart.ribbon(line((0, 0), (4, 0), (10, 0)), 0.2)) == pytest.approx(2)
    bent = chart.ribbon(line((0, 0), (10, 0), (10, 10)), 0.2)
    assert area(bent) == pytest.approx(20 * 0.2, rel=0.01)
    aside = chart.ribbon(line((0, 0), (10, 0)), 0.2, 1.5)
    assert aside[..., 1].min() == pytest.approx(1.4) and aside[..., 1].max() == pytest.approx(1.6)
    assert len(chart.ribbon(line((3, 3), (3, 3)), 0.2)) == 0


def test_what_lies_between_two_lines_with_other_corners():
    left, right = line((0, 3), (10, 3)), line((0, 0), (2, 0), (3, 0), (10, 0))
    assert area(chart.strip(left, right)) == pytest.approx(30)


def test_a_broken_line_has_its_gaps():
    parts = list(chart.dashes(line((0, 0), (5, 0), (24, 0)), 3, 9))
    assert [(p[0, 0], p[-1, 0]) for p in parts] == [(4.5, 7.5), (16.5, 19.5)]
    assert [len(p) for p in parts] == [3, 2]  # the corner of the line at 5 m is still there


@pytest.mark.parametrize("turn", [0.0, 0.7, 2.2])
def test_the_bars_of_a_crossing_lie_across_the_way_of_the_people(turn):
    c, s = np.cos(turn), np.sin(turn)
    outline = np.array([[0, 0], [12, 0], [12, 4], [0, 4], [0, 0]]) @ np.array([[c, s], [-s, c]])
    bars = chart.zebra(np.c_[outline, np.zeros(5)])
    assert area(bars) == pytest.approx(10 * 0.6 * 4)
    back = bars[..., :2] @ np.array([[c, -s], [s, c]])
    assert np.ptp(back[..., 0], axis=1).max() < 0.61 and np.ptp(back[..., 1], axis=1).max() == pytest.approx(4)


def test_a_painted_line_changes_along_its_way():
    def said_of(name: str, values: list[str]) -> dict:
        return {"name": name, "enumsList": {"enumsList": values}}

    colours = said_of("colors", ["WHITE", "WHITE", "YELLOW", "YELLOW", "YELLOW"])
    styles = said_of("styles", ["SOLID_SINGLE", "SOLID_SINGLE", "SOLID_GROUP", "VIRTUAL", "VIRTUAL"])
    places = {"vertices": [[x, 0, 0] for x in (0, 5, 10, 15, 20)]}
    label = {"attributes": [colours, styles, {"name": "width", "text": 0.1}], "polyline3d": places}
    pieces = list(chart.drawn("lanelines", tar(label)))
    assert [kind for kind, _ in pieces] == ["white", "yellow", "yellow"]
    assert [round(area(piece), 3) for _, piece in pieces] == [1.0, 0.5, 0.5]  # two lines beside each other
    assert max(piece[..., 0].max() for _, piece in pieces) == pytest.approx(15)


def test_what_moves_or_belongs_to_the_car_is_left_out():
    scene = Road({"car": ("Automobile", 12, 3)})
    scene.chunk = 1
    places = np.array([[12, 3, 0.8], [12, 3, 4.0], [12, 6, 0.8], [0.5, 0.4, 0.3], [30, -8, 2.0]])
    kept = still(Sweep(121, np.array([0, 0, 2.0]), places, np.full(5, 0.3)), scene)
    np.testing.assert_allclose(kept[:, :3], places[[1, 2, 4]])
    np.testing.assert_allclose(kept[:, 4], np.linalg.norm(places[[1, 2, 4]] - [0, 0, 2], axis=1))


def test_somebody_without_a_label_who_passes_by_is_left_out():
    wall = np.stack([np.linspace(0, 20, 200), np.full(200, 6.1), np.full(200, 1.1)], 1)
    walker = [np.array([[2.1 + 1.5 * i, 3.1, 1.1], [2.1 + 1.5 * i, 3.1, 1.3]]) for i in range(8)]
    away = [np.array([[10.0 + i, 40.0, 1.0]]) for i in range(8)]  # too far away to tell
    every = [np.concatenate([wall, w, a]) for w, a in zip(walker, away, strict=True)]
    points, sweep = np.concatenate(every), np.repeat(np.arange(8), [len(p) for p in every])
    kept = points[chart.lasting(points, sweep, np.zeros((2, 2)) + [[0], [20]] * np.array([1, 0]))]
    assert (kept[:, 1] == 3.1).sum() == 0 and (kept[:, 1] == 40).sum() == 8 and (kept[:, 1] == 6.1).sum() == 1600


class Maps:
    """A road along x that climbs by one metre in twenty, with a lane, a stop sign and nothing else."""

    def label(self, kind: str, clip: str) -> bytes:
        def on(x: float, y: float, up: float = 0) -> list[float]:
            return [x, y, x / 20 + up]

        if kind == "3d_lanes":
            sides = [{"vertices": [on(x, y) for x in (0, 30)]} for y in (2, -2)]
            return tar({"polylines3d": {"polylines": sides}})
        if kind == "3d_traffic_signs":
            corners = [on(20 + x, 5 + y, 2 + z) for x in (0, 0.1) for y in (0, 0.6) for z in (0, 0.6)]
            stop = {"name": "sign_class", "text": "R1_STOP"}
            return tar({"attributes": [stop], "cuboid3d": {"vertices": corners}})
        return tar()


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    scene, folder = Road({}), tmp_path_factory.mktemp("chart")
    scene.clip, scene.chunk = "clip", 0
    x, y = (g.ravel() for g in np.meshgrid(np.arange(-30, 40, 0.2), np.arange(-20, 20, 0.2)))
    road = np.c_[x, y, x / 20, np.where(np.abs(y) < 0.3, 0.8, 0.05), np.hypot(x, y)]
    side, up = (g.ravel() for g in np.meshgrid(np.arange(-20, 30, 0.1), np.arange(0.5, 5, 0.1)))
    wall = np.c_[side, np.full(len(side), 12.0), side / 20 + up, np.full(len(side), 0.2), np.hypot(side, 12)]
    about = chart.write(scene, Maps(), [np.concatenate([road, wall])] * 4, folder)
    return about, folder


def test_the_files_hold_the_map_the_road_and_the_walls(written):
    from PIL import Image

    about, folder = written
    corners, (columns, rows) = sum(about["corners"].values()), about["ground"]["size"]
    raw, every = np.frombuffer((folder / "map.bin").read_bytes(), "<u2"), sum(n for n, _ in about["points"])
    assert len(raw) == 4 * (corners + every) + columns * rows
    assert about["corners"] == {"lane": 6, "stop sign": 30}
    places = raw[: 4 * (corners + every)].reshape(-1, 4)[:, :3] * about["step"] + about["low"]
    wall = places[corners:]
    assert np.abs(wall[:, 1] - 12).max() < 0.01 and np.ptp(wall[:, 0]) > 49
    assert 1000 < len(wall) == len(np.unique(wall, axis=0))
    (none, _), (near, close), (rest, apart) = about["points"]  # the wall stands 12 m from the way
    assert none == 0 and near > 2 * rest and close < apart
    assert (
        np.hypot(*np.moveaxis(wall[:near, :2] - [0, 0], -1, 0)).max()
        < 18.1
        < 1 + np.hypot(*wall[near:, :2].T).min()
    )
    heights = raw[-columns * rows :].reshape(rows, columns) * about["step"] + about["low"][2]
    across = about["ground"]["low"][0] + np.arange(columns) + 0.5
    inner = (across > -25) & (across < 35)
    row = int(0 - about["ground"]["low"][1])
    np.testing.assert_allclose(heights[row, inner], across[inner] / 20, atol=0.06)
    seen = np.asarray(Image.open(folder / "road.webp").convert("RGBA")).astype(float)
    assert seen.shape == (rows * chart.FINE, columns * chart.FINE, 4)
    at = [int((v - low) * chart.FINE) for v, low in zip((10.0, 0.0), about["ground"]["low"], strict=True)]
    line, beside = seen[at[1], at[0]], seen[at[1] + 3 * chart.FINE, at[0]]
    assert line[3] > 200 and beside[3] > 200 and line[0] > 2.5 * beside[0]
    assert seen[2, 2, 3] == 0  # where nothing was measured


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_the_viewer_reads_what_was_written(written):
    about, folder = written
    asked = [[-20, 0], [0.3, 4], [17.2, -6]]
    given = {"about": about, "bytes": base64.b64encode((folder / "map.bin").read_bytes()).decode()}
    given |= {"origin": [1, 2, 3], "way": [[-1, -2], [20, -2]], "asked": [[x - 1, y - 2] for x, y in asked]}
    view = Path(__file__).parents[1] / "web" / "chart.js"
    read = said(READ, json.dumps(given), view)
    np.testing.assert_allclose(read["heights"], [x / 20 - 3 for x, _ in asked], atol=0.06)
    assert read["points"] == about["points"] and [p["kind"] for p in read["parts"]] == [0, 8]
    assert read["standing"] == [8]
    flat = np.array(read["flat"]).reshape(-1, 3, 7)
    assert area(flat[flat[:, 0, 4] == 1]) == pytest.approx(20)  # the band is white, the ring red
    assert area(flat[flat[:, 0, 4] == 0]) == pytest.approx(np.pi * 3, rel=0.05)
