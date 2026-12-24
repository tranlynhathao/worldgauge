"""The viewer's own shapes, in JavaScript: its copy of the lens against the camera, and its figures."""

import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_camera import LENS

from worldgauge.scene import HEIGHT, WIDTH, Lens
from worldgauge.stage import table

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
VIEW = Path(__file__).parents[1] / "web" / "shapes.js"
SCRIPT = """
import { readFileSync } from 'node:fs';
const { Lens } = await import(process.argv[1]);
const { lens, size, points } = JSON.parse(readFileSync(0, 'utf8')), mine = new Lens(lens, size);
console.log(JSON.stringify(points.map(p => mine.project(p))));
"""
FIGURES = """
const { walker, rider } = await import(process.argv[1]), size = [.6, .6, 1.75], stride = 1.1;
const walk = [...Array(60).keys()].map(i => walker(size, i/60, stride, 1.2));
const ride = [...Array(9).keys()].map(i => rider([1.8, .6, 1.7], i/5));
console.log(JSON.stringify({ walk, ride, stand: walker(size, .3, .7, 0) }));
"""
FILM = """
import { readFileSync } from 'node:fs';
const { Shots } = await import(process.argv[1]), gl = new Proxy({}, { get: () => () => ({}) });
const shots = new Shots(gl, () => {}, { turn: [.1, .4], away: [2, 7] });
await shots.load('noon', 'data:application/octet-stream;base64,' + readFileSync(0, 'utf8'));
const { fit, stood, parts } = shots;
const camera = (x, turn, down = 0) => ({ eye: [x, 2, 3], focal: 410/Math.tan(.5),
  side: [Math.sin(turn), -Math.cos(turn), 0],
  ahead: [Math.cos(turn)*Math.cos(down), Math.sin(turn)*Math.cos(down), -Math.sin(down)],
  up: [Math.cos(turn)*Math.sin(down), Math.sin(turn)*Math.sin(down), Math.cos(down)] });
const cameras = [[1.5, 0], [6, 0], [9, 0], [1.5, .2], [1.5, .5]];
const shown = cameras.map(c => shots.fits({ stood, part: .5 }, camera(...c)));
const eyes = stood.map(s => [...s.eye]), sizes = parts.map(p => p.size), size = { width: 1000, height: 800 };
const views = [[1.5, 0, 0], [.5, 0, 0], [1.5, .3, 0], [1.5, 0, .11], [1.5, 0, .11, .12]];
const covered = views.map(([x, turn, down, hidden]) =>
  shots.covers({ stood, fit }, camera(x, turn, down), size, hidden));
console.log(JSON.stringify({ fit, eyes, turn: [...stood[0].turn], sizes, shown, covered }));
"""


def said(script: str, given: str = "", view: Path = VIEW) -> object:
    command = ["node", "--input-type=module", "-e", script, view.as_uri()]
    return json.loads(subprocess.run(command, input=given, capture_output=True, text=True, check=True).stdout)


def limbs(figure: list) -> np.ndarray:
    """Two balls for every limb, each with its middle and its radius."""
    return np.array([[[*a, r], [*b, s]] for a, b, r, s in figure])


def test_the_viewer_sees_points_where_the_camera_does():
    lens = Lens.of(LENS)
    pixels = np.random.default_rng(2).uniform((0, 0), (WIDTH, HEIGHT), (2000, 2))
    points = lens.camera().rays(pixels) * 9
    given = json.dumps({"lens": table(lens), "size": [WIDTH, HEIGHT], "points": points.tolist()})
    np.testing.assert_allclose(said(SCRIPT, given), pixels, atol=0.05)


def test_figures_fill_the_height_of_their_box():
    shown = said(FIGURES)
    walk, ride = (*shown["walk"], shown["stand"]), shown["ride"]
    for figure, height in [(f, 1.75) for f in walk] + [(f, 1.7) for f in ride]:
        balls = limbs(figure).reshape(-1, 4)
        assert np.isfinite(balls).all() and (balls[:, 3] > 0).all()
        low, high = (balls[:, 2] - balls[:, 3]).min(), (balls[:, 2] + balls[:, 3]).max()
        assert -0.54 * height < low < -0.47 * height and 0.42 * height < high < 0.54 * height


def test_a_foot_on_the_ground_stays_where_it_is():
    feet = np.array([limbs(f)[[2, 8], 0, :3] for f in said(FIGURES)["walk"]])  # steps x sides x place
    feet[..., 0] += np.arange(60)[:, None] / 60 * 1.1  # the body goes on by a stride
    for side in (0, 1):
        down = feet[:, side, 2] < feet[:, side, 2].min() + 1e-6
        assert down.sum() > 30
        run = np.flatnonzero(down & np.roll(down, -1))[:-1]
        slip = np.abs(feet[(run + 1) % 60, side, 0] - feet[run, side, 0])
        assert np.median(slip) < 0.2 * 1.1 / 60


def test_the_viewer_reads_a_film_and_knows_who_it_is_for(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.syspath_prepend(VIEW.parents[1] / "rebuild")
    monkeypatch.delitem(sys.modules, "film", raising=False)
    import film

    axes = [[0, -1, 0], [0, 0, 1], [1, 0, 0]]  # to the right, up and ahead of somebody who looks along x
    stood = [[x, 2, 3, *axes[0], *axes[1], *axes[2]] for x in (1, 2)]
    (tmp_path / "stood.json").write_text(json.dumps(stood))
    for i in range(2):
        Image.new("RGB", (64, 36), (90 * i, 40, 200)).save(tmp_path / f"{i:03}.png")
    film.main(str(tmp_path), str(tmp_path / "stood.json"), str(tmp_path / "film"))
    packed = (tmp_path / "film").read_bytes()
    read = said(FILM, base64.b64encode(packed).decode(), VIEW.with_name("shots.js"))
    assert read["eyes"] == [[1, 2, 3], [2, 2, 3]] and sum(read["sizes"]) == len(packed) - 12 - 2 * 52
    np.testing.assert_allclose(read["fit"], [36 / 64 / 2 / np.tan(0.5), 1 / 2 / np.tan(0.5)], rtol=1e-6)
    np.testing.assert_array_equal(np.reshape(read["turn"], (3, 3)).T, axes)
    here, near, far, turned, away = read["shown"]
    assert here == 1 and 0 < near < 1 and far == 0 and 0 < turned < 1 and away == 0
    # Between the two, behind both, looking aside, and looking down without and with buttons over what is missing.
    assert read["covered"] == [True, False, False, False, True]
