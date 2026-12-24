"""The viewer's own shapes, in JavaScript: its copy of the lens against the camera, and its figures."""

import json
import shutil
import subprocess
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


def said(script: str, given: str = "") -> object:
    command = ["node", "--input-type=module", "-e", script, VIEW.as_uri()]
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
