"""The viewer's own copy of the lens, in JavaScript, against the camera."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_camera import LENS

from worldgauge.scene import HEIGHT, WIDTH, Lens
from worldgauge.stage import table

VIEW = Path(__file__).parents[1] / "web" / "shapes.js"
SCRIPT = """
import { readFileSync } from 'node:fs';
const { Lens } = await import(process.argv[1]);
const { lens, size, points } = JSON.parse(readFileSync(0, 'utf8')), mine = new Lens(lens, size);
console.log(JSON.stringify(points.map(p => mine.project(p))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_the_viewer_sees_points_where_the_camera_does():
    lens = Lens.of(LENS)
    pixels = np.random.default_rng(2).uniform((0, 0), (WIDTH, HEIGHT), (2000, 2))
    points = lens.camera().rays(pixels) * 9
    given = json.dumps({"lens": table(lens), "size": [WIDTH, HEIGHT], "points": points.tolist()})
    command = ["node", "--input-type=module", "-e", SCRIPT, VIEW.as_uri()]
    said = subprocess.run(command, input=given, capture_output=True, text=True, check=True).stdout
    np.testing.assert_allclose(json.loads(said), pixels, atol=0.05)
