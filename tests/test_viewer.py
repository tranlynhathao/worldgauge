"""The viewer's own shapes, in JavaScript: its copy of the lens against the camera, and its figures."""

import base64
import io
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
const { Shots } = await import(process.argv[1]), gl = new Proxy({}, { get: () => () => ({}) }), sent = [];
globalThis.createImageBitmap = async () => ({ width: 512, height: 72, close() {} });
globalThis.EncodedVideoChunk = class { constructor(chunk) { Object.assign(this, chunk); } };
globalThis.VideoDecoder = class {
  static async isConfigSupported() { return { supported: true }; }
  constructor({ output }) { this.output = output; } configure() {} close() {}
  decode({ type, timestamp }) {
    sent.push([type, timestamp]); queueMicrotask(() => this.output({ timestamp, close() {} }));
  }
};
const still = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], shots = new Shots(gl, 6, () => still, () => {});
const came = [], film = 'data:application/octet-stream;base64,' + readFileSync(0, 'utf8');
const whole = await shots.load(film, 0, (...count) => came.push(count));
const camera = (x, turn, down = 0) => ({ at: 0, eye: [x, 2, 3], focal: 410/Math.tan(.5),
  side: [Math.sin(turn), -Math.cos(turn), 0],
  ahead: [Math.cos(turn)*Math.cos(down), Math.sin(turn)*Math.cos(down), -Math.sin(down)],
  up: [Math.cos(turn)*Math.sin(down), Math.sin(turn)*Math.sin(down), Math.cos(down)] });
const near = async (...from) => {
  shots.near(camera(...from), []); await new Promise(done => setTimeout(done));
  return shots.near(camera(...from), []);
};
const nearest = [], read = [];
for (const x of [1.4, 15, 17, 1.4]) {
  sent.length = 0; nearest.push((await near(x, 0)).slots.map(slot => slot.view.i)); read.push([...sent]);
}
const shot = await near(1.4, 0), size = { width: 1000, height: 800 }, views = shots.views;
const looks = [[1.4, 0, 0], [.4, 0, 0], [1.4, .3, 0], [1.4, 0, .11], [1.4, 0, .11, .12]];
const covered = looks.map(([x, turn, down, hidden]) => shots.covers(shot, camera(x, turn, down), size, hidden));
console.log(JSON.stringify({ whole, came, nearest, read, covered, fit: shot.fit, turn: views[0].turn,
  eyes: views.map(view => view.eye), bytes: views.map(view => view.bytes) }));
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


AXES = [[0, -1, 0], [0, 0, 1], [1, 0, 0]]  # to the right, up and ahead of somebody who looks along x


def packed(folder: Path, monkeypatch: pytest.MonkeyPatch, count: int, *how: str) -> tuple[dict, bytes]:
    """A film of `count` pictures, taken one metre from each other on the way ahead."""
    from PIL import Image

    monkeypatch.syspath_prepend(VIEW.parents[1] / "rebuild")
    monkeypatch.delitem(sys.modules, "film", raising=False)
    import film

    (pictures := folder / "pictures").mkdir()
    for i in range(count):
        Image.new("RGB", (64, 36), (12 * i, 40, 200)).save(pictures / f"{i:03}.png")
    views = [{"at": i, "stood": [1 + i, 2, 3, *AXES[0], *AXES[1], *AXES[2]]} for i in range(count)]
    (folder / "views.json").write_text(json.dumps({"map": [64, 36], "pictures": views}))
    np.arange(count * 64 * 36).astype(np.uint8).tofile(folder / "far.bin")
    monkeypatch.setattr(sys, "argv", ["film.py", str(pictures), str(folder), str(folder / "film"), *how])
    film.main()
    whole = (folder / "film").read_bytes()
    about = json.loads(whole[8 : (start := 8 + int.from_bytes(whole[4:8], "little"))])
    assert whole[:4] == b"WGFM" and start % 4 == 0
    assert len(whole) == start + about["map"][2] + sum(picture[1] for picture in about["pictures"])
    far = np.asarray(Image.open(io.BytesIO(whole[start:][: about["map"][2]])).convert("L"))
    np.testing.assert_array_equal(far[:36, 64:128].ravel(), np.arange(64 * 36, 2 * 64 * 36) % 256)
    return about, whole


def test_the_viewer_shows_the_pictures_that_were_taken_closest(tmp_path, monkeypatch):
    _, film = packed(tmp_path, monkeypatch, 20)
    read = said(FILM, base64.b64encode(film).decode(), VIEW.with_name("shots.js"))
    assert read["whole"] is True and read["came"] == [[i + 1, 20] for i in range(20)]
    assert read["eyes"] == [[1 + i, 2, 3] for i in range(20)] and read["read"] == [[]] * 4
    assert [order[:2] for order in read["nearest"]] == [[0, 1], [14, 13], [16, 15], [0, 1]]
    np.testing.assert_allclose(read["fit"], [36 / 64 / 2 / np.tan(0.5), 1 / 2 / np.tan(0.5)], rtol=1e-6)
    np.testing.assert_array_equal(np.reshape(read["turn"], (3, 3)).T, AXES)
    # Between the two, behind both, looking aside, and looking down without and with buttons over what is missing.
    assert read["covered"] == [True, False, False, False, True]


def test_pictures_that_follow_each_other_are_read_from_the_last_that_stands_alone(tmp_path, monkeypatch):
    about, film = packed(tmp_path, monkeypatch, 20, "--moving")
    assert about["codec"].startswith("avc1.") and about["alone"] == 12
    read = said(FILM, base64.b64encode(film).decode(), VIEW.with_name("shots.js"))
    assert [order[:2] for order in read["nearest"]] == [[0, 1], [14, 13], [16, 15], [0, 1]]
    assert [[at for _, at in sent] for sent in read["read"]] == [
        [0, 1, 2, 3],
        [12, 13, 14, 15],
        [16, 17],
        [0, 1, 2, 3],
    ]
    assert all((kind == "key") == (at % 12 == 0) for sent in read["read"] for kind, at in sent)

    import av

    start = 8 + int.from_bytes(film[4:8], "little") + about["map"][2]
    sizes = [picture[1] for picture in about["pictures"]]
    with av.open(io.BytesIO(film[start + sum(sizes[:12]) :]), format="h264") as video:  # from the second that does
        shown = [frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)]
    assert len(shown) == 8
    for i, picture in enumerate(shown, 12):
        assert np.abs(picture.reshape(-1, 3).mean(0) - (12 * i, 40, 200)).max() < 6
