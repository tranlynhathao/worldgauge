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
globalThis.EncodedVideoChunk = class { constructor(chunk) { Object.assign(this, chunk); } };
globalThis.VideoDecoder = class {
  static async isConfigSupported({ codec }) { return { supported: codec.startsWith('avc1.') }; }
  constructor({ output }) { this.output = output; } configure() {} close() {}
  decode({ type, timestamp }) {
    sent.push([type, timestamp]); queueMicrotask(() => this.output({ timestamp, close() {} }));
  }
};
let changes = 0; const shots = new Shots(gl, 4, () => changes++), read = [], shown = [];
const film = 'data:application/octet-stream;base64,' + readFileSync(0, 'utf8');
const whole = await shots.load(film, 'Rainy', 'inside');
for (const some of [[0, 1], [13, 14], [15, 2], [16], [16, 15]]) {
  const views = some.map(frame => shots.at('Rainy', 'inside', frame)); sent.length = 0;
  shots.want(views); await new Promise(done => setTimeout(done));
  read.push([...sent]); shown.push(views.map(view => shots.layer(view) >= 0));
}
const views = Array.from({ length: 20 }, (_, i) => shots.at('Rainy', 'inside', i));
const other = shots.at('Rainy', 'behind', 0);
shots.drop('Rainy');
console.log(JSON.stringify({ whole, read, shown, other, left: shots.films.size, enough: changes >= 20,
  eyes: views.map(view => view.eye), ahead: views[0].ahead, turn: views[0].turn, round: views[0].round }));
"""
EDGES = """
import { readFileSync } from 'node:fs';
const { within } = await import(process.argv[1]);
console.log(JSON.stringify(JSON.parse(readFileSync(0, 'utf8')).map(([round, ...screen]) => {
  const { focal, downs, sides } = within(round, ...screen);
  return { focal, downs, sides: downs.map(sides) };
})));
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


ROUND = [1.02, 0.4, 0.9]  # how far to each side a film reaches, and the slopes at its upper and lower edge


def packed(folder: Path, monkeypatch: pytest.MonkeyPatch, count: int) -> tuple[dict, bytes]:
    """A film of `count` pictures, taken one metre from each other on the way ahead."""
    from PIL import Image

    monkeypatch.syspath_prepend(VIEW.parents[1] / "rebuild")
    monkeypatch.delitem(sys.modules, "film", raising=False)
    import film

    (pictures := folder / "pictures").mkdir()
    (small := folder / "small").mkdir()
    for i in range(count):
        Image.new("RGB", (64, 32), (12 * i, 40, 200)).save(pictures / f"{i:03}.png")
        below = np.repeat([[12 * i, 255, 0, 128]], 16, 1).repeat(8, 0).astype(np.uint8)
        Image.fromarray(below).save(small / f"{i:03}.png")
    views = [{"at": i, "stood": [1 + i, 2, 3, *AXES[0], *AXES[1], *AXES[2]]} for i in range(count)]
    about = {"round": [ROUND[0], ROUND[1], ROUND[1] - ROUND[2]], "small": 4, "pictures": views}
    (folder / "views.json").write_text(json.dumps(about))
    monkeypatch.setattr(sys, "argv", ["film.py", str(pictures), str(folder), str(folder / "film")])
    film.main()
    whole = (folder / "film").read_bytes()
    about = json.loads(whole[8 : (start := 8 + int.from_bytes(whole[4:8], "little"))])
    assert whole[:4] == b"WGFM" and start % 4 == 0
    assert len(whole) == start + sum(picture[1] for picture in about["pictures"])
    return about, whole


def test_a_film_is_read_from_the_last_picture_that_stands_alone(tmp_path, monkeypatch):
    about, film = packed(tmp_path, monkeypatch, 20)
    assert about["codec"].startswith("avc1.") and about["alone"] == 12 and about["size"] == [64, 40]
    read = said(FILM, base64.b64encode(film).decode(), VIEW.with_name("shots.js"))
    assert read["whole"] is True and read["enough"] and read["other"] is None and read["left"] == 0
    assert read["eyes"] == [[1 + i, 2, 3] for i in range(20)] and read["ahead"] == AXES[2]
    np.testing.assert_array_equal(np.reshape(read["turn"], (3, 3)).T, AXES)
    np.testing.assert_allclose(read["round"], ROUND, atol=1e-6)
    # On from where it was if that is closer than the last one that stands alone, and never a picture twice.
    assert [[at for _, at in sent] for sent in read["read"]] == [
        [0, 1],
        [12, 13, 14],
        [15, 0, 1, 2],
        [12, 13, 14, 15, 16],
        [],
    ]
    assert all((kind == "key") == (at % 12 == 0) for sent in read["read"] for kind, at in sent)
    assert all(all(some) for some in read["shown"])

    import av

    start = 8 + int.from_bytes(film[4:8], "little")
    sizes = [picture[1] for picture in about["pictures"]]
    with av.open(io.BytesIO(film[start + sum(sizes[:12]) :]), format="h264") as video:  # from the second that does
        shown = [frame.to_ndarray(format="rgb24").astype(float) for frame in video.decode(video=0)]
    assert len(shown) == 8
    for i, picture in enumerate(shown, 12):
        assert np.abs(picture[2:30].reshape(-1, 3).mean(0) - (12 * i, 40, 200)).max() < 6
        below = picture[34:38].reshape(4, 4, 16, 3)[:, :, 4:12].mean((0, 2, 3))  # what it shows, side by side
        assert np.abs(below - (12 * i, 255, 0, 128)).max() < 8


def test_a_browser_that_cannot_play_a_film_goes_without(tmp_path, monkeypatch):
    _, film = packed(tmp_path, monkeypatch, 2)
    script = (
        FILM[: FILM.index("for (const some")].replace("codec.startsWith('avc1.')", "false")
        + "console.log(JSON.stringify([whole, shots.films.size]));"
    )
    assert said(script, base64.b64encode(film).decode(), VIEW.with_name("shots.js")) == [False, 0]


def test_the_viewer_never_looks_beyond_the_edge_of_a_film():
    screens = [(807, 1440, 860), (420, 390, 844), (300, 1600, 700), (2000, 800, 800, 0.2), (500, 390, 844, 0.25)]
    found = said(EDGES, json.dumps([[ROUND, *screen] for screen in screens]), VIEW.with_name("shots.js"))
    for (wish, wide, high, *hidden), allowed in zip(screens, found, strict=True):
        focal, foot = allowed["focal"], high * (0.5 - (hidden or [0])[0])
        assert focal >= wish and allowed["downs"][0] <= allowed["downs"][1] + 1e-6
        reached = []
        for down, side in zip(allowed["downs"], allowed["sides"], strict=True):
            x = np.linspace(-wide / 2, wide / 2, 41)
            up = np.linspace(-foot, high / 2, 41)[:, None]
            ahead, above = focal * np.cos(down) + up * np.sin(down), up * np.cos(down) - focal * np.sin(down)
            slope, around = above / np.hypot(x, ahead), np.arctan2(x, ahead)
            assert slope.max() < ROUND[1] and slope.min() > ROUND[1] - ROUND[2]
            assert np.abs(around).max() + side < ROUND[0] or side == 0
            reached.append((slope.max() - ROUND[1], ROUND[1] - ROUND[2] - slope.min()))
        # Looking up as far as it may, it sees almost to the upper edge, and looking down to the lower one.
        assert reached[0][0] > -0.01 and reached[1][1] > -0.01
