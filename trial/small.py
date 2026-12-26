"""small.py OUT FRAME,…: a car with a shadow in the small world of the tests: as it is | from above, and how much lighter than in truth the road beside it is. Run in a checkout of the modules."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, "tests")
import test_lift as T  # noqa: E402

from worldgauge import lift  # noqa: E402

out, frames = Path(sys.argv[1]), [int(f) for f in sys.argv[2].split(",")]
world = T.small._fixture_function()
next(world)
lane = T.Oncoming()
given = T.filmed(lane, T.Frames(lane))
steady, looks = lift.steadied(given)
memory = lift.Memory(given, looks)


def draw(f):
    one = lift.above(memory, lift.look(given, f, steady), f)
    there, what = T.truth(lane, one)
    car, road = ndimage.binary_dilation(what == T.CAR, iterations=2), what == T.ROAD
    rim = ndimage.binary_dilation(car, iterations=4) & ~car & road & (there.mean(-1) < 50)
    out = ndimage.binary_dilation(car, iterations=14) & ~ndimage.binary_dilation(car, iterations=4) & road
    a, b = (np.log(one.picture[w].mean(-1) + 8.0) - np.log(there[w].mean(-1) + 8) for w in (rim, out))
    said = f"{f}: {rim.sum()} of the rim, {a.mean():+.2f}, over .4 {(a > 0.4).mean():.2f} | further out {b.mean():+.2f}, off by .4 {(abs(b) > 0.4).mean():.2f}, alike {T.alike(one.picture, there, out):.1f} dB"
    y, x = np.nonzero(what == T.CAR)
    y0, x0 = max(y.min() - 30, 0), max(x.min() - 40, 0)
    box = np.s_[y0 : y0 + 190, x0 : x0 + 330]
    pair = np.hstack([np.pad(v[box].astype(np.uint8), ((0, 190 - v[box].shape[0]), (0, 330 - v[box].shape[1]), (0, 0))) for v in (there, one.picture)])
    return f, said, pair


out.mkdir(parents=True, exist_ok=True)
with ProcessPoolExecutor(4) as pool:
    rows = []
    for f, said, pair in pool.map(draw, frames):
        print(said, flush=True)
        picture = Image.fromarray(pair).resize((1320, 380), Image.NEAREST)
        ImageDraw.Draw(picture).text((4, 2), str(f), fill=(255, 255, 0))
        rows.append(np.asarray(picture))
Image.fromarray(np.vstack(rows)).save(out / "small.png")
