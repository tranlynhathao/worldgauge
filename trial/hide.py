"""hide.py STREET-WEATHER GIVEN OUT FRAME,… PARTS: how well the road that a frame does not show is put together from
other frames. The lowest part of what it does show is hidden from the method, as if the bonnet reached so far up, and
what the method puts there is compared with the frame itself, for several ways to match the light."""

import copy
import json
import sys
import time
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from worldgauge import archive, cosmos, detect, lidar, lift
from worldgauge.scene import FRAMES

name, folder, out, wanted, parts = sys.argv[1:]
folder, out, wanted, parts = Path(folder), Path(out), [int(f) for f in wanted.split(",")], int(parts)
out.mkdir(parents=True, exist_ok=True)
HIDES, SOURCE = (0.10, 0.20), Path(lift.__file__).read_text()
END, NEAR = "    return out.clip(-1.8, 1.2)\n", "        out[mine] = near\n"
START = "        at, theirs = y // 2 * wide + x // 2, off[mine]\n"
KEEP = (START, START.replace("off[mine]", "off[mine]\n        whole = near"))
AWAY = "        alone = np.exp(-_sample(ndimage.distance_transform_edt(~known).astype(np.float32), (x + 0.5) / 2, (y + 0.5) / 2) / {})[:, None]\n"


def hue(most):
    """The colours may differ from each other by so much at most."""
    return [(END, f"    mean = out.mean(-1, keepdims=True)\n    return mean.clip(-1.8, 1.2) + (out - mean).clip(-{most}, {most})\n")]


def far(cells):
    """Away from where both show the same it goes back to the difference between the whole pictures."""
    return [KEEP, (NEAR, AWAY.format(cells) + "        out[mine] = whole + (near - whole) * alone\n")]


def fade(cells, most=9):
    """Only the hue goes back to that of the difference between the whole pictures."""
    text = f"        rest = near - whole\n        mean = rest.mean(-1, keepdims=True)\n        out[mine] = whole + mean + ((rest - mean) * alone).clip(-{most}, {most})\n"
    return [KEEP, (NEAR, AWAY.format(cells) + text)]


def little(much):
    """Frames whose light must be changed a lot count for less."""
    old = "        take = left[some] * shows * np.where("
    return [(old, f"        shows = shows / (1 + (np.abs(more).max(-1) / {much}) ** 2)\n{old}")]


CHANGES = {
    "now": [], "hue0.05": hue(0.05), "hue0.1": hue(0.1), "fade3": fade(3), "fade6": fade(6), "fade12": fade(12),
    "fade6-0.1": fade(6, 0.1), "far6": far(6), "far12": far(12), "little0.6": little(0.6),
}
MODULES = {}
for which, changes in CHANGES.items():
    text = SOURCE
    for old, new in changes:
        assert text.count(old) == 1, (which, text.count(old), old)
        text = text.replace(old, new)
    made = types.ModuleType(f"worldgauge.lift_{len(MODULES)}")
    made.__package__, made.__file__ = "worldgauge", lift.__file__
    sys.modules[made.__name__] = made
    exec(compile(text, which, "exec"), made.__dict__)
    MODULES[which] = made

street, weather = name.rsplit("-", 1)
one = next(s for s in json.loads(Path("web/streets.json").read_text()) if s["name"] == street)
store = cosmos.Store(Path("data"))
entries = archive.load_index(Path(f"measurements/{one['set']}/sample.csv.gz"))
entries = [e for e in entries if (v := cosmos.Video.named(e.name)).clip.startswith(one["clip"]) and v.chunk == one["chunk"] and v.weather == weather]
[(video, path)] = store.videos(entries).items()
scene = store.scene(video.clip, video.chunk)
way = np.stack([scene.camera_pose(frame)[:3, 3] for frame in range(FRAMES)])
earth = lidar.Ground.under(np.concatenate([lidar.still(s, scene) for s in lidar.along(scene)]), way)
light = np.stack([frame[480:].mean(-1) for _, frame in detect.frames(path, range(0, FRAMES, 3))])
given = lift.Given.read(folder, scene, earth, lift.lowered(light))
start = time.time()
steady, looks = lift.steadied(given, parts)
memory = lift.Memory(given, looks)
print(name, "ready", round(time.time() - start), "s", flush=True)


def less(view, step, hide):
    """A look of which the lowest of the ground is hidden."""
    ground, row = (view.what == lift.GROUND) & view.known, np.arange(len(view.known))[:, None]
    low = len(ground) - 1 - ground[::-1].argmax(0)
    return replace(view, known=view.known & ~(row > low - hide * lift.FOCAL / step))


def tints(picture):
    """How much each colour differs from the grey of the same light, in the logarithm."""
    colour = np.log(picture.astype(np.float32) + 8)
    return colour - colour.mean(-1, keepdims=True)


def measured(f):
    view, rows = lift.look(given, f, steady), []
    full = lift.above(memory, view, f, True)
    hidden = []
    for hide in HIDES:
        here = copy.copy(memory)
        here.looks, here.sure = list(memory.looks), list(memory.sure)
        here.looks[f] = less(memory.looks[f], lift.COARSE, hide)
        here.sure[f] = memory._sure(here.looks[f])
        hidden.append((hide, here, less(view, 1, hide)))
    road = (full.kind == lift.GROUND) & ~full.front
    usual = np.quantile(tints(full.picture[full.own & road]), (0.002, 0.998), 0)
    for which, module in MODULES.items():
        real = module.above(memory, view, f, True)
        gap = ~real.own & road & (real.sure > 0.5)
        tint = tints(real.picture[gap])
        strange = np.maximum(tint - usual[1], usual[0] - tint).max(-1)
        row = {"scene": name, "frame": f, "way": which, "strange": (strange > 0.05).mean(), "most": np.quantile(strange, 0.99)}
        shown = [real.picture]
        for hide, here, one in hidden:
            done = module.above(here, one, f, True)
            at = full.own & ~done.own & road & (done.sure > 0.5)
            a, b = (np.log(p.picture[at].astype(np.float32) + 8) for p in (done, full))
            off = a - b
            mean = off.mean(-1)
            tint = np.abs(off - mean[:, None]).max(-1)
            row |= {f"levels{hide}": np.abs(done.picture[at].astype(float) - full.picture[at]).mean(), f"light{hide}": np.abs(mean).mean(), f"hue{hide}": tint.mean(), f"odd{hide}": (tint > 0.2).mean()}
            shown.append(done.picture)
        Image.fromarray(np.concatenate(shown)[::2, ::2]).save(out / f"{f:03}-{which}.jpg", quality=88)
        rows.append({k: v if isinstance(v, (str, int)) else round(float(v), 4) for k, v in row.items()})
    return rows


rows = []
for some in lift._each(measured, wanted, parts):
    rows += some
    for row in some:
        print(json.dumps(row), flush=True)
    print(round(time.time() - start), "s", flush=True)
(out / "rows.json").write_text(json.dumps(rows))
