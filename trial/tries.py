"""tries.py STREET-WEATHER GIVEN PAINTER OUT FRAME,… PARTS: single frames from above, and what the painter was given for them."""
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from worldgauge import cosmos, detect, lidar, lift
from worldgauge.scene import FRAMES

name, folder, weights, out, wanted, parts = sys.argv[1:]
folder, out, wanted, parts = Path(folder), Path(out), [int(f) for f in wanted.split(",")], int(parts)
out.mkdir(parents=True, exist_ok=True)
street, weather = name.rsplit("-", 1)
one = next(s for s in json.loads(Path("web/streets.json").read_text()) if s["name"] == street)
from worldgauge import archive  # noqa: E402

store = cosmos.Store(Path("data"))
entries = archive.load_index(Path(f"measurements/{one['set']}/sample.csv.gz"))
entries = [e for e in entries if (v := cosmos.Video.named(e.name)).clip.startswith(one["clip"]) and v.chunk == one["chunk"] and v.weather == weather]
[(video, path)] = store.videos(entries).items()
scene = store.scene(video.clip, video.chunk)
way = np.stack([scene.camera_pose(frame)[:3, 3] for frame in range(FRAMES)])
earth = lidar.Ground.under(np.concatenate([lidar.still(s, scene) for s in lidar.along(scene)]), way)
light = np.stack([frame[480:].mean(-1) for _, frame in detect.frames(path, range(0, FRAMES, 3))])
given = lift.Given.read(folder, scene, earth, lift.lowered(light))
(out / "looks").mkdir(exist_ok=True)
beside = lift._beside


def kept(looks, clear, frame):
    """What every frame shows before the others are asked, so that the asking can be tried again without the rest."""
    view = looks[frame]
    small = dict(what=view.what, known=view.known, airy=view.airy, clear=clear[frame], far=view.far.astype(np.float16))
    np.savez_compressed(out / "looks" / f"{frame:03}.npz", **small)
    return beside(looks, clear, frame)


lift._beside = kept
start = time.time()
steady, looks = lift.steadied(given, parts)
print(name, "missed", round(steady.missed, 4), "thick", steady.thick, "steadied", round(time.time() - start), "s", flush=True)
np.save(out / "tables.npy", steady.tables.astype(np.float16))
memory = lift.Memory(given, looks)
print("memory", round(time.time() - start), "s", flush=True)
painter = lift.Painter(Path(weights))


going, noted = lift._going_on, {}


def note(told, kinds, own, what, known):
    """What the other frames say of the gaps, kept for a look."""
    out = going(told, kinds, own, what, known)
    noted.update(told=told, kinds=kinds, close=own, what=what, back=known, going=out)
    return out


lift._going_on = note

# Which frames the colours of the gaps come from, noted before they are weighed.
text, mark = inspect.getsource(lift._gathered), "    if not found:\n"
assert text.count(mark) == 1
lift.NOTED = []
exec(text.replace(mark, "    NOTED.append((metres, cells, known, bounds, found))\n" + mark), vars(lift))


def sources():
    """What the frames show of the cells around the gaps: how surely, and with their light changed."""
    _, cells, known, bounds, found = next(v for v in lift.NOTED if not v[0])
    shows = np.zeros((len(found), len(cells.y)), np.float16)
    light, more = np.full((2, *shows.shape, 3), np.nan, np.float16)
    for k, (_, some, much, theirs, add) in enumerate(found):
        shows[k, some], light[k, some], more[k, some] = much, theirs, add
    where = dict(y=cells.y.astype(np.int16), x=cells.x.astype(np.int16), ground=cells.lies)
    here = dict(own=known[0].astype(np.float16), sure=known[1].astype(np.float16), bounds=bounds.astype(np.float16))
    return dict(frames=np.array([f for f, *_ in found]), shows=shows, light=light, more=more, **where, **here)


def draw(f):
    lift.NOTED.clear()
    view = lift.look(given, f, steady)
    one, small, found = lift.above(memory, view, f, True), dict(noted), sources()
    return one, small, found


for one, small, found in lift._each(draw, wanted, parts):
    np.savez_compressed(out / f"{one.frame:03}-found.npz", **found)
    small = {k: v.astype(np.float16) if v.dtype.kind == "f" else v for k, v in small.items()}
    np.savez_compressed(out / f"{one.frame:03}.npz", behind=one.behind.astype(np.float16), lies=one.lies, **small)
    f = one.frame
    done = lift.finished(one, (), painter)
    Image.fromarray(done.picture).save(out / f"{f:03}.jpg", quality=93, subsampling=0)
    Image.fromarray(one.picture).save(out / f"{f:03}-given.jpg", quality=95, subsampling=0)
    Image.fromarray(one.mine).save(out / f"{f:03}-mine.jpg", quality=95, subsampling=0)
    masks = (one.sure * 100).astype(np.uint8), 255 * one.front.astype(np.uint8), 255 * one.own.astype(np.uint8)
    Image.fromarray(np.stack(masks, -1)).save(out / f"{f:03}-masks.png")
    print(f, "own", round(float(one.own.mean()), 3), "painted", round(float((one.sure < 0.98).mean()), 4), round(time.time() - start), "s", flush=True)

# The same frames once more on the very way of the film, where the painter is asked for every eighth of them.
lift.steadied, lift.Memory = lambda *_: (steady, looks), lambda *_: memory
for pictures in lift.lifted(given, painter, parts, wanted):
    Image.fromarray(pictures["behind"].picture).save(out / f"{pictures['behind'].at:03}-film.jpg", quality=93, subsampling=0)
print("film", round(time.time() - start), "s", flush=True)
