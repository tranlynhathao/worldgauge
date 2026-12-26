"""Pictures for the readers: the same place in six frames of one video, the labelled outline marked.

    python pictures.py places PEOPLE.jsonl VEHICLES.jsonl OUT
        from the labels alone: the six frames and outlines of everybody and every vehicle of the two lists, and of a place beside everybody (OUT/places.jsonl); who cannot be asked about, and why (OUT/without.jsonl)
    python pictures.py cut SAMPLE.csv[.gz] PLACES.jsonl CUTOUTS.png OUT [PART/PARTS]
        a sheet for every place in every video of SAMPLE, and one more for every place beside somebody, with a faint person pasted in (the set `faint`); OUT/not-fetched.jsonl names the videos that could not be had, and why
    python pictures.py number OUT FOLDER...
        gives the sheets that `cut` made, in one part or in many, their numbers in random order, each of the four sets for itself; when a part was cut again because videos could not be had, give the folders of both runs, the first one first
    python pictures.py check CASES.jsonl OUT [vehicles]
        sheets of looks at people (or vehicles) that a person has already judged, six to a sheet

The lists hold rows with `clip`, `chunk` and `object`. A sheet shows six different frames, spread evenly over all even frames in which the labels say that the object is at least 24 px tall and that no other labelled object hides more than 40 % of it. There are at least six of them for everybody.

For the place beside somebody the outline is moved to the left or the right by the same number of its own widths in all six frames, 4 to 20 of them. Nobody may be labelled there or within a width of it, and nothing labelled that is closer than the person may stand in front of it. The place is chosen from the labels alone, with seed 0, so it is the same in all seven videos of a stretch.

A cell shows the square that `worldgauge cases` cuts out for whoever judges by hand (five times the outline's height), enlarged to 400 px, with the four corners of the outline marked. `key.jsonl` says what a numbered sheet shows and is not given to the readers. The videos and labels are kept in the folder that WORLDGAUGE_DATA names; those that were not there before are deleted again as soon as they have been used.

The person pasted in is one that `worldgauge cutouts` took from a video in which a detector was sure of them, as tall as the labelled one beside whom they stand and in the light and haze of the place (`worldgauge paste`), then blurred and at FAINT of the contrast. It is the same person in all six frames of all seven videos of a stretch, so whether the readers see them depends on the video alone.
"""

import contextlib
import csv
import gzip
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from worldgauge import archive, check, cosmos, detect, judge, paste

SETS = ("people", "beside", "faint", "vehicles")
CELL, GAP, EACH = 400, 8, 6
FAINT = 0.75  # of the contrast; readers then see such people in 65 % of the stills they are sure of (judged videos)
MARK = (255, 0, 255)
DATA = Path(os.environ.get("WORLDGAUGE_DATA", "data"))


def cell(frame, outline, number):
    """The square around the outline, its corners marked outside of it."""
    left, top, side = check._window(outline)
    picture = Image.fromarray(frame[top : top + side, left : left + side]).resize((CELL, CELL), Image.LANCZOS)
    x0, y0, x1, y1 = (outline - (left, top, left, top)) * CELL / side + (-5, -5, 5, 5)
    pen, long = ImageDraw.Draw(picture), max(8, 0.18 * (y1 - y0))
    for x, dx in ((x0, 1), (x1, -1)):
        for y, dy in ((y0, 1), (y1, -1)):
            pen.line((x, y, x + dx * min(long, 0.4 * (x1 - x0)), y), fill=MARK, width=3)
            pen.line((x, y, x, y + dy * long), fill=MARK, width=3)
    pen.rectangle((0, 0, 34, 34), fill=(0, 0, 0))
    pen.text((10, 4), str(number), fill=(255, 255, 255), font_size=26)
    return picture


def sheet(cells):
    page = Image.new("RGB", (3 * CELL + 2 * GAP, 2 * CELL + GAP), (255, 255, 255))
    for i, one in enumerate(cells):
        page.paste(one, (i % 3 * (CELL + GAP), i // 3 * (CELL + GAP)))
    return page


def spread(looks):
    """Six looks spread evenly over all of them."""
    return [looks[int(i)] for i in np.linspace(0, len(looks) - 1, EACH).round()]


def keep(sheets, out, seed=0):
    """Number the sheets in random order and write them with their key."""
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(seed).permutation(len(sheets))
    with (out / "key.jsonl").open("w") as key:
        for number, i in enumerate(order):
            what, cells = sheets[i]
            sheet(cells).save(out / "sheets" / f"{number:04}.jpg", quality=92, subsampling=0)
            key.write(json.dumps({"sheet": f"{number:04}"} | what) + "\n")


ASIDE = (4, 5, 6, 8, 10, 13, 16, 20)  # widths


def beside(looks, scene, rng):
    """The outlines of a place where nobody is labelled and nothing labelled stands in front, or None if there is none."""
    others = {}
    for frame, _ in looks:
        people = {o.id for o in scene.objects(frame) if o.kind in check.PEOPLE}
        others[frame] = [(s.outline, key in people, s.distance) for key, s in scene.look(frame).items() if s.outline is not None]
    for by in rng.permutation([side * n for n in ASIDE for side in (1, -1)]):
        moved = []
        for frame, sight in looks:
            x0, y0, x1, y1 = sight.outline
            wide = x1 - x0
            left, right = x0 + by * wide, x1 + by * wide
            level = [one for one in others[frame] if one[0][1] < y1 and one[0][3] > y0]
            somebody = any(person and o[0] < right + wide and o[2] > left - wide for o, person, _ in level)
            behind = any(metres < sight.distance and o[0] < right and o[2] > left for o, _, metres in level)
            if somebody or behind or left < 4 or right > judge.WIDTH - 4:
                break
            moved.append((frame, np.array([left, y0, right, y1])))
        else:
            return moved
    return None


def judged_by_hand(cases, out, kind="people"):
    store, rows, seen = cosmos.Store(DATA), [], set()
    for r in map(json.loads, Path(cases).read_text().splitlines()):
        if (r["kind"] in check.PEOPLE) == (kind == "people") and (r["video"], r["object"], r["frame"]) not in seen:
            seen.add((r["video"], r["object"], r["frame"]))
            rows.append(r)
    by_video, cells = defaultdict(list), {}
    for r in rows:
        by_video[r["video"]].append(r)
    for name, some in by_video.items():
        video = cosmos.Video.named(name)
        scene = store.scene(video.clip, video.chunk)
        frames = dict(detect.frames(DATA / "video" / f"{name}.mp4", {r["frame"] for r in some}))
        for r in some:
            cells[r["id"]] = frames[r["frame"]], scene.look(r["frame"])[r["object"]].outline
    sheets = []
    for i in range(0, len(rows), EACH):
        some = rows[i : i + EACH]
        what = {"cases": [r["id"] for r in some]}
        sheets.append((what, [cell(*cells[r["id"]], n + 1) for n, r in enumerate(some)]))
    keep(sheets, out)
    print(len(rows), "looks on", len(sheets), "sheets")


def videos(path):
    """The entries of a list of videos, packed or not."""
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", newline="") as file:
        return [archive.Entry(name, *map(int, numbers)) for name, *numbers in list(csv.reader(file))[1:]]


def listed(path):
    wanted = defaultdict(set)
    for r in map(json.loads, Path(path).read_text().splitlines()):
        wanted[r["clip"], int(r["chunk"])].add(str(r["object"]))
    return wanted


def seen(store, entry, frames):
    """The wanted frames of one video, or why they cannot be had after four tries. The file is deleted afterwards unless it was there before."""
    file = DATA / "video" / Path(entry.name).name
    had = file.exists()
    for again in (5, 30, 120, 0):
        try:
            pictures = dict(detect.frames(next(iter(store.videos([entry], threads=1).values())), frames))
            if pictures.keys() == frames:
                return pictures, None
            why = f"not in the file: frames {sorted(frames - pictures.keys())}"
        except Exception as error:  # noqa: BLE001  (whatever the network or the decoder says)
            why = f"{type(error).__name__}: {error}"
        finally:
            if not had:
                file.unlink(missing_ok=True)
        print("no video", entry.name, why, flush=True)
        time.sleep(again)
    return None, why


@contextlib.contextmanager
def labels(store, clip):
    """The labels of a clip, deleted afterwards unless they were there before."""
    had = (DATA / "all_object_info" / f"{clip}.tar").exists()
    yield
    if not had:
        store.forget(clip)


def places(people, vehicles, out):
    """Where the readers will look. No video is opened."""
    out.mkdir(parents=True, exist_ok=True)
    wanted, store = {"people": listed(people), "vehicles": listed(vehicles)}, cosmos.Store(DATA)
    rows, without = [], []
    for clip, chunk in sorted({*wanted["people"], *wanted["vehicles"]}):
        with labels(store, clip):
            scene = store.scene(clip, chunk)
            looks, rng = judge.asked(scene, range(0, 121, 2), judge.Rules(frames=2 * EACH)), np.random.default_rng([0, int(clip[:8], 16), chunk])
            for kind, some in wanted.items():
                for k in sorted(some[clip, chunk]):
                    what = {"clip": clip, "chunk": chunk, "object": k}
                    if k not in looks:
                        without.append({"set": kind} | what | {"why": "in question in too few frames"})
                        continue
                    here = spread(looks[k])
                    assert len({f for f, _ in here}) == EACH, "a frame twice"
                    both = {kind: [(f, sight.outline) for f, sight in here]} | ({"beside": beside(here, scene, rng)} if kind == "people" else {})
                    for name, one in both.items():
                        if one is None:
                            without.append({"set": name} | what | {"why": "no free place"})
                        else:
                            at = {"frames": [int(f) for f, _ in one], "outlines": [np.round(o, 2).tolist() for _, o in one]}
                            rows.append({"set": name} | what | at)
        print(clip, chunk, flush=True)
    for name, some in (("places", rows), ("without", without)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in some))
    print({name: sum(r["set"] == name for r in rows) for name in ("people", "beside", "vehicles")}, "places,", len(without), "without")


def with_somebody(pictures, one, scene, key, person):
    """The same frames with a faint person in the outlines, as far away as `key` and behind whatever the labels say is closer."""
    out = {}
    for f, outline in one:
        shown = paste.pasted(pictures[f], person, outline, paste.hidden(scene.look(f), scene.boxes(f), key, {key}))
        out[f] = fainter(pictures[f], shown, outline[3] - outline[1], FAINT)
    return out


def fainter(frame, shown, high, share):
    """The person who is in `shown` and not in `frame` as a faint blur: `share` of the difference, smeared over a 25th of their height."""
    wide = 0.04 * high
    difference = ndimage.gaussian_filter(shown.astype(np.float32) - frame, (wide, wide, 0))
    return (frame + share * difference).clip(0, 255).round().astype(np.uint8)


def this_run():
    """What tells one run of the cutting from another: GitHub's number of the run and the attempt, elsewhere the moment it began."""
    number = os.environ.get("GITHUB_RUN_ID")
    return f"{number}.{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}" if number else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def study(sample, where, cutouts, out, part=1, parts=1):
    wanted, entries, store, run = defaultdict(list), defaultdict(list), cosmos.Store(DATA), this_run()
    for r in map(json.loads, Path(where).read_text().splitlines()):
        wanted[r["clip"], r["chunk"]].append(r)
    for e in videos(sample):
        video = cosmos.Video.named(e.name)
        entries[video.clip, video.chunk].append(e)
    assert entries.keys() == wanted.keys(), "the videos and the places are not of the same stretches"
    for folder in SETS:
        (out / folder).mkdir(parents=True, exist_ok=True)
    lent, mine = paste.load(Path(cutouts)), sorted(entries.items())[part - 1 :: parts]
    rows, missed = (out / "rows.jsonl").open("w"), (out / "not-fetched.jsonl").open("w")
    for number, ((clip, chunk), some) in enumerate(mine, 1):
        with labels(store, clip):
            scene, frames = store.scene(clip, chunk), {f for r in wanted[clip, chunk] for f in r["frames"]}
            for entry in some:
                video, (pictures, why) = cosmos.Video.named(entry.name), seen(store, entry, frames)
                if pictures is None:
                    missed.write(json.dumps({"clip": clip, "chunk": chunk, "weather": video.weather, "run": run, "why": why}) + "\n")
                    continue
                for r in wanted[clip, chunk]:
                    one = [(f, np.array(o)) for f, o in zip(r["frames"], r["outlines"], strict=True)]
                    shown = {r["set"]: pictures}
                    if r["set"] == "beside":
                        high = float(np.median([o[3] - o[1] for _, o in one]))
                        rng = np.random.default_rng([0, *f"{clip}_{chunk}".encode(), *r["object"].encode()])
                        shown["faint"] = with_somebody(pictures, one, scene, r["object"], paste.alike(lent, "Sunny", high, rng))
                    for kind, look in shown.items():
                        name = f"{kind}/{clip}_{chunk}_{video.weather}_{r['object'].replace(':', '-')}.jpg"
                        cells = [cell(look[f], outline, n + 1) for n, (f, outline) in enumerate(one)]
                        sheet(cells).save(out / name, quality=92, subsampling=0)
                        what = {"clip": clip, "chunk": chunk, "weather": video.weather, "object": r["object"], "frames": r["frames"]}
                        rows.write(json.dumps({"set": kind, "file": name} | what) + "\n")
        print(number, "of", len(mine), "stretches", flush=True)


def number(out, *folders, seed=0):
    """The order does not depend on how the work was split. A part may be there twice (a second run for videos that could not be had): the first sheet counts, and a video is missing only if no run had it. The reason of every run is kept under the name of the run. A folder given twice, or two folders of one run that miss the same video, stop the program: they are one try, not two."""
    rows, why = {}, defaultdict(dict)
    if len({Path(folder).resolve() for folder in folders}) < len(folders):
        raise SystemExit("a folder is given twice")
    for folder in map(Path, folders):
        for r in map(json.loads, (folder / "rows.jsonl").open()):
            rows.setdefault(r["file"], r | {"from": folder})
        for r in map(json.loads, (folder / "not-fetched.jsonl").open()):
            reasons = why[r["clip"], r["chunk"], r["weather"]]
            if r["run"] in reasons:
                raise SystemExit(f"{folder}: run {r['run']} is there twice")
            reasons[r["run"]] = r["why"]
    rows = list(rows.values())
    had = {(r["clip"], r["chunk"], r["weather"]) for r in rows}
    out.mkdir(parents=True, exist_ok=True)
    (out / "not-fetched.jsonl").write_text("".join(json.dumps(dict(zip(("clip", "chunk", "weather"), k, strict=True)) | {"why": why[k]}) + "\n" for k in sorted(why.keys() - had)))
    for kind in SETS:
        some = sorted((r for r in rows if r["set"] == kind), key=lambda r: (r["clip"], r["chunk"], r["weather"], r["object"]))
        (out / kind / "sheets").mkdir(parents=True, exist_ok=True)
        with (out / kind / "key.jsonl").open("w") as key:
            for i, at in enumerate(np.random.default_rng(seed).permutation(len(some))):
                r = some[at]
                shutil.copyfile(r["from"] / r["file"], out / kind / "sheets" / f"{i:04}.jpg")
                key.write(json.dumps({"sheet": f"{i:04}"} | {k: r[k] for k in ("clip", "chunk", "weather", "object", "frames")}) + "\n")
        if kind == "vehicles":
            (out / kind / "vehicles").write_text("The readers get the question about vehicles.\n")
        print(kind, len(some), "sheets")


if __name__ == "__main__":
    do, *rest = sys.argv[1:]
    if do == "check":
        judged_by_hand(rest[0], Path(rest[1]), *rest[2:])
    elif do == "places":
        places(*rest[:2], Path(rest[2]))
    elif do == "cut":
        study(*rest[:3], Path(rest[3]), *(map(int, rest[4].split("/")) if rest[4:] else ()))
    else:
        number(Path(rest[0]), *rest[1:])
