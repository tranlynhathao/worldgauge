"""Who is near the car, and whether its laser scanner reached them. From the labels and the LiDAR alone: no video is opened.

    python near.py stretches INDEX.csv.gz OUT SAMPLE.csv[.gz]...
        OUT/used-drives.txt: the drives that a clip of the samples comes from; OUT/stretches.csv.gz: every stretch of
        all other drives
    python near.py look STRETCHES.csv.gz OUT.jsonl [PART/PARTS]
        everybody in them who can be asked about, with the outline in six frames; for those who are near also what the
        beams of the laser met. Every clip leaves a line, so that none can be left out unseen
    python near.py draw INDEX.csv.gz STRETCHES.csv.gz OUT LOOKED.jsonl...
        OUT/candidates.jsonl: everybody near and in plain view; one stretch for every drive, at random among those with
        such a person: OUT/people.jsonl with all of them in it, OUT/sample.csv with the seven videos of each stretch
    python near.py aside PEOPLE.jsonl OUT.jsonl [PART/PARTS]
        a free place beside everybody, found by `pictures.py` (the outline moved sideways to where nobody is labelled)
    python near.py controls OUT ASIDE.jsonl...
        OUT/places.jsonl for `pictures.py cut`: all people, and in every stretch in which somebody has a free place
        beside them the place beside one of these, at random

Every second frame is looked at, 61 of the 121. Somebody can be asked about if they are at least 24 px tall and at most
40 % hidden by other labelled objects in at least 15 of these 61 (`asked` in judge.py, the rule of `worldgauge judge`).
They are near if the median of their distances in these looks, rounded to 0.1 m, is at most 30.0 m. The six frames are spread evenly over all of these. Trees, walls and parked cars have no label, so the laser of
the real car is asked as well: in one still somebody is in plain view if at least 15 beams went towards them and something
stopped at most 30 % of these before (the rule of `worldgauge trust`), and in the stretch if that is so in at least four
of the six stills. A rider wider than 1.2 m (rounded to 0.01 m) sits in a cabin and looks like a small car, so nobody is asked about them.
"""

import csv
import gzip
import io
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

NEAR, CABIN = 30, 1.2  # metres
BEAMS, BEFORE, STILLS, EACH = 15, 0.3, 4, 6
DATA = Path(os.environ.get("WORLDGAUGE_DATA", "data"))
WHO = ("clip", "chunk", "object")


def table(path):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", newline="") as file:
        return list(csv.DictReader(file))


def lines(path):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as file:
        return [json.loads(line) for line in file]


def write(path, some):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in some))


def named(name):
    """Clip and chunk of a video, from its name in the index."""
    clip, chunk, _ = name.removeprefix("generation/").removesuffix(".mp4").replace("Golden_hour", "Golden").rsplit("_", 2)
    return clip, int(chunk)


def drive(clip):
    return clip.split("_")[0]


def stretches(index, out, *samples):
    out, used = Path(out), {drive(named(r["name"])[0]) for path in samples for r in table(path)}
    every = {named(r["name"]) for r in table(index)}
    some, text = sorted(s for s in every if drive(s[0]) not in used), io.StringIO()
    csv.writer(text, lineterminator="\n").writerows([("clip", "chunk"), *some])
    out.mkdir(parents=True, exist_ok=True)
    (out / "used-drives.txt").write_text("".join(f"{d}\n" for d in sorted(used)))
    (out / "stretches.csv.gz").write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))
    print(len(used), "drives used before;", len(some), "of", len(every), "stretches, on", len({drive(c) for c, _ in some}), "other drives")


def spread(looks):
    """Six looks spread evenly over all of them."""
    return [looks[int(i)] for i in np.linspace(0, len(looks) - 1, EACH).round()]


def one(store, clip, chunk):
    from worldgauge import check, judge, lidar
    from worldgauge.scene import FRAMES

    scene, start = store.scene(clip, chunk), FRAMES * chunk
    rows, wanted = {}, defaultdict(list)
    for key, looks in judge.asked(scene, range(0, FRAMES, 2)).items():
        if scene.kinds[key] not in check.PEOPLE:
            continue
        here = spread(looks)
        wide = next(o.size[1] for o in scene.objects(here[0][0]) if o.id == key)
        rows[key] = {
            "clip": clip, "chunk": chunk, "object": key, "kind": scene.kinds[key], "wide": round(float(wide), 2), "looks": len(looks),
            "metres": round(float(np.median([s.distance for _, s in looks])), 1),
            "height": round(float(np.median([s.outline[3] - s.outline[1] for _, s in looks])), 1),
            "frames": [int(f) for f, _ in here], "outlines": [np.round(s.outline, 2).tolist() for _, s in here], "beams": [None] * EACH,
        }  # fmt: skip
        if rows[key]["metres"] > NEAR:
            continue
        for i, (frame, _) in enumerate(here):
            label = lidar.nearest(start + frame, start + FRAMES - 1)
            wanted[max(label, -(-start // lidar.EVERY) * lidar.EVERY)].append((key, i))
    if wanted:
        for sweep in lidar.sweeps(clip, wanted):
            things = {o.id: o for o in scene.objects(sweep.label - start)}
            for key, i in wanted[sweep.label]:
                if key in things:
                    met = lidar.beams(sweep, things[key])
                    rows[key]["beams"][i] = [met.towards, met.before, met.on]
    return list(rows.values())


def look(path, out, part="1/1"):
    from worldgauge import cosmos

    store, (n, parts) = cosmos.Store(DATA), map(int, part.split("/"))
    clips = defaultdict(list)
    for r in table(path):
        clips[r["clip"]].append(int(r["chunk"]))

    def whole(clip):
        had = (DATA / "all_object_info" / f"{clip}.tar").exists()
        try:
            if not (had or store.has_labels(clip)):
                return [{"clip": clip, "chunks": clips[clip], "looked": "no labels"}]
            rows = [r for chunk in clips[clip] for r in one(store, clip, chunk)]
        except Exception as error:  # noqa: BLE001  (the network, or a file that is not whole: looked at again in another run)
            return [{"clip": clip, "chunks": clips[clip], "looked": f"failed, {type(error).__name__}: {error}"}]
        if not had:
            store.forget(clip)
        return [{"clip": clip, "chunks": clips[clip], "looked": "yes"}, *rows]

    with ThreadPoolExecutor(4) as pool, Path(out).open("w") as file:
        for i, rows in enumerate(pool.map(whole, sorted(clips)[n - 1 :: parts]), 1):
            file.writelines(json.dumps(r) + "\n" for r in rows)
            if i % 20 == 0:
                print(i, "clips", flush=True)


def plain(row):
    """Whether the laser saw them in at least four of the six stills."""
    return sum(b is not None and b[0] >= BEAMS and b[1] <= BEFORE * b[0] for b in row["beams"]) >= STILLS


def draw(index, asked, out, *looked, seed=0):
    out, every = Path(out), [r for path in looked for r in lines(path)]
    state = {(r["clip"], c): r["looked"] for r in every if "looked" in r for c in r["chunks"]}
    want = {(r["clip"], int(r["chunk"])) for r in table(asked)}
    seen = {s for s, how in state.items() if not how.startswith("failed")}
    if want - seen or seen - want:
        raise SystemExit(f"{len(want - seen)} stretches were not looked at, {len(seen - want)} were not asked for")
    people = {tuple(r[k] for k in WHO): r for r in every if "object" in r}
    print(len(want), "stretches looked at,", sum(state[s] == "no labels" for s in want), "of them without labels;", len(people), "people on foot or riding who can be asked about")
    near = [r for r in people.values() if r["metres"] <= NEAR]
    walk = [r for r in near if r["wide"] <= CABIN or r["kind"] != "Rider"]
    good = sorted((r for r in walk if plain(r)), key=lambda r: tuple(r[k] for k in WHO))
    print(len(near), "within 30 m,", len(near) - len(walk), "of them riders in a cabin;", len(good), "of the others in plain view")
    by_drive, rng, drawn = defaultdict(list), np.random.default_rng(seed), set()
    for s in sorted({(r["clip"], r["chunk"]) for r in good}):
        by_drive[drive(s[0])].append(s)
    for d in sorted(by_drive):
        drawn.add(by_drive[d][rng.integers(len(by_drive[d]))])
    out.mkdir(parents=True, exist_ok=True)
    write(out / "candidates.jsonl", good)
    mine = [r | {"stretches": len(by_drive[drive(r["clip"])])} for r in good if (r["clip"], r["chunk"]) in drawn]
    write(out / "people.jsonl", mine)
    videos = [r for r in table(index) if named(r["name"]) in drawn]
    assert len(videos) == 7 * len(drawn), "not all seven videos of every stretch"
    with (out / "sample.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, videos[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(videos)
    print("they are in", sum(map(len, by_drive.values())), "stretches on", len(by_drive), "drives")
    print("drawn:", len(drawn), "stretches with", len(mine), "of these people", dict(Counter(r["kind"] for r in mine)), "and", len(videos), "videos")


def aside(path, out, part="1/1"):
    from pictures import beside
    from worldgauge import cosmos

    store, (n, parts), people = cosmos.Store(DATA), map(int, part.split("/")), defaultdict(list)
    for r in lines(path):
        people[r["clip"], r["chunk"]].append(r)

    def whole(stretch):
        clip, chunk = stretch
        had, found = (DATA / "all_object_info" / f"{clip}.tar").exists(), []
        scene = store.scene(clip, chunk)
        for r in people[stretch]:
            place = beside([(f, scene.look(f)[r["object"]]) for f in r["frames"]], scene, np.random.default_rng([0, *f"{clip}_{chunk}_{r['object']}".encode()]))
            found.append({k: r[k] for k in (*WHO, "frames")} | {"outlines": place and [np.round(o, 2).tolist() for _, o in place]})
        if not had:
            store.forget(clip)
        return found

    with ThreadPoolExecutor(4) as pool:
        write(out, [r for some in pool.map(whole, sorted(people)[n - 1 :: parts]) for r in some])


def controls(out, *found, seed=0):
    out, rng, free, per = Path(out), np.random.default_rng(seed), defaultdict(list), (*WHO, "frames", "outlines")
    people, every = lines(out / "people.jsonl"), sorted((r for path in found for r in lines(path)), key=lambda r: tuple(r[k] for k in WHO))
    assert [[r[k] for k in (*WHO, "frames")] for r in every] == [[r[k] for k in (*WHO, "frames")] for r in people], "not of the same people"
    for r in every:
        if r["outlines"]:
            free[r["clip"], r["chunk"]].append(r)
    beside = [free[s][rng.integers(len(free[s]))] for s in sorted(free)]
    write(out / "places.jsonl", [{"set": name} | {k: r[k] for k in per} for name, of in (("people", people), ("beside", beside)) for r in of])
    print(sum(bool(r["outlines"]) for r in every), "of", len(every), "people have a free place beside them; one in each of", len(beside), "stretches is taken")


if __name__ == "__main__":
    {"stretches": stretches, "look": look, "draw": draw, "aside": aside, "controls": controls}[sys.argv[1]](*sys.argv[2:])
