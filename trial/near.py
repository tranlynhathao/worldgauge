"""Who is near the car, and whether its laser scanner reached them. From the labels and the LiDAR alone: no video is opened.

    python near.py stretches SURVEY.jsonl OUT.csv SAMPLE.csv[.gz]...
        the stretches with somebody on foot or riding within 30 m, on drives that no clip of the samples comes from
    python near.py look STRETCHES.csv OUT.jsonl [PART/PARTS]
        everybody in them who can be asked about: six frames, the outline in each, and what the beams of the laser met
    python near.py draw INDEX.csv.gz OUT LOOKED.jsonl...
        one stretch for every drive, at random among those with somebody near and in plain view: OUT/people.jsonl with
        everybody in it who is near and in plain view, OUT/sample.csv with the seven videos of each stretch
    python near.py aside PEOPLE.jsonl OUT.jsonl [PART/PARTS]
        a free place beside everybody, found by `pictures.py` (the outline moved sideways to where nobody is labelled)
    python near.py controls OUT ASIDE.jsonl...
        OUT/places.jsonl for `pictures.py cut`: all people, and the place beside one of them in 60 stretches at random

Somebody can be asked about under the rules of `worldgauge judge`: at least 24 px tall, at most 40 % hidden by other
labelled objects, in at least 30 of the 121 frames. The six frames are spread evenly over all even ones of these. Trees,
walls and parked cars have no label, so the laser of the real car is asked as well: in one still somebody is in plain
view if at least 15 beams went towards them and something stopped at most 30 % of these before (the rule of
`worldgauge trust`), and in the stretch if that is so in at least four of the six stills. A rider wider than 1.2 m sits
in a cabin and looks like a small car, so nobody is asked about them.
"""

import csv
import gzip
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

NEAR, CABIN = 30, 1.2  # metres
BEAMS, BEFORE, STILLS, EACH = 15, 0.3, 4, 6
CONTROLS = 60  # stretches
DATA = Path(os.environ.get("WORLDGAUGE_DATA", "data"))


def table(path):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", newline="") as file:
        return list(csv.DictReader(file))


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def named(name):
    """Clip and chunk of a video, from its name in the index."""
    clip, chunk, _ = name.removeprefix("generation/").removesuffix(".mp4").replace("Golden_hour", "Golden").rsplit("_", 2)
    return clip, int(chunk)


def drive(clip):
    return clip.split("_")[0]


def stretches(survey, out, *samples):
    used = {drive(named(r["name"])[0]) for path in samples for r in table(path)}
    some = {(r["clip"], r["chunk"]) for r in lines(survey) if r.get("kind") in ("Person", "Rider") and r["metres"] <= NEAR and drive(r["clip"]) not in used}
    with Path(out).open("w", newline="") as file:
        csv.writer(file).writerows([("clip", "chunk"), *sorted(some)])
    print(len(used), "drives used before;", len(some), "stretches on", len({drive(c) for c, _ in some}), "others")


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
            "clip": clip, "chunk": chunk, "object": key, "kind": scene.kinds[key], "wide": round(float(wide), 2),
            "metres": round(float(np.median([s.distance for _, s in looks])), 1),
            "height": round(float(np.median([s.outline[3] - s.outline[1] for _, s in looks])), 1),
            "frames": [int(f) for f, _ in here], "outlines": [np.round(s.outline, 2).tolist() for _, s in here], "beams": [None] * EACH,
        }  # fmt: skip
        for i, (frame, _) in enumerate(here):
            label = lidar.nearest(start + frame, start + FRAMES - 1)
            wanted[max(label, -(-start // lidar.EVERY) * lidar.EVERY)].append((key, i))
    try:
        for sweep in lidar.sweeps(clip, wanted):
            things = {o.id: o for o in scene.objects(sweep.label - start)}
            for key, i in wanted[sweep.label]:
                if key in things:
                    met = lidar.beams(sweep, things[key])
                    rows[key]["beams"][i] = [met.towards, met.before, met.on]
    except Exception as error:  # noqa: BLE001  (whatever the network says, or no LiDAR)
        rows = {k: r | {"laser": f"{type(error).__name__}: {error}"} for k, r in rows.items()}
    return list(rows.values())


def look(path, out, part="1/1"):
    from worldgauge import cosmos

    store, (n, parts) = cosmos.Store(DATA), map(int, part.split("/"))
    clips = defaultdict(list)
    for r in table(path):
        clips[r["clip"]].append(int(r["chunk"]))

    def whole(clip):
        had = (DATA / "all_object_info" / f"{clip}.tar").exists()
        rows = [r for chunk in clips[clip] for r in one(store, clip, chunk)]
        if not had:
            store.forget(clip)
        return rows

    with ThreadPoolExecutor(4) as pool, Path(out).open("w") as file:
        for i, rows in enumerate(pool.map(whole, sorted(clips)[n - 1 :: parts]), 1):
            file.writelines(json.dumps(r) + "\n" for r in rows)
            print(i, "clips", flush=True)


def plain(row):
    """Whether the laser saw them in at least four of the six stills."""
    return sum(b is not None and b[0] >= BEAMS and b[1] <= BEFORE * b[0] for b in row["beams"]) >= STILLS


def draw(index, out, *looked, seed=0):
    out, people = Path(out), [r for path in looked for r in lines(path) if (r["wide"] <= CABIN or r["kind"] != "Rider") and r["metres"] <= NEAR and plain(r)]
    people.sort(key=lambda r: (r["clip"], r["chunk"], r["object"]))
    by_drive, rng, drawn = defaultdict(list), np.random.default_rng(seed), set()
    for s in sorted({(r["clip"], r["chunk"]) for r in people}):
        by_drive[drive(s[0])].append(s)
    for d in sorted(by_drive):
        drawn.add(by_drive[d][rng.integers(len(by_drive[d]))])
    mine = [r for r in people if (r["clip"], r["chunk"]) in drawn]
    out.mkdir(parents=True, exist_ok=True)
    write(out / "people.jsonl", mine)
    videos = [r for r in table(index) if named(r["name"]) in drawn]
    assert len(videos) == 7 * len(drawn), "not all seven videos of every stretch"
    with (out / "sample.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, videos[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(videos)
    print(len(people), "people near and in plain view, in", sum(map(len, by_drive.values())), "stretches on", len(by_drive), "drives")
    print("drawn:", len(drawn), "stretches with", len(mine), "of these people,", len(videos), "videos")


def write(path, some):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in some))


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
            found.append({k: r[k] for k in ("clip", "chunk", "object", "frames")} | {"outlines": place and [np.round(o, 2).tolist() for _, o in place]})
        if not had:
            store.forget(clip)
        return found

    with ThreadPoolExecutor(4) as pool:
        write(out, [r for some in pool.map(whole, sorted(people)[n - 1 :: parts]) for r in some])


def controls(out, *found, seed=0):
    out, rng, free, per = Path(out), np.random.default_rng(seed), defaultdict(list), ("clip", "chunk", "object", "frames", "outlines")
    people, every = lines(out / "people.jsonl"), sorted((r for path in found for r in lines(path)), key=lambda r: (r["clip"], r["chunk"], r["object"]))
    assert [(r["clip"], r["chunk"], r["object"], r["frames"]) for r in every] == [(r["clip"], r["chunk"], r["object"], r["frames"]) for r in people], "not of the same people"
    for r in every:
        if r["outlines"]:
            free[r["clip"], r["chunk"]].append(r)
    some = sorted(sorted(free)[i] for i in rng.permutation(len(free))[:CONTROLS])
    beside = [free[s][rng.integers(len(free[s]))] for s in some]
    write(out / "places.jsonl", [{"set": name} | {k: r[k] for k in per} for name, of in (("people", people), ("beside", beside)) for r in of])
    print(sum(bool(r["outlines"]) for r in every), "of", len(every), "people have a free place beside them, in", len(free), "stretches;", len(beside), "drawn")


if __name__ == "__main__":
    {"stretches": stretches, "look": look, "draw": draw, "aside": aside, "controls": controls}[sys.argv[1]](*sys.argv[2:])
