from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import os
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from worldgauge import (
    archive,
    ask,
    check,
    cosmos,
    decoy,
    deep,
    detect,
    ground,
    judge,
    lidar,
    lift,
    overlap,
    paste,
    readers,
    repair,
    road,
    sheets,
    stage,
    street,
    tally,
)
from worldgauge.scene import FRAMES, HEIGHT, WIDTH, Scene

_CLOSER = judge.Rules(share=0.3, height=16, margin=0)  # who is worth a closer look


def _rows(path: Path) -> Iterator[dict]:
    """The lines of a JSON Lines file, which may be compressed."""
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as lines:
        yield from map(json.loads, lines)


def _index(args: argparse.Namespace) -> None:
    file = archive.RemoteFile(cosmos.CONDITIONS if args.conditions else cosmos.VIDEOS)
    started = time.monotonic()

    def progress(files: int) -> None:
        if files % 500 == 0:
            print(f"{files} files, {time.monotonic() - started:.0f} s", file=sys.stderr, flush=True)

    entries = archive.build_index(file, progress=progress)
    archive.save_index((e for e in entries if e.size), args.out)


def _with_people(survey: Path, metres: float) -> set[tuple[str, int]]:
    """The stretches in which someone on foot or on two wheels comes this close, at least 40 pixels tall."""
    rows = _rows(survey)
    return {
        (row["clip"], row["chunk"])
        for row in rows
        if row.get("kind") in ("Person", "Rider") and row["metres"] <= metres and row["height"] >= 40
    }


def _sample(args: argparse.Namespace) -> None:
    """Stretches of road drawn at random, each with the videos of all seven weathers."""
    sets: dict[tuple[str, int], list[archive.Entry]] = {}
    for entry in archive.load_index(args.index):
        video = cosmos.Video.named(entry.name)
        sets.setdefault((video.clip, video.chunk), []).append(entry)
    used = {cosmos.Video.named(e.name).clip for path in args.without for e in archive.load_index(path)}
    wanted = _with_people(args.survey, args.people_within) if args.survey else sets.keys()
    # One stretch per clip, so that no scene counts twice, and either half of it.
    chunks: dict[str, list[int]] = {}
    for (clip, chunk), entries in sorted(sets.items()):
        if len(entries) == 7 and clip not in used and (clip, chunk) in wanted:
            chunks.setdefault(clip, []).append(chunk)
    rng, store = np.random.default_rng(args.seed), cosmos.Store(args.data)
    drawn = ((str(clip), int(rng.choice(chunks[clip]))) for clip in rng.permutation(sorted(chunks)))
    kept = itertools.islice((s for s in drawn if store.has_labels(s[0])), args.stretches)
    archive.save_index((e for s in kept for e in sorted(sets[s], key=lambda e: e.name)), args.out)


def _own(args: argparse.Namespace) -> dict[cosmos.Video, Path]:
    """Videos that were made elsewhere from scenes of the dataset. Their names say which."""
    import av

    out = {}
    for path in sorted(args.videos.glob("*.mp4")):
        try:
            video = cosmos.Video.named(path.name)
        except (IndexError, ValueError):
            raise SystemExit(f"{path}: call it CLIP_CHUNK_NAME.mp4, by the clip and chunk of its scene") from None
        if not video.clip.startswith(args.clip or "") or args.chunk not in (None, video.chunk):
            continue
        with av.open(str(path)) as file:
            of = file.streams.video[0].codec_context
            size = of.width, of.height
        if size != (WIDTH, HEIGHT):
            raise SystemExit(f"{path}: {size[0]} x {size[1]} pixels, scale the whole view to {WIDTH} x {HEIGHT}")
        out |= {video: path} if args.weather in (None, video.weather) else {}
    if not out:
        raise SystemExit(f"no such videos in {args.videos}")
    return out


def _wanted(args: argparse.Namespace, store: cosmos.Store) -> dict[cosmos.Video, Path]:
    """The videos of one stretch of road, or a share of the whole sample or of one's own."""
    part, parts = args.part
    if getattr(args, "videos", None):
        return dict(itertools.islice(_own(args).items(), part - 1, None, parts))
    return _videos(args, store) if args.clip else store.videos(archive.load_index(args.sample)[part - 1 :: parts])


def _small(scene: Scene, frame: int) -> list[tuple[int, int, int]]:
    """Squares of the frame to look closer at: all places where the scene has somebody small."""
    kinds = {o.id: o.kind for o in scene.objects(frame)}
    outlines = [
        sight.outline
        for key, sight in scene.look(frame).items()
        if kinds[key] in judge.MATCHES and judge.in_question(sight, _CLOSER)
    ]
    return detect.closer(outlines, WIDTH, HEIGHT)


def _detect(args: argparse.Namespace) -> None:
    """Looks at whole frames, and closer at every place where the scene has somebody small."""
    store, detector = cosmos.Store(args.data), detect.Detector(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for video, path in _wanted(args, store).items():
            started, scene = time.monotonic(), store.scene(video.clip, video.chunk)
            for i, frame in detect.frames(path, range(args.every // 2, FRAMES, args.every)):
                found = [
                    [d.kind, round(d.score, 3), [round(float(v), 1) for v in d.box]]
                    for d in detector(frame, squares=_small(scene, i) if args.closer else ())
                ]
                out.write(json.dumps({"video": str(video), "frame": i, "found": found}) + "\n")
            print(f"{video}: {time.monotonic() - started:.1f} s", file=sys.stderr, flush=True)


def _beside(look: judge.Look) -> list[float] | None:
    """How far each side of what was found is from where it should be, by the height of the outline."""
    if not look.there:
        return None
    left, top, right, bottom = (look.found.box - look.outline) / (look.outline[3] - look.outline[1])
    return [round(float(v), 2) for v in (left, top, right, bottom)]


def _findings(video: cosmos.Video, verdict: judge.Verdict) -> list[dict]:
    """One line per object and one per road user that the scene does not have."""
    where = {"clip": video.clip, "chunk": video.chunk, "weather": video.weather}
    rows = []
    for f in verdict.findings:
        shift = f.shift()
        rows.append(
            where
            | {"object": f.object, "kind": f.kind, "metres": round(f.distance, 1), "state": f.state}
            | {"drawn": round(f.drawn, 3), "looks": [[look.frame, look.there] for look in f.looks]}
            | {"boxes": [_beside(look) for look in f.looks], "rival": f.rival if f.state == "unclear" else None}
            | {"pasted": f.pasted}
            | {"shift": shift and [round(shift.right, 2), round(shift.beyond, 2), round(shift.doubt, 2)]}
        )
    for s in verdict.strangers:
        box = [round(float(v), 1) for v in s.found.box]
        rows.append(where | {"stranger": s.found.kind, "frame": s.frame, "score": s.found.score, "box": box})
    return rows


Seen = dict[cosmos.Video, dict[int, list[detect.Detection]]]
Filled = dict[cosmos.Video, dict[int, dict[str, float]]]


def _seen(found: Path, confirmed: Path | None = None) -> tuple[Seen, Filled]:
    """What the detector found in each frame of each video, from its output or a folder with it, and what a second
    model says of that and of the places of all objects."""
    seen: Seen = {}
    filled: Filled = {}
    for path in sorted([*found.rglob("*.jsonl"), *found.rglob("found.jsonl.gz")]) if found.is_dir() else [found]:
        for row in _rows(path):
            boxes = [detect.Detection(kind, score, np.array(box)) for kind, score, box in row["found"]]
            seen.setdefault(cosmos.Video.named(row["video"]), {})[row["frame"]] = boxes
    for row in _rows(confirmed) if confirmed else ():
        video, frame = cosmos.Video.named(row["video"]), row["frame"]
        filled.setdefault(video, {})[frame] = row["places"]
        boxes = seen[video][frame]
        seen[video][frame] = [replace(d, shown=share) for d, share in zip(boxes, row["found"], strict=True)]
    return seen, filled


def _verdicts(args: argparse.Namespace, store: cosmos.Store) -> dict[cosmos.Video, Callable[[], list[dict]]]:
    """What there is to say of each video, from all that was found in it."""
    seen, filled = _seen(args.found, args.confirmed)
    pasted: dict[tuple[str, str], list[bool]] = {}
    for row in _rows(args.pasted) if args.pasted else ():
        found = row["score"] > 0 or row["shown"] >= judge.Rules().shown
        pasted.setdefault((row["video"], row["object"]), []).append(found)

    def one(video: cosmos.Video) -> list[dict]:
        verdict = judge.judge(store.scene(video.clip, video.chunk), seen[video], filled=filled.get(video))
        for f in verdict.findings:
            if looks := pasted.get((str(video), f.object)):
                f.pasted = sum(looks), len(looks)
        return _findings(video, verdict)

    return {video: partial(one, video) for video in sorted(seen)}


def _judge(args: argparse.Namespace) -> None:
    """One line per object and video, and one per road user that the scene does not have."""

    with ThreadPoolExecutor(8) as pool, args.out.open("w") as out:
        for rows in pool.map(lambda verdict: verdict(), _verdicts(args, cosmos.Store(args.data)).values()):
            out.writelines(json.dumps(row) + "\n" for row in rows)


def _repair(args: argparse.Namespace) -> None:
    """The labels of every video without whoever it does not show, and the boxes of the others in the picture."""
    judged: dict[cosmos.Video, list[dict]] = {}
    for row in _rows(args.judged):
        judged.setdefault(cosmos.Video(row["clip"], row["chunk"], row["weather"]), []).append(row)
    store = cosmos.Store(args.data)
    (args.out / "labels").mkdir(parents=True, exist_ok=True)

    def one(video: cosmos.Video) -> list[tuple[cosmos.Video, int, list[dict]]]:
        said = {row["object"]: row["state"] for row in judged[video] if "object" in row}
        tar = repair.labels(store.label("all_object_info", video.clip), video, said)
        (args.out / f"labels/{video}.tar").write_bytes(tar)
        found = repair.boxes(store.scene(video.clip, video.chunk), judged[video])
        return [(video, frame, here) for frame, here in found.items()]

    with ThreadPoolExecutor(4) as pool:
        frames = itertools.chain.from_iterable(pool.map(one, sorted(judged)))
        (args.out / "boxes.json").write_text(json.dumps(repair.coco(frames)))


def _witness(args: argparse.Namespace) -> None:
    """How much of every object that was asked about the real car's LiDAR could see."""
    asked: dict[tuple[str, int], dict[int, set[str]]] = {}
    for look in check.looks(_rows(args.judged)):
        asked.setdefault((look.video.clip, look.video.chunk), {}).setdefault(look.frame, set()).add(look.object)
    store = cosmos.Store(args.data)

    def one(stretch: tuple[str, int]) -> list[dict]:
        clip, chunk = stretch
        scene, start = store.scene(clip, chunk), FRAMES * chunk
        frames: dict[int, list[int]] = {}
        for frame in asked[stretch]:
            label = lidar.nearest(start + frame, start + FRAMES - 1)
            frames.setdefault(max(label, -(-start // lidar.EVERY) * lidar.EVERY), []).append(frame)
        rows = []
        for sweep in lidar.sweeps(clip, frames):
            things = {o.id: o for o in scene.objects(sweep.label - start)}
            for frame in frames[sweep.label]:
                for key in sorted(asked[stretch][frame] & things.keys()):
                    seen = lidar.beams(sweep, things[key])
                    row = {"clip": clip, "chunk": chunk, "frame": frame, "object": key, "towards": seen.towards}
                    rows.append(row | {"before": seen.before, "on": seen.on})
        return rows

    with ThreadPoolExecutor(5) as pool, args.out.open("w") as out:
        for rows in pool.map(one, sorted(asked)):
            out.writelines(json.dumps(row) + "\n" for row in rows)


def _cases(args: argparse.Namespace) -> None:
    judged = _rows(args.judged)
    cases = check.draw(check.looks(judged), args.people, args.vehicles, args.twice, args.seed)
    needed, store = {c.video for c in cases}, cosmos.Store(args.data)
    entries = [e for e in archive.load_index(args.sample) if cosmos.Video.named(e.name) in needed]
    check.write(cases, store, store.videos(entries), args.out)


def _trust(args: argparse.Namespace) -> None:
    answers = {row["id"]: row["answer"] for row in _rows(args.answers)}
    every, cases = check.looks(_rows(args.judged)), check.kept(_rows(args.cases))
    if args.witness:
        some = check.in_the_open(_rows(args.judged), _rows(args.witness), args.within)
        every = [c for c in every if c in some]
        answers = {number: answer for number, answer in answers.items() if cases[number] in some}
    result = check.report(every, cases, answers)
    print(json.dumps(result, indent=2))


def _tally(args: argparse.Namespace) -> None:
    said = tally.by_weather(_rows(args.judged))
    if args.looked:
        said["looked"] = tally.by_reader(_rows(args.judged), _rows(args.looked))
    result = json.dumps(said, indent=2)
    print(result)
    if args.out:
        args.out.write_text(result + "\n")


def _stills(args: argparse.Namespace, store: cosmos.Store) -> Iterator[tuple]:
    """Of every place in every video of the sample."""
    cutouts = paste.load(args.cutouts) if args.cutouts else ()
    videos = sorted(_wanted(args, store).items())
    for (clip, chunk), some in itertools.groupby(videos, key=lambda item: (item[0].clip, item[0].chunk)):
        scene = store.scene(clip, chunk)
        where = sheets.places(scene, args.within, vehicles=args.vehicles, beside=bool(cutouts))
        for video, path in some if where else ():
            for place, picture in sheets.cut(path, scene, where, cutouts):
                row = {"set": place.set, "clip": clip, "chunk": chunk, "weather": video.weather}
                row |= {"object": place.object, "kind": place.kind, "metres": place.metres}
                row |= {"height": place.height, "frames": place.frames}
                yield f"{place.set}/{video}_{place.object.replace(':', '-')}.jpg", picture, row
        print(f"{clip}_{chunk}: {len(where)} places", file=sys.stderr, flush=True)


def _judged(args: argparse.Namespace, store: cosmos.Store) -> Iterator[tuple]:
    """Of the looks that a person has judged."""
    cases, answers = check.kept(_rows(args.cases)), {r["id"]: r["answer"] for r in _rows(args.answers)}
    needed = {case.video for case in cases.values() if case.kind in check.PEOPLE}
    entries = [e for e in archive.load_index(args.sample) if cosmos.Video.named(e.name) in needed]
    for i, (numbers, picture) in enumerate(sheets.exam(cases, store, store.videos(entries))):
        person = [answers[number] for number in numbers]
        yield f"exam/{i:02}.jpg", picture, {"set": "exam", "cases": numbers, "person": person}


def _sheets(args: argparse.Namespace) -> None:
    """Pictures for a reader, and `key.jsonl`, which says what they show and is not for the reader."""
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "key.jsonl").open("w") as key:
        for file, picture, row in (_judged if args.cases else _stills)(args, cosmos.Store(args.data)):
            (args.out / file).parent.mkdir(exist_ok=True)
            picture.save(args.out / file, quality=92, subsampling=0)
            key.write(json.dumps({"file": file} | row) + "\n")


def _ask(args: argparse.Namespace) -> None:
    """Every sheet that this reader has not answered yet. Each answer is kept at once, so it can go on later."""
    name, key = args.name or args.model, os.environ[args.key_from] if args.key_from else None
    reader = ask.Reader(args.url, args.model, key=key, extra=args.extra)
    rows = [(r.pop("file"), r) for r in _rows(args.sheets / "key.jsonl")]
    before = _rows(args.out) if args.out.exists() else ()
    had = {readers.which(r) for r in before if name in r["said"]}
    left = [(file, r) for file, r in rows if readers.which(r) not in had]

    def look(one: tuple[str, dict]) -> list[str] | None:
        file, row = one
        return reader((args.sheets / file).read_bytes(), vehicles=row["set"] == "vehicles")

    without = []
    with ThreadPoolExecutor(args.at_once) as pool, args.out.open("a") as out:
        for (file, row), words in zip(left, pool.map(look, left), strict=True):
            if words:
                out.write(json.dumps(row | {"said": {name: words}}) + "\n")
                out.flush()
            else:
                without.append(file)
    answered = len(left) - len(without)
    print(f"{name}: {answered} sheets answered now, {len(rows) - len(left)} before", file=sys.stderr)
    if without:
        raise SystemExit("no answer in the form asked for to\n" + "\n".join(without))


def _readers(args: argparse.Namespace) -> None:
    looked = readers.together(r for path in args.looked for r in _rows(path))
    if args.each:
        args.each.parent.mkdir(parents=True, exist_ok=True)
        with args.each.open("w") as out:
            for r in looked:
                row = {key: value for key, value in r.items() if key not in ("said", "height", "frames")}
                out.write(json.dumps(row | {"state": readers.state(r["said"])}) + "\n")
    if all("person" in r for r in looked):
        said = readers.exam(looked)
    elif args.prompts:
        with gzip.open(args.prompts, "rt", newline="") as lines:
            prompts = {(r["clip"], int(r["chunk"]), r["weather"]): r["people"] for r in csv.DictReader(lines)}
        said = readers.by_prompt(looked, prompts)
    else:
        said = readers.by_weather(looked)
    print(json.dumps(said, indent=2))


def _overlap(args: argparse.Namespace) -> None:
    part, parts = args.part
    by_video: dict[cosmos.Video, dict[str, check.Case]] = {}
    for number, case in check.kept(_rows(args.cases)).items():
        by_video.setdefault(case.video, {})[number] = case
    mine = sorted(by_video)[part - 1 :: parts]
    entries = [e for e in archive.load_index(args.sample) if cosmos.Video.named(e.name) in mine]
    store, segment = cosmos.Store(args.data), overlap.Segmenter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for video, path in store.videos(entries).items():
            scene, cases = store.scene(video.clip, video.chunk), by_video[video]
            for i, frame in detect.frames(path, {c.frame for c in cases.values()}):
                started, classes, boxes = time.monotonic(), segment(frame), scene.boxes(i)
                for number, case in cases.items():
                    if case.frame == i:
                        value = overlap.score(classes, boxes[case.object], case.kind)
                        out.write(json.dumps({"id": number, "score": round(value, 4)}) + "\n")
                print(f"{video} {i}: {time.monotonic() - started:.1f} s", file=sys.stderr, flush=True)


def _segment(args: argparse.Namespace) -> None:
    """The class of every pixel, one picture for each frame that `detect` looks at too."""
    from PIL import Image

    store, segment = cosmos.Store(args.data), overlap.Segmenter()
    for video, path in _wanted(args, store).items():
        folder = args.out / str(video)
        folder.mkdir(parents=True, exist_ok=True)
        for i, frame in detect.frames(path, range(args.every // 2, FRAMES, args.every)):
            started = time.monotonic()
            Image.fromarray(segment(frame).astype(np.uint8)).save(folder / f"{i:03}.png", optimize=True)
            print(f"{video} {i}: {time.monotonic() - started:.1f} s", file=sys.stderr, flush=True)


def _classes(folder: Path, video: cosmos.Video, frame: int) -> np.ndarray:
    """What every pixel of a frame shows, as `segment` wrote it."""
    from PIL import Image

    return np.asarray(Image.open(folder / str(video) / f"{frame:03}.png"))


def _places(scene: Scene, frame: int, every: list[np.ndarray]) -> list[dict[str, float]]:
    """How much of each object's place shows somebody, in the same frame of several videos."""
    kinds = {o.id: o.kind for o in scene.objects(frame) if o.kind in judge.MATCHES}
    places = {key: place for key, place in scene.boxes(frame).items() if key in kinds and place.any()}
    return [
        {key: round(overlap.filled(classes[place], kinds[key]), 3) for key, place in places.items()}
        for classes in every
    ]


def _confirm(args: argparse.Namespace) -> None:
    """For every frame, how much of each detection and of each object's place shows somebody."""
    (seen, _), store = _seen(args.found), cosmos.Store(args.data)

    def one(video: cosmos.Video) -> list[dict]:
        rows, scene = [], store.scene(video.clip, video.chunk)
        for frame, found in sorted(seen[video].items()):
            classes = _classes(args.segments, video, frame)
            boxes = [np.r_[np.floor(d.box[:2]), np.ceil(d.box[2:])].clip(0).astype(int) for d in found]
            inside = [classes[top:bottom, left:right] for left, top, right, bottom in boxes]
            shares = [round(overlap.filled(part, d.kind), 3) for part, d in zip(inside, found, strict=True)]
            [places] = _places(scene, frame, [classes])
            rows.append({"video": str(video), "frame": frame, "found": shares, "places": places})
        return rows

    videos = [video for video in sorted(seen) if (args.segments / str(video)).is_dir()]
    with ThreadPoolExecutor(4) as pool, gzip.open(args.out, "wt") as out:
        for rows in pool.map(one, videos):
            out.writelines(json.dumps(row) + "\n" for row in rows)


def _cutouts(args: argparse.Namespace) -> None:
    """People whom the generator drew, out of a few frames of each video."""
    (seen, _), store = _seen(args.found, args.confirmed), cosmos.Store(args.data)
    rng, cutouts = np.random.default_rng(args.seed), []
    for video, path in store.videos(archive.load_index(args.sample)).items():
        boxes = {frame: some for frame, found in seen[video].items() if (some := paste.standing(found))}
        frames = rng.permutation(sorted(boxes))[: args.frames].tolist()
        for i, frame in detect.frames(path, frames):
            classes = _classes(args.segments, video, i)
            cutouts += [c for box in boxes[i] if (c := paste.cut(str(video), i, frame, classes, box))]
    paste.save(cutouts, args.out)
    print(f"{len(cutouts)} people")


def _paste(args: argparse.Namespace) -> None:
    """Pastes people where somebody is missing, and has both models look again."""
    from PIL import Image

    (seen, filled), store = _seen(args.found, args.confirmed), cosmos.Store(args.data)
    detector, segment = detect.Detector(args.model), overlap.Segmenter()
    cutouts = paste.load(args.cutouts)
    for folder in (args.out.parent, *([args.keep] if args.keep else [])):
        folder.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for video, path in _wanted(args, store).items():
            scene, rng = (
                store.scene(video.clip, video.chunk),
                np.random.default_rng([args.seed, *str(video).encode()]),
            )
            findings = judge.judge(scene, seen[video], filled=filled.get(video)).findings
            gone = {
                f.object: (f.kind, {look.frame: look for look in f.looks if look.there is False})
                for f in findings
                if f.state == "missing" and f.kind in ("Person", "Rider")
            }
            wanted = paste.chosen({key: sorted(looks) for key, (_, looks) in gone.items()}, args.looks)
            for i, frame in detect.frames(path, wanted):
                started = time.monotonic()
                here = {key: looks[i] for key, (_, looks) in gone.items() if i in looks}
                sights, shapes, boxes, lent = scene.look(i), scene.boxes(i), {}, {}
                for key, look in sorted(here.items(), key=lambda item: -item[1].distance):
                    hidden, high = paste.hidden(sights, shapes, key, gone), look.outline[3] - look.outline[1]
                    lent[key] = paste.alike(cutouts, video.weather, high, rng)
                    boxes[key] = paste.place(lent[key], look.outline)
                    frame = paste.pasted(frame, lent[key], look.outline, hidden)
                if args.keep:
                    Image.fromarray(frame).save(args.keep / f"{video}_{i:03}.png")
                found, [places] = detector(frame, squares=_small(scene, i)), _places(scene, i, [segment(frame)])
                for key, box in boxes.items():
                    row = {"video": str(video), "frame": i, "object": key}
                    row |= {"from": [lent[key].video, lent[key].frame], "box": box.round(1).tolist()}
                    row |= {"score": round(paste.found(box, found, gone[key][0]), 3), "shown": places.get(key, 0)}
                    out.write(json.dumps(row) + "\n")
                print(f"{video} {i}: {time.monotonic() - started:.1f} s", file=sys.stderr, flush=True)


def _decoys(args: argparse.Namespace) -> None:
    """What the judge says of road users who are made up."""
    (seen, _), store = _seen(args.found, args.confirmed), cosmos.Store(args.data)
    stretches: dict[tuple[str, int], list[cosmos.Video]] = {}
    for video in sorted(seen):
        if not args.segments or (args.segments / str(video)).is_dir():
            stretches.setdefault((video.clip, video.chunk), []).append(video)

    def one(job: tuple[tuple[str, int], int]) -> list[dict]:
        (clip, chunk), draw = job
        videos, scene = stretches[clip, chunk], store.scene(clip, chunk)
        frames = sorted(set().union(*(seen[video] for video in videos)))
        made = decoy.among(scene, frames, np.random.default_rng([args.seed, draw, chunk, *clip.encode()]))
        filled: Filled = {video: {} for video in videos}
        for frame in frames if args.segments else ():
            here = [video for video in videos if frame in seen[video]]
            places = _places(made, frame, [_classes(args.segments, video, frame) for video in here])
            for video, shares in zip(here, places, strict=True):
                filled[video][frame] = shares
        rows = []
        for video in videos:
            for f in judge.judge(made, seen[video], filled=filled[video]).findings:
                if f.object.startswith(decoy.MARK):
                    of = f.object.removeprefix(decoy.MARK)
                    row = {"clip": clip, "chunk": chunk, "weather": video.weather, "draw": draw, "decoy": of}
                    row |= {"kind": f.kind, "ahead": made.steps[of][0], "left": made.steps[of][1]}
                    rows.append(row | {"metres": round(f.distance, 1), "state": f.state, "rival": f.rival})
        return rows

    every: list[dict] = []
    with ThreadPoolExecutor(4) as pool, args.out.open("w") as out:
        for rows in pool.map(one, itertools.product(sorted(stretches), range(args.draws))):
            out.writelines(json.dumps(row) + "\n" for row in rows)
            every += rows
    print(json.dumps(decoy.report(every, _rows(args.judged) if args.judged else ()), indent=2))


def _compare(args: argparse.Namespace) -> None:
    every, cases = check.looks(_rows(args.judged)), check.kept(_rows(args.cases))
    answers = {row["id"]: row["answer"] for row in _rows(args.answers)}
    first = {case: answers[number] for number, case in reversed(cases.items())}
    scores = {cases[row["id"]]: row["score"] for row in _rows(args.scores)}
    said = {
        "overlap": {case: scores[case] >= overlap.THERE for case in first},
        "worldgauge": {case: case.found for case in first},
    }
    result = {
        name: {
            title: check.compare(every, list(first.items()), said, people=people, counted=counted)
            for title, counted in (("in place", ("yes",)), ("or beside it", ("yes", "beside")))
        }
        for name, people in (("people", True), ("vehicles", False))
    }
    print(json.dumps(result, indent=2, default=lambda s: [round(v, 3) for v in (s.value, s.low, s.high)]))


def _videos(args: argparse.Namespace, store: cosmos.Store) -> dict[cosmos.Video, Path]:
    """The videos of one stretch of road, or only the one of a weather."""
    wanted = []
    for entry in archive.load_index(args.sample):
        video = cosmos.Video.named(entry.name)
        if video.clip.startswith(args.clip) and video.chunk == args.chunk:
            wanted += [entry] if getattr(args, "weather", None) in (None, video.weather) else []
    videos = store.videos(wanted)
    if len({video.clip for video in videos}) != 1:
        raise SystemExit(f"{len(videos)} videos match, of more or less than one clip")
    return videos


def _stage(args: argparse.Namespace) -> None:
    store = cosmos.Store(args.data)
    videos, verdicts = _videos(args, store), _verdicts(args, store)
    scene = store.scene(next(iter(videos)).clip, args.chunk)
    findings = [row for video in videos for row in verdicts[video]()]
    keys = stage.write(scene, store, videos, _plan(args, store, scene), findings, args.out)
    if args.pasted:
        _proofs(args, scene, videos, keys)


def _plan(args: argparse.Namespace, store: cosmos.Store, scene: Scene) -> Path:
    """The drawing of the scene from which Cosmos made its videos."""
    wanted = cosmos.Video(scene.clip, scene.chunk, "")
    entries = [entry for entry in archive.load_index(args.plans) if cosmos.Video.named(entry.name) == wanted]
    [plan] = store.videos(entries, conditions=True).values()
    return plan


def _proofs(
    args: argparse.Namespace, scene: Scene, videos: Mapping[cosmos.Video, Path], keys: Sequence[str]
) -> None:
    """A picture for everybody who is missing: their place, and the same with somebody pasted into it."""
    cutouts, rows, (seen, _) = paste.load(args.cutouts), list(_rows(args.pasted)), _seen(args.found)
    for video, path in videos.items():
        best: dict[str, tuple[float, dict]] = {}  # where both models see them well, and no others are near
        for row in (row for row in rows if row["video"] == str(video)):
            left, top, right, bottom = row["box"]
            others = [d.box for d in seen[video][row["frame"]] if d.kind == "person" and d.score > 0.3]
            gaps = [max(box[0] - right, left - box[2], 0) / (bottom - top) for box in others]
            inside = min(left, WIDTH - right) > bottom - top
            clear = row["score"] + row["shown"] + min([0.5, *gaps]) + 0.5 * inside
            if clear > best.get(row["object"], (-1,))[0]:
                best[row["object"]] = clear, row
        for i, frame in detect.frames(path, {row["frame"] for _, row in best.values()}):
            sights, shapes = scene.look(i), scene.boxes(i)
            for key, (_, row) in best.items():
                if row["frame"] == i:
                    outline, box = sights[key].outline, np.array(row["box"])
                    lent = [c for c in cutouts if [c.video, c.frame] == row["from"]]
                    one = min(lent, key=lambda c: np.abs(paste.place(c, outline) - box).sum())
                    after = paste.pasted(frame, one, outline, paste.hidden(sights, shapes, key, best))
                    name = f"{video.weather}.{keys.index(key)}.webp"
                    paste.pair(frame, after, box).save(args.out / name, quality=80, method=6)


def _prepare(args: argparse.Namespace) -> None:
    store = cosmos.Store(args.data)
    [(video, path)] = _videos(args, store).items()
    given = street.prepare(store.scene(video.clip, video.chunk), dict(detect.frames(path, map(int, street.KEYS))))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **given)


def _frames(args: argparse.Namespace) -> None:
    from PIL import Image

    [path] = _videos(args, cosmos.Store(args.data)).values()
    args.out.mkdir(parents=True, exist_ok=True)
    for frame, picture in detect.frames(path, range(FRAMES)):
        Image.fromarray(picture).save(args.out / f"{frame:03}.png")


def _complete(args: argparse.Namespace) -> None:
    from PIL import Image

    store = cosmos.Store(args.data)
    [path] = _videos(args, store).values()
    new = args.out / "video" / path.name
    new.parent.mkdir(parents=True, exist_ok=True)
    layers = (np.asarray(Image.open(args.people / f"{frame:03}.png").convert("RGBA")) for frame in range(FRAMES))
    old = (picture for _, picture in detect.frames(path, range(FRAMES)))
    stage.film(map(paste.over, old, layers), new, quality=14)


def _ground(scene: Scene) -> lidar.Ground:
    way = np.stack([scene.camera_pose(frame)[:3, 3] for frame in range(FRAMES)])
    return lidar.Ground.under(np.concatenate([lidar.still(s, scene) for s in lidar.along(scene)]), way)


def _away(args: argparse.Namespace) -> None:
    store = cosmos.Store(args.data)
    [(video, path)] = _videos(args, store).items()
    frames, measure = dict(detect.frames(path, range(FRAMES))), deep.Distances(args.code, args.weights)
    args.out.mkdir(parents=True, exist_ok=True)
    found = deep.away(store.scene(video.clip, video.chunk), frames, measure, *args.part)
    np.savez_compressed(args.out / f"away-{args.part[0]}.npz", **found)


def _names(args: argparse.Namespace) -> None:
    [path] = _videos(args, cosmos.Store(args.data)).values()
    (part, parts), look, found = args.part, deep.Names(), {}
    for frame, picture in detect.frames(path, np.array_split(np.arange(FRAMES), parts)[part - 1].tolist()):
        found[frame] = deep.named(*look(picture), look.kinds)
        print(f"frame {frame}: {found[frame][1].max()} things", file=sys.stderr, flush=True)
    names, owners = map(np.stack, zip(*found.values(), strict=True))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f"names-{part}.npz", frames=np.array(list(found)), names=names, owners=owners)


def _underfoot(args: argparse.Namespace) -> None:
    store = cosmos.Store(args.data)
    videos = _videos(args, store)
    scene = store.scene(next(iter(videos)).clip, args.chunk)
    hits = ground.hits(lidar.along(scene, lidar.EVERY), scene)
    with args.out.open("w") as out:
        for video in videos:
            names: dict[int, np.ndarray] = {}
            for path in sorted((args.names / video.weather).glob("*.npz")):
                with np.load(path) as part:
                    names |= zip(part["frames"].tolist(), part["names"], strict=True)
            for thing, (water, frames) in ground.on_water(scene, names).items():
                row = {"clip": video.clip, "chunk": video.chunk, "weather": video.weather, "object": thing}
                print(json.dumps(row | {"hits": hits[thing], "water": water, "frames": frames}), file=out)


def _lift(args: argparse.Namespace) -> None:
    store = cosmos.Store(args.data)
    [(video, path)] = _videos(args, store).items()
    scene = store.scene(video.clip, video.chunk)
    light = np.stack([frame[480:].mean(-1) for _, frame in detect.frames(path, range(0, FRAMES, 3))])
    given = lift.Given.read(args.given, scene, _ground(scene), lift.lowered(light))
    lift.write(given, lift.Painter(args.painter) if args.painter else None, args.out, args.parts)


def _rebuild(args: argparse.Namespace) -> None:
    """The fit does not see every tenth frame. Those tell how well it went."""
    from PIL import Image

    started = time.monotonic()
    store = cosmos.Store(args.data)
    [(video, path)] = _videos(args, store).items()
    unseen = set(range(5, FRAMES, 10)) - set(street.KEYS)
    frames = dict(detect.frames(path, sorted({*range(0, FRAMES, 2), *map(int, street.KEYS), *unseen})))
    classes, scene = street.outlined(street.classes(frames), frames), store.scene(video.clip, video.chunk)
    with np.load(args.network) as rebuilt:
        world = street.build(scene, rebuilt, classes, frames, _ground(scene))
    kept = {f: frames.pop(f) for f in unseen}
    before = street.likeness(world, kept)

    def tell(step: int, error: float) -> None:
        if step % 50 == 49:
            print(f"step {step + 1}: {error:.4f}, {time.monotonic() - started:.0f} s", file=sys.stderr, flush=True)

    street.fit(world, frames, args.steps, tell=tell)
    after = street.likeness(world, kept)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".street").write_bytes(street.pack(world))
    around = Image.fromarray((world.around.clip(0, 1) * 255).round().astype(np.uint8))
    around.save(args.out.with_suffix(".webp"), quality=88)
    left, away = street.details(world, frames, classes)
    Image.fromarray(left).save(args.out.with_suffix(".detail.webp"), quality=80, method=6)
    Image.fromarray(away).save(args.out.with_suffix(".far.webp"), lossless=True)
    row = {"clip": video.clip, "chunk": video.chunk, "weather": video.weather, "gaussians": len(world.cloud)}
    row |= {"unseen": {f: [round(before[f], 2), round(after[f], 2)] for f in sorted(kept)}}
    args.out.with_suffix(".json").write_text(json.dumps(row) + "\n")
    if args.look:
        side, above = np.eye(4), np.eye(4)
        side[:3, 3], above[:3, 3] = (-2.2, -1.2, 0), (2.5, -2.5, 3)
        f = sorted(kept)[len(kept) // 2]
        views = [kept[f] / 255, world.draw(f), *(world.draw(f, world.camera(f) @ v) for v in (side, above))]
        sheet = np.concatenate([np.concatenate(views[:2], 1), np.concatenate(views[2:], 1)])
        args.look.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((sheet.clip(0, 1) * 255).astype(np.uint8)).save(args.look, quality=92)


def _road(args: argparse.Namespace) -> None:
    """One sharp picture of the road from above. A place is seen in many frames, so not all of them are needed."""
    store = cosmos.Store(args.data)
    [video] = _videos(args, store)
    world = street.read(args.street, store.scene(video.clip, video.chunk))
    laid = road.lay(world, street.views(world.scene, args.frames, 3))
    args.out.write_bytes(laid.pack())
    print(f"{(laid.known > 0).mean():.0%} of {' x '.join(map(str, laid.known.shape))} known")


def _survey(args: argparse.Namespace) -> None:
    """What there is to ask about in clips drawn at random, from their labels alone."""
    stretches: dict[str, list[int]] = {}
    for entry in archive.load_index(args.index):
        video = cosmos.Video.named(entry.name)
        stretches.setdefault(video.clip, []).append(video.chunk)
    order = np.random.default_rng(args.seed).permutation(sorted(stretches))[: args.clips]
    store = cosmos.Store(args.data)

    def one(clip: str) -> list[dict]:
        if not store.has_labels(clip):
            return [{"clip": clip, "labels": False}]
        rows = []
        for chunk in sorted(stretches[clip]):
            scene = store.scene(clip, chunk)
            for key, looks in judge.asked(scene, range(args.every // 2, 121, args.every)).items():
                height = float(np.median([s.outline[3] - s.outline[1] for _, s in looks]))
                metres = float(np.median([s.distance for _, s in looks]))
                row = {"clip": clip, "chunk": chunk, "object": key, "kind": scene.kinds[key], "looks": len(looks)}
                rows.append(row | {"metres": round(metres, 1), "height": round(height)})
        store.forget(clip)
        return rows or [{"clip": clip, "labels": True}]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool, args.out.open("w") as out:
        for i, rows in enumerate(pool.map(one, map(str, order)), 1):
            out.writelines(json.dumps(row) + "\n" for row in rows)
            if i % 50 == 0:
                print(f"{i} clips", file=sys.stderr, flush=True)


def _videos_from(command: argparse.ArgumentParser) -> None:
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--sample", type=Path, help="videos of the dataset, as `sample` draws them")
    source.add_argument(
        "--videos", type=Path, help="or a folder of your own, from the same scenes: CLIP_CHUNK_NAME.mp4"
    )


def _part(text: str) -> tuple[int, int]:
    part, _, parts = text.partition("/")
    if not 1 <= int(part) <= int(parts):
        raise argparse.ArgumentTypeError("write it like 1/4")
    return int(part), int(parts)


def main() -> None:
    parser = argparse.ArgumentParser(prog="worldgauge", description=__import__("worldgauge").__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    index = commands.add_parser("index", help="find every video in NVIDIA's 713 GB archive")
    index.add_argument("--conditions", action="store_true", help="the drawings the videos were made from instead")
    index.add_argument("--out", type=Path, required=True)
    index.set_defaults(run=_index)

    sample = commands.add_parser("sample", help="draw stretches of road at random")
    sample.add_argument("--index", type=Path, required=True)
    sample.add_argument("--stretches", type=int, required=True)
    sample.add_argument("--seed", type=int, required=True)
    sample.add_argument("--survey", type=Path, help="draw only stretches of this survey that have people in them")
    sample.add_argument("--people-within", type=float, default=30, help="how close they must come, in metres")
    sample.add_argument("--without", type=Path, nargs="*", default=[], help="samples whose clips are not drawn")
    sample.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    sample.add_argument("--out", type=Path, required=True)
    sample.set_defaults(run=_sample)

    find = commands.add_parser("detect", help="find the road users in the sampled videos")
    _videos_from(find)
    find.add_argument("--model", type=Path, required=True, help="D-FINE as an ONNX file")
    find.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    find.add_argument("--closer", action="store_true", help="look closer where the scene has somebody small")
    find.add_argument("--out", type=Path, required=True)
    find.set_defaults(run=_detect)

    verdict = commands.add_parser("judge", help="compare what was found with the scenes")
    verdict.add_argument("--found", type=Path, required=True, help="the output of `detect`, or a folder with it")
    verdict.add_argument(
        "--confirmed", type=Path, help="the output of `confirm`, to say only what both models see"
    )
    verdict.add_argument(
        "--pasted", type=Path, help="that of `paste`, to call nobody missing who would be overlooked"
    )
    verdict.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    verdict.add_argument("--out", type=Path, required=True)
    verdict.set_defaults(run=_judge)

    mended = commands.add_parser("repair", help="write the labels without whoever the videos do not show")
    mended.add_argument("--judged", type=Path, required=True, help="the output of `judge`")
    mended.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    mended.add_argument("--out", type=Path, required=True, help="a folder")
    mended.set_defaults(run=_repair)

    witness = commands.add_parser("witness", help="ask the real car's LiDAR what hid the objects")
    witness.add_argument("--judged", type=Path, required=True, help="the output of `judge`")
    witness.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    witness.add_argument("--out", type=Path, required=True)
    witness.set_defaults(run=_witness)

    cases = commands.add_parser("cases", help="draw looks at objects for a person to judge by eye")
    cases.add_argument("--judged", type=Path, required=True, help="the output of `judge`")
    cases.add_argument("--sample", type=Path, required=True)
    cases.add_argument("--people", type=int, default=150)
    cases.add_argument("--vehicles", type=int, default=50)
    cases.add_argument("--twice", type=int, default=15, help="how many of them are shown a second time")
    cases.add_argument("--seed", type=int, required=True)
    cases.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    cases.add_argument("--out", type=Path, required=True)
    cases.set_defaults(run=_cases)

    trust = commands.add_parser("trust", help="correct what the detector found by what a person saw")
    trust.add_argument("--judged", type=Path, required=True, help="the output of `judge`")
    trust.add_argument("--cases", type=Path, required=True, help="`key.jsonl` from `cases`")
    trust.add_argument("--answers", type=Path, required=True, help="lines of an id and yes, beside, no or unsure")
    trust.add_argument("--witness", type=Path, help="the output of `witness`: count only what stood in plain view")
    trust.add_argument("--within", type=float, default=30, help="and this close, in metres")
    trust.set_defaults(run=_trust)

    sums = commands.add_parser("tally", help="count whom each weather leaves out")
    sums.add_argument("--judged", type=Path, required=True, help="the output of `judge`, for many videos")
    sums.add_argument("--looked", type=Path, help="what others saw at the same places, to compare with")
    sums.add_argument("--out", type=Path)
    sums.set_defaults(run=_tally)

    stills = commands.add_parser("sheets", help="cut six stills of every place in the videos for a reader")
    _videos_from(stills)
    stills.add_argument("--within", type=float, default=30, help="how close people must be, in metres")
    stills.add_argument("--vehicles", action="store_true", help="cars and trucks instead of people")
    stills.add_argument(
        "--cutouts", type=Path, help="also a free place beside each if there is one, empty and with one of these"
    )
    stills.add_argument(
        "--cases", type=Path, help="instead, the people among the looks in `key.jsonl` from `cases`"
    )
    stills.add_argument("--answers", type=Path, help="and what a person said of those, for the reader's exam")
    stills.add_argument("--clip", help="only this stretch of road; the start of its name is enough")
    stills.add_argument("--chunk", type=int, choices=(0, 1))
    stills.add_argument("--weather", choices=cosmos.WEATHERS)
    stills.add_argument("--part", type=_part, default=(1, 1), help="only this share of the videos, like 1/4")
    stills.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    stills.add_argument("--out", type=Path, required=True, help="a folder")
    stills.set_defaults(run=_sheets)

    model = commands.add_parser("ask", help="let a model that takes pictures look at the sheets")
    model.add_argument("--sheets", type=Path, required=True, help="the output of `sheets`")
    model.add_argument("--url", required=True, help="of an OpenAI-style server, like http://localhost:8000/v1")
    model.add_argument("--model", required=True, help="its name there")
    model.add_argument("--name", help="what to call this reader in the output, if not that")
    model.add_argument(
        "--key-from", metavar="VARIABLE", help="the environment variable that holds the key, if any"
    )
    model.add_argument(
        "--extra", type=json.loads, help="JSON to put into each request, like '{\"temperature\": 0}'"
    )
    model.add_argument("--at-once", type=int, default=4, help="how many sheets it is shown at the same time")
    model.add_argument("--out", type=Path, required=True, help="goes on where it stopped if it is there")
    model.set_defaults(run=_ask)

    others = commands.add_parser("readers", help="count where readers of stills see nobody: needs scipy")
    others.add_argument("--looked", type=Path, nargs="+", required=True, help="what they said of every still")
    others.add_argument("--prompts", type=Path, help="compare by what the prompt says of people, not by weather")
    others.add_argument("--each", type=Path, help="also write for every place who is missing there")
    others.set_defaults(run=_readers)

    fit = commands.add_parser("overlap", help="score looks by a segmentation: needs torch, transformers, scipy")
    fit.add_argument("--cases", type=Path, required=True, help="`key.jsonl` from `cases`")
    fit.add_argument("--sample", type=Path, required=True)
    fit.add_argument("--data", type=Path, default=Path("data"))
    fit.add_argument("--part", type=_part, default=(1, 1), help="such as 2/10")
    fit.add_argument("--out", type=Path, required=True)
    fit.set_defaults(run=_overlap)

    parts = commands.add_parser("segment", help="write what every pixel shows: needs torch, transformers, scipy")
    _videos_from(parts)
    parts.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    parts.add_argument("--out", type=Path, required=True, help="a folder")
    parts.set_defaults(run=_segment)
    for command in (find, parts):
        command.add_argument("--clip", help="only this stretch of road; the start of its name is enough")
        command.add_argument("--chunk", type=int, choices=(0, 1))
        command.add_argument("--weather", choices=cosmos.WEATHERS)
        command.add_argument("--part", type=_part, default=(1, 1), help="only this share of the videos, like 1/4")
        command.add_argument("--every", type=int, default=10, help="look at every n-th frame")

    both = commands.add_parser("confirm", help="hold what was found, and where nothing was, against `segment`")
    both.add_argument("--found", type=Path, required=True, help="the output of `detect`")
    both.add_argument("--segments", type=Path, required=True, help="the output of `segment`")
    both.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    both.add_argument("--out", type=Path, required=True, help="ends in .jsonl.gz")
    both.set_defaults(run=_confirm)

    people = commands.add_parser("cutouts", help="cut people whom the generator drew out of its videos")
    people.add_argument("--sample", type=Path, required=True)
    people.add_argument("--found", type=Path, required=True, help="the output of `detect`, or a folder with it")
    people.add_argument("--confirmed", type=Path, required=True, help="the output of `confirm`")
    people.add_argument("--segments", type=Path, required=True, help="that of `segment`")
    people.add_argument("--frames", type=int, default=4, help="of each video to take them from")
    people.add_argument("--seed", type=int, default=0)
    people.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    people.add_argument("--out", type=Path, required=True, help="ends in .png")
    people.set_defaults(run=_cutouts)

    proof = commands.add_parser("paste", help="see whether the missing would have been seen, had they been drawn")
    proof.add_argument("--sample", type=Path, required=True)
    proof.add_argument("--clip", help="only this stretch of road; the start of its name is enough")
    proof.add_argument("--chunk", type=int, choices=(0, 1))
    proof.add_argument("--weather", choices=cosmos.WEATHERS)
    proof.add_argument("--part", type=_part, default=(1, 1), help="only this share of the videos, like 1/4")
    proof.add_argument("--found", type=Path, required=True, help="the output of `detect`, or a folder with it")
    proof.add_argument("--confirmed", type=Path, required=True, help="the output of `confirm`")
    proof.add_argument("--cutouts", type=Path, required=True, help="the output of `cutouts`")
    proof.add_argument("--model", type=Path, required=True, help="as for `detect`")
    proof.add_argument("--looks", type=int, default=8, help="in how many frames somebody is pasted in each place")
    proof.add_argument("--seed", type=int, default=0)
    proof.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    proof.add_argument("--keep", type=Path, help="a folder for the frames with the pasted people")
    proof.add_argument("--out", type=Path, required=True)
    proof.set_defaults(run=_paste)

    fooled = commands.add_parser("decoys", help="see how often the judge finds road users who are made up")
    fooled.add_argument("--found", type=Path, required=True, help="the output of `detect`, or a folder with it")
    fooled.add_argument("--confirmed", type=Path, help="the output of `confirm`, and with it")
    fooled.add_argument("--segments", type=Path, help="that of `segment`, so that the second model is asked too")
    fooled.add_argument(
        "--judged", type=Path, help="the output of `judge`, to say how many of its finds are wrong"
    )
    fooled.add_argument("--draws", type=int, default=4, help="how often every road user gets a decoy")
    fooled.add_argument("--seed", type=int, default=0)
    fooled.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    fooled.add_argument("--out", type=Path, required=True)
    fooled.set_defaults(run=_decoys)

    against = commands.add_parser("compare", help="which of the two ways is right more often, by the judged looks")
    against.add_argument("--judged", type=Path, required=True, help="the output of `judge`")
    against.add_argument("--cases", type=Path, required=True, help="`key.jsonl` from `cases`")
    against.add_argument("--answers", type=Path, required=True)
    against.add_argument("--scores", type=Path, required=True, help="the output of `overlap`")
    against.set_defaults(run=_compare)

    show = commands.add_parser("stage", help="prepare a stretch of road for the viewer on the web: needs scipy")
    show.add_argument("--sample", type=Path, required=True)
    show.add_argument("--found", type=Path, required=True, help="the output of `detect`")
    show.add_argument("--confirmed", type=Path, help="the output of `confirm`")
    show.add_argument("--pasted", type=Path, help="the output of `paste`")
    show.add_argument("--cutouts", type=Path, help="and that of `cutouts`, to show both side by side")
    show.add_argument("--plans", type=Path, default=Path("index/conditions.csv.gz"), help="what Cosmos was given")
    show.add_argument("--clip", required=True, help="the start of its name is enough")
    show.add_argument("--chunk", type=int, choices=(0, 1), required=True)
    show.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    show.add_argument("--out", type=Path, required=True)
    show.set_defaults(run=_stage)

    feet = commands.add_parser(
        "ground", help="see whether videos paint water where the laser scanner hit the ground under a road user"
    )
    feet.add_argument("--sample", type=Path, required=True)
    feet.add_argument("--clip", required=True, help="the start of its name is enough")
    feet.add_argument("--chunk", type=int, choices=(0, 1), required=True)
    feet.add_argument(
        "--names", type=Path, required=True, help="a folder for every weather with what `names` wrote"
    )
    feet.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    feet.add_argument("--out", type=Path, required=True)
    feet.set_defaults(run=_underfoot)

    given = commands.add_parser("prepare", help="write what the network of `rebuild` needs of one video")
    again = commands.add_parser(
        "rebuild", help="make a street in 3D out of one video: needs torch, transformers, scipy"
    )
    every = commands.add_parser("frames", help="write every frame of one video")
    above = commands.add_parser("road", help="lay the frames on the road, as one sharp picture from above")
    whole = commands.add_parser(
        "complete", help="write one video with those in it whom it leaves out, for a folder like that of --data"
    )
    far = commands.add_parser(
        "away", help="measure how far away everything in one video is: needs torch, scipy, Depth Anything 3"
    )
    parts = commands.add_parser(
        "names", help="name the parts of every frame of one video: needs torch, torchvision, transformers"
    )
    higher = commands.add_parser(
        "lift", help="draw one video as a camera above the one that filmed would have seen it: needs scipy"
    )
    for command in (given, again, every, above, whole, far, parts, higher):
        command.add_argument("--sample", type=Path, required=True)
        command.add_argument("--clip", required=True, help="the start of its name is enough")
        command.add_argument("--chunk", type=int, choices=(0, 1), required=True)
        command.add_argument("--weather", choices=cosmos.WEATHERS, required=True)
        command.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
        command.add_argument("--out", type=Path, required=True)
    higher.add_argument(
        "--given",
        type=Path,
        required=True,
        help="a folder with what `rebuild/enlarge.py`, `away` and `names` wrote: `whole`, `away` and `names`",
    )
    higher.add_argument("--painter", type=Path, help="LaMa as an ONNX file, for what no frame shows")
    higher.add_argument("--parts", type=int, default=1, help="how many processes")
    higher.set_defaults(run=_lift)
    far.add_argument("--code", type=Path, required=True, help="github.com/ByteDance-Seed/depth-anything-3")
    far.add_argument("--weights", type=Path, required=True, help="a folder with config.json, model.safetensors")
    for command in (far, parts):
        command.add_argument("--part", type=_part, default=(1, 1), help="of the frames, such as 1/2")
    far.set_defaults(run=_away)
    parts.set_defaults(run=_names)
    given.set_defaults(run=_prepare)
    every.set_defaults(run=_frames)
    again.add_argument("--network", type=Path, required=True, help="the output of `rebuild/network.py`")
    again.add_argument("--steps", type=int, default=800, help="how long to fit the street to the video")
    again.add_argument("--look", type=Path, help="save a picture of the street next to the video")
    again.set_defaults(run=_rebuild)

    above.add_argument("--street", type=Path, required=True, help="the output of `rebuild`")
    above.add_argument(
        "--frames", type=Path, required=True, help="those of `frames`, enlarged by rebuild/enlarge.py"
    )
    above.set_defaults(run=_road)
    whole.add_argument("--people", type=Path, required=True, help="those whom rebuild/photograph.mjs drew")
    whole.set_defaults(run=_complete)

    survey = commands.add_parser("survey", help="list the objects to ask about in clips drawn at random")
    survey.add_argument("--index", type=Path, default=Path("index/conditions.csv.gz"))
    survey.add_argument("--clips", type=int, required=True)
    survey.add_argument("--seed", type=int, required=True)
    survey.add_argument("--every", type=int, default=10, help="look at every n-th frame")
    survey.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    survey.add_argument("--out", type=Path, required=True)
    survey.set_defaults(run=_survey)

    args = parser.parse_args()
    args.run(args)
