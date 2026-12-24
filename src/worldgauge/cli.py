from __future__ import annotations

import argparse
import gzip
import itertools
import json
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from worldgauge import archive, check, cosmos, detect, judge, lidar, overlap, road, stage, street
from worldgauge.scene import FRAMES, HEIGHT, WIDTH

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


def _wanted(args: argparse.Namespace, store: cosmos.Store) -> dict[cosmos.Video, Path]:
    """The videos of one stretch of road, or a share of the whole sample."""
    part, parts = args.part
    return _videos(args, store) if args.clip else store.videos(archive.load_index(args.sample)[part - 1 :: parts])


def _detect(args: argparse.Namespace) -> None:
    """Looks at whole frames, and closer at every place where the scene has somebody small."""
    store, detector = cosmos.Store(args.data), detect.Detector(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for video, path in _wanted(args, store).items():
            started, scene = time.monotonic(), store.scene(video.clip, video.chunk)
            for i, frame in detect.frames(path, range(args.every // 2, FRAMES, args.every)):
                kinds = {o.id: o.kind for o in scene.objects(i)}
                small = [
                    sight.outline
                    for key, sight in scene.look(i).items()
                    if kinds[key] in judge.MATCHES and judge.in_question(sight, _CLOSER)
                ]
                squares = detect.closer(small, WIDTH, HEIGHT) if args.closer else ()
                found = [
                    [d.kind, round(d.score, 3), [round(float(v), 1) for v in d.box]]
                    for d in detector(frame, squares=squares)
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


def _judge(args: argparse.Namespace) -> None:
    """One line per object and video, and one per road user that the scene does not have."""
    (seen, filled), store = _seen(args.found, args.confirmed), cosmos.Store(args.data)

    def one(video: cosmos.Video) -> list[dict]:
        scene = store.scene(video.clip, video.chunk)
        return _findings(video, judge.judge(scene, seen[video], filled=filled.get(video)))

    with ThreadPoolExecutor(8) as pool, args.out.open("w") as out:
        for rows in pool.map(one, sorted(seen)):
            out.writelines(json.dumps(row) + "\n" for row in rows)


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


def _confirm(args: argparse.Namespace) -> None:
    """For every frame, how much of each detection and of each object's place shows somebody."""
    from PIL import Image

    (seen, _), store = _seen(args.found), cosmos.Store(args.data)

    def one(video: cosmos.Video) -> list[dict]:
        rows, scene = [], store.scene(video.clip, video.chunk)
        for frame, found in sorted(seen[video].items()):
            classes = np.asarray(Image.open(args.segments / str(video) / f"{frame:03}.png"))
            kinds = {o.id: o.kind for o in scene.objects(frame)}
            boxes = [np.r_[np.floor(d.box[:2]), np.ceil(d.box[2:])].clip(0).astype(int) for d in found]
            inside = [classes[top:bottom, left:right] for left, top, right, bottom in boxes]
            shares = [round(overlap.filled(part, d.kind), 3) for part, d in zip(inside, found, strict=True)]
            places = {
                key: round(overlap.filled(classes[place], kinds[key]), 3)
                for key, place in scene.boxes(frame).items()
                if kinds[key] in judge.MATCHES and place.any()
            }
            rows.append({"video": str(video), "frame": frame, "found": shares, "places": places})
        return rows

    videos = [video for video in sorted(seen) if (args.segments / str(video)).is_dir()]
    with ThreadPoolExecutor(4) as pool, gzip.open(args.out, "wt") as out:
        for rows in pool.map(one, videos):
            out.writelines(json.dumps(row) + "\n" for row in rows)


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
    store, (seen, filled) = cosmos.Store(args.data), _seen(args.found, args.confirmed)
    videos = _videos(args, store)
    scene = store.scene(next(iter(videos)).clip, args.chunk)
    verdicts = {video: judge.judge(scene, seen[video], filled=filled.get(video)) for video in videos}
    findings = [row for video, verdict in verdicts.items() for row in _findings(video, verdict)]
    stage.write(scene, videos, findings, args.out)


def _prepare(args: argparse.Namespace) -> None:
    store = cosmos.Store(args.data)
    [(video, path)] = _videos(args, store).items()
    given = street.prepare(store.scene(video.clip, video.chunk), dict(detect.frames(path, map(int, street.KEYS))))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **given)


def _frames(args: argparse.Namespace) -> None:
    from PIL import Image

    store = cosmos.Store(args.data)
    [(video, path)] = _videos(args, store).items()
    scene = store.scene(video.clip, video.chunk)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "places.npy", street.straight(scene, 2048, 1152))
    (args.out / "stood.json").write_text(json.dumps(street.stood(scene).round(6).tolist()))
    for frame, picture in detect.frames(path, range(FRAMES)):
        Image.fromarray(picture).save(args.out / f"{frame:03}.png")


def _rebuild(args: argparse.Namespace) -> None:
    """The fit does not see every tenth frame. Those tell how well the street looks from elsewhere."""
    from PIL import Image

    started = time.monotonic()
    store = cosmos.Store(args.data)
    [(video, path)] = _videos(args, store).items()
    unseen = set(range(5, FRAMES, 10)) - set(street.KEYS)
    frames = dict(detect.frames(path, sorted({*range(0, FRAMES, 2), *map(int, street.KEYS), *unseen})))
    classes = street.classes(frames)
    with np.load(args.network) as rebuilt:
        world = street.build(store.scene(video.clip, video.chunk), rebuilt, classes, frames)
    kept = {f: frames.pop(f) for f in unseen}
    views = [v for path in args.film for v in street.views(path)]
    aside, views = [v for v in views if v.frame in kept], [v for v in views if v.frame not in kept]
    before, from_there = street.likeness(world, kept), [street.alike(world, v) for v in aside]

    def tell(step: int, error: float) -> None:
        if step % 50 == 49:
            print(f"step {step + 1}: {error:.4f}, {time.monotonic() - started:.0f} s", file=sys.stderr, flush=True)

    street.fit(world, frames, args.steps, views=views, tell=tell)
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
    row["elsewhere"] = [
        [v.frame, round(b, 2), round(street.alike(world, v), 2)] for v, b in zip(aside, from_there, strict=True)
    ]
    args.out.with_suffix(".json").write_text(json.dumps(row) + "\n")
    if args.look:
        side, above = np.eye(4), np.eye(4)
        side[:3, 3], above[:3, 3] = (-2.2, -1.2, 0), (2.5, -2.5, 3)
        f = sorted(kept)[len(kept) // 2]
        views = [kept[f] / 255, world.draw(f), *(world.draw(f, world.camera(f) @ v) for v in (side, above))]
        sheet = np.concatenate([np.concatenate(views[:2], 1), np.concatenate(views[2:], 1)])
        args.look.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((sheet.clip(0, 1) * 255).astype(np.uint8)).save(args.look, quality=92)


def _views(args: argparse.Namespace) -> None:
    """Photographs a street from where only the viewer's camera goes, for `rebuild/repair.py`."""
    from PIL import Image

    store = cosmos.Store(args.data)
    [video] = _videos(args, store)
    world = street.read(args.street, store.scene(video.clip, video.chunk))
    chosen: dict[str, set[int]] = {}
    for row in _rows(args.found):
        if "object" in row and (row["clip"], row["chunk"]) == (video.clip, video.chunk):
            chosen.setdefault(row["object"], set()).update(frame for frame, _ in row["looks"])
    args.out.mkdir(parents=True, exist_ok=True)
    lens, stood = street.unbent(1024, 576), []
    for i, (frame, pose) in enumerate(street.lookouts(world, chosen)):
        picture = (world.draw(frame, pose, lens=lens).clip(0, 1) * 255).round().astype(np.uint8)
        Image.fromarray(picture).save(args.out / f"{frame:03}-{i:03}.png")
        stood.append([*pose[:3, 3], *pose[:3, 0], *-pose[:3, 1], *pose[:3, 2]])
    (args.out / "stood.json").write_text(json.dumps(stood))
    print(len(stood), "views")


def _road(args: argparse.Namespace) -> None:
    """One sharp picture of the road from above. A place is seen in many frames, so not all of them are needed."""
    store = cosmos.Store(args.data)
    [video] = _videos(args, store)
    world = street.read(args.street, store.scene(video.clip, video.chunk))
    seen = [(view, 1.0) for path in args.seen for view in street.views(path, 3)]
    guessed = [(view, 0.03) for path in args.guessed for view in street.views(path, 5)]
    laid = road.lay(world, seen + guessed)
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
    find.add_argument("--sample", type=Path, required=True)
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
    verdict.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    verdict.add_argument("--out", type=Path, required=True)
    verdict.set_defaults(run=_judge)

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

    fit = commands.add_parser("overlap", help="score looks by a segmentation: needs torch, transformers, scipy")
    fit.add_argument("--cases", type=Path, required=True, help="`key.jsonl` from `cases`")
    fit.add_argument("--sample", type=Path, required=True)
    fit.add_argument("--data", type=Path, default=Path("data"))
    fit.add_argument("--part", type=_part, default=(1, 1), help="such as 2/10")
    fit.add_argument("--out", type=Path, required=True)
    fit.set_defaults(run=_overlap)

    parts = commands.add_parser("segment", help="write what every pixel shows: needs torch, transformers, scipy")
    parts.add_argument("--sample", type=Path, required=True)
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

    against = commands.add_parser("compare", help="which of the two ways is right more often, by the judged looks")
    against.add_argument("--judged", type=Path, required=True, help="the output of `judge`")
    against.add_argument("--cases", type=Path, required=True, help="`key.jsonl` from `cases`")
    against.add_argument("--answers", type=Path, required=True)
    against.add_argument("--scores", type=Path, required=True, help="the output of `overlap`")
    against.set_defaults(run=_compare)

    show = commands.add_parser("stage", help="prepare a stretch of road for the viewer on the web")
    show.add_argument("--sample", type=Path, required=True)
    show.add_argument("--found", type=Path, required=True, help="the output of `detect`")
    show.add_argument("--confirmed", type=Path, help="the output of `confirm`")
    show.add_argument("--clip", required=True, help="the start of its name is enough")
    show.add_argument("--chunk", type=int, choices=(0, 1), required=True)
    show.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    show.add_argument("--out", type=Path, required=True)
    show.set_defaults(run=_stage)

    given = commands.add_parser("prepare", help="write what the network of `rebuild` needs of one video")
    again = commands.add_parser(
        "rebuild", help="make a street in 3D out of one video: needs torch, transformers, scipy"
    )
    every = commands.add_parser(
        "frames", help="write every frame of one video, and how to see it without the lens"
    )
    aside = commands.add_parser("views", help="photograph a street from where only the viewer's camera goes")
    above = commands.add_parser("road", help="lay the films of a street on its road, as one picture from above")
    for command in (given, again, every, aside, above):
        command.add_argument("--sample", type=Path, required=True)
        command.add_argument("--clip", required=True, help="the start of its name is enough")
        command.add_argument("--chunk", type=int, choices=(0, 1), required=True)
        command.add_argument("--weather", choices=cosmos.WEATHERS, required=True)
        command.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
        command.add_argument("--out", type=Path, required=True)
    given.set_defaults(run=_prepare)
    every.set_defaults(run=_frames)
    aside.add_argument("--street", type=Path, required=True, help="the output of `rebuild`")
    aside.add_argument("--found", type=Path, required=True, help="the output of `judge`, for the road users in it")
    aside.set_defaults(run=_views)
    again.add_argument("--network", type=Path, required=True, help="the output of `rebuild/network.py`")
    again.add_argument(
        "--film", type=Path, nargs="*", default=[], help="repaired pictures from elsewhere to learn from"
    )
    again.add_argument("--steps", type=int, default=800, help="how long to fit the street to the video")
    again.add_argument("--look", type=Path, help="save a picture of the street next to the video")
    again.set_defaults(run=_rebuild)

    above.add_argument("--street", type=Path, required=True, help="the output of `rebuild`")
    above.add_argument("--seen", type=Path, nargs="*", default=[], help="films of what the car's camera saw")
    above.add_argument("--guessed", type=Path, nargs="*", default=[], help="films of repaired pictures")
    above.set_defaults(run=_road)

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
