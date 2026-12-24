"""How far the detector can be trusted: looks at objects, drawn at random for a person to judge by eye.

Looks that found their object and looks that missed it are drawn separately, because one kind is rare. Whoever
judges them is not told which is which, and gets some of them twice.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from worldgauge import cosmos, detect
from worldgauge.scene import HEIGHT, WIDTH

PEOPLE = ("Person", "Rider")


@dataclass(frozen=True, slots=True)
class Case:
    """One object in one frame of one video."""

    video: cosmos.Video
    object: str
    kind: str
    frame: int
    found: bool

    @property
    def group(self) -> tuple[bool, bool]:
        return self.kind in PEOPLE, self.found


def looks(judged: Iterable[Mapping]) -> list[Case]:
    """Every look in the output of `judge`."""
    return [
        Case(cosmos.Video(r["clip"], r["chunk"], r["weather"]), r["object"], r["kind"], frame, bool(found))
        for r in judged
        if "object" in r
        for frame, found in r["looks"]
    ]


def draw(cases: Sequence[Case], people: int, vehicles: int, twice: int, seed: int) -> list[Case]:
    """Half of each kind from the looks that found something and half from the others, in a random order."""
    rng, drawn = np.random.default_rng(seed), []
    for is_person, count in ((True, people), (False, vehicles)):
        for found in (True, False):
            group = [c for c in cases if c.group == (is_person, found)]
            drawn += [group[i] for i in rng.permutation(len(group))[: count // 2]]
    first = [drawn[i] for i in rng.permutation(len(drawn))]
    # The second time comes long after the first.
    again = [first[i] for i in rng.permutation(len(first) // 2)[:twice]]
    late = first[len(first) // 2 :] + again
    return first[: len(first) // 2] + [late[i] for i in rng.permutation(len(late))]


def _window(outline: np.ndarray) -> tuple[int, int, int]:
    """Left, top and side of a square around the outline, with five times its height of the street."""
    left, top, right, bottom = outline
    side = int(np.clip(5 * max(bottom - top, (right - left) / 2), 160, HEIGHT))
    x, y = (left + right - side) / 2, (top + bottom - side) / 2
    return int(np.clip(x, 0, WIDTH - side)), int(np.clip(y, 0, HEIGHT - side)), side


def write(cases: Sequence[Case], store: cosmos.Store, videos: Mapping[cosmos.Video, Path], out: Path) -> None:
    """`cases.json` and one picture each for whoever judges them, and `key.jsonl` for afterwards."""
    from PIL import Image

    (out / "page" / "pictures").mkdir(parents=True, exist_ok=True)
    by_video: dict[cosmos.Video, list[int]] = {}
    for i, case in enumerate(cases):
        by_video.setdefault(case.video, []).append(i)
    shown: list[dict] = [{} for _ in cases]
    for video, numbers in by_video.items():
        scene = store.scene(video.clip, video.chunk)
        pictures = dict(detect.frames(videos[video], {cases[i].frame for i in numbers}))
        for i in numbers:
            case = cases[i]
            outline = scene.look(case.frame)[case.object].outline
            left, top, side = _window(outline)
            picture = Image.fromarray(pictures[case.frame][top : top + side, left : left + side])
            picture.save(out / "page" / "pictures" / f"{i:03}.jpg", quality=95, subsampling=0)
            box = (outline - (left, top, left, top)) / side
            asked = "person" if case.kind == "Person" else "rider" if case.kind == "Rider" else "vehicle"
            shown[i] = {"id": f"{i:03}", "asked": asked, "box": [round(float(v), 4) for v in box]}
    (out / "page" / "cases.json").write_text("[\n" + ",\n".join(map(json.dumps, shown)) + "\n]\n")
    with (out / "key.jsonl").open("w") as key:
        for i, c in enumerate(cases):
            row = {"id": f"{i:03}", "video": str(c.video), "object": c.object, "kind": c.kind}
            key.write(json.dumps(row | {"frame": c.frame, "found": c.found}) + "\n")


@dataclass(frozen=True, slots=True)
class Share:
    """A share with the range that holds it in 95 of 100 drawings of other drives."""

    value: float
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class Estimate:
    drawn: Share  # of the looks in which the object is really there
    noticed: Share  # of those, the ones in which the detector found it
    judged: int
    unsure: int


def estimate(
    every: Sequence[Case],
    checked: Sequence[tuple[Case, str]],
    *,
    people: bool,
    counted: Sequence[str] = ("yes",),
    seed: int = 0,
) -> Estimate:
    """What is true of every look, from the few that were judged `yes`, `beside`, `no` or `unsure`.

    `beside` is for one of its kind that stands less than the outline's width away from it. Each judged look
    stands for the looks it was drawn from. Unsure ones are left out. Whole drives are drawn again for the
    range, as the looks of one drive are much alike.
    """
    size = {found: sum(c.group == (people, found) for c in every) for found in (True, False)}
    ours = [(c, answer) for c, answer in checked if (c.kind in PEOPLE) == people]
    sure = [(c.video.drive, c.found, answer in counted) for c, answer in ours if answer != "unsure"]
    drives = sorted({drive for drive, _, _ in sure})
    # Per drive: judged and there, among the looks that missed their object and among those that found it.
    table = np.zeros((len(drives), 2, 2))
    for drive, found, there in sure:
        table[drives.index(drive), int(found)] += (1, there)

    def shares(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(invalid="ignore", divide="ignore"):
            there = counts[..., 1] / counts[..., 0] * (size[False], size[True])
            return there.sum(-1) / (size[False] + size[True]), there[..., 1] / there.sum(-1)

    rng = np.random.default_rng(seed)
    again = table[rng.integers(len(drives), size=(10_000, len(drives)))].sum(1)
    drawn, noticed = (
        Share(float(value), *map(float, np.nanpercentile(spread, (2.5, 97.5))))
        for value, spread in zip(shares(table.sum(0)), shares(again), strict=True)
    )
    return Estimate(drawn, noticed, len(ours), len(ours) - len(sure))


def compare(
    every: Sequence[Case],
    checked: Sequence[tuple[Case, str]],
    said: Mapping[str, Mapping[Case, bool]],
    *,
    people: bool,
    counted: Sequence[str] = ("yes",),
    seed: int = 0,
) -> dict[str, dict[str, Share]]:
    """How good several ways to find an object are, by the same judged looks.

    `noticed` is the share they find of what is there, `right` the share of what they find that is there, and
    `agreed` the share of all looks in which they are right either way. Looks and ranges as in `estimate`; a
    second and later way also gets `better`, by how much it agrees more often than the first.
    """
    size = {found: sum(c.group == (people, found) for c in every) for found in (True, False)}
    sure = [(c, a in counted) for c, a in checked if (c.kind in PEOPLE) == people and a != "unsure"]
    drives = sorted({c.video.drive for c, _ in sure})
    # Per way and drive: looks by the group they were drawn from, whether the object is there, what was said.
    table = np.zeros((len(said), len(drives), 2, 2, 2))
    for case, there in sure:
        for way, answers in enumerate(said.values()):
            table[way, drives.index(case.video.drive), int(case.found), int(there), int(answers[case])] += 1

    def shares(counts: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            weight = np.array([size[False], size[True]]) / counts.sum((-2, -1))
            real = (counts * weight[..., None, None]).sum(-3)
            both = real[..., 1, 1]
            agreed = (both + real[..., 0, 0]) / real.sum((-2, -1))
            return np.stack([both / real[..., 1, :].sum(-1), both / real[..., :, 1].sum(-1), agreed])

    rng = np.random.default_rng(seed)
    value, spread = (
        shares(counts)
        for counts in (table.sum(1), table[:, rng.integers(len(drives), size=(10_000, len(drives)))].sum(2))
    )

    def share(value: float, spread: np.ndarray) -> Share:
        return Share(float(value), *map(float, np.nanpercentile(spread, (2.5, 97.5))))

    result = {
        way: {name: share(value[k, i], spread[k, i]) for k, name in enumerate(("noticed", "right", "agreed"))}
        for i, way in enumerate(said)
    }
    for i, way in list(enumerate(said))[1:]:
        result[way]["better"] = share(value[2, i] - value[2, 0], spread[2, i] - spread[2, 0])
    return result


def kept(key: Iterable[Mapping]) -> dict[str, Case]:
    """The cases in `key.jsonl` by their number."""
    return {
        r["id"]: Case(cosmos.Video.named(r["video"]), r["object"], r["kind"], r["frame"], r["found"]) for r in key
    }


def in_the_open(judged: Iterable[Mapping], witness: Iterable[Mapping], metres: float) -> set[Case]:
    """The looks at objects this close of which at least 70 % of the real LiDAR's beams had a free view."""
    free = {
        (w["clip"], w["chunk"], w["object"], w["frame"])
        for w in witness
        if w["towards"] >= 15 and w["before"] <= 0.3 * w["towards"]
    }
    close = looks(r for r in judged if "object" in r and r["metres"] < metres)
    return {c for c in close if (c.video.clip, c.video.chunk, c.object, c.frame) in free}


def report(every: Sequence[Case], cases: Mapping[str, Case], answers: Mapping[str, str]) -> dict:
    """What the answers say about people and about vehicles, and how often the same picture got the same answer."""
    first: dict[Case, str] = {}
    pairs = []
    for number in sorted(answers):
        case = cases[number]
        if case in first:
            pairs.append((first[case], answers[number]))
        else:
            first[case] = answers[number]
    result: dict = {"judged": len(first), "twice": len(pairs), "same": sum(a == b for a, b in pairs)}
    for name, people in (("people", True), ("vehicles", False)):
        ours = [(c, a) for c, a in first.items() if (c.kind in PEOPLE) == people]
        there = {}
        for title, counted in (("in place", ("yes",)), ("or beside it", ("yes", "beside"))):
            e = estimate(every, ours, people=people, counted=counted)
            there[title] = {
                k: [round(v, 3) for v in (s.value, s.low, s.high)]
                for k, s in (("drawn", e.drawn), ("noticed", e.noticed))
            }
        looks = [c.found for c in every if (c.kind in PEOPLE) == people]
        by_finding = {
            title: dict(Counter(a for c, a in ours if c.found == found))
            for title, found in (("found", True), ("not found", False))
        }
        result[name] = {
            "looks": len(looks),
            "found": round(float(np.mean(looks)), 3),
            "answers": by_finding,
        } | there
    return result
