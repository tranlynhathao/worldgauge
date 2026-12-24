"""How often the judge would call somebody drawn who is not.

Decoys are road users that nobody told the generator to draw: each is one of the scene's own, put some metres
further along their way, or beside it, where the scene has nobody. The judge does not know which labels are made
up. Whoever it finds for a decoy is a neighbour, a thing that looks like a road user, or somebody the generator
invented, so the share of the decoys that it calls drawn is how often it would say so of somebody who is missing.
False matches are counted this way in proteomics (Elias and Gygi 2007, doi.org/10.1038/nmeth1019).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from worldgauge import cosmos, judge
from worldgauge.scene import Object, Scene, Sight

MARK = "decoy:"  # stands before the name of the road user that a decoy was made from
SPACE = 0.5  # metres that stay free around a decoy
AHEAD, ASIDE = (2.0, 3.0, 4.5, 6.0, 8.0), (1.5, 3.0)  # metres to its place, either way


class Decoyed(Scene):
    """A scene with decoys among its road users. They hide nobody but each other."""

    def __init__(self, scene: Scene, steps: Mapping[str, tuple[float, float]]):
        """`steps` says how many metres ahead and to the left of its original each decoy stands."""
        self.camera, self.steps = scene.camera, steps
        self._scene, self._looks = scene, {}

    def camera_pose(self, frame: int) -> np.ndarray:
        return self._scene.camera_pose(frame)

    def objects(self, frame: int) -> list[Object]:
        real = self._scene.objects(frame)
        return real + [_decoy(o, self.steps[o.id]) for o in real if o.id in self.steps]

    def boxes(self, frame: int) -> dict[str, np.ndarray]:
        return self._scene.boxes(frame) | _made_up(super().boxes(frame))

    def look(self, frame: int, *, step: int = 2) -> dict[str, Sight]:
        if (frame, step) not in self._looks:  # all seven videos of a scene ask for the same
            made_up = _made_up(super().look(frame, step=step))
            self._looks[frame, step] = self._scene.look(frame, step=step) | made_up
        return self._looks[frame, step]


def _made_up(every: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in every.items() if key.startswith(MARK)}


def _decoy(thing: Object, step: Sequence[float]) -> Object:
    pose = thing.pose.copy()
    pose[:3, 3] += pose[:3, :2] @ step
    return replace(thing, id=MARK + thing.id, pose=pose)


def _free(thing: Object, others: Sequence[Object]) -> bool:
    """Whether nobody stands where this one does, seen from above."""
    if not others:
        return True
    away = np.stack([o.pose[:2, 3] for o in others]) - thing.pose[:2, 3]
    axes = np.stack([o.pose[:2, :2].T for o in others])  # the way ahead and to the left of each
    half = np.stack([o.size[:2] for o in others]) / 2
    mine = np.broadcast_to(thing.pose[:2, :2].T, axes.shape)
    gaps = [  # along the sides of either there must be a gap between the two
        np.abs((along * away[:, None]).sum(-1))
        - (np.abs(along @ axes.swapaxes(1, 2)) * half[:, None]).sum(-1)
        - (np.abs(along @ mine.swapaxes(1, 2)) * thing.size[:2] / 2).sum(-1)
        for along in (axes, mine)
    ]
    return bool((np.concatenate(gaps, 1).max(1) >= SPACE).all())


def among(scene: Scene, frames: Iterable[int], rng: np.random.Generator) -> Decoyed:
    """The scene with a decoy for each road user that is asked about, if there is a free place for it. It goes the
    same way at the same pace. Places further along the way come first, as somebody could really be there."""
    frames = sorted(frames)
    every, steps = {frame: scene.objects(frame) for frame in frames}, {}
    along = [(way * far, 0.0) for far in AHEAD for way in (-1, 1)]
    beside = [
        (way * far, side * off) for far in (0.0, *AHEAD) for off in ASIDE for way in (-1, 1) for side in (-1, 1)
    ]
    for key in map(str, rng.permutation(sorted(judge.asked(scene, frames)))):
        for step in (*rng.permutation(along), *rng.permutation(beside)):
            decoys = {frame: _decoy(o, step) for frame in frames for o in scene.objects(frame) if o.id == key}
            if all(_free(decoy, every[frame]) for frame, decoy in decoys.items()):
                steps[key] = (float(step[0]), float(step[1]))
                every |= {frame: [*every[frame], decoy] for frame, decoy in decoys.items()}
                break
    return Decoyed(scene, steps)


def report(rows: Iterable[Mapping], judged: Iterable[Mapping] = (), *, seed: int = 0) -> dict:
    """Of the decoys in `rows`, how many the judge called what. With the range that holds the share of the drawn
    ones in 95 of 100 drawings of other drives. If the verdicts on the real road users are given as well: how many
    of those it calls drawn are not, if it is fooled by who is missing as often as by the decoys."""
    decoys, real = list(rows), [r for r in judged if "object" in r]
    result, rng = {}, np.random.default_rng(seed)
    for name, kinds in (("people", ("Person", "Rider")), ("vehicles", None)):
        ours, theirs = (
            [r for r in some if (r["kind"] in ("Person", "Rider")) == (kinds is not None)]
            for some in (decoys, real)
        )
        if not ours:
            continue
        drive_of = [cosmos.Video(r["clip"], r["chunk"], r["weather"]).drive for r in ours]
        drives = sorted(set(drive_of))
        table = np.zeros((len(drives), 2))
        for drive, r in zip(drive_of, ours, strict=True):
            table[drives.index(drive)] += (1, r["state"] == "drawn")
        again = table[rng.integers(len(drives), size=(10_000, len(drives)))].sum(1)
        low, high = np.percentile(again[:, 1] / again[:, 0], (2.5, 97.5))
        said, states = Counter(r["state"] for r in ours), Counter(r["state"] for r in theirs)
        result[name] = {"decoys": len(ours), "said": dict(said)}
        result[name] |= {"called drawn": [round(float(v), 3) for v in (said["drawn"] / len(ours), low, high)]}
        if states["drawn"] and said["missing"]:
            wrong = states["missing"] * said["drawn"] / said["missing"]
            result[name] |= {"wrong among the drawn": round(wrong / states["drawn"], 3)}
    return result
