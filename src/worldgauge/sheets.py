"""Sheets for a reader: a place in the street, marked in six stills of one video.

A model that takes pictures can say within seconds whether somebody is there, and nobody has to train it (`ask`).
It gets one sheet for everybody who is in question (`judge.asked`) and close enough. To show what its word is worth
it can get two more for each of them, without being told: one of a place beside them where nobody is labelled, and
one of that same place with a faint person pasted in, who is the same in all videos of the stretch.

How good a reader is can be seen before on looks that a person has judged: `exam` puts those on sheets.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from worldgauge import check, cosmos, detect, judge, paste
from worldgauge.scene import FRAMES, WIDTH, Scene, Sight

if TYPE_CHECKING:
    from PIL import Image

STILLS = 6  # on every sheet
CELL, GAP = 400, 8  # pixels: the side of a still, and the white between two of them
MARK = (255, 0, 255)
ASIDE = (4, 5, 6, 8, 10, 13, 16, 20)  # of their own widths: how far beside somebody a free place may be
FAINT, SOFT = 0.75, 0.04  # of the contrast, and of their height: how faint and how blurred who is pasted in gets


@dataclass(frozen=True, slots=True)
class Place:
    """An outline in six frames: of a road user or, in the set `beside`, of a place where nobody is labelled.
    Then `object` is the person it lies beside."""

    set: str
    object: str
    kind: str
    metres: float
    frames: tuple[int, ...]
    outlines: tuple[np.ndarray, ...]

    @property
    def height(self) -> float:
        return round(float(np.median([bottom - top for _, top, _, bottom in self.outlines])), 1)


def _free(scene: Scene, looks: Sequence[tuple[int, Sight]], rng: np.random.Generator) -> list[np.ndarray] | None:
    """The outlines moved aside by the same number of their widths in all frames, to where nobody is labelled
    within a width and nothing that is labelled stands in front. None if there is no such place in the picture."""
    others = {}
    for frame, _ in looks:
        people = {o.id for o in scene.objects(frame) if o.kind in check.PEOPLE}
        seen = {key: sight for key, sight in scene.look(frame).items() if sight.outline is not None}
        others[frame] = [(sight.outline, key in people, sight.distance) for key, sight in seen.items()]
    for by in rng.permutation([side * n for n in ASIDE for side in (1, -1)]):
        moved = []
        for frame, sight in looks:
            left, top, right, bottom = sight.outline
            wide = right - left
            left, right = left + by * wide, right + by * wide
            level = [o for o in others[frame] if o[0][1] < bottom and o[0][3] > top]
            taken = any(person and o[0] < right + wide and o[2] > left - wide for o, person, _ in level)
            hidden = any(metres < sight.distance and o[0] < right and o[2] > left for o, _, metres in level)
            if taken or hidden or left < 4 or right > WIDTH - 4:
                break
            moved.append(np.array([left, top, right, bottom]))
        else:
            return moved
    return None


def places(
    scene: Scene, within: float = 30, *, vehicles: bool = False, beside: bool = False, seed: int = 0
) -> list[Place]:
    """Where a reader looks in every video of this stretch: at all people or vehicles this close, and with `beside`
    also at a free place next to each. The labels alone say so, thus it is the same place in every weather."""
    out = []
    for key, looks in sorted(judge.asked(scene, range(0, FRAMES, 2)).items()):
        metres = round(float(np.median([sight.distance for _, sight in looks])), 1)
        here = [looks[int(i)] for i in np.linspace(0, len(looks) - 1, STILLS).round()]
        thing = next(o for o in scene.objects(here[0][0]) if o.id == key)
        person = thing.kind in check.PEOPLE and not judge.closed(thing)
        if metres > within or person == vehicles or (thing.kind in check.PEOPLE and not person):
            continue
        frames, outlines = tuple(f for f, _ in here), tuple(sight.outline for _, sight in here)
        place = Place("vehicles" if vehicles else "people", key, thing.kind, metres, frames, outlines)
        out.append(place)
        rng = np.random.default_rng([seed, *f"{scene.clip}_{scene.chunk}_{key}".encode()])
        if beside and (moved := _free(scene, here, rng)):
            out.append(replace(place, set="beside", outlines=tuple(moved)))
    return out


def _still(frame: np.ndarray, outline: np.ndarray) -> Image.Image:
    """The square around an outline that `cases` shows a person as well, its four corners marked from outside."""
    from PIL import Image, ImageDraw

    left, top, side = check.window(outline)
    part = Image.fromarray(frame[top : top + side, left : left + side])
    picture = part.resize((CELL, CELL), Image.Resampling.LANCZOS)
    x0, y0, x1, y1 = (outline - (left, top, left, top)) * CELL / side + (-5, -5, 5, 5)
    pen, down, across = ImageDraw.Draw(picture), max(8, 0.18 * (y1 - y0)), 0.4 * (x1 - x0)
    for x, inwards in ((x0, 1), (x1, -1)):
        for y, inner in ((y0, 1), (y1, -1)):
            pen.line((x, y, x + inwards * min(down, across), y), fill=MARK, width=3)
            pen.line((x, y, x, y + inner * down), fill=MARK, width=3)
    return picture


def _sheet(stills: Iterable[Image.Image]) -> Image.Image:
    """Stills in two rows, with their numbers."""
    from PIL import Image, ImageDraw

    out = Image.new("RGB", (3 * CELL + 2 * GAP, 2 * CELL + GAP), (255, 255, 255))
    pen = ImageDraw.Draw(out)
    for i, still in enumerate(stills):
        x, y = i % 3 * (CELL + GAP), i // 3 * (CELL + GAP)
        out.paste(still, (x, y))
        pen.rectangle((x, y, x + 34, y + 34), fill=(0, 0, 0))
        pen.text((x + 10, y + 4), str(i + 1), fill=(255, 255, 255), font_size=26)
    return out


def _fainter(frame: np.ndarray, shown: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """The frame with whoever stands in the outline in `shown`, but softer and of less contrast."""
    left, top, side = check.window(outline)
    part = slice(top, top + side), slice(left, left + side)
    more = paste.blurred(shown[part].astype(np.float32) - frame[part], SOFT * (outline[3] - outline[1]))
    out = frame.copy()
    out[part] = (frame[part] + FAINT * more).clip(0, 255).round()
    return out


def cut(
    video: Path, scene: Scene, where: Sequence[Place], cutouts: Sequence[paste.Cutout] = ()
) -> Iterator[tuple[Place, Image.Image]]:
    """A sheet of this video for every place, and with cut-outs another of each place beside somebody (`faint`)."""
    pictures = dict(detect.frames(video, {f for place in where for f in place.frames}))
    for place in where:
        looks = [(pictures[f], f, outline) for f, outline in zip(place.frames, place.outlines, strict=True)]
        yield place, _sheet(_still(frame, outline) for frame, _, outline in looks)
        if place.set == "beside" and cutouts:
            rng = np.random.default_rng([0, *f"{scene.clip}_{scene.chunk}".encode(), *place.object.encode()])
            somebody = paste.alike(cutouts, "Sunny", place.height, rng)  # by daylight they are the clearest
            stills = []
            for frame, f, outline in looks:
                hidden = paste.hidden(scene.look(f), scene.boxes(f), place.object, {place.object})
                shown = paste.pasted(frame, somebody, outline, hidden)
                stills.append(_still(_fainter(frame, shown, outline), outline))
            yield replace(place, set="faint"), _sheet(stills)


def exam(
    cases: Mapping[str, check.Case], store: cosmos.Store, videos: Mapping[cosmos.Video, Path]
) -> Iterator[tuple[list[str], Image.Image]]:
    """The looks at people that `cases` drew, each once and six to a sheet, with their numbers. Those that would
    not fill the last sheet are left out."""
    first: dict[check.Case, str] = {}
    for number, case in sorted(cases.items()):
        if case.kind in check.PEOPLE:
            first.setdefault(case, number)
    every, stills = list(first)[: len(first) // STILLS * STILLS], {}
    stretch = scene = None
    for video, some in itertools.groupby(sorted(every, key=lambda c: c.video), key=lambda c: c.video):
        if stretch != (stretch := (video.clip, video.chunk)):
            scene = store.scene(*stretch)
        looks = list(some)
        pictures = dict(detect.frames(videos[video], {case.frame for case in looks}))
        for case in looks:
            stills[case] = _still(pictures[case.frame], scene.look(case.frame)[case.object].outline)
    for i in range(0, len(every), STILLS):
        some = every[i : i + STILLS]
        yield [first[case] for case in some], _sheet(stills[case] for case in some)
