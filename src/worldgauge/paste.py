"""Whether somebody who is called missing would have been seen, had they been drawn.

People whom the generator did draw are cut out of its videos, and one of them is pasted where the missing one
should be: as large as they should be there, and in the light and the haze of that place. Both models then look
again. Where they overlook this one too, for the glare or the dark or because it is too far, nobody can be said to
be missing.
"""

from __future__ import annotations

import json
from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from worldgauge import judge, overlap
from worldgauge.cosmos import Video
from worldgauge.detect import Detection
from worldgauge.scene import HEIGHT, WIDTH, Sight

if TYPE_CHECKING:
    from PIL import Image

TALL = 0.92  # of the outline around the labelled box is the height of who stands in it
LARGE = 40  # pixels from head to foot, at least, for somebody to be cut out
SURE, SHOWN = 0.7, 0.25  # how sure the detector is of them, and how much of their box the second model fills
SOFT = 0.6  # pixels: a video is a little less sharp than what is drawn
_ACROSS = 1600  # pixels, for the sheet that keeps them


def blurred(picture: np.ndarray, radius: float) -> np.ndarray:
    """Every pixel as the average of what is around it, weighted by a bell curve."""
    reach = max(1, int(3 * radius))
    bell = np.exp(-0.5 * (np.arange(-reach, reach + 1, dtype=np.float32) / max(radius, 0.1)) ** 2)
    bell /= bell.sum()
    for axis in (0, 1):
        edge = [(reach, reach) if a == axis else (0, 0) for a in range(picture.ndim)]
        wide = np.pad(picture, edge, "edge")
        if reach < 20:
            picture = np.lib.stride_tricks.sliding_window_view(wide, len(bell), axis) @ bell
        else:  # by its waves, in a twentieth of the time for somebody who is 200 pixels high
            n, shape = wide.shape[axis], [-1 if a == axis else 1 for a in range(wide.ndim)]
            waves = np.fft.rfft(wide, axis=axis) * np.fft.rfft(bell, n).reshape(shape)
            picture = np.take(np.fft.irfft(waves, n, axis), range(2 * reach, n), axis).astype(np.float32)
    return picture


def over(frame: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """A frame with another picture over it, which is as soft as the video then, and shows nothing where its alpha
    is zero."""
    down, across = np.nonzero(layer[..., 3])
    if not len(down):
        return frame
    part = tuple(slice(max(0, some.min() - 4), some.max() + 5) for some in (down, across))
    cover = layer[part][..., 3:].astype(np.float32) / 255
    drawn = blurred(np.dstack([layer[part][..., :3] * cover, cover]), SOFT)
    new = frame.copy()
    new[part] = np.rint(frame[part] * (1 - drawn[..., 3:]) + drawn[..., :3]).clip(0, 255)
    return new


def _window(box: np.ndarray) -> tuple[slice, slice]:
    """The part of the picture around somebody, five times as wide as they are high."""
    high, middle = box[3] - box[1], (box[0] + box[2]) / 2
    left, right = (int(np.clip(middle + side * 2.5 * high, 0, WIDTH)) for side in (-1, 1))
    top, bottom = (int(np.clip(v, 0, HEIGHT)) for v in (box[1] - high / 2, box[3] + high / 2))
    return slice(top, bottom), slice(left, right)


@dataclass(frozen=True, slots=True)
class Light:
    """What a place is like: its colour, and how much things stand out there. In haze, in the dark and before a low
    sun nothing does."""

    colour: np.ndarray
    contrast: float

    @classmethod
    def around(cls, frame: np.ndarray, box: np.ndarray) -> Light:
        part = frame[_window(box)].astype(np.float32)
        grey = part.mean(-1)
        fine = grey - blurred(grey, (box[3] - box[1]) / 2)
        low, high = np.percentile(fine, (1, 99))
        return cls(part.mean((0, 1)), float(high - low))


@dataclass(frozen=True, slots=True)
class Cutout:
    """Somebody out of a frame."""

    video: str
    frame: int
    pixels: np.ndarray  # height x width x 3
    cover: np.ndarray  # how much of each pixel is them, from 0 to 1
    light: Light


def standing(detections: Sequence[Detection]) -> list[np.ndarray]:
    """The boxes of the people in a frame whom both models are sure of and nobody hides."""
    out = []
    for d in detections:
        left, top, right, bottom = d.box
        sure = d.kind == "person" and d.score >= SURE and (d.shown or 0) >= SHOWN
        if not sure or bottom - top < LARGE or min(left, top) < 3 or right > WIDTH - 3 or bottom > HEIGHT - 3:
            continue
        near = [
            o
            for o in detections
            if o is not d
            and o.score >= 0.3
            and (np.minimum(d.box[2:], o.box[2:]) > np.maximum(d.box[:2], o.box[:2])).all()
        ]
        # Who stands before a car has their feet lower in the picture than it has its wheels.
        if all(o.kind in judge.MATCHES["Automobile"] and bottom > o.box[3] for o in near):
            out.append(d.box)
    return out


def cut(video: str, number: int, frame: np.ndarray, classes: np.ndarray, box: np.ndarray) -> Cutout | None:
    """Whoever stands in the box, by the class of every pixel, or None if they are not there from head to foot."""
    from scipy import ndimage

    high = box[3] - box[1]
    space = 0.1 * high  # around the box, to see whether they go on beyond it
    (left, top), (right, bottom) = (
        np.floor(box[:2] - space).clip(0).astype(int),
        np.ceil(box[2:] + space).astype(int),
    )
    patches, count = ndimage.label(np.isin(classes[top:bottom, left:right], overlap.PEOPLE), np.ones((3, 3)))
    if not count:
        return None
    mine = np.pad(patches == 1 + np.argmax(np.bincount(patches.ravel())[1:]), 2)
    rows, columns = np.flatnonzero(mine.any(1)), np.flatnonzero(mine.any(0))
    (first, last), (start, end) = rows[[0, -1]], columns[[0, -1]]
    tall, wide = last + 1 - first, end + 1 - start
    cropped = first == 2 or start == 2 or last == len(mine) - 3 or end == mine.shape[1] - 3
    head = mine[first : first + max(1, tall // 16)].sum(1).mean()
    if cropped or not 0.9 * high < tall or not 0.2 * tall < wide < 0.7 * tall or head > 0.5 * wide:
        return None
    y, x = slice(first - 2, last + 3), slice(start - 2, end + 3)
    # A pixel at the edge is half them and half what is behind, so the cover begins further in.
    cover = (2 * blurred(mine[y, x].astype(np.float32), 1) - 1).clip(0, 1)
    pixels = np.pad(frame[top:bottom, left:right], ((2, 2), (2, 2), (0, 0)), "edge")[y, x].astype(np.float32)
    return Cutout(video, number, pixels, cover, Light.around(frame, box))


def save(cutouts: Iterable[Cutout], out: Path) -> None:
    """One picture with all of them, and beside it a list of where each lies in it and where it is from."""
    from PIL import Image

    rows, x, y, high = [], 0, 0, 0
    placed = sorted(cutouts, key=lambda c: (-len(c.pixels), c.video, c.frame))
    for c in placed:
        tall, wide = c.cover.shape
        if x + wide > _ACROSS:
            x, y, high = 0, y + high, 0
        colour, contrast = np.round(c.light.colour.astype(float), 1).tolist(), round(c.light.contrast, 1)
        row = {"video": c.video, "frame": c.frame, "at": [x, y, wide, tall]}
        rows.append(row | {"colour": colour, "contrast": contrast})
        x, high = x + wide, max(high, tall)
    sheet = np.zeros((y + high, _ACROSS, 4), np.uint8)
    for c, row in zip(placed, rows, strict=True):
        x, y, wide, tall = row["at"]
        cover = (c.cover[..., None] * 255).round()
        sheet[y : y + tall, x : x + wide] = np.dstack([c.pixels * (cover > 0), cover])
    Image.fromarray(sheet).save(out, optimize=True)
    out.with_suffix(".jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def load(path: Path) -> list[Cutout]:
    from PIL import Image

    sheet, out = np.asarray(Image.open(path)).astype(np.float32), []
    for line in path.with_suffix(".jsonl").read_text().splitlines():
        row = json.loads(line)
        x, y, wide, tall = row["at"]
        part = sheet[y : y + tall, x : x + wide]
        light = Light(np.array(row["colour"], np.float32), row["contrast"])
        out.append(Cutout(row["video"], row["frame"], part[..., :3], part[..., 3] / 255, light))
    return out


def alike(cutouts: Sequence[Cutout], weather: str, high: float, rng: np.random.Generator) -> Cutout:
    """One of the eight that fit best: of about that size, rather larger than smaller, and in the same weather."""
    ratio = [float(np.log(len(c.pixels) / (TALL * high))) for c in cutouts]
    other = [0.5 * (Video.named(c.video).weather != weather) for c in cutouts]
    best = sorted(range(len(cutouts)), key=lambda i: max(ratio[i], -4 * ratio[i]) + other[i])
    return cutouts[int(rng.choice(best[:8]))]


def place(cutout: Cutout, outline: np.ndarray) -> np.ndarray:
    """The box in which the cut-out stands for somebody of this outline."""
    high = TALL * (outline[3] - outline[1])
    wide = high * cutout.pixels.shape[1] / len(cutout.pixels)
    middle, foot = (outline[0] + outline[2]) / 2, (outline[1] + outline[3] + high) / 2
    return np.array([middle - wide / 2, foot - high, middle + wide / 2, foot])


def pasted(frame: np.ndarray, cutout: Cutout, outline: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """The frame with the cut-out in it, except where something hides that place."""
    from PIL import Image

    box = place(cutout, outline)
    left, top, right, bottom = np.r_[np.floor(box[:2]) - 1, np.ceil(box[2:]) + 1].astype(int)
    scale = len(cutout.pixels) / (box[3] - box[1])
    edge = int(np.ceil(2 * scale)) + 1
    start = (np.array([left, top]) - box[:2]) * scale + edge
    size = np.array([right - left, bottom - top])
    part = (*start, *(start + size * scale))  # where these pixels lie in the cut-out with an empty edge

    def moved(picture: np.ndarray) -> np.ndarray:
        wide = Image.fromarray(np.pad(picture, edge))
        return np.asarray(wide.resize(tuple(size), Image.Resampling.BICUBIC, part))

    cover = moved(cutout.cover)
    colours = np.stack([moved(cutout.pixels[..., i] * cutout.cover) for i in range(3)], -1)
    colours = colours / np.maximum(cover, 0.01)[..., None]
    y, x = slice(max(top, 0), min(bottom, HEIGHT)), slice(max(left, 0), min(right, WIDTH))
    inner = slice(y.start - top, y.stop - top), slice(x.start - left, x.stop - left)
    # They differ from what is behind them as they did where they were, by as much as things do here.
    rows, columns = _window(outline)
    behind = blurred(frame[rows, columns].astype(np.float32), (outline[3] - outline[1]) / 2)
    behind = behind[y.start - rows.start : y.stop - rows.start, x.start - columns.start : x.stop - columns.start]
    clear = min(Light.around(frame, outline).contrast / max(cutout.light.contrast, 1), 1.25)
    colours = (behind + (colours[inner] - cutout.light.colour) * clear).clip(0, 255)
    share = (cover[inner].clip(0, 1) * ~hidden[y, x])[..., None]
    out = frame.copy()
    out[y, x] = (out[y, x] * (1 - share) + colours * share).round()
    return out


def hidden(
    sights: Mapping[str, Sight], shapes: Mapping[str, np.ndarray], key: str, gone: Container[str]
) -> np.ndarray:
    """Where those who are drawn stand nearer than this one."""
    out = np.zeros((HEIGHT, WIDTH), bool)
    for other, sight in sights.items():
        if other not in gone and sight.distance < sights[key].distance:
            out |= shapes[other]
    return out


def pair(before: np.ndarray, after: np.ndarray, box: np.ndarray, side: int = 240) -> Image.Image:
    """The place as the video shows it, and beside it with whoever was pasted into it."""
    from PIL import Image

    middle, half = (box[:2] + box[2:]) / 2, 1.1 * (box[3] - box[1])
    corner = np.clip(middle - half, 0, np.maximum(0, (WIDTH - 2 * half, HEIGHT - 2 * half)))
    out = Image.new("RGB", (2 * side + 4, side), "white")
    for i, frame in enumerate((before, after)):
        part = Image.fromarray(frame).resize(
            (side, side), Image.Resampling.BICUBIC, (*corner, *(corner + 2 * half))
        )
        out.paste(part, (i * (side + 4), 0))
    return out


def chosen(looks: Mapping[str, Sequence[int]], each: int) -> list[int]:
    """Frames so that everybody is in `each` of them, or in all of their own if those are fewer: as few frames as
    can be, and far from each other."""
    need = {key: min(each, len(frames)) for key, frames in looks.items()}
    out: list[int] = []
    while any(need.values()):
        left = sorted({f for key, frames in looks.items() if need[key] for f in frames} - {*out})
        gain = {f: sum(need[key] > 0 and f in frames for key, frames in looks.items()) for f in left}
        away = {f: min((abs(f - other) for other in out), default=0) for f in left}
        out.append(max(left, key=lambda f: (gain[f], away[f])))
        for key, frames in looks.items():
            need[key] -= need[key] > 0 and out[-1] in frames
    return sorted(out)


def found(box: np.ndarray, detections: Iterable[Detection], kind: str) -> float:
    """How sure the detector is of whoever was pasted into this box, 0 if it does not find them."""
    fits = (d for d in detections if d.kind in judge.MATCHES[kind] and judge.agreement(box, d.box) >= 0.3)
    return max((d.score for d in fits), default=0.0)
