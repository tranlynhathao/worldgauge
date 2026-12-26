"""What a camera above the one that filmed would have seen, drawn from the frames of the video themselves.

A street in 3D can be looked at from anywhere, but it is never as sharp as the video it was made from. So the
camera that follows the car stands `LIFT` metres above the one that filmed, at the same moment, and every pixel of
the frame is moved to where it is seen from up there. For that one has to know how far away everything is.
`deep.py` says so for every frame, up to a factor that the road tells, because the LiDAR of the real drive measured
where that lies. It also says what is one thing, as a car, a person or a post has to move as a whole.

The pictures are upright cylinders around the camera: every column is a way to look, every row a slope. Going up
then moves everything along its column, by `LIFT` over its distance, and nothing is bent sideways. What the frame
does not show, behind the things in front and under the bonnet, comes from other frames of the video, the closest
in time first. A network paints the small rest (LaMa, Suvorov et al. 2022), each place only once, so that it stays
the same.
"""

from __future__ import annotations

import json
import multiprocessing
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from worldgauge import parallax, posts
from worldgauge.lidar import Ground
from worldgauge.scene import FRAMES, HEIGHT, WIDTH, Scene
from worldgauge.street import spread

LIFT = 0.6  # metres
WIDE, HIGH = 2176, 1248  # pixels of a picture
SIDE = np.radians(58.5)  # how far around it reaches to each side: the lens sees 58.8 degrees at least
FOCAL = WIDE / 2 / SIDE  # pixels for one radian around, and for a slope of one
FILMED, ABOVE = 0.80, 0.375  # the slope at the upper edge of a picture from where it was filmed, and from above
LOW = -0.40  # the lens sees nothing below this slope
COARSE = 4  # pixels to one of the small pictures in which frames are compared
WINDOWS = 10  # `away.py` looks at so many parts of a video, each with a scale of its own
RIM = 3  # pixels around a thing that still show some of it
TOUCH = 0.2  # between two things in front of each other a gap opens only if their distances differ by more
STEPS = np.arange(np.log(4), np.log(150), 0.2)  # distances as the network gives them, as logarithms
EVERY = 8  # in one of so many frames a network paints what no frame shows, and the others take it from there
SMALL = 4  # pixels to one of the small pictures that a film carries below its own
FADES = 0.25  # the slope over which a reflection on the road fades towards the camera
AGREE = (*range(-6, 0), *range(1, 7))  # the frames around one that have to agree on where things stand
NEAR = (1, 2, 3, 5, 8, 12)  # and how far from it those are that are asked what it overlooks
THICK = 0.1  # the network misses a larger share of the road than this only in thick fog and where it mirrors

GROUND, SKY, TREE, BUILT, THIN, PERSON, VEHICLE, UNKNOWN = range(8)
STANDING, THINGS = (TREE, BUILT, THIN), (THIN, PERSON, VEHICLE)
# The classes of Cityscapes, 20 for water and 21 for boats, and what is left.
GROUPS = np.full(256, BUILT, np.uint8)
for _group, _classes in {
    GROUND: (0, 1, 9, 20),
    SKY: (10,),
    TREE: (8,),
    THIN: (5, 6, 7),
    PERSON: (11, 12, 17, 18),
    VEHICLE: (13, 14, 15, 16),
}.items():
    GROUPS[list(_classes)] = _group

# Where the car that films sees itself: the upper edge of its bonnet, and of a sensor on it, in pixels of the
# frame.
BONNET = (
    *((0, 571), (120, 590), (240, 608), (360, 622), (470, 630), (596, 628), (596, 588), (648, 588), (648, 628)),
    *((700, 628), (800, 632), (900, 645), (960, 654), (1040, 638), (1120, 622), (1200, 600), (1280, 576)),
)


def windows() -> list[np.ndarray]:
    return np.array_split(np.arange(FRAMES), WINDOWS)


def bonnet(lower: float | None) -> np.ndarray:
    """The pixels of a frame that show the car that films, if it lies so much lower than usual, or not at all."""
    from PIL import Image, ImageDraw

    board = Image.new("1", (WIDTH, HEIGHT))
    if lower is not None:
        edge = [(x, y + lower - 5) for x, y in BONNET]
        ImageDraw.Draw(board).polygon([(0, 2 * HEIGHT), *edge, (WIDTH, 2 * HEIGHT)], fill=1)
    return np.asarray(board)


def lowered(light: np.ndarray) -> float | None:
    """By how many pixels the bonnet lies lower than usual in a video, or None if it is not there: its edge stays
    where it is while everything else moves, and where little of that is seen it lies lower. `light` are some
    frames without colours, cut off above line 480."""
    from scipy import ndimage

    soft = ndimage.gaussian_filter(light.astype(np.float32), (0, 1.2, 1.2))
    across, down = np.gradient(soft, axis=2), np.gradient(soft, axis=1)
    usual = np.median(np.hypot(across, down), 0) + 0.4
    still = ndimage.maximum_filter1d(np.hypot(np.median(across, 0), np.median(down, 0)) / usual, 5, axis=0)
    x = np.arange(WIDTH)
    edge = np.interp(x + 0.5, *np.array([p for p in BONNET if p[1] != 588], float).T)
    parts = [(x > 200) & (x < 1100) & ((x < 585) | (x > 660)), (x > 20) & (x < 470), (x > 800) & (x < 1260)]
    best = 0.0
    for lower in range(-12, 60, 2):
        row = (edge + lower - 480).round().astype(int)
        inside = row < len(still)
        there = still[row.clip(0, len(still) - 1), x]
        found = [there[p & inside].mean() if (p & inside).sum() > 0.5 * p.sum() else 0 for p in parts]
        best = max(best, float(np.mean(found)))
    return 0 if best > 0.53 else 34 if best > 0.38 else None


def _sample(picture: np.ndarray, x: np.ndarray, y: np.ndarray, order: int = 1) -> np.ndarray:
    """A picture at places in pixels, the middle of the first at 0.5."""
    from scipy import ndimage

    at = [np.asarray(y, np.float32) - 0.5, np.asarray(x, np.float32) - 0.5]
    if picture.ndim == 2:
        return ndimage.map_coordinates(picture, at, order=order, mode="nearest")
    layers = (ndimage.map_coordinates(picture[..., k], at, order=order, mode="nearest") for k in range(3))
    return np.stack(list(layers), -1)


def _nearest(known: np.ndarray, within: float = np.inf) -> tuple[np.ndarray, ...]:
    """For every pixel the row and the column of the closest known one, or its own if none is that close."""
    from scipy import ndimage

    away, at = ndimage.distance_transform_edt(~known, return_indices=True)
    here = np.indices(known.shape, sparse=True)
    return tuple(np.where(away <= within, a, h) for a, h in zip(at, here, strict=True))


def outlined(what: np.ndarray, picture: np.ndarray, reach: int) -> np.ndarray:
    """The groups with their borders moved onto the edges of the picture: one guided filter (He, Sun and Tang 2013)
    for each, and every pixel goes to the group that has most of it."""
    from scipy import ndimage

    def mean(v: np.ndarray) -> np.ndarray:
        return ndimage.uniform_filter(v, 2 * reach + 1, mode="nearest")

    p = [picture[..., k].astype(np.float32) / 255 for k in range(3)]
    about = [mean(v) for v in p]
    # The spread of the colours, a symmetric 3 x 3 matrix for every pixel, and its inverse.
    a, b, c, d, e, f = (
        mean(p[i] * p[j]) - about[i] * about[j] + (2e-4 if i == j else 0)
        for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    )
    turned = [[d * f - e * e, c * e - b * f, b * e - c * d], [None, a * f - c * c, b * c - a * e], [None, None]]
    turned[2] = [None, None, a * d - b * b]
    size = a * turned[0][0] + b * turned[0][1] + c * turned[0][2]
    most, best = np.full(what.shape, -np.inf, np.float32), what.copy()
    for kind in np.unique(what):
        mine = (what == kind).astype(np.float32)
        share = mean(mine)
        both = [mean(v * mine) - m * share for v, m in zip(p, about, strict=True)]
        slope = [sum(turned[min(i, j)][max(i, j)] * both[j] for j in range(3)) / size for i in range(3)]
        level = share - sum(s * m for s, m in zip(slope, about, strict=True))
        value = sum(mean(s) * v for s, v in zip(slope, p, strict=True)) + mean(level)
        more = (share > 0) & (value > most)
        best[more], most[more] = kind, value[more]
    return best


class Stand(NamedTuple):
    """Where a camera stands and which way it looks."""

    eye: np.ndarray
    face: float
    part: int = 1  # pixels to one of its own


class Ring:
    """What an upright cylinder around the camera of one frame sees, `part` pixels at a time."""

    def __init__(self, scene: Scene, frame: int, part: int = 1):
        pose = scene.camera_pose(frame)
        self.part, self.eye, self.face = part, pose[:3, 3], float(np.arctan2(pose[1, 2], pose[0, 2]))
        self.around = SIDE - (np.arange(WIDE // part) + 0.5) * part / FOCAL
        self.slope = FILMED - (np.arange(round((FILMED - LOW) * FOCAL / part)) + 0.5) * part / FOCAL
        self.rays = rays(self.face + self.around, self.slope)
        self.x, self.y = scene.camera.project(self.rays.reshape(-1, 3) @ pose[:3, :3]).T.reshape(
            2, *self.rays.shape[:2]
        )
        self.shown = (self.x > 1) & (self.x < WIDTH - 1) & (self.y > 1) & (self.y < HEIGHT - 1)

    def of(self, picture: np.ndarray, order: int = 1) -> np.ndarray:
        """A picture of the whole frame, of whatever size, as the ring sees it."""
        size = picture.shape[1] / WIDTH
        if order:
            return _sample(picture, self.x * size, self.y * size, order)
        i = (np.nan_to_num(self.x) * size).astype(int).clip(0, picture.shape[1] - 1)
        j = (np.nan_to_num(self.y) * size).astype(int).clip(0, picture.shape[0] - 1)
        return picture[j, i]


def rays(ways: np.ndarray, slopes: np.ndarray) -> np.ndarray:
    """One metre along the ground, for every slope and every way to look."""
    way, slope = np.meshgrid(ways, slopes)
    return np.stack([np.cos(way), np.sin(way), slope], -1)


@dataclass
class Given:
    """A video, and what the networks found in it."""

    scene: Scene
    earth: Ground
    pictures: Sequence[np.ndarray] | Path  # the frames, or a folder with them, enlarged
    names: np.ndarray  # the class of every second pixel
    owners: np.ndarray  # and which thing it belongs to, or 0
    away: np.ndarray  # how far: the logarithm in steps of 0.002, from half a metre on; 0 where it is not known
    bonnet: np.ndarray  # the pixels that show the car that films, unless something else is in front of it
    _posts: dict[int, tuple] = field(default_factory=dict, init=False, repr=False)
    _all: dict[int, tuple] = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def read(cls, folder: Path, scene: Scene, earth: Ground, lower: float | None = 0) -> Given:
        """From the folders `whole`, `away` and `names`."""

        def joined(kind: str, *keys: str) -> list[np.ndarray]:
            parts = [np.load(p) for p in sorted((folder / kind).glob("*.npz"))]
            frames = np.concatenate([p["frames"] for p in parts])
            if not np.array_equal(np.sort(frames), np.arange(FRAMES)):
                raise ValueError(f"{folder / kind} does not hold every frame once")
            return [np.concatenate([p[key] for p in parts])[np.argsort(frames)] for key in keys]

        pictures = [_opened(folder / "whole", frame) for frame in range(FRAMES)]
        found = *joined("names", "names", "owners"), *joined("away", "away")
        return cls(scene, earth.closed(), pictures, *found, bonnet(lower))

    def __post_init__(self) -> None:
        self.names = np.stack([self._theirs(frame) for frame in range(len(self.names))])
        for frame in range(len(self.names)):
            self.names[frame][self._driven(frame)] = 0

    def _theirs(self, frame: int) -> np.ndarray:
        """The classes, but all that belongs to a thing is what most of it is. A leg in front of water was found to
        be a part of somebody, and called water even so."""
        names, whose = self.names[frame], self.owners[frame].astype(int)
        of = np.bincount((whose * 32 + names).ravel(), minlength=256 * 32).reshape(256, 32).argmax(1)
        thing = np.isin(GROUPS[of], THINGS) & (np.arange(256) > 0)
        return np.where(thing[whose], of[whose], names).astype(names.dtype)

    def _driven(self, frame: int) -> np.ndarray:
        """The road where it was taken for something that stands, like a bridge: the car drives over it. Whatever
        hangs together with what is on its way, and is no closer than the ground, belongs to it."""
        from scipy import ndimage

        pose, names = self.scene.camera_pose(frame), self.names[frame]
        place, ahead, long = self._way
        on = long - long[np.linalg.norm(place - pose[:2, 3], axis=1).argmin()]
        some = (on > 4) & (on < 15)
        spot = np.concatenate([place[some] + k * np.c_[-ahead[some, 1], ahead[some, 0]] for k in (-0.7, 0, 0.7)])
        spot = (np.c_[spot, self.earth.level(spot)] - pose[:3, 3]) @ pose[:3, :3]
        x, y = (self.scene.camera.project(spot[spot[:, 2] > 1]) // 2).astype(int).T
        inside = (x >= 0) & (x < names.shape[1]) & (y >= 0) & (y < names.shape[0])
        stands = np.isin(GROUPS[names], (SKY, TREE, BUILT))
        x, y = x[inside], y[inside]
        wrong = stands[y, x] & ~self.bonnet[1::2, ::2][y, x]
        x, y = x[wrong], y[wrong]
        out = np.zeros(names.shape, bool)
        if len(x) < 5:
            return out
        parts, _ = ndimage.label(stands)
        out = np.isin(parts, parts[y, x])
        rows, columns = np.nonzero(out)
        rays = self.scene.camera.rays(np.c_[columns, rows] * 2 + 1.0) @ pose[:3, :3].T
        off, size = np.full(names.shape, -np.inf, np.float32), self.away.shape[1] / HEIGHT
        off[out] = _sample(self.far(frame), (columns * 2 + 1) * size, (rows * 2 + 1) * size)
        off[out] -= np.log(self.earth.meets(pose[:3, 3], rays))
        return out & (off > np.median(off[y, x]) - 0.45)

    def own(self, frame: int) -> np.ndarray:
        """The pixels that show the car that films. A car or a person that is seen right above its bonnet reaches
        a little below the edge of it."""
        whose, below = self.owners[frame], self.bonnet[1::2, ::2]
        size, low = (np.bincount(v.ravel(), minlength=256) for v in (whose, whose[below]))
        thing = np.bincount(whose[np.isin(GROUPS[self.names[frame]], (PERSON, VEHICLE))], minlength=256)
        others = (low < 0.5 * size) & (thing > 0.5 * size) & (np.arange(256) > 0)
        rows, edge = np.arange(len(whose))[:, None], np.where(below.any(0), below.argmax(0), len(whose))
        above_ = whose[(edge - 4).clip(0), np.arange(whose.shape[1])]
        theirs = others[whose] & (whose == above_) & (rows < edge + 30)
        return self.bonnet & ~theirs.repeat(2, 0).repeat(2, 1)

    def posts(self, frame: int, part: int) -> np.ndarray:
        """Where a ring of that size shows posts that the network missed, or what is in front of them."""
        ring, size = Ring(self.scene, frame, part), 2
        pixels, shape = self._found(frame)
        out = np.zeros(shape, bool)
        out.flat[pixels] = True
        if part > size:  # a thin one still shows in a small picture
            out = out[: len(out) // 2 * 2, : out.shape[1] // 2 * 2]
            out = out.reshape(len(out) // 2, 2, -1, 2).any((1, 3))
            size *= 2
        y, x = (((np.arange(n) + 0.5) * part / size).astype(int) for n in (len(ring.slope), len(ring.around)))
        return out[y.clip(0, len(out) - 1)][:, x.clip(0, out.shape[1] - 1)]

    def look_for_posts(self, parts: int = 1) -> None:
        """In all frames, so that every process knows them."""
        for do, known in ((self._seen, self._posts), (self._found, self._all)):
            known.update(enumerate(_each(do, range(len(self.names)), parts)))

    def _seen(self, frame: int) -> tuple[np.ndarray, tuple[int, int], list]:
        """The posts found in one frame by itself, and its signs. They are looked for at half the size."""
        if frame in self._posts:
            return self._posts[frame]
        names, colour = self._half(frame)
        found = np.zeros(names.shape, bool)
        if np.isin(names, posts.POSTS).any():
            half, small = (Ring(self.scene, frame, k) for k in (2, 4))
            true, down = np.full(small.rays.shape[:2], np.inf, np.float32), small.slope < -0.012
            ways = small.rays[down]
            true[down] = self.earth.meets(small.eye, ways.reshape(-1, 3)).reshape(ways.shape[:2])
            y, x = (np.arange(n) // 2 for n in names.shape)
            true = np.log(true)[y.clip(0, len(true) - 1)][:, x.clip(0, true.shape[1] - 1)]
            found = posts.missed(names, colour, half.of(self.far(frame)) - _along(half), true)
        self._posts[frame] = np.flatnonzero(found), names.shape, posts.signs(names, found)
        return self._posts[frame]

    def _found(self, frame: int) -> tuple[np.ndarray, tuple[int, int]]:
        """All posts found in a frame, with the help of what the frames before and after show."""
        if frame not in self._all:
            pixels, shape, signs = self._seen(frame)
            found = np.zeros(shape, bool)
            found.flat[pixels] = True
            if signs:
                near = [f for f in range(frame - 10, frame + 11) if f != frame and 0 <= f < len(self.names)]
                others = [(f - frame, self._seen(f)[2]) for f in near]
                names, colour = self._half(frame)
                found = posts.again(names, colour, found, others)
            self._all[frame] = np.flatnonzero(found), shape
        return self._all[frame]

    def _half(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        half = Ring(self.scene, frame, 2)
        names = half.of(np.where(self.own(frame)[1::2, ::2], 255, self.names[frame]), 0)
        return names, half.of(self.picture(frame).astype(np.float32))

    def far(self, frame: int) -> np.ndarray:
        """The logarithm of the distance, with the gaps closed."""
        code = self.away[frame]
        return (code * np.float32(0.002) + np.float32(np.log(0.5)))[_nearest(code > 0)]

    def picture(self, frame: int) -> np.ndarray:
        return _opened(self.pictures, frame) if isinstance(self.pictures, Path) else self.pictures[frame]

    def parked(self, frame: int) -> np.ndarray:
        """Where the labels have something: 1 if it stands still, 2 if it moves."""
        out, moving = np.zeros((HEIGHT, WIDTH), np.uint8), {o.id: o.moving for o in self.scene.objects(frame)}
        for key, mask in self.scene.boxes(frame).items():
            out[mask] = 1 + moving[key]
        return out

    @cached_property
    def _way(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The way of the camera, one point for every 0.1 m or more: its places, its headings, and how long it
        is."""
        poses = np.concatenate([[self.scene.camera_pose(f) for f in range(FRAMES)], self.scene.onward(20)])
        kept = [0]
        for i, place in enumerate(poses[:, :2, 3]):
            if np.linalg.norm(place - poses[kept[-1], :2, 3]) > 0.1:
                kept.append(i)
        ahead = poses[kept][:, :2, 2]
        place = poses[kept][:, :2, 3]
        long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(place, axis=0), axis=1))]
        return place, ahead / np.linalg.norm(ahead, axis=1, keepdims=True), long

    def further(self, place: np.ndarray, metres: float) -> np.ndarray:
        """The same spots of the road, but so many metres on along the way of the car."""
        from scipy.spatial import cKDTree

        spot, ahead, long = self._way
        i = cKDTree(spot).query(place[:, :2])[1]
        off, aside = place[:, :2] - spot[i], np.c_[-ahead[:, 1], ahead[:, 0]]
        to = long[i] + (off * ahead[i]).sum(1) + metres
        at, turned = (np.stack([np.interp(to, long, v[:, k]) for k in (0, 1)], 1) for v in (spot, aside))
        at += np.maximum(to - long[-1], 0)[:, None] * ahead[-1] + (off * aside[i]).sum(1)[:, None] * turned
        return np.c_[at, self.earth.level(at)]


@lru_cache(maxsize=10)
def _opened(folder: Path, frame: int) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(folder / f"{frame:03}.jpg").convert("RGB"))


@dataclass
class Look:
    """One frame, with how far away everything in it is along the ground."""

    ring: Ring
    far: np.ndarray  # the logarithm of the distance
    what: np.ndarray  # the group
    thing: np.ndarray  # which car, person or post, or 0
    known: np.ndarray
    colour: np.ndarray | None
    airy: np.ndarray  # where a tree is as light as the sky behind it
    beyond: np.ndarray | None  # the light of the sky, also behind everything else, at a quarter of the size
    about: dict[int, tuple[int, float]]  # for every car and person its group and its distance
    still: set[int]  # those that are parked


@dataclass
class Steady:
    """What all frames together say, so that nothing trembles from one to the next."""

    scale: np.ndarray  # for every frame and each of `STEPS`: what to add to the logarithm of a distance
    missed: float = 0.0  # the share of the road that lies somewhere else even so
    # For every frame what the drive says of trees and buildings (`parallax.py`): usually, and of each of them, in
    # small pictures.
    tables: np.ndarray | None = None
    placed: np.ndarray | None = None
    shift: np.ndarray | None = None  # to add to the logarithm of the distance of what stands, in small pictures
    # Beside things that are closer: how far away it is, how much that counts, and whether a tree there is a wood.
    beside: np.ndarray | None = None
    # For every frame the logarithm of how far away its cars and people are, by their numbers.
    things: list[dict[int, float]] = field(default_factory=lambda: [{} for _ in range(FRAMES)])
    still: list[set[int]] | None = None

    @property
    def thick(self) -> bool:
        """Whether the network cannot be trusted: it takes what fades in thick fog for near, and what a wet road
        mirrors for something that lies below it."""
        return self.missed > THICK


def _parts(given: Given, frame: int, part: int) -> tuple[Ring, np.ndarray, np.ndarray, np.ndarray | None]:
    """The groups in one frame and whose they are. In a full picture the outlines lie where its edges are."""
    ring = Ring(given.scene, frame, part)
    what, whose = GROUPS[ring.of(given.names[frame], 0)], ring.of(given.owners[frame], 0).astype(np.int32)
    car, post = ring.of(given.own(frame), 0), given.posts(frame, part)
    post &= ~np.isin(what, (PERSON, VEHICLE))
    ring.shown &= ~car
    what[post], what[car], whose[car] = THIN, GROUND, 0
    if part > 1:
        return ring, what, whose, None
    colour = ring.of(given.picture(frame).astype(np.float32))
    # Things keep their outlines but for a few pixels, or a dark head goes to the dark hill behind it. Only the
    # arms of a post are looked for in all of the sky around it, as the network misses many of them.
    wide = outlined(what, colour, 24)
    arms = (wide == THIN) & (what == SKY)
    what = outlined(np.where((np.isin(what, THINGS) | np.isin(wide, THINGS)) & ~arms, what, wide), colour, 8)
    what[post & ~np.isin(what, (PERSON, VEHICLE))] = THIN  # it was found by its own edges
    what[car] = GROUND
    return ring, what, whose, colour


def _road(ring: Ring, earth: Ground, what: np.ndarray, far: np.ndarray) -> np.ndarray:
    """The logarithm of how far away the measured ground is, or infinity, also for what lies behind a step in it
    that the picture does not show (`far` is what the network says): there the video has water instead of a slope,
    or something else that was not there."""
    true, down = np.full(ring.rays.shape[:2], np.inf, np.float32), ring.slope < -0.012
    true[down] = earth.meets(ring.eye, ring.rays[down].reshape(-1, 3)).reshape(-1, len(ring.around))
    true = np.log(true)
    ground, last = (what == GROUND) & np.isfinite(true), len(true) - 1
    # The next of the ground below every pixel, also below somebody who stands in front of it.
    rows = np.where(ground, np.arange(last + 1)[:, None], last)
    under = np.minimum.accumulate(rows[::-1], 0)[::-1][1:]
    both = ground[:-1] & np.take_along_axis(ground, under, 0)
    rise, seen = (
        np.where(both, v[:-1] - np.take_along_axis(v, under, 0), 0) for v in (np.where(ground, true, 0), far)
    )
    down = np.log(np.maximum(-ring.slope, 0.01))
    flat = down[under] - down[:-1, None]  # as much as on a road without a step
    step = (rise - flat > 0.25) & (seen < rise / 2)
    true[:-1][np.logical_or.accumulate(step[::-1], 0)[::-1]] = np.inf
    return true


def _offsets(given: Given, frame: int) -> tuple[np.ndarray, float]:
    """What to add to the logarithm of the network's distances so that the road ahead lies where it was measured,
    for each of `STEPS`, or not a number where too little of the road is seen. And how much of the road lies
    somewhere else even so."""
    ring, what, _, _ = _parts(given, frame, COARSE)
    far = ring.of(given.far(frame)) - _along(ring)
    true = _road(ring, given.earth, what, far)
    road = (what == GROUND) & ring.shown & (true < np.log(64)) & (np.abs(ring.around)[None] < 0.6)
    true, far, out = true[road], far[road], np.full(len(STEPS), np.nan)
    for k, step in enumerate(STEPS):
        near = np.abs(far - step) < 0.15
        if near.sum() > 60:
            out[k] = np.median((true - far)[near])
    known = np.isfinite(out)
    if not known.any():
        return out, np.nan
    left = true - far - np.interp(far, STEPS[known], out[known])
    return out, float((np.abs(left) > 0.5).mean())


def _along(ring: Ring) -> np.ndarray:
    """From the logarithm of a distance to that of the distance along the ground."""
    return 0.5 * np.log1p(ring.slope[:, None] ** 2).astype(np.float32)


def scales(offsets: np.ndarray) -> np.ndarray:
    """The same for all frames, without gaps. The network draws together what is far away, so that a street gets
    too short, more in one of its windows than in the next: in each of them every step follows a line."""
    offsets = offsets.copy()
    for row in offsets:
        known = np.isfinite(row)
        if known.sum() > 2:
            row[:] = np.interp(STEPS, STEPS[known], _smooth(row[known]))
        else:
            row[:] = np.nan
    usual, out = np.nanmedian(offsets, 0), np.empty_like(offsets)
    for window in windows():
        x = window - window.mean()
        for k in range(len(STEPS)):
            found = np.isfinite(offsets[window, k])
            v, sure = np.where(found, offsets[window, k], usual[k]), np.where(found, 1.0, 0.01)
            weight = sure
            for _ in range(4):
                middle = np.average(x, weights=weight)
                slope = (weight * (x - middle) * v).sum() / (weight * (x - middle) ** 2).sum()
                level = np.average(v, weights=weight)
                line = level + np.clip(slope, -0.02, 0.02) * (x - middle)
                weight = sure / (1 + ((v - line) / 0.03) ** 2)
            out[window, k] = line
    return out


def _smooth(row: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    return ndimage.gaussian_filter1d(row, 1, mode="nearest")


def _inwards(far: np.ndarray, what: np.ndarray, px: float) -> None:
    """At the outlines of trees and buildings the network's distances run into those of what is behind, and where
    one house ends in front of another from the one into the other: but nothing is in between."""
    from scipy import ndimage

    wide = 2 * max(1, round(6 * px)) + 1
    for kind in (TREE, BUILT):
        mine = what == kind
        inner = ndimage.binary_erosion(mine, iterations=max(1, round(7 * px)))
        if inner.any():
            away, at = ndimage.distance_transform_edt(~inner, return_indices=True)
            rim = mine & ~inner & (away < 16 * px)
            far[rim] = far[at[0][rim], at[1][rim]]
        low = ndimage.minimum_filter(np.where(mine, far, np.inf), wide)
        high = ndimage.maximum_filter(np.where(mine, far, -np.inf), wide)
        step = mine & (high - low > 2 * STEP)
        far[step] = np.where(far - low < high - far, low, high)[step]


def _single(
    what: np.ndarray, whose: np.ndarray, group: np.ndarray, post: np.ndarray
) -> tuple[np.ndarray, list[tuple[int, int, tuple[slice, slice]]]]:
    """Each car, person and post as one thing: a number for every pixel, and for every number its group and where
    it is. Cars and people keep the numbers they were given, posts and signs get new ones; one that goes on behind
    somebody stays one (`post`). `group` is that of every owner."""
    from scipy import ndimage

    thing, found = np.zeros(what.shape, np.int32), []
    for kind in (PERSON, VEHICLE):
        mine = what == kind
        if (named := mine & (group[whose] == kind)).any():
            thing[mine] = whose[_nearest(named)][mine]
        elif mine.any():
            thing[mine] = ndimage.label(mine)[0][mine] + 256
    first = int(thing.max()) + 1
    thin = what == THIN
    of, _ = ndimage.label(thin | post, np.ones((3, 3)))
    thing[thin] = of[thin] + first
    for number, box in enumerate(ndimage.find_objects(thing), 1):
        if box is not None:
            kinds = what[box][thing[box] == number]
            found.append((number, int(np.bincount(kinds).argmax()), box))
    return thing, found


def _said(given: Given, frame: int, steady: Steady, ring: Ring, what: np.ndarray) -> np.ndarray:
    """The logarithm of how far away the network says everything is, as the road ahead corrects it."""
    far = ring.of(given.far(frame)) - _along(ring)
    far += np.interp(far, STEPS, steady.scale[frame]).astype(np.float32)
    _inwards(far, what, 1 / ring.part)
    return far


def _whole(
    far: np.ndarray,
    true: np.ndarray,
    ring: Ring,
    what: np.ndarray,
    thing: np.ndarray,
    kind: int,
    box: tuple,
    n: int,
    loose: float = 0.2,
) -> np.ndarray | None:
    """The distance of a thing for all of its pixels: the same in each column, and everywhere unless it is long.
    Where it is seen to touch the measured ground that tells how far away it is, the more so the more the network
    is usually off (`loose`)."""
    from scipy import ndimage

    mask, px = thing[box] == n, 1 / ring.part
    if mask.sum() < 6:
        return None
    high, wide = mask.shape
    inner = ndimage.binary_erosion(mask, iterations=max(1, round(4 * px)))
    inner = inner if inner.sum() > 0.25 * mask.sum() else mask
    d = np.where(inner, far[box], np.nan)
    some = np.flatnonzero(inner.any(0))
    of = np.nanpercentile(d[:, some], 30 if kind == THIN else 50, axis=0)
    if kind == PERSON or wide < 0.7 * high or len(some) < 6:
        each = np.full(wide, np.median(of))
    else:
        each = np.interp(np.arange(wide), some, of)
        each = ndimage.median_filter(each, max(1, round(41 * px)), mode="nearest")
        each = ndimage.gaussian_filter1d(each, 14 * px, mode="nearest")
    lowest = high - 1 - np.argmax(mask[::-1], 0)
    under = np.minimum(lowest + box[0].start + max(1, round(3 * px)), len(ring.slope) - 1)
    column = np.arange(wide) + box[1].start
    stands = mask.any(0) & (what[under, column] == GROUND) & ring.shown[under, column]
    stands &= np.isfinite(true[under, column])
    if kind != VEHICLE:
        feet = lowest > high - 1 - max(6 * px, 0.06 * high)
        stands &= feet
    if stands.sum() >= max(1, min(12 * px, 0.4 * ((feet & mask.any(0)).sum() if kind == THIN else wide))):
        # The ground says less the flatter it is seen, and how tall such a thing usually is says something too.
        off = np.percentile((true[under, column] - each)[stands], 20 if kind == VEHICLE else 50)
        down = max(-float(ring.slope[under[stands]].min()), 0.01)
        told, sure = [0.0, off], [loose**-2, 1 / (0.09**2 + (0.006 / down) ** 2)]
        if kind != THIN:
            usual, spreads = (1.7, 0.15) if kind == PERSON else (1.6, 0.25)
            told.append(np.log(usual * FOCAL / (high * ring.part)) - float(np.median(each)))
            sure.append(spreads**-2)
        if abs(off) < 4 * loose:
            each = each + np.average(told, weights=sure)
    out = np.broadcast_to(each, mask.shape).copy()
    # Its foot is never further away than the ground right below, or a gap would open there.
    less = np.where(stands, true[under, column] - each, 0)
    if kind == VEHICLE and stands.any() and (least := np.percentile(less[stands], 10)) < 0:
        less = ndimage.minimum_filter1d(less.clip(max(least, -0.3), 0), max(3, round(60 * px)))
        less = ndimage.gaussian_filter1d(less, 20 * px)
        low = np.median(lowest[stands])
        out += less * (1 - (low - np.arange(high)[:, None]) / max(0.4 * high, 1)).clip(0, 1)
    return out


def _missed(off: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """How far the network is off in thick fog: for everything as much as for the road below it."""
    foot = measured.copy()
    foot[1:] &= ~measured[:-1]
    if not foot.any():
        return np.zeros_like(off)
    return spread(np.where(foot, off, 0)[..., None], foot[..., None].astype(np.float32))[..., 0]


def _feet(said, stands, ground, below: np.ndarray, slope: np.ndarray, px: float) -> tuple[np.ndarray, ...]:
    """Where something stands on some of the ground, with ground (`below`) further down too: its lowest pixels and
    a row well inside it. Not where the network sees a step: the one hides the foot of the other, or hangs in front
    of it."""
    y, x = np.nonzero(stands[:-1] & ground[1:])
    reach, down = max(1, round(8 * px)), np.maximum(-slope, 0.004)
    high, low = np.maximum(y - reach, 0), np.minimum(y + 1 + reach, len(said) - 1)
    step, even = said[high, x] - said[low, x], np.log(down[low] / down[y + 1])
    foot = stands[high, x] & below[low, x] & (step > -2 * STEP) & (step < even + 2 * STEP)
    return y[foot], x[foot], high[foot]


def _up_to(far, said, stands, measured: np.ndarray, slope: np.ndarray, px: float) -> np.ndarray:
    """What to add to the distances of the measured ground, so that it reaches the foot of what stands on it even
    if the drive tells that this is further away: what is painted does not always pass by as fast as the ground
    beside it. Only the last bit of the ground is drawn longer, and no gap opens there."""
    from scipy import ndimage

    more, known = np.zeros_like(far), np.zeros(far.shape, bool)
    y, x, high = _feet(said, stands, measured, measured, slope, px)
    if not len(y):
        return more
    more[y + 1, x], known[y + 1, x] = np.maximum(far[high, x] - far[y + 1, x], 0), True
    away = ndimage.distance_transform_edt(~known)
    more = spread(more[..., None], known[..., None].astype(np.float32))[..., 0]
    torn = LIFT * FOCAL * px * (np.exp(-far) - np.exp(-far - more))
    share = (1 - away / np.maximum(2 * torn, 12 * px)).clip(0, 1)
    return np.where(measured, more * share**2 * (3 - 2 * share), 0).astype(np.float32)


def _as_far_as(far, said, off, rest, stands, true, slope: np.ndarray, px: float) -> np.ndarray:
    """How far the network is off for the ground that was not measured (`rest`). What stands on it, like a boat on
    the water, was placed by itself (`far`): from where the ground was measured (`true`, or not a number) to there
    it goes over evenly from the one (`off`) to the other, or a gap would open below the boat."""
    from scipy import ndimage

    measured = np.isfinite(true)
    y, x, _ = _feet(said, stands, rest, rest | measured, slope, px)
    if not len(y):
        return off
    # But no ground is closer than what is seen of it below: that is fog, which the network takes for near.
    far = np.fmax(far[y, x], np.fmax.accumulate(true[::-1], 0)[::-1][y + 1, x] - STEP)
    more, known = np.zeros_like(said), np.zeros(said.shape, bool)
    more[y + 1, x], known[y + 1, x] = far - said[y + 1, x], True
    more = spread(more[..., None], known[..., None].astype(np.float32))[..., 0]
    if not measured.any():
        return more
    one, other = (ndimage.distance_transform_edt(~v) for v in (measured, known))
    share = one / np.maximum(one + other, 1e-6)
    return off * (1 - share) + more * share


def _faded(true: np.ndarray, what: np.ndarray, thing: np.ndarray, found: list, px: float) -> tuple[list, list]:
    """In thick fog lamps, lights and signs belong to what is seen around them, as the glow around a light does.
    What is left of the things that were found, and for every post that is seen to stand on the road its pixels,
    how far away its foot is, and the rows of its top and of its foot."""
    from scipy import ndimage

    left, posts, reach = [], [], max(1, round(4 * px))
    for n, kind, box in found:
        if kind != THIN:
            left.append((n, kind, box))
            continue
        mask = thing[box] == n
        high, wide = mask.shape
        lowest = high - 1 - np.argmax(mask[::-1], 0)
        under = np.minimum(lowest + box[0].start + max(1, round(3 * px)), len(what) - 1)
        column = np.arange(wide) + box[1].start
        stands = mask.any(0) & (what[under, column] == GROUND) & np.isfinite(true[under, column])
        stands &= lowest > high - 1 - max(6 * px, 0.06 * high)
        foot = np.median(true[under, column][stands]) if stands.any() else np.inf
        if foot < np.log(15):  # close enough to be seen well
            left.append((n, kind, box))
            continue
        wider = tuple(slice(max(s.start - reach, 0), s.stop + reach) for s in box)
        here = thing[wider] == n
        around = what[wider][ndimage.binary_dilation(here, iterations=reach) & ~here]
        around = np.bincount(around[np.isin(around, (SKY, TREE, BUILT))], minlength=8)
        place = tuple(v + s.start for v, s in zip(np.nonzero(mask), box, strict=True))
        what[place], thing[place] = around.argmax() if around.any() else SKY, 0
        if np.isfinite(foot):
            posts.append((place, foot, box[0].start, box[0].stop - 1))
    return left, posts


def look(given: Given, frame: int, steady: Steady, part: int = 1) -> Look:
    """How far away everything in one frame is: the ground where it was measured, cars, people and posts each as
    one thing, and the sky as far as what is below it, so that it moves along and is torn nowhere."""
    ring, what, whose, colour = _parts(given, frame, part)
    said, px = _said(given, frame, steady, ring, what), 1 / part
    far, true = said.copy(), _road(ring, given.earth, what, said)
    ground, stands = what == GROUND, np.isin(what, STANDING if steady.thick else (TREE, BUILT))
    measured = ground & np.isfinite(true)
    if steady.tables is not None:
        far[stands] += parallax.taken(steady.placed[frame], steady.tables[frame], far, stands)
    if steady.shift is not None:
        size = steady.shift.shape[2] / far.shape[1]
        y, x = (np.indices(far.shape) + 0.5) * size
        more = _sample(steady.shift[frame].astype(np.float32), x, y)
        far = np.where(np.isin(what, (TREE, BUILT)), far + more, far)
    if steady.thick:
        off = _missed(true - said, measured)
        far = np.where(stands, far, far + off)
    elif measured.any():  # where it was not measured the ground goes on from where it was
        off = spread(np.where(measured, true - said, 0)[..., None], 1.0 * measured[..., None])[..., 0]
    else:
        off = np.zeros_like(far)
    if (rest := ground & ~measured).any():
        lies = np.where(measured, true, np.nan)
        far[rest] = (said + _as_far_as(far, said, off, rest, stands, lies, ring.slope, px))[rest]
    far[measured] = true[measured]
    far += _up_to(far, said, np.isin(what, (TREE, BUILT)), measured, ring.slope, px)
    pairs = given.owners[frame].astype(int) * 8 + GROUPS[given.names[frame]]
    group = np.bincount(pairs.ravel(), minlength=2048).reshape(256, 8).argmax(1)
    group[0] = UNKNOWN
    thing, found = _single(what, whose, group, given.posts(frame, part))
    found, posts = _faded(true, what, thing, found, px) if steady.thick else (found, [])
    if steady.shift is not None:
        told, share, wood = (_sample(v.astype(np.float32), x, y) for v in steady.beside[frame])
        further = np.isin(what, (GROUND, BUILT)) | ((what == TREE) & (wood > 0.5))
        far = np.where(further & ~measured, far + np.maximum(told - far, 0) * share, far)
    about, still = {}, set()
    parked = ring.of(given.parked(frame), 0) if steady.still is None else None
    for n, kind, box in found:
        each = _whole(far, true, ring, what, thing, kind, box, n, 0.6 if steady.thick else 0.2)
        if each is None:
            continue
        mask = thing[box] == n
        if kind == THIN and steady.shift is not None:
            each = each + np.median(more[box][mask])
        elif kind != THIN:
            each = each - np.median(each) + steady.things[frame].get(n, np.median(each))
            about[n] = kind, float(np.median(each))
            if parked is not None and kind == VEHICLE:
                stands, moves = ((parked[box][mask] == k).sum() for k in (1, 2))
                if stands > 2 * moves and stands > 0.3 * mask.sum():
                    still.add(n)
        far[box] = np.where(mask, each, far[box])
    airy, beyond = _airy(what, colour) if colour is not None else (np.zeros(what.shape, bool), None)
    far = _overhead(far, what, airy, part, steady.thick)
    for place, foot, top, low in posts:  # the foot moves with the road, and the lamp with the fog around it
        share = ((place[0] - top) / max(low - top, 1) * 1.5 - 0.5).clip(0, 1)
        far[place] = -np.log(np.exp(-far[place]) * (1 - share) + np.exp(-foot) * share)
        what[place] = BUILT
    still = still if steady.still is None else steady.still[frame]
    return Look(
        ring,
        far.clip(0, np.log(400)).astype(np.float32),
        what,
        thing,
        ring.shown,
        colour,
        airy,
        beyond,
        about,
        still,
    )


def _overhead(far: np.ndarray, what: np.ndarray, airy: np.ndarray, part: int, thick: bool) -> np.ndarray:
    """The sky as far away as what it is seen above, so that nothing opens between them when the camera goes up,
    and around the crown of a tree as far as that, as some of its twigs are taken for sky. What else reaches into
    it from the side, like a trunk, does not count, but in fog a lamp takes the glow around it along."""
    from scipy import ndimage

    sky, below = what == SKY, np.zeros(what.shape, bool)
    if not sky.any() or sky.all():
        return far
    below[1:] = sky[:-1] & ~sky[1:] & ~np.isin(what[1:], THINGS)
    below = ndimage.binary_opening(below, np.ones((1, max(2, 12 // part))))
    if not below.any():
        below = ndimage.binary_dilation(sky, iterations=2) & ~sky
    near, known = np.exp(-far), below.astype(np.float32)
    crown = ndimage.binary_dilation(airy, iterations=max(1, 6 // part)) & (what == TREE)
    crown = ndimage.binary_opening(crown, iterations=max(1, 4 // part))
    if crown.any():
        away, at = ndimage.distance_transform_edt(~crown, return_indices=True)
        share = np.where(sky, (1.5 - away * part / 80).clip(0, 1), 0)
        near = near * (1 - share) + near[tuple(at)] * share
        known = np.maximum(known, share)
    fill = spread((near * known)[..., None], known[..., None])[..., 0]
    for _ in range(2):
        fill = ndimage.uniform_filter(fill, max(3, 48 // part), mode="nearest")
    if thick and (lamps := what == THIN).any():
        away, at = ndimage.distance_transform_edt(~lamps, return_indices=True)
        share = 0.5 + 0.5 * np.cos(np.pi * ((away * part - 60) / 180).clip(0, 1))
        fill = fill * (1 - share) + near[tuple(at)] * share
    return np.where(sky, -np.log(np.maximum(fill, 1e-4)), far)


def _airy(what: np.ndarray, colour: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Where a tree looks like the sky around it, so that it is the sky that is seen between its leaves, and the
    light of the sky everywhere."""
    from scipy import ndimage

    clear = ndimage.binary_erosion(what == SKY, iterations=4)[::4, ::4, None].astype(np.float32)
    if clear.sum() < 50:
        return np.zeros(what.shape, bool), None
    beyond = spread(colour[::4, ::4] * clear, clear)
    beyond = ndimage.gaussian_filter(beyond, (8, 8, 0), mode="nearest").astype(np.float32)
    y, x = (np.indices(what.shape, np.float32) + 0.5) / 4
    sky = _sample(beyond, x, y)
    off = np.abs(sky - colour).max(-1)
    alike = 22 * ((sky.max(-1) + 8) / 128).clip(0, 1)  # at night a trunk is nearly as dark as the sky
    return (what == TREE) & (off < alike), beyond


# ------------------------------------------------------------------------------------------ all frames together


def _followed(looks: Sequence[Look]) -> list[list[tuple[int, int]]]:
    """Every car and person from frame to frame: the frames and the numbers it has there. In the next frame it is
    the one of its kind that covers most of the same pixels."""
    ways, open_ = [], {}
    for frame, here in enumerate(looks):
        if frame:
            before = looks[frame - 1]
            both = (before.thing > 0) & (here.thing > 0) & (before.what == here.what) & (before.what != THIN)
            pairs, count = np.unique(np.c_[before.thing[both], here.thing[both]], axis=0, return_counts=True)
            sizes = [dict(zip(*np.unique(v.thing, return_counts=True), strict=True)) for v in (before, here)]
            goes, used = {}, set()
            for k in np.argsort(-count):
                a, b = map(int, pairs[k])
                share = count[k] / (sizes[0][a] + sizes[1][b] - count[k])
                if share > 0.3 and a in open_ and a not in goes and b not in used and b in here.about:
                    goes[a] = b
                    used.add(b)
            open_ = {b: open_[a] for a, b in goes.items()}
        for n in here.about:
            if n not in open_:
                open_[n] = []
                ways.append(open_[n])
            open_[n].append((frame, n))
    return ways


def smoothed(x: np.ndarray, y: np.ndarray, reach: float = 7) -> np.ndarray:
    """A curve through values that tremble: around each place a parabola, or less where there are few."""
    out = np.empty(len(x))
    for i, at in enumerate(x):
        near = np.abs(x - at) < reach
        u, v, w = x[near] - at, y[near], (1 - (np.abs(x[near] - at) / reach) ** 3) ** 3
        basis = u[:, None] ** np.arange(min(3, 1 + len(u) // 4))
        for _ in range(3):
            fit = np.linalg.lstsq(basis * w[:, None], v * w, rcond=None)[0]
            w = (1 - (np.abs(u) / reach) ** 3) ** 3 / (1 + ((v - basis @ fit) / 0.03) ** 2)
        out[i] = fit[0]
    return out


class Glance(NamedTuple):
    """One frame as a small picture, before it is known how far away everything is."""

    far: np.ndarray  # what the network says
    off: np.ndarray  # how much further away the ground was measured, or not a number
    kind: np.ndarray  # the group of trees and of buildings, and 0 for everything else
    light: np.ndarray  # its logarithm, or not a number for the sky and for what may move by itself


def _glance(given: Given, frame: int, steady: Steady) -> Glance:
    ring, what, _, _ = _parts(given, frame, COARSE)
    far = _said(given, frame, steady, ring, what)
    true = _road(ring, given.earth, what, far)
    off = np.where((what == GROUND) & ring.shown & np.isfinite(true), true - far, np.nan)
    (high, wide), twice = far.shape, Ring(given.scene, frame, COARSE // 2)
    light = twice.of(given.picture(frame) @ np.array([0.3, 0.59, 0.11], np.float32))[: 2 * high]
    light = np.pad(light, ((0, 2 * high - len(light)), (0, 0)), mode="edge")
    light = _log(light.reshape(high, 2, wide, 2).mean((1, 3)))
    kind = np.where(np.isin(what, (TREE, BUILT)) & ring.shown, what, 0)
    return Glance(far, off, kind, np.where(ring.shown & ((kind > 0) | (what == GROUND)), light, np.nan))


def _passed(
    given: Given, small: Sequence[Glance], long: np.ndarray, more: np.ndarray, frame: int
) -> tuple[np.ndarray, ...]:
    """The votes of one frame on how far away trees and buildings are (`more` than the network says), by what the
    frames before and after show: on what is usual, and on each of them."""
    here, ring, others = small[frame], Ring(given.scene, frame, COARSE), parallax.driven(long, frame)
    fits = np.zeros((len(more) + 1, *here.far.shape), np.float32)
    for other in others:
        there, light = Ring(given.scene, other, COARSE), small[other].light
        for fit, much in zip(fits, (*more, 9), strict=True):  # at last as good as endlessly far away
            x, y, _ = seen(there, ring.eye + ring.rays * np.exp(here.far + np.float32(much))[..., None])
            inside = (x > 1) & (x < light.shape[1] - 1) & (y > 1) & (y < len(light) - 1)
            fit += parallax.alike(here.light, np.where(inside, _sample(light, x, y), np.nan)) / len(others)
    usual = parallax.votes(here.far, fits, here.kind > 0, here.off)
    return *usual, parallax.of_each(here.far, fits, here.kind)


def _together(
    given: Given, small: Sequence[Glance], own: Sequence[np.ndarray], feet: Sequence[np.ndarray], frame: int
) -> np.ndarray:
    """The votes on how far away trees and buildings are in one frame, and with them those of the frames around it
    on the same places in the world, so that nothing jumps from one frame to the next."""
    here, ring = small[frame], Ring(given.scene, frame, COARSE)
    stands = here.kind > 0
    rays, far, kind = ring.rays[stands], here.far[stands], here.kind[stands]
    out, much = parallax.standing(here.far, here.kind, own[frame], feet[frame]), 1.0
    for k in (-4, -3, -2, -1, 1, 2, 3, 4):
        if not 0 <= (f := frame + k) < len(small):
            continue
        there, other = small[f], Ring(given.scene, f, COARSE)
        votes = parallax.standing(there.far, there.kind, own[f], feet[f])
        much += (weight := 1 - abs(k) / 5)
        for all_, more in zip(out, parallax.MORE, strict=False):
            x, y, along = seen(other, ring.eye + rays * np.exp(far + np.float32(more))[:, None])
            some = (x > 0) & (y > 0) & (x < there.far.shape[1]) & (y < there.far.shape[0]) & (along > 1)
            i, j = (np.where(some, v, 0).astype(int) for v in (y, x))
            step = (np.log(np.maximum(along, 1)) - there.far[i, j] - parallax.MORE[0]) / np.diff(parallax.MORE[:2])
            low = np.floor(step).astype(int)
            some &= (there.kind[i, j] == kind) & (low >= 0) & (low < len(votes) - 1)
            low, i, j, part = low[some], i[some], j[some], (step - low)[some]
            told = np.zeros(len(far), np.float32)
            told[some] = weight * (votes[low, i, j] * (1 - part) + votes[low + 1, i, j] * part)
            all_[stands] += told
    return out / much


def _as_most(given: Given, placed: np.ndarray, kinds: Sequence[np.ndarray], frame: int) -> np.ndarray:
    """What to add to the distances of trees and buildings in one frame, so that they are where most of the frames
    around have them. A frame alone may put a wall elsewhere, and in the film it would jump there and back."""
    (far, more), ring = placed[frame].astype(np.float32), Ring(given.scene, frame, COARSE)
    stands = np.isfinite(far)
    place = ring.eye + ring.rays[stands] * np.exp((far + more)[stands])[:, None]
    told, much = [np.zeros(len(place), np.float32)], [np.ones(len(place), np.float32)]
    for k in AGREE:
        if not 0 <= (f := frame + k) < len(placed):
            continue
        x, y, along = seen(Ring(given.scene, f, COARSE), place)
        inside = (x > 0) & (y > 0) & (x < far.shape[1]) & (y < far.shape[0]) & (along > 1)
        i, j = (np.where(inside, v, 0).astype(int) for v in (y, x))
        same = inside & (kinds[f][i, j] == kinds[frame][stands])
        there = placed[f][:, i, j].astype(np.float32).sum(0) - np.log(np.maximum(along, 1))
        told.append(np.where(same, there, np.inf).astype(np.float32))
        much.append(np.where(same, np.float32(1 - abs(k) / (AGREE[-1] + 1)), 0))
    told, much = np.stack(told), np.stack(much)
    order, votes, change = told.argsort(0), np.zeros_like(far), np.zeros_like(far)
    votes[stands] = much.sum(0)
    share = np.take_along_axis(much, order, 0).cumsum(0) / votes[stands]
    change[stands] = np.take_along_axis(np.take_along_axis(told, order, 0), (share < 0.5).sum(0)[None], 0)[0]
    return more + _even_out(change, votes, kinds[frame], np.nan_to_num(far))


def _even_out(change: np.ndarray, votes: np.ndarray, kind: np.ndarray, far: np.ndarray) -> np.ndarray:
    """The change of every cell averaged with those around it that belong to the same thing. The thin branch of a
    tree close by, of which only some cells are found again in other frames, would be torn without it."""
    for axis in (1, 0, 1, 0):
        total, much = change * votes, votes.copy()
        for k in (k for k in range(-4, 5) if k):
            step = np.abs(np.roll(far, k, axis) - far)
            same = (np.roll(kind, k, axis) == kind) & (step < abs(k) * parallax.EVEN)
            np.moveaxis(same, axis, 0)[slice(0, k) if k > 0 else slice(k, None)] = False  # not around the edge
            total += np.where(same, np.roll(change * votes, k, axis), 0)
            much += np.where(same, np.roll(votes, k, axis), 0)
        change = total / np.maximum(much, 1e-6)
    return change


def _unbroken(view: Glance, placed: np.ndarray) -> np.ndarray:
    """What to add to the distances of trees and buildings as they were `placed`, so that nothing opens between two
    of them where the network sees no step, though the upper one turned out to be further away: what lies between
    them no frame ever shows. The last bit of the upper one is drawn longer, or of a hedge below a wall."""
    (high, wide), size, columns = view.far.shape, LIFT * FOCAL / COARSE, np.arange(view.far.shape[1])
    kind, far = view.kind, np.where(view.kind > 0, placed.sum(0), 9)
    move = size * np.exp(-far)  # by how many cells each is drawn further down, seen from above
    up, down = (np.zeros((high, wide), np.float32) for _ in range(2))
    both = (kind[1:] > 0) & (kind[:-1] > 0)
    border = both & ((kind[1:] != kind[:-1]) | (np.abs(far[1:] - far[:-1]) > 0.05))
    hedge = border & (kind[1:] == TREE) & (kind[:-1] == BUILT)
    for y in range(high - 4, 1, -1):
        touches = 2 - np.abs(view.far[y - 2] - view.far[y + 3]) / STEP
        touches = touches.clip(0, 1) * (kind[y - 2] > 0) * (kind[y + 3] > 0)
        gap = np.maximum(move[y + 1] + up[y + 1] - move[y], 0) * touches
        up[y] = np.where(border[y], gap * ~hedge[y], np.maximum(up[y + 1] - 0.5, 0) * both[y])
        down[y + 1] = gap * hedge[y]
    for y in range(1, high):
        down[y] = np.maximum(down[y], (down[y - 1] - 0.5) * (both[y - 1] & ~border[y - 1]))
    more = up - np.minimum(down, 0.7 * move)
    total, much = np.zeros_like(more), np.full(more.shape, 1e-6, np.float32)
    for k in range(-3, 4):
        i = (columns + k).clip(0, wide - 1)
        same = (kind[:, i] == kind) & (np.abs(far[:, i] - far) < 0.1)
        total, much = total + same * more[:, i], much + same
    return np.where(kind > 0, -np.log1p(total / much / move), 0).astype(np.float32)


def _agreed(looks: Sequence[Look], frame: int) -> np.ndarray:
    """What to add to the logarithm of the distances in one frame, so that what stands is where the frames around
    it see it too."""
    here = looks[frame]
    stands = np.isin(here.what, STANDING) & here.known
    place = here.ring.eye + here.ring.rays[stands] * np.exp(here.far[stands])[:, None]
    total, much = np.zeros(len(place), np.float32), np.ones(len(place), np.float32)
    for k in AGREE:
        if not 0 <= frame + k < len(looks):
            continue
        other = looks[frame + k]
        x, y, along = seen(other.ring, place)
        inside = (x > 0) & (y > 0) & (x < other.far.shape[1]) & (y < other.far.shape[0]) & (along > 1)
        i, j = (v.clip(0, n - 1).astype(int) for v, n in ((x, other.far.shape[1]), (y, other.far.shape[0])))
        off = other.far[j, i] - np.log(np.maximum(along, 0.1))
        counts = inside & np.isin(other.what[j, i], STANDING) & (np.abs(off) < 0.25)
        counts &= (other.what[j, i] == THIN) == (here.what[stands] == THIN)
        weight = np.where(counts, np.float32(1 - abs(k) / (AGREE[-1] + 1)), 0)
        total += weight * np.nan_to_num(off, posinf=0, neginf=0)
        much += weight
    out = np.zeros(here.far.shape, np.float32)
    out[stands] = total / much
    known = stands[..., None].astype(np.float32)
    return spread(out[..., None], known)[..., 0] if stands.any() else out


def _clear(view: Look) -> np.ndarray:
    """The cells of a small picture that show the ground or what stands, and have nothing closer beside them: the
    network's distances run into those of whoever is in front."""
    from scipy import ndimage

    things = np.isin(view.what, THINGS)
    closest = ndimage.minimum_filter(np.where(things, view.far, np.inf), 2 * REACH // view.ring.part + 1)
    return view.known & ~things & ~view.airy & (view.what != SKY) & (closest > view.far + 0.1)


def _overlooked(looks: Sequence[Look]) -> list[np.ndarray]:
    """For every frame the cells that show somebody, a car or a post that it does not name itself, but the frames
    around it do. It takes them for what is behind, which others would then get as dark as they are."""
    from scipy import ndimage

    kinds = [np.where(v.known & np.isin(v.what, THINGS), v.what, UNKNOWN) for v in looks]
    fars, first = [v.far.copy() for v in looks], [k.copy() for k in kinds]
    for _ in range(2):  # once more, with what was found: a thing may be overlooked for longer than `NEAR`
        parts = [_things(v, *each) for v, *each in zip(looks, kinds, fars, strict=True)]
        for f, (kind, far) in enumerate([_claimed(looks, parts, kinds[f], fars[f], f) for f in range(len(looks))]):
            kinds[f], fars[f] = kind, far
    out = []
    for before, kind in zip(first, kinds, strict=True):
        over = kind != before
        out.append(ndimage.binary_dilation(over, iterations=2) & (before == UNKNOWN) if over.any() else over)
    return out


def _things(view: Look, kind: np.ndarray, far: np.ndarray) -> tuple[np.ndarray, ...]:
    """The cells of a frame with a thing: its kind, its number among them all and where in the world it is."""
    from scipy import ndimage

    parts, count = np.zeros(kind.shape, int), 0
    for k in THINGS:
        some, more = ndimage.label(kind == k, np.ones((3, 3)))
        parts += np.where(some > 0, some + count, 0)
        count += more
    shown = parts > 0
    return kind[shown], parts[shown], view.ring.eye + view.ring.rays[shown] * np.exp(far[shown])[:, None]


def _claimed(
    looks: Sequence[Look], parts: Sequence[tuple], kind: np.ndarray, far: np.ndarray, frame: int
) -> tuple[np.ndarray, np.ndarray]:
    """The things of a frame and how far away it is, with those that three or more of the frames around it show
    there and it does not."""
    from scipy import ndimage

    view, (high, wide) = looks[frame], far.shape
    free = view.known & (kind == UNKNOWN)
    votes, close = np.zeros((high, wide), np.uint8), np.full((high, wide), np.inf, np.float32)
    their = np.full((high, wide), UNKNOWN, kind.dtype)
    for f in (f for k in NEAR for f in (frame - k, frame + k) if 0 <= f < len(looks)):
        what, part, place = parts[f]
        x, y, along = seen(view.ring, place)
        inside = (x > 0) & (y > 0) & (x < wide) & (y < high) & (along > 1)
        i, j, what, part = y[inside].astype(int), x[inside].astype(int), what[inside], part[inside]
        along = np.log(along[inside]).astype(np.float32)
        size = np.bincount(part, minlength=1)
        itself = np.bincount(part, (kind[i, j] == what) & (np.abs(far[i, j] - along) < 0.3), len(size))
        new = ((size >= 12) & (itself < 0.2 * size))[part] & free[i, j] & (along < far[i, j] - STEP)
        claims = np.zeros((high, wide), bool)
        claims[i[new], j[new]] = True
        votes += ndimage.binary_closing(claims)
        nearer = new & (along < close[i, j])
        close[i[nearer], j[nearer]], their[i[nearer], j[nearer]] = along[nearer], what[nearer]
    over = (votes >= 3) & free
    if not over.any():
        return kind, far
    at = tuple(ndimage.distance_transform_edt(~np.isfinite(close), return_indices=True)[1])
    return np.where(over, their[at], kind), np.where(over, close[at], far)


def _others(frame: int, some: Container[int]) -> list[int]:
    return [f for k in AROUND for f in (frame - k, frame + k) if f in some]


def _stands(
    looks: Mapping[int, Look] | Sequence[Look],
    clear: Mapping[int, np.ndarray],
    frames: Iterable[int],
    stand: Ring | Stand,
    shape: tuple[int, int],
    up: float = 0,
    top: float = FILMED,
) -> tuple[np.ndarray, np.ndarray]:
    """The ground and what stands on it, also behind everybody: for every cell of a small picture, as seen from
    `stand`, how far away the closest of it is on which several of these frames agree, or not a number, and its
    group."""
    from scipy import ndimage

    far, kinds = [], []
    for f in frames:
        view, some = looks[f], clear[f]
        place = view.ring.eye + view.ring.rays[some] * np.exp(view.far[some])[:, None]
        x, y, along = seen(stand, place, up, top)
        i, j = np.floor(y).astype(int), np.floor(x).astype(int)
        inside = np.flatnonzero((i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1]) & (along > 1))
        order = inside[np.argsort(-along[inside], kind="stable")]  # so that the closest comes last
        far.append(np.full(shape, np.nan, np.float32))
        kinds.append(np.zeros(shape, np.uint8))
        far[-1][i[order], j[order]] = np.log(along[order])
        kinds[-1][i[order], j[order]] = view.what[some][order]
    if len(far) < 3:
        return np.full(shape, np.nan, np.float32), np.zeros(shape, np.uint8)
    order = np.argsort(far, 0, kind="stable")
    far, kinds = (np.take_along_axis(np.stack(v), order, 0) for v in (far, kinds))
    agree = np.ones(far.shape, np.int32)
    for k in range(1, len(far)):
        agree[:-k] += far[k:] - far[:-k] < 0.1
    enough = agree >= np.maximum(3, np.isfinite(far).sum(0) / 3)
    first = enough.argmax(0)[None]
    middle = first + (np.take_along_axis(agree, first, 0) - 1) // 2
    out = np.where(enough.any(0), np.take_along_axis(far, middle, 0)[0], np.nan)
    usual = ndimage.median_filter(out[_nearest(np.isfinite(out))], 5)
    at = _nearest(np.abs(out - usual) < STEP, 2.5)  # a frame from further away leaves some cells out
    return out[at], np.take_along_axis(kinds, middle, 0)[0][at]


def _going_on(
    told: np.ndarray, kinds: np.ndarray, own: np.ndarray, what: np.ndarray, known: np.ndarray
) -> np.ndarray:
    """What other frames tell of the ground and of what stands, each brought so much closer or further away that
    it goes on from what this frame shows (`own`, where it is `known`): fog looks deeper in one than in the
    next."""
    out = told.copy()
    for lies in (True, False):
        mine = (kinds == GROUND) == lies
        off = np.where(known & mine & ((what == GROUND) == lies), told - own, np.nan)
        both = np.abs(off) < 0.5  # or it is something else
        if both.any():
            off = spread(np.where(both, off, 0)[..., None], both[..., None].astype(np.float32))[..., 0]
            out[mine] -= off[mine]
    return out


def _lying(some: np.ndarray, between: np.ndarray, gap: int) -> np.ndarray:
    """The parts of `some` that are wider than high, also with a little of `between` in them, and no trunks."""
    from scipy import ndimage

    def long(v: np.ndarray, along: tuple[tuple[int, ...], tuple[int, ...]]) -> np.ndarray:
        pieces, _ = ndimage.label(v, np.outer(*along))
        return np.bincount(pieces.ravel())[pieces]

    row, across, down = np.ones((1, gap)), ((0, 1, 0), (1, 1, 1)), ((1, 1, 1), (0, 1, 0))
    wide = long(ndimage.binary_closing(np.pad(some, gap), row)[gap:-gap, gap:-gap] & (some | between), across)
    trunk = some & (wide < gap)
    trunk &= long(trunk, down) > np.maximum(wide, gap // 3)
    for above, here, more in zip(trunk, trunk[1:], some[1:], strict=False):
        here |= above & more  # it goes on through a hedge
    return some & (wide >= long(some, down)) & ~trunk


def _between(some: np.ndarray) -> np.ndarray:
    """Along every row also what lies between two known cells, evenly from one to the other."""
    known, at = np.isfinite(some), np.arange(some.shape[1])
    left = np.maximum.accumulate(np.where(known, at, 0), 1)
    right = np.minimum.accumulate(np.where(known, at, at[-1])[:, ::-1], 1)[:, ::-1]
    a, b = (np.take_along_axis(some, k, 1) for k in (left, right))
    return a + (b - a) * (at - left) / np.maximum(right - left, 1)


def _woods(view: Look, clear: np.ndarray, far: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    """Where trees are a wood in the distance and no trunk that others look past: wider than high, and for the
    others too it is a wood, which stands (`far`) where the ground below it ends."""
    from scipy import ndimage

    tree, things = view.what == TREE, np.isin(view.what, THINGS)
    wide, reach = 3 * REACH // (2 * view.ring.part), REACH // (4 * view.ring.part)
    wood = _lying(tree, things, wide)
    # How far away the ground is in the last row that shows it below them, and in the next, as far away a row is
    # many metres deep. Beside somebody closer this frame knows it no better than it knows the wood.
    high, down = len(tree), np.maximum(-view.ring.slope[: len(tree)], 1e-3)
    row = np.minimum.accumulate(np.where(tree, high, np.arange(high)[:, None])[::-1], 0)[::-1]
    at = row.clip(1, high - 1), np.arange(tree.shape[1])
    foot = np.where(np.isfinite(far), far, np.where(clear, view.far, np.nan))[at]
    foot[~tree | (row == high) | (view.what[at] != GROUND)] = np.nan
    further = foot + np.log((down[at[0]] / down[at[0] - 1]).clip(1, 3))
    behind = tree & things[at]
    foot, further = (np.where(behind, _between(v), v) for v in (foot, further))
    if not (stands := np.isfinite(foot)).any():
        return stands
    at = _nearest(stands, wide)
    foot, further = foot[at], further[at]
    if not (told := wood & np.isfinite(far) & np.isfinite(foot)).any():
        return told
    near, last, away = (LIFT * FOCAL / np.exp(v) for v in (foot, further, far))  # as pixels of a lift
    fits = told & (foot > np.log(25)) & (away < near + 5) & (away > last - 5)
    every, those = (ndimage.uniform_filter(1.0 * v, 2 * reach + 1) for v in (told, fits))
    wood &= (those > 0.9 * every)[_nearest(told, wide)]  # it goes on where they tell nothing
    if not (wood := _lying(wood, things, wide)).any():
        return wood
    pieces, many = ndimage.label(wood | things, np.ones((3, 3)))  # it goes on behind somebody
    every, those = (np.bincount(pieces[v & told & wood], minlength=many + 1) for v in (tree, kinds == TREE))
    wood &= (those > 0.5 * every)[pieces]
    return tree & ndimage.binary_dilation(wood, np.ones((3, 1)), iterations=reach)  # and its ragged edges


def _beside(looks: Mapping[int, Look] | Sequence[Look], clear: Mapping[int, np.ndarray], frame: int) -> np.ndarray:
    """How far away the ground is, or what is built, or a wood beside things that are closer, how much that counts,
    and whether it is a wood. In one frame all of a wood may be too close: then it counts everywhere."""
    from scipy import ndimage

    view = looks[frame]
    far, kinds = _stands(looks, clear, _others(frame, clear), view.ring, view.far.shape)
    known, wood = np.isfinite(far), _woods(view, clear[frame], far, kinds)
    if wood.any():  # it goes on from one side of somebody to the other
        told = wood & known & (kinds == TREE)
        rest = wood & ~told
        far[rest] = spread(np.where(told, far, 0)[..., None], 1.0 * told[..., None])[rest, 0]
        known, kinds = known | wood, np.where(wood, TREE, kinds)
    some = known & (wood | (kinds != TREE) & np.isin(view.what, (GROUND, BUILT)))
    if not some.any():
        return np.zeros((3, *far.shape), np.float16)
    # All of a wood goes by the others, and so it need not go on from what this frame shows.
    far = np.where(wood, far, _going_on(far, kinds, view.far, view.what, clear[frame]))
    reach, share = REACH / view.ring.part, np.zeros(far.shape, np.float32)
    things = np.where(np.isin(view.what, THINGS), view.far, np.inf)
    closest = ndimage.minimum_filter(things, 2 * round(reach) + 1)
    if (zone := some & (closest < far - 0.25)).any():
        away = ndimage.distance_transform_edt(~np.isfinite(things))
        share = np.where(zone, ((reach - away) / (reach / 4)).clip(0, 1), 0)
        lies = view.what == GROUND
        for mine in (lies, ~lies & ~np.isfinite(things)):  # less towards where nobody tells, within one of the two
            if (none := mine & ~known).any():
                share[mine] *= (ndimage.distance_transform_edt(~none)[mine] / 4).clip(0, 1)
    rest = (view.what == TREE) & ~wood
    share[wood] = (ndimage.distance_transform_edt(~rest)[wood] / reach).clip(0, 1) if rest.any() else 1
    at = _nearest(some)  # up to the outlines of everything else
    share = np.where(some | ~known, share, share[at])
    return np.stack([far[at], share, wood[_nearest(view.what == TREE)]]).astype(np.float16)


def seen(ring: Ring | Stand, place: np.ndarray, up: float = 0, top: float = FILMED) -> tuple[np.ndarray, ...]:
    """Where a ring, or one `up` metres above it, sees places in the world, and how far away along the ground."""
    v = place - ring.eye
    along = np.hypot(v[..., 0], v[..., 1])
    way = (np.arctan2(v[..., 1], v[..., 0]) - ring.face + np.pi) % (2 * np.pi) - np.pi
    focal = FOCAL / ring.part
    return (SIDE - way) * focal, (top - (v[..., 2] - up) / np.maximum(along, 0.1)) * focal, along


def _each(do: Callable, items: Iterable, parts: int) -> Iterator:
    """`do` for each of the items, in so many processes that all see what this one has."""
    global _doing
    if parts < 2:
        yield from map(do, items)
        return
    _doing = do
    with multiprocessing.get_context("fork").Pool(parts) as pool:
        yield from pool.imap(_do, items)


def _do(item: object) -> object:
    return _doing(item)


def _tables(given: Given, steady: Steady, parts: int) -> tuple[np.ndarray, np.ndarray]:
    """For every frame what has to be added to the distances of trees and buildings: what is usual, for which the
    frames around it vote too, so that this changes slowly, and then for each of them."""
    frames = range(FRAMES)
    way = np.stack([given.scene.camera_pose(f)[:2, 3] for f in frames])
    long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
    small = list(_each(lambda f: _glance(given, f, steady), frames, parts))
    more = parallax.MORE[: None if steady.thick else parallax.CLEAR]
    *votes, own = zip(*_each(lambda f: _passed(given, small, long, more, f), frames, parts), strict=True)
    votes, tables = [np.stack(v) for v in votes], []
    for f in frames:
        near = (1 - np.abs(np.arange(FRAMES) - f) / 7).clip(0, 1).astype(np.float32)
        tables.append(parallax.settled(*(np.tensordot(near / near.sum(), v, 1) for v in votes)))
    slope = Ring(given.scene, 0, COARSE).slope
    feet = [parallax.feet(v.far, v.kind > 0, v.off, slope) for v in small]

    def placed(f: int) -> np.ndarray:
        far, off, kind, _ = small[f]
        if steady.thick:  # what the network takes for near may be anywhere, but is above the road that it is at
            usual = _missed(np.nan_to_num(off), np.isfinite(off))[kind > 0]
        else:
            usual = parallax.told(tables[f], far, kind > 0)
        more = parallax.placed(far, kind, _together(given, small, own, feet, f), usual)
        return np.stack([np.where(kind > 0, far, np.nan), more]).astype(np.float16)

    found = np.stack(list(_each(placed, frames, parts)))
    kinds = [v.kind for v in small]
    found[:, 1] = np.stack(list(_each(lambda f: _as_most(given, found, kinds, f), frames, parts)))
    found[:, 1] += np.stack([_unbroken(*v) for v in zip(small, found.astype(np.float32), strict=True)])
    return np.stack(tables), found


def steadied(given: Given, parts: int = 1) -> tuple[Steady, list[Look]]:
    """First every frame by itself, in small pictures, and then all together."""
    given.look_for_posts(parts)
    frames = range(FRAMES)
    offsets, missed = zip(*_each(lambda f: _offsets(given, f), frames, parts), strict=True)
    steady = Steady(scales(np.stack(offsets)), float(np.nanmedian(missed)))
    steady.tables, steady.placed = _tables(given, steady, parts)
    looks = list(_each(lambda f: look(given, f, steady, COARSE), frames, parts))
    still = [set() for _ in frames]
    for way in _followed(looks):
        at, far = np.array([f for f, _ in way], float), np.array([looks[f].about[n][1] for f, n in way])
        parked = 2 * sum(n in looks[f].still for f, n in way) > len(way)
        for (f, n), usual in zip(way, smoothed(at, far), strict=True):
            steady.things[f][n] = float(usual)
            if parked:
                still[f].add(n)
    steady.shift = np.stack(list(_each(lambda f: _agreed(looks, f), frames, parts))).astype(np.float16)
    over = _overlooked(looks)
    clear = {f: _clear(looks[f]) & ~over[f] for f in frames}
    steady.beside = np.stack(list(_each(lambda f: _beside(looks, clear, f), frames, parts)))
    steady.still = still
    return steady, list(_each(lambda f: look(given, f, steady, COARSE), frames, parts))


# ---------------------------------------------------------------------------------------- one frame from above


def _rims(view: Look, up: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which pixels can be used, and for each which pixel to take instead of it. Right beside something close a
    pixel shows some of that too, unless both move alike, and the other way round the rim of what is close shows
    some of what is behind it."""
    from scipy import ndimage

    near, things = np.exp(-view.far), np.isin(view.what, THINGS)
    closest = ndimage.maximum_filter(np.where(things, near, 0), 2 * RIM + 1)
    beside, under = up * FOCAL * (closest - near) > 2, np.zeros_like(things)
    # Two things that touch stay together, but for a parked car: other frames show what is hidden of that.
    touch = beside & things & ~np.isin(view.thing, [*view.still]) & (closest < np.exp(TOUCH) * near)
    beside &= ~touch
    for k in range(1, RIM + 1):
        under[k:] |= things[:-k]
    if things.any():  # around a vehicle wider, as its outline leaves out some of its roof
        reach = np.zeros(max(int(view.thing.max()), *view.about, 0) + 1)
        for n, box in enumerate(ndimage.find_objects(view.thing), 1):
            if box and view.about.get(n, (0,))[0] == VEHICLE:
                reach[n] = min(0.035 * (box[0].stop - box[0].start), 5 * RIM)
        away, (y, x) = ndimage.distance_transform_edt(~things, return_indices=True)
        beside |= ~things & (away <= reach[view.thing[y, x]]) & (up * FOCAL * (near[y, x] - near) > 2)
        under |= y < np.arange(len(near))[:, None]
    known = view.known & ~(beside & ~(under & (view.what == GROUND)))  # below a thing it is its shadow
    furthest = ndimage.minimum_filter(near, 5)
    rim = touch | (things & (up * FOCAL * (near - furthest) > 2))
    y, x = _nearest(~rim & things, 4)
    rim &= np.abs(view.far[y, x] - view.far) < 0.1
    rows, columns = np.indices(near.shape, np.float32)
    rows[rim], columns[rim] = y[rim], x[rim]
    return known, rows, columns


def raised(view: Look, up: float = LIFT, top: float = ABOVE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every pixel of the picture from above where in the frame it is seen (row and column, or not a number)
    and the logarithm of its distance. What is closer hides what is behind, but the sky hides nothing, nor does
    what shines through a tree."""
    ring, far, thing = view.ring, view.far, view.thing
    known, rows, columns = _rims(view, up)
    order = np.where(view.airy, 18 + far, np.where(view.what == SKY, 9 + far, far))  # what may hide what
    row = (top - (ring.slope[:, None] - up / np.exp(far))) * FOCAL - 0.5
    where = np.full((2, HIGH, WIDE), np.nan, np.float32)
    close, front = (np.full((HIGH, WIDE), np.inf, np.float32) for _ in range(2))
    step = np.diff(far, axis=0)
    same = thing[1:] == thing[:-1]
    joined = (same & (thing[1:] > 0)) | (same & (np.abs(step) < 0.25)) | (np.abs(step) < 0.02)
    joined &= (thing[1:] > 0) | (row[1:] - row[:-1] < 4 * ring.part)  # else something is hidden between them
    joined |= (thing[:-1] > 0) & (thing[1:] == 0) & (view.what[1:] == GROUND) & (np.abs(step) < 0.35)
    joined |= (thing[:-1] > 0) & ~np.isin(thing[:-1], [*view.still]) & (thing[1:] > 0) & (np.abs(step) < TOUCH)
    joined &= view.known[1:] & view.known[:-1] & (row[1:] > row[:-1])
    used = known[1:] & known[:-1]  # the rest is not shown, but it hides what is behind it all the same
    for i in range(len(far) - 1):
        first = np.ceil(row[i]).astype(int)
        for k in range(60):
            r = first + k
            open_ = joined[i] & (r < row[i + 1])
            if not open_.any():
                break
            c = np.flatnonzero(open_ & (r >= 0) & (r < HIGH))
            t = (r[c] - row[i, c]) / (row[i + 1, c] - row[i, c])
            f = order[i, c] * (1 - t) + order[i + 1, c] * t
            nearer = f < front[r[c], c]
            c, t, f = c[nearer], t[nearer], f[nearer]
            at = r[c], c
            front[at], close[at] = f, far[i, c] * (1 - t) + far[i + 1, c] * t
            where[0][at] = np.where(used[i, c], rows[i, c] * (1 - t) + rows[i + 1, c] * t, np.nan)
            where[1][at] = columns[i, c] * (1 - t) + columns[i + 1, c] * t
    lost = np.isnan(where[0])
    where[1][lost], close[lost] = np.nan, np.inf
    # Where a person or a car was, it is not the sky from further up that comes to light.
    r, c = np.nonzero(~lost & (front > 9))
    here = (r + round((FILMED - top) * FOCAL)).clip(0, len(far) - 1), c
    gone = np.isin(view.what[here], THINGS)
    where[:, r[gone], c[gone]], close[r[gone], c[gone]] = np.nan, np.inf
    # A narrow gap below a thing shows its shadow, like the ground right under it.
    i, j = (np.nan_to_num(v).round().astype(int) for v in where)
    seen_, above_ = np.isfinite(where[0]), np.zeros((HIGH, WIDE), bool)
    for k in range(1, 7):
        above_[k:] |= (seen_ & (thing[i, j] > 0))[:-k]
    shade = seen_ & (view.what[i, j] == GROUND)
    for _ in range(6):
        take = ~seen_[:-1] & above_[:-1] & shade[1:]
        r, c = np.nonzero(take)
        where[:, r, c], close[r, c] = where[:, r + 1, c], close[r + 1, c]
        seen_[r, c] = shade[r, c] = True
    return where[0], where[1], close


# ------------------------------------------------------------------------------------- what other frames show


def _moves(view: Look) -> np.ndarray:
    """Where a small picture shows the cars and people that move."""
    parked = np.isin(view.thing, [*view.still]) if view.still else np.zeros(view.what.shape, bool)
    return np.isin(view.what, (PERSON, VEHICLE)) & ~parked


def _free(view: Look) -> np.ndarray:
    """How far everything in a small picture is from the cars and people that move: 0 for them and for all that
    their shadow or their lamps may reach, 1 a little further away."""
    from scipy import ndimage

    moves = _moves(view)
    if not moves.any():
        return np.ones(moves.shape, np.float32)
    away, at = ndimage.distance_transform_edt(~moves, return_indices=True)
    shade = np.where(view.what[tuple(at)] == VEHICLE, SHADE, 0.35) * FOCAL / COARSE
    shade = np.maximum(shade / np.exp(view.far[tuple(at)]), 3)
    return ((away / shade - 1) * 3).clip(0, 1).astype(np.float32)


@dataclass
class Memory:
    """What every frame shows, in small pictures: how far away it is, and how surely it is the ground or something
    that stands still, away from everything that moves and from its shadow."""

    given: Given
    looks: Sequence[Look]
    frames: Sequence[int] = ()  # those that may be used: all, unless some are given
    sure: list[np.ndarray] = field(init=False)  # for every frame: 2 x rows x columns
    small: dict[int, np.ndarray] = field(init=False)  # and the frame itself, half as wide as it was filmed
    lights: dict[int, np.ndarray] = field(init=False)  # and the lights that are mirrored in the road
    clear: dict[int, np.ndarray] = field(init=False)  # where its distances of what stands can be trusted

    def __post_init__(self) -> None:
        self.frames = self.frames or range(len(self.looks))
        over = _overlooked(self.looks)
        self.sure = [self._sure(*v) for v in zip(self.looks, over, strict=True)]
        self.small = {f: self._small(f) for f in self.frames}
        some = self.frames[:: max(1, len(self.frames) // 10)]
        dry = not mirrors((self.looks[f].ring, self.small[f]) for f in some)
        self.lights = {f: self._lights(f, dry) for f in self.frames}
        self.clear = {f: _clear(self.looks[f]) & ~over[f] for f in self.frames}

    def _small(self, frame: int) -> np.ndarray:
        picture = self.given.picture(frame)
        size = picture.shape[1] * 2 // WIDTH
        return picture.reshape(HEIGHT // 2, size, WIDTH // 2, size, 3).mean((1, 3)).round().astype(np.uint8)

    def _lights(self, frame: int, dry: bool) -> np.ndarray:
        view = self.looks[frame]
        if dry:
            return np.zeros((*view.what.shape, 3), np.int8)
        return _lights(view, self.small[frame]).round().clip(-127, 127).astype(np.int8)

    @staticmethod
    def _sure(view: Look, over: np.ndarray) -> np.ndarray:
        from scipy import ndimage

        parked = np.isin(view.thing, [*view.still]) if view.still else np.zeros(view.what.shape, bool)
        clear = view.known & ~over & (_free(view) > 0)
        out, stands = [], np.isin(view.what, (TREE, BUILT, SKY)) | parked
        for mine, rim in (view.what == GROUND, 0), (stands, 2):  # the sky has the rim of a sign in it
            deep = ndimage.distance_transform_edt(np.pad(clear & mine, 1))[1:-1, 1:-1]
            out.append(((deep - rim) / (6 - rim)).clip(0, 1))
        closest = ndimage.minimum_filter(np.where(stands, view.far, np.inf), 3)
        out[1][closest < view.far - STEP] = 0  # some of what stands in front may be in it
        return np.stack(out).astype(np.float32)

    def shows(self, frame: int, place: np.ndarray, stands: np.ndarray) -> np.ndarray:
        """How surely a frame shows places in the world, on the ground or on something that stands."""
        view = self.looks[frame]
        x, y, along = seen(view.ring, place)
        high, wide = view.far.shape
        inside = np.flatnonzero((x > 1) & (x < wide - 1) & (y > 1) & (y < high - 1) & (along > 1))
        out, x, y, stands = np.zeros(len(place), np.float32), x[inside], y[inside], stands[inside]
        off = np.abs(_sample(view.far, x, y) - np.log(along[inside]))
        sure = np.where(stands, *(_sample(self.sure[frame][k], x, y) for k in (1, 0)))
        sure *= (np.where(stands, 0.18, 0.15) - off).clip(0, 0.06) / 0.06
        at = self.at(frame, place[inside])
        out[inside] = np.nan_to_num(sure * (np.minimum(at, (WIDTH, HEIGHT) - at).min(-1) / 12).clip(0, 1))
        return out

    def at(self, frame: int, place: np.ndarray) -> np.ndarray:
        """Where in a frame places in the world are."""
        pose = self.given.scene.camera_pose(frame)
        return self.given.scene.camera.project((place - pose[:3, 3]) @ pose[:3, :3])


def mirrors(frames: Iterable[tuple[Ring, np.ndarray]]) -> bool:
    """Whether the road is wet and mirrors the lights: then it shows coloured stripes that stand upright in the
    picture, whichever way the road runs. They cover 2 to 19 % of the road in three of the 21 videos of the page,
    where one sees them, and at most 1.2 % in the others."""
    from scipy import ndimage

    much = []
    for ring, picture in frames:
        near = ring.of(picture.astype(np.float32))[(ring.slope < -0.1) & (ring.slope > -0.3)]
        near = ndimage.gaussian_filter1d(near[:, np.abs(ring.around) < np.radians(40)], 1.5, axis=0)
        more = near - ndimage.median_filter(near, (1, 51, 1), mode="nearest")
        colour = (more.max(-1) - more.min(-1)) * (more.max(-1) > 8)
        much.append(((ndimage.grey_opening(colour, (12, 1)) - 10) / 20).clip(0, 1).mean())
    return float(np.mean(much)) > 0.017


def _lights(view: Look, picture: np.ndarray) -> np.ndarray:
    """What the lights that are mirrored in a wet road add to it in a frame: whatever is bright, narrow and long,
    and points at the camera. These go along with the car, and the road does not."""
    from scipy import ndimage

    road = ndimage.binary_erosion((view.what == GROUND) & view.known)
    colour, much = view.ring.of(picture.astype(np.float32)) * road[..., None], road.astype(np.float32)

    def beside(reach: float) -> np.ndarray:
        """By how much the road is brighter than to the left and the right of it, over some rows."""
        count = ndimage.gaussian_filter1d(much, reach, axis=0)
        mean = ndimage.gaussian_filter1d(colour, reach, axis=0) / np.maximum(count, 0.05)[..., None]
        mean = mean[_nearest(count > 0.05)]
        return mean - ndimage.median_filter(mean, (1, 51, 1), mode="nearest")

    if not road.any():
        return np.zeros_like(colour)
    sure = ((beside(5).max(-1) - 8) / 12).clip(0, 1) * (ndimage.gaussian_filter1d(much, 1, axis=0) > 0.05)
    return beside(0.7) * ndimage.maximum_filter(sure, (1, 5))[..., None]


AGO = (*range(1, 11), 12, 14, 16, 18, 21, 24, 28, 32, 37, 43, 50, 58, 67, 77, 88, 100, 113)
FURTHER = (2.5, 5.0, 8.0, 11.0, 15.0)  # metres along the road where it looks the same
SEAM = 16  # pixels over which what the frame shows goes over into what others show
SHADE = 0.9  # metres beside a car in which its shadow lies, and the light of its lamps
FADE = 0.07  # radians over which that goes on where the frame does not show the road
OFTEN = 7  # so many frames say what a place usually looks like
BLOCK = 12  # cells of a small picture on a side, over which the light of the ground is one
SLOPES = (0.0016, 0.004, 0.004, 0.004)  # by which the bounds of light and of colour may change from cell to cell
STEP = 0.15  # so much closer, in the logarithm of the distance, is something else in front
REACH = 64  # pixels beside something closer in which the network's distances run into it
AROUND = (2, 4, 6, 9, 13, 18, 24, 32)  # so many frames before and after tell what stands behind somebody


@dataclass
class Raised:
    """One frame as the camera above sees it."""

    frame: int
    stand: Stand
    up: float
    top: float
    picture: np.ndarray  # 0 to 255
    far: np.ndarray  # the logarithm of the distance
    sure: np.ndarray  # how surely a pixel comes from a frame of the video
    own: np.ndarray  # whether it is this one
    front: np.ndarray  # whether it is a person or a car that moves, or a post
    mine: np.ndarray  # and what this frame shows there
    kind: np.ndarray  # the group that it shows there
    behind: np.ndarray  # how far away what stands is there, also behind things, in small pictures
    lies: np.ndarray  # and whether that is the ground
    plate: np.ndarray | None = None  # the picture without anything that is in front
    told: np.ndarray | None = None  # how surely any frame of the video shows it, before the rest was painted
    shade: np.ndarray | None = None  # by how much cars change the light of the road, and where they do not


@dataclass
class _Spots:
    """Pixels of the picture from above, or of a small one, and the places in the world that they show."""

    y: np.ndarray
    x: np.ndarray
    place: np.ndarray
    lies: np.ndarray

    def of(self, some: np.ndarray) -> _Spots:
        return _Spots(self.y[some], self.x[some], self.place[some], self.lies[some])


def _larger(small: np.ndarray) -> np.ndarray:
    """A small picture with every cell as wide as its pixels."""
    return small.repeat(COARSE, 0).repeat(COARSE, 1)


def _finer(small: np.ndarray, spots: _Spots, order: int = 1) -> np.ndarray:
    """A small picture at pixels of the full one."""
    return _sample(small, (spots.x + 0.5) / COARSE, (spots.y + 0.5) / COARSE, order)


def _reached(flat: np.ndarray, gap: np.ndarray, seen_: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """Which of the measured ground (`flat`, the logarithm of its distance) goes on into the gaps without a step
    from where the frame shows it as it was measured. As for `_road`, the video may have something else there."""
    from scipy import ndimage

    some, down = gap | seen_, np.log(np.maximum(-slope, 0.012))
    rise = flat[:-1] - flat[1:] - np.diff(down)[:, None]  # more than on a road without a step
    links = np.zeros((2 * len(some) - 1, 2 * some.shape[1] - 1), bool)  # every cell, and what joins it to the next
    links[::2, ::2] = some
    links[1::2, ::2] = some[1:] & some[:-1] & (np.abs(rise) < 2 * STEP)
    links[::2, 1::2] = some[:, 1:] & some[:, :-1] & (np.abs(np.diff(flat, axis=1)) < 0.2)
    part = ndimage.label(links)[0][::2, ::2]
    return some & (np.bincount(part[seen_], minlength=part.max() + 1) > 3)[part]


def _behind(
    memory: Memory, view: Look, frame: int, row: np.ndarray, column: np.ndarray, close: np.ndarray, up, top
):
    """What lies where the frame shows nothing: whatever is above in the same column goes on downwards, until it
    meets the ground. Only the sky does not, nor the crown of a tree: there it is what is seen beside. In small
    pictures: how far away that is, and whether it is the ground."""
    from scipy import ndimage

    earth, eye = memory.given.earth, view.ring.eye + np.array([0, 0, up])
    middle = np.s_[COARSE // 2 :: COARSE, COARSE // 2 :: COARSE]
    gap = ndimage.binary_opening(~np.isfinite(row), np.ones((2, 2)))  # a crack is none
    gap = gap.reshape(HIGH // COARSE, COARSE, WIDE // COARSE, COARSE).any((1, 3))
    row, column, close = row[middle], column[middle], close[middle]
    known = np.isfinite(row) & ~gap
    i = np.nan_to_num(row).round().astype(int).clip(0, len(view.ring.slope) - 1)
    j = np.nan_to_num(column).round().astype(int).clip(0, WIDE - 1)
    what, thing = view.what[i, j], view.thing[i, j]
    back = known & ((thing == 0) | np.isin(thing, [*view.still]))
    high, wide = back.shape
    down, across = np.ogrid[:high, :wide]
    last = np.maximum.accumulate(np.where(back, down, -1), 0)
    wall, over = np.where(last >= 0, close[last.clip(0), across], np.nan), what[last.clip(0), across]
    left = np.maximum.accumulate(np.where(back, across, -1), 1)
    right = np.minimum.accumulate(np.where(back, across, wide)[:, ::-1], 1)[:, ::-1]
    sides = (np.where(at == no, -np.inf, close[down, at % wide]) for at, no in ((left, -1), (right, wide)))
    one, other = sides  # what is further away is behind the rest
    beside, away = np.maximum(one, other), np.abs(np.where(one > other, left, right) - across)
    hangs = (over == SKY) | (np.isin(over, (TREE, THIN)) & (away < down - last))
    wall = np.where(hangs & (beside > wall + STEP), beside, wall)
    ground = (last >= 0) & (over == GROUND)
    wall = wall[_nearest(np.isfinite(wall))]
    wall = np.where(back, wall, ndimage.median_filter(wall, (1, 9), mode="nearest"))
    slope = top - (np.arange(high) + 0.5) * COARSE / FOCAL
    ways = rays(view.ring.face + SIDE - (np.arange(wide) + 0.5) * COARSE / FOCAL, slope)
    flat, down = np.full((high, wide), np.inf), slope < -0.012
    flat[down] = earth.meets(eye, ways[down].reshape(-1, 3)).reshape(-1, wide)
    level = eye[2] - float(earth.level(view.ring.eye[None])[0])
    plain = np.log(level / np.maximum(-slope, 0.012))[:, None]
    measured, flat = np.isfinite(flat), np.log(flat.clip(1, 400))
    if (shown := back & (what == GROUND)).any():  # elsewhere it goes on from what the frame shows around it
        measured = _reached(flat, measured & ~back, measured & shown & (np.abs(flat - close) < 0.1), slope)
        shares = shown[..., None].astype(np.float32)
        plain = plain + spread(np.where(shown, close - plain, 0)[..., None], shares)[..., 0]
    flat = np.where(measured, flat, plain).clip(0, np.log(400))
    lies = np.where(back, what == GROUND, (flat < wall + 0.03) | ground)
    far = np.where(back, close, np.where(lies, flat, wall)).astype(np.float32)
    # Better than all of this is what other frames show there.
    stand = Stand(view.ring.eye, view.ring.face, COARSE)
    told, kinds = _stands(memory.looks, memory.clear, _others(frame, memory.clear), stand, far.shape, up, top)
    there = np.isfinite(told) & ~back
    told = _going_on(told, kinds, close, what, back)
    # But a gap shows what is behind the closest thing beside it, and never that thing itself, but for the ground.
    near = ndimage.minimum_filter(np.where(known, close, np.inf), 9)
    there &= (kinds == GROUND) | (told > near + 2 * STEP) | (far < told + STEP) | np.isinf(near)
    even = (kinds == GROUND) & (np.abs(flat - told) < 0.2)  # the ground was measured
    far, lies = np.where(there, np.where(even, flat, told), far), np.where(there, kinds == GROUND, lies)
    # A cell right beside a gap goes with it if it is closer, or what is in front would run into the gap.
    beside = _nearest(~back, 1.5)
    closer = back & (far[beside] > far + STEP)
    return np.where(closer, far[beside], far), np.where(closer, lies[beside], lies)


def _deepest(
    far: np.ndarray, lies: np.ndarray, gap: np.ndarray, own: np.ndarray, flat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """How far away it is in the full picture and whether that is the ground: `own` and `flat`, and in the gaps
    from small pictures. Of the four cells around a pixel only the furthest count: a closer one shows what is in
    front of the gap."""
    (y, x), at, share = np.nonzero(gap), [], []
    for size, v in zip(far.shape, (y, x), strict=True):
        first = np.floor((v + 0.5) / COARSE - 0.5)
        last = (v + 0.5) / COARSE - 0.5 - first
        at.append([(first + k).clip(0, size - 1).astype(int) for k in range(2)])
        share.append((1 - last, last))
    away = np.stack([far[i, j] for i in at[0] for j in at[1]])
    much = np.stack([a * b for a in share[0] for b in share[1]]) * (away > away.max(0) - STEP)
    out, ground = np.where(gap, 0, own).astype(np.float32), flat & ~gap
    out[y, x] = (away * much).sum(0) / much.sum(0)
    ground[y, x] = np.stack([lies[i, j] for i in at[0] for j in at[1]])[much.argmax(0), np.arange(len(y))]
    return out, ground


def _spots(
    stand: Ring | Stand, chosen: np.ndarray, far: np.ndarray, lies: np.ndarray, up: float, top: float
) -> _Spots:
    """The chosen pixels of a picture, full or small, with `far` and `lies` of the same size."""
    y, x = np.nonzero(chosen)
    out, part = _Spots(y, x, np.empty(0), lies[y, x]), WIDE // chosen.shape[1]
    way = stand.face + SIDE - (x + 0.5) * part / FOCAL
    ray = np.stack([np.cos(way), np.sin(way), top - (y + 0.5) * part / FOCAL], 1)
    out.place = stand.eye + np.array([0, 0, up]) + ray * np.exp(far[y, x])[:, None]
    return out


def _log(colour: np.ndarray) -> np.ndarray:
    """Colours in the logarithm, where a light that is twice as strong adds the same to all of them."""
    return np.log(np.maximum(colour, 0, dtype=np.float32) + 8)


def _light(
    off: np.ndarray, sure: np.ndarray, cells: _Spots, shape: tuple, own: np.ndarray | None = None
) -> np.ndarray:
    """What to add to another frame's logarithms so that it goes on from what is known, for every cell. `off` is
    the difference where both show the same. It changes slowly, on the ground and on what stands each for itself:
    what differs in its hue, or from all that is around it, is not the same thing in both. What the frame shows
    itself, `own`, counts for half of it: matched only to what others have filled in before, the light of a wide
    gap would drift away from one to the next."""
    from scipy import ndimage

    out, (high, wide) = np.zeros_like(off), ((n + 1) // 2 for n in shape)  # twice as small is enough for this
    hue = np.abs(off - off.mean(-1, keepdims=True)).max(-1)
    for lies in (True, False):
        mine, changes = cells.lies == lies, []
        y, x, theirs = cells.y[mine], cells.x[mine], off[mine]
        at = y // 2 * wide + x // 2
        for trust in (sure,) if own is None else (sure, own):
            much = trust[mine] / (1 + (hue[mine] / 0.25) ** 2)
            some = much > 0.05
            if some.sum() < 30:
                continue
            near = np.median(theirs[some], 0)
            for width in (0.8, 0.4, 0.2):
                weight = much / (1 + (np.abs(theirs - near).max(-1) / width) ** 2)
                sums = [np.bincount(at, w, high * wide) for w in (*(theirs * weight[:, None]).T, weight)]
                small = ndimage.gaussian_filter(np.float32(sums).reshape(4, high, wide), (0, 2.5, 2.5))
                known = small[3] > 0.016
                mean = np.where(known, small[:3] / np.maximum(small[3], 1e-6), 0).transpose(1, 2, 0)
                near = _sample(spread(mean, known[..., None].astype(np.float32)), (x + 0.5) / 2, (y + 0.5) / 2)
            changes.append(near)
        if changes:
            out[mine] = np.mean(changes, 0)
    return out.clip(-1.8, 1.2)


def _around(light: np.ndarray, sure: np.ndarray, cells: _Spots, shape: tuple) -> np.ndarray:
    """The least and the most light and colour that the frame shows itself around every cell: 2 x cells x 4. They
    change by no more than `SLOPES` from one cell to the next, or their steps would be seen, also where they go on
    into what it does not show."""
    values, out = _parted(light), np.full((2, len(light), 4), np.inf, np.float32)
    out[0] = -np.inf
    for lies in (True, False):
        mine = cells.lies == lies
        some = mine & (sure > 0.5)
        if some.sum() < 30:
            continue
        known = np.zeros((*shape, 1), np.float32)
        known[cells.y[some], cells.x[some]] = 1
        for sign, bounds in zip((1, -1), out, strict=True):
            least = np.full((*shape, 4), np.inf, np.float32)
            least[cells.y[some], cells.x[some]] = sign * values[some]
            least = spread(np.where(known > 0, _sloped(least, SLOPES), 0), known)
            bounds[mine] = sign * _sloped(least, SLOPES)[cells.y[mine], cells.x[mine]]
    return out


def _sloped(high: np.ndarray, slopes: Sequence[float]) -> np.ndarray:
    """The highest layers below these that rise by no more than their slopes from one cell to the next."""
    for axis in (0, 1):
        ramp = np.arange(high.shape[axis], dtype=np.float32)[:, None] * np.float32(slopes)
        ramp = ramp[:, None] if axis == 0 else ramp
        high = np.minimum.accumulate(high - ramp, axis) + ramp
        high = np.flip(np.minimum.accumulate(np.flip(high + ramp, axis), axis), axis) - ramp
    return high


def _glow(picture: np.ndarray, clear: np.ndarray, cars: np.ndarray) -> np.ndarray:
    """How much redder everything beside a car is than anything else around, as a logarithm for every cell: the
    light of its rear lamps. `clear` is what the picture shows of what stands still, `cars` how far away cars are,
    or -inf. From higher up that light would hang in the air: the car is drawn further down than what is behind."""
    from scipy import ndimage

    blocks = picture.shape[0] // COARSE, COARSE, picture.shape[1] // COARSE, COARSE
    far, out = cars.reshape(blocks).max((1, 3)), np.zeros(blocks[::2], np.float32)
    if not np.isfinite(far).any():
        return out
    away, at = ndimage.distance_transform_edt(~np.isfinite(far), return_indices=True)
    beside = away * COARSE < SHADE * FOCAL / np.exp(far[tuple(at)])
    sums, count = (
        v.reshape(*blocks, -1).sum((1, 3), dtype=np.float32)
        for v in (picture * clear[..., None], clear[..., None])
    )
    light, known = _log(sums / np.maximum(count, 1)), count[..., 0] > COARSE**2 / 2
    red = light[..., 0] - light[..., 1:].max(-1)
    most = -_sloped(np.where(known & ~beside, -red, np.inf)[..., None].astype(np.float32), (0.004,))[..., 0]
    more = np.where(known & beside, red - np.maximum(most, 0) - 0.1, 0).clip(0)
    if not more.any():
        return out
    total, much = (ndimage.gaussian_filter(v.astype(np.float32), 1.5) for v in (more, known))
    return total / np.maximum(much, 1e-3)


def _parted(colour: np.ndarray) -> np.ndarray:
    """Logarithms of colours as their light and what is left of each without it."""
    mean = colour.mean(-1, keepdims=True)
    return np.concatenate([mean, colour - mean], -1)


def _within(theirs: np.ndarray, more: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """What to add, but so that nothing gets lighter, darker or more coloured than it was seen there or than what
    is seen around it now."""
    was = _parted(theirs)
    now = _parted(theirs + more).clip(np.minimum(was, bounds[0]), np.maximum(was, bounds[1]))
    return now[:, :1] + now[:, 1:] - theirs


def _usual(found: Sequence[tuple], count: int) -> tuple[np.ndarray, np.ndarray]:
    """The logarithms that half of the frames are above and half below at every cell, each counting as surely as it
    shows the place, and whether there are enough of them to tell from 0 to 1."""
    values, sure = np.full((len(found), count, 3), np.inf, np.float32), np.zeros((len(found), count), np.float32)
    for k, (_, some, shows, theirs, _) in enumerate(found):
        values[k, some], sure[k, some] = theirs, shows
    total, out = sure.sum(0), np.zeros((count, 3), np.float32)
    for c in range(3):
        order = values[..., c].argsort(0)
        half = np.take_along_axis(sure, order, 0).cumsum(0) < total / 2
        at = half.sum(0).clip(0, len(found) - 1)
        out[:, c] = values[order[at, np.arange(count)], np.arange(count), c]
    return np.where(total[:, None] > 0, out, 0), ((total - 1.5) / 1.5).clip(0, 1)


def _even(off: np.ndarray, sure: np.ndarray, cells: _Spots, shape: tuple) -> np.ndarray:
    """What differs, but not only from one cell to the next: a frame counts there for as much as beside it, or the
    light would have the outline of single cells."""
    from scipy import ndimage

    sums = np.zeros((*shape, 4), np.float32)
    sums[cells.y, cells.x] = np.concatenate([off * sure[:, None], sure[:, None]], 1)
    sums = ndimage.gaussian_filter(sums, (4, 4, 0), truncate=2)[cells.y, cells.x]
    return sums[:, :3] / np.maximum(sums[:, 3:], 1e-6)


def _gathered(
    memory: Memory, frame: int, cells: _Spots, pixels: _Spots, shape: tuple, known: tuple, metres: float = 0
):
    """The colours that other frames show at the places of some pixels, the closest in time in front, and how
    surely they do. Each is made lighter or darker to go on from what is `known` already: for every cell the
    logarithms and how surely, first of the frame itself. What passes, like a shadow, does not count where most
    frames show the place without it. With `metres` the road is looked at so far on instead."""
    given, (light, sure) = memory.given, (v.copy() for v in known)
    order = [f for k in AGO for f in (frame - k, frame + k) if f in memory.frames]
    spot, exact = cells.place, pixels.place
    if metres:
        spot, exact = given.further(spot, metres), given.further(exact, metres)

    def seen_by(f: int, picture: np.ndarray, spots: _Spots, place: np.ndarray) -> np.ndarray:
        at, size = memory.at(f, place), picture.shape[1] / WIDTH
        colour = _sample(picture, at[:, 0] * size, at[:, 1] * size).astype(np.float32)
        x, y, _ = seen(memory.looks[f].ring, place)
        mirrored = _sample(memory.lights[f].astype(np.float32), x, y) * spots.lies[:, None]
        return np.nan_to_num(colour - mirrored)

    # First in small: every frame with its light changed, until every place was seen a few times.
    bounds = _around(*known, cells, shape)
    found, times, wanted = [], np.zeros(len(cells.y), np.float32), 1 if metres else OFTEN
    for f in ([frame] if metres else []) + order:
        if (times < wanted).mean() < 0.01 or len(found) == 5 * OFTEN:
            break
        shows = memory.shows(f, spot, ~cells.lies) * (cells.lies | (not metres))
        some = np.flatnonzero(shows > 0)
        if not len(some) or (shows * (times < wanted)).max() < 0.02:
            continue
        theirs = _log(seen_by(f, memory.small[f], cells.of(some), spot[some]))
        off, own = light[some] - theirs, known[1][some] * shows[some]
        more = _light(off, sure[some] * shows[some], cells.of(some), shape, own)
        more = _within(theirs, more, bounds[:, some])
        now = shows[some, None] * (1 - sure[some, None])
        light[some] += now * (theirs + more - light[some]) / np.maximum(sure[some, None] + now, 1e-6)
        sure[some] += now[:, 0]
        times += shows
        found.append((f, some, shows[some], theirs + more, more))
    if not found:
        return np.zeros((len(pixels.y), 3), np.float32), np.zeros(len(pixels.y), np.float32), (light, sure)
    usual, enough = _usual(found, len(cells.y)) if not metres else (light, np.zeros(len(cells.y), np.float32))

    # Then the frames themselves, in the same order.
    left, much = np.ones(len(cells.y), np.float32), np.zeros(len(pixels.y), np.float32)
    total, small = np.zeros((len(pixels.y), 3), np.float32), np.zeros((*shape, 5), np.float32)
    for f, some, shows, theirs, more in found:
        off = np.abs(_even(theirs - usual[some], shows, cells.of(some), shape)).max(-1)
        take = left[some] * shows * (1 - enough[some] * (1 - 1 / (1 + (off / 0.2) ** 4)))
        if take.max() < 0.02:
            continue
        left[some] -= take
        small[:] = 0
        small[cells.y[some], cells.x[some]] = np.concatenate([more, take[:, None], np.ones((len(some), 1))], 1)
        weight = _finer(small[..., 3], pixels)
        few = pixels.of(fine := np.flatnonzero(weight > 0.004))
        more = _finer(small[..., :3], few) / np.maximum(_finer(small[..., 4], few), 1e-3)[:, None]
        colour = np.exp(_log(seen_by(f, given.picture(f), few, exact[fine])) + more) - 8
        total[fine] += weight[fine, None] * colour
        much[fine] += weight[fine]
    # What all frames show with something in front keeps the little it got.
    often = np.zeros(shape, np.float32)
    often[cells.y, cells.x] = np.minimum(1, times)
    colour = total / np.maximum(much, 1e-6)[:, None]
    return colour, np.where(much > 0.05, _finer(often, pixels), much).clip(0, 1), (light, sure)


def _goes_on(light: np.ndarray, sure: np.ndarray, cells: _Spots, shape: tuple) -> np.ndarray:
    """The light that the ground would have if it went on smoothly from where it is known, for every cell. Lines
    and whatever else is small do not count."""
    high, wide = (-(-n // BLOCK) for n in shape)
    at, some = cells.y // BLOCK * wide + cells.x // BLOCK, np.flatnonzero(cells.lies & (sure > 0.5))
    some = some[np.argsort(at[some], kind="stable")]
    middle, known = np.zeros((high * wide, 3), np.float32), np.zeros((high * wide, 1), np.float32)
    for mine in np.split(some, np.flatnonzero(np.diff(at[some])) + 1):
        if len(mine) > BLOCK**2 / 5:
            middle[at[mine[0]]], known[at[mine[0]]] = np.median(light[mine], 0), 1
    whole = spread(middle.reshape(high, wide, 3), known.reshape(high, wide, 1))
    return _sample(whole, (cells.x + 0.5) / BLOCK, (cells.y + 0.5) / BLOCK).astype(np.float32)


def _further(memory: Memory, frame: int, cells: _Spots, pixels: _Spots, shape: tuple, known: tuple):
    """The road that no frame ever shows, as it is further along the way of the car, but in the light that is here.
    What most of several places show counts, so that a line goes on, and a crossing is not seen twice."""
    light, sure = known
    light = np.where(sure[:, None] > 0.5, light, _goes_on(light, sure, cells, shape))
    all_, known = [], (light, np.maximum(sure, 0.3))
    for metres in FURTHER:
        colour, much, (light, sure) = _gathered(memory, frame, cells, pixels, shape, known, metres)
        small = np.full(shape, np.nan)
        small[cells.y, cells.x] = np.where(sure > 0.5, light.mean(1), np.nan)
        all_.append((colour, much, small))
    light = np.stack([v for *_, v in all_])
    some, middle = np.isfinite(light).any(0), np.zeros(shape)
    middle[some] = np.nanmedian(light[:, some], 0)
    total, most, best = np.zeros((len(pixels.y), 3), np.float32), *np.zeros((2, len(pixels.y)), np.float32)
    for (colour, much, _), one in zip(all_, light, strict=True):
        close = np.exp(-((np.nan_to_num(one - middle, nan=9) / 0.1) ** 2)).astype(np.float32)
        weight = much * (_finer(close, pixels) + 1e-3)
        total += weight[:, None] * colour
        most += weight
        best = np.maximum(best, much)
    return total / np.maximum(most, 1e-9)[:, None], best


def _under(cars: np.ndarray, far: np.ndarray) -> np.ndarray:
    """How dark it is in a small picture from above on the ground under the cars and right beside them, from 0 to
    1. `cars` holds the logarithm of the distance of a car, where one is, and `far` that of the ground: over its
    roof that is far behind it, but below it, where a car is cut off, it is the ground under it."""
    from scipy import ndimage

    if not np.isfinite(cars).any():
        return np.zeros(cars.shape, np.float32)
    away, at = ndimage.distance_transform_edt(~np.isfinite(cars), return_indices=True)
    their = cars[tuple(at)]  # the shadow is as wide in the picture as it is deep, seen at a slant
    wide = 0.4 * SHADE * FOCAL / COARSE / np.exp(their)
    below = at[0] < np.arange(len(cars))[:, None]
    below[:-1] |= below[1:]  # up to its very edge
    close = below | (far < their + STEP)
    return np.where(close, np.exp(-((away / np.maximum(wide, 2)) ** 2)), 0).astype(np.float32)


def _lit(colour: np.ndarray, by: np.ndarray, spots: _Spots) -> np.ndarray:
    """The road at some places in another light, `by` so much in the logarithm, in a small picture."""
    return np.exp(_log(colour) + _finer(by, spots) * spots.lies[:, None]) - 8


def _shaded(
    colour: np.ndarray, mine: np.ndarray, much: np.ndarray, under: np.ndarray, pixels: _Spots, shape: tuple
) -> np.ndarray:
    """By how much the light of the road differs in this frame around what moves from the road as others show it
    (`colour`): in the shadow of a car, or red from its lamps. A small picture, for `_lit`. `much` tells of every
    pixel how surely the frame shows the road there itself (`mine`), beside a gap and close to what moves. By as
    much as it differs there, the road in the gap does too, less and less further on. Where a car goes down to the
    end of what the frame shows, nothing tells of the road below it, but that it is dark there (`under`)."""
    from scipy import ndimage

    some = np.flatnonzero(much > 0.05)
    off = (_log(mine[some]) - _log(colour[some])).clip(-1.8, 0.8)
    at = pixels.y[some] // COARSE * shape[1] + pixels.x[some] // COARSE
    sums = [np.bincount(at, w, shape[0] * shape[1]) for w in (*(off * much[some, None]).T, much[some])]
    small = ndimage.gaussian_filter(np.float32(sums).reshape(4, *shape), (0, 1.5, 1.5))
    known, by = small[3] > 0.5, np.zeros((*shape, 3), np.float32)
    share = np.zeros((*shape, 1), np.float32)
    if known.any():
        mean = (small[:3] / np.maximum(small[3], 0.5)).transpose(1, 2, 0)
        away, at = ndimage.distance_transform_edt(~known, return_indices=True)
        # A white line that ends there is no light. What counts is what most of the road says around.
        rows, around = known.any(1), 2 * int(0.062 * FOCAL / COARSE) + 1
        mean[rows] = ndimage.median_filter(mean[tuple(at[:, rows])], (1, around, 1))
        mean[~known] = 0
        share = np.exp(-((away * COARSE / FOCAL / FADE) ** 2)).astype(np.float32)[..., None]
        by = spread(mean, known[..., None].astype(np.float32)) * share
    dark = np.quantile(off.mean(1), 0.1).clip(-1, -0.3) if len(some) > 200 else -0.6
    return by + (1 - share) * under[..., None] * np.float32(dark)


def _mirrored(memory: Memory, frame: int, gap: np.ndarray) -> np.ndarray:
    """The lights in a wet road below what a frame shows of it, in a small picture: they go straight on towards the
    camera, and fade."""
    from scipy import ndimage

    view, lights = memory.looks[frame], memory.lights[frame].astype(np.float32)
    road = (view.what == GROUND) & view.known
    last = len(road) - 1 - road[::-1].argmax(0)  # the lowest row of the road that the frame shows
    near = np.abs(np.arange(len(road))[:, None] - (last - 5)) < 4
    line = (lights * near[..., None]).sum(0) / near.sum(0)[:, None]
    line = ndimage.gaussian_filter1d(line * road.any(0)[:, None], 0.7, axis=0)
    high, wide = gap.shape[0] // COARSE, gap.shape[1] // COARSE
    middle = gap[:, COARSE // 2 :: COARSE]
    edge = np.where(middle.all(0), 0, gap.shape[0] - middle[::-1].argmin(0)) // COARSE  # where the gap begins
    rows = np.arange(high)[:, None]
    fades = np.exp(-(rows - edge).clip(0) * COARSE / FOCAL / FADES) * (rows >= edge - 6) * middle[-1]
    return (line[None] * fades[..., None]).reshape(high, wide, 3)


class Painter:
    """Paints what no frame shows: LaMa (Suvorov et al. 2022) as an ONNX file, for squares of 512 x 512 pixels."""

    SIZE = 512
    RIM = 6  # pixels around a gap that may still show some of what was there: they are painted too
    WIDE = 9  # half the width in pixels of the gaps that are worth it: into others the light flows from around

    def __init__(self, path: Path):
        import onnxruntime

        self._run = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run

    def __call__(self, picture: np.ndarray, gap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The picture, from 0 to 255, with its wide gaps painted, and which pixels were painted."""
        from scipy import ndimage

        picture, painted = picture.copy(), np.zeros_like(gap)
        deep = ndimage.distance_transform_edt(np.pad(gap, 1))[1:-1, 1:-1] >= self.WIDE
        if not deep.any():
            return picture, painted
        # Narrow gaps are only hidden from the network: painted, each would leave its outline on what is known.
        wide = gap & (ndimage.distance_transform_edt(~deep) < 1.5 * self.WIDE)
        wide, gap = (ndimage.distance_transform_edt(~v) <= self.RIM for v in (wide, gap))
        parts, _ = ndimage.label(ndimage.binary_dilation(wide[::4, ::4], iterations=6))
        for number, box in enumerate(ndimage.find_objects(parts), 1):
            mine = (parts[box] == number).repeat(4, 0).repeat(4, 1)
            top, left = (b.start * 4 for b in box)
            here = np.s_[top : top + mine.shape[0], left : left + mine.shape[1]]
            mine = mine[: gap[here].shape[0], : gap[here].shape[1]] & wide[here]
            high, across = mine.shape
            side = int(np.clip(1.6 * max(high, across), self.SIZE, min(gap.shape)))
            steps = 1 if across < side else int(np.ceil(across / (0.6 * side)))
            for k in range(steps):  # from left to right, each going on from the one before
                y = int(np.clip(top + (high - side) / 2, 0, gap.shape[0] - side))
                x = int(np.clip(left + across * (k + 0.5) / steps - side / 2, 0, gap.shape[1] - side))
                square, whole = np.s_[y : y + side, x : x + side], np.zeros_like(gap)
                whole[here] = mine
                whole = whole[square] & gap[square]
                picture[square][whole] = self._square(picture[square], gap[square])[whole]
                gap[square] &= ~whole
                painted[square] |= whole
        return picture, painted

    def _square(self, picture: np.ndarray, gap: np.ndarray) -> np.ndarray:
        """A square of any size, painted by the network at its own size."""
        from PIL import Image

        much, side = (self.SIZE, self.SIZE), len(gap)
        hidden = np.asarray(Image.fromarray((255 * gap).astype(np.uint8)).resize(much, Image.BOX)) > 0
        # A smaller picture mixes what is hidden into what is not: it must not be darker or lighter.
        clear = (~gap[..., None]).astype(np.float32)
        shown = np.where(gap[..., None], spread(picture * clear, clear), picture).clip(0, 255).astype(np.uint8)
        shown = np.asarray(Image.fromarray(shown).resize(much, Image.LANCZOS), np.float32).transpose(2, 0, 1)
        image, mask = shown / 255 * ~hidden, hidden.astype(np.float32)
        new = self._run(None, {"image": image[None].astype(np.float32), "mask": mask[None, None]})[0][0]
        new = Image.fromarray(new.transpose(1, 2, 0).clip(0, 255).astype(np.uint8))
        return np.asarray(new.resize((side, side), Image.BICUBIC), np.float32)


def _from_plates(plates: Sequence[Raised], raised: Raised, some: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the pictures from above that were made before show at `some` places of this one, behind everything that
    moves, and in the light that is around these places now. The closer in time the more it counts."""
    from scipy import ndimage

    where, shape = (raised.up, raised.top), raised.behind.shape
    blocks = shape[0], COARSE, shape[1], COARSE
    far, flat = _deepest(raised.behind, raised.lies, some, raised.far, np.zeros(some.shape, bool))
    near = ndimage.binary_dilation(some.reshape(blocks).any((1, 3)), iterations=10)
    cells = _spots(raised.stand, near, raised.behind, raised.lies, *where)
    spots = _spots(raised.stand, some, far, flat, *where)
    clear = (raised.sure >= 0.98) & ~raised.front & ~ndimage.binary_dilation(some, iterations=2)
    clear &= np.abs(far - _larger(raised.behind)) < STEP
    sums, count = (
        v.reshape(*blocks, -1).sum((1, 3), dtype=np.float32)[cells.y, cells.x]
        for v in (raised.picture * clear[..., None], clear)
    )
    here, known = _log(sums / np.maximum(count, 1)), count[:, 0] / COARSE**2
    if raised.shade is not None:  # the plates know nothing of the shadows of cars, so these are left out and added
        known *= raised.shade[cells.y, cells.x, 3]
    bounds = _around(here, known, cells, shape)

    def seen_by(plate: Raised, spots: _Spots) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where in the plate these places are, and how surely it shows them."""
        x, y, along = seen(plate.stand, spots.place, plate.up, plate.top)
        inside = (x > 0.5) & (y > 0.5) & (x < WIDE - 0.5) & (y < HIGH - 0.5) & (along > 1)
        off = np.abs(_sample(plate.behind, x / COARSE, y / COARSE) - np.log(np.maximum(along, 1)))
        return x, y, ((0.3 - off) / 0.1).clip(0, 1).astype(np.float32) * inside

    total, much, best = np.zeros((len(spots.y), 3), np.float32), *np.zeros((2, len(spots.y)), np.float32)
    last = max(abs(p.frame - raised.frame) for p in plates) + 1
    small = np.zeros((*shape, 4), np.float32)
    for plate in plates:
        x, y, match = seen_by(plate, cells)
        theirs = _sample(plate.plate.reshape(*blocks, 3).mean((1, 3), dtype=np.float32), x / COARSE, y / COARSE)
        more = _within(_log(theirs), _light(here - _log(theirs), known * match, cells, shape), bounds)
        small[cells.y, cells.x] = np.c_[more, np.ones(len(x))]
        x, y, match = seen_by(plate, spots)
        fine = np.flatnonzero(match)
        few = spots.of(fine)
        more = _finer(small[..., :3], few) / np.maximum(_finer(small[..., 3], few), 1e-3)[:, None]
        colour = np.exp(_log(_sample(plate.plate, x[fine], y[fine])) + more) - 8
        weight = match[fine] * (1 - abs(plate.frame - raised.frame) / last)
        total[fine] += weight[:, None] * colour
        much[fine] += weight
        best[fine] = np.maximum(best[fine], match[fine])
    total /= np.maximum(much, 1e-6)[:, None]
    return (total if raised.shade is None else _lit(total, raised.shade[..., :3], spots)), best


def above(
    memory: Memory, view: Look, frame: int, whole: bool = False, up: float = LIFT, top: float = ABOVE
) -> Raised:
    """One frame from above, with what other frames show where it shows nothing itself, if `whole` also behind
    everything in front."""
    from scipy import ndimage

    picture = memory.given.picture(frame)
    row, column, close = raised(view, up, top)
    known = np.isfinite(row)
    i, j = (np.nan_to_num(v).round().astype(int) for v in (row, column))
    own, at = np.zeros((HIGH, WIDE, 3), np.float32), (column[known] + 0.5, row[known] + 0.5)
    size = picture.shape[1] / WIDTH
    x, y = (_sample(v.astype(np.float32), *at) * size for v in (view.ring.x, view.ring.y))
    own[known] = _sample(picture, x, y).astype(np.float32)
    sky = known & ((view.what == SKY) | view.airy)[i, j]
    if view.beyond is not None:  # the sky moves along with what is below it, but its light does not
        y, x = np.nonzero(sky)
        now = _sample(view.beyond, (x + 0.5) / 4, (y + 0.5 + (FILMED - top) * FOCAL) / 4)
        own[y, x] += now - _sample(view.beyond, (column[y, x] + 0.5) / 4, (row[y, x] + 0.5) / 4)
    parked = np.isin(view.thing, [*view.still]) if view.still else np.zeros(view.thing.shape, bool)
    front = known & ((view.thing > 0) & ~parked)[i, j]
    glow = _glow(own, known & ~front, np.where(front & (view.what[i, j] == VEHICLE), close, -np.inf))
    y, x = np.nonzero(known & ~front & _larger(ndimage.maximum_filter(glow, 3) > 0.01))
    own[y, x, 0] = (own[y, x, 0] + 8) * np.exp(-_sample(glow, (x + 0.5) / COARSE, (y + 0.5) / COARSE)) - 8
    behind, lies = _behind(memory, view, frame, row, column, close, up, top)
    shape = behind.shape

    # The gaps, and what the frame shows itself around them: there the colours are compared.
    gap = ~known | (front if whole else False)
    beside, at = ndimage.distance_transform_edt(~gap, return_indices=True)
    far, flat = _deepest(behind, lies, gap, close, known & (view.what[i, j] == GROUND))
    same = np.abs(far - _larger(behind)) < STEP  # what shows the same as its cell
    band = ~gap & ~front & (beside < SEAM) & (far > far[tuple(at)] - STEP)
    need = ndimage.binary_dilation(gap.reshape(shape[0], COARSE, shape[1], COARSE).any((1, 3)), iterations=10)
    cells = _spots(view.ring, need, behind, lies, up, top)
    pixels = _spots(view.ring, gap | band, far, flat, up, top)
    shine = _mirrored(memory, frame, gap)
    clear = (~gap & ~front & (beside > 2) & same).astype(np.float32)[..., None]
    sums, count = (
        v.reshape(shape[0], COARSE, shape[1], COARSE, -1).sum((1, 3))[cells.y, cells.x]
        for v in (own * clear, clear)
    )
    here = _log(sums / np.maximum(count, 1) - shine[cells.y, cells.x] * cells.lies[:, None])
    # The shadow of a car belongs to it: beside one, what the frame shows says nothing about the light of the road.
    there, small = count[:, 0] / COARSE**2, memory.looks[frame]
    free, mine = _free(small), np.flatnonzero(there)
    there[mine] *= _sample(free, *seen(small.ring, cells.place[mine])[:2])
    colour, much, (light, sure) = _gathered(memory, frame, cells, pixels, shape, (here, there))
    tells = band[pixels.y, pixels.x]
    hidden = (much < 0.95) & pixels.lies & ~tells
    if hidden.sum() > 200:  # the road that no frame ever shows
        first = pixels.y[hidden].min()
        some = np.flatnonzero(pixels.lies & (pixels.y >= first))
        few = cells.lies & (cells.y * COARSE > first - 2 * BLOCK * COARSE)
        mine, nobody = cells.of(few), np.zeros(shape, bool)
        nobody[mine.y, mine.x] = sure[few] < 0.5  # around there the one goes over into the other
        again, sure = _further(memory, frame, mine, pixels.of(some), shape, (light[few], sure[few]))
        inside = (ndimage.distance_transform_edt(~nobody) / 8).clip(0, 1).astype(np.float32)
        much[some] *= 1 - (1 - _finer(inside, pixels.of(some))) * sure
        colour[some], much[some] = _over(colour[some], much[some], again, sure)

    # At the seam the one goes over into the other.
    share = np.where(tells, (beside[pixels.y, pixels.x] / SEAM).clip(0, 1), 0)
    share = np.where(tells, np.maximum(share, 1 - much), 0)[:, None]
    shine = _finer(shine, pixels) * pixels.lies[:, None]
    mine, shade = own[pixels.y, pixels.x], None
    if not whole and (free < 1).any():  # else it is about the road without the car and its shadow
        near = 1 - _sample(free, *seen(small.ring, pixels.place)[:2])
        shows = tells & pixels.lies & (beside[pixels.y, pixels.x] > 2)
        cars = np.where(front & (view.what[i, j] == VEHICLE), close, -np.inf)
        under = _under(cars.reshape(shape[0], COARSE, shape[1], COARSE).max((1, 3)), behind)
        shade = np.ones((*shape, 4), np.float32)
        shade[..., :3] = _shaded(colour, mine - shine, np.where(shows, near * much, 0), under, pixels, shape)
        shade[cells.y, cells.x, 3] = _sample(free, *seen(small.ring, cells.place)[:2])
        colour = _lit(colour, shade[..., :3], pixels)
    out, sure = own.copy(), np.where(gap, 0, 1).astype(np.float32)
    out[pixels.y, pixels.x] = mine * share + (colour + shine) * (1 - share)
    sure[pixels.y, pixels.x] = np.where(tells, 1, much)
    far = np.where(known, close, far).astype(np.float32)
    stand = Stand(view.ring.eye, view.ring.face)
    small = [v.round().clip(0, 255).astype(np.uint8) for v in (out, np.where(front[..., None], own, 0))]
    kind = np.where(known, view.what[i, j], GROUND).astype(np.uint8)
    return Raised(
        frame, stand, up, top, small[0], far, sure, known, front, small[1], kind, behind, lies, shade=shade
    )


def finished(raised: Raised, plates: Sequence[Raised] = (), painter: Painter | None = None) -> Raised:
    """What no frame shows comes from pictures that were made before (`plates`). With a `painter` the rest is
    painted, to serve as such a plate later on."""
    from scipy import ndimage

    out, sure = raised.picture.astype(np.float32), raised.sure.copy()
    if plates and (some := (sure < 0.98) & (painter is not None or ~raised.front)).any():
        colour, much = _over(out[some], sure[some], *_from_plates(plates, raised, some))
        out[some], sure[some] = colour, much
    left, fill, share = sure < 0.98, out, np.where(sure < 0.98, sure, 1)
    if painter:
        fill, painted = painter(out, left)
        left &= ~painted
        share = np.where(painted & (sure >= 0.98), ((ndimage.distance_transform_edt(sure >= 0.98) - 2) / 4), share)
    if left.any():
        away, at = ndimage.distance_transform_edt(~left, return_indices=True)
        # What is in front of a gap does not go on in it, but for a car: from higher up more of its roof is seen.
        before = (raised.far < raised.far[tuple(at)] - STEP) & (raised.kind != VEHICLE)
        clear = ((away > 2) & ~raised.front & ~before)[..., None].astype(np.float32)
        fill = np.where(left[..., None], spread(fill * clear, clear), fill)
    share = share.clip(0, 1)[..., None]
    out = out * share + fill * (1 - share)
    plate = out.round().clip(0, 255).astype(np.uint8) if painter else None
    out = _in_front(np.where(raised.front[..., None], raised.mine, out), raised.front, ~raised.own)
    out = out.round().clip(0, 255).astype(np.uint8)
    return replace(raised, picture=out, sure=sure, plate=plate, told=raised.sure)


def _over(colour: np.ndarray, much: np.ndarray, below: np.ndarray, sure: np.ndarray) -> tuple:
    """Colours laid over others, each as far as they are sure."""
    rest = (1 - much) * sure
    return (colour * much[:, None] + below * rest[:, None]) / np.maximum(much + rest, 1e-6)[:, None], much + rest


def _in_front(picture: np.ndarray, front: np.ndarray, gap: np.ndarray) -> np.ndarray:
    """The outlines of what is in front softened as a lens would, wherever something new is behind them."""
    from scipy import ndimage

    near = ndimage.binary_dilation(gap, iterations=3)
    rim = near & (ndimage.maximum_filter(front, 3) != ndimage.minimum_filter(front, 3))
    if not rim.any():
        return picture
    rim = ndimage.binary_dilation(rim, iterations=1) & near
    y, x = np.nonzero(rim)
    share = ndimage.gaussian_filter(front.astype(np.float32), 0.8)[y, x, None]
    sides = []
    for side in (front, ~front):  # each goes on a little beyond the outline
        inner = side & ~ndimage.binary_dilation(~side)
        i, j = _nearest(inner if inner.any() else side, 5)
        sides.append(picture[i[y, x], j[y, x]])
    picture = picture.copy()
    picture[y, x] = share * sides[0] + (1 - share) * sides[1]
    return picture


# --------------------------------------------------------------------------------------------- a whole video


@dataclass
class Shown:
    """One picture of a film."""

    at: int  # the frame
    stood: np.ndarray  # the place of the camera, its right, up and ahead
    picture: np.ndarray
    small: np.ndarray  # four small pictures side by side


def strip(far: np.ndarray, kind: np.ndarray, told: np.ndarray) -> np.ndarray:
    """What a picture shows, in small, as four pictures side by side: how far away it is, 1 to 254 for 1 m to 400 m
    in even steps of the logarithm and 255 for the sky, how much of it is people, how much is vehicles, and how
    surely the video shows it at all."""

    def share(v: np.ndarray) -> np.ndarray:
        return 255 * v.reshape(HIGH // SMALL, SMALL, WIDE // SMALL, SMALL).mean((1, 3))

    code = np.where(kind == SKY, 255, (1 + 254 * far / np.log(400)).clip(1, 254))
    code = code[SMALL // 2 :: SMALL, SMALL // 2 :: SMALL]
    all_ = [code, share(kind == PERSON), share(kind == VEHICLE), share(told)]
    return np.concatenate(all_, 1).round().astype(np.uint8)


def _shown(given: Given, frame: int, stand: Stand | Ring, up: float, picture, far, kind, told) -> Shown:
    ahead = np.array([np.cos(stand.face), np.sin(stand.face), 0])
    place = stand.eye - given.scene.camera_pose(0)[:3, 3] + [0, 0, up]
    stood = np.concatenate([place, [ahead[1], -ahead[0], 0], [0, 0, 1], ahead])
    return Shown(frame, stood, picture, strip(far, kind, told))


def lifted(
    given: Given, painter: Painter | None, parts: int = 1, frames: Sequence[int] = range(FRAMES)
) -> Iterator[dict[str, Shown]]:
    """The frames of a video one after the other: `inside` from where it was filmed, and `behind` from above."""
    steady, looks = steadied(given, parts)
    memory = Memory(given, looks)
    several = [f for f in frames if (f - frames[0]) % EVERY == 0] if painter else []
    plates: list[Raised] = []
    for one in _each(lambda f: above(memory, look(given, f, steady), f, True), several, parts):
        plates.append(finished(one, plates[-2:], painter))

    def draw(f: int) -> dict[str, Shown]:
        view = look(given, f, steady)
        near = sorted(plates, key=lambda p: abs(p.frame - f))[:2]  # a plate shows no shadow around cars, so its
        done = finished(above(memory, view, f), near)  # own frame is drawn as the others are, or it would flicker
        told = np.where(done.own, 1, 0.2 + 0.4 * done.told)  # by this frame, or by another
        here = [v[:HIGH] for v in (view.colour.round().clip(0, 255).astype(np.uint8), view.far, view.what)]
        return {
            "inside": _shown(given, f, view.ring, 0, *here, np.ones((HIGH, WIDE))),
            "behind": _shown(given, f, done.stand, done.up, done.picture, done.far, done.kind, told),
        }

    yield from _each(draw, frames, parts)


def write(
    given: Given, painter: Painter | None, out: Path, parts: int = 1, frames: Sequence[int] = range(FRAMES)
) -> None:
    """The pictures of both films, and what `rebuild/film.py` has to know about them."""
    from PIL import Image

    views = {}
    for name, top in {"inside": FILMED, "behind": ABOVE}.items():
        edges = [round(float(v), 5) for v in (SIDE, top, top - HIGH / FOCAL)]
        views[name] = {"round": edges, "small": SMALL, "pictures": []}
        for folder in (out / name, out / "views" / name / "small"):
            folder.mkdir(parents=True, exist_ok=True)
    for pictures in lifted(given, painter, parts, frames):
        for name, one in pictures.items():
            Image.fromarray(one.picture).save(out / name / f"{one.at:03}.jpg", quality=95, subsampling=0)
            Image.fromarray(one.small).save(out / "views" / name / "small" / f"{one.at:03}.png")
            views[name]["pictures"].append({"at": one.at, "stood": one.stood.round(5).tolist()})
    for name in views:
        (out / "views" / name / "views.json").write_text(json.dumps(views[name]))
