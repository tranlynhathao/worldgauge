"""What the real car's LiDAR measured: whether an object stood in plain view that day, and how high the ground is.

The labels know only which labelled objects hide each other. Trees, walls and hedges hide people too, and have no
label. The LiDAR's beams tell: of those that went towards an object, some stopped before it.
"""

from __future__ import annotations

import io
import itertools
import tarfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

import numpy as np

from worldgauge import cosmos
from worldgauge.archive import RemoteFile
from worldgauge.scene import FRAMES, Object, Scene

EVERY = 3  # there is a sweep at every third label
NEAR, FAR = 2.6, 80.0  # metres from the sensor: closer points lie on the car itself
CELL = 0.25  # metres between two heights of the ground
_CAR = np.array([[-4.6, 2.9], [-1.35, 1.35]])  # the car that measured, ahead of its camera and to its right


@dataclass(frozen=True, slots=True)
class Sweep:
    label: int  # the frame of the clip
    origin: np.ndarray  # where the sensor was, in the world
    points: np.ndarray  # n x 3, in the world
    bright: np.ndarray


@dataclass(frozen=True, slots=True)
class Beams:
    """The beams of one sweep that went towards an object."""

    towards: int
    before: int  # of them, those that something stopped before they got there
    on: int  # and those that ended on the object

    @property
    def free(self) -> float:
        """The share of the object that nothing stood before."""
        return 1 - self.before / self.towards if self.towards else float("nan")


def nearest(label: int, last: int) -> int:
    """The label with a sweep that is closest to this one."""
    return min(round(label / EVERY) * EVERY, last // EVERY * EVERY)


def sweeps(clip: str, wanted: Iterable[int]) -> Iterator[Sweep]:
    """Some of a clip's sweeps, by the frame of their label. Only these are downloaded."""
    file, left, at = RemoteFile([f"{cosmos.ROOT}/lidar_raw/{clip}.tar"], connections=4), set(wanted), 0
    while left and at < file.size:
        header = tarfile.TarInfo.frombuf(file.read(at, 512), "utf-8", "strict")
        if header.isfile() and (label := int(header.name.split(".")[1])) in left:
            with np.load(io.BytesIO(file.read(at + 512, header.size)), allow_pickle=False) as sweep:
                points, bright, pose = sweep["xyz"], sweep["intensity"], sweep["lidar_to_world"]
            away = np.linalg.norm(points, axis=1)
            keep = (away > NEAR) & (away < FAR)
            yield Sweep(label, pose[:3, 3], points[keep] @ pose[:3, :3].T + pose[:3, 3], bright[keep])
            left.discard(label)
        at += 512 + -(-header.size // 512) * 512
    if left:
        raise ValueError(f"{clip} has no LiDAR at frame {min(left)}")


def along(scene: Scene, every: int = 6) -> list[Sweep]:
    """The sweeps of a stretch, one for every so many frames."""
    start = FRAMES * scene.chunk
    first = -(-start // EVERY) * EVERY
    return list(sweeps(scene.clip, range(first, start + FRAMES, every)))


def still(sweep: Sweep, scene: Scene) -> np.ndarray:
    """The points of a sweep that lie on nothing that moves: x, y, z, how bright, and how far away."""
    frame, points = sweep.label - FRAMES * scene.chunk, sweep.points
    keep = np.ones(len(points), bool)
    for thing in scene.objects(frame):
        near = np.flatnonzero(np.abs(points - thing.pose[:3, 3]).max(1) < thing.size.max())
        local = (points[near] - thing.pose[:3, 3]) @ thing.pose[:3, :3]
        keep[near[(np.abs(local) < thing.size / 2 + 0.25).all(1)]] = False
    camera = scene.camera_pose(frame)
    ahead, right = ((points[:, :2] - camera[:2, 3]) @ camera[:2, k] for k in (2, 0))
    keep &= ~((ahead > _CAR[0, 0]) & (ahead < _CAR[0, 1]) & (np.abs(right) < _CAR[1, 1]))
    away = np.linalg.norm(points - sweep.origin, axis=1)
    return np.c_[points, sweep.bright, away][keep]


@dataclass(frozen=True, slots=True)
class Ground:
    """How high the ground is around the way of the car."""

    low: np.ndarray  # the corner with the smallest x and y
    height: np.ndarray  # in cells of `CELL`, along x and then along y
    away: np.ndarray  # metres from each cell to the closest where the ground was measured

    @classmethod
    def under(cls, points: np.ndarray, way: np.ndarray) -> Ground:
        """The lowest points of each cell, as far as one gets from the way of the car without a step, so not on
        hedges, cars and roofs. Where nothing is left the ground goes on from all sides."""
        from scipy import ndimage

        from worldgauge.street import spread

        low = np.floor(points[:, :2].min(0))
        shape = tuple(np.floor((points[:, :2].max(0) - low) / CELL).astype(int) + 1)
        index = np.ravel_multi_index(((points[:, :2] - low) / CELL).astype(int).T, shape)
        order = np.lexsort((points[:, 2], index))
        first = np.flatnonzero(np.r_[True, np.diff(index[order]) > 0])
        count = np.diff(np.r_[first, len(order)])
        lowest = np.full(shape, np.nan)
        lowest.flat[index[order][first]] = points[order[first + count // 10], 2]  # some lie deeper by mistake
        nearest = ndimage.distance_transform_edt(np.isnan(lowest), return_distances=False, return_indices=True)
        whole = lowest[tuple(nearest)]
        even = ndimage.median_filter(whole, 3)
        parts, count = ndimage.label(ndimage.maximum_filter(even, 3) - ndimage.minimum_filter(even, 3) < 0.25)
        at = np.unique(((way[:, :2] - low) / CELL).astype(int).clip(0, np.array(shape) - 1), axis=0)
        driven = np.zeros(shape, bool)
        driven[tuple(at.T)] = True
        driven = parts[ndimage.binary_dilation(driven, iterations=round(1 / CELL))]
        road = np.bincount(driven[driven > 0], minlength=count + 1).argmax()
        flat = ~np.isnan(lowest) & (parts == road) & (np.abs(whole - even) < 0.12)
        height = spread(np.where(flat, whole, 0)[..., None], 1.0 * flat[..., None])[..., 0]
        away = CELL * ndimage.distance_transform_edt(~flat)
        return cls(low, ndimage.gaussian_filter(height, 0.8, mode="nearest"), away.astype(np.float32))

    def closed(self, wide: float = 3) -> Ground:
        """The same, but a gap that is no wider than this counts as measured if the ground goes on behind it. The
        beams do not reach the road under a car that is parked."""
        from scipy import ndimage

        reach = wide / 2 / CELL
        edge = int(reach) + 2
        grown = ndimage.distance_transform_edt(np.pad(self.away <= wide / 2, edge))[edge:-edge, edge:-edge]
        away = CELL * ndimage.distance_transform_edt((self.away > 0) & (grown <= reach))
        return replace(self, away=away.astype(np.float32))

    def _of(self, values: np.ndarray, place: np.ndarray) -> np.ndarray:
        from scipy import ndimage

        return ndimage.map_coordinates(values, ((place[:, :2] - self.low) / CELL - 0.5).T, order=1, mode="nearest")

    def level(self, place: np.ndarray) -> np.ndarray:
        return self._of(self.height, place)

    def meets(self, eye: np.ndarray, rays: np.ndarray) -> np.ndarray:
        """How far each ray goes until it meets the ground, or infinity if that is not where it was measured."""
        long, left = np.full(len(rays), np.inf), np.arange(len(rays))
        steps = np.geomspace(1, FAR, 48)
        before = eye[2] - self.level(eye[None] + rays * steps[0]) + rays[:, 2] * steps[0]
        for last, step in itertools.pairwise(steps):
            place = eye + rays[left] * step
            above = place[:, 2] - self.level(place)
            under = above <= 0
            share = before[under] / np.maximum(before[under] - above[under], 1e-9)
            long[left[under]] = last + share.clip(0, 1) * (step - last)
            left, before = left[~under], above[~under]
        found = np.flatnonzero(np.isfinite(long))
        for _ in range(3):  # and then closer, in steps of Newton's method
            place = eye + rays[found] * long[found, None]
            more = (place[:, 2] - self.level(place)) / np.maximum(-rays[found, 2], 0.02)
            long[found] += more.clip(-0.1 * long[found], 0.1 * long[found])
        long[found[self._of(self.away, eye + rays[found] * long[found, None]) > 0.8]] = np.inf
        return long


def beams(sweep: Sweep, thing: Object, *, slack: float = 0.15) -> Beams:
    """Follows every beam to the object's box. The lowest part of the box is left out, as the road is there."""
    turn, half = thing.pose[:3, :3], thing.size / 2
    start = (sweep.origin - thing.pose[:3, 3]) @ turn
    along = (sweep.points - thing.pose[:3, 3]) @ turn - start  # one length of it ends at the point
    low, high = -half + np.array([0, 0, 2 * slack]), half
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (low - start) / along, (high - start) / along
    enter, leave = np.fmin(a, b).max(1), np.fmax(a, b).min(1)
    towards = (enter < leave) & (leave > 0)
    slack = slack / np.linalg.norm(along[towards], axis=1)
    before = enter[towards] > 1 + slack
    on = ~before & (leave[towards] > 1 - slack)
    return Beams(int(towards.sum()), int(before.sum()), int(on.sum()))
