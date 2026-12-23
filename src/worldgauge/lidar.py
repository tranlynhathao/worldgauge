"""What the real car's LiDAR saw of an object: whether it stood in plain view that day.

The labels know only which labelled objects hide each other. Trees, walls and hedges hide people too, and have no
label. The LiDAR's beams tell: of those that went towards an object, some stopped before it.
"""

from __future__ import annotations

import io
import tarfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from worldgauge import cosmos
from worldgauge.archive import RemoteFile
from worldgauge.scene import Object

EVERY = 3  # there is a sweep at every third label
NEAR, FAR = 2.6, 80.0  # metres from the sensor: closer points lie on the car itself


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
