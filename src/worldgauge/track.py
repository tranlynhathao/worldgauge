"""Which detections in the frames of a video show the same road user.

From one frame to the next, somebody is where their last steps lead them, and looks about as large. The
detections that are sure are followed first and then the faint ones, which are often the same people half hidden
(ByteTrack, Zhang et al. 2022). Outlines are compared with some space around them, as somebody far away may take a
step as wide as they are (C-BIoU, Yang et al. 2023).

Where two could be meant, neither is followed any further. A track that breaks off is no harm, as the judge puts
the pieces together by the labels. One that goes over to somebody else would be.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from worldgauge.detect import Detection

GROUPS = {"person": 0, "bicycle": 1, "motorcycle": 1, "car": 2, "truck": 2, "bus": 2, "train": 2}
SPACE = 0.3  # around an outline, as a share of its size
ALIKE = 0.3  # how much of two outlines with that space must be shared for them to show the same road user,
CLEARLY = 1.4  # and how many times as much as with anybody else
SURE = 0.5  # how sure the detector is of those that are followed first
LOST = 10  # frames without a sight, after which somebody is somebody else


@dataclass(slots=True)
class _Track:
    number: int
    group: int
    frame: int
    box: np.ndarray
    step: np.ndarray  # how the outline changes from one frame to the next

    def at(self, frame: int) -> np.ndarray:
        return self.box + self.step * (frame - self.frame)

    def add(self, frame: int, box: np.ndarray) -> None:
        step = (box - self.box) / (frame - self.frame)
        self.step = 0.6 * self.step + 0.4 * step if self.step.any() else step
        self.frame, self.box = frame, box


def _shared(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The shared area over the joint one, of every outline of `a` with every one of `b`, with the space around."""

    def wider(box: np.ndarray) -> np.ndarray:
        size = box[:, 2:] - box[:, :2]
        return np.concatenate([box[:, :2] - SPACE * size, box[:, 2:] + SPACE * size], 1)

    a, b = wider(a)[:, None], wider(b)[None]
    both = (np.minimum(a, b)[..., 2:] - np.maximum(a, b)[..., :2]).clip(0).prod(-1)
    one, other = ((box[..., 2:] - box[..., :2]).clip(0).prod(-1) for box in (a, b))
    return both / np.maximum(one + other - both, 1e-9)


def _clear(shared: np.ndarray) -> np.ndarray:
    """Where a track and a detection fit each other clearly better than either fits any other."""
    rest = np.full(shared.shape, -np.inf)
    for along in (0, 1):
        if shared.shape[along] > 1:
            second, first = np.moveaxis(np.sort(shared, along), along, 0)[-2:]
            best = np.where(
                shared == np.expand_dims(first, along), np.expand_dims(second, along), np.expand_dims(first, along)
            )
            rest = np.maximum(rest, best)
    return (shared >= ALIKE) & (shared >= CLEARLY * rest)


def follow(frames: Sequence[int], found: Sequence[Sequence[Detection]]) -> list[np.ndarray]:
    """For every frame, the number of the track that each of its detections belongs to, from 0 on."""
    alive: list[_Track] = []
    count, out = 0, []
    for frame, detections in zip(frames, found, strict=True):
        numbers = np.full(len(detections), -1)
        groups = np.array([GROUPS.get(d.kind, 3) for d in detections], int)
        sure = np.array([d.score >= SURE for d in detections], bool)
        alive = [t for t in alive if frame - t.frame <= LOST]
        if alive and len(detections):
            boxes = np.stack([d.box for d in detections])
            shared = _shared(np.stack([t.at(frame) for t in alive]), boxes)
            shared[np.array([t.group for t in alive])[:, None] != groups] = 0
            free = np.ones(len(alive), bool)
            for some in (sure, ~sure):
                among = np.where(free[:, None] & some, shared, 0)
                for i, j in np.argwhere(_clear(among)):
                    numbers[j], free[i] = alive[i].number, False
                    alive[i].add(frame, boxes[j])
            # Whoever could be two of these is not followed any further.
            alive = [t for i, t in enumerate(alive) if not free[i] or (shared[i] < ALIKE).all()]
        for j in np.flatnonzero(numbers < 0):
            alive.append(_Track(count, groups[j], frame, detections[j].box, np.zeros(4)))
            numbers[j], count = count, count + 1
        out.append(numbers)
    return out
