"""Finds road users in a frame, with D-FINE."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# COCO's classes that road users fall into. Others are ignored.
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 6: "train", 7: "truck"}
_SIDE = 640  # what the model takes, square


@dataclass(frozen=True, slots=True)
class Detection:
    kind: str
    score: float
    box: np.ndarray  # left, top, right, bottom in pixels
    shown: float | None = None  # the share of it in which another model sees the same, see `overlap`


def frames(video: Path, wanted: Iterable[int]) -> Iterator[tuple[int, np.ndarray]]:
    """The wanted frames of a video as RGB, in order."""
    import av

    left = set(wanted)
    with av.open(str(video)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in left:
                yield i, frame.to_ndarray(format="rgb24")
                left.discard(i)
            if not left:
                return
    if left:
        raise ValueError(f"{video} has no frame {min(left)}")


def _overlap(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Shared area over the smaller of the two areas."""
    across = np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0])
    down = np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1])
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
    return across.clip(0) * down.clip(0) / np.minimum(area(box), area(others))


def closer(
    outlines: Iterable[np.ndarray], width: int, height: int, small: float = 100
) -> list[tuple[int, int, int]]:
    """Squares around the outlines that are lower than this many pixels, in which they are two to four times as
    large to the model: left, top and side. Each holds as many outlines as it can."""
    left = np.array(sorted((o for o in outlines if o[3] - o[1] < small), key=lambda o: o[3] - o[1]))
    squares = []
    while len(left):
        x0, y0, x1, y1 = left[0]
        side = int(np.clip(6 * (y1 - y0), 176, 352))
        edge = side / 10  # what is cut by the edge of a square does not count
        y = int(np.clip((y0 + y1 - side) / 2, 0, height - side))
        starts = np.clip(left[:, 0] - edge, x1 + edge - side, x0 - edge)
        starts = np.r_[(x0 + x1 - side) / 2, starts].clip(0, width - side).astype(int)
        low = np.where(starts > 0, starts + edge, 0)[:, None]
        high = np.where(starts < width - side, starts + side - edge, width)[:, None]
        inside = (low <= left[:, 0]) & (left[:, 2] <= high) & (y <= left[:, 1]) & (left[:, 3] <= y + side)
        best = int(inside.sum(1).argmax())
        squares.append((int(starts[best]), y, side))
        left = left[1:][~inside[best, 1:]]
    return squares


class Detector:
    """Looks at a whole frame and at squares of it in full detail, as far cars are only a few pixels tall."""

    def __init__(self, model: Path, *, threads: int = 0, providers: tuple[str, ...] = ("CPUExecutionProvider",)):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = onnxruntime.InferenceSession(str(model), options, providers=list(providers))

    def _run(self, views: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        batch = np.stack([v.transpose(2, 0, 1) for v in views]).astype(np.float32) / 255
        logits, boxes = self._session.run(["logits", "pred_boxes"], {"pixel_values": batch})
        return list(zip(1 / (1 + np.exp(-logits)), boxes, strict=True))

    def __call__(
        self, frame: np.ndarray, *, least: float = 0.2, squares: Sequence[tuple[int, int, int]] = ()
    ) -> list[Detection]:
        """`squares` are more parts to look at, each from its left, its top and its side."""
        from PIL import Image

        height, width = frame.shape[:2]
        count = max(1, round((width - height) / (height * 0.41)) + 1)
        views = [(0, 0, width, height)]
        views += [(round(i * (width - height) / max(1, count - 1)), 0, height, height) for i in range(count)]
        views += [(left, top, side, side) for left, top, side in squares]
        picture = Image.fromarray(frame)
        shrunk = [
            np.asarray(picture.resize((_SIDE, _SIDE), Image.Resampling.BILINEAR, (x, y, x + across, y + down)))
            for x, y, across, down in views
        ]
        found: list[tuple[float, int, np.ndarray]] = []
        for (left, top, across, down), (scores, boxes) in zip(views, self._run(shrunk), strict=True):
            ends = np.array([left, top, left + across, top + down])
            inner = ends != (0, 0, width, height)
            space = 4 * min(1, across / _SIDE)
            for kind in CLASSES:
                for i in np.flatnonzero(scores[:, kind] >= least):
                    x, y, w, h = boxes[i]
                    box = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2]) * (across, down, across, down)
                    box += (left, top, left, top)
                    # Something cut by the edge of a square is whole in another view.
                    if not (inner & ((box - ends) * (1, 1, -1, -1) < space)).any():
                        found.append((float(scores[i, kind]), kind, box))
        found.sort(key=lambda f: -f[0])
        kept: list[Detection] = []
        for score, kind, box in found:
            same = [d.box for d in kept if (d.kind == "person") == (kind == 0)]
            if not same or _overlap(box, np.stack(same)).max() < 0.7:
                kept.append(Detection(CLASSES[kind], score, box))
        return kept
