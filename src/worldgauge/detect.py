"""Finds road users in a frame, with D-FINE."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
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

    def __call__(self, frame: np.ndarray, *, least: float = 0.2) -> list[Detection]:
        from PIL import Image

        height, width = frame.shape[:2]
        squares = max(1, round((width - height) / (height * 0.41)) + 1)
        views = [(0, width)] + [
            (round(i * (width - height) / max(1, squares - 1)), height) for i in range(squares)
        ]
        picture = Image.fromarray(frame)
        shrunk = [
            np.asarray(
                picture.crop((left, 0, left + across, height)).resize((_SIDE, _SIDE), Image.Resampling.BILINEAR)
            )
            for left, across in views
        ]
        found: list[tuple[float, int, np.ndarray]] = []
        for (left, across), (scores, boxes) in zip(views, self._run(shrunk), strict=True):
            for kind in CLASSES:
                for i in np.flatnonzero(scores[:, kind] >= least):
                    x, y, w, h = boxes[i]
                    box = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2]) * (
                        across,
                        height,
                        across,
                        height,
                    )
                    box[[0, 2]] += left
                    # Something cut by the edge of a square is whole in another view.
                    cut = (left > 0 and box[0] < left + 4) or (
                        left + across < width and box[2] > left + across - 4
                    )
                    if not cut:
                        found.append((float(scores[i, kind]), kind, box))
        found.sort(key=lambda f: -f[0])
        kept: list[Detection] = []
        for score, kind, box in found:
            same = [d.box for d in kept if (d.kind == "person") == (kind == 0)]
            if not same or _overlap(box, np.stack(same)).max() < 0.7:
                kept.append(Detection(CLASSES[kind], score, box))
        return kept
