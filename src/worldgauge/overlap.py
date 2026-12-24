"""What a segmentation of a frame says of an object: a second model of another kind than the detector.

`filled` is what the judge asks it, how much of a place shows somebody. `score` is another way to check an object
by itself, with the rule that NVIDIA's Cosmos Evaluator publishes for its objects check: people count by how much
of the patches that touch their box lies in it, vehicles by how much of their box is filled. The model is not
NVIDIA's, whose terms are its own, but OneFormer trained on Cityscapes (MIT), so the scores are not those of their
tool.
"""

from __future__ import annotations

import numpy as np

from worldgauge.scene import HEIGHT, WIDTH

MODEL = "shi-labs/oneformer_cityscapes_swin_large"
REVISION = "8ed649db2cc1756b8bc36f0cad00b0812e333027"
THERE = 0.3  # below this, says the evaluator's documentation, the object may be missing

# Cityscapes' classes by their number.
_PERSON, _RIDER, _CAR, _TRUCK, _BUS, _TRAIN, _MOTORCYCLE, _BICYCLE = range(11, 19)
PEOPLE = (_PERSON, _RIDER)
_ALIVE = frozenset({"Person", "Rider", "person", "bicycle", "motorcycle"})  # as labels and detectors call them


def filled(classes: np.ndarray, kind: str) -> float:
    """The share of these pixels that show people and what they ride, or vehicles."""
    wanted = (_PERSON, _RIDER, _MOTORCYCLE, _BICYCLE) if kind in _ALIVE else (_CAR, _TRUCK, _BUS, _TRAIN)
    return float(np.isin(classes, wanted).mean()) if classes.size else 0.0


def score(classes: np.ndarray, box: np.ndarray, kind: str) -> float:
    """From 0 to 1, for the class of each pixel and the pixels of the object's box that nothing hides."""
    from scipy import ndimage

    if kind not in ("Person", "Rider"):
        return float(np.isin(classes, (_CAR, _TRUCK, _BUS))[box].mean()) if box.any() else 0.0
    wanted = (_PERSON,) if kind == "Person" else (_RIDER, _MOTORCYCLE, _BICYCLE)
    patches, _ = ndimage.label(np.isin(classes, wanted), structure=np.ones((3, 3)))
    touching = np.unique(patches[box])
    union = np.isin(patches, touching[touching > 0])
    return float((union & box).sum() / union.sum()) if union.any() else 0.0


class Segmenter:
    """The class of every pixel of a frame. The model is shown it `high` pixels high, or as large as it expects."""

    def __init__(self, high: int | None = None) -> None:
        import torch
        from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

        self._torch = torch
        self._prepare = OneFormerProcessor.from_pretrained(MODEL, revision=REVISION)
        if high:
            self._prepare.image_processor.size = {"shortest_edge": high, "longest_edge": 2 * high}
        self._model = OneFormerForUniversalSegmentation.from_pretrained(MODEL, revision=REVISION).eval()

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        inputs = self._prepare(images=frame, task_inputs=["semantic"], return_tensors="pt")
        with self._torch.inference_mode():
            output = self._model(**inputs)
        size = [(HEIGHT, WIDTH)]
        return self._prepare.post_process_semantic_segmentation(output, target_sizes=size)[0].numpy()
