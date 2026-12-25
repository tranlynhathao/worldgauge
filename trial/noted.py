"""Keeps what the colours of one frame were matched from, so that the matching can be tried again elsewhere."""
import threading

import numpy as np
from PIL import Image

from worldgauge import lift

here, matched = threading.local(), lift._matched


def _noted(colour, much, own, tells, pixels, shape):
    if hasattr(here, "calls"):
        here.calls.append((colour, much, own, tells, pixels))
    return matched(colour, much, own, tells, pixels, shape)


lift._matched = _noted


def above(memory, view, frame, out):
    """`lift.above`, with what it was made from in OUT/FRAME-*.png."""
    here.calls = []
    one = lift.above(memory, view, frame, True)
    for k, (colour, much, own, tells, pixels) in enumerate(here.calls):
        shown = np.zeros((lift.HIGH, lift.WIDE, 3), np.uint8)
        shown[pixels.y, pixels.x] = colour.round().clip(0, 255)
        Image.fromarray(shown).save(out / f"{frame:03}-colour{k}.png")
        shown[:] = 0
        shown[pixels.y, pixels.x] = np.stack([much * 255, 255 * tells, 127 + 128 * pixels.lies], 1).round().clip(0, 255)
        Image.fromarray(shown).save(out / f"{frame:03}-much{k}.png")
        if not k:
            shown[:] = 0
            shown[pixels.y, pixels.x] = own.round().clip(0, 255)
            Image.fromarray(shown).save(out / f"{frame:03}-own.png")
    Image.fromarray(one.picture).save(out / f"{frame:03}-given.png")
    return one
