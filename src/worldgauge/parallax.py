"""How far away trees and buildings are, told by how the car drives past them.

The network that says how far away everything is sees a few frames at a time, and the road ahead corrects it
(`lift.scales`). Beside the road it is still off: it takes walls and trees for too close, at night and in fog by a
third and more, and when the camera goes up they would sink into the ground. The drive knows better. From a few
metres further on, what is close is seen somewhere else, and what is far away nearly where it was. So every small
part of a frame is moved to a number of distances around that of the network, and each of them is as good as the
frames before and after look alike there.

One such part alone is often mistaken. All of them vote in a table, by where they are in the picture and by how far
away the network takes them to be, and with them the ground, as the LiDAR measured where that is. What the table
says at its place is then added to every distance.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

MORE = np.arange(-4, 19) * 0.1  # what is tried to be added to the logarithm of a distance: much in fog
DRIVEN = (1.2, 2.5, 4.0)  # metres along the road between two frames that are compared
TABLE = (30, 10, 17)  # into how many parts the distances, the rows and the columns of a picture are divided
FIRST, STEP = np.log(2), 0.15  # the logarithm of the first distance, and from one to the next
WIDE = 9  # pixels: the parts of a small picture that are compared


def driven(long: np.ndarray, frame: int) -> list[int]:
    """The frames that are as far away along the road as in `DRIVEN`, before and after. `long` is how far the car
    has come by every frame."""
    out = set()
    for metres in (*DRIVEN, *(-m for m in DRIVEN)):
        other = int(np.abs(long - long[frame] - metres).argmin())
        if abs(long[other] - long[frame] - metres) < 0.3 * abs(metres) and abs(other - frame) <= 36:
            out.add(other)
    return sorted(out)


def alike(here: np.ndarray, there: np.ndarray) -> np.ndarray:
    """How much two pictures look alike around every pixel, whatever their light and their contrast: up to 1, and 0
    where too little can be compared, as either is not a number."""
    from scipy import ndimage

    def mean(v: np.ndarray) -> np.ndarray:
        return ndimage.uniform_filter(v, WIDE, mode="nearest")

    both = np.isfinite(here) & np.isfinite(there)
    a, b = (np.where(both, v, 0).astype(np.float32) for v in (here, there))
    many = mean(both.astype(np.float32)) + 1e-6
    level = [mean(v) / many for v in (a, b)]
    aa, bb, ab = (mean(u * v) / many for u, v in ((a, a), (b, b), (a, b)))
    spread = np.maximum(aa - level[0] ** 2, 3e-4) * np.maximum(bb - level[1] ** 2, 3e-4)
    return np.where(many > 0.6, (ab - level[0] * level[1]) / np.sqrt(spread), 0).astype(np.float32)


def votes(far: np.ndarray, fits: np.ndarray, stands: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How good each of `MORE` is in every part of the table, summed up over the pixels of one picture, and how
    much these count. `far` is what the network says, `fits` how much the other frames look alike for each of
    `MORE`, and in the end endlessly far away. The pixels in `stands` go by that, and the ground by how much
    further away it was measured (`off`, or not a number)."""
    best, endless = fits[:-1].max(0), fits[-1]
    # It tells nothing if all distances fit, or if it could as well be endlessly far away.
    sure = ((best - 0.45) * 5).clip(0, 1) * ((best - fits[:-1].min(0) - 0.25) * 5).clip(0, 1)
    sure *= ((best - endless - 0.05) * 10).clip(0, 1)
    stands, lies = stands & (sure > 0), np.isfinite(off) & (far > np.log(6))
    part = [np.round(v).astype(int).clip(0, n - 1) for v, n in zip(_place(far), TABLE, strict=True)]
    part = np.ravel_multi_index(np.broadcast_arrays(*part), TABLE)
    size, sure, off, ground = int(np.prod(TABLE)), sure[stands], off[lies], np.full(lies.sum(), 0.15)

    def summed(tells: np.ndarray, lying: np.ndarray) -> np.ndarray:
        return sum(np.bincount(part[v], w, size) for v, w in ((stands, tells), (lies, lying))).reshape(TABLE)

    lying = (ground * np.exp(-(((off - more) / 0.1) ** 2)) for more in MORE)
    good = [summed(sure * fit[stands], tells) for fit, tells in zip(fits[:-1], lying, strict=True)]
    return np.stack(good).astype(np.float32), summed(sure, ground).astype(np.float32)


def settled(good: np.ndarray, many: np.ndarray) -> np.ndarray:
    """What to add to the logarithm of a distance, for every part of the table. Where nobody votes it is as in the
    parts around, and nothing if all of these are far."""
    from scipy import ndimage

    less = np.minimum(many, 60) / np.maximum(many, 1e-6)  # a wall counts no more than a few trees
    good = ndimage.gaussian_filter(good * less, (0.5, 1, 0.8, 0.8), mode="nearest")
    many = ndimage.gaussian_filter(many * less, (1, 0.8, 0.8), mode="nearest")
    good = good / np.maximum(many, 1e-6)
    top = good.argmax(0).clip(1, len(good) - 2)
    before, best, after = (np.take_along_axis(good, (top + k)[None], 0)[0] for k in (-1, 0, 1))
    between = (before - after) / (2 * np.minimum(before - 2 * best + after, -1e-9))
    more = MORE[0] + (top + between.clip(-0.5, 0.5)) * (MORE[1] - MORE[0])
    sure, out = many * (best - good.min(0)).clip(0, 1), np.zeros(TABLE)
    for wide in (12, 6, 3, 1.5, 0.7):
        reach = wide, 0.7 * wide, 0.7 * wide
        count, sums = (ndimage.gaussian_filter(v, reach, mode="nearest") for v in (sure, sure * more))
        share = count / (count + 0.5)
        out = out * (1 - share) + sums / np.maximum(count, 1e-9) * share
    before = STEP * np.arange(TABLE[0])[:, None, None]
    return (np.maximum.accumulate(before + out, 0) - before).astype(np.float32)  # what is closer stays closer


def told(table: np.ndarray, far: np.ndarray, some: np.ndarray) -> np.ndarray:
    """What the table says has to be added to some of the distances in a picture."""
    from scipy import ndimage

    place = [np.broadcast_to(v, far.shape)[some] for v in _place(far)]
    return ndimage.map_coordinates(table, place, order=1, mode="nearest")


def _place(far: np.ndarray) -> Sequence[np.ndarray]:
    """Where every pixel is in the table, whatever the size of the picture."""
    y, x = np.indices(far.shape, np.float32, sparse=True)
    row, column = ((v + 0.5) * n / size - 0.5 for v, n, size in zip((y, x), TABLE[1:], far.shape, strict=True))
    return (far - np.float32(FIRST)) / np.float32(STEP), row, column
