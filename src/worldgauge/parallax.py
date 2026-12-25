"""How far away trees and buildings are, told by how the car drives past them.

The network that says how far away everything is sees a few frames at a time, and the road ahead corrects it
(`lift.scales`). Beside the road it is still off: it takes walls and trees for too close, at night and in fog by a
third and more, and when the camera goes up they would sink into the ground. The drive knows better. From a few
metres further on, what is close is seen somewhere else, and what is far away nearly where it was. So every small
part of a frame is moved to a number of distances around that of the network, and each of them is as good as the
frames before and after look alike there.

One such part alone is often mistaken. All of them vote in a table, by where they are in the picture and by how far
away the network takes them to be, and with them the ground, as the LiDAR measured where that is. The table says
what is usual for a place. Then everything that stands is taken as a whole: a wall or a trunk is as far away at its
top as at its foot, and its foot is on the ground.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

MORE = np.arange(-4, 31) * 0.1  # what is tried to be added to the logarithm of a distance: all in thick fog,
CLEAR = 23  # and so many of them elsewhere
DRIVEN = (1.2, 2.5, 4.0)  # metres along the road between two frames that are compared
TABLE = (30, 10, 17)  # into how many parts the distances, the rows and the columns of a picture are divided
FIRST, STEP = np.log(2), 0.15  # the logarithm of the first distance, and from one to the next
WIDE = 9  # pixels: the parts of a small picture that are compared
EVEN = 0.03  # a larger step in the logarithm of the distance, from one pixel to the next, parts two things
ACROSS = 24  # pixels: over so many columns a wall gets the same added at the same distance
USUAL, FEET = 1, 4  # how much the table counts there in all, and the ground for every pixel that stands on it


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


class Pieces:
    """What stands in a small picture, taken apart wherever its kind changes or the distance has a step. In one
    piece the pixels at one distance and in the same columns belong together, whatever their rows. `kind` is 0
    where nothing stands."""

    def __init__(self, far: np.ndarray, kind: np.ndarray) -> None:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        at, pairs, stands = np.arange(far.size).reshape(far.shape), [], kind > 0
        for one, other in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
            same = stands[one] & (kind[one] == kind[other]) & (np.abs(far[one] - far[other]) < EVEN)
            pairs.append((at[one][same], at[other][same]))
        pairs = tuple(np.concatenate(v) for v in zip(*pairs, strict=True))
        both = coo_matrix((np.ones(len(pairs[0]), bool), pairs), (far.size, far.size))
        piece = connected_components(both, directed=False)[1].reshape(far.shape)[stands].astype(np.int64)
        # Every pixel belongs to the two closest distances and to the two closest columns, by how close they are.
        places, self.share = [], []
        for place in ((far[stands] - FIRST) / STEP + 8, (np.nonzero(stands)[1] + 0.5) / ACROSS):
            first = np.floor(place).astype(np.int64)
            places.append((first, first + 1))
            self.share.append((first + 1 - place, place - first))
        self.share = [a * b for a in self.share[0] for b in self.share[1]]
        names = np.concatenate([(piece * 64 + a) * 64 + b for a in places[0] for b in places[1]])
        names, at = np.unique(names, return_inverse=True)
        self.at, self.many = at.reshape(4, -1), len(names)

    def sums(self, each: np.ndarray) -> np.ndarray:
        """What all pixels that belong together have in all."""
        return sum(np.bincount(at, each * share, self.many) for at, share in zip(self.at, self.share, strict=True))

    def back(self, sums: np.ndarray) -> np.ndarray:
        """And what each of them gets of it."""
        return sum(sums[at] * share for at, share in zip(self.at, self.share, strict=True))


def trusted(fits: np.ndarray) -> np.ndarray:
    """How much a pixel tells. It is nothing if all distances fit, or if it could as well be endlessly far away."""
    best, endless = fits[:-1].max(0), fits[-1]
    sure = ((best - 0.45) * 5).clip(0, 1) * ((best - fits[:-1].min(0) - 0.25) * 5).clip(0, 1)
    return sure * ((best - endless - 0.05) * 10).clip(0, 1)


def votes(far: np.ndarray, fits: np.ndarray, stands: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How good each of `MORE` is in every part of the table, summed up over the pixels of one picture, and how
    much these count. `far` is what the network says, `fits` how much the other frames look alike for each of
    `MORE`, and in the end endlessly far away. The pixels in `stands` go by that, and the ground by how much
    further away it was measured (`off`, or not a number)."""
    sure = trusted(fits)
    stands, lies = stands & (sure > 0), np.isfinite(off) & (far > np.log(6))
    part = [np.round(v).astype(int).clip(0, n - 1) for v, n in zip(_place(far), TABLE, strict=True)]
    part = np.ravel_multi_index(np.broadcast_arrays(*part), TABLE)
    size, sure, off, ground = int(np.prod(TABLE)), sure[stands], off[lies], np.full(lies.sum(), 0.15)

    def summed(tells: np.ndarray, lying: np.ndarray) -> np.ndarray:
        return sum(np.bincount(part[v], w, size) for v, w in ((stands, tells), (lies, lying))).reshape(TABLE)

    lying = (ground * np.exp(-(((off - more) / 0.1) ** 2)) for more in MORE[: len(fits) - 1])
    good = [summed(sure * fit[stands], tells) for fit, tells in zip(fits[:-1], lying, strict=True)]
    return np.stack(good).astype(np.float32), summed(sure, ground).astype(np.float32)


def of_each(far: np.ndarray, fits: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """The same for all pixels of a piece that belong together, instead of a part of the table."""
    pieces, stands = Pieces(far, kind), kind > 0
    sure = trusted(fits)[stands]
    return np.float32([pieces.sums(sure * fit[stands]) for fit in fits[:-1]])


def settled(good: np.ndarray, many: np.ndarray) -> np.ndarray:
    """What to add to the logarithm of a distance, for every part of the table. Where nobody votes it is as in the
    parts around, and nothing if all of these are far."""
    from scipy import ndimage

    less = np.minimum(many, 60) / np.maximum(many, 1e-6)  # a wall counts no more than a few trees
    good = ndimage.gaussian_filter(good * less, (0.5, 1, 0.8, 0.8), mode="nearest")
    many = ndimage.gaussian_filter(many * less, (1, 0.8, 0.8), mode="nearest")
    good = good / np.maximum(many, 1e-6)
    more, best = _highest(good)
    sure, out = many * (best - good.min(0)).clip(0, 1), np.zeros(TABLE)
    for wide in (12, 6, 3, 1.5, 0.7):
        reach = wide, 0.7 * wide, 0.7 * wide
        count, sums = (ndimage.gaussian_filter(v, reach, mode="nearest") for v in (sure, sure * more))
        share = count / (count + 0.5)
        out = out * (1 - share) + sums / np.maximum(count, 1e-9) * share
    before = STEP * np.arange(TABLE[0])[:, None, None]
    return (np.maximum.accumulate(before + out, 0) - before).astype(np.float32)  # what is closer stays closer


def _highest(good: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which of `MORE`, or what between two of them, is best, and how good that one is."""
    top = good.argmax(0).clip(1, len(good) - 2)
    before, best, after = (np.take_along_axis(good, (top + k)[None], 0)[0] for k in (-1, 0, 1))
    between = (before - after) / (2 * np.minimum(before - 2 * best + after, -1e-9))
    return MORE[0] + (top + between.clip(-0.5, 0.5)) * (MORE[1] - MORE[0]), best


def feet(far: np.ndarray, stands: np.ndarray, off: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """How much further away than the network says something stands, told by the ground right below it, and how far
    off that may be, or not a number. `slope` is by how much the camera looks up in every row: far away the ground
    of a single row is long, and where in it something stands cannot be seen."""
    lies, foot = np.isfinite(off), np.zeros(far.shape, bool)
    foot[4:-4] = stands[4:-4] & stands[:-8] & ~stands[5:-3] & lies[6:-2] & lies[7:-1]
    (y, x), down = np.nonzero(foot), np.maximum(-slope, 0.004)
    row = np.gradient(down)
    # The ground goes on to the foot, which is the lower edge of its pixel.
    ground = far[y + 3, x] + off[y + 3, x] + np.log(down[y + 3] / (down + row / 2)[y])
    out = np.full((2, *far.shape), np.nan, np.float32)
    told = np.stack([ground - far[y - 2, x], np.hypot(0.1, row[y] / down[y])])  # right at it nothing is sure
    out[:, y - 2, x] = np.where(ground < np.log(80), told, np.nan)
    return out


def standing(far: np.ndarray, kind: np.ndarray, own: np.ndarray, foot: np.ndarray) -> np.ndarray:
    """The votes of each piece (`own`) and of the ground where its feet are, for every pixel of a small picture."""
    pieces, stands = Pieces(far, kind), kind > 0
    many, (told, loose) = np.maximum(pieces.sums(np.ones(stands.sum())), 1e-6), foot[:, stands]
    out = np.zeros((len(own), *far.shape), np.float32)
    for more, votes_, all_ in zip(MORE, own, out, strict=False):
        ground = np.nan_to_num(np.exp(-(((told - more) / loose) ** 2)))
        all_[stands] = pieces.back((votes_ + FEET * pieces.sums(ground)) / many)
    return out


def placed(far: np.ndarray, kind: np.ndarray, votes_: np.ndarray, usual: np.ndarray) -> np.ndarray:
    """What to add to the distances of what stands in a small picture. Each piece goes as a whole by the votes for
    its pixels, and a little by what is `usual` there."""
    pieces, stands, good = Pieces(far, kind), kind > 0, []
    many = np.maximum(pieces.sums(np.ones(len(usual))), 30)  # for a few pixels it counts less
    for more, all_ in zip(MORE, votes_, strict=False):
        as_usual = np.exp(-(((usual - more) / 0.2) ** 2))
        good.append(pieces.sums(all_[stands]) + USUAL * pieces.sums(as_usual) / many)
    out = np.zeros(far.shape, np.float32)
    out[stands] = pieces.back(_highest(np.stack(good))[0])
    return out


def taken(small: np.ndarray, table: np.ndarray, far: np.ndarray, some: np.ndarray) -> np.ndarray:
    """What has to be added to some of the distances in a picture of any size. `small` is a small one: what the
    network says, or not a number where nothing stands, and what was added there. Every pixel goes by those around
    it that are as far away as itself, so that nothing runs over an outline, and by the table if there are none."""
    own, size = far[some], small.shape[2] / far.shape[1]
    y, x = ((v + 0.5) * size - 0.5 for v in np.nonzero(some))
    i, j = (np.round(v).astype(int) for v in (y, x))
    much = np.full(len(own), 0.01, np.float32)
    total = much * told(table, far, some)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            at = tuple(v.clip(0, n - 1) for v, n in zip((i + a, j + b), small.shape[1:], strict=True))
            near = (1.5 - np.abs(y - i - a)).clip(0) * (1.5 - np.abs(x - j - b)).clip(0)
            share = np.nan_to_num(near / (1 + ((small[0][at] - own) / 0.02) ** 2) ** 2)
            total += share * small[1][at]
            much += share
    return total / much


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
