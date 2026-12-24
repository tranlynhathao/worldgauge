"""Vehicles as closed shapes that fill their labelled boxes, painted with what the video shows of them.

A video shows a vehicle from one side, and the network that rebuilds the street errs about how far away it is. The
labels know where it stands and how large it is, so the shape comes from them and the paint from the video.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from worldgauge._core import Camera
from worldgauge.scene import HEIGHT, WIDTH

# Seen from the side: how far from the rear and how high, as shares of the box.
_SIDES = {
    "saloon": ((0.012, 0.2), (0, 0.42), (0.02, 0.6), (0.16, 0.665), (0.3, 0.95), (0.4, 1), (0.55, 0.985),
               (0.72, 0.665), (0.92, 0.575), (0.985, 0.47), (1, 0.32), (0.985, 0.2)),
    "estate": ((0.012, 0.2), (0, 0.45), (0.02, 0.62), (0.085, 0.95), (0.2, 1), (0.56, 0.985), (0.715, 0.66),
               (0.92, 0.59), (0.985, 0.47), (1, 0.32), (0.985, 0.2)),
    "pickup": ((0.005, 0.22), (0, 0.55), (0.36, 0.57), (0.39, 0.95), (0.46, 1), (0.6, 0.985), (0.73, 0.66),
               (0.93, 0.6), (0.985, 0.48), (1, 0.33), (0.985, 0.22)),
    "van": ((0, 0.14), (0, 0.97), (0.02, 1), (0.74, 1), (0.9, 0.6), (0.985, 0.5), (1, 0.32), (0.99, 0.14)),
    "box": ((0, 0.12), (0, 0.985), (0.01, 1), (0.985, 1), (1, 0.97), (1, 0.12)),
}  # fmt: skip
_BLURS = (0, 2, 6)  # of the pictures in which a point covers up to 3 pixels, up to 10, or more


@dataclass(frozen=True)
class Shape:
    """Points all over a vehicle, in the frame of its box."""

    name: str
    place: np.ndarray
    out: np.ndarray  # which way each faces
    shade: np.ndarray  # of the paint where the video shows nothing: windows and wheels are dark
    twin: np.ndarray  # the point in the same place on the other side
    step: float  # metres between them


def shape(name: str, size: Sequence[float]) -> Shape:
    """A vehicle of this kind that fills a box."""
    long, wide, high = map(float, size)
    step = max(0.045, float(np.cbrt(long * wide * high)) / 46)
    side = np.array(_SIDES[name]) * (long, high) - (long / 2, 0)
    boxy = name in ("van", "box")
    wheel, axles = min(0.37, 0.235 * high) if not boxy else min(0.5, 0.2 * high), (-0.3 * long, 0.3 * long)

    def half(x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Half the width: less at the corners, and towards the roof of a car."""
        round_off = 1 - 0.13 * ((np.abs(2 * x / long) - 0.8) / 0.2).clip(0, 1) ** 2
        leans = 1 - (0.05 if boxy else 0.62) * (z / high - 0.6).clip(0, 1) - 0.25 * (0.3 - z / high).clip(0, 1)
        return 0.49 * wide * round_off * leans

    # Around the rear, over the roof and down the front: a strip as wide as the vehicle.
    walked = np.r_[0, np.cumsum(np.linalg.norm(np.diff(side, axis=0), axis=1))]
    along = np.linspace(0, walked[-1], round(walked[-1] / step) + 1)
    x, z = (np.interp(along, walked, side[:, i]) for i in (0, 1))
    slope = np.stack([np.gradient(x), np.gradient(z)], 1)
    slope /= np.linalg.norm(slope, axis=1, keepdims=True) + 1e-9
    count = 2 * round(wide / step / 2)
    across = (np.arange(count) + 0.5) / count * 2 - 1
    rows = np.stack(np.broadcast_arrays(x[:, None], across * half(x, z)[:, None], z[:, None]), -1)
    outs = np.broadcast_to(np.stack([-slope[:, 1], 0 * x, slope[:, 0]], 1)[:, None], rows.shape)
    up = z / high
    pane = (up > 0.68) & (up < 0.95) & (np.abs(slope[:, 1]) > 0.25) & (not boxy or x > 0)
    if name == "box":
        pane = (x > 0.49 * long) & (up > 0.45) & (up < 0.8)
    shades = np.broadcast_to(
        np.where(pane, 0.18, np.where(slope[:, 0] > 0.8, 1.08, 0.92))[:, None], rows.shape[:2]
    )
    twins = np.arange(rows[..., 0].size).reshape(rows.shape[:2])[:, ::-1]

    # The two sides below that strip, with the wheels.
    upper = side[1:-1]
    x, z = np.meshgrid(
        np.arange(-long / 2 + step / 2, long / 2, step), np.arange(step / 2, high, step), indexing="ij"
    )
    hub = np.min([np.hypot(x - axle, z - wheel) for axle in axles], 0)
    here = (z < np.interp(x, upper[:, 0], upper[:, 1]) - step / 3) & ((z > side[0, 1]) | (hub < wheel))
    x, z, hub = x[here], z[here], hub[here]
    y, up = half(x, z), z / high
    lean = (half(x, z + 0.01) - half(x, z - 0.01)) / 0.02
    out = np.stack([0 * x, np.ones_like(x), -lean], 1) / np.sqrt(1 + lean[:, None] ** 2)
    panes = (up > 0.66) & (up < 0.93) & (np.abs(x + 0.02 * long) < 0.4 * long)
    if boxy:
        panes = (up > 0.55) & (up < 0.85) & (x > (0.2 if name == "van" else 0.42) * long)
    shade = np.select([hub < 0.55 * wheel, hub < 1.08 * wheel, panes], [0.5, 0.06, 0.18], 0.96)
    flip, first = np.array([1, -1, 1]), rows[..., 0].size
    place = np.concatenate([rows.reshape(-1, 3), np.c_[x, y, z], np.c_[x, -y, z]])
    twin = np.r_[twins.ravel(), first + len(x) + np.arange(len(x)), first + np.arange(len(x))]
    return Shape(name, (place - (0, 0, high / 2)).astype(np.float32),
                 np.concatenate([outs.reshape(-1, 3), out, out * flip]).astype(np.float32),
                 np.r_[shades.ravel(), shade, shade].astype(np.float32), twin, step)  # fmt: skip


def likely(size: Sequence[float]) -> list[str]:
    """What a vehicle of this size can be, the most likely first."""
    long, _, high = size
    if long > 7.2 or high > 2.9:
        return ["box"]
    if high > 2.15:
        return ["van", "box"]
    return ["saloon", "estate", "pickup"] if high < 1.58 else ["estate", "pickup", "saloon"]


@dataclass
class View:
    """What one key frame shows. `owner` has an object for every pixel of a vehicle, -1 for vehicles without one,
    and -2 for everything else."""

    camera: Camera
    picture: np.ndarray
    owner: np.ndarray
    trust: np.ndarray
    blurred: dict[int, np.ndarray] = field(default_factory=dict)

    def at(self, places: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The pixels in which places before the camera appear, and which of them are in the picture."""
        x, y = np.nan_to_num(self.camera.project(places), nan=-9, posinf=-9, neginf=-9).T
        ahead = (places[:, 2] > 0.3) & (x >= 0) & (y >= 0) & (x < WIDTH) & (y < HEIGHT)
        return x.astype(int).clip(0, WIDTH - 1), y.astype(int).clip(0, HEIGHT - 1), ahead

    def colour(self, x: np.ndarray, y: np.ndarray, covers: np.ndarray) -> np.ndarray:
        """Of pixels, evened out over as many as a point covers."""
        from scipy import ndimage

        colours = np.empty((len(x), 3), np.float32)
        level = np.digitize(covers, (3, 10))
        for i in np.unique(level):
            if i not in self.blurred:
                blur = (_BLURS[i], _BLURS[i], 0)
                self.blurred[i] = ndimage.gaussian_filter((self.picture / 255).astype(np.float32), blur)
            colours[level == i] = self.blurred[i][y[level == i], x[level == i]]
        return colours


def overlap(shape: Shape, pose: np.ndarray, view: View, i: int) -> float:
    """How well a shape covers the pixels of an object, from 0 to 1. `pose` is from its box to the camera."""
    from scipy import ndimage

    x, y, ahead = view.at(shape.place @ pose[:3, :3].T + pose[:3, 3])
    mine = view.owner == i
    if not ahead.any() or not mine.any():
        return 0.0
    ys, xs = np.nonzero(mine)
    top, left = max(min(ys.min(), y[ahead].min()) - 12, 0), max(min(xs.min(), x[ahead].min()) - 12, 0)
    part = np.s_[top : max(ys.max(), y[ahead].max()) + 13, left : max(xs.max(), x[ahead].max()) + 13]
    cover = np.zeros(mine[part].shape, bool)
    cover[y[ahead] - top, x[ahead] - left] = True
    apart = shape.step * _per_radian(view.camera) / np.linalg.norm(pose[:3, 3])
    cover = ndimage.binary_closing(np.pad(cover, 9), iterations=int(np.clip(apart, 1, 9)))[9:-9, 9:-9]
    # Nothing is known of what is behind other vehicles or the car's own bonnet.
    known = (mine[part] | (view.owner[part] < 0)) & (view.trust[part] >= 0.01)
    return float((cover & mine[part] & known).sum() / max(((cover | mine[part]) & known).sum(), 1))


def _tells(shape: Shape, pose: np.ndarray, view: View, i: int) -> float:
    """How much a view says about a shape: most if it is large there, and all of it in the picture."""
    x, y, ahead = view.at(shape.place @ pose[:3, :3].T + pose[:3, 3])
    return float(np.sqrt((view.owner == i).sum()) * (ahead & (view.trust[y, x] >= 0.01)).mean() ** 3)


def fitted(size: Sequence[float], looks: Sequence[tuple[np.ndarray, View, int]]) -> Shape:
    """The shape that covers the pixels of a vehicle best. The video may draw it smaller than its box, or beside
    it, so each side but the lower one may move. Each look is a pose from its box to the camera, a view, and its
    number there."""
    plain = shape(likely(size)[0], size)
    weights = [_tells(plain, *look) + 1e-6 for look in looks]

    def made(name: str, *less: float) -> Shape:
        low, rear, front, left, right = less
        body = shape(name, np.multiply(size, (1 - rear - front, 1 - left - right, 1 - low)))
        moved = np.multiply(size, (rear - front, right - left, -low)) / 2
        return replace(body, place=body.place + moved.astype(np.float32))

    def mark(name: str, *less: float) -> float:
        body = made(name, *less)
        well = np.average([overlap(body, *look) for look in looks], weights=weights)
        return well - 0.1 * np.abs(less).sum() - 0.03 * names.index(name)

    names = list(dict.fromkeys([*likely(size), *likely(np.multiply(size, (1, 1, 0.8)))]))
    starts = [(name, low, 0.0, 0.0, 0.0, 0.0) for name in names for low in (0.0, 0.16, 0.32)]
    marks = {start: mark(*start) for start in starts}
    best = max(marks, key=marks.get)
    for by in (0.08, -0.04, 0.04):
        for axis in (1, 2, 3, 4, 5) * 2:  # how wide it is may show only once its height is right, and the reverse
            while True:
                tried = (*best[:axis], round(best[axis] + by, 2), *best[axis + 1 :])
                if not (0 if axis == 1 else -0.12) <= tried[axis] <= 0.4 or tried in marks:
                    break
                marks[tried] = mark(*tried)
                if marks[tried] < marks[best] + 0.003:
                    break
                best = tried
    return made(*best)


def _per_radian(camera: Camera) -> float:
    a, b = camera.project(np.array([[0, 0, 1.0], [0.01, 0, 1.0]]))
    return float(np.linalg.norm(b - a) / 0.01)


@dataclass
class Paint:
    """The colours of a shape, gathered from one key frame after the other."""

    shape: Shape
    looks: list[tuple[float, float]] = field(default_factory=list)  # how much of it was in view, and was a vehicle
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = field(default_factory=list)

    def look(self, pose: np.ndarray, view: View, i: int) -> None:
        """Takes what a key frame shows of it. `pose` is from its box to the camera."""
        from scipy import ndimage

        place, out = self.shape.place @ pose[:3, :3].T + pose[:3, 3], self.shape.out @ pose[:3, :3].T
        away = np.linalg.norm(place, axis=1)
        faces = -(out * place).sum(1) / np.maximum(away, 1e-6)
        x, y, ahead = view.at(place)
        seen = np.flatnonzero(ahead & (faces > 0.12))
        if len(seen) < 12:
            return
        x, y, away, faces = x[seen], y[seen], away[seen], faces[seen]
        whose = view.owner[y, x]
        hidden = (whose >= 0) & (whose != i)
        if (~hidden).sum() < 12:
            return
        size = (faces / away**2)[~hidden]
        self.looks.append((float(size.sum()), float(np.average(whose[~hidden] == i, weights=size))))
        mine = view.owner == i
        if mine.sum() > 400:  # the rim of an outline shows some of what is behind
            mine = ndimage.binary_erosion(mine, iterations=2)
        good = mine[y, x] & (faces > 0.3)  # at a flat angle a pixel covers too much of the surface
        seen, x, y, away, faces = (v[good] for v in (seen, x, y, away, faces))
        weight = (view.trust[y, x] * faces / away) ** 3
        covers = self.shape.step * _per_radian(view.camera) / away
        self.samples.append((seen, weight, view.colour(x, y, covers), overlap(self.shape, pose, view, i)))

    @property
    def drawn(self) -> float:
        """The share of what should show it that shows a vehicle."""
        return (
            float(np.average([share for _, share in self.looks], weights=[size for size, _ in self.looks]))
            if self.looks
            else 0.0
        )

    def done(self) -> np.ndarray | None:
        """The colours of all points. What no frame shows looks like its twin on the other side, or else like
        what is next to it, in the colour of the whole."""
        from scipy.spatial import cKDTree

        # A video does not keep a vehicle quite the same, so an average of its frames is blurred. Each frame counts
        # for a quarter of the next better one: nearly all paint comes from the best frame that saw a spot. Where
        # the video lets the vehicle drive beside its label, the paint would land in the wrong place.
        total, weights = np.zeros((len(self.shape.place), 3)), np.zeros(len(self.shape.place))
        least = 0.8 * max((fit for *_, fit in self.samples), default=0)
        fitting = [sample for sample in self.samples if sample[3] >= least]
        fitting.sort(key=lambda sample: -(sample[3] ** 2) * sample[1].sum())
        for rank, (seen, weight, colour, _) in enumerate(fitting):
            total[seen] += 0.25**rank * weight[:, None] * colour
            weights[seen] += 0.25**rank * weight
        known = weights > 0
        if known.sum() < 12:
            return None
        colour = (total / np.maximum(weights, 1e-300)[:, None]).astype(np.float32)
        twin = self.shape.twin
        mirrored = ~known & known[twin]
        colour[mirrored] = colour[twin[mirrored]]
        known = known | mirrored
        painted = known & (self.shape.shade > 0.9)
        paint = np.median(colour[painted if painted.sum() > 12 else known], 0)
        if (~known).any():
            open_ones = self.shape.place[~known]
            away, near = cKDTree(self.shape.place[known]).query(open_ones, k=6)
            share = np.exp(-away.mean(1, keepdims=True) / 0.22)
            plain = paint * self.shape.shade[~known, None]
            colour[~known] = colour[known][near].mean(1) * share + plain * (1 - share)
        return colour.clip(0, 1)
