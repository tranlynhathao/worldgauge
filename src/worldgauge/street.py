"""A street in 3D out of one generated video: what stands still, and every road user on its own.

NVIDIA's Instant NuRec gives a Gaussian, a soft ellipsoid, for every pixel of 18 frames. Here they are sorted by
what they belong to, merged where several frames saw the same spot, and fitted to the whole video through the car's
lens. Lengths are in metres, axes are those of the labels, and the origin is where the camera was at first.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from itertools import islice, pairwise
from pathlib import Path

import numpy as np

from worldgauge import _core, vehicle
from worldgauge.scene import FRAMES, HEIGHT, WIDTH, Object, Scene

KEYS = np.linspace(0, FRAMES - 1, 18).round().astype(int)  # the frames that the network is given
WIDE, HIGH = 784, 448  # and their size, cut out of the middle of a picture 815 pixels wide
RAISED = 0.175  # radians by which the driver looks up: the lens sees 46 degrees up, but only 19 down
SHAPELESS = ("Person", "Rider")  # their shape changes from frame to frame

BLUR = 0.3  # square pixels that every Gaussian is widened by
GRAIN = (
    0.0026  # of the distance from which a spot was seen: what is closer together than that becomes one Gaussian
)
LEAST = 0.05  # the part a Gaussian must have in some pixel of the video to stay
DRIFT = 0.15  # by which the fit may change a colour
EDGE = 60  # metres from the car's way, where the ground ends
FITS = 0.5  # the share of its pixels that a vehicle must cover for the video to show it where its label is

# Classes of Cityscapes, and one of the network's own.
_GROUND, _THIN, _SKY, _PEOPLE, _VEHICLES = (0, 1, 9), (5, 6, 7), 10, (11, 12, 17, 18), (13, 14, 15, 16)
_MOVABLE = _PEOPLE + _VEHICLES
_BONNET = 1


@dataclass
class Cloud:
    """Gaussians. `thing` says which of the street's things each belongs to."""

    thing: np.ndarray
    place: np.ndarray
    turn: np.ndarray  # unit quaternions w, x, y, z
    size: np.ndarray  # standard deviations along the own axes
    opacity: np.ndarray
    colour: np.ndarray

    def __len__(self) -> int:
        return len(self.thing)

    def __getitem__(self, which) -> Cloud:
        return Cloud(*(getattr(self, f.name)[which] for f in fields(self)))

    @classmethod
    def join(cls, clouds: Sequence[Cloud]) -> Cloud:
        return cls(*(np.concatenate([getattr(c, f.name) for c in clouds]) for f in fields(cls)))

    def arrays(self) -> list[np.ndarray]:
        kinds = (np.uint16, *[np.float32] * 5)
        return [np.ascontiguousarray(getattr(self, f.name), k) for f, k in zip(fields(self), kinds, strict=True)]


@dataclass
class Street:
    """`things[i]` is the object a Gaussian belongs to, or "", and the key frame it is only seen at, or -1."""

    scene: Scene
    cloud: Cloud
    things: list[tuple[str, int]]
    around: np.ndarray  # n x 2n x 3, what is seen far away in every direction
    bonnet: np.ndarray  # where the car films itself, and what it throws on the road
    laid: np.ndarray | None = None  # which Gaussians are ground laid by `pave`: only their colour is learned
    fits: dict[str, np.ndarray] = field(
        default_factory=dict
    )  # how well each vehicle covers its pixels, per key frame

    @property
    def origin(self) -> np.ndarray:
        return self.scene.camera_pose(0)[:3, 3]

    def camera(self, frame: int) -> np.ndarray:
        pose = self.scene.camera_pose(frame).copy()
        pose[:3, 3] -= self.origin
        return pose

    def objects(self, frame: int) -> list[Object]:
        """The closest first."""
        eye, objects = self.camera(frame)[:3, 3], []
        for o in self.scene.objects(frame):
            pose = o.pose.copy()
            pose[:3, 3] -= self.origin
            objects.append(replace(o, pose=pose))
        return sorted(objects, key=lambda o: np.linalg.norm(o.pose[:3, 3] - eye))

    @cached_property
    def moving(self) -> set[str]:
        """Who goes somewhere, and takes their shadow along."""
        ways: dict[str, list[np.ndarray]] = {}
        for frame in KEYS:
            for o in self.scene.objects(int(frame)):
                ways.setdefault(o.id, []).append(o.pose[:3, 3])
        return {name for name, way in ways.items() if np.ptp(way, axis=0).max() > 1}

    def poses(self, frame: int, *, shown: set[int] | None = None) -> np.ndarray:
        """From every thing to the street, NaN where it is not there. `shown` are key frames, else the nearest."""
        shown = {int(np.abs(KEYS - frame).argmin())} if shown is None else shown
        now = {o.id: o.pose for o in self.scene.objects(frame)} | {"": np.eye(4)}
        poses = np.full((len(self.things), 4, 4), np.nan)
        for i, (name, key) in enumerate(self.things):
            if name in now and (key < 0 or key in shown):
                poses[i] = now[name]
                poses[i, :3, 3] -= self.origin if name else 0
        return poses

    def beside(self, frame: int) -> list[int]:
        """The vehicles that the video shows somewhere else than their labels around this frame."""
        after = int(np.searchsorted(KEYS, frame))
        near = {after} if frame in KEYS else {after - 1, after}
        return [i for i, (name, key) in enumerate(self.things)
                if key < 0 and name in self.fits and min(self.fits[name][j] for j in near) < FITS]  # fmt: skip

    def draw(self, frame: int, camera: np.ndarray | None = None, *, lens=None, far: bool = False, **options):
        """The frame as the car films it, or as another camera would: height x width x 3, from 0 to 1. With `far`
        also how far away everything is, in metres."""
        camera, lens = self.camera(frame) if camera is None else camera, lens or self.scene.camera
        poses = np.linalg.inv(camera) @ self.poses(frame, **options)
        drawn = lens.draw(*self.cloud.arrays(), poses, BLUR)
        picture = drawn[..., :3] + (1 - drawn[..., 3:4]) * self.backdrop(camera, lens)
        if not far:
            return picture
        return picture, np.where(drawn[..., 3] > 0.5, drawn[..., 4] / np.maximum(drawn[..., 3], 1e-6), np.inf)

    def backdrop(self, camera: np.ndarray, lens: _core.Camera) -> np.ndarray:
        x, y = np.meshgrid(np.arange(lens.width) + 0.5, np.arange(lens.height) + 0.5)
        rays = lens.rays(np.c_[x.ravel(), y.ravel()]) @ camera[:3, :3].T
        return sample(self.around, rays).reshape(*x.shape, 3)


# ---------------------------------------------------------------- far away


def _on_map(rays: np.ndarray, high: int) -> tuple[np.ndarray, np.ndarray]:
    """Where directions are on a map of them all: the compass across, from the zenith to the nadir down."""
    flat = np.arctan2(rays[:, 1], rays[:, 0]) / np.pi * high
    down = np.arccos((rays[:, 2] / np.linalg.norm(rays, axis=1)).clip(-1, 1)) / np.pi * high
    return flat % (2 * high), down


def sample(around: np.ndarray, rays: np.ndarray) -> np.ndarray:
    high = len(around)
    x, y = (v - 0.5 for v in _on_map(rays, high))
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = (x - left)[:, None], (y - top)[:, None]
    row = lambda y: (  # noqa: E731
        around[y.clip(0, high - 1), left % (2 * high)] * (1 - u)
        + around[y.clip(0, high - 1), (left + 1) % (2 * high)] * u
    )
    return (row(top) * (1 - v) + row(top + 1) * v).astype(np.float32)


def spread(sums: np.ndarray, weights: np.ndarray, *, wraps: bool = False) -> np.ndarray:
    """The mean where something was seen; elsewhere it flows in from around, over ever coarser pictures."""
    high, wide = weights.shape[:2]
    known = sums / np.maximum(weights, 1e-9)
    if min(high, wide) <= 2:
        return np.where(weights > 0, known, sums.sum((0, 1)) / max(weights.sum(), 1e-9))
    padded = [np.pad(a, ((0, high % 2), (0, wide % 2), (0, 0))) for a in (sums, weights)]
    half = lambda a: a.reshape(len(a) // 2, 2, a.shape[1] // 2, 2, -1).sum((1, 3))  # noqa: E731
    coarse = spread(*(half(a) for a in padded), wraps=wraps).repeat(2, 0).repeat(2, 1)[:high, :wide]
    for axis in (0, 1):  # soften the steps between the coarse pixels
        edge = np.pad(
            coarse, [(1, 1) if a == axis else (0, 0) for a in range(3)], mode="wrap" if wraps and axis else "edge"
        )
        before, here, after = (np.take(edge, np.arange(coarse.shape[axis]) + i, axis) for i in range(3))
        coarse = (before + 2 * here + after) / 4
    enough = np.minimum(weights, 1)
    return known * enough + coarse * (1 - enough)


def _directions(high: int) -> np.ndarray:
    """One and the direction, for every cell of a map of them all."""
    down, flat = (np.indices((high, 2 * high)).reshape(2, -1) + 0.5) * np.pi / high
    return np.stack(
        [np.ones(len(down)), np.sin(down) * np.cos(flat), np.sin(down) * np.sin(flat), np.cos(down)], 1
    )


def _agree(maps: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """What to add to every frame, as a sum of the columns of `basis`, so that the frames agree best where they
    overlap. `maps` are frames x cells x 4: sums of colours, and of weights."""
    maps, basis = maps[:, some := maps[..., 3].sum(0) > 1e-6], basis[some]
    weight, total = maps[..., 3], maps[..., 3].sum(0)
    off = weight[..., None] * (maps[..., :3].sum(0) / total[:, None]) - maps[..., :3]
    count, wide = len(maps), basis.shape[1]
    matrix = np.empty((count, wide, count, wide))
    for i in range(count):
        for j in range(count):
            shared = (i == j) * weight[i] - weight[i] * weight[j] / total
            matrix[i, :, j] = basis.T @ (shared[:, None] * basis)
    matrix = matrix.reshape(count * wide, -1) + 1e-3 * total.sum() / count * np.eye(count * wide)
    right = np.concatenate([basis.T @ o for o in off])
    return np.linalg.solve(matrix, right).reshape(count, wide, 3)


def surroundings(
    rays: Sequence[np.ndarray],
    colours: Sequence[np.ndarray],
    sky: Sequence[np.ndarray],
    trust: Sequence[np.ndarray],
    high: int = 1024,
) -> np.ndarray:
    """The sky, also where roofs hid it, haze at the horizon, and below it a blur of the street."""
    from scipy import ndimage

    def on_map(i: int, colour: np.ndarray, which: np.ndarray, high: int) -> np.ndarray:
        """The sums of the colours of some pixels of a frame, and of their weights."""
        x, y = _on_map(rays[i][which], high)
        cell = y.astype(int).clip(0, high - 1) * 2 * high + x.astype(int) % (2 * high)
        rows = [np.bincount(cell, trust[i][which] * v, 2 * high * high) for v in (*colour[which].T, 1.0)]
        return np.stack(rows, 1)

    # The light changes from frame to frame: slow changes across a picture are taken out before they are joined.
    small = high // 4
    slow = _agree(
        np.stack([on_map(i, colour, sky[i], small) for i, colour in enumerate(colours)]), _directions(small)
    )
    even = [c + np.c_[np.ones(len(ray)), ray] @ s for c, ray, s in zip(colours, rays, slow, strict=True)]
    totals = [
        sum(on_map(i, colour, which(sky[i]), high) for i, colour in enumerate(given)).reshape(high, -1, 4)
        for given, which in ((even, lambda s: s), (colours, lambda s: ~s))
    ]
    totals = [ndimage.gaussian_filter(t, (0.6, 0.6, 0), mode=("nearest", "wrap", "wrap")) for t in totals]
    (sky_sums, sky_seen), (sums, seen) = (np.split(t, [3], 2) for t in (totals[0], 0.004 * totals[1]))
    below = spread(sums, seen, wraps=True)
    if not sky_seen.any():
        return below.astype(np.float32)
    up = 90 - (np.arange(high) + 0.5) / high * 180
    whole = spread(sky_sums, sky_seen, wraps=True)
    haze = ndimage.gaussian_filter1d(whole[(up > 1) & (up < 8)].mean(0), high / 60, axis=0, mode="wrap")
    thick = ((up + 14) / 13).clip(0, 1)[:, None, None] ** 2
    below = below * (1 - 0.3 * thick) + 0.3 * haze * thick
    # Near the horizon the sky is only where it was seen. What a car always hid is like what is next to it.
    share = spread(sky_seen, sky_seen + seen / 0.004, wraps=True)
    share = np.maximum(((up - 4) / 6).clip(0, 1)[:, None, None], share)
    return (whole * share + below * (1 - share)).astype(np.float32)


# ---------------------------------------------------------------- near by


def _products(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Of quaternions."""
    (w, x, y, z), (s, t, u, v) = a.T, b.T
    return np.stack([
        w * s - x * t - y * u - z * v,
        w * t + x * s + y * v - z * u,
        w * u - x * v + y * s + z * t,
        w * v + x * u - y * t + z * s,
    ], 1)  # fmt: skip


def quaternion(turn: np.ndarray) -> np.ndarray:
    """Of n x 3 x 3 rotations, as w, x, y, z."""
    m = turn
    d = np.stack([m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], 1)
    options = np.stack([1 + d.sum(1), *(1 + 2 * d[:, i] - d.sum(1) for i in range(3))], 1)
    best = options.argmax(1)
    x, y, z = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    xy, xz, yz = m[:, 1, 0] + m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 2, 1] + m[:, 1, 2]
    rows = np.stack([
        np.stack([options[:, 0], x, y, z], 1),
        np.stack([x, options[:, 1], xy, xz], 1),
        np.stack([y, xy, options[:, 2], yz], 1),
        np.stack([z, xz, yz, options[:, 3]], 1),
    ], 1)  # fmt: skip
    q = rows[np.arange(len(m)), best]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _matrices(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], 1).reshape(-1, 3, 3)  # fmt: skip


def merge(cloud: Cloud, away: np.ndarray, grain: float, finest: float, coarsest: float = 0.3) -> Cloud:
    """One Gaussian for all that lie in one cube, with their mean and spread. Cubes grow with the distance `away`
    from which they were seen, and what was seen from closer counts for more."""
    level = np.round(2 * np.log2((grain * away).clip(finest, coarsest) / finest))
    cube = finest * 2 ** (level / 2)
    cells = np.floor(cloud.place / cube[:, None]).astype(np.int64) + (1 << 16)
    key = ((cells[:, 0] << 17 | cells[:, 1]) << 17 | cells[:, 2]) * 16 + level.astype(np.int64)
    order = np.lexsort((key, cloud.thing))
    new = np.ones(len(order), bool)
    new[1:] = (np.diff(key[order]) != 0) | (np.diff(cloud.thing[order].astype(int)) != 0)
    group = np.empty(len(order), np.int64)
    group[order] = np.cumsum(new) - 1
    count = int(new.sum())
    weight = cloud.opacity.astype(float) / np.maximum(away, 1) ** 2
    total = np.bincount(group, weight, count)
    mean = lambda values: np.bincount(group, weight * values, count) / total  # noqa: E731
    place = np.stack([mean(cloud.place[:, k]) for k in range(3)], 1)
    colour = np.stack([mean(cloud.colour[:, k]) for k in range(3)], 1)
    axes = _matrices(cloud.turn.astype(np.float32)) * cloud.size[:, None, :]
    off = cloud.place - place[group]
    spread = np.empty((count, 3, 3))
    for i in range(3):
        for j in range(i + 1):
            spread[:, i, j] = spread[:, j, i] = mean((axes[:, i] * axes[:, j]).sum(1) + off[:, i] * off[:, j])
    sizes, turns = np.linalg.eigh(spread + 1e-8 * np.eye(3))
    turns[np.linalg.det(turns) < 0, :, 0] *= -1
    through = np.bincount(group, np.log1p(-np.minimum(cloud.opacity.astype(float), 0.99)), count)
    thing = np.empty(count, np.uint16)
    thing[group] = cloud.thing
    return Cloud(
        thing, place, quaternion(turns), np.sqrt(sizes.clip(1e-8)), (1 - np.exp(through)).clip(0, 0.97), colour
    )


def prepare(scene: Scene, frames: Mapping[int, np.ndarray]) -> dict[str, np.ndarray]:
    """What the networks need of a video: 18 pictures, the ray through every pixel, where the camera was, and the
    pictures in full."""
    from PIL import Image

    scale = max(WIDE / WIDTH, HIGH / HEIGHT)
    wide, high = round(WIDTH * scale), round(HEIGHT * scale)
    left, top = (wide - WIDE) // 2, (high - HIGH) // 2
    small = [Image.fromarray(frames[f]).resize((wide, high), Image.Resampling.BILINEAR) for f in KEYS]
    centre = scene.lens.centre[1] * scene.lens.scale - scene.lens.cropped[1]
    edges = np.array([[(x + left) / wide * WIDTH, centre] for x in (0, WIDE)])
    half = np.arccos(scene.camera.rays(edges)[:, 2]).min()
    return {
        "rgb": np.stack([np.asarray(p)[top : top + HIGH, left : left + WIDE] for p in small]),
        "rays": scene.camera.rays(_pixels()).reshape(HIGH, WIDE, 3).astype(np.float32),
        "fov": np.array([2 * half, 2 * np.arctan(HIGH / WIDE * np.tan(half))]),
        "poses": np.stack([scene.camera_pose(int(f)) for f in KEYS]),
        "film": np.stack([frames[f] for f in KEYS]),
    }


def straight(scene: Scene, wide: int, high: int) -> np.ndarray:
    """Where a camera without the bend of the lens, one radian high, finds its pixels in a frame of the video, from
    -1 to 1 across and down: `high` x `wide` x 2."""
    y, x = (np.mgrid[:high, :wide] + 0.5) * (2 * np.tan(0.5) / high)
    rays = np.stack([x - x.mean(), y - y.mean(), np.ones_like(x)], -1).reshape(-1, 3)
    c, s = np.cos(RAISED), np.sin(RAISED)
    places = scene.camera.project(rays @ [[1, 0, 0], [0, c, s], [0, -s, c]]) / (WIDTH / 2, HEIGHT / 2) - 1
    return places.reshape(high, wide, 2).astype(np.float32)


def stood(scene: Scene) -> np.ndarray:
    """Where that camera is in every frame, and which way its right, its up and its ahead point: 121 x 12."""
    poses = np.stack([scene.camera_pose(f)[:3] for f in range(FRAMES)])
    right, down, ahead, place = poses.transpose(2, 0, 1)
    c, s = np.cos(RAISED), np.sin(RAISED)
    return np.hstack([place - place[0], right, -c * down - s * ahead, c * ahead - s * down])


def unbent(wide: int, high: int) -> _core.Camera:
    """That camera as a lens. The arc tangent is a polynomial here, right to a tenth of a pixel."""
    focal, powers = high / 2 / np.tan(0.5), np.arange(1, 6)
    reach = np.linspace(0, 1.3 * np.hypot(wide, high) / 2 / focal, 400)
    angle = np.linalg.lstsq(reach[:, None] ** powers, np.arctan(reach), rcond=None)[0] / focal**powers
    size = (float(wide), float(high))
    return _core.Camera((wide / 2, high / 2), (0.0, *angle), (1.0, 0.0, 0.0), size, 1.0, (0.0, 0.0), (wide, high))


@dataclass
class View:
    """What the street should look like through some camera at one frame."""

    frame: int
    pose: np.ndarray  # from the camera to the street
    lens: _core.Camera
    picture: np.ndarray  # height x width x 3, from 0 to 255

    @classmethod
    def straight(cls, frame: int, pose: np.ndarray, picture: np.ndarray) -> View:
        return cls(frame, pose, unbent(picture.shape[1], picture.shape[0]), picture)

    def filmed(self, street: Street) -> bool:
        """Whether it is taken from where the car films, and not from elsewhere."""
        return bool(np.linalg.norm(self.pose[:3, 3] - street.camera(self.frame)[:3, 3]) < 0.05)

    def clear(self, street: Street) -> np.ndarray:
        """Where it shows the street, and not the car that films it."""
        if self.lens is street.scene.camera:
            return ~street.bonnet
        high, wide = self.picture.shape[:2]
        if not self.filmed(street):
            return np.ones((high, wide), bool)
        x, y = ((straight(street.scene, wide, high) + 1) * (WIDTH / 2, HEIGHT / 2)).astype(int).transpose(2, 0, 1)
        return ~street.bonnet[y.clip(0, HEIGHT - 1), x.clip(0, WIDTH - 1)]


def views(path: Path, every: int = 1) -> Iterator[View]:
    """Pictures that cameras without bend took, one radian high, and where these stood: as `rebuild/film.py` packs
    them, one for every frame, or in a folder and named after their frames."""
    from PIL import Image

    if path.is_dir():
        files = sorted(path.glob("[0-9]*.jpg"))
        frames, given = [int(f.stem[:3]) for f in files], [f.read_bytes() for f in files]
        stood = np.array(json.loads((path / "stood.json").read_text())).reshape(-1, 4, 3)
        turns = stood[:, 1:].transpose(0, 2, 1)
    else:
        data = path.read_bytes()
        frames = range(int(np.frombuffer(data, "<u4", 1)[0]))
        count = len(frames)
        stood = np.frombuffer(data, "<f4", 12 * count, 12).reshape(count, 4, 3).astype(float)
        turns = stood[:, 1:]
        ends = 12 + 52 * count + np.cumsum([0, *np.frombuffer(data, "<u4", count, 12 + 48 * count)])
        given = [data[start:end] for start, end in pairwise(ends)]
    for frame, place, turn, picture in islice(zip(frames, stood[:, 0], turns, given, strict=True), 0, None, every):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = turn * (1, -1, 1), place  # its axes are right, up and ahead
        yield View.straight(frame, pose, np.asarray(Image.open(io.BytesIO(picture)).convert("RGB")))


def lookouts(street: Street, chosen: Mapping[str, Sequence[int]]) -> list[tuple[int, np.ndarray]]:
    """Where the viewer's camera goes when somebody turns it or chooses one of these road users, which should be in
    plain view at these frames: frames, all of them even, and poses."""

    def behind(aim: np.ndarray, yaw: float, away: float, pitch: float = 0.145) -> np.ndarray:
        pose = np.eye(4)
        ahead = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])
        right = np.array([np.sin(yaw), -np.cos(yaw), 0])
        pose[:3, :3], pose[:3, 3] = np.c_[right, np.cross(ahead, right), ahead], aim - away * ahead
        return pose

    def car(frame: int) -> tuple[np.ndarray, float, float]:
        pose = street.camera(frame)
        ahead = pose[:3, 2]
        return pose[:3, 3], float(np.arctan2(ahead[1], ahead[0])), float(np.arcsin(-ahead[2]))

    found = []
    for frame in range(0, FRAMES, 12):
        eye, yaw, pitch = car(frame)
        aim = eye + np.array([3.5 * np.cos(yaw), 3.5 * np.sin(yaw), -0.45])
        found += [(frame, behind(aim, yaw + turn, 11.5)) for turn in (-1.0, -0.5, 0.5, 1.0)]
        found += [(frame, behind(eye, yaw + turn, 0, pitch - RAISED)) for turn in (-0.7, 0.7)]
    for key, frames in chosen.items():
        for frame in sorted({2 * round(f / 2) for f in np.linspace(min(frames), max(frames), 6)}):
            if (own := next((o for o in street.objects(frame) if o.id == key), None)) is not None:
                found.append((frame, behind(own.pose[:3, 3], car(frame)[1], 8)))
    return sorted(found, key=lambda v: v[0])


def classes(frames: Mapping[int, np.ndarray]) -> np.ndarray:
    """What each of the network's pixels shows, as one of the classes of Cityscapes."""
    from worldgauge.overlap import Segmenter

    segment = Segmenter(512)
    x, y = np.minimum(_pixels().astype(int), (WIDTH - 1, HEIGHT - 1)).T
    return np.stack([segment(frames[f])[y, x].reshape(HIGH, WIDE) for f in KEYS]).astype(np.uint8)


def _pixels() -> np.ndarray:
    """The places of the network's pixels in the full picture."""
    scale = max(WIDE / WIDTH, HIGH / HEIGHT)
    wide, high = round(WIDTH * scale), round(HEIGHT * scale)
    x, y = np.meshgrid(np.arange(WIDE) + 0.5 + (wide - WIDE) // 2, np.arange(HIGH) + 0.5 + (high - HIGH) // 2)
    return np.c_[x.ravel() / wide * WIDTH, y.ravel() / high * HEIGHT]


def _enlarge(small: np.ndarray) -> np.ndarray:
    """From the network's pixels to those of the full picture. What it did not see looks like the edge."""
    scale = max(WIDE / WIDTH, HIGH / HEIGHT)
    left, top = (round(WIDTH * scale) - WIDE) // 2, (round(HEIGHT * scale) - HIGH) // 2
    x = ((np.arange(WIDTH) + 0.5) * scale - left).astype(int).clip(0, WIDE - 1)
    y = ((np.arange(HEIGHT) + 0.5) * scale - top).astype(int).clip(0, HIGH - 1)
    return small[y][:, x]


def _owners(
    objects: Sequence[Object], eye: np.ndarray, rays: np.ndarray, what: np.ndarray, reach: np.ndarray
) -> np.ndarray:
    """Which object every pixel shows, or -1. The network errs by a metre or two about how far away something is,
    but not about what stands before what."""
    owner = np.full(len(rays), -1)
    for i, o in enumerate(objects):
        soft = o.kind in SHAPELESS
        mine = np.flatnonzero((owner < 0) & np.isin(what, _PEOPLE if soft else _VEHICLES))
        turn = o.pose[:3, :3]
        with np.errstate(divide="ignore", invalid="ignore"):  # where each ray enters the box and leaves it
            walls = np.array([[-1], [1]]) * (o.size / 2 + 0.25) - (eye - o.pose[:3, 3]) @ turn
            sides = walls[:, None] / (rays[mine] @ turn)
        near, far = sides.min(0).max(1), sides.max(0).min(1)
        hit = (near < far) & (near > 0) & np.isfinite(reach[mine])
        mine, near, far = mine[hit], near[hit], far[hit]
        if not soft and len(mine):
            ratio = np.median((near + 0.15 * (far - near)) / reach[mine])
            moved = reach[mine] * ratio
            fits = (moved > near - 1) & (moved < far + 1) & (0.7 < ratio < 1.4)
            mine = mine[fits]
        owner[mine] = i
    return owner


def _matte(mask: np.ndarray, picture: np.ndarray, reach: int) -> np.ndarray:
    """How much of every pixel belongs to somebody whose rough outline is `mask`: a guided filter (He, Sun and Tang
    2013) moves the outline to the edges of the picture, at most `reach` pixels away."""
    from scipy import ndimage

    def mean(v: np.ndarray) -> np.ndarray:
        return ndimage.uniform_filter(v, (2 * reach + 1,) * 2 + (1,) * (v.ndim - 2), mode="nearest")

    share, about = mask.astype(np.float64), mean(picture)
    both = mean(picture * share[..., None]) - about * mean(share)[..., None]
    spread = mean(picture[..., None] * picture[..., None, :]) - about[..., None] * about[..., None, :]
    slope = np.linalg.solve(spread + 2e-4 * np.eye(3), both[..., None])[..., 0]
    level = mean(share) - (slope * about).sum(-1)
    soft = (mean(slope) * picture).sum(-1) + mean(level)
    soft[ndimage.binary_erosion(mask, iterations=reach)] = 1
    soft[~ndimage.binary_dilation(mask, iterations=reach)] = 0
    return ((soft - 0.5) * 2.2 + 0.5).clip(0, 1)


def _cut_out(scene: Scene, camera: np.ndarray, o: Object, mask: np.ndarray, picture: np.ndarray) -> Cloud | None:
    """Somebody out of a picture, in the frame of their box: all their pixels stand where it does, and what is
    further from the outline comes forward, up to 16 cm."""
    from scipy import ndimage

    y, x = np.nonzero(mask)
    if len(y) < 20:
        return None
    reach = int(np.clip(0.02 * np.ptp(y), 2, 6))
    top, left = max(y.min() - 2 * reach, 0), max(x.min() - 2 * reach, 0)
    part = np.s_[top : y.max() + 2 * reach + 1, left : x.max() + 2 * reach + 1]
    colours = picture[part] / 255
    soft = _matte(mask[part], colours, reach)
    # At the rim a pixel shows some of what is behind, so it takes the colour of the closest one that does not.
    pure = soft > 0.92
    if pure.sum() > 12:
        colours = colours[
            tuple(ndimage.distance_transform_edt(~pure, return_indices=True, return_distances=False))
        ]
    inner = ndimage.distance_transform_edt(np.pad(soft > 0.3, 1))[1:-1, 1:-1]
    y, x = np.nonzero(soft > 0.3)
    if len(y) < 20:
        return None
    soft, inner, colours = soft[y, x], inner[y, x], colours[y, x]
    y, x = y + top, x + left
    middle = np.array([[x.mean(), y.mean()], [x.mean() + 1, y.mean()]])
    wide = np.linalg.norm(np.diff(scene.camera.rays(middle), axis=0)) * np.linalg.norm(
        o.pose[:3, 3] - camera[:3, 3]
    )
    step = max(1, round(0.015 / wide))
    some = (x % step == 0) & (y % step == 0)
    x, y, deep = x[some], y[some], np.minimum(inner[some] * wide, 0.16)
    rays = scene.camera.rays(np.c_[x, y] + 0.5) @ camera[:3, :3].T
    back = (camera[:3, 3] - o.pose[:3, 3]) * (1, 1, 0)
    away = -(back @ back) / (rays @ back) - np.sqrt(0.32 * deep - deep**2)
    place = (camera[:3, 3] + rays * away[:, None] - o.pose[:3, 3]) @ o.pose[:3, :3]
    count = len(x)
    return Cloud(
        np.zeros(count, np.uint16),
        place.astype(np.float32),
        np.tile(np.float32([1, 0, 0, 0]), (count, 1)),
        np.full((count, 3), 0.6 * wide * step, np.float32),
        (0.95 * soft[some]).astype(np.float32),
        colours[some].astype(np.float32),
    )


def _torn(position: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Pixels that hang in the air between something near and something far, or between a roof and the sky."""
    from scipy import ndimage

    away = np.nan_to_num(np.linalg.norm(position, axis=-1), nan=1e4)
    near, far = ndimage.minimum_filter(away, 3), ndimage.maximum_filter(away, 3)
    between = (far > 1.15 * near) & (away > 1.04 * near) & (away < 0.96 * far)
    return between | (ndimage.binary_dilation(sky, np.ones((3, 3))) & ~sky)


def _pulled(away: np.ndarray, what: np.ndarray) -> np.ndarray:
    """Pixels between people and next to them that the network takes to be as close as they are."""
    from scipy import ndimage

    people, found = np.isin(what, _PEOPLE), np.zeros(what.shape, bool)
    other = ~people & ~np.isin(what, _GROUND)
    lumps, _ = ndimage.label(people)
    for i, (y, x) in enumerate(ndimage.find_objects(lumps), 1):
        high = y.stop - y.start
        if high < 12:
            continue
        near = np.nanmedian(away[y, x][lumps[y, x] == i])
        part = np.s_[y.start : y.stop + high // 6, max(x.start - high // 2, 0) : x.stop + high // 2]
        found[part] |= other[part] & (away[part] > 0.6 * near) & (away[part] < 1.35 * near)
    return found


def _stands(place: np.ndarray, key: np.ndarray, size: float = 0.25, least: int = 5) -> np.ndarray:
    """Whether something was at the same spot in several of the key frames."""
    cells = np.floor(place / size).astype(np.int64) + (1 << 18)
    cell = np.unique((cells[:, 0] << 19 | cells[:, 1]) << 19 | cells[:, 2], return_inverse=True)[1]
    pairs = np.unique(cell * len(KEYS) + key)
    return np.bincount(pairs // len(KEYS), minlength=cell.max() + 1)[cell] >= least if len(cell) else cell > 0


def _from_path(place: np.ndarray, path: np.ndarray) -> np.ndarray:
    """How far each place is from where the car drives, seen from above."""
    away = np.full(len(place), np.inf, np.float32)
    for x, y in path[:, :2]:
        np.minimum(away, np.hypot(place[:, 0] - x, place[:, 1] - y), out=away)
    return away


def pave(
    ground: Cloud,
    away: np.ndarray,
    trust: np.ndarray,
    path: np.ndarray,
    cell: float,
    ring: tuple[float, float],
    gone: Callable[[np.ndarray], np.ndarray],
) -> Cloud:
    """One layer of flat Gaussians for the ground at some distance from the car's way, also where it was hidden,
    under cars and behind them, and where nobody looked. Only where it is `gone`, seen through, there is none."""
    from scipy import ndimage

    low = np.floor(np.minimum(ground.place.min(0), path.min(0))[:2] / cell).astype(int) - 60
    shape = tuple(np.ceil(np.maximum(ground.place.max(0), path.max(0))[:2] / cell).astype(int) + 60 - low)
    at = np.floor(ground.place[:, :2] / cell).astype(int) - low
    index, weight = at[:, 0] * shape[1] + at[:, 1], trust * ground.opacity / np.maximum(away, 1) ** 4
    add = lambda values: np.bincount(index, weight * values, shape[0] * shape[1])  # noqa: E731
    known = (
        np.stack([add(v) for v in (ground.place[:, 2], *ground.colour.T)], 1)
        / np.maximum(add(1.0), 1e-12)[:, None]
    )
    best = np.zeros(shape[0] * shape[1])
    np.maximum.at(best, index, trust)
    best = best.reshape(shape)
    there = best > 0
    x, y = ((np.indices(shape).reshape(2, -1).T + 0.5 + low) * cell).T
    off = _from_path(np.c_[x, y], path).reshape(shape)
    filled = spread(known.reshape(*shape, 4) * best[..., None], best[..., None])
    height = ndimage.gaussian_filter(filled[..., 0], 4)
    laid = (off >= ring[0]) & (off < ring[1])
    unsure = laid & (off >= 5) & ~ndimage.binary_closing(there, iterations=3)
    laid[unsure] = ~gone(np.c_[x, y, height.ravel()][unsure.ravel()])
    height, count = height[laid], int(laid.sum())
    return Cloud(
        np.zeros(count, np.uint16),
        np.c_[x.reshape(shape)[laid], y.reshape(shape)[laid], height].astype(np.float32),
        np.tile(np.float32([1, 0, 0, 0]), (count, 1)),
        np.tile(np.float32([0.6 * cell, 0.6 * cell, 0.004]), (count, 1)),
        (0.95 * ((EDGE - off[laid]) / 12).clip(0, 1)).astype(np.float32),
        filled[laid][:, 1:].clip(0, 1).astype(np.float32),
    )


def _vehicles(street: Street, owners: Sequence[np.ndarray], frames: Mapping[int, np.ndarray]) -> dict[str, Cloud]:
    """Every vehicle that the video shows, as a closed shape in its box with the paint that the video gives it."""
    camera, best, paints = street.scene.camera, {}, {}
    views = {}
    for j, frame in enumerate(KEYS):
        from_street = np.linalg.inv(street.camera(int(frame)))
        poses = [
            (i, o, from_street @ o.pose)
            for i, o in enumerate(street.objects(int(frame)))
            if o.kind not in SHAPELESS
        ]
        views[int(frame)] = poses
        counts = np.bincount(owners[j][owners[j] >= 0], minlength=1 + max((i for i, *_ in poses), default=0))
        for i, o, pose in poses:
            if counts[i] > 60:
                best.setdefault(o.id, []).append((int(counts[i]), int(frame), j, i, pose))
    aside = np.minimum(np.arange(WIDTH), np.arange(WIDTH)[::-1])
    trust = np.tile((aside / 60).clip(0.05, 1), (HEIGHT, 1))
    trust[street.bonnet] = 1e-3
    seen: dict[int, vehicle.View] = {}

    def view(j: int, frame: int) -> vehicle.View:
        if j not in seen:
            seen.clear()
            seen[j] = vehicle.View(camera, frames[frame], owners[j], trust)
        return seen[j]

    sizes = {o.id: o.size for poses in views.values() for _, o, _ in poses}
    for name, size in sizes.items():
        if name in best:
            looks = [(pose, vehicle.View(camera, frames[f], owners[j], trust), i)
                     for _, f, j, i, pose in sorted(best[name], key=lambda look: -look[0])]  # fmt: skip
            plain = vehicle.shape(vehicle.likely(size)[0], size)
            looks.sort(key=lambda look: -vehicle.overlap(plain, *look) * np.sqrt((look[1].owner == look[2]).sum()))
            paints[name] = vehicle.Paint(vehicle.fitted(size, looks[:3]))
    for j, frame in enumerate(KEYS):
        for i, o, pose in views[int(frame)]:
            if o.id in paints:
                paints[o.id].look(pose, view(j, int(frame)), i)
                fits = street.fits.setdefault(o.id, np.full(len(KEYS), np.inf))
                fits[j] = vehicle.overlap(paints[o.id].shape, pose, view(j, int(frame)), i)
    clouds = {}
    for name, paint in paints.items():
        colour = paint.done() if paint.drawn > 0.3 else None
        if colour is None:
            continue
        shape = paint.shape
        aside = np.where(np.abs(shape.out[:, 1:2]) > 0.7, [[1.0, 0, 0]], [[0, 1.0, 0]])
        first = np.cross(aside, shape.out)
        first /= np.linalg.norm(first, axis=1, keepdims=True)
        turn = quaternion(np.stack([first, np.cross(shape.out, first), shape.out], 2))
        count = len(colour)
        flat = np.tile(np.float32([0.54 * shape.step, 0.54 * shape.step, 0.012]), (count, 1))
        body = Cloud(np.zeros(count, np.uint16), shape.place, turn.astype(np.float32), flat,
                     np.full(count, 0.96, np.float32), colour)  # fmt: skip
        clouds[name] = Cloud.join([body, _shade(sizes[name])])
    return clouds


def _shade(size: np.ndarray) -> Cloud:
    """The soft dark patch under a vehicle."""
    long, wide, high = size
    x, y = (
        v.ravel()
        for v in np.meshgrid(
            np.arange(-0.46, 0.47, 0.115) * long, np.linspace(-0.42, 0.42, 4) * wide, indexing="ij"
        )
    )
    count = len(x)
    return Cloud(
        np.zeros(count, np.uint16),
        np.c_[x, y, np.full(count, 0.04 - high / 2)].astype(np.float32),
        np.tile(np.float32([1, 0, 0, 0]), (count, 1)),
        np.tile(np.float32([0.075 * long, 0.16 * wide, 0.006]), (count, 1)),
        np.full(count, 0.3, np.float32),
        np.full((count, 3), 0.02, np.float32),
    )


def build(
    scene: Scene, rebuilt: Mapping[str, np.ndarray], classes: np.ndarray, frames: Mapping[int, np.ndarray]
) -> Street:
    """Sorts out what the network gave. `classes` are those of Cityscapes for its pixels."""
    from scipy import ndimage

    given = {name: rebuilt[name] for name in ("position", "turn", "size", "opacity", "colour", "kind", "affine")}
    street = Street(scene, None, [("", -1)], np.zeros((2, 4, 3), np.float32), np.zeros((HEIGHT, WIDTH), bool))
    first, pixels = street.camera(0), _pixels()
    rays = scene.camera.rays(pixels)
    bonnet = (given["kind"] == _BONNET).sum(0) >= 3
    bonnet = ndimage.binary_dilation(bonnet, iterations=8)
    # The closer to the bonnet, the more of its shade and its glare is on the road.
    clean = ((ndimage.distance_transform_edt(~bonnet) / 70).clip(0.03, 1) ** 2).ravel() if bonnet.any() else None
    shade = (
        ndimage.binary_dilation(bonnet, iterations=14) if bonnet.any() else bonnet
    )  # and what it throws on the road
    ids: dict[tuple[str, int], int] = {("", -1): 0}
    affine = given["affine"][0].astype(float)
    turned = quaternion(first[None, :3, :3])
    clouds, distances, trusts, loose, ground, people, owners = [], [], [], [], [], [], []
    for j, frame in enumerate(KEYS):
        pose, objects = street.camera(frame), street.objects(int(frame))
        opacity = given["opacity"][j].astype(np.float32)
        what, position = classes[j], given["position"][j]
        seen_from = (np.linalg.inv(first) @ pose)[:3, 3]
        torn = _torn(position - seen_from, what == _SKY) & ~np.isin(what, _THIN)
        torn |= _pulled(np.linalg.norm(position - seen_from, axis=-1), what)
        hidden = bonnet | (shade & np.isin(what, _GROUND))
        reach = np.linalg.norm(position - seen_from, axis=-1).ravel()
        owner = _owners(objects, pose[:3, 3], rays @ pose[:3, :3].T, np.where(bonnet, 0, what).ravel(), reach)
        soft = np.array([o.kind in SHAPELESS for o in objects] + [False])[owner].reshape(HIGH, WIDE)
        shown = np.where(np.isin(what, _VEHICLES), np.where(soft, -1, owner.reshape(HIGH, WIDE)), -2)
        owners.append(_enlarge(np.where(bonnet, -2, shown).astype(np.int16)))
        for i in np.unique(owner[soft.ravel()]):
            mask = _enlarge((owner == i).reshape(HIGH, WIDE))
            if someone := _cut_out(scene, pose, objects[i], mask, frames[frame]):
                someone.thing[:] = ids.setdefault((objects[i].id, j), len(ids))
                people.append(someone)
        fine = (opacity > 0.02) & ~hidden & ~torn & (what != _SKY) & np.isfinite(position).all(-1)
        fine &= (owner < 0).reshape(HIGH, WIDE)  # whoever has a label is rebuilt on their own
        keep = np.flatnonzero(fine)

        def flat(name: str, j: int = j, keep: np.ndarray = keep) -> np.ndarray:
            return given[name][j].reshape(WIDE * HIGH, -1)[keep].astype(np.float32)

        what = what.ravel()[keep]
        place = (flat("position") @ first[:3, :3].T).astype(np.float32)
        turn = _products(np.broadcast_to(turned, (len(keep), 4)), flat("turn")).astype(np.float32)
        colour = (flat("colour") @ affine[:, :3].T + affine[:, 3]).clip(0, 1)
        thing = np.zeros(len(keep), np.uint16)
        # Next to a labelled vehicle there may be more of it, drawn out of place. It is rebuilt where the label is.
        moving, whole = np.isin(what, _MOVABLE), ndimage.label(np.isin(classes[j], _VEHICLES))[0].ravel()
        for i, o in enumerate(objects):
            if o.kind not in SHAPELESS:
                apart = np.abs((place[moving] - o.pose[:3, 3]) @ o.pose[:3, :3])
                near = (apart < o.size / 2 + (2.5, 1.6, 1)).all(1)
                near |= np.isin(whole[keep[moving]], whole[(owner == i) & (whole > 0)]) & (apart < 8).all(1)
                thing[np.flatnonzero(moving)[near]] = 1
        stays = thing == 0
        keep, what, place, turn, colour = (v[stays] for v in (keep, what, place, turn, colour))
        thing = np.zeros(len(keep), np.uint16)
        clouds.append(Cloud(thing, place, turn, flat("size", keep=keep), opacity.ravel()[keep], colour))
        distances.append(reach[keep])
        sure = np.ones(len(keep), np.float32) if clean is None else clean[keep].astype(np.float32)
        trusts.append(np.where(_around(street, int(frame), place), 0.02 * sure, sure))
        loose.append(np.isin(what, _MOVABLE))
        ground.append(np.isin(what, _GROUND))
    cloud, away, loose, trust = Cloud.join(clouds), *map(np.concatenate, (distances, loose, trusts))
    key, ground = np.repeat(np.arange(len(KEYS)), [len(c) for c in clouds]), np.concatenate(ground)
    eyes = np.stack([(np.linalg.inv(first) @ street.camera(f))[:3, 3] for f in KEYS])
    reached = np.linalg.norm(given["position"] - eyes[:, None, None], axis=-1)
    reached[classes == _SKY] = np.inf

    def glances(place: np.ndarray) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """For every key frame: which of these places it has in view, in which pixels, and how far away."""
        for j, frame in enumerate(KEYS):
            pose = street.camera(frame)
            local = (place - pose[:3, 3]) @ pose[:3, :3]
            ahead = np.flatnonzero(local[:, 2] > 1)
            x, y = (
                (scene.camera.project(local[ahead]) - pixels[0]) / (pixels[-1] - pixels[0]) * (WIDE - 1, HIGH - 1)
            ).T
            seen = (x >= 0) & (x <= WIDE - 1) & (y >= 0) & (y <= HIGH - 1)
            x, y, ahead = x[seen].round().astype(int), y[seen].round().astype(int), ahead[seen]
            clear = ~bonnet[y, x]
            x, y, ahead = x[clear], y[clear], ahead[clear]
            yield j, ahead, y, x, np.linalg.norm(local[ahead], axis=1)

    def gone(place: np.ndarray) -> np.ndarray:
        """Whether some key frame looks right through it."""
        through = np.zeros(len(place), bool)
        for j, which, y, x, far in glances(place):
            through[which] |= reached[j, y, x] > 1.3 * far + 1
        return through

    def passing(place: np.ndarray) -> np.ndarray:
        """Whether more key frames look right through it than show something there. Pieces of whoever drove on are
        like that, where the classes take them for something else."""
        through, there = np.zeros((2, len(place)), np.uint8)
        for j, which, y, x, far in glances(place):
            closest, furthest = (f(reached[j], 5)[y, x] for f in (ndimage.minimum_filter, ndimage.maximum_filter))
            road = ndimage.minimum_filter(np.isin(classes[j], _GROUND), 5)[
                y, x
            ]  # it is flat, so its place is known
            clear = closest > np.where(road, 1.08 * far + 0.3, 1.25 * far + 1)
            through[which] += clear
            there[which] += ~clear & (closest < 1.1 * far + 0.5) & (furthest > 0.9 * far - 0.5)
        return (through > 1) & (through > there)

    at = np.flatnonzero(loose)
    at = at[~_stands(cloud.place[at], key[at])]
    for j in np.unique(key[at]):  # what moves and has no label is only there for a moment
        cloud.thing[at[key[at] == j]] = ids.setdefault(("", int(j)), len(ids))
    at = np.flatnonzero((cloud.thing == 0) & ~ground)
    left = np.ones(len(cloud), bool)
    left[at[passing(cloud.place[at])]] = False
    cloud, away, trust, ground = (v[left] for v in (cloud, away, trust, ground))
    street.bonnet = _enlarge(shade)
    for name, cloud_of in _vehicles(street, owners, frames).items():
        cloud_of.thing[:] = ids.setdefault((name, -1), len(ids))
        people.append(cloud_of)
    street.things = list(ids)
    path = np.stack([street.camera(f)[:3, 3] for f in range(0, FRAMES, 4)])
    start = path[0] - 7 * first[:3, 2] / np.linalg.norm(first[:3, 2])  # and some way behind, for a view from there
    path = np.concatenate([np.linspace(start, path[0], 12), path])
    off = np.full(len(cloud), np.inf, np.float32)
    off[ground] = _from_path(cloud.place[ground], path)
    parts = [merge(cloud[off >= EDGE], away[off >= EDGE], GRAIN, 0.016)]
    parts += people

    laid = 0
    for cell, ring in ((0.09, (0, 9)), (0.18, (9, 26)), (0.36, (26, EDGE))):
        near = (off >= ring[0] - 6) & (off < ring[1] + 6)
        if near.any():
            parts.append(pave(cloud[near], away[near], trust[near], path, cell, ring, gone))
            laid += len(parts[-1])
    street.cloud = Cloud.join(parts)
    street.laid = np.arange(len(street.cloud)) >= len(street.cloud) - laid
    turned = [rays @ street.camera(f)[:3, :3].T for f in KEYS]
    x, y = np.minimum(pixels.astype(int), (WIDTH - 1, HEIGHT - 1)).T
    seen = [frames[f][y, x] / 255 for f in KEYS]
    # Where the sky meets a roof its pixels show some of both, so they are left out.
    edge = [
        ndimage.binary_dilation(c == _SKY, iterations=3) & ndimage.binary_dilation(c != _SKY, iterations=3)
        for c in classes
    ]
    masks = [~(bonnet | e | np.isin(c, _MOVABLE)).ravel() for c, e in zip(classes, edge, strict=True)]
    inner = 0.01 + np.sin(np.pi * pixels[:, 0] / WIDTH) * np.sin(np.pi * pixels[:, 1] / HEIGHT)
    street.around = surroundings(
        [r[m] for r, m in zip(turned, masks, strict=True)],
        [s[m] for s, m in zip(seen, masks, strict=True)],
        [c.ravel()[m] == _SKY for c, m in zip(classes, masks, strict=True)],
        [inner[m] for m in masks],
    )
    return street


def fit(
    street: Street,
    frames: Mapping[int, np.ndarray],
    steps: int,
    *,
    views: Sequence[View] = (),
    seed: int = 0,
    tell=lambda *_: None,
) -> None:
    """Moves, turns, stretches and paints the Gaussians until the street looks like these frames of the video, and
    from elsewhere like the views."""
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    brief = [i for i, (_, key) in enumerate(street.things) if key >= 0]
    ready = []
    for view in (*(View(f, street.camera(f), street.scene.camera, v) for f, v in frames.items()), *views):
        weight, frame, away = view.clear(street).astype(np.float32), view.frame, np.linalg.inv(view.pose)
        shown = {int(np.flatnonzero(frame == KEYS)[0])} if frame in KEYS else set()
        # Do not learn from what stands elsewhere in the picture: what is only there for a moment, between its key
        # frames, and vehicles that the video does not show where their labels are.
        after = int(np.searchsorted(KEYS, frame))
        astray = (street.beside(frame) if view.filmed(street) else []) + ([] if shown else brief)
        only = np.isin(street.cloud.thing, astray)
        if only.any():
            poses = away @ street.poses(frame, shown=shown or {after - 1, after})
            cover = view.lens.draw(*street.cloud[only].arrays(), poses, BLUR)[..., 3]
            weight[ndimage.binary_dilation(cover > 0.02, iterations=8)] = 0
        if view.filmed(street):  # nor from shadows, which are somewhere else in the next frame
            far = street.draw(frame, view.pose, lens=view.lens, far=True)[1][1::2, 1::2]
            weight[_shaded(street, frame, far, view.pose, view.lens).repeat(2, 0).repeat(2, 1)] = 0
        behind = (street.backdrop(view.pose, view.lens).clip(0, 1) * 255).round().astype(np.uint8)
        ready.append((view.lens, away @ street.poses(frame, shown=shown), view.picture, weight, behind))
    order = np.arange(len(ready))
    # Road users have their shape from their labels and their colours straight from the picture.
    named, first = np.array([bool(name) for name, _ in street.things]), street.cloud
    left_of_first = np.arange(len(first))
    learner = _core.Fit(*street.cloud.arrays(), street.laid | named[street.cloud.thing])

    def thin(least: float) -> None:
        """Leaves out what hardly shows in any frame, but not the sides of road users that nobody saw."""
        most = np.zeros(len(street.cloud), np.float32)
        for lens, poses, *_ in ready:
            np.maximum(most, learner.parts(lens, poses, BLUR), out=most)
        whole = np.array([bool(name) and key < 0 for name, key in street.things])[street.cloud.thing]
        left = street.laid | whole | (most > least)
        learner.keep(left)
        nonlocal left_of_first
        left_of_first = left_of_first[left]
        street.cloud, street.laid = street.cloud[left], street.laid[left]

    for step in range(steps):
        if step in (0, steps // 3):
            thin(LEAST)
        if step % len(order) == 0:
            rng.shuffle(order)
        lens, poses, picture, weight, behind = ready[order[step % len(order)]]
        slow = 0.1 ** (step / steps)
        error = learner.step(
            lens,
            poses,
            picture / np.float32(255),
            weight,
            behind / np.float32(255),
            [1.5e-4 * slow, 2e-3 * slow, 5e-3 * slow, 0.03, 4e-3 * slow],
            BLUR,
        )
        tell(step, error)
    thin(LEAST)
    street.cloud = Cloud(street.cloud.thing, *learner.now())
    # What few pixels speak for could take any colour, so none may move far from what the video showed there.
    before, now = first.colour[left_of_first], street.cloud.colour
    free = ~named[street.cloud.thing, None]
    street.cloud.colour[:] = np.where(free, now.clip(before - DRIFT, before + DRIFT), before)
    left = street.laid | named[street.cloud.thing] | (street.cloud.opacity > 0.05)
    street.cloud, street.laid = street.cloud[left], street.laid[left]


def likeness(street: Street, frames: Mapping[int, np.ndarray]) -> dict[int, float]:
    """How close the street comes to frames of the video, as the peak signal-to-noise ratio in dB."""
    error = lambda f: ((street.draw(f).clip(0, 1) - frames[f] / 255) ** 2)[~street.bonnet].mean()  # noqa: E731
    return {f: float(-10 * np.log10(error(f))) for f in frames}


def alike(street: Street, view: View) -> float:
    """The same from elsewhere."""
    error = (street.draw(view.frame, view.pose, lens=view.lens).clip(0, 1) - view.picture / 255) ** 2
    return float(-10 * np.log10(error[view.clear(street)].mean()))


# ---------------------------------------------------------------- for the web


def read(path: Path, scene: Scene) -> Street:
    """A street as `worldgauge rebuild` leaves it: the Gaussians, and next to them what is far away."""
    from PIL import Image

    cloud, things = unpack(path.read_bytes())
    around = np.asarray(Image.open(path.with_suffix(".webp")).convert("RGB"), np.float32) / 255
    trust = np.asarray(Image.open(path.with_suffix(".far.webp")).convert("L"))[-HEIGHT // 2 :]
    return Street(scene, cloud, things, around, (trust == 0).repeat(2, 0).repeat(2, 1))


def _shaded(street: Street, frame: int, away: np.ndarray, pose: np.ndarray, lens: _core.Camera) -> np.ndarray:
    """The ground next to the road users of a frame, in every second pixel. Their shadows go with them."""
    y, x = np.mgrid[1 : lens.height : 2, 1 : lens.width : 2] + 0.5
    place = lens.rays(np.c_[x.ravel(), y.ravel()]) @ pose[:3, :3].T * away.reshape(-1, 1) + pose[:3, 3]
    return _around(street, frame, place).reshape(away.shape)


def _around(street: Street, frame: int, place: np.ndarray) -> np.ndarray:
    """Whether a place is on the ground next to a road user, where their shadow may be."""
    near = np.zeros(len(place), bool)
    for thing in street.objects(frame):
        own = (place - thing.pose[:3, 3]) @ thing.pose[:3, :3]
        reach = thing.size[:2] / 2 + (0.6 if thing.kind in SHAPELESS else 1.2)
        if thing.id in street.moving:
            reach = reach + 0.6 * thing.size[2]
        near |= (np.abs(own[:, :2]) < reach).all(1) & (np.abs(own[:, 2] + thing.size[2] / 2) < 0.3)
    return near


def details(
    street: Street, frames: Mapping[int, np.ndarray], classes: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """What the video shows and the Gaussians do not, for the viewer to project back onto them. For every key
    frame, one below the other: half the difference around the middle grey, and at half the size how far away
    everything is, in steps from 1 for a metre to 255 for 400 m and more. It is 0 where a pixel only fits as seen
    from here: at the edges of things, and where the video and the street do not show the same road user. A last
    picture tells how far to trust the others: not at all where the car films its own bonnet, and only little next
    to it."""
    from scipy import ndimage

    packed = replace(street, cloud=unpack(pack(street))[0])  # as the viewer has it
    bonnet = ndimage.binary_erosion(street.bonnet, iterations=20, border_value=1)
    apart = ndimage.distance_transform_edt(~bonnet) if bonnet.any() else np.full(bonnet.shape, np.inf)
    left, steps = np.empty((len(KEYS), HEIGHT, WIDTH, 3), np.float16), []
    users, dark = np.array([bool(name) for name, _ in packed.things]), np.zeros((2, 4, 3), np.float32)
    for j, frame in enumerate(KEYS):
        picture, away = packed.draw(int(frame), far=True, shown={j})
        left[j] = frames[frame] / 255 - picture
        step = (1 + 254 * np.log(away.clip(1, 400)) / np.log(400)).round()
        edge = np.ptp([ndimage.maximum_filter(step, 5), ndimage.minimum_filter(step, 5)], 0) > 4
        # A road seen at a low angle also changes fast, but evenly.
        flat = np.abs(ndimage.gaussian_laplace(1 / away.clip(1, 400), 1.5)) < 2e-4
        only_here = edge & ~flat
        if classes is not None:
            marks = np.zeros((len(users), 3), np.float32)
            marks[users, 0], marks[street.beside(int(frame)), 1] = 1, 1
            marked = replace(packed, cloud=replace(packed.cloud, colour=marks[packed.cloud.thing]), around=dark)
            user, beside, _ = np.moveaxis(marked.draw(int(frame), shown={j}) > 0.5, 2, 0)
            other = beside | (_enlarge(np.isin(classes[j], _MOVABLE)) != user)
            only_here |= ndimage.binary_dilation(other, iterations=4)
        step = np.where(only_here, 0, step).astype(np.uint8)[1::2, 1::2]
        shaded = _shaded(street, int(frame), away[1::2, 1::2], street.camera(int(frame)), street.scene.camera)
        steps.append(np.where(shaded, 0, step))
    # What stays in one place in all pictures while the car drives on is its shade and its mirror image.
    close = np.flatnonzero((apart < 250).any(1))
    if len(close):
        rows = slice(close[0], None)
        shade = ndimage.gaussian_filter(np.median(left[:, rows], 0).astype(np.float32), (3, 3, 0))
        left[:, rows] -= shade * (2 - apart[rows] / 125).clip(0, 1)[..., None]
    left[:, bonnet] = 0
    steps.append(((apart / 60).clip(0, 1) * 255).round().astype(np.uint8)[1::2, 1::2])
    return ((left / 2 + 0.5) * 255).round().clip(0, 255).astype(np.uint8).reshape(-1, WIDTH, 3), np.concatenate(
        steps
    )


_SHARE = 64  # how many Gaussians share a box
_MAGIC = 0x54534757  # WGST


def _curve(place: np.ndarray) -> np.ndarray:
    """The rank of each place on a curve that keeps neighbours together."""
    low, wide = place.min(0), max(float(np.ptp(place, axis=0).max()), 1e-6)
    cell = ((place - low) / wide * 1023).astype(np.int64)
    rank = np.zeros(len(place), np.int64)
    for bit in range(10):
        for axis in range(3):
            rank |= (cell[:, axis] >> bit & 1) << (3 * bit + axis)
    return rank


def _steps(values: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Three numbers between two bounds in 11, 10 and 11 bits."""
    share = ((values - low) / np.maximum(high - low, 1e-9)).clip(0, 1)
    x, y, z = (share * (2047, 1023, 2047)).round().astype(np.uint32).T
    return x << 21 | y << 11 | z


def pack(street: Street) -> bytes:
    """Sixteen bytes a Gaussian. After the number that marks the format, how many there are and how long the next
    part is comes a description as JSON, then a box for every 64: the bounds of their places, with the thing they
    belong to, and of the logarithms of their sizes. Then come all places, turns, sizes and colours."""
    import gzip
    import json

    rows = []
    for thing in np.unique(street.cloud.thing):
        mine = np.flatnonzero(street.cloud.thing == thing)
        mine = mine[np.argsort(_curve(street.cloud.place[mine]))]
        short = -len(mine) % _SHARE
        rows.append([np.r_[mine, np.full(short, mine[-1])], np.r_[np.ones(len(mine), int), np.zeros(short, int)]])
    (index, real) = np.concatenate(rows, 1)
    c, count = street.cloud[index], len(index)
    size = np.log(c.size.clip(1e-4))
    grouped = lambda values: values.reshape(-1, _SHARE, 3)  # noqa: E731
    boxes = np.zeros((count // _SHARE, 4, 4), "<f4")
    for i, values in enumerate((c.place, size)):
        boxes[:, 2 * i, :3], boxes[:, 2 * i + 1, :3] = grouped(values).min(1), grouped(values).max(1)
    boxes[:, 0, 3] = c.thing[::_SHARE]
    bounds = lambda i: boxes[:, i, :3].repeat(_SHARE, 0)  # noqa: E731
    largest = np.abs(c.turn).argmax(1)
    turn = c.turn * np.where(np.take_along_axis(c.turn, largest[:, None], 1) < 0, -1, 1)
    rest = turn[np.arange(4) != largest[:, None]].reshape(-1, 3)
    a, b, d = ((rest / np.sqrt(2) + 0.5) * 1023).round().clip(0, 1023).astype(np.uint32).T
    turns = largest.astype(np.uint32) << 30 | a << 20 | b << 10 | d
    paint = np.c_[c.colour, c.opacity * real].clip(0, 1)
    red, green, blue, opacity = (paint * 255).round().astype(np.uint32).T
    words = [
        _steps(c.place, bounds(0), bounds(1)),
        turns,
        _steps(size, bounds(2), bounds(3)),
        red | green << 8 | blue << 16 | opacity << 24,
    ]
    about = json.dumps({"things": [{"object": name, "key": key} for name, key in street.things]}).encode()
    about += b" " * (-len(about) % 4)
    head = np.array([_MAGIC, count, len(about)], "<u4")
    whole = head.tobytes() + about + boxes.tobytes() + b"".join(w.astype("<u4").tobytes() for w in words)
    return gzip.compress(whole, 9, mtime=0)


def unpack(data: bytes) -> tuple[Cloud, list[tuple[str, int]]]:
    """The Gaussians and the things of a packed street, as exactly as they were kept."""
    import gzip
    import json

    raw = gzip.decompress(data)
    magic, count, long = np.frombuffer(raw, "<u4", 3).tolist()
    if magic != _MAGIC:
        raise ValueError("this is not a street")
    things = [(t["object"], t["key"]) for t in json.loads(raw[12 : 12 + long])["things"]]
    boxes = np.frombuffer(raw, "<f4", count // _SHARE * 16, 12 + long).reshape(-1, 4, 4).repeat(_SHARE, 0)
    place, turn, size, paint = np.frombuffer(raw, "<u4", 4 * count, 12 + long + count // _SHARE * 64).reshape(
        4, -1
    )
    parts = lambda v: np.stack([v >> 21, v >> 11 & 1023, v & 2047], 1) / (2047, 1023, 2047)  # noqa: E731
    between = lambda v, i: boxes[:, i, :3] + (boxes[:, i + 1, :3] - boxes[:, i, :3]) * parts(v)  # noqa: E731
    rest = (np.stack([turn >> 20 & 1023, turn >> 10 & 1023, turn & 1023], 1) / 1023 - 0.5) * np.sqrt(2)
    turns = np.empty((count, 4))
    turns[np.arange(4) != (turn >> 30)[:, None]] = rest.ravel()
    turns[np.arange(count), turn >> 30] = np.sqrt((1 - (rest**2).sum(1)).clip(0))
    colour = np.stack([paint & 255, paint >> 8 & 255, paint >> 16 & 255], 1) / 255
    opacity = (paint >> 24) / 255
    thing = boxes[:, 0, 3].astype(np.uint16)
    cloud = Cloud(thing, between(place, 0), turns, np.exp(between(size, 2)), opacity, colour)
    return cloud[opacity > 0], things
