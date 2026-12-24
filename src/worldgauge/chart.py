"""The street from above, as the real drive knows it: its map, the road, and what stands beside it.

A generated video shows only what is before the car, so a street that is rebuilt from it falls apart when it is
seen from above. The scene has a map, though, with every kerb, line, crossing, pole and sign, and the LiDAR of the
real car measured the road, the houses and the trees.

`map.bin` holds triangles, three corners each, and then points, all of them eight bytes: x, y and z as 16-bit
steps, what a corner belongs to (a number of `KINDS`) or how bright a point is, and how high a point is over the
ground in steps of 10 cm. After them come the heights of the ground, row by row, as 16-bit steps. `road.webp` is
the road as the LiDAR saw it, from above, on finer rows and columns: how bright, and how surely that is known.
"""

from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from worldgauge import cosmos, lidar
from worldgauge.scene import FRAMES, Scene

KINDS = ("lane", "crossing", "white", "yellow", "kerb", "stop", "pole", "sign", "stop sign", "light")
AROUND = 70.0  # metres from the way of the car: as far as the chart goes
CELL = 1.0  # metres between the heights of the ground
FINE = 14  # pixels of the road to a metre
SPACING = 0.16  # metres between the points
_CORNER = np.dtype([("place", "<u2", 3), ("kind", "u1"), ("high", "u1")])
_FLOOR = 0.35  # what is lower is the ground
_CAR = np.array([[-4.6, 2.9], [-1.35, 1.35]])  # the car that measured, ahead of its camera and to its right

Triangles = np.ndarray  # n x 3 x 3


def _said(attribute: dict) -> object:
    """What an attribute of a label says, out of its wrappings."""
    [value] = [v for k, v in attribute.items() if k != "name"]
    while isinstance(value, dict) and len(value) == 1:
        [value] = value.values()
    return value


def labels(tar: bytes) -> Iterator[tuple[dict[str, object], list[np.ndarray]]]:
    """What the map says of each thing of a kind, and its lines, or the corners of its outline or its box."""
    with tarfile.open(fileobj=io.BytesIO(tar)) as files:
        [member] = [m for m in files.getmembers() if m.isfile()]
        every = json.load(files.extractfile(member))["labels"]
    for label in every:
        shape = label["labelData"]["shape3d"]
        said = {a["name"]: _said(a) for a in shape.get("attributes", [])}
        lines = [shape[key] for key in ("polyline3d", "surface", "cuboid3d") if key in shape]
        lines += shape.get("polylines3d", {}).get("polylines", [])
        yield said, [np.array(line["vertices"], float) for line in lines]


# ------------------------------------------------------------ lines and areas as triangles


def _lengths(line: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))]


def _between(line: np.ndarray, start: float, end: float) -> np.ndarray:
    """The part of a line from one length to another."""
    at = _lengths(line)
    inner = at[(at > start) & (at < end)]
    return _along(line, np.r_[start, inner, end])


def _along(line: np.ndarray, at: np.ndarray) -> np.ndarray:
    known = _lengths(line)
    return np.stack([np.interp(at, known, line[:, k]) for k in range(3)], 1)


def _quads(left: np.ndarray, right: np.ndarray) -> Triangles:
    """What lies between two lines of as many corners."""
    a, b, c, d = left[:-1], left[1:], right[:-1], right[1:]
    return np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])


def strip(left: np.ndarray, right: np.ndarray) -> Triangles:
    """What lies between two lines that go the same way."""
    shares = [_lengths(line) / max(_lengths(line)[-1], 1e-6) for line in (left, right)]
    every = np.unique(np.concatenate(shares))
    return _quads(*(_along(line, every * _lengths(line)[-1]) for line in (left, right)))


def ribbon(line: np.ndarray, wide: float, aside: float = 0) -> Triangles:
    """A line of this width, moved to its left by some metres."""
    line = line[np.r_[True, np.diff(_lengths(line)) > 1e-3]]
    if len(line) < 2:
        return np.empty((0, 3, 3))
    way = np.diff(line[:, :2], axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    before, after = np.r_[way[:1], way], np.r_[way, way[-1:]]
    mean = before + after
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-6)
    longer = 1 / np.maximum((mean * after).sum(1), 0.5)  # so that it is as wide where it bends
    out = np.c_[-mean[:, 1] * longer, mean[:, 0] * longer, np.zeros(len(line))]
    return _quads(line + out * (aside + wide / 2), line + out * (aside - wide / 2))


def dashes(line: np.ndarray, on: float, off: float) -> Iterator[np.ndarray]:
    """The parts of a broken line. The map does not say where they begin, so it is in the middle of a gap."""
    long = _lengths(line)[-1]
    for start in np.arange(off / 2, long, on + off):
        yield _between(line, start, min(start + on, long))


def _clipped(outline: np.ndarray, value: np.ndarray, most: float) -> tuple[np.ndarray, np.ndarray]:
    """The part of an outline where a value of its corners is at most this."""
    out, values = [], []
    for i in range(len(outline)):
        a, b, u, v = outline[i - 1], outline[i], value[i - 1], value[i]
        if (u <= most) != (v <= most):
            t = (most - u) / (v - u)
            out.append(a + (b - a) * t)
            values.append(most)
        if v <= most:
            out.append(b)
            values.append(v)
    return np.array(out).reshape(-1, 3), np.array(values)


def zebra(outline: np.ndarray, bar: float = 0.6, gap: float = 0.6) -> Triangles:
    """The bars of a crossing. They lie along the way of the cars, which is across that of the people."""
    if np.allclose(outline[0], outline[-1]):
        outline = outline[:-1]
    flat = outline[:, :2] - outline[:, :2].mean(0)
    edges = np.roll(flat, -1, axis=0) - flat
    turns = np.arctan2(edges[:, 1], edges[:, 0])
    boxes = []
    for turn in turns:  # its longest side is that of the narrowest box around it
        axis = np.array([np.cos(turn), np.sin(turn)])
        long, wide = np.ptp(flat @ axis), np.ptp(flat @ [-axis[1], axis[0]])
        boxes.append((long * wide, tuple(axis if long >= wide else (-axis[1], axis[0])), max(long, wide)))
    _, axis, long = min(boxes)
    along = flat @ np.array(axis)
    along -= along.min()
    out = []
    spare = (long + gap) % (bar + gap) / 2
    for start in np.arange(spare, long, bar + gap):
        part, at = _clipped(outline, along, start + bar)
        if len(part) >= 3:
            part, _ = _clipped(part, -at, -start)
        out += [[part[0], part[i], part[i + 1]] for i in range(1, len(part) - 1)]
    return np.array(out).reshape(-1, 3, 3)


def _box(low: np.ndarray, high: np.ndarray) -> Triangles:
    """The sides and the top of an upright box."""
    x, y, z = zip(low, high, strict=True)
    ring = np.array([[x[0], y[0]], [x[1], y[0]], [x[1], y[1]], [x[0], y[1]], [x[0], y[0]]])
    foot, top = np.c_[ring, np.full(5, z[0])], np.c_[ring, np.full(5, z[1])]
    return np.concatenate([_quads(foot, top), [top[[0, 1, 2]], top[[0, 2, 3]]]])


# ------------------------------------------------------------ the map


def _paint(said: dict, line: np.ndarray) -> Iterator[tuple[str, Triangles]]:
    """A line on the road, piece by piece, as its colours and styles change along it."""
    colours, styles = (said.get(key) or [] for key in ("colors", "styles"))
    at, wide = _lengths(line), min(float(said.get("width") or 0.12), 0.2)
    start = 0
    for i in range(1, len(line)):
        here, after = (
            (str(colours[k]) if k < len(colours) else "", str(styles[k]) if k < len(styles) else "")
            for k in (start, i)
        )
        if i < len(line) - 1 and here == after:
            continue
        piece, start = _between(line, at[start], at[i]), i
        kind = "yellow" if here[0] == "YELLOW" else "white"
        if "VIRTUAL" in here[1] or "CURB" in here[1]:
            continue
        if "DASHED" in here[1]:
            on, off = (0.6, 1.8) if "SHORT" in here[1] else (3, 9)
            for dash in dashes(piece, on, off):
                yield kind, ribbon(dash, wide)
        elif "GROUP" in here[1] or "DOUBLE" in here[1]:
            yield kind, ribbon(piece, 0.1, 0.13)
            yield kind, ribbon(piece, 0.1, -0.13)
        else:
            yield kind, ribbon(piece, wide)


def drawn(kind: str, tar: bytes) -> Iterator[tuple[str, Triangles]]:
    """What the map has of a kind, as triangles."""
    for said, lines in labels(tar):
        if not all(len(line) > 1 for line in lines):
            continue
        if kind == "lanes" and len(lines) == 2:
            yield "lane", strip(*lines)
        elif kind == "lanelines":
            yield from _paint(said, lines[0])
        elif kind == "crosswalks":
            yield "crossing", zebra(lines[0])
        elif kind == "road_boundaries":
            yield "kerb", ribbon(lines[0], 0.16)
        elif kind == "wait_lines" and said.get("type") == "STOP" and not said.get("is_implicit"):
            yield "stop", ribbon(lines[0], 0.4)
        elif kind == "poles":
            foot, top = sorted(lines[0][[0, -1]], key=lambda p: p[2])
            yield "pole", _box(foot - [0.07, 0.07, 0], np.r_[foot[:2] + 0.07, top[2]])
        elif kind in ("traffic_signs", "traffic_lights"):
            middle, half = lines[0].mean(0), np.ptp(lines[0], axis=0) / 2
            stop = "STOP" in str(said.get("sign_class"))
            name = "light" if kind == "traffic_lights" else "stop sign" if stop else "sign"
            yield name, _box(middle - np.maximum(half, 0.06), middle + np.maximum(half, 0.06))


MAP = (
    "lanes",
    "crosswalks",
    "lanelines",
    "wait_lines",
    "road_boundaries",
    "poles",
    "traffic_signs",
    "traffic_lights",
)


# ------------------------------------------------------------ what the LiDAR measured


def still(sweep: lidar.Sweep, scene: Scene) -> np.ndarray:
    """The points of a sweep that lie on nothing that moves: x, y, z, how bright, and how far away."""
    frame, points = sweep.label - FRAMES * scene.chunk, sweep.points
    keep = np.ones(len(points), bool)
    for thing in scene.objects(frame):
        near = np.flatnonzero(np.abs(points - thing.pose[:3, 3]).max(1) < thing.size.max())
        local = (points[near] - thing.pose[:3, 3]) @ thing.pose[:3, :3]
        keep[near[(np.abs(local) < thing.size / 2 + 0.25).all(1)]] = False
    camera = scene.camera_pose(frame)
    ahead, right = ((points[:, :2] - camera[:2, 3]) @ camera[:2, k] for k in (2, 0))
    keep &= ~((ahead > _CAR[0, 0]) & (ahead < _CAR[0, 1]) & (np.abs(right) < _CAR[1, 1]))
    away = np.linalg.norm(points - sweep.origin, axis=1)
    return np.c_[points, sweep.bright, away][keep]


def lasting(
    points: np.ndarray, sweep: np.ndarray, way: np.ndarray, side: float = 0.4, least: int = 3
) -> np.ndarray:
    """Which points lie on something that stands still, although nothing has a label there. Close to the way of the
    car every wall and pole is hit in many sweeps, so whatever only one or two of them hit was passing through."""
    from scipy.spatial import cKDTree

    cells = np.floor((points - points.min(0)) / side).astype(np.int64)
    cubes = np.ravel_multi_index(cells.T, cells.max(0) + 1)
    seen = np.unique(cubes * (int(sweep.max()) + 1) + sweep) // (int(sweep.max()) + 1)
    names, times = np.unique(seen, return_counts=True)
    away, _ = cKDTree(way).query(points[:, :2])
    return (times[np.searchsorted(names, cubes)] >= min(least, sweep.max() + 1)) | (away > 22)


def thin(points: np.ndarray, spacing: float) -> np.ndarray:
    """The indices of one point in each cube of this size."""
    cells = np.floor((points - points.min(0)) / spacing).astype(np.int64)
    return np.unique(np.ravel_multi_index(cells.T, cells.max(0) + 1), return_index=True)[1]


def ground(points: np.ndarray, low: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """How high the ground is, in cells of a metre: the lowest points, without what lies deeper by mistake."""
    from scipy import ndimage

    cells = np.floor((points[:, :2] - low) / CELL).astype(int)
    inside = ((cells >= 0) & (cells < shape)).all(1)
    index = np.ravel_multi_index(cells[inside].T, shape)
    order = np.lexsort((points[inside, 2], index))
    first = np.flatnonzero(np.r_[True, np.diff(index[order]) > 0])
    count = np.diff(np.r_[first, len(order)])
    heights = np.full(shape, np.nan)
    heights.flat[index[order][first]] = points[inside, 2][order][first + count // 20]
    known = ndimage.distance_transform_edt(np.isnan(heights), return_distances=False, return_indices=True)
    heights = ndimage.median_filter(heights[tuple(known)], 9, mode="nearest")
    return ndimage.gaussian_filter(heights, 1.5, mode="nearest")


def _over(points: np.ndarray, heights: np.ndarray, low: np.ndarray) -> np.ndarray:
    """How high points are over the ground."""
    from scipy import ndimage

    at = (points[:, :2] - low).T / CELL - 0.5
    return points[:, 2] - ndimage.map_coordinates(heights, at, order=1, mode="nearest")


def road(points: np.ndarray, low: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The ground as the LiDAR saw it, `FINE` pixels to a metre: how bright, and how surely that is known, from 0
    to 1. The closest looks count most, and small gaps are filled from what is around them."""
    from scipy import ndimage

    size = tuple(int(n * CELL * FINE) for n in shape)
    cells = np.floor((points[:, :2] - low) * FINE).astype(int)
    inside = ((cells >= 0) & (cells < size)).all(1)
    index = np.ravel_multi_index(cells[inside].T, size)
    weight = 1 / (4 + points[inside, 4]) ** 2
    bright = np.sqrt(points[inside, 3].clip(0, 1))
    total = np.prod(size)
    known = np.bincount(index, weight, total).reshape(size)
    sums = np.bincount(index, weight * bright, total).reshape(size)
    value, sure = np.zeros(size), np.zeros(size)
    for blur in (0.6, 1.4, 3.0):
        near = ndimage.gaussian_filter(known, blur, mode="constant")
        here = ndimage.gaussian_filter(sums, blur, mode="constant") / np.maximum(near, 1e-12)
        much = near / (near + 3e-4)
        value, sure = value + (1 - sure) * much * here, sure + (1 - sure) * much
    return np.stack([value / np.maximum(sure, 1e-6), sure], -1)


# ------------------------------------------------------------ both together


def write(scene: Scene, store: cosmos.Store, sweeps: Iterable[np.ndarray], out: Path) -> dict:
    """The files of the chart, and what the viewer has to know of them. The sweeps are the output of `still`."""
    from PIL import Image

    way = np.array([scene.camera_pose(frame)[:3, 3] for frame in range(FRAMES)])
    low = np.floor(way[:, :2].min(0) - AROUND)
    shape = tuple(np.ceil((way[:, :2].max(0) + AROUND - low) / CELL).astype(int))

    def close(places: np.ndarray) -> np.ndarray:
        """Which of these are within the chart."""
        steps = way[:: FRAMES // 12, :2]
        return np.min([np.linalg.norm(places[..., :2] - p, axis=-1) for p in steps], axis=0) < AROUND

    kept = [points[close(points)] for points in sweeps]
    points = np.concatenate(kept)
    points = points[lasting(points[:, :3], np.repeat(np.arange(len(kept)), list(map(len, kept))), way[:, :2])]
    heights = ground(points, low, shape)
    over = _over(points, heights, low)
    flat = np.abs(over) < _FLOOR
    picture = road(points[flat], low, shape)
    levels = np.round(picture.clip(0, 1) * 255).astype(np.uint8)
    pixels = np.dstack([levels[..., 0]] * 3 + [levels[..., 1]])
    Image.fromarray(pixels.transpose(1, 0, 2)).save(out / "road.webp", quality=72, alpha_quality=60, method=6)
    beside = np.flatnonzero((over > _FLOOR) & (over < 25))
    beside = beside[thin(points[beside, :3], SPACING)]

    shapes: dict[str, list[Triangles]] = {}
    for kind in MAP:
        for name, triangles in drawn(kind, store.label(f"3d_{kind}", scene.clip)):
            shapes.setdefault(name, []).append(triangles[close(triangles.mean(1))])
    corners = np.concatenate([np.concatenate(s).reshape(-1, 3) for s in shapes.values()])
    kinds = np.concatenate([np.full(3 * sum(map(len, s)), KINDS.index(name)) for name, s in shapes.items()])
    every = np.concatenate([corners, points[beside, :3]])
    base = np.r_[every.min(0)[:2], min(every[:, 2].min(), heights.min())]
    step = float((every.max(0) - base).max() / 65535)
    packed = np.empty(len(every), _CORNER)
    packed["place"] = np.round((every - base) / step)
    packed["kind"] = np.r_[kinds, np.round(np.sqrt(points[beside, 3].clip(0, 1)) * 255)]
    packed["high"] = np.r_[np.zeros(len(corners)), np.round(over[beside] * 10).clip(0, 255)]
    with (out / "map.bin").open("wb") as file:
        file.write(packed.tobytes())
        file.write(np.round((heights - base[2]) / step).astype("<u2").T.tobytes())
    return {
        "corners": {name: 3 * sum(map(len, s)) for name, s in shapes.items()},
        "points": len(beside),
        "low": base.tolist(),
        "step": step,
        "ground": {"low": low.tolist(), "cell": CELL, "size": list(map(int, shape))},
    }
