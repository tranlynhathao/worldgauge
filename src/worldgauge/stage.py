"""One stretch of road for the viewer on the web: the street in 3D, its objects, the videos and the verdicts.

`stage.json` describes it. `points.bin` holds the LiDAR points, eight bytes each: x, y, z as 16-bit steps, the
object they belong to (0 is the street) and how bright they are. `poses.bin` holds a 3 x 4 matrix of 32-bit floats
for the camera and then for every object, frame by frame, with NaN where an object has no label.
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from worldgauge import cosmos
from worldgauge.archive import RemoteFile
from worldgauge.scene import FRAMES, HEIGHT, WIDTH, Scene

RATE = 24  # frames a second
_NEAR, _FAR = 2.6, 80.0  # metres from the sensor: closer ones lie on the car itself
_ANGLES = 512  # steps in the table from angles to pixels
_POINT = np.dtype([("place", "<u2", 3), ("object", "u1"), ("bright", "u1")])


def sweeps(clip: str, wanted: Iterable[int]) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """The LiDAR's points in the world and their brightness, at some of the labels' frames."""
    file, left, at = RemoteFile([f"{cosmos.ROOT}/lidar_raw/{clip}.tar"], connections=4), set(wanted), 0
    while left and at < file.size:
        header = tarfile.TarInfo.frombuf(file.read(at, 512), "utf-8", "strict")
        if header.isfile() and (frame := int(header.name.split(".")[1])) in left:
            with np.load(io.BytesIO(file.read(at + 512, header.size)), allow_pickle=False) as sweep:
                points, bright, pose = sweep["xyz"], sweep["intensity"], sweep["lidar_to_world"]
            away = np.linalg.norm(points, axis=1)
            keep = (away > _NEAR) & (away < _FAR)
            yield frame, points[keep] @ pose[:3, :3].T + pose[:3, 3], bright[keep]
            left.discard(frame)
        at += 512 + -(-header.size // 512) * 512
    if left:
        raise ValueError(f"{clip} has no LiDAR at frame {min(left)}")


def _thin(points: np.ndarray, spacing: float) -> np.ndarray:
    """The indices of one point in each cube of this size."""
    cells = np.floor((points - points.min(0)) / spacing).astype(np.int64)
    across = cells.max(0) + 1
    return np.unique((cells[:, 0] * across[1] + cells[:, 1]) * across[2] + cells[:, 2], return_index=True)[1]


def _thin_street(points: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Fine where the car drives and coarser further away, where the points are seen from afar."""
    away = np.min([np.linalg.norm(points[:, :2] - eye[:2], axis=1) for eye in path], axis=0)
    kept = []
    for near, far, spacing in ((0, 14, 0.07), (14, 28, 0.11), (28, 50, 0.18), (50, np.inf, 0.3)):
        ring = np.flatnonzero((away >= near) & (away < far))
        if len(ring):
            kept.append(ring[_thin(points[ring, :3], spacing)])
    return np.concatenate(kept)


def _cloud(scene: Scene, ids: list[str], every: int, most: int) -> tuple[np.ndarray, dict]:
    """The street in the world's frame, and each object's points in its own."""
    start = FRAMES * scene.chunk
    first = -(-start // 3) * 3  # there is a sweep at every third label
    street, own = [], {i: [] for i in range(1, len(ids) + 1)}
    for label, points, bright in sweeps(scene.clip, range(first, start + FRAMES, every)):
        free = np.ones(len(points), bool)
        for thing in scene.objects(label - start):
            local = (points - thing.pose[:3, 3]) @ thing.pose[:3, :3]
            inside = (np.abs(local) < thing.size / 2 + 0.08).all(1) & (local[:, 2] > 0.06 - thing.size[2] / 2)
            free &= ~inside
            if thing.id in ids and inside.any():
                own[ids.index(thing.id) + 1].append(np.c_[local[inside], bright[inside]])
        street.append(np.c_[points[free], bright[free]])
    rng = np.random.default_rng(0)
    path = np.stack([scene.camera_pose(frame)[:3, 3] for frame in range(0, FRAMES, 12)])
    whole = np.concatenate(street)
    thinned = [(0, whole[_thin_street(whole, path)])]
    for i, pieces in own.items():
        if pieces:
            thing = np.concatenate(pieces)
            thinned.append((i, thing[rng.permutation(_thin(thing[:, :3], 0.06))[:4000]]))
    index = np.concatenate([np.full(len(p), i) for i, p in thinned])
    points = np.concatenate([p for _, p in thinned])
    # In a random order, so that a slow device can draw the first part of them only. Objects are never cut.
    order = rng.permutation(len(points))
    order = np.r_[order[index[order] > 0], order[index[order] == 0]][:most]
    index, points = index[order], points[order]
    low, high = points[:, :3].min(0), points[:, :3].max(0)
    step = float((high - low).max() / 65535)
    cloud = np.empty(len(points), _POINT)
    cloud["place"] = np.round((points[:, :3] - low) / step)
    cloud["object"] = index
    cloud["bright"] = np.round(np.sqrt(points[:, 3].clip(0, 1)) * 255)
    print(f"{len(whole)} points of the street, {len(thinned[0][1])} after thinning", file=sys.stderr)
    return cloud, {"count": len(cloud), "objects": int((index > 0).sum()), "low": low.tolist(), "step": step}


def _lens(scene: Scene) -> dict:
    """The camera as a table: `radius[i]` is how far from the centre a ray `i` steps off the axis lands."""
    lens = scene.lens

    def radius(angles: np.ndarray) -> np.ndarray:
        pixels = scene.camera.project(np.c_[np.sin(angles), np.zeros_like(angles), np.cos(angles)])
        return ((pixels[:, 0] + lens.cropped[0]) / lens.scale - lens.centre[0]) / lens.skew[0]

    covered = np.linspace(0, np.pi, 20_001)
    most = float(covered[np.flatnonzero(~np.isnan(radius(covered)))[-1]])
    return {
        "centre": lens.centre,
        "skew": lens.skew,
        "scale": lens.scale,
        "cropped": lens.cropped,
        "most": most,
        "radius": [round(float(r), 3) for r in radius(np.linspace(0, most, _ANGLES + 1))],
    }


def _poses(scene: Scene, ids: list[str]) -> np.ndarray:
    poses = np.full((len(ids) + 1, FRAMES, 3, 4), np.nan, "<f4")
    for frame in range(FRAMES):
        poses[0, frame] = scene.camera_pose(frame)[:3]
        for thing in scene.objects(frame):
            if thing.id in ids:
                poses[ids.index(thing.id) + 1, frame] = thing.pose[:3]
    return poses


def _smaller(video: Path, out: Path) -> None:
    """The same video at a fifth of the size, with a full picture every half second to jump to."""
    import av

    with av.open(str(video)) as old, av.open(str(out), "w", options={"movflags": "+faststart"}) as new:
        options = {"crf": "25", "preset": "medium", "bf": "0"}
        stream = new.add_stream("libx264", rate=RATE, width=WIDTH, height=HEIGHT, options=options)
        stream.pix_fmt, stream.gop_size = "yuv420p", RATE // 2
        for i, frame in enumerate(old.decode(video=0)):
            plain = frame.reformat(format="yuv420p")
            plain.pts, plain.time_base = i, stream.codec_context.time_base
            new.mux(stream.encode(plain))
        new.mux(stream.encode())


def write(
    scene: Scene,
    videos: Mapping[cosmos.Video, Path],
    findings: Iterable[Mapping],
    out: Path,
    *,
    every: int = 6,
    most: int = 700_000,
) -> None:
    """Everything the viewer needs to show this stretch, from its videos and the output of `judge`."""
    out.mkdir(parents=True, exist_ok=True)
    kinds, near = {}, {}
    for frame in range(0, FRAMES, 5):
        eye = scene.camera_pose(frame)[:3, 3]
        for thing in scene.objects(frame):
            away = float(np.linalg.norm(thing.pose[:3, 3] - eye))
            kinds[thing.id], near[thing.id] = thing, min(away, near.get(thing.id, np.inf))
    ids = [key for key in sorted(near, key=near.get) if near[key] < _FAR][:255]
    _poses(scene, ids).tofile(out / "poses.bin")
    asked: dict[str, dict] = {}
    for row in findings:
        if "object" in row and (row["clip"], row["chunk"]) == (scene.clip, scene.chunk):
            asked.setdefault(row["object"], {})[row["weather"]] = {k: row[k] for k in ("drawn", "looks", "shift")}
    objects = [
        {
            "id": key,
            "kind": kinds[key].kind,
            "size": kinds[key].size.round(3).tolist(),
            "near": round(near[key], 1),
        }
        | ({"asked": asked[key]} if key in asked else {})
        for key in ids
    ]
    weathers = sorted(video.weather for video in videos)
    with ThreadPoolExecutor(3) as pool:  # the points come over the network while the videos are made
        clouds = pool.submit(_cloud, scene, ids, every, most)
        list(pool.map(lambda v: _smaller(videos[v], out / f"{v.weather}.mp4"), videos))
        cloud, points = clouds.result()
    cloud.tofile(out / "points.bin")
    stage = {"clip": scene.clip, "chunk": scene.chunk, "frames": FRAMES, "rate": RATE, "size": [WIDTH, HEIGHT]}
    stage |= {"weathers": weathers, "lens": _lens(scene), "points": points, "objects": objects}
    (out / "stage.json").write_text(json.dumps(stage))
