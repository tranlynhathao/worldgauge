"""One stretch of road for the viewer on the web: its road users, the videos and the verdicts.

`stage.json` describes it. `points.bin` holds the LiDAR points on the road users, eight bytes each: x, y, z as
16-bit steps in the frame of the box, the object they belong to and how bright they are. `poses.bin` holds a 3 x 4
matrix of 32-bit floats for the camera and then for every object, frame by frame, with NaN where there is no label.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from worldgauge import chart, cosmos, detect, lidar
from worldgauge.check import PEOPLE
from worldgauge.scene import FRAMES, HEIGHT, WIDTH, Lens, Scene

RATE = 24  # frames a second
_ANGLES = 512  # steps in the table from angles to pixels
_POINT = np.dtype([("place", "<u2", 3), ("object", "u1"), ("bright", "u1")])
_HIGH = 240  # pixels, of each picture in the row that shows a road user in every weather


def _cloud(scene: Scene, ids: list[str], sweeps: Sequence[lidar.Sweep]) -> tuple[np.ndarray, dict, dict]:
    """What the LiDAR measured on each object, and how freely it could see it."""
    own, free = {i: [] for i in range(1, len(ids) + 1)}, {}
    for sweep in sweeps:
        for thing in scene.objects(sweep.label - FRAMES * scene.chunk):
            if thing.id not in ids:
                continue
            local = (sweep.points - thing.pose[:3, 3]) @ thing.pose[:3, :3]
            inside = (np.abs(local) < thing.size / 2 + 0.08).all(1) & (local[:, 2] > 0.06 - thing.size[2] / 2)
            if (seen := lidar.beams(sweep, thing)).towards >= 15:
                free.setdefault(thing.id, []).append(seen.free)
            own[ids.index(thing.id) + 1].append(np.c_[local[inside], sweep.bright[inside]])
    rng = np.random.default_rng(0)
    whole = {i: np.concatenate(pieces) for i, pieces in own.items() if any(map(len, pieces))}
    if not whole:
        return np.empty(0, _POINT), {"count": 0, "low": [0, 0, 0], "step": 1}, free
    thinned = [(i, p[rng.permutation(chart.thin(p[:, :3], 0.06))[:4000]]) for i, p in whole.items()]
    index = np.concatenate([np.full(len(p), i) for i, p in thinned])
    points = np.concatenate([p for _, p in thinned])
    low, high = points[:, :3].min(0), points[:, :3].max(0)
    step = float((high - low).max() / 65535)
    cloud = np.empty(len(points), _POINT)
    cloud["place"] = np.round((points[:, :3] - low) / step)
    cloud["object"] = index
    cloud["bright"] = np.round(np.sqrt(points[:, 3].clip(0, 1)) * 255)
    return cloud, {"count": len(cloud), "low": low.tolist(), "step": step}, free


def table(lens: Lens) -> dict:
    """The lens as a table: `radius[i]` is how far from the centre a ray `i` steps off the axis lands."""
    camera = lens.camera()

    def radius(angles: np.ndarray) -> np.ndarray:
        pixels = camera.project(np.c_[np.sin(angles), np.zeros_like(angles), np.cos(angles)])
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


# How far the way of the car goes on after the last frame. The viewer draws the car ahead of the camera that filmed.
ONWARD = 12.0


def _poses(scene: Scene, ids: list[str]) -> np.ndarray:
    poses = np.full((len(ids) + 1, FRAMES, 3, 4), np.nan, "<f4")
    for frame in range(FRAMES):
        poses[0, frame] = scene.camera_pose(frame)[:3]
        for thing in scene.objects(frame):
            if thing.id in ids:
                poses[ids.index(thing.id) + 1, frame] = thing.pose[:3]
    return poses


def film(pictures: Iterable, out: Path, *, quality: int = 25) -> None:
    """A video of pictures or of another video's frames, with a full one every half second to jump to. It is small,
    unless a lower number asks for a better one."""
    import av

    with av.open(str(out), "w", options={"movflags": "+faststart"}) as new:
        options = {"crf": str(quality), "preset": "medium", "bf": "0"}
        stream = new.add_stream("libx264", rate=RATE, width=WIDTH, height=HEIGHT, options=options)
        stream.codec_context.pix_fmt, stream.codec_context.gop_size = "yuv420p", RATE // 2
        for i, picture in enumerate(pictures):
            if isinstance(picture, np.ndarray):
                picture = av.VideoFrame.from_ndarray(picture, "rgb24")
            plain = picture.reformat(format="yuv420p")
            plain.pts, plain.time_base = i, stream.codec_context.time_base
            new.mux(stream.encode(plain))
        new.mux(stream.encode())


def _smaller(video: Path, out: Path) -> None:
    """The same video at a fifth of the size."""
    import av

    with av.open(str(video)) as old:
        film(old.decode(video=0), out)


def moment(scene: Scene, key: str, said: Iterable[Mapping]) -> tuple[int, np.ndarray, np.ndarray]:
    """The frame that shows best what became of a road user in every weather: most of the verdicts hold in it, and
    they are large. Then where the camera should see them, and which part of the pictures to show, with room for
    whoever was found for them. Both are left, top, right and bottom."""
    looks = [
        (row["state"], {at: (there, box) for (at, there), box in zip(row["looks"], row["boxes"], strict=True)})
        for row in said
    ]
    outlines = {frame: scene.look(frame)[key].outline for frame in sorted({f for _, some in looks for f in some})}
    tallest = max(box[3] - box[1] for box in outlines.values())
    means = {"drawn": True, "missing": False}

    def shows(frame: int) -> float:
        left, top, right, bottom = outlines[frame]
        holds = sum(some[frame][0] is means[state] for state, some in looks if state in means and frame in some)
        whole = left >= 0 and top >= 0 and right <= WIDTH and bottom <= HEIGHT
        return holds + (bottom - top) / tallest + whole / 2

    frame = max(outlines, key=shows)
    outline = outlines[frame]
    found = [np.array(some[frame][1]) for _, some in looks if frame in some and some[frame][1]]
    every = np.array([outline, *(outline + (outline[3] - outline[1]) * box for box in found)])
    low, high = every[:, :2].min(0), every[:, 2:].max(0)
    shape = 0.5 if scene.kinds[key] in PEOPLE else 1.0  # how wide for its height
    tall = min(max(1.25 * (high[1] - low[1]), 1.2 * (high[0] - low[0]) / shape), HEIGHT)
    size = np.array([shape * tall, tall])
    corner = ((low + high - size) / 2).clip(0, np.array([WIDTH, HEIGHT]) - size)
    return frame, outline, np.r_[corner, corner + size]


def _moments(
    scene: Scene, videos: Sequence[Path], asked: Mapping[str, Mapping[str, Mapping]], ids: list[str], out: Path
) -> dict[str, dict]:
    """A row of pictures for every road user who was asked about: one moment in all the videos, side by side."""
    from PIL import Image

    best = {key: moment(scene, key, said.values()) for key, said in asked.items() if key in ids}
    wide = {key: round(_HIGH * (part[2] - part[0]) / (part[3] - part[1])) for key, (_, _, part) in best.items()}
    rows = {key: Image.new("RGB", (len(videos) * wide[key], _HIGH)) for key in best}
    for i, video in enumerate(videos):
        for at, picture in detect.frames(video, {frame for frame, _, _ in best.values()}):
            for key, (frame, _, part) in best.items():
                if frame == at:
                    size = wide[key], _HIGH
                    tile = Image.fromarray(picture).resize(size, Image.Resampling.LANCZOS, box=tuple(part))
                    rows[key].paste(tile, (i * wide[key], 0))
    for key, row in rows.items():
        row.save(out / f"{ids.index(key)}.webp", quality=80, method=6)
    return {
        key: {
            "frame": frame,
            "wide": round(wide[key] / _HIGH, 4),
            "high": round(float(outline[3] - outline[1])),
            "box": ((outline - np.tile(part[:2], 2)) / np.tile(part[2:] - part[:2], 2)).round(4).tolist(),
        }
        for key, (frame, outline, part) in best.items()
    }


def write(
    scene: Scene,
    store: cosmos.Store,
    videos: Mapping[cosmos.Video, Path],
    findings: Iterable[Mapping],
    out: Path,
    *,
    every: int = 6,
) -> list[str]:
    """Everything the viewer needs to show this stretch, from its videos and the output of `judge`. Gives the
    names of the objects in the order in which the viewer has them."""
    out.mkdir(parents=True, exist_ok=True)
    kinds, near = {}, {}
    for frame in range(0, FRAMES, 5):
        eye = scene.camera_pose(frame)[:3, 3]
        for thing in scene.objects(frame):
            away = float(np.linalg.norm(thing.pose[:3, 3] - eye))
            kinds[thing.id], near[thing.id] = thing, min(away, near.get(thing.id, np.inf))
    ids = [key for key in sorted(near, key=near.get) if near[key] < lidar.FAR][:255]
    _poses(scene, ids).tofile(out / "poses.bin")
    asked: dict[str, dict] = {}
    for row in findings:
        if "object" in row and (row["clip"], row["chunk"]) == (scene.clip, scene.chunk):
            kept = {
                k: row[k] for k in ("state", "looks", "boxes", "shift", "rival", "pasted") if row[k] is not None
            }
            asked.setdefault(row["object"], {})[row["weather"]] = kept
    weathers = sorted(video.weather for video in videos)
    with ThreadPoolExecutor(3) as pool:  # the points come over the network while the videos are made
        measured = pool.submit(lidar.along, scene, every)
        list(pool.map(lambda v: _smaller(videos[v], out / f"{v.weather}.mp4"), videos))
        sweeps = measured.result()
    moments = _moments(scene, [videos[v] for v in sorted(videos, key=lambda v: v.weather)], asked, ids, out)
    cloud, points, free = _cloud(scene, ids, sweeps)
    cloud.tofile(out / "points.bin")
    plan = chart.write(scene, store, [lidar.still(sweep, scene) for sweep in sweeps], out)
    objects = [
        {
            "id": key,
            "kind": kinds[key].kind,
            "size": kinds[key].size.round(3).tolist(),
            "near": round(near[key], 1),
        }
        | ({"free": round(float(np.median(free[key])), 2)} if key in free else {})
        | ({"asked": asked[key], "moment": moments[key]} if key in asked else {})
        for key in ids
    ]
    stage = {"clip": scene.clip, "chunk": scene.chunk, "frames": FRAMES, "rate": RATE, "size": [WIDTH, HEIGHT]}
    stage |= {"weathers": weathers, "lens": table(scene.lens), "points": points, "map": plan, "objects": objects}
    ways = scene.onward(ONWARD)
    stage["onward"] = np.c_[ways[:, :3, 3], np.arctan2(ways[:, 1, 2], ways[:, 0, 2])].round(3).tolist()
    (out / "stage.json").write_text(json.dumps(stage))
    return ids
