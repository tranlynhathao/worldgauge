"""One stretch of road for the viewer on the web: its road users, the videos and the verdicts.

`stage.json` describes it. `points.bin` holds the LiDAR points on the road users, eight bytes each: x, y, z as
16-bit steps in the frame of the box, the object they belong to and how bright they are. `poses.bin` holds a 3 x 4
matrix of 32-bit floats for the camera and then for every object, frame by frame, with NaN where there is no label.
`N.webp` shows one moment of a road user who was asked about, in a row of pictures: what the LiDAR of the drive
measured there, the plan of the scene that Cosmos was given, and what it made of it in each weather.
"""

from __future__ import annotations

import json
from collections.abc import Container, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from worldgauge import chart, cosmos, detect, lidar
from worldgauge.check import PEOPLE
from worldgauge.scene import FRAMES, HEIGHT, WIDTH, Lens, Object, Scene

RATE = 24  # frames a second
_ANGLES = 512  # steps in the table from angles to pixels
_POINT = np.dtype([("place", "<u2", 3), ("object", "u1"), ("bright", "u1")])
_HIGH = 480  # pixels, of each picture in the row that shows a road user
_FINE = {True: ((0.04, 8000), (0.012, 1500)), False: ((0.08, 2000), (0.04, 300))}  # metres apart, and how many
_DOT = 0.022  # metres, half of how wide a point of the LiDAR is drawn
_NIGHT, _REST, _OWN = (11, 13, 16), (88, 104, 128), (255, 250, 238)  # the colours of what it measured


@dataclass
class Measured:
    """What the LiDAR measured on the road users: the points, what `stage.json` says of them, how freely it could
    see each, and how often it hit them in the sweep of each frame that has one."""

    cloud: np.ndarray
    about: dict
    free: dict[str, float]
    hits: dict[str, dict[int, int]]


def _on(points: np.ndarray, thing: Object) -> tuple[np.ndarray, np.ndarray]:
    """Points in the frame of an object's box, and which of them lie on it and not on the road below."""
    local = (points - thing.pose[:3, 3]) @ thing.pose[:3, :3]
    return local, (np.abs(local) < thing.size / 2 + 0.08).all(1) & (local[:, 2] > 0.06 - thing.size[2] / 2)


def _cloud(scene: Scene, ids: list[str], sweeps: Sequence[lidar.Sweep], asked: Container[str]) -> Measured:
    """The points on people are kept sweep by sweep, as their arms and legs move. Those on all else are joined.
    Whoever is asked about is shown more finely."""
    own: dict[tuple[int, int], list[np.ndarray]] = {}
    free, hits = {}, {}
    for sweep in sweeps:
        frame = sweep.label - FRAMES * scene.chunk
        for thing in scene.objects(frame):
            if thing.id not in ids:
                continue
            local, inside = _on(sweep.points, thing)
            if (seen := lidar.beams(sweep, thing)).towards >= 15:
                free.setdefault(thing.id, []).append(seen.free)
            hits.setdefault(thing.id, {})[frame] = int(inside.sum())
            part = ids.index(thing.id) + 1, frame if thing.kind in PEOPLE else -1
            own.setdefault(part, []).append(np.c_[local[inside], sweep.bright[inside]])
    free = {key: float(np.median(shares)) for key, shares in free.items()}
    rng = np.random.default_rng(0)
    whole = {part: np.concatenate(pieces) for part, pieces in sorted(own.items()) if any(map(len, pieces))}
    if not whole:
        about = {"count": 0, "low": [0, 0, 0], "step": 1, "parts": []}
        return Measured(np.empty(0, _POINT), about, free, hits)
    kept = {}
    for (row, frame), p in whole.items():
        fine = ids[row - 1] in asked
        spacing, most = _FINE[fine][frame >= 0]
        kept[row, frame] = p[rng.permutation(chart.thin(p[:, :3], spacing))[:most]]
    index = np.concatenate([np.full(len(p), row) for (row, _), p in kept.items()])
    points = np.concatenate(list(kept.values()))
    low, high = points[:, :3].min(0), points[:, :3].max(0)
    step = float((high - low).max() / 65535)
    cloud = np.empty(len(points), _POINT)
    cloud["place"] = np.round((points[:, :3] - low) / step)
    cloud["object"] = index
    cloud["bright"] = np.round(np.sqrt(points[:, 3].clip(0, 1)) * 255)
    parts = [[row, frame, len(p)] for (row, frame), p in kept.items()]
    return Measured(cloud, {"count": len(cloud), "low": low.tolist(), "step": step, "parts": parts}, free, hits)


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


# How far the way of the car goes on after the last frame, as the viewer draws it ahead of the camera that filmed.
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


def portrait(scene: Scene, sweeps: Iterable[lidar.Sweep], key: str, frame: int, part: np.ndarray):
    """What the LiDAR measured around a road user within a sixth of a second of a frame, as the camera would have
    seen it: they are bright, and all else is dim."""
    from PIL import Image, ImageDraw

    pose, now = scene.camera_pose(frame), {thing.id: thing for thing in scene.objects(frame)}
    camera, middle, room = scene.camera, (part[:2] + part[2:]) / 2, part[2:] - part[:2]

    def seen(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        local = (points - pose[:3, 3]) @ pose[:3, :3]
        return camera.project(local), np.linalg.norm(local, axis=1)

    kept = []
    for sweep in sweeps:
        at = sweep.label - FRAMES * scene.chunk
        if abs(at - frame) > RATE // 6:
            continue
        near = np.flatnonzero((np.abs(seen(sweep.points)[0] - middle) < room).all(1))
        points, own, left = sweep.points[near], np.zeros(len(near), bool), np.ones(len(near), bool)
        moved = points.copy()
        for thing in scene.objects(at):  # whoever moved since goes to where they are now
            local, on = _on(points, thing)
            if thing.id in now:
                moved[on] = local[on] @ now[thing.id].pose[:3, :3].T + now[thing.id].pose[:3, 3]
            else:
                left &= ~on
            own |= on & (thing.id == key)
        kept.append(np.c_[moved, np.sqrt(sweep.bright[near].clip(0, 1)), own][left])
    scale = 2 * _HIGH / room[1]  # drawn twice as large, for smooth edges
    picture = Image.new("RGB", (round(scale * room[0]), 2 * _HIGH), _NIGHT)
    draw, every = ImageDraw.Draw(picture), np.concatenate(kept or [np.empty((0, 5))])
    place, far = seen(every[:, :3])
    across = np.ptp(camera.project(np.array([[0, 0, 1.0], [_DOT, 0, 1.0]]))[:, 0])
    order = np.argsort(-far)
    rows = np.c_[(place - part[:2]) * scale, (across * scale / far).clip(2.5, 14), far, every[:, 3:]][order]
    own, before = rows[:, 5] > 0, far[every[:, 4] > 0].min(initial=np.inf) - 0.3

    def dots(some: np.ndarray, colour: Sequence[int], rim: float = 0) -> None:
        for x, y, wide, _, bright, _ in rows[some].tolist():
            fill = _NIGHT if rim else tuple(min(int(c * (0.45 + 0.75 * bright)), 255) for c in colour)
            draw.ellipse((x - wide - rim, y - wide - rim, x + wide + rim, y + wide + rim), fill=fill)

    dots(~own & (rows[:, 3] >= before), _REST)
    dots(own, _OWN, rim=5)
    dots(own, _OWN)
    dots(~own & (rows[:, 3] < before), _REST)
    return picture.resize((picture.width // 2, _HIGH), Image.Resampling.LANCZOS)


def _moments(
    scene: Scene,
    sweeps: Sequence[lidar.Sweep],
    videos: Sequence[Path],
    asked: Mapping[str, Mapping[str, Mapping]],
    ids: list[str],
    out: Path,
) -> dict[str, dict]:
    """A row of pictures for every road user who was asked about, all of one moment: what the LiDAR measured, and
    then the same part of each video, of which the first is the plan that the others were made from."""
    from PIL import Image

    best = {key: moment(scene, key, said.values()) for key, said in asked.items() if key in ids}
    wide = {key: round(_HIGH * (part[2] - part[0]) / (part[3] - part[1])) for key, (_, _, part) in best.items()}
    rows = {key: Image.new("RGB", ((1 + len(videos)) * wide[key], _HIGH)) for key in best}
    for key, (frame, _, part) in best.items():
        rows[key].paste(portrait(scene, sweeps, key, frame, part), (0, 0))
    for i, video in enumerate(videos, 1):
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
    plan: Path,
    findings: Iterable[Mapping],
    out: Path,
) -> list[str]:
    """Everything the viewer needs to show this stretch, from its videos, the plan they were made from and the
    output of `judge`. Gives the names of the objects in the order in which the viewer has them."""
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
        measured = pool.submit(lidar.along, scene, lidar.EVERY)
        list(pool.map(lambda v: _smaller(videos[v], out / f"{v.weather}.mp4"), videos))
        sweeps = measured.result()
    shown = [plan, *(videos[v] for v in sorted(videos, key=lambda v: v.weather))]
    moments = _moments(scene, sweeps, shown, asked, ids, out)
    measured = _cloud(scene, ids, sweeps, asked)
    measured.cloud.tofile(out / "points.bin")
    for key, one in moments.items():  # how often the LiDAR hit them in the sweep closest to the moment
        hits = measured.hits.get(key, {-1: 0})
        one["hits"] = hits[min(hits, key=lambda frame: abs(frame - one["frame"]))]
    street = chart.write(scene, store, [lidar.still(sweep, scene) for sweep in sweeps[::2]], out)
    objects = [
        {
            "id": key,
            "kind": kinds[key].kind,
            "size": kinds[key].size.round(3).tolist(),
            "near": round(near[key], 1),
        }
        | ({"free": round(measured.free[key], 2)} if key in measured.free else {})
        | ({"asked": asked[key], "moment": moments[key]} if key in asked else {})
        for key in ids
    ]
    stage = {"clip": scene.clip, "chunk": scene.chunk, "frames": FRAMES, "rate": RATE, "size": [WIDTH, HEIGHT]}
    stage |= {"weathers": weathers, "lens": table(scene.lens), "points": measured.about, "map": street}
    stage["objects"] = objects
    ways = scene.onward(ONWARD)
    stage["onward"] = np.c_[ways[:, :3, 3], np.arctan2(ways[:, 1, 2], ways[:, 0, 2])].round(3).tolist()
    (out / "stage.json").write_text(json.dumps(stage))
    return ids
