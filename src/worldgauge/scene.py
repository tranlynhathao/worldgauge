"""The 3D scene a video was generated from: its objects, and the camera that films them."""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from worldgauge import _core

FRAMES = 121  # in one video
WIDTH, HEIGHT = 1280, 704
CAMERA = "camera_front_wide_120fov"
WEATHERS = ("Foggy", "Golden_hour", "Morning", "Night", "Rainy", "Snowy", "Sunny")


@dataclass(frozen=True, slots=True)
class Object:
    id: str
    kind: str
    moving: bool
    size: np.ndarray  # length, width, height in metres
    pose: np.ndarray  # 4 x 4, from the object to the world


@dataclass(frozen=True, slots=True)
class Sight:
    """What the camera should see of an object, if only the other objects can hide it."""

    outline: np.ndarray | None  # left, top, right, bottom around the whole box; None if it leaves the lens
    area: float  # pixels of the picture that the box covers
    visible: float  # the share of them that no other object hides
    seen: np.ndarray  # around the visible part
    distance: float  # to the nearest visible point, in metres


def _unpack(tar: bytes) -> dict[str, bytes]:
    """The files of one clip by the last parts of their names: `000000.pose.camera_front_wide_120fov.npy`."""
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        return {m.name.partition(".")[2]: t.extractfile(m).read() for m in t if m.isfile()}


@dataclass(frozen=True, slots=True)
class Lens:
    """The camera of the generated videos: scaled to 1280 pixels across, then cut to 704 lines."""

    centre: tuple[float, float]
    angle: tuple[float, ...]
    skew: tuple[float, float, float]
    calibrated: tuple[float, float]
    scale: float
    cropped: tuple[float, float]

    @classmethod
    def of(cls, intrinsics: np.ndarray) -> Lens:
        cx, cy, width, height, *rest = map(float, intrinsics)
        if len(rest) > 6 and not rest[6]:
            raise ValueError("this lens is given by the wrong polynomial: from angles to pixels")
        skew = tuple(rest[7:10]) if len(rest) >= 10 else (1.0, 0.0, 0.0)
        scale = WIDTH / width
        cropped = (0.0, (height * scale - HEIGHT) / 2)
        return cls((cx, cy), tuple(rest[:6]), skew, (width, height), scale, cropped)

    def camera(self) -> _core.Camera:
        return _core.Camera(
            self.centre, self.angle, self.skew, self.calibrated, self.scale, self.cropped, (WIDTH, HEIGHT)
        )


class Scene:
    """One clip's labels, for one of the two stretches of 121 frames that videos were made from."""

    def __init__(self, clip: str, chunk: int, objects: bytes, poses: bytes, intrinsics: bytes):
        self.clip, self.chunk = clip, chunk
        self._objects, self._poses = _unpack(objects), _unpack(poses)
        lens = _unpack(intrinsics)[f"ftheta_intrinsic.{CAMERA}.npy"]
        self.lens = Lens.of(np.load(io.BytesIO(lens), allow_pickle=False))
        self.camera = self.lens.camera()
        self._cached: dict[int, list[Object]] = {}

    def _label(self, frame: int) -> int:
        if not 0 <= frame < FRAMES:
            raise IndexError(f"a video has frames 0 to {FRAMES - 1}")
        return frame + FRAMES * self.chunk

    def camera_pose(self, frame: int) -> np.ndarray:
        """4 x 4, from the camera (x right, y down, z ahead) to the world."""
        name = f"{self._label(frame):06}.pose.{CAMERA}.npy"
        return np.load(io.BytesIO(self._poses[name]), allow_pickle=False).astype(float)

    def onward(self, far: float) -> np.ndarray:
        """Where the camera goes on to after the last frame, until it is that many metres further or the drive ends."""
        spots = [self.camera_pose(FRAMES - 1)]
        for label in range(FRAMES * (self.chunk + 1), 10**6):
            kept = self._poses.get(f"{label:06}.pose.{CAMERA}.npy")
            if kept is None or np.linalg.norm(spots[-1][:3, 3] - spots[0][:3, 3]) > far:
                break
            spots.append(np.load(io.BytesIO(kept), allow_pickle=False).astype(float))
        return np.array(spots[1:]).reshape(-1, 4, 4)

    def objects(self, frame: int) -> list[Object]:
        if frame not in self._cached:
            labels = json.loads(self._objects[f"{self._label(frame):06}.all_object_info.json"])
            self._cached[frame] = [
                Object(
                    id=key,
                    kind=o["object_type"],
                    moving=o["object_is_moving"],
                    size=np.array(o["object_lwh"], float),
                    pose=np.array(o["object_to_world"], float),
                )
                for key, o in labels.items()
            ]
        return self._cached[frame]

    def _look(self, frame: int, step: int) -> tuple[list[Object], np.ndarray, np.ndarray]:
        to_camera = np.linalg.inv(self.camera_pose(frame))
        objects = [o for o in self.objects(frame) if (to_camera @ o.pose)[2, 3] > 0.5]
        poses = np.array([to_camera @ o.pose for o in objects]).reshape(-1, 4, 4)
        return objects, *self.camera.look(poses, np.array([o.size for o in objects]).reshape(-1, 3), step)

    def boxes(self, frame: int) -> dict[str, np.ndarray]:
        """For every object in front of the camera, the pixels of its box that no other object hides."""
        objects, _, nearest = self._look(frame, 1)
        return {o.id: nearest == i for i, o in enumerate(objects)}

    def look(self, frame: int, *, step: int = 2) -> dict[str, Sight]:
        """What the camera should see of every object in front of it."""
        objects, rows, _ = self._look(frame, step)
        return {
            o.id: Sight(
                outline=None if np.isnan(r[0]) else r[:4],
                area=r[4],
                visible=r[5] / r[4],
                seen=r[6:10],
                distance=r[10],
            )
            for o, r in zip(objects, rows, strict=True)
            if r[4] > 0
        }

    @cached_property
    def kinds(self) -> dict[str, str]:
        return {o.id: o.kind for f in range(FRAMES) for o in self.objects(f)}
