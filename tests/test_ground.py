"""Whether it is noticed that a video paints water over the ground somebody stands on, on a road made by hand."""

import numpy as np
from test_judge import Road

from worldgauge import ground
from worldgauge.lidar import Sweep
from worldgauge.scene import FRAMES, HEIGHT, WIDTH, Object


class Shore(Road):
    """One person ahead on the left, one on the right who leaves half way, and one behind the camera."""

    def __init__(self):
        super().__init__({})
        self.chunk = 1

    def objects(self, frame: int) -> list[Object]:
        places = {"left": (20, 4), "right": (20 + 0.02 * frame, -4), "behind": (-20, 0)}
        out = []
        for name, (x, y) in places.items():
            pose = np.eye(4)
            pose[:3, 3] = x, y, 0.9
            if name != "right" or frame < FRAMES // 2:
                out.append(Object(name, "Person", True, np.array([0.6, 0.6, 1.8]), pose))
        return out


def painted(scene, frame, water):
    """What a picture shows, at half its size: land, and water on the ground wherever `water` says so."""
    y, x = np.mgrid[: HEIGHT // 2, : WIDTH // 2] * 2 + 1.0
    pose = scene.camera_pose(frame)
    rays = scene.camera.rays(np.stack([x.ravel(), y.ravel()], 1)) @ pose[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        place = pose[:3, 3] + rays * np.where(rays[:, 2] < 0, -pose[2, 3] / rays[:, 2], np.nan)[:, None]
    return np.where(water(*place.T[:2]), ground.WATER, 1).reshape(x.shape).astype(np.uint8)


def _place(scene, frame):
    pose = scene.camera_pose(frame)
    return scene.camera.project((np.array([[20, 4, 0]]) - pose[:3, 3]) @ pose[:3, :3])[0]


def test_whoever_stands_on_painted_water_is_counted():
    scene = Shore()
    names = {f: painted(scene, f, lambda x, y: y > 2) for f in (1, 31, 61, 91)}
    assert ground.on_water(scene, names) == {"left": (4, 4), "right": (0, 2)}
    # The water has to reach half a step around them,
    names = {f: painted(scene, f, lambda x, y: y > 3.8) for f in (1, 31)}
    assert ground.on_water(scene, names)["left"] == (0, 2)
    # and whoever the video does show there may hide a part of it, but not all.
    names = {f: painted(scene, f, lambda x, y: y > 2) for f in (1, 31)}
    for frame, half in ((1, 5), (31, 60)):
        x, y = _place(scene, frame) / 2
        names[frame][int(y) - 60 : int(y) + half, int(x) - half : int(x) + half] = 11
    assert ground.on_water(scene, names)["left"] == (1, 1)


def test_the_laser_tells_that_there_was_ground():
    scene = Shore()
    x, y = (g.ravel() for g in np.meshgrid(np.arange(10, 30, 0.25), np.arange(-8, 8, 0.25)))
    level = np.where(y > 0, 0.05, -1.2)  # on the right the water lies lower than the pavement
    points = np.r_[np.c_[x, y, level], [[20, 4, 1.0]]]  # and one beam ended on somebody
    sweeps = [Sweep(FRAMES + f, np.array([0, 0, 2.0]), points, np.zeros(len(points))) for f in (0, 90)]
    count = ground.hits(sweeps, scene)
    around = np.hypot(x - 20, y - 4) < ground.AROUND
    hidden = (np.abs(x - 20) < 0.55) & (np.abs(y - 4) < 0.55)  # what is so close to them may be their shoes
    assert count == {"left": 2 * int((around & ~hidden).sum()), "right": 0, "behind": 0}
