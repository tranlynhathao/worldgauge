"""What a video makes of the ground under everybody's feet.

The generator is told where the road users are, but not where the land ends. It may paint water over the pavement
that they walk on, and whoever belongs there then seems to walk on water. The laser scanner of the real car tells
what was there: it hit the ground around their feet.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from worldgauge.lidar import Sweep, still
from worldgauge.scene import FRAMES, HEIGHT, WIDTH, Object, Scene

AROUND, LEVEL = 1.5, 0.3  # metres from somebody's feet, and above or below them, that are the ground they stand on
STEP, MARGIN = 0.5, 1 / 352  # how far the water has to reach around them: in metres, and in heights of the picture
REACH = 60  # metres from the camera
WATER = 20  # its number in the pictures that `names` writes
THINGS = (5, 6, 7, *range(11, 19), 21)  # posts, people, vehicles, boats: they hide the ground behind them


def feet(thing: Object) -> np.ndarray:
    return thing.pose[:3, 3] - thing.pose[:3, 2] * thing.size[2] / 2


def hits(sweeps: Iterable[Sweep], scene: Scene) -> dict[str, int]:
    """How often the laser hit the ground around the feet of every road user. Who has no label at the moment of a
    sweep counts as where they were at the closest one."""
    places: dict[str, dict[int, np.ndarray]] = {}
    for frame in range(FRAMES):
        for thing in scene.objects(frame):
            places.setdefault(thing.id, {})[frame] = feet(thing)
    count = dict.fromkeys(places, 0)
    for sweep in sweeps:
        frame, points = sweep.label - FRAMES * scene.chunk, still(sweep, scene)[:, :3]
        for one, place in places.items():
            off = points - place[min(place, key=lambda f: abs(f - frame))]
            count[one] += int(((np.hypot(off[:, 0], off[:, 1]) < AROUND) & (np.abs(off[:, 2]) < LEVEL)).sum())
    return count


def on_water(scene: Scene, names: Mapping[int, np.ndarray]) -> dict[str, tuple[int, int]]:
    """In how many frames the picture shows water all around the place of a road user, and in how many it shows
    that place at all. `names` has what every pixel is, by frame."""
    turn, count = np.arange(8) * np.pi / 4, {}
    ring = np.r_[np.zeros((1, 3)), STEP * np.c_[np.cos(turn), np.sin(turn), np.zeros(8)]]
    beside = MARGIN * HEIGHT * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    for frame, what in names.items():
        camera = scene.camera_pose(frame)
        for thing in scene.objects(frame):
            place = (feet(thing) + ring - camera[:3, 3]) @ camera[:3, :3]
            if place[0, 2] < 0.5 or np.linalg.norm(place[0]) > REACH:
                continue
            at = (scene.camera.project(place)[:, None] + beside).reshape(-1, 2)
            if not ((at >= 0) & (at < (WIDTH, HEIGHT))).all():  # nor where the lens does not reach
                continue
            column, row = (at * what.shape[0] / HEIGHT).astype(int).T
            shown = what[row, column]
            shown = shown[~np.isin(shown, THINGS)]
            if len(shown) > len(at) / 4:
                on, of = count.get(thing.id, (0, 0))
                count[thing.id] = on + int((shown == WATER).mean() > 0.9), of + 1
    return count
