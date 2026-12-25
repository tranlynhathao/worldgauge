"""What `lift` is given: distances in a frame with the bend of its lens, and the names of its parts."""

import numpy as np
import pytest
from test_judge import Road

from worldgauge import deep
from worldgauge.scene import HEIGHT, WIDTH, Scene


class Lane(Road):
    """The camera drives along a flat road towards a wall 40 m ahead of where it starts."""

    def __init__(self):
        super().__init__({})

    def camera_pose(self, frame: int) -> np.ndarray:
        pose = super().camera_pose(frame)
        pose[0, 3] = 0.5 * frame
        return pose


def far(pose: np.ndarray, rays: np.ndarray) -> np.ndarray:
    """How long rays of a camera are until they meet the road, the wall or a dome of 300 m."""
    rays, eye = rays @ pose[:3, :3].T, pose[:3, 3]
    with np.errstate(divide="ignore"):
        road = np.where(rays[..., 2] < 0, -eye[2] / rays[..., 2], np.inf)
        wall = np.where(rays[..., 0] > 0, (40 - eye[0]) / rays[..., 0], np.inf)
    return np.minimum(np.minimum(road, wall), 300)


def ahead(pictures: np.ndarray, poses: np.ndarray) -> np.ndarray:
    """What a perfect network says of the two cameras without a bend, for the road and the wall."""
    y, x = np.mgrid[: deep.HIGH, : deep.WIDE] + 0.5
    rays = [(x - deep.WIDE / 2) / deep.FOCAL, (y - deep.HIGH / 2) / deep.FOCAL, np.ones_like(x)]
    return np.stack([far(pose, np.stack(rays, -1)) for pose in poses])


def of_the_frame(scene: Scene, high: int, wide: int) -> np.ndarray:
    y, x = (np.mgrid[:high, :wide] + 0.5) * HEIGHT / high
    return scene.camera.rays(np.stack([x, y], -1).reshape(-1, 2))


def test_two_cameras_see_what_the_lens_saw():
    lane, turned = Lane(), lambda rays: 255 * (rays / np.linalg.norm(rays, axis=-1, keepdims=True) + 1) / 2
    picture = turned(of_the_frame(lane, HEIGHT, WIDTH)).reshape(HEIGHT, WIDTH, 3)
    pair = deep.Pair(lane)
    y, x = np.mgrid[: deep.HIGH, : deep.WIDE] + 0.5
    rays = np.stack([(x - deep.WIDE / 2) / deep.FOCAL, (y - deep.HIGH / 2) / deep.FOCAL, np.ones_like(x)], -1)
    for turn, place, seen in zip(pair.turns, pair.places, pair.taken(picture), strict=True):
        inside = ((place > 1) & (place < (WIDTH - 1, HEIGHT - 1))).all(-1)
        assert inside.mean() > 0.75
        np.testing.assert_allclose(seen[inside], turned(rays @ turn.T)[inside] / 255, atol=0.01)


@pytest.mark.parametrize("parts", [1, 2])
def test_every_part_of_the_frames_gets_its_distances(monkeypatch, parts):
    lane, frames = Lane(), dict.fromkeys(range(7), np.zeros((HEIGHT, WIDTH, 3), np.uint8))
    monkeypatch.setattr(deep, "windows", lambda: np.array_split(np.arange(7), 3))
    monkeypatch.setattr(deep, "ALWAYS", (0, 6))
    shown = []

    def measure(pictures, poses):
        shown.append(len(poses))
        return ahead(pictures, poses)

    found = [deep.away(lane, frames, measure, part, parts) for part in range(1, parts + 1)]
    assert np.concatenate([f["frames"] for f in found]).tolist() == list(range(7))
    assert shown == [2 * 4, 2 * 4, 2 * 3]  # the frames of a window with those that are always there, seen by two
    for part in found:
        for frame, codes in zip(part["frames"], part["away"], strict=True):
            real = np.log(far(lane.camera_pose(int(frame)), of_the_frame(lane, *deep.SIZE)).reshape(deep.SIZE))
            known = codes > 0
            assert known[deep.SIZE[0] // 3 :].all()  # this lens sees more of the sky than the two cameras do
            off = np.abs(codes * deep.FINEST + deep.LEAST - real)[known]
            assert np.quantile(off, 0.97) <= 0.6 * deep.FINEST  # but for where one thing ends and the next begins


def test_every_word_has_its_class():
    of = {"sky": 10, "skyscraper": 2, "traffic light": 6, "streetlight": 5, "sea": 20, "seat": 30, "ashcan": 30}
    assert {word: deep.kind(word) for word in of} == of


def test_proposals_become_names_and_things():
    kinds = np.array([deep.kind(word) for word in ("road", "sky", "car", "person")], np.uint8)
    masks = np.zeros((6, 40, 60))
    masks[0, 20:], masks[1, :20] = 1, 1  # the road below the sky
    masks[2, 15:30, 5:20], masks[3, 15:30, 18:35] = 0.9, 0.9  # two cars, the second a little in front of the first
    masks[4, 10:30, 45:50] = 0.9  # somebody
    masks[5, 30:32, 0:3] = 0.9  # a car of a few pixels
    sure = np.array(
        [[0.9, 0, 0, 0], [0, 0.9, 0, 0], [0, 0, 0.8, 0], [0, 0, 0.95, 0], [0, 0, 0, 0.9], [0, 0, 0.9, 0]]
    )
    sure[0, 0], sure[1, 1] = 0.6, 0.6
    names, owners = deep.named(sure, masks, kinds)
    assert names[35, 50] == 0 and names[5, 5] == 10 and names[20, 10] == 13 and names[12, 47] == 11
    assert owners[35, 50] == owners[5, 5] == owners[31, 1] == 0
    first, second, somebody = owners[20, 10], owners[20, 30], owners[12, 47]
    assert len({0, first, second, somebody}) == 4 and owners[20, 19] == second
    sure[2, 2] = 0.2  # too unsure to be one thing
    assert (deep.named(sure, masks, kinds)[1] > 0).sum() < (owners > 0).sum()
