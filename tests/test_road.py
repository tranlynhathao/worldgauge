"""The picture of the road, on the same world made by hand as the street."""

import io

import numpy as np
import pytest
from test_street import Drive, Elsewhere, built  # noqa: F401

from worldgauge import road, street


@pytest.fixture(scope="module")
def laid(built):  # noqa: F811
    """From pictures that are said to be taken some centimetres from where they were."""
    before, road.FINEST = road.FINEST, 0.08
    world, _ = built
    rng, lens, given = np.random.default_rng(3), street.unbent(768, 432), []
    for frame in range(0, 120, 12):
        pose = world.camera(frame)
        picture = Elsewhere(pose, lens).picture(frame)
        said = pose.copy()
        said[:3, 3] += rng.normal(0, (0.06, 0.06, 0.02))
        given.append((street.View.straight(frame, said, picture), 1.0))
    yield lambda: road.lay(world, given)
    road.FINEST = before


def wrong(laid: road.Road) -> np.ndarray:
    """How far each known colour is from the paint of the road, which changes along it."""
    x = laid.low[0] + (np.arange(laid.known.shape[1]) + 0.5) * laid.cell + Drive().camera_pose(0)[0, 3]
    off = np.abs(laid.colour - (0.35 + 0.1 * np.sin(x))[None, :, None]).max(2)
    return off[laid.known > 0.5]


def test_the_road_is_laid_from_the_pictures_that_saw_it(laid, monkeypatch):
    moved = laid()
    y, x = ((np.argwhere(moved.known > 0.5) + 0.5) * moved.cell + moved.low[::-1]).T
    assert np.ptp(x) > 15 and np.ptp(y) > 10
    np.testing.assert_allclose(moved.height, -1.5, atol=0.05)
    assert wrong(moved).mean() < 0.01 and np.percentile(wrong(moved), 99) < 0.03
    monkeypatch.setattr(road, "settle", lambda *_: None)  # which moves the pictures onto each other
    assert wrong(moved).mean() < 0.8 * wrong(laid()).mean()


def test_the_viewer_can_read_it(laid):
    from PIL import Image

    one = laid()
    data = one.pack()
    wide, high, x, y, cell, columns, rows, step = np.frombuffer(data, "<f4", 8)
    assert (high, wide) == one.known.shape and (rows, columns) == one.height.shape and step == road.STEP
    np.testing.assert_allclose((x, y, cell), (*one.low, one.cell), rtol=1e-6)
    np.testing.assert_allclose(np.frombuffer(data, "<f4", one.height.size, 32), one.height.ravel(), rtol=1e-6)
    picture = np.asarray(Image.open(io.BytesIO(data[32 + 4 * one.height.size :]))) / 255
    assert np.abs(picture[..., :3] - one.colour)[one.known > 0.9].mean() < 0.02
    assert np.abs(picture[..., 3] - one.known).mean() < 0.02
