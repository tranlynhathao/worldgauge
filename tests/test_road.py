"""The picture of the road, on the same world made by hand as the street."""

import io

import numpy as np
import pytest
from scipy import ndimage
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
        given.append(street.View(frame, said, picture))
    yield lambda views=given: road.lay(world, views)
    road.FINEST = before


def wrong(laid: road.Road) -> np.ndarray:
    """How far each known colour is from the paint of the road, which changes along it."""
    x = laid.low[0] + (np.arange(laid.known.shape[1]) + 0.5) * laid.cell + Drive().camera_pose(0)[0, 3]
    off = np.abs(laid.colour - (0.35 + 0.1 * np.sin(x))[None, :, None]).max(2)
    return off[laid.known > 0.5]


@pytest.fixture
def seen_only(monkeypatch):
    """Without the road behind the start, which nobody saw."""
    monkeypatch.setattr(road, "goes_on", lambda plan, street, colour, known: (colour, np.zeros_like(known)))


def test_the_road_is_laid_from_the_pictures_that_saw_it(laid, seen_only, monkeypatch):
    moved = laid()
    y, x = ((np.argwhere(moved.known > 0.5) + 0.5) * moved.cell + moved.low[::-1]).T
    assert np.ptp(x) > 15 and np.ptp(y) > 10
    np.testing.assert_allclose(moved.height, -1.5, atol=0.05)
    assert wrong(moved).mean() < 0.01 and np.percentile(wrong(moved), 99) < 0.03
    monkeypatch.setattr(road, "settle", lambda *_: None)  # which moves the pictures onto each other
    assert wrong(moved).mean() < 0.8 * wrong(laid()).mean()


def test_what_sits_on_the_car_leaves_no_trail(laid, built, seen_only, monkeypatch):  # noqa: F811
    world, lens, given = built[0], street.unbent(768, 432), []
    for frame in range(0, 120, 6):
        pose = world.camera(frame)
        picture = Elsewhere(pose, lens).picture(frame)
        picture[350:400, 150:600] = picture[350:400, 150:600] * 0.5  # a dark thing on the bonnet
        given.append(street.View(frame, pose, picture))
    without = np.percentile(wrong(laid(given)), 95)
    monkeypatch.setattr(road, "dim", lambda *_: np.zeros(road.PARTS[0] * road.PARTS[1]))
    assert without < 0.4 * np.percentile(wrong(laid(given)), 95)


def test_only_large_spots_that_nobody_saw_stay_open(laid):
    one = laid()
    holes, count = ndimage.label(one.known == 0)
    rim = np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))
    size = np.bincount(holes.ravel(), minlength=count + 1) * one.cell**2
    assert (size[np.setdiff1d(np.arange(1, count + 1), rim)] >= road.HOLE).all()


def test_the_road_goes_on_behind_the_start_with_its_lines(built):  # noqa: F811
    world, cell = built[0], 0.05
    plan = road.Plan(np.array([-9.0, -6.0]), cell, 600, 240, np.full((24, 60), -1.5))
    x, y = np.moveaxis(plan.middles(np.arange(600 * 240)).reshape(240, 600, 2), 2, 0)
    whole = np.full((240, 600, 3), 0.4)
    whole[np.abs(y - 2) < 0.1] = (0.8, 0.6, 0.2)
    dashes = (np.abs(y + 2) < 0.1) & (x % 4 < 1.2)
    whole[dashes] = 0.9
    whole[y > 4] = (0.6, 0.5, 0.4)
    known = x > 2 + 0.2 * np.abs(y)
    begun, share = road.goes_on(plan, world, np.where(known[..., None], whole, 0), known)
    unseen = share == 1
    back = unseen & ~known
    assert ((share > 0.2) & (share < 0.8) & known)[np.abs(y) < 5].any()  # the two pass into each other
    assert back[np.abs(y) < 5].sum() * cell**2 > 90 and not unseen[x > 5].any()
    wide = (np.abs(np.abs(y) - 2) > 0.2) & (np.abs(y - 4) > 0.2)  # away from the edges of what is painted
    assert np.abs(begun - whole)[back & wide].max() < 0.02
    assert np.abs(begun - whole)[back & (np.abs(y - 2) < 0.05)].max() < 0.02
    broken = begun[back & (np.abs(y + 2) < 0.05)].mean(1)
    assert 0.2 < (broken > 0.8).mean() < 0.4 and (broken < 0.5).mean() > 0.5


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
