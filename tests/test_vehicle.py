"""The shapes of vehicles, and the paint that a picture gives them."""

import numpy as np
import pytest
from scipy import ndimage
from test_camera import LENS

from worldgauge import vehicle
from worldgauge.scene import HEIGHT, WIDTH, Lens

SIZES = {
    "saloon": (4.6, 1.85, 1.45), "estate": (4.7, 1.95, 1.75), "pickup": (5.7, 2.0, 1.9), "van": (5.8, 2.1, 2.5),
    "box": (11, 2.6, 3.6),
}  # fmt: skip
FLIP = np.array([1, -1, 1])


@pytest.mark.parametrize("kind", SIZES)
def test_a_shape_fills_its_box_and_is_the_same_on_both_sides(kind):
    size = np.array(SIZES[kind])
    shape = vehicle.shape(kind, size)
    low, high = shape.place.min(0), shape.place.max(0)
    np.testing.assert_allclose([low, high], np.array([[-0.5], [0.5]]) * size, atol=0.06 * size.max())
    assert (np.abs(shape.place) <= size / 2 + 0.01).all()
    np.testing.assert_allclose(shape.place[shape.twin], shape.place * FLIP, atol=1e-4)
    np.testing.assert_allclose(shape.out[shape.twin], shape.out * FLIP, atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(shape.out, axis=1), 1, atol=1e-3)
    # From the middle of its lower half everything on the outside is ahead.
    assert ((shape.place - (0, 0, -0.1 * size[2])) * shape.out).sum(1).min() > -0.35 * size[2]


def test_a_large_vehicle_is_not_taken_for_a_car():
    assert vehicle.likely((4.6, 1.8, 1.45))[0] == "saloon"
    assert vehicle.likely((4.8, 1.9, 1.8))[0] == "estate"
    assert vehicle.likely((12, 2.6, 3.4)) == ["box"]


@pytest.fixture(scope="module")
def seen():
    """A blue car before a yellow wall, 9 m ahead and seen from its left and from behind."""
    camera, shape = Lens.of(LENS).camera(), vehicle.shape("estate", SIZES["estate"])
    c, s = np.cos(0.6), np.sin(0.6)
    pose = np.eye(4)
    pose[:3, :3] = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]]) @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    pose[:3, 3] = (0.5, 0.6, 9)
    place = shape.place @ pose[:3, :3].T + pose[:3, 3]
    x, y = camera.project(place).astype(int).T
    cover = np.zeros((HEIGHT, WIDTH), bool)
    cover[y, x] = True
    owner = np.where(ndimage.binary_closing(cover, iterations=7), 4, -2).astype(np.int16)
    picture = np.where((owner == 4)[..., None], (30, 60, 200), (220, 200, 40)).astype(np.uint8)
    return shape, pose, vehicle.View(camera, picture, owner, np.ones((HEIGHT, WIDTH)))


def test_the_paint_reaches_the_side_that_nobody_saw(seen):
    shape, pose, view = seen
    paint = vehicle.Paint(shape)
    paint.look(pose, view, 4)
    assert paint.drawn > 0.95
    never = np.ones(len(shape.place), bool)
    never[paint.samples[0][0]] = False
    assert 0.3 < never.mean() < 0.8
    colour = paint.done()
    body = shape.shade > 0.9
    assert (np.abs(colour[body] * 255 - (30, 60, 200)).max(1) < 25).mean() > 0.97
    assert colour[~body & never & never[shape.twin]].mean() < colour[body].mean()  # its windows and wheels


def test_the_kind_that_covers_the_pixels_best_is_known(seen):
    _, pose, view = seen
    marks = {kind: vehicle.overlap(vehicle.shape(kind, SIZES["estate"]), pose, view, 4) for kind in SIZES}
    assert max(marks, key=marks.get) == "estate" and marks["estate"] > 0.8


def test_a_shape_is_as_low_and_as_long_as_the_video_draws_it(seen):
    shape, pose, view = seen
    label = np.array(SIZES["estate"]) * (1.2, 1, 1.25)  # its box is larger, and both stand on the ground
    raised = pose.copy()
    raised[:3, 3] -= pose[:3, 2] * (SIZES["estate"][2] - label[2]) / 2
    found = vehicle.fitted(label, [(raised, view, 4)])
    plain = vehicle.shape(vehicle.likely(label)[0], label)
    assert vehicle.overlap(found, raised, view, 4) > max(0.8, vehicle.overlap(plain, raised, view, 4) + 0.2)
    assert found.place[:, 2].min() == pytest.approx(-label[2] / 2, abs=0.1)
    assert abs(np.ptp(found.place[:, 2]) - np.ptp(shape.place[:, 2])) < 0.25


def test_a_shape_is_as_wide_and_where_the_video_draws_it(seen):
    shape, pose, view = seen
    label, beside = np.array(SIZES["estate"]) * (1, 1.25, 1), pose.copy()  # its box is wider, to the left only
    beside[:3, 3] += pose[:3, 1] * SIZES["estate"][1] * 0.125
    cut = view.owner.copy()
    cut[:, : int(np.nonzero(cut == 4)[1].mean())] = -2  # in one more view something covers half of it
    trust = np.where(np.arange(WIDTH) < WIDTH / 3, 1e-3, view.trust)
    looks = [(beside, view, 4), (beside, vehicle.View(view.camera, view.picture, cut, trust), 4)]
    found, plain = vehicle.fitted(label, looks), vehicle.shape(vehicle.likely(label)[0], label)
    assert vehicle.overlap(found, *looks[0]) > max(0.85, vehicle.overlap(plain, *looks[0]) + 0.05)
    left, right = found.place[:, 1].max(), found.place[:, 1].min()
    assert left == pytest.approx(label[1] / 2 - 0.25 * SIZES["estate"][1], abs=0.12)
    assert right == pytest.approx(-label[1] / 2, abs=0.12)
    assert abs(np.ptp(found.place[:, 1]) - np.ptp(shape.place[:, 1])) < 0.2


def test_what_hides_a_vehicle_does_not_make_it_smaller(seen):
    shape, pose, view = seen
    owner, middle = view.owner.copy(), int(np.nonzero(view.owner == 4)[1].mean())
    owner[:, middle:] = np.where(owner[:, middle:] == 4, 7, owner[:, middle:])  # another one before its right half
    half = vehicle.View(view.camera, view.picture, owner, view.trust)
    assert vehicle.overlap(shape, pose, half, 4) > 0.9
    assert (
        np.abs(np.ptp(vehicle.fitted(SIZES["estate"], [(pose, half, 4)]).place, 0) - np.ptp(shape.place, 0)).max()
        < 0.2
    )


def test_the_paint_comes_from_frames_in_which_it_is_where_its_label_is(seen):
    shape, pose, view = seen
    paint, elsewhere = vehicle.Paint(shape), pose.copy()
    paint.look(pose, view, 4)
    elsewhere[0, 3] += 1.6  # here the video has it 1.6 m to the left, and closer, so that it counts for more
    red = vehicle.View(view.camera, np.where((view.owner == 4)[..., None], (200, 20, 20), view.picture),
                       view.owner, 9 * view.trust)  # fmt: skip
    paint.look(elsewhere, red, 4)
    assert paint.samples[1][1].sum() > 2 * paint.samples[0][1].sum()
    body = shape.shade > 0.9
    assert (np.abs(paint.done()[body] * 255 - (30, 60, 200)).max(1) < 25).mean() > 0.97


def test_a_vehicle_that_the_video_leaves_out_gets_no_paint(seen):
    shape, pose, view = seen
    empty = vehicle.View(view.camera, view.picture, np.full_like(view.owner, -2), view.trust)
    paint = vehicle.Paint(shape)
    paint.look(pose, empty, 4)
    assert paint.drawn == 0 and paint.done() is None
