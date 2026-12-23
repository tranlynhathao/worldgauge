import numpy as np
import pytest

from worldgauge import _core
from worldgauge.scene import HEIGHT, WIDTH, camera_from

# A real lens of the dataset's front camera, rounded: 1920 x 1080, 120 degrees across.
LENS = np.array([958.57, 759.57, 1920, 1080, 0, 0.001056, 0, 0, 0, 0, 1])


@pytest.fixture
def camera() -> _core.Camera:
    return camera_from(LENS)


def box(x: float, y: float, z: float) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = x, y, z
    return pose


def test_a_ray_leads_back_to_its_pixel(camera):
    pixels = np.random.default_rng(1).uniform((0, 0), (WIDTH, HEIGHT), (5000, 2))
    rays = camera.rays(pixels)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1)
    np.testing.assert_allclose(camera.project(rays * 17.0), pixels, atol=1e-6)


def test_the_axis_is_the_centre_and_behind_is_nowhere(camera):
    ahead, behind = camera.project(np.array([[0.0, 0, 9], [0, 0, -9]]))
    np.testing.assert_allclose(ahead, (958.57 * 2 / 3, 759.57 * 2 / 3 - 8))
    assert np.isnan(behind).all()


def test_an_object_hides_what_is_behind_it(camera):
    sizes = np.array([[2.0, 2, 2], [2, 2, 2], [2, 2, 2]])
    poses = np.stack([box(0, 0, 20), box(0, 0, 10), box(8, 0, 20)])
    rows, ids = camera.look(poses, sizes, 1)
    area, visible = rows[:, 4], rows[:, 5]
    assert visible[0] == 0
    assert visible[1] == area[1] > 0
    assert visible[2] == area[2] > 0
    assert set(np.unique(ids)) == {-1, 1, 2}


def test_the_area_is_the_solid_angle(camera):
    # A thin plate far away on the axis: its image is a square whose side follows from the lens.
    rows, _ = camera.look(box(0, 0, 50)[None], np.array([[3.0, 3, 0.001]]), 1)
    side = 2 * np.arctan(1.5 / 50) / 0.001056 * 2 / 3
    assert rows[0, 4] == pytest.approx(side**2, rel=0.05)
    np.testing.assert_allclose(rows[0, 2] - rows[0, 0], side, rtol=0.01)


def test_a_box_around_the_camera_has_no_outline(camera):
    rows, _ = camera.look(box(0, 0, 0)[None], np.array([[4.0, 4, 4]]), 4)
    assert np.isnan(rows[0, 0])


def test_wrong_shapes_are_refused(camera):
    with pytest.raises(ValueError, match="n x 3"):
        camera.project(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="sizes"):
        camera.look(np.eye(4)[None], np.zeros((2, 3)), 1)
