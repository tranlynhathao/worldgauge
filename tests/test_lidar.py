"""Whether the LiDAR saw an object, in scenes built by hand."""

import numpy as np

from worldgauge.lidar import CELL, Ground, Sweep, beams, nearest
from worldgauge.scene import Object

SENSOR = np.array([1.0, 2.0, 2.0])


def _person(turned: float = 0.0) -> Object:
    pose = np.eye(4)
    c, s = np.cos(turned), np.sin(turned)
    pose[:2, :2] = [[c, -s], [s, c]]
    pose[:3, 3] = [21, 2, 0.9]
    return Object("1", "Person", False, np.array([0.6, 0.6, 1.8]), pose)


def _sweep(depth) -> Sweep:
    """Beams a tenth of a degree apart. `depth` tells how far ahead each ends, from where it is 20 m away."""
    side, up = (g.ravel() for g in np.meshgrid(np.arange(-3, 3, 0.035), np.arange(-1.9, 1.5, 0.035)))
    ahead = np.stack([np.full(side.shape, 20.0), side, up], axis=1)
    return Sweep(0, SENSOR, SENSOR + ahead * (depth(side, up) / 20)[:, None], np.zeros(len(side)))


def test_a_person_in_the_open_is_seen_whole():
    for turned in (0.0, 0.6, 2.0):
        seen = beams(_sweep(lambda side, up: np.where(np.abs(side) < 0.3, 20.0, 60.0)), _person(turned))
        assert seen.towards > 300 and seen.before == 0 and seen.on > 0.7 * seen.towards


def test_a_wall_hides_the_half_behind_it():
    seen = beams(_sweep(lambda side, up: np.where(side < 0, 12.0, 20.0)), _person())
    assert 0.45 < seen.free < 0.55
    assert 0.97 * seen.towards < seen.on + seen.before <= seen.towards


def test_beams_that_pass_through_the_box_are_free_but_not_on_it():
    seen = beams(_sweep(lambda side, up: np.full(side.shape, 60.0)), _person())
    assert seen.free == 1 and seen.on == 0


def test_nothing_is_said_of_what_no_beam_went_to():
    away = _person()
    away.pose[0, 3] = -30
    assert beams(_sweep(lambda side, up: np.full(side.shape, 60.0)), away).towards == 0
    assert np.isnan(beams(_sweep(lambda side, up: np.full(side.shape, 60.0)), away).free)


def test_the_closest_sweep():
    assert [nearest(f, 120) for f in (0, 1, 2, 5, 119, 120)] == [0, 0, 3, 6, 120, 120]
    assert nearest(241, 241) == 240


def _hill() -> np.ndarray:
    """Points on a road that climbs by one metre in twenty, on a pavement twelve centimetres above it, on a hedge
    and a car, on a roof, and some that lie too deep by mistake."""
    x, y = (g.ravel() for g in np.meshgrid(np.arange(0, 40, 0.1), np.arange(-15, 15, 0.1)))
    up = np.where(y > 3, 0.12, 0.0)
    up[(y > 5) & (y < 6)] = 1.1
    up[(np.abs(x - 20) < 2.2) & (np.abs(y + 2) < 1)] = 0.7
    up[y < -10] = 6
    up[::997] -= 0.8
    return np.stack([x, y, x / 20 + up], 1)


def test_the_ground_goes_on_under_what_stands_on_it():
    way = np.stack([np.arange(5, 35.0), np.zeros(30), np.arange(5, 35) / 20 + 1.5], 1)
    ground = Ground.under(_hill(), way)
    x, y = (g.ravel() for g in np.meshgrid(np.arange(3, 37, 0.5), np.arange(-12, 13, 0.5)))
    off = ground.level(np.stack([x, y], 1)) - x / 20
    kerb = np.abs(y - 3) < 0.6
    assert np.abs(off[(y < 3) & (y > -10) & ~kerb]).max() < 0.04  # under the car as well
    assert np.abs(off[(y > 3) & (y < 6) & ~kerb] - 0.12).max() < 0.11  # under the hedge
    assert np.abs(off).max() < 0.3  # behind it and under the house, where one does not get to
    assert ((off[kerb] > -0.03) & (off[kerb] < 0.15)).all()


def test_a_ray_ends_where_the_ground_was_measured():
    way = np.stack([np.arange(5, 35.0), np.zeros(30), np.arange(5, 35) / 20 + 1.5], 1)
    ground, eye = Ground.under(_hill(), way), np.array([4.0, 0, 1.7])
    ends = np.array([[12, 1, 0.6], [30, -2, 1.5], [12, 4, 0.72], [30, -13, 1.5], [70, 0, 3.4], [20, 0, 9]])
    rays = ends - eye
    long = np.linalg.norm(rays, axis=1)
    found = ground.meets(eye, rays / long[:, None])
    np.testing.assert_allclose(found[:3], long[:3], rtol=0.02)
    assert np.isinf(found[3:]).all()  # beneath the house and beyond the last point nothing was measured


def test_the_road_under_a_parked_car_counts_as_measured():
    x = np.arange(80)[:, None] * np.ones((1, 80), int)
    # Nothing was measured on two metres, nor further away than fifteen.
    nobody = np.where((x > 25) & (x < 34), np.minimum(x - 25, 34 - x), np.maximum(x - 60, 0))
    ground = Ground(np.zeros(2), np.zeros((80, 80)), (CELL * nobody).astype(np.float32))
    inside = np.s_[8:, 8:-8]  # nobody knows how the gap goes on outside of the map
    closed, less = ground.closed().away[inside], ground.closed(1.5).away[inside]
    assert (closed[:52] == 0).all()
    np.testing.assert_allclose(closed[52:], ground.away[inside][52:])
    np.testing.assert_allclose(less, ground.away[inside])
