"""Whether the LiDAR saw an object, in scenes built by hand."""

import numpy as np

from worldgauge.lidar import Sweep, beams, nearest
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
