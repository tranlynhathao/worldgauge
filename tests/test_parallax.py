import numpy as np
import pytest
from scipy import ndimage

from worldgauge import parallax

FAR = np.broadcast_to(np.linspace(np.log(4), np.log(60), 160)[:, None], (160, 272)).astype(np.float32)
HERE = (slice(60, 100), slice(100, 172))


@pytest.fixture
def leaves() -> np.ndarray:
    """Something with a lot to see."""
    return ndimage.gaussian_filter(np.random.default_rng(3).normal(size=FAR.shape), 1.5).astype(np.float32)


def fits(at: float, height: float = 0.9, endless: float = 0.1) -> np.ndarray:
    """Everywhere the best is to add so much."""
    bump = height * np.exp(-(((parallax.MORE - at) / 0.15) ** 2))
    return np.r_[bump, endless][:, None, None] * np.ones(FAR.shape, np.float32)


def test_what_looks_alike_does_so_in_any_light(leaves):
    assert parallax.alike(leaves, 0.6 * leaves + 2)[10:-10, 10:-10].min() > 0.99
    assert np.median(parallax.alike(leaves, np.roll(leaves, 6, 1))) < 0.4
    less = leaves.copy()
    less[:, 100:] = np.nan  # as the sky, or somebody who walks
    found = parallax.alike(leaves, less)
    assert found[:, :90].min() > 0.99 and not found[:, 110:].any()


def test_frames_are_compared_that_are_metres_apart():
    long = np.r_[np.zeros(40), np.arange(60) * 0.4]  # the car waits, and then it drives
    assert parallax.driven(long, 70) == [60, 64, 67, 73, 76, 80]
    assert parallax.driven(long, 2) == []  # by the time it has come so far everything else may have changed


@pytest.mark.parametrize("more", [-0.2, 0.33, 0.8])
def test_distances_get_what_most_of_their_part_of_the_picture_votes_for(more):
    stands, nothing = np.zeros(FAR.shape, bool), np.full(FAR.shape, np.nan)
    stands[HERE] = True
    told = parallax.told(parallax.settled(*parallax.votes(FAR, fits(more), stands, nothing)), FAR, stands)
    assert np.abs(told - more).max() < 0.05


@pytest.mark.parametrize("found", [fits(0.5, height=0.3), fits(0.5, endless=0.9), 0 * fits(0) + 0.9])
def test_nothing_is_changed_by_what_tells_nothing(found):
    """If hardly any distance fits, if endlessly far away does so as well, or if all of them do."""
    everything, nothing = np.ones(FAR.shape, bool), np.full(FAR.shape, np.nan)
    assert not parallax.settled(*parallax.votes(FAR, found, everything, nothing)).any()


def test_where_little_is_to_be_seen_the_ground_below_tells():
    stands, off = np.zeros(FAR.shape, bool), np.full(FAR.shape, np.nan)
    stands[:80], off[80:] = True, 0.4
    told = parallax.told(parallax.settled(*parallax.votes(FAR, 0 * fits(0), stands, off)), FAR, stands)
    assert np.abs(told[-272:] - 0.4).max() < 0.1


def test_what_is_closer_stays_closer():
    stands, nothing = np.ones(FAR.shape, bool), np.full(FAR.shape, np.nan)
    close = np.log(15)
    found = np.where(close > FAR, fits(1), fits(-0.3))
    table = parallax.settled(*parallax.votes(FAR, found, stands, nothing))
    assert table.max() > 0.9 and table.min() < -0.1
    at_first = parallax.STEP * np.arange(parallax.TABLE[0])[:, None, None]
    assert (np.diff(at_first + table, axis=0) > -1e-5).all()
