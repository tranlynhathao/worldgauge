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


def votes(far, kind, found, foot):
    return parallax.standing(far, kind, parallax.of_each(far, found, kind), foot)


def test_each_thing_goes_by_itself_and_as_a_whole():
    """A trunk before a wall, as far away as the wall says the network, which is wrong only about the wall. The
    lower half of the trunk tells nothing by itself."""
    kind = np.zeros(FAR.shape, np.uint8)
    kind[20:130, 40:230], kind[20:130, 110:140] = 3, 2
    far, stands = np.full(FAR.shape, np.log(12), np.float32), kind > 0
    found = np.where(kind == 2, fits(0), fits(0.5))
    found[:, 70:, 110:140] = 0
    nothing = np.full(FAR.shape, np.nan)
    usual = parallax.told(parallax.settled(*parallax.votes(far, found, stands, nothing)), far, stands)
    more = parallax.placed(far, kind, votes(far, kind, found, np.stack([nothing, nothing])), usual)
    assert np.abs(more[kind == 2]).max() < 0.05 and np.abs(more[kind == 3] - 0.5).max() < 0.05
    assert np.abs(usual[kind[stands] == 2]).max() > 0.2  # which is not what is usual there


def test_what_nothing_else_tells_of_stands_where_its_foot_is():
    """All of it seems too close, also the ground, but there it was measured by how much."""
    slope = np.linspace(0.3, -0.3, len(FAR))
    ground = np.log(1.5 / np.maximum(-slope, 0.01))[:, None] * np.ones(FAR.shape)
    kind, lies = np.zeros(FAR.shape, np.uint8), np.zeros(FAR.shape, bool)
    kind[20:110], lies[110:] = 3, True
    far, stands = np.where(lies, ground, np.log(1.5 / -slope[109:111].mean())) - 0.3, kind > 0
    foot = parallax.feet(far, stands, np.where(lies, ground - far, np.nan), slope)
    assert np.isfinite(foot[0]).any(0).all() and np.nanmax(np.abs(foot[0] - 0.3)) < 0.01
    more = parallax.placed(far, kind, votes(far, kind, 0 * fits(0), foot), np.zeros(stands.sum()))
    assert np.abs(more[stands] - 0.3).max() < 0.05


def test_a_foot_far_away_says_little():
    """One row there is a quarter of the distance, and the little that is seen of the wall counts for more."""
    slope = np.linspace(1.5, -0.1, len(FAR))
    kind, lies = np.zeros(FAR.shape, np.uint8), np.zeros(FAR.shape, bool)
    kind[120:153], lies[153:] = 3, True
    ground = np.log(1.5 / np.maximum(-slope, 0.01))[:, None] * np.ones(FAR.shape)
    far, stands = np.where(lies, ground, np.log(1.5 / -slope[153])), kind > 0  # it stands a row lower
    foot = parallax.feet(far, stands, np.where(lies, 0, np.nan), slope)
    assert np.nanmin(foot[0]) > 0.1 and np.nanmin(foot[1]) > 0.25
    found = fits(0)
    found[:, :150] = 0
    more = parallax.placed(far, kind, votes(far, kind, found, foot), np.zeros(stands.sum()))
    assert np.abs(more[stands]).max() < 0.05


def test_a_larger_picture_takes_over_what_was_found_for_the_same_thing():
    """And nothing of what is beside it, also where the outline is not quite the same."""
    near = np.broadcast_to(np.arange(FAR.shape[1]) < 100, FAR.shape)
    small = np.stack([np.where(near, np.log(12), np.log(30)), np.where(near, 0.3, -0.2)]).astype(np.float16)
    large = np.broadcast_to(np.arange(4 * FAR.shape[1]) < 402, tuple(4 * n for n in FAR.shape))
    far = np.where(large, np.log(12), np.log(30)).astype(np.float32)
    more = parallax.taken(small, np.zeros(parallax.TABLE), far, np.ones(far.shape, bool)).reshape(far.shape)
    assert np.abs(more - np.where(large, 0.3, -0.2)).max() < 0.02
    small[0][near] = np.nan  # nothing stands there in the small one: then it is as usual
    more = parallax.taken(small, np.full(parallax.TABLE, 0.1), far, large)
    assert np.abs(more - 0.1).max() < 0.02
