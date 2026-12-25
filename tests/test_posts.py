"""Posts that the names miss, in upright pictures made by hand."""

import numpy as np
import pytest

from worldgauge import posts

HIGH, WIDE, LEVEL, FOOT = 320, 260, 150, 225  # the size, the row of the horizon, and where the post ends
ROAD, POST, SIGN, SKY, WALKER, CAR = 0, 5, 7, 10, 11, 13


class Street:
    """A sign on a dark post, 10 m away, above a road that the network takes to be further away than it is."""

    def __init__(self, wrong: float = 0, contrast: float = 100, to: int = FOOT, size: tuple = (30, 30)):
        self.rows, self.columns = np.indices((HIGH, WIDE))
        with np.errstate(divide="ignore", invalid="ignore"):
            self.ground = np.where(self.rows > LEVEL, np.log(750 / (self.rows - LEVEL)), np.inf)
        self.names = np.where(self.rows > LEVEL + 20, ROAD, SKY).astype(np.uint8)
        self.far = np.where(self.names == ROAD, self.ground + wrong, np.log(200))
        light = np.where(self.names == ROAD, 170.0, 200.0)
        self.picture = light[..., None] + np.random.default_rng(1).normal(0, 3, (HIGH, WIDE, 3))
        off = self.columns - 130 - 0.03 * (self.rows - 90)
        self.line = (np.abs(off) < 1.5) & (self.rows >= 40) & (self.rows < to)
        self.post = self.line & (self.rows >= 90) & (self.rows < FOOT)
        self.picture[self.line] -= contrast
        high, wide = size
        sign = (abs(self.rows - 90 + high / 2) <= high / 2) & (abs(self.columns - 130) <= wide / 2)
        self.put(sign, SIGN, (170, 30, 40), np.log(10) + wrong / 2)

    def put(self, where: np.ndarray, name: int, colour: tuple | None = None, far: float = np.log(10)):
        self.names[where], self.far[where] = name, far
        if colour:
            self.picture[where] = colour

    def missed(self) -> np.ndarray:
        return posts.missed(self.names, self.picture, self.far, self.ground)


def is_the_post(found: np.ndarray, street: Street) -> bool:
    rows = np.flatnonzero(found.any(1))
    near = np.abs(street.columns - 130 - 0.03 * (street.rows - 90)) < 5
    return found[street.post].mean() > 0.8 and not found[~near].any() and abs(rows[-1] - FOOT) < 15


@pytest.mark.parametrize("wrong", [0, 0.3])
@pytest.mark.parametrize("to", [FOOT, HIGH])
def test_a_sign_gets_its_post_down_to_the_ground(wrong, to):
    """And no longer, though a wet road shows it a second time, upside down."""
    street = Street(wrong, to=to)
    assert is_the_post(street.missed(), street)


def test_somebody_beside_it_does_not_hide_a_post():
    """The outline of a person often has it inside."""
    street = Street()
    somebody = (street.rows > 145) & (street.rows < 215) & (abs(street.columns - 143) < 12)
    street.put(somebody & ~street.line, WALKER, (70, 60, 60))
    street.put(somebody, WALKER)
    assert is_the_post(street.missed(), street)


def test_the_post_is_not_the_bright_rim_beside_it():
    street = Street(contrast=130)
    off = np.abs(street.columns - 130 - 0.03 * (street.rows - 90))
    street.picture[(off >= 1.5) & (off < 4.5) & (street.rows >= 90) & (street.rows < FOOT)] = 240
    found = street.missed()
    assert is_the_post(found, street) and (found & street.post).sum() > 0.7 * found.sum()


def test_a_strip_stands_out_by_the_side_that_is_more_like_it():
    """Else the bright rim of a dark thing would be as good as a post."""
    picture, nobody = np.full((5, 40, 3), 190.0), np.zeros((5, 40), bool)
    picture[:, :18], picture[:, 18:23] = 60, 200
    (rim, sky), post = posts.stands_out(picture, nobody, np.array([20, 32]), 5)[0], picture.copy()
    post[:, :18] = 190
    post[:, 18:23] = 60
    assert 5 < rim < 15 and sky < 1
    assert np.allclose(posts.stands_out(post, nobody, np.array([20]), 5), 130)


def test_nothing_is_found_where_there_is_no_post():
    street = Street(contrast=0)
    assert not street.missed().any()
    street.picture[(street.rows >= 90) & (street.columns > 130)] -= 80  # the edge of something
    assert not street.missed().any()
    # The name of a street hangs from an arm, and a line far behind it is not its post.
    assert not Street(size=(14, 70)).missed().any()


def test_a_post_behind_a_car_does_not_end_in_front_of_it():
    street = Street(to=HIGH)
    street.put((street.rows > 185) & (street.rows < 229), CAR, (90, 90, 160), np.log(9))
    assert not street.missed()[186:].any()


def test_the_pieces_of_a_post_become_one():
    street = Street(size=(1, 1), to=HIGH)
    street.put(street.line & (street.rows < 110), POST)
    assert not street.missed().any()  # without a sign nobody knows where on the road it ends
    street.put(street.line & (street.rows >= 160) & (street.rows < FOOT), POST)
    found = street.missed()
    gap = street.line & (street.rows >= 110) & (street.rows < 160)
    assert found[gap].mean() > 0.8 and not found[: 110 - 5].any() and not found[165:].any()


def test_the_frames_before_and_after_help_where_a_post_can_hardly_be_seen():
    street, faint = Street(), Street(contrast=9)
    others = [(later, posts.signs(street.names, street.missed())) for later in (-2, -1, 1)]
    none = faint.missed()
    assert not none.any()
    assert is_the_post(posts.again(faint.names, faint.picture, none, others), faint)
    assert not posts.again(faint.names, faint.picture, none, others[:1]).any()  # one alone may be wrong
    nothing = Street(contrast=0)
    assert not posts.again(nothing.names, nothing.picture, none, others).any()
