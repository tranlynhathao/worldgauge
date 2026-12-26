"""People cut out of one picture and pasted into another, both drawn by hand."""

import numpy as np
import pytest

from worldgauge import overlap, paste
from worldgauge.detect import Detection
from worldgauge.judge import Finding, Look
from worldgauge.scene import HEIGHT, WIDTH, Sight

SOMEBODY = np.array([600.0, 300.0, 640.0, 400.0])
NOTHING = np.zeros((HEIGHT, WIDTH), bool)
PERSON = overlap.PEOPLE[0]


def street(low: int = 40, high: int = 200) -> np.ndarray:
    """Stripes, so that something stands out everywhere."""
    stripes = np.where(np.arange(WIDTH) // 24 % 2, high, low)
    return np.broadcast_to(stripes[:, None], (HEIGHT, WIDTH, 3)).astype(np.uint8)


def with_somebody() -> tuple[np.ndarray, np.ndarray]:
    """A frame with a red figure in SOMEBODY's box, narrow at the head, and the class of every pixel."""
    frame, classes = street().copy(), np.zeros((HEIGHT, WIDTH), np.uint8)
    for part in (np.s_[300:320, 612:628], np.s_[320:400, 600:640]):
        frame[part], classes[part] = (220, 20, 20), PERSON
    return frame, classes


@pytest.mark.parametrize("radius", [0.4, 3, 6.5, 7, 40])
def test_blurring_spreads_every_pixel_as_a_bell_curve(radius):
    rng, size = np.random.default_rng(5), (150, 190, 3)
    picture = rng.integers(0, 256, size).astype(np.float32)
    away = np.arange(-int(3 * radius) or -1, (int(3 * radius) or 1) + 1)
    bell = np.exp(-0.5 * (away / radius) ** 2) / np.exp(-0.5 * (away / radius) ** 2).sum()
    out = paste.blurred(picture, radius)
    assert out.shape == size and out.dtype == np.float32
    for y, x in rng.integers(0, size[:2], (40, 2)):
        rows, columns = np.clip(y + away, 0, size[0] - 1), np.clip(x + away, 0, size[1] - 1)
        assert out[y, x] == pytest.approx(bell @ (picture[rows][:, columns].transpose(2, 0, 1) @ bell).T, abs=1e-3)


@pytest.fixture
def cutout() -> paste.Cutout:
    made = paste.cut("a_1_2_0_Sunny", 5, *with_somebody(), SOMEBODY)
    assert made is not None
    return made


def test_somebody_is_cut_out_along_their_edge(cutout):
    assert cutout.cover.shape == (104, 44)  # with an empty edge of two pixels
    assert (
        cutout.cover[2 + 60, 2 + 20] == pytest.approx(1)
        and cutout.cover[2 + 10, 2 + 2] == 0
        and cutout.cover[0].max() == 0
    )
    assert (cutout.pixels[2 + 60, 2 + 20] == (220, 20, 20)).all()


@pytest.mark.parametrize("missing", [np.s_[:340], np.s_[340:]])
def test_nobody_is_cut_out_in_part(missing):
    frame, classes = with_somebody()
    classes[missing] = 0
    assert paste.cut("a_1_2_0_Sunny", 5, frame, classes, SOMEBODY) is None


def test_whoever_goes_on_beyond_the_box_is_not_cut_out():
    frame, classes = with_somebody()
    classes[380:450, 610:630] = PERSON
    assert paste.cut("a_1_2_0_Sunny", 5, frame, classes, SOMEBODY) is None


def test_only_people_whom_nobody_hides_are_taken():
    def of(kind: str, *box: float, score: float = 0.9, shown: float = 0.6) -> Detection:
        return Detection(kind, score, np.array(box, float), shown)

    free = of("person", 600, 300, 640, 400)
    assert len(paste.standing([free, of("person", 700, 300, 740, 400)])) == 2
    assert paste.standing([free, of("person", 630, 300, 670, 400)]) == []
    assert len(paste.standing([free, of("car", 500, 300, 700, 390)])) == 1  # stands before it
    assert paste.standing([free, of("car", 500, 330, 700, 420)]) == []  # stands behind it
    assert paste.standing([of("person", 600, 300, 640, 400, shown=0.1)]) == []
    assert paste.standing([of("person", 600, 300, 610, 330)]) == []


def test_somebody_pasted_has_the_size_of_the_place_and_touches_nothing_else(cutout):
    before, outline = street(), np.array([300.0, 200.0, 330.0, 250.0])
    after = paste.pasted(before, cutout, outline, NOTHING)
    changed = (after != before).any(-1)
    left, top, right, bottom = paste.place(cutout, outline)
    rows, columns = np.flatnonzero(changed.any(1)), np.flatnonzero(changed.any(0))
    assert top - 1 <= rows[0] and rows[-1] <= bottom + 1 and left - 1 <= columns[0] and columns[-1] <= right + 1
    assert rows[-1] - rows[0] == pytest.approx(0.92 * 50, abs=5)
    middle = after[235, 315].astype(int)
    assert middle[0] > middle[1] + 100  # still red


def test_somebody_pasted_is_as_faint_as_everything_there(cutout):
    outline = np.array([300.0, 200.0, 330.0, 250.0])
    gone = np.abs(paste.pasted(street(198, 200), cutout, outline, NOTHING).astype(int) - 199).max()
    assert gone <= 5


def test_what_stands_before_the_place_hides_them(cutout):
    hidden, outline = NOTHING.copy(), np.array([300.0, 200.0, 330.0, 250.0])
    hidden[225:] = True
    after = paste.pasted(street(), cutout, outline, hidden)
    assert (after[225:] == street()[225:]).all() and (after[:225] != street()[:225]).any()


def test_only_those_who_are_drawn_and_nearer_hide_the_place():
    def of(left: int) -> np.ndarray:
        shape = NOTHING.copy()
        shape[:, left : left + 10] = True
        return shape

    shapes = {"here": of(0), "nearer": of(20), "farther": of(40), "gone": of(60)}
    far = {"here": 20.0, "nearer": 10.0, "farther": 30.0, "gone": 10.0}
    sights = {key: Sight(SOMEBODY, 4000.0, 1.0, SOMEBODY, distance) for key, distance in far.items()}
    assert (paste.hidden(sights, shapes, "here", {"here", "gone"}) == shapes["nearer"]).all()


def test_both_pictures_show_the_same_place(cutout):
    before, outline = street(), np.array([20.0, 20.0, 60.0, 120.0])  # in the corner
    shown = np.asarray(paste.pair(before, paste.pasted(before, cutout, outline, NOTHING), outline)).astype(int)
    left, right = shown[:, :240], shown[:, 244:]
    assert (shown[:, 240:244] == 255).all()
    assert (left[:, 200:] == right[:, 200:]).all() and np.abs(left - right).max() > 60


def test_cutouts_come_back_from_their_sheet(cutout, tmp_path):
    paste.save([cutout] * 40, tmp_path / "all.png")
    back = paste.load(tmp_path / "all.png")
    assert len(back) == 40 and back[7].video == "a_1_2_0_Sunny" and back[7].frame == 5
    assert np.abs(back[7].cover - cutout.cover).max() < 0.01
    inside = cutout.cover > 0
    assert (back[7].pixels[inside] == cutout.pixels[inside]).all()
    assert back[7].light.contrast == pytest.approx(cutout.light.contrast, abs=0.1)


def test_the_cutout_is_of_a_fitting_size_and_weather():
    light = paste.Light(np.zeros(3), 100.0)

    def of(high: int, weather: str) -> paste.Cutout:
        return paste.Cutout(f"a_1_2_0_{weather}", 0, np.zeros((high, 20, 3)), np.ones((high, 20)), light)

    some = [of(high, weather) for high in range(40, 200, 10) for weather in ("Sunny", "Night")]
    for seed in range(20):
        one = paste.alike(some, "Night", 100, np.random.default_rng(seed))
        assert 80 <= len(one.pixels) <= 160
    assert len(paste.alike(some, "Night", 20, np.random.default_rng(0)).pixels) <= 70


def test_few_frames_show_everybody_often_enough():
    looks = {"long": range(1, 121, 2), "early": range(1, 41, 2), "late": range(81, 121, 2), "short": [59, 61]}
    frames = paste.chosen(looks, 6)
    assert all(len(set(frames) & {*some}) >= min(6, len(some)) for some in looks.values())
    assert len(frames) <= 14 and paste.chosen({}, 6) == []


def test_nobody_is_missing_where_others_are_overlooked_too():
    look = Look(1, SOMEBODY, 20.0, None, None)
    assert Finding("a", "Person", [look] * 20).state == "missing"
    assert Finding("a", "Person", [look] * 20, (6, 8)).state == "missing"
    assert Finding("a", "Person", [look] * 20, (5, 8)).state == "unclear"


def test_what_is_drawn_over_a_frame_leaves_the_rest_alone():
    layer = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
    layer[300:400, 600:640] = 0, 0, 255, 255
    layer[300:400, 700:740] = 0, 0, 255, 51
    frame, new = street(), paste.over(street(), layer)
    assert (new[320:380, 610:630] == (0, 0, 255)).all()
    assert (new[320:380, 710:730] == np.rint(0.8 * frame[320:380, 710:730] + 0.2 * np.array([0, 0, 255]))).all()
    changed = np.argwhere((new != frame).any(-1))
    assert (changed.min(0) >= (298, 598)).all() and (changed.max(0) <= (401, 741)).all()
    edge = new[350, 598:602, 2].astype(int)  # as soft as a video
    assert (np.diff(edge) > 0).any() and frame[350, 600, 2] < edge[2] < 255
    assert paste.over(frame, np.zeros_like(layer)) is frame
