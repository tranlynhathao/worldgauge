"""The street on a world made by hand, of which every pixel is known."""

import io
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_judge import LENS, Road

from worldgauge import _core, lidar, street
from worldgauge.scene import HEIGHT, WIDTH, Lens, Object

WEB = Path(__file__).parents[1] / "web"


class Drive(Road):
    """The camera moves 7 m along a grey road towards a wall 40 m away. A red car goes the same way, and somebody
    in green comes towards it."""

    def __init__(self):
        super().__init__({})
        self.lens = Lens.of(LENS)

    def camera_pose(self, frame: int) -> np.ndarray:
        pose = super().camera_pose(frame)
        pose[:3, 3] += (100 + frame * 0.06, 50, 7)
        return pose

    def objects(self, frame: int) -> list[Object]:
        car, walker = np.eye(4), np.eye(4)
        car[:3, 3], walker[:3, 3] = (112 + frame * 0.09, 53, 7.8), (118 - frame * 0.02, 47, 7.85)
        return [
            Object(id="car", kind="Automobile", moving=True, size=np.array([4.5, 1.9, 1.6]), pose=car),
            Object(id="walker", kind="Person", moving=True, size=np.array([0.6, 0.6, 1.7]), pose=walker),
        ]

    def paint(
        self, frame: int, pixels: np.ndarray, *, without: str = ""
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How far away each pixel is, its colour, and its class of Cityscapes."""
        pose = self.camera_pose(frame)
        rays, eye = self.camera.rays(pixels) @ pose[:3, :3].T, pose[:3, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            to_road = np.where(rays[:, 2] < 0, (7 - eye[2]) / rays[:, 2], np.inf)
            to_wall = np.where(rays[:, 0] > 0, (140 - eye[0]) / rays[:, 0], np.inf)
            to_wall[eye[2] + rays[:, 2] * to_wall > 13] = np.inf
            to_things = []
            for o in self.objects(frame):
                sides = (o.pose[:3, 3] + np.array([[-0.5], [0.5]]) * o.size - eye)[:, None] / rays
                near, far = sides.min(0).max(1), sides.max(0).min(1)
                to_things.append(np.where((near < far) & (near > 0) & (o.id != without), near, np.inf))
        away = np.min([to_road, to_wall, *to_things], 0)
        place = eye + rays * np.where(np.isfinite(away), away, 0)[:, None]
        colour, what = np.tile([0.55, 0.7, 0.9], (len(rays), 1)), np.full(len(rays), 10)
        road, wall, car, walker = (np.isfinite(away) & (away == to) for to in (to_road, to_wall, *to_things))
        colour[road] = 0.35 + 0.1 * np.sin(place[road][:, :1])
        colour[wall] = np.array([0.7, 0.5, 0.3]) + 0.1 * np.sin(place[wall][:, 1:2])
        colour[car], colour[walker] = (0.8, 0.1, 0.1), (0.1, 0.7, 0.2)
        what[road], what[wall], what[car], what[walker] = 0, 2, 13, 11
        return away, colour, what


@pytest.fixture(scope="module")
def built():
    before, street.KEYS = street.KEYS, np.array([0, 30, 60, 90, 120])
    drive, pixels = Drive(), street._pixels()
    x, y = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    frames = {}
    for f in (0, 30, 45, 60, 90, 120):
        picture = drive.paint(f, np.c_[x.ravel(), y.ravel()])[1]
        frames[f] = (picture.reshape(HEIGHT, WIDTH, 3) * 255).round().astype(np.uint8)
    seen = [drive.paint(f, pixels) for f in street.KEYS]
    shape, count = (len(seen), street.HIGH, street.WIDE), len(pixels)
    first, rays = np.linalg.inv(drive.camera_pose(0)), drive.camera.rays(pixels)
    # The network takes the car to be further away than it is and the road to be closer, and does not notice that
    # somebody is there.
    wrong = {13: 1.06, 11: 2.0, 0: 0.93}
    seen = [(away * np.select([what == k for k in wrong], wrong.values(), 1), c, what) for away, c, what in seen]
    # At first it sees something in the air that is not there.
    x, y = ((pixels - (WIDTH / 2 - 120, HEIGHT / 2 - 60)) / (30, 20)).T
    seen[0][0][ghost := np.hypot(x, y) < 1], seen[0][1][ghost], seen[0][2][ghost] = 9, (1, 0, 1), 2
    place = [rays * away[:, None] @ (p := first @ drive.camera_pose(f))[:3, :3].T + p[:3, 3]
             for f, (away, _, _) in zip(street.KEYS, seen, strict=True)]  # fmt: skip
    size = np.stack([np.minimum(away, 100) / 700 for away, _, _ in seen])
    network = {
        "position": np.stack(place).reshape(*shape, 3).astype(np.float32),
        "turn": np.broadcast_to(np.float16([1, 0, 0, 0]), (*shape, 4)),
        "size": np.repeat(size, 3).reshape(*shape, 3).astype(np.float16),
        "opacity": np.full(shape, 0.9, np.float16),
        "colour": np.stack([colour for _, colour, _ in seen]).reshape(*shape, 3).astype(np.float16),
        "kind": np.zeros(shape, np.uint8),
        "affine": np.eye(3, 4, dtype=np.float32)[None],
    }
    classes = np.stack([what for _, _, what in seen]).reshape(shape).astype(np.uint8)
    assert count == street.WIDE * street.HIGH
    earth = lidar.Ground(np.array([40.0, -20]), np.full((640, 560), 7.0), np.zeros((640, 560), np.float32))
    yield street.build(drive, network, classes, frames, earth), frames
    street.KEYS = before


def test_the_street_looks_like_the_video_between_its_key_frames(built):
    world, frames = built
    assert street.likeness(world, {45: frames[45]})[45] > 27


def test_a_car_moves_on_its_own(built):
    world, _ = built
    assert ("car", -1) in world.things
    mine = world.cloud[world.cloud.thing == world.things.index(("car", -1))]
    assert len(mine) > 200
    size = np.array([4.5, 1.9, 1.6])
    assert (np.abs(mine.place) < 0.62 * size + 0.31).all()  # the video may have it 12 % longer at either end
    # The camera only sees its back and its right side. The rest is there too.
    for axis, side in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1)):
        assert (mine.place[:, axis] * side > 0.4 * size[axis]).sum() > 20
    red = np.abs(world.cloud.colour - (0.8, 0.1, 0.1)).max(1) < 0.05
    assert not (red & (world.cloud.thing == 0)).any()


def test_what_all_other_frames_look_through_is_left_out(built):
    world, _ = built
    assert not (np.abs(world.cloud.colour - (1, 0, 1)).max(1) < 0.3).any()


def test_what_is_seen_between_people_is_not_as_close_as_they_are():
    what, away = np.full((60, 80), 2), np.full((60, 80), 30.0)
    what[10:50, 30:36] = what[10:50, 50:56] = 11
    away[10:50, 24:60] = 10  # the wall between them and next to them, and the road at their feet
    what[45:], away[45:, :24] = 0, 10
    pulled = street._pulled(away, what)
    assert pulled[12:44, 36:50].all() and pulled[12:44, 24:30].all()
    assert not pulled[45:].any() and not pulled[:, :10].any() and not pulled[what == 11].any()


def test_the_borders_between_classes_are_where_the_picture_changes():
    rng, true = np.random.default_rng(4), np.full((90, 120), 10)
    true[60:], true[20:70, 40:44], true[30:60, 70:100] = 0, 5, 2
    colours = {10: (0.6, 0.7, 0.9), 0: (0.4, 0.4, 0.4), 5: (0.1, 0.1, 0.1), 2: (0.7, 0.4, 0.3)}
    picture = np.stack(
        [np.select([true == k for k in colours], [c[i] for c in colours.values()]) for i in range(3)], 2
    )
    picture = (picture + rng.normal(size=picture.shape) * 0.02).astype(np.float32)
    given = true.copy()
    for k in (1, 2, 3):  # the pole and the wall begin too far to the left
        given[:, :-k] = np.where(np.isin(true[:, k:], (2, 5)), true[:, k:], given[:, :-k])
    off = given != true
    assert off.sum() > 200 and (street._outlined(given, picture) != true).sum() < 0.12 * off.sum()


def test_the_sky_between_twigs_is_not_a_part_of_the_tree():
    what, picture = np.full((60, 80), 10), np.full((60, 80, 3), 0.8) + np.linspace(0, 0.1, 80)[:, None]
    what[10:50, 20:60], what[50:] = 8, 0
    picture[10:50, 20:60:5] = picture[50:] = 0.2
    share = street._airy(what, picture)
    assert (share[10:50, 20:60:5] == 1).all() and (share[50:] == 1).all()
    assert (share[12:48, 22:58:5] == 0).all()
    assert (street._airy(np.full((60, 80), 8), picture) == 1).all()  # without any sky there is none between them


class Signed(Drive):
    """The same road with a striped board on a post. The network has it a little off, each time another way."""

    def paint(self, frame: int, pixels: np.ndarray, **_) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        away, colour, what = super().paint(frame, pixels)
        pose = self.camera_pose(frame)
        rays, eye = self.camera.rays(pixels) @ pose[:3, :3].T, pose[:3, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            to = np.where(rays[:, 0] > 0, (110 - eye[0]) / rays[:, 0], np.inf)
            _, y, z = (eye + rays * np.where(np.isfinite(to), to, 0)[:, None]).T
        board = (np.abs(y - 46.5) < 0.4) & (np.abs(z - 9) < 0.4) & (to < away)
        post = (np.abs(y - 46.5) < 0.04) & (z > 7) & (z < 8.6) & (to < away)
        colour[board] = np.where((y * 5 % 1 < 0.5)[board, None], (0.9, 0.9, 0.9), (0.7, 0.05, 0.05))
        colour[post], what[board], what[post] = 0.12, 7, 5
        away = np.where(board | post, to, away)
        return away, colour, what


def test_a_sign_is_as_the_sharpest_frame_shows_it_and_stands_on_a_post(monkeypatch):
    from scipy import ndimage

    monkeypatch.setattr(street, "KEYS", np.array([0, 40, 80]))
    drive, pixels, frames, seen = Signed(), street._pixels(), {}, []
    x, y = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    for f, off, blur in ((0, 1.03, 2), (40, 1.0, 0.1), (80, 0.96, 4)):
        picture = drive.paint(f, np.c_[x.ravel(), y.ravel()])[1].reshape(HEIGHT, WIDTH, 3)
        frames[f] = (ndimage.gaussian_filter(picture, (blur, blur, 0)) * 255).round().astype(np.uint8)
        away, _, what = drive.paint(f, pixels)
        pose = drive.camera_pose(f)
        rays = drive.camera.rays(pixels) @ pose[:3, :3].T
        away = np.where(np.isin(what, (5, 7)), off, 1) * away
        seen.append((pose[:3, 3] - drive.camera_pose(0)[:3, 3] + rays * away[:, None], what))
    shape = (3, street.HIGH, street.WIDE)
    position, classes = np.stack([p for p, _ in seen]).reshape(*shape, 3), np.stack([w for _, w in seen])
    classes, earth = classes.reshape(shape), lidar.Ground(np.array([-20.0, -20]), np.full((200, 200), -1.5), None)
    world = street.Street(drive, None, [("", -1)], np.zeros((2, 4, 3)), np.zeros((HEIGHT, WIDTH), bool))
    signs, taken = street._signs(world, classes, position, np.zeros(shape[1:], bool), frames, earth)
    board, post = signs
    np.testing.assert_allclose(np.median(board.place, 0), [10, -3.5, 0.5], atol=0.05)
    assert np.ptp(board.place[:, 0]) < 0.15 and np.ptp(board.place[:, 1]) == pytest.approx(0.8, abs=0.08)
    white, red = (np.abs(board.colour - c).max(1) < 0.12 for c in ((0.9, 0.9, 0.9), (0.7, 0.05, 0.05)))
    assert white.mean() > 0.3 and red.mean() > 0.3
    ends = post.place[:, 2].min(), post.place[:, 2].max()
    assert ends[0] == pytest.approx(-1.5) and ends[1] == pytest.approx(0.12, abs=0.06)
    assert np.abs(post.place[:, 1] + 3.5).max() < 0.1 and np.abs(post.colour - 0.12).max() < 0.05
    assert taken[classes == 7].all() and taken[classes == 5].mean() > 0.95 and not taken[classes < 5].any()


def test_a_car_that_the_video_shows_elsewhere_is_neither_learned_from_nor_painted_over(built):
    world, frames = built
    astray = replace(world, fits={"car": np.array([1, 0.2, 1, np.inf, 1])})
    car = world.things.index(("car", -1))
    assert [astray.beside(f) for f in (0, 10, 30, 45, 60, 75)] == [[], [car], [car], [car], [], []]
    drive, pixels = Drive(), street._pixels()
    classes = np.stack([drive.paint(f, pixels)[2].reshape(street.HIGH, street.WIDE) for f in street.KEYS])
    for shown, share in ((world, 0.6), (astray, 0)):
        steps = street.details(shown, frames, classes)[1][HEIGHT // 2 : HEIGHT]
        mine = street._enlarge(classes[1] == 13)[1::2, 1::2]
        assert (steps[mine] > 0).mean() >= share if share else (steps[mine] > 0).mean() < 0.02


def test_somebody_stands_where_their_box_is_although_the_network_missed_them(built):
    world, _ = built
    assert [key for name, key in world.things if name == "walker"] == [0, 1, 2, 3, 4]
    mine = world.cloud[world.cloud.thing == world.things.index(("walker", 2))]
    assert (np.abs(mine.place) < np.array([0.6, 0.6, 1.7]) / 2 + 0.2).all()
    assert np.ptp(mine.place[:, 2]) > 1.5 and np.ptp(mine.place[:, 1]) > 0.5
    assert (np.abs(mine.colour - (0.1, 0.7, 0.2)).max(1) < 0.05).mean() > 0.9


def test_the_ground_has_no_hole_where_the_car_stood(built):
    world, _ = built
    x, y = (world.cloud.place[world.cloud.size[:, 2] < 0.005][:, :2]).T
    cells = np.histogram2d(x, y, bins=(16, 8), range=((8, 16), (1, 5)))[0]
    assert (cells > 0).all()


def test_there_is_ground_where_nobody_looked(built):
    world, _ = built
    flat = world.cloud.place[world.laid]
    assert ((np.abs(flat[:, 0] + 5) < 2) & (np.abs(flat[:, 1]) < 5)).sum() > 1000
    np.testing.assert_allclose(flat[:, 2], -1.5, atol=0.05)


def test_the_light_of_the_frames_is_evened_out():
    rng, rays, colours = np.random.default_rng(8), [], []
    for change in (0.1, -0.1):
        ray = rng.normal(size=(90000, 3))
        ray = ray[(ray[:, 2] > 0) & ((change > 0) | (ray[:, 0] > 0))]  # the second frame knows half of the sky
        rays.append(ray / np.linalg.norm(ray, axis=1, keepdims=True))
        colours.append(np.full((len(ray), 3), 0.5 + change))
    all_of = [np.ones(len(ray)) for ray in rays]
    around = street.surroundings(rays, colours, [one > 0 for one in all_of], all_of, 64)
    assert np.ptp(around[2:28]) < 0.02


class Elsewhere(Drive):
    """The same world for a camera that stands at one place, given from where the car's camera was at first."""

    def __init__(self, pose: np.ndarray, lens):
        super().__init__()
        self.pose, self.camera = pose.copy(), lens
        self.pose[:3, 3] += Drive.camera_pose(self, 0)[:3, 3]

    def camera_pose(self, _: int) -> np.ndarray:
        return self.pose

    def picture(self, frame: int) -> np.ndarray:
        high, wide = self.camera.height, self.camera.width
        x, y = np.meshgrid(np.arange(wide) + 0.5, np.arange(high) + 0.5)
        colour = self.paint(frame, np.c_[x.ravel(), y.ravel()])[1].reshape(high, wide, 3)
        return (colour * 255).round().astype(np.uint8)


def test_fitting_brings_it_closer(built):
    world, frames = built
    fitted = replace(world)
    street.fit(fitted, {f: v for f, v in frames.items() if f != 45}, 18)
    assert street.likeness(fitted, {45: frames[45]})[45] > street.likeness(world, {45: frames[45]})[45]
    # Behind the start no frame shows the ground, so it keeps the colour it was laid with.
    before, after = (w.cloud[w.laid & (w.cloud.place[:, 0] < -2)] for w in (world, fitted))
    assert len(before) == len(after) > 1000
    np.testing.assert_array_equal(before.colour, after.colour)


def test_a_picture_without_bend_shows_what_a_camera_there_sees(tmp_path):
    from PIL import Image

    drive, frame, (wide, high) = Drive(), 40, (WIDTH * 3 // 2, HEIGHT * 3 // 2)
    x, y = np.meshgrid((np.arange(wide) + 0.5) / 1.5, (np.arange(high) + 0.5) / 1.5)
    picture = drive.paint(frame, np.stack([x, y], -1).reshape(-1, 2))[1].reshape(high, wide, 3)
    Image.fromarray((picture * 255).round().astype(np.uint8)).save(tmp_path / "040.jpg", quality=97)
    [view] = street.views(drive, tmp_path, size=(1024, 576))
    there = Elsewhere(view.pose, street.unbent(1024, 576)).picture(frame) / 255
    assert view.frame == frame and np.abs(there - view.picture / 255).mean() < 0.01


@pytest.mark.parametrize("moving", [False, True])
def test_a_film_keeps_its_pictures_and_how_far_away_things_are(tmp_path, monkeypatch, moving):
    import av
    from PIL import Image

    monkeypatch.syspath_prepend(WEB.parent / "rebuild")
    monkeypatch.delitem(sys.modules, "film", raising=False)
    import film

    count, high, wide = 15, 72, 128
    y, x = np.mgrid[:high, :wide]
    pictures = [np.stack([x + 3 * i, 2 * y + i, 200 - x], -1).clip(0, 255).astype(np.uint8) for i in range(count)]
    far = np.arange(count * 9 * 16).reshape(count, 9, 16).astype(np.uint8)
    for i, picture in enumerate(pictures):
        Image.fromarray(picture).save(tmp_path / f"{i:03}.png")
    given = [{"at": 2 * i, "stood": [i + 0.25, *range(11)]} for i in range(count)]
    (tmp_path / "views.json").write_text(json.dumps({"map": [16, 9], "pictures": given}))
    far.tofile(tmp_path / "far.bin")
    monkeypatch.setattr(
        sys, "argv", ["film", *[str(tmp_path)] * 2, str(tmp_path / "x.film"), *["--moving"] * moving]
    )
    film.main()

    data = (tmp_path / "x.film").read_bytes()
    start = 8 + int.from_bytes(data[4:8], "little")
    about = json.loads(data[8:start])
    assert data[:4] == b"WGFM" and start % 4 == 0 and about["size"] == [wide, high]
    assert [p[0] for p in about["pictures"]] == [2 * i for i in range(count)]
    assert [p[2:] for p in about["pictures"]] == [view["stood"] for view in given]
    sheet = np.asarray(Image.open(io.BytesIO(data[start:][: about["map"][2]])).convert("L"))
    for i in range(count):
        np.testing.assert_array_equal(sheet[i // 8 * 9 :][:9, i % 8 * 16 :][:, :16], far[i])
    parts = film.taken(tmp_path / "x.film")[1]
    assert sum(map(len, parts)) == len(data) - start - about["map"][2]
    if moving:
        assert about["codec"].startswith("avc1.") and about["alone"] == 12
        # The last pictures can be read from the last one that stands alone, without those before it.
        with av.open(io.BytesIO(b"".join(parts[12:])), format="h264") as rest:
            seen = [
                frame.reformat(format="rgb24", src_colorspace="ITU709").to_ndarray()
                for frame in rest.decode(video=0)
            ]
        kept = pictures[12:]
    else:
        kept, seen = pictures, [np.asarray(Image.open(io.BytesIO(part)).convert("RGB")) for part in parts]
    assert len(seen) == len(kept)
    for one, other in zip(seen, kept, strict=True):
        assert np.abs(one.astype(int) - other).mean() < 4


def test_with_what_is_left_over_a_packed_street_is_the_video(built):
    world, frames = built
    left, steps = street.details(world, frames)
    packed = replace(world, cloud=street.unpack(street.pack(world))[0])
    for j in (0, 4):
        picture, away = packed.draw(int(street.KEYS[j]), far=True, shown={j})
        again = picture + (left[j * HEIGHT :][:HEIGHT] / 255 - 0.5) * 2
        assert np.abs(again - frames[street.KEYS[j]] / 255).max() < 0.02
        half = steps[j * HEIGHT // 2 :][: HEIGHT // 2]
        edge, near = half == 0, np.isfinite(away[1::2, 1::2]) & (half > 0)
        assert 0 < edge.mean() < 0.06  # the outlines of things fit from nowhere else
        np.testing.assert_allclose(400 ** ((half[near] - 1.0) / 254), away[1::2, 1::2][near], rtol=0.013)
    assert (steps[len(street.KEYS) * HEIGHT // 2 :] == 255).all()


def test_the_bonnet_and_its_shade_are_left_out(built):
    world, frames = built
    row = np.arange(HEIGHT)[:, None]
    world = replace(world, bonnet=np.broadcast_to(row >= 560, (HEIGHT, WIDTH)))  # it is taken for a little larger
    shaded = {f: np.where((row >= 540)[..., None], v * 0.6, v).astype(np.uint8) for f, v in frames.items()}
    left, steps = (v.reshape(-1, *v.shape[1:]) for v in street.details(world, shaded))
    first = left[:HEIGHT] / 127.5 - 1
    assert np.abs(first[600:]).max() < 0.01
    assert (
        np.abs(np.median(first[545:575], (0, 1))).max()
        < 0.03
        < 0.1
        < np.abs(shaded[0] - frames[0] * 1.0)[545:575].mean() / 255
    )
    trust = steps[len(street.KEYS) * HEIGHT // 2 :, 0]
    assert (
        (trust[: 520 // 2] == 255).all()
        and (np.diff(trust.astype(int)) <= 0).all()
        and (trust[590 // 2 :] == 0).all()
    )


def test_a_drawing_is_the_sum_of_its_gaussians():
    rng, camera = np.random.default_rng(3), Lens.of(LENS).camera()
    away, pixels = rng.uniform(3, 12, 6), rng.uniform((300, 200), (900, 500), (6, 2))
    place = camera.rays(pixels) * away[:, None]
    size, opacity = rng.uniform(0.05, 0.3, 6), rng.uniform(0.3, 0.9, 6)
    colour, turn = rng.uniform(size=(6, 3)), np.tile(np.float32([1, 0, 0, 0]), (6, 1))
    arrays = [np.ascontiguousarray(a, np.float32) for a in (place, turn, np.c_[size, size, size], opacity, colour)]
    drawn = camera.draw(np.zeros(6, np.uint16), *arrays, np.eye(4)[None], 0.3)
    at = np.stack(np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5), -1)
    wanted = np.zeros((HEIGHT, WIDTH, 4))
    for i in np.argsort(away):
        step = 1e-5 * np.eye(3)
        slope = (camera.project(place[i] + step) - camera.project(place[i] - step)).T / 2e-5
        off = at - camera.project(place[i : i + 1])[0]
        far = np.einsum(
            "hwi,ij,hwj->hw", off, np.linalg.inv(size[i] ** 2 * slope @ slope.T + 0.3 * np.eye(2)), off
        )
        share = np.where(far <= 9, opacity[i] * np.exp(-far / 2), 0) * (1 - wanted[..., 3])
        wanted += share[..., None] * np.r_[colour[i], 1]
    np.testing.assert_allclose(drawn[..., :4], wanted, atol=1e-4)


SCRIPT = """
import { readFileSync } from 'node:fs';
const { load } = await import(process.argv[1]);
globalThis.onmessage = null; globalThis.postMessage = ({ orders }) => { globalThis.order = [...orders[0]]; };
await import(process.argv[2]);
const street = await load('data:application/gzip;base64,' + readFileSync(0).toString('base64'));
onmessage({ data: { name: 'a', ...street } });
const poses = new Float32Array([1, 0, 0, 5, 0, 1, 0, 0, 0, 0, 1, 0, ...Array(12).fill(NaN)]);
const view = { eye: [0, 0, 0], ahead: [1, 0, 0], side: [0, -1, 0], up: [0, 0, 1], wide: 9, tall: 9 };
onmessage({ data: { names: ['a'], poses: { a: poses }, ...view } });
const { things, words, chunks } = street;
console.log(JSON.stringify({ order, things, words: [...words], chunks: [...chunks] }));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_the_viewer_reads_and_sorts_what_was_packed():
    rng, count = np.random.default_rng(5), 300
    turn = rng.normal(size=(count, 4))
    code = np.arange(count)
    cloud = street.Cloud(
        (code >= 200).astype(np.uint16),
        rng.uniform((2, -9, -3), (60, 9, 3), (count, 3)),
        turn / np.linalg.norm(turn, axis=1, keepdims=True),
        np.exp(rng.uniform(-6, -1, (count, 3))),
        np.full(count, 0.8),
        np.c_[code % 256, code // 256, np.zeros(count)] / 255,
    )
    world = street.Street(None, cloud, [("", -1), ("7", 3)], np.zeros((2, 4, 3)), np.zeros((1, 1), bool))
    command = [
        "node",
        "--input-type=module",
        "-e",
        SCRIPT,
        (WEB / "street.js").as_uri(),
        (WEB / "sort.js").as_uri(),
    ]
    said = json.loads(subprocess.run(command, input=street.pack(world), capture_output=True, check=True).stdout)
    assert said["things"] == [{"object": "", "key": -1}, {"object": "7", "key": 3}]
    words, chunks = np.array(said["words"]).reshape(-1, 4), np.array(said["chunks"]).reshape(-1, 4, 4)
    real = words[:, 3] >> 24 > 0
    which = words[:, 3] & 0xFFFF
    assert sorted(which[real]) == list(code)

    def opened(word, low, high):
        steps = np.stack([word >> 21, word >> 11 & 1023, word & 2047], 1) / (2047, 1023, 2047)
        return low + (high - low) * steps

    boxes = chunks[np.arange(len(words)) // 64]
    place = opened(words[:, 0], boxes[:, 0, :3], boxes[:, 1, :3])
    np.testing.assert_allclose(place[real], cloud.place[which[real]], atol=0.03)
    size = opened(words[:, 2], boxes[:, 2, :3], boxes[:, 3, :3])
    np.testing.assert_allclose(size[real], np.log(cloud.size[which[real]]), atol=0.01)
    np.testing.assert_array_equal(boxes[real, 0, 3], cloud.thing[which[real]])
    # The second thing is away, the first one stands 5 m further ahead, and the furthest Gaussian comes first.
    order = np.array(said["order"])
    assert set(which[order][real[order]]) == set(range(200))
    assert (np.diff(place[order, 0]) < 0.01).all()


def test_a_turn_becomes_a_quaternion_and_back():
    q = np.random.default_rng(6).normal(size=(500, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    again = street.quaternion(street._matrices(q))
    np.testing.assert_allclose(np.abs((q * again).sum(1)), 1, atol=1e-9)


def test_the_core_wants_as_many_poses_as_things():
    one = [np.zeros((1, n), np.float32) for n in (3, 4, 3)] + [
        np.zeros(1, np.float32),
        np.zeros((1, 3), np.float32),
    ]
    with pytest.raises((ValueError, IndexError)):
        _core.Fit(np.zeros(2, np.uint16), *one)


def test_a_straight_picture_has_every_place_where_the_lens_saw_it():
    drive, frame = Drive(), 40
    places, stood = street.straight(drive, 640, 360), street.stood(drive)
    eye, (right, up, ahead) = stood[frame, :3], stood[frame, 3:].reshape(3, 3)
    across, along = np.random.default_rng(5).uniform((-9, -5), (9, 5), (300, 2)).T[..., None]
    away = 20 * ahead + across * right + along * up
    focal = 180 / np.tan(0.5)
    x, y = 320 + focal * (away @ right) / (away @ ahead), 180 - focal * (away @ up) / (away @ ahead)
    back = np.linalg.inv(drive.camera_pose(frame))
    seen = drive.camera.project((drive.camera_pose(0)[:3, 3] + eye + away) @ back[:3, :3].T + back[:3, 3])
    found = (places[y.astype(int), x.astype(int)] + 1) * (WIDTH / 2, HEIGHT / 2)
    np.testing.assert_allclose(found, seen, atol=3)  # a pixel of this picture is about two of the video's
    assert np.abs(places).max() < 1  # the video fills all of it
