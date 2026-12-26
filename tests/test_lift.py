"""The view from above the camera on a world made by hand, of which every ray is known."""

import json
from functools import lru_cache
from itertools import cycle
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_judge import Road

from worldgauge import lidar, lift
from worldgauge.scene import HEIGHT, WIDTH, Object

COUNT, STEP = 13, 0.75  # frames, and metres from one to the next
ROAD, WALL, PALM, SKY, WALKER, CAR = 0, 2, 8, 10, 11, 13  # the classes of what is in it
FULL = {name: getattr(lift, name) for name in ("WIDE", "HIGH", "FOCAL", "REACH", "FRAMES", "WINDOWS", "mirrors")}


class Lane(Road):
    """The camera drives along a road towards a wall. A blue car is parked on the left, somebody in red walks on
    the right, and a grey car that is filmed too hides the road right in front."""

    def __init__(self):
        super().__init__({})

    def camera_pose(self, frame: int) -> np.ndarray:
        pose = super().camera_pose(frame)
        pose[0, 3] = frame * STEP
        return pose

    def onward(self, far: float) -> np.ndarray:
        return np.stack([self.camera_pose(f) for f in range(COUNT, COUNT + int(far / STEP))])

    def objects(self, frame: int) -> list[Object]:
        car, walker = np.eye(4), np.eye(4)
        car[:3, 3], walker[:3, 3] = (17, 4, 0.8), (15 + 0.05 * frame, -3, 0.85)
        return [
            Object(id="car", kind="Automobile", moving=False, size=np.array([4.5, 1.9, 1.6]), pose=car),
            Object(id="walker", kind="Person", moving=True, size=np.array([0.6, 0.6, 1.7]), pose=walker),
        ]

    def cast(self, eye: np.ndarray, rays: np.ndarray, frame: int, light: float = 1, spot=False, without=()):
        """How long each ray is, the colour that it meets, and its class of Cityscapes. With `spot` a shadow lies
        on the road."""
        with np.errstate(divide="ignore", invalid="ignore"):
            to_road = np.where(rays[:, 2] < 0, -eye[2] / rays[:, 2], np.inf)
            to_wall = np.where(rays[:, 0] > 0, (45 - eye[0]) / rays[:, 0], np.inf)
            to_wall[eye[2] + rays[:, 2] * to_wall > 9] = np.inf
            to_things = []
            for o in self.objects(frame):
                if o.id in without:
                    to_things.append(np.full(len(rays), np.inf))
                    continue
                sides = (o.pose[:3, 3] + np.array([[-0.5], [0.5]]) * o.size - eye)[:, None] / rays
                near, far = sides.min(0).max(1), sides.max(0).min(1)
                to_things.append(np.where((near < far) & (near > 0), near, np.inf))
        away = np.min([to_road, to_wall, *to_things], 0)
        place = eye + rays * np.where(np.isfinite(away), away, 0)[:, None]
        road, wall, car, walker = (np.isfinite(away) & (away == to) for to in (to_road, to_wall, *to_things))
        colour, what = np.tile([140.0, 170, 230], (len(rays), 1)), np.full(len(rays), SKY)
        x, y, z = place.T
        wave = 25 * np.sin(1.3 * x) * np.cos(1.1 * y)
        colour[road] = (np.array([95, 95, 100]) + wave[:, None])[road]
        colour[road & (np.abs(y - 1.6) < 0.15)] = 220, 220, 210  # a line along the road
        if spot:
            colour[road & (np.hypot(x - 8.5, y + 0.5) < 0.8)] *= 0.4
        colour[wall] = (np.array([180, 140, 90]) + 25 * np.sin(y + z)[:, None])[wall]
        colour[car], colour[walker] = (40, 60, 190), (200, 40, 40)
        what[road], what[wall], what[car], what[walker] = ROAD, WALL, CAR, WALKER
        return away, (colour * light).clip(0, 255), what


class Palms(Lane):
    """The same at night, with a dark trunk that leans before the wall, which is lit."""

    def __init__(self, foot: float, lean: float, thick: float = 0.25):
        super().__init__()
        self.foot, self.lean, self.thick = foot, lean, thick

    def cast(self, eye: np.ndarray, rays: np.ndarray, frame: int, *how, **more):
        away, colour, what = super().cast(eye, rays, frame, *how, **more)
        with np.errstate(divide="ignore", invalid="ignore"):
            to = np.where(rays[:, 0] > 0, (17 - eye[0]) / rays[:, 0], np.inf)
            _, y, z = (eye + rays * to[:, None]).T
            trunk = (to < away) & (np.abs(y - self.foot - self.lean * z) < self.thick) & (z < 7)
        colour[what == SKY], colour[trunk] = (20, 25, 35), (30, 28, 15)
        return np.where(trunk, to, away), colour, np.where(trunk, PALM, what)


class Shade(Lane):
    """The one who walks does so under the crown of a tree, and behind are a low wall and the sky."""

    def cast(self, eye: np.ndarray, rays: np.ndarray, frame: int, *how, **more):
        away, colour, what = super().cast(eye, rays, frame, *how, **more)
        high = eye[2] + rays[:, 2] * np.where(what == WALL, away, 0) > 2.5
        away[high], colour[high], what[high] = np.inf, (140, 170, 230), SKY
        with np.errstate(divide="ignore", invalid="ignore"):
            to = np.where(rays[:, 0] > 0, (14 - eye[0]) / rays[:, 0], np.inf)
            _, y, z = (eye + rays * to[:, None]).T
            crown = (to < away) & (np.abs(y + 3) < 2.5) & (z > 2.6 + 0.25 * np.sin(5 * y)) & (z < 9)
        colour[crown & ~(np.sin(9 * y) * np.sin(9 * z) > 0.8)] = 25, 35, 20  # the sky shines through it
        return np.where(crown, to, away), colour, np.where(crown, PALM, what)


class Haze(Lane):
    """The road ends in haze, which looks alike everywhere."""

    def cast(self, eye: np.ndarray, rays: np.ndarray, frame: int, *how, **more):
        away, colour, what = super().cast(eye, rays, frame, *how, **more)
        colour[what == WALL] = 140, 150, 160
        return away, colour, what


class Wood(Lane):
    """With a wood instead of the wall."""

    def cast(self, *how, **more):
        away, colour, what = super().cast(*how, **more)
        return away, colour, np.where(what == WALL, PALM, what)


class Hedge(Lane):
    """Behind the parked car stands a trunk, and far behind it lies a hedge along the whole wall."""

    def cast(self, eye: np.ndarray, rays: np.ndarray, frame: int, *how, **more):
        away, colour, what = super().cast(eye, rays, frame, *how, **more)
        for x, wide, high, dark in ((40, np.inf, 5, (30, 60, 25)), (19.5, 0.3, 9, (30, 28, 15))):
            with np.errstate(divide="ignore", invalid="ignore"):
                to = np.where(rays[:, 0] > 0, (x - eye[0]) / rays[:, 0], np.inf)
                _, y, z = (eye + rays * to[:, None]).T
                tree = (to < away) & (np.abs(y - 4) < wide) & (z > 0) & (z < high)
            away[tree], colour[tree], what[tree] = to[tree], dark, PALM
        return away, colour, what


class Beside(Lane):
    """Along the road stand a house on the left, behind the parked car, and a hedge on the right, behind the one
    who walks."""

    house = 6

    def cast(self, eye: np.ndarray, rays: np.ndarray, frame: int, *how, **more):
        away, colour, what = super().cast(eye, rays, frame, *how, **more)
        for side, high, kind, shade in ((9, self.house, WALL, (150, 120, 100)), (-7, 1.6, PALM, (60, 90, 50))):
            with np.errstate(divide="ignore", invalid="ignore"):
                to = np.where(rays[:, 1] * side > 0, (side - eye[1]) / rays[:, 1], np.inf)
                x, _, z = (eye + rays * to[:, None]).T
                hit = (to < away) & (x > 2) & (x < 40) & (z > 0) & (z < high)
            x, z = x[hit], z[hit]
            wave = 30 * np.sin(2.1 * x) * np.cos(2.7 * z) + 20 * np.sin(5.3 * x + 1.7 * z)
            away[hit], colour[hit], what[hit] = to[hit], shade + wave[:, None], kind
        return away, colour, what


class Trunk(Beside):
    """And before the house, which is low, stands a high and thick trunk."""

    house = 2.5

    def cast(self, eye: np.ndarray, rays: np.ndarray, frame: int, *how, **more):
        away, colour, what = super().cast(eye, rays, frame, *how, **more)
        with np.errstate(divide="ignore", invalid="ignore"):
            to = np.where(rays[:, 0] > 0, (14 - eye[0]) / rays[:, 0], np.inf)
            _, y, z = (eye + rays * to[:, None]).T
            trunk = (to < away) & (np.abs(y - 8) < 0.6) & (z > 0) & (z < 7)
        colour[trunk] = np.array([60, 50, 35]) + 25 * np.sin(6 * z[trunk] + 3 * y[trunk])[:, None]
        away[trunk], what[trunk] = to[trunk], PALM
        return away, colour, what


class Child(Lane):
    """The one who walks is small, so that the camera above sees the ground behind them."""

    def objects(self, frame: int) -> list[Object]:
        car, walker = super().objects(frame)
        walker.pose[2, 3], walker.size[2] = 0.5, 1
        return [car, walker]


class Statue(Lane):
    """The one on the right stands still, and in the last frames the networks take them for what is behind."""

    def objects(self, frame: int) -> list[Object]:
        return super().objects(0)

    def cast(self, eye: np.ndarray, rays: np.ndarray, frame: int, *how, **more):
        away, colour, what = super().cast(eye, rays, frame, *how, **more)
        if frame > 9 and not more:
            away, _, what = super().cast(eye, rays, frame, *how, without=["walker"])
        return away, colour, what


class Oncoming(Lane):
    """The car on the left comes towards the camera, and its shadow comes along."""

    def objects(self, frame: int) -> list[Object]:
        car, walker = super().objects(frame)
        car.pose[:2, 3] = 19 - 0.75 * frame, 2.5
        return [lift.replace(car, moving=True), walker]

    def cast(self, eye: np.ndarray, rays: np.ndarray, frame: int, *how, **more):
        away, colour, what = super().cast(eye, rays, frame, *how, **more)
        road, car = what == ROAD, self.objects(frame)[0]
        beside = np.abs((eye + rays[road] * away[road, None] - car.pose[:3, 3])[:, :2]) - car.size[:2] / 2
        colour[road] *= np.where((beside < 0.8).all(1), 0.3, 1)[:, None]
        return away, colour, what


class Frames:
    """The frames of the video, painted when they are asked for. `light` makes some of them darker."""

    def __init__(self, lane: Lane, light=lambda frame: 1, spot=()):
        x, y = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
        rays = lane.camera.rays(np.c_[x.ravel(), y.ravel()])

        # It knows nothing of `self`: in a circle all its frames would stay in the memory after a test.
        @lru_cache(COUNT)
        def painted(frame):
            pose = lane.camera_pose(frame)
            return lane.cast(pose[:3, 3], rays @ pose[:3, :3].T, frame, light(frame), frame in spot)

        self.painted = painted

    def __getitem__(self, frame: int) -> np.ndarray:
        picture = self.painted(frame)[1].reshape(HEIGHT, WIDTH, 3).round().astype(np.uint8)
        picture[lift.bonnet(0)] = 90, 90, 95
        return picture


@pytest.fixture(scope="module")
def small():
    """Everything four times smaller, only a few frames, and a dry road."""
    sizes = {"WIDE": 544, "HIGH": 312, "FOCAL": 272 / lift.SIDE, "REACH": 16, "FRAMES": COUNT, "WINDOWS": 1}
    with pytest.MonkeyPatch.context() as patch:
        for name, value in {**sizes, "mirrors": lambda frames: False}.items():
            patch.setattr(lift, name, value)
        yield


def filmed(lane: Lane, frames: Frames, far=lambda away, what: away) -> lift.Given:
    """What the networks would say of the video if they were right, or with their distances changed by `far`."""
    names, away = [], []
    for frame in range(COUNT):
        long, _, what = (v.reshape(HEIGHT, WIDTH, -1)[1::2, ::2].squeeze() for v in frames.painted(frame))
        names.append(what)
        code = np.log(np.where(np.isfinite(long), far(long, what), 300) / 0.5) / 0.002
        away.append(code.round().clip(1, 65535))
    names = np.stack(names).astype(np.uint8)
    owners = np.select([names == CAR, names == WALKER], [1, 2], 0).astype(np.uint8)
    earth = lidar.Ground(np.array([-10.0, -40]), np.zeros((400, 320)), np.zeros((400, 320), np.float32))
    return lift.Given(lane, earth, frames, names, owners, np.stack(away).astype(np.uint16), lift.bonnet(0))


@pytest.fixture(scope="module")
def drive(small) -> tuple[Lane, lift.Memory, lift.Steady]:
    """A drive on which every third frame is darker, and in one a shadow lies on the road."""
    lane = Lane()
    given = filmed(lane, Frames(lane, light=lambda frame: 1 - 0.25 * (frame % 3 == 1), spot=(7,)))
    steady, looks = lift.steadied(given)
    return lane, lift.Memory(given, looks), steady


def truth(lane: Lane, one: lift.Raised, **how) -> tuple[np.ndarray, np.ndarray]:
    """What a camera there sees indeed, and its classes."""
    slope = one.top - (np.arange(lift.HIGH) + 0.5) / lift.FOCAL
    way = one.stand.face + lift.SIDE - (np.arange(lift.WIDE) + 0.5) / lift.FOCAL
    rays = lift.rays(way, slope).reshape(-1, 3)
    _, colour, what = lane.cast(one.stand.eye + np.array([0, 0, one.up]), rays, one.frame, **how)
    return colour.reshape(lift.HIGH, lift.WIDE, 3), what.reshape(lift.HIGH, lift.WIDE)


def alike(a: np.ndarray, b: np.ndarray, where: np.ndarray) -> float:
    """How alike two pictures are in some places, in decibels."""
    return float(10 * np.log10(255**2 / np.maximum(np.mean((a[where].astype(float) - b[where]) ** 2), 1e-3)))


def inner(what: np.ndarray, px: int = 3) -> np.ndarray:
    """Away from the outlines, where a pixel shows a bit of both."""
    from scipy import ndimage

    return ndimage.maximum_filter(what, 2 * px + 1) == ndimage.minimum_filter(what, 2 * px + 1)


class Flat(lift.Painter):
    """A painter who fills every gap with one colour, and keeps what was shown."""

    def __init__(self):
        self.shown = []

    def _run(self, _, given: dict) -> list[np.ndarray]:
        image, mask = given["image"], given["mask"]
        assert image.shape == (1, 3, 512, 512) and mask.shape == (1, 1, 512, 512)
        self.shown.append((image[0], mask[0, 0] > 0))
        return [np.where(mask > 0, np.array([10, 200, 30], np.float32)[None, :, None, None], 255 * image)]


def test_a_frame_from_above_shows_what_is_there(drive):
    lane, memory, steady = drive
    plate = lift.above(memory, lift.look(memory.given, 8, steady), 8, whole=True)
    seen, what = truth(lane, plate)
    fine, done = inner(what), lift.finished(plate).picture
    for kind, least in {ROAD: 27, WALL: 27, SKY: 40, WALKER: 30, CAR: 32}.items():
        assert alike(done, seen, fine & (what == kind)) > least, kind
    others = fine & (what == ROAD) & ~plate.own  # the car that films hides most of it
    assert others.sum() > 20_000 and plate.sure[others].mean() > 0.98
    assert alike(done, seen, others) > 27  # though the frames differ in their light, and one shows a shadow there
    # Behind somebody who walks is what other frames show.
    behind, _ = truth(lane, plate, without=["walker"])
    hidden = fine & (what == WALKER) & (plate.sure > 0.9)
    assert hidden.sum() > 200 and alike(plate.picture, behind, hidden) > 22


@pytest.mark.parametrize("before, now, kinds", [(1, 0.55, (ROAD, WALL)), (1.1, 1, (SKY,))])  # its blue is 253
def test_what_was_painted_goes_on_in_the_light_of_each_frame(small, before, now, kinds):
    lane = Lane()
    given = filmed(lane, Frames(lane, light=lambda frame: now if frame > 5 else before))
    steady, looks = lift.steadied(given)
    memory = lift.Memory(given, looks)
    plate, one = (lift.above(memory, lift.look(given, f, steady), f) for f in (4, 8))
    plate = lift.finished(plate, painter=Flat())
    seen, what = truth(lane, one, light=now)
    fine = inner(what) & ~one.front
    for kind in kinds:  # a part of each is taken away, as if only the frame before showed it
        y, x = np.argwhere(fine & (what == kind)).mean(0).astype(int)
        hole = np.zeros(what.shape, bool)
        hole[y - 14 : y + 14, x - 40 : x + 40] = True
        less = lift.replace(
            one, picture=np.where(hole[..., None], 0, one.picture), sure=np.where(hole, 0, one.sure)
        )
        done = lift.finished(less, [plate]).picture
        assert alike(done, seen, hole & fine) > 27, kind


def test_whoever_a_frame_overlooks_is_not_what_is_behind_them(small):
    """Or the others would get the wall behind them as red as they are."""
    from scipy import ndimage

    lane = Statue()
    given = filmed(lane, Frames(lane))
    memory = lift.Memory(given, lift.steadied(given)[1])
    over = lift._overlooked(memory.looks)
    for frame in (8, 10, 11):
        view = memory.looks[frame]
        _, _, what = lane.cast(view.ring.eye, view.ring.rays.reshape(-1, 3), 0)
        walker, sure = what.reshape(view.far.shape) == WALKER, memory.sure[frame].max(0)
        assert walker.sum() > 40 and sure[walker].mean() < 0.05
        assert not over[frame][~ndimage.binary_dilation(walker, iterations=3)].any()  # and nothing else is lost


@pytest.mark.parametrize(("lane", "counts"), [(Oncoming(), False), (Lane(), True)])
def test_the_shadow_of_a_car_says_nothing_about_the_light_of_the_road(small, monkeypatch, lane, counts):
    """What only other frames show would get as dark as it is, and so would the road that goes on from there. But
    around a car that is parked the frame shows the light as it is."""
    asked, light, on = [], lift._light, []
    given = filmed(lane, Frames(lane))
    steady, looks = lift.steadied(given)

    def noted(off, sure, cells, shape, own=None):
        asked.append((cells, own))
        return light(off, sure, cells, shape, own)

    def further(memory, frame, cells, pixels, shape, known):
        on.append((cells, *known))
        return np.zeros((len(pixels.y), 3), np.float32), np.zeros(len(pixels.y), np.float32)

    monkeypatch.setattr(lift, "_light", noted)
    monkeypatch.setattr(lift, "_further", further)
    lift.above(lift.Memory(given, looks), lift.look(given, 4, steady), 4)
    car = lane.objects(4)[0]
    places, own = (np.concatenate(v) for v in zip(*((c.place[c.lies], o[c.lies]) for c, o in asked), strict=True))
    beside = (np.abs(places - car.pose[:3, 3])[:, :2] - car.size[:2] / 2).max(1)
    most = own[beside < 0.7].max()
    assert (beside < 0.7).sum() > 30 and (most > 0.5 if counts else most < 0.1)
    assert (own[beside > 2] > 0.5).sum() > 1000  # but the rest of the road does
    ((cells, bright, sure),) = on
    beside = (np.abs(cells.place - car.pose[:3, 3])[:, :2] - car.size[:2] / 2).max(1)
    near, rest = (cells.lies & (sure > 0.5) & some for some in (beside < 0.7, beside > 2))
    assert near.sum() > 5 and np.median(bright[near]) > np.median(bright[rest]) - 0.3


def test_a_car_keeps_the_shadow_around_it(small):
    """Other frames show the road under it without a shadow: around its edge there would be a light rim."""
    from scipy import ndimage

    lane = Oncoming()
    given = filmed(lane, Frames(lane))
    steady, looks = lift.steadied(given)
    memory = lift.Memory(given, looks)
    for frame in (3, 6, 8):  # at last the picture cuts it off
        one = lift.above(memory, lift.look(given, frame, steady), frame)
        there, what = truth(lane, one)
        car, road = ndimage.binary_dilation(what == CAR, iterations=2), what == ROAD
        rim = ndimage.binary_dilation(car, iterations=4) & ~car & road & (there.mean(-1) < 50)
        assert rim.sum() > 60
        pictures = [one.picture]
        if frame > 3:  # as in the film, where the first of these frames is also a plate for the others
            pictures.append(next(lift.lifted(given, Flat(), frames=(frame,)))["behind"].picture)
        for picture in pictures:
            lighter = np.log(picture[rim].mean(-1) + 8.0) - np.log(there[rim].mean(-1) + 8)
            assert np.mean(lighter > 0.4) < 0.2


def test_the_light_around_a_car_fades_where_the_frame_ends():
    """Its shadow and the red of its lamps do not stop there at once, nor do they go on for ever."""
    shape, pixels = (80, 120), spots((320, 480))
    road, lit = np.full((len(pixels.y), 3), 100, np.float32), np.array([0.8, 0.4, 0.4], np.float32)
    shows = ((pixels.y >= 84) & (pixels.y < 100) & (pixels.x < 240)).astype(np.float32)
    out = lift._lit(road, lift._shaded(road, road * lit, shows, np.zeros(shape), pixels, shape), pixels)
    change = (lift._log(out) - lift._log(road)).reshape(320, 480, 3)
    there, fades = lift._log(100 * lit) - lift._log(np.float32(100)), lift.FADE * lift.FOCAL
    begins = 3 * lift.COARSE  # so far the road that the frame shows is smoothed
    assert np.abs(change[100:104, 20:200] - there).max() < 0.05
    down = change[100:, 20:200].mean(1) / there
    assert (np.diff(down, axis=0) < 0.01).all() and np.abs(np.diff(down, axis=0)).max() < 1.5 / fades
    half = down[begins + int(fades)]
    assert half.min() > 0.25 and half.max() < 0.5 and down[begins + int(2.5 * fades) :].max() < 0.01
    assert np.abs(change[:, 440:]).max() < 0.01


def test_a_line_on_the_road_is_no_light():
    """It ends where the frame does, and the road that others show below it is as light as that beside it."""
    shape, pixels = (80, 120), spots((320, 480))
    road = np.full((len(pixels.y), 3), 100, np.float32)
    line, shows = np.abs(pixels.x - 200) < 0.015 * lift.FOCAL, (pixels.y < 100).astype(np.float32)
    mine = np.where(line, 180, 70)[:, None] * np.ones(3, np.float32)
    out = lift._lit(road, lift._shaded(road, mine, shows, np.zeros(shape), pixels, shape), pixels)
    out = out.reshape(320, 480, 3)
    assert np.abs(out[104] - 70).max() < 0.15 * (180 - 70)


def test_it_is_dark_under_a_car_that_the_frame_cuts_off():
    """There it shows no road beside the car that would tell so. What is seen over its roof is far behind it."""
    shape, pixels = (80, 120), spots((320, 480))
    cars, far = np.full(shape, -np.inf, np.float32), np.full(shape, np.log(6), np.float32)
    cars[10:30, 20:60], far[:20] = np.log(5), np.log(20)
    under = lift._under(cars, far)
    wide = 0.4 * lift.SHADE * lift.FOCAL / lift.COARSE / 5
    assert under[:20].max() == 0 and under[30, 20:60].min() > 0.95 and under[30 + int(2 * wide) :].max() < 0.05
    assert not lift._under(np.full(shape, -np.inf, np.float32), far).any()
    road = np.full((len(pixels.y), 3), 100, np.float32)
    out = lift._lit(road, lift._shaded(road, road, np.zeros(len(road)), under, pixels, shape), pixels)
    out = out.reshape(320, 480, 3)
    assert out[121, 160].max() < 65 and out[60, 160].min() > 99
    assert np.abs(np.diff(out[121:, 160, 0])).max() < 60 / wide / lift.COARSE


def test_the_road_that_nobody_shows_has_the_light_that_goes_on_there(small, monkeypatch):
    """And not half of it that of the road further on, which it is taken from."""
    lane, asked, light, further = Lane(), [], lift._light, lift._further
    given = filmed(lane, Frames(lane))
    steady, looks = lift.steadied(given)

    def noted(off, sure, cells, shape, own=None):
        asked.append((cells, sure, own))
        return light(off, sure, cells, shape, own)

    def there(memory, frame, cells, pixels, shape, known):
        asked.clear()
        out = further(memory, frame, cells, pixels, shape, known)
        nobody = np.zeros(shape, bool)
        nobody[cells.y, cells.x] = known[1] < 0.1
        for some, sure, own in asked:
            here = (sure > 0.25) & nobody[some.y, some.x]
            counts.extend(own[here] / sure[here])
        return out

    counts = []
    monkeypatch.setattr(lift, "_light", noted)
    monkeypatch.setattr(lift, "_further", there)
    lift.above(lift.Memory(given, looks), lift.look(given, 4, steady), 4)
    assert len(counts) > 1000 and min(counts) > 0.29


def test_a_branch_is_moved_as_a_whole():
    """Though only some of its cells are found again in the frames around it."""
    rng, (high, wide) = np.random.default_rng(0), (40, 60)
    kind, far = np.full((high, wide), lift.TREE), np.full((high, wide), np.log(30), np.float32)
    down = np.abs(np.arange(high)[:, None] - np.arange(wide) / 2 - 5)
    branch = down < 3
    far[branch] = np.log(6)
    kind[:, 50:] = lift.BUILT
    votes = np.where(rng.random((high, wide)) < 0.5, 1, 6).astype(np.float32)
    change = np.where(votes > 1, np.where(branch, -0.2, 0.1), 0).astype(np.float32)
    even = lift._even_out(change, votes, kind, far)
    for where, true in (branch, -0.2), (~branch, 0.1):
        assert np.ptp(even[where]) < 0.5 * np.ptp(change[where])
        assert abs(np.median(even[where]) - true) < 0.05


WAVERS, CLOSER = (1.06, 1, 0.94, 1.03, 0.97), 9 * (1.05,) + (0.8,) + 3 * (1.05,)  # how far away a trunk seems


@pytest.mark.parametrize("foot, lean", [(-1, 0.4), (-1, -0.4), (-6, 0.4), (-6, -0.4)])
@pytest.mark.parametrize("seems", [WAVERS, CLOSER])
def test_a_trunk_that_leans_keeps_its_edges(small, foot, lean, seems):
    """Beside it the wall comes to light, and it is no gap between leaves, though it is as dark as the sky."""
    from scipy import ndimage

    lane, wavers = Palms(foot, lean), cycle(seems)
    given = filmed(lane, Frames(lane), lambda away, what: np.where(what == PALM, away * next(wavers), away))
    steady, looks = lift.steadied(given)
    one = lift.above(lift.Memory(given, looks), lift.look(given, 9, steady), 9)
    done, (seen, what) = lift.finished(one).picture, truth(lane, one)
    trunk = one.own & (one.kind == lift.TREE)
    assert trunk.sum() > 800 and (done[trunk].max(-1) < 60).mean() > 0.99
    beside = (what == WALL) & ~trunk & (ndimage.distance_transform_edt(~trunk) < 9)
    assert alike(done, seen, beside & ~ndimage.binary_dilation(what == PALM)) > 26.5
    # In the gap, and in every cell that has a part of it or lies next to such a one, it is the wall.
    way = one.stand.face + lift.SIDE - (np.arange(lift.WIDE) + 0.5) / lift.FOCAL
    wall = np.log((45 - one.stand.eye[0]) / np.cos(way))
    gap, shape = beside & ~one.own, (lift.HIGH // lift.COARSE, lift.COARSE, -1, lift.COARSE)
    assert gap.sum() > 100 and np.abs(one.far - wall)[gap].max() < 0.2
    cells = ndimage.binary_dilation(gap.reshape(shape).sum((1, 3)) > 3, np.ones((3, 3)))
    cells &= (what == WALL).reshape(shape).any((1, 3))
    assert np.abs(one.behind - wall[2 :: lift.COARSE])[cells].max() < 0.2


def test_behind_somebody_under_a_tree_is_what_is_seen_beside_them(small):
    """The sky goes along with the crown, but above and beside their head it is the wall that comes to light."""
    lane = Shade()
    given = filmed(lane, Frames(lane))
    steady, looks = lift.steadied(given)
    one = lift.above(lift.Memory(given, looks), lift.look(given, 9, steady), 9)
    y, x = np.nonzero(one.front)
    around = np.s_[y.min() - 10 : y.min() - 1, x.min() - 5 : x.max() + 6]
    assert (truth(lane, one)[1][around] == WALL).all()
    assert not (one.own & (one.kind == lift.SKY))[around].any()
    assert np.exp(one.far[around]).min() > 35


def test_a_thick_trunk_beside_somebody_is_no_wood(small):
    """The other frames see the wall behind it, which is as wide as a wood may be, but its foot is close."""
    lane = Palms(-4.5, 0, 1.2)
    given = filmed(lane, Frames(lane))
    steady, _ = lift.steadied(given)
    for frame in (6, 9, 12):
        view = lift.look(given, frame, steady)
        trunk = view.what == lift.TREE
        assert trunk.any(1).sum() > 60 and trunk.sum(1).max() > 24
        assert np.exp(view.far[trunk]).max() < 25, frame


def test_a_trunk_before_a_hedge_stays_whole(small):
    """The hedge lies as a wood does, and nobody sees that the trunk has its foot much closer, but it goes on."""
    lane = Hedge()
    given = filmed(lane, Frames(lane))
    steady, _ = lift.steadied(given)
    for frame in (6, 9, 12):
        view = lift.look(given, frame, steady)
        away, _, what = lane.cast(lane.camera_pose(frame)[:3, 3], view.ring.rays.reshape(-1, 3), frame)
        away, tree = away.reshape(view.far.shape), (what == PALM).reshape(view.far.shape)
        trunk = tree & (away < 25)
        trunk &= inner(trunk) & view.known & (view.what == lift.TREE)
        assert trunk.any(1).sum() > 60 and tree.sum(1).max() > 200
        assert np.abs(view.far - np.log(away))[trunk].max() < 0.2, frame


@pytest.mark.parametrize("water", [1, 0.6])
def test_a_wood_that_is_too_close_in_one_frame_stands_where_the_others_have_it(small, water):
    """And where the ground below it ends, or the far bank of a river would jump up and down. No beam comes back
    from water: in that frame it may be too close as well."""
    lane, seems = Wood(), cycle(10 * ((1, 1),) + ((0.5, water),) + 2 * ((1, 1),))

    def closer(away, what):
        wood, ground = next(seems)
        return away * np.where(what == PALM, wood, np.where((what == ROAD) & (away > 20), ground, 1))

    given = filmed(lane, Frames(lane), closer)
    steady, _ = lift.steadied(given)
    view = lift.look(given, 10, steady)
    away, _, what = lane.cast(lane.camera_pose(10)[:3, 3], view.ring.rays.reshape(-1, 3), 10)
    wood = inner((what == PALM).reshape(view.far.shape)) & view.known & (view.what == lift.TREE)
    assert wood.sum() > 2000
    assert np.quantile(np.abs(view.far - np.log(away).reshape(view.far.shape))[wood], 0.95) < 0.15


def test_a_house_stands_where_most_of_the_frames_around_have_it(small):
    """One of them alone may put it elsewhere, and it would jump there and back."""
    lane = Beside()
    given = SimpleNamespace(scene=lane)
    placed, kinds, true = [], [], []
    for frame in range(COUNT):
        ring = lift.Ring(lane, frame, lift.COARSE)
        away, _, what = lane.cast(ring.eye, ring.rays.reshape(-1, 3), frame)
        away, what = (v.reshape(ring.x.shape) for v in (away, what))
        house = (what == WALL) & (away < 44)
        off = {4: 0.4, 5: 0.4, 9: -0.3}.get(frame, 0.02 * (-1) ** frame)
        true.append(np.where(house, np.log(away), np.nan))
        placed.append(np.stack([true[-1], np.where(house, off, 0)]))
        kinds.append(np.where(house, lift.BUILT, 0))
    for frame in (4, 5, 6, 9):
        house = inner(kinds[frame]) & (kinds[frame] > 0)
        more = lift._as_most(given, np.stack(placed), kinds, frame)[house]
        assert house.sum() > 300 and np.quantile(np.abs(more), 0.9) < 0.05


def test_a_single_place_that_others_see_closer_does_not_count(small):
    """Along the edge of a hedge the frames do not agree on where it ends, and it would fall apart into dots."""
    ring = lift.Ring(Lane(), 10, 4)
    far, what = np.full(ring.x.shape, np.log(45), np.float32), np.full(ring.x.shape, lift.BUILT, np.uint8)
    hedge = far.copy()
    hedge[40:52, 40:52] = hedge[20, 60] = np.log(12)
    looks = [SimpleNamespace(ring=ring, far=v, what=what) for v in (hedge, far) * 4]
    told, _ = lift._stands(looks, [np.ones(far.shape, bool)] * 8, range(8), ring, far.shape)
    assert np.allclose(np.exp(told[41:51, 41:51]), 12, atol=0.1)
    assert np.allclose(np.exp(told[16:25, 56:65]), 45, atol=0.1)


@pytest.mark.parametrize(("lane", "wall"), [(Lane(), WALL), (Wood(), PALM)])
def test_the_wall_beside_somebody_does_not_bend_towards_them(small, lane, wall):
    """The network lets its distance run into theirs, but other frames see that place when nobody is near it."""
    from scipy import ndimage

    def runs(away, what):
        share = np.where(what == wall, 1 - ndimage.distance_transform_edt(what != WALKER) / 12, 0).clip(0, 1)
        return away ** (1 - share) * away[what == WALKER].mean() ** share

    given = filmed(lane, Frames(lane), runs)
    steady, looks = lift.steadied(given)
    view = lift.look(given, 10, steady)
    away, _, what = lane.cast(lane.camera_pose(10)[:3, 3], view.ring.rays.reshape(-1, 3), 10)
    away, what = away.reshape(view.far.shape), what.reshape(view.far.shape)

    def beside(what, px):  # where they were not yet
        right = np.arange(lift.WIDE) > np.nonzero(what == WALKER)[1].max()
        return (what == wall) & right & (ndimage.distance_transform_edt(what != WALKER) < px)

    place = beside(what, 10) & view.known & (view.what == lift.GROUPS[wall])
    assert place.sum() > 150 and np.quantile(np.abs(view.far - np.log(away))[place], 0.95) < 0.1
    one = lift.above(lift.Memory(given, looks), view, 10)
    seen, what = truth(lane, one)
    assert alike(lift.finished(one).picture, seen, inner(what) & beside(what, 12)) > 35


@pytest.mark.parametrize("seems", [0.67, 1, 1.2])
def test_what_stands_beside_the_road_is_where_the_drive_past_it_shows_it(small, seems):
    """Whatever the network takes it for."""
    lane = Beside()
    given = filmed(lane, Frames(lane), lambda away, what: away * np.where((away < 44) & (what != ROAD), seems, 1))
    steady, looks = lift.steadied(given)
    memory = lift.Memory(given, looks)
    for frame in (3, 9):
        view = lift.look(given, frame, steady)
        true, _, what = lane.cast(view.ring.eye, view.ring.rays.reshape(-1, 3), frame)
        true, what = (v.reshape(view.far.shape) for v in (true, what))
        beside = (true < 35) & np.isin(what, (WALL, PALM)) & view.known
        beside &= np.isin(view.what, (lift.TREE, lift.BUILT))
        off = np.abs(view.far[beside] - np.log(true[beside]))
        assert np.median(off) < 0.02 and np.percentile(off, 90) < 0.06
        one = lift.above(memory, view, frame)  # and so its foot does not sink into the ground
        there, what = truth(lane, one)
        known = one.sure > 0.5
        assert alike(one.picture, there, known & np.isin(what, (WALL, PALM)) & inner(known)) > 30


def test_a_trunk_stays_upright_where_the_network_is_wrong_about_the_house_behind_it(small):
    """In the same part of the picture both seem as far away, but only the trunk is."""
    lane = Trunk()
    given = filmed(lane, Frames(lane), lambda away, what: away * np.where((away < 44) & (what == WALL), 0.67, 1))
    steady, _ = lift.steadied(given)
    for frame in (3, 9):
        view = lift.look(given, frame, steady)
        true, _, what = lane.cast(view.ring.eye, view.ring.rays.reshape(-1, 3), frame)
        true, what = (v.reshape(view.far.shape) for v in (true, what))
        trunk = view.known & (what == PALM) & (view.what == lift.TREE) & (view.ring.around > 0)[None]
        off = np.where(inner(trunk) & trunk, view.far - np.log(np.where(trunk, true, 1)), np.nan)
        rows = np.nanmedian(off[np.isfinite(off).sum(1) > 3], 1)
        assert len(rows) > 60 and np.abs(rows).max() < 0.1 and np.ptp(rows) < 0.03


def test_behind_somebody_the_ground_goes_on_as_the_video_has_it(small):
    """On the right it was measured three metres lower from 17 m on, but the video shows a flat place."""
    lane = Child()
    given = filmed(lane, Frames(lane))
    x, y = np.indices(given.earth.height.shape) * lidar.CELL + given.earth.low[:, None, None]
    given.earth.height[(x > 17) & (y < -1.5)] = -3
    steady, looks = lift.steadied(given)
    memory = lift.Memory(given, looks)
    for frame in (3, 6):
        one = lift.above(memory, lift.look(given, frame, steady), frame)
        size = lift.COARSE
        slope = one.top - (np.arange(lift.HIGH // size) + 0.5) * size / lift.FOCAL
        way = one.stand.face + lift.SIDE - (np.arange(lift.WIDE // size) + 0.5) * size / lift.FOCAL
        rays, eye = lift.rays(way, slope), one.stand.eye + np.array([0, 0, one.up])
        hidden, true = (
            lane.cast(eye, rays.reshape(-1, 3), frame, without=v)[k].reshape(one.behind.shape)
            for v, k in (((), 2), (("walker",), 0))
        )
        ground = (rays[..., 2] * true + eye[2] < 0.01) & (true * rays[..., 0] + eye[0] > 18)
        behind = (hidden == WALKER) & ground
        assert behind.sum() > 5
        assert np.abs(one.behind - np.log(true))[behind].max() < 0.1 and one.lies[behind].all()


def test_a_mound_behind_somebody_is_as_high_as_it_was_measured(small, monkeypatch):
    """The laser has seen it, but this frame has not, and no other one tells of it."""
    lane = Child()
    given = filmed(lane, Frames(lane))
    x, y = np.indices(given.earth.height.shape) * lidar.CELL + given.earth.low[:, None, None]
    aside = y + 3 * (x - 4.5) / 10.8  # of the line from the camera through them
    given.earth.height[...] = 0.5 * (1 - ((x - 19) / 3) ** 2 - (aside / 0.8) ** 2).clip(0)
    steady, looks = lift.steadied(given)
    nobody = lambda looks, clear, frames, stand, shape, *_: (np.full(shape, np.nan), np.zeros(shape, int))  # noqa: E731
    monkeypatch.setattr(lift, "_stands", nobody)
    one = lift.above(lift.Memory(given, looks), lift.look(given, 6, steady), 6)
    slope = one.top - (np.arange(one.behind.shape[0]) + 0.5) * lift.COARSE / lift.FOCAL
    way = one.stand.face + lift.SIDE - (np.arange(one.behind.shape[1]) + 0.5) * lift.COARSE / lift.FOCAL
    rays, eye = lift.rays(way, slope), one.stand.eye + np.array([0, 0, one.up])
    walker = lane.cast(eye, rays.reshape(-1, 3), 6)[2].reshape(one.behind.shape) == WALKER
    true = given.earth.meets(eye, rays.reshape(-1, 3)).reshape(walker.shape)
    behind = inner(walker, 1) & walker & (true < 20)
    assert behind.sum() > 5 and one.lies[behind].all()
    assert np.abs(one.behind - np.log(true))[behind].max() < 0.05


def test_no_gap_opens_below_what_stands_on_ground_that_was_not_measured(small):
    """As boats do on the water: the network has both too close, but only of the boat other frames tell more."""
    lane = Lane()
    given = filmed(lane, Frames(lane), lambda away, what: np.where(away > 15, 15 * (away / 15) ** 0.6, away))
    x = np.arange(given.earth.height.shape[0]) * lidar.CELL + given.earth.low[0]
    given.earth.away[x > 20] = 9
    steady, _ = lift.steadied(given)
    for frame in (3, 9):
        view = lift.look(given, frame, steady)
        true, _, what = lane.cast(view.ring.eye, view.ring.rays.reshape(-1, 3), frame)
        true, what = (v.reshape(view.far.shape) for v in (true, what))
        y, x = np.nonzero((what[:-1] == WALL) & (what[1:] == ROAD))
        seems, down = (lift.LIFT * lift.FOCAL / v for v in (np.exp(view.far), true))
        wide = (seems - down)[y + 4, x] - (seems - down)[y - 4, x]
        assert len(y) > 400 and np.quantile(wide, 0.98) < 0.3 and np.median(wide) > -0.6


def test_the_ground_reaches_the_foot_of_a_house_that_turned_out_further_away():
    """The network sees no step there. Where it does, as at the edge of a terrace, the ground ends."""
    high, wide, foot = 120, 80, 60
    slope = -(np.arange(high) - 30) / 400
    away = np.where(slope < 0, 1.5 / np.maximum(-slope, 1e-3), 100)[:, None] * np.ones(wide)
    stands = np.arange(high)[:, None] * np.ones(wide) < foot
    said = np.log(np.where(stands, away[foot - 1], away))
    far, measured = said + 0.25 * stands, ~stands
    more = lift._up_to(far, said, stands, measured, slope, 0.25)
    gap = lift.LIFT * lift.FOCAL / 4 * (np.exp(-far - more)[foot] - np.exp(-far)[foot - 1])
    assert np.abs(gap).max() < 0.3 and not more[stands].any() and np.abs(more[foot + 12 :]).max() < 0.01
    assert not lift._up_to(far, said + 0.5 * stands, stands, measured, slope, 0.25).any()


@pytest.mark.parametrize(("above", "below"), [(lift.TREE, lift.BUILT), (lift.BUILT, lift.TREE)])
def test_nothing_opens_between_two_things_that_the_network_sees_side_by_side(above, below):
    """A hedge grows right behind a low wall, but the drive past it tells that it is a bit further away."""
    size, upper = lift.LIFT * lift.FOCAL / lift.COARSE, np.arange(200)[:, None] * np.ones(60) < 100
    kind = np.where(upper, above, below)
    for step, gap in (0, 0), (0.5, 16 * (1 - np.exp(-0.3))):  # where the network sees a step too there is one
        view = lift.Glance(np.log(size / 16) + step * upper, None, kind, None)
        placed = np.stack([view.far, (0.3 - step) * upper])
        moved = size * np.exp(-placed.sum(0) - lift._unbroken(view, placed))
        opens = moved[1:] - moved[:-1]
        assert abs(opens.max(0) - gap).max() < 1.2 and np.abs(opens[:80]).max() < 0.1


def test_a_gap_is_as_deep_as_what_lies_behind_it():
    """On its left stands something close, on its right there is a wall."""
    far, lies = np.tile(np.float32([1, 1, 3, 3.05]), (3, 1)), np.tile([True, True, False, False], (3, 1))
    gap = np.zeros((12, 16), bool)
    gap[:, 6:12] = True
    deep, ground = lift._deepest(far, lies, gap, np.ones(gap.shape), np.ones(gap.shape, bool))
    assert (deep[~gap] == 1).all() and ground[~gap].all()
    assert deep[gap].min() > 2.99 and deep[gap].max() < 3.06 and not ground[gap].any()


def test_the_road_that_the_car_drives_over_does_not_stand(small):
    lane = Lane()
    given = filmed(lane, Frames(lane), lambda away, what: 1.3 * away)
    right = given.names
    wrong = right.copy()
    wrong[8][right[8] == ROAD] = WALL  # like a bridge
    names = lift.replace(given, names=wrong).names
    assert (names[8] == right[8]).mean() > 0.99
    assert (names[8][right[8] == ROAD] == ROAD).mean() > 0.99
    assert (names[8][right[8] == WALL] == WALL).mean() > 0.9  # but for its foot
    np.testing.assert_array_equal(np.delete(names, 8, 0), np.delete(right, 8, 0))


def test_things_keep_their_outlines_in_front_of_what_is_as_dark(small):
    """Somebody with a dark head walks before a dark hill, and a grey post stands before a grey house."""
    names, picture = np.full((HEIGHT, WIDTH), ROAD, np.uint8), np.empty((HEIGHT, WIDTH, 3), np.uint8)
    picture[:] = 225, 215, 200
    picture[:200], names[:200] = (150, 180, 230), SKY
    picture[200:330, :700], names[200:330, :700] = (38, 42, 40), 8
    picture[120:420, 760:1240], names[120:420, 760:1240] = (120, 118, 112), WALL
    drawn = Image.fromarray(picture)
    drawing = ImageDraw.Draw(drawn)
    for box, colour in {(420, 250, 460, 300): 45, (400, 300, 480, 430): 170, (405, 430, 475, 560): 30}.items():
        drawing.rectangle(box, (colour, colour - 4, colour + 4))  # head, coat and trousers
        names[box[1] : box[3], box[0] : box[2]] = WALKER
    drawing.rectangle((900, 60, 920, 600), (100, 100, 100))
    names[60:600, 900:920] = 5
    noise = np.random.default_rng(1).normal(0, 3, picture.shape)
    picture = (np.asarray(drawn) + noise).clip(0, 255).astype(np.uint8)
    owners = (names == WALKER)[1::2, ::2].astype(np.uint8)
    own = np.zeros((HEIGHT, WIDTH), bool)
    given = SimpleNamespace(
        scene=Lane(), names=[names[1::2, ::2]], owners=[owners], own=lambda f: own, picture=lambda f: picture
    )
    given.posts = lambda frame, part: np.zeros(lift.Ring(given.scene, frame, part).shown.shape, bool)
    ring, what, _, _ = lift._parts(given, 0, 1)
    true = lift.GROUPS[ring.of(names, 0)]
    for kind in (lift.PERSON, lift.THIN):
        kept, more = (what == kind) & (true == kind), (what == kind) & (true != kind)
        assert kept.sum() > 0.85 * (true == kind).sum() and more.sum() < 0.15 * (true == kind).sum(), kind
    head = ring.of(np.pad(np.ones((50, 40), np.uint8), ((250, HEIGHT - 300), (420, WIDTH - 460))), 0) > 0
    assert (what[head] == lift.PERSON).mean() > 0.8


def test_all_that_belongs_to_somebody_is_a_person(small):
    lane = Lane()
    given = filmed(lane, Frames(lane))
    right, names = given.names, given.names.copy()
    for one, was in zip(names, right, strict=True):
        rows, columns = np.nonzero(was == WALKER)
        legs = rows > np.quantile(rows, 0.7)
        one[rows[legs], columns[legs]] = 20  # water
    np.testing.assert_array_equal(lift.replace(given, names=names).names, right)


def test_a_step_in_the_ground_that_nobody_sees_is_left_out(small):
    """On the right the ground was measured three metres lower from 8 m on, but the video shows a flat place."""
    lane = Lane()
    given = filmed(lane, Frames(lane))
    x, y = np.indices(given.earth.height.shape) * lidar.CELL + given.earth.low[:, None, None]
    given.earth.height[(x > 17) & (y < -1.5)] = -3
    steady, _ = lift.steadied(given)
    view = lift.look(given, 12, steady)
    pose = lane.camera_pose(12)
    away, _, what = lane.cast(pose[:3, 3], view.ring.rays.reshape(-1, 3), 12)
    behind = pose[0, 3] + view.ring.rays[..., 0] * away.reshape(view.far.shape) > 17.5
    side = np.degrees(view.ring.around)[None] < -20
    place = view.known & (what.reshape(view.far.shape) == ROAD) & (view.what == lift.GROUND) & behind & side
    assert place.sum() > 500
    assert np.median(np.abs(view.far - np.log(away).reshape(view.far.shape))[place]) < 0.05


def test_the_road_goes_on_where_no_beam_reached_it(small):
    """On the left the network takes all for closer than it is, and no beam went to the wheels of the car."""
    lane = Lane()
    given = filmed(lane, Frames(lane))
    given.away[:, :, :250] -= 110  # by a fifth
    x, y = np.indices(given.earth.height.shape) * lidar.CELL + given.earth.low[:, None, None]
    given.earth.away[(np.abs(x - 17) < 3.5) & (np.abs(y - 4) < 2)] = 1
    view = lift.look(given, 12, lift.steadied(given)[0])
    eye = lane.camera_pose(12)[:3, 3]
    rays = view.ring.rays.reshape(-1, 3)
    away, _, what = lane.cast(eye, rays, 12)
    x, y, _ = (eye + rays * np.where(what == ROAD, away, 0)[:, None]).T
    gap = (what == ROAD) & (np.abs(x - 17) < 3) & (np.abs(y - 4) < 1.5)
    gap = gap.reshape(view.far.shape) & view.known & (view.what == lift.GROUND)
    assert gap.sum() > 100
    assert np.abs(view.far - np.log(away).reshape(gap.shape))[gap].max() < 0.1


@pytest.mark.parametrize(("lower", "rows"), [(0.03, 0), (0.23, 6)])
def test_what_lies_behind_a_kerb_is_a_gap_and_not_the_kerb_drawn_longer(monkeypatch, lower, rows):
    for name, value in FULL.items():
        monkeypatch.setattr(lift, name, value)
    ring = lift.Ring(Lane(), 0)
    down = np.maximum(-ring.slope[:, None], 0.01) * np.ones(len(ring.around))
    far = np.log(np.where(down > 0.1, 1.5, 1.5 + lower) / down)  # behind the kerb, 15 m away, it goes down
    no = np.zeros(far.shape, int)
    more = {"colour": None, "airy": no > 0, "beyond": None, "about": {}, "still": set()}
    view = lift.Look(ring=ring, far=far, what=no + lift.GROUND, thing=no, known=down > 0.02, **more)
    row, _, close = lift.raised(view)
    edge = round((lift.ABOVE + 0.1 + lift.LIFT / 15) * lift.FOCAL)  # where it is seen from further up
    around = slice(edge - 100, edge + 300)
    assert np.abs(np.isnan(row[around]).sum(0) - rows).max() <= 1
    down = (np.arange(lift.HIGH) + 0.5) / lift.FOCAL - lift.ABOVE
    true = np.where(np.arange(lift.HIGH) < edge, 1.5 + lower + lift.LIFT, 1.5 + lift.LIFT) / down
    away = np.exp(close[:, 1000])
    sure = np.isfinite(away) & (np.abs(np.arange(lift.HIGH) - edge) > 2)
    np.testing.assert_allclose(away[around][sure[around]], true[around][sure[around]], rtol=0.01)


@pytest.mark.parametrize("px", [1, 0.25])
def test_one_house_ends_where_another_behind_it_begins(px):
    """The network goes over from the one to the other within ten pixels; a long wall it sees as it is."""
    x = np.arange(400) + 0.5
    houses, wall = 20 + 40 * ((x - 200) / 10 + 0.5).clip(0, 1), 12 + 60 * x / 400
    far = np.log(np.where(np.arange(200)[:, None] < 100, houses, wall))[:: round(1 / px), :: round(1 / px)]
    seen = far.copy()
    lift._inwards(far, np.full(far.shape, lift.BUILT), px)
    house, wall = far[: round(80 * px)], np.s_[round(120 * px) :, round(20 * px) : -round(20 * px)]
    np.testing.assert_allclose(house[:, : round(195 * px)], np.log(20), rtol=1e-6)
    np.testing.assert_allclose(house[:, round(205 * px) :], np.log(60), rtol=1e-6)
    assert np.isin(house.round(6), np.log([20, 60]).round(6)).all()
    np.testing.assert_array_equal(far[wall], seen[wall])


@pytest.mark.parametrize(("away", "still", "rows"), [(5.3, set(), 0), (5.3, {1}, 16), (8, set(), 56)])
def test_no_crack_opens_between_two_things_that_touch(monkeypatch, away, still, rows):
    """One is seen above the other, 4.8 m away. What is hidden of a parked car other frames show, and nobody
    knows how somebody further behind goes on."""
    for name, value in FULL.items():
        monkeypatch.setattr(lift, name, value)
    ring = lift.Ring(Lane(), 0)
    thing = np.zeros((len(ring.slope), len(ring.around)), int)
    thing[500:700, 800:1200], thing[700:900, 800:1200] = 1, 2
    far = np.log(np.select([thing == 1, thing == 2], [away, 4.8], 40.0))
    what = np.where(thing > 0, lift.PERSON, lift.BUILT)
    more = {"colour": None, "airy": thing < 0, "beyond": None, "about": {}, "still": still}
    row, _, close = lift.raised(lift.Look(ring=ring, far=far, what=what, thing=thing, known=thing > -1, **more))
    first, last = (
        round((lift.ABOVE - ring.slope[r] + lift.LIFT / m) * lift.FOCAL) for r, m in ((500, away), (899, 4.8))
    )
    inside = np.isfinite(row)[first + 1 : last - 1, 810:1190] & (
        close[first + 1 : last - 1, 810:1190] < np.log(20)
    )
    assert np.abs((~inside).sum(0) - rows).max() <= 1


@pytest.mark.parametrize(("away", "ends"), [(40, 40), (10, 16.1)])
def test_no_ground_is_closer_than_what_is_seen_of_it_below(away, ends):
    """From where it was measured, 18.75 m away, it goes on to what stands on it, unless that seems closer."""
    row = np.arange(60)[:, None] * np.ones(80)
    slope, stands, said = 0.004 * (10 - row[:, 0]), row < 20, np.full(row.shape, np.log(7), np.float32)
    true = np.where(row < 30, np.nan, np.log(1.5 / np.maximum(-slope, 0.001))[:, None])
    off, far = np.where(row < 30, np.log(18.75), true) - said, np.where(stands, np.log(away), said)
    far = np.exp(said + lift._as_far_as(far, said, off, (row >= 20) & (row < 30), stands, true, slope, 0.25))
    np.testing.assert_allclose(far[(20, 29), :], [[ends] * 80, [18.75] * 80], rtol=0.1)
    assert far[20:30].min() > 16 and far[20:30].max() < 41


def in_fog(away: np.ndarray) -> np.ndarray:
    """On the right everything further than 9 m fades, and the network takes it for near."""
    return np.where(np.arange(away.shape[1]) > 320, np.minimum(away, 9), away)


@pytest.mark.parametrize(("far", "thick"), [(lambda away: 1.3 * away, False), (in_fog, True)])
def test_everything_is_as_far_away_as_the_road_tells(small, far, thick):
    lane = Lane()
    given = filmed(lane, frames := Frames(lane), lambda away, what: far(away))
    steady, _ = lift.steadied(given)
    view = lift.look(given, 12, steady)
    assert steady.thick is thick
    pose = lane.camera_pose(12)
    true = np.log(lane.cast(pose[:3, 3], view.ring.rays.reshape(-1, 3), 12)[0].reshape(view.far.shape))
    named = view.ring.of(frames.painted(12)[2].reshape(HEIGHT, WIDTH), 0)
    for kind, group in {ROAD: lift.GROUND, WALL: lift.BUILT, CAR: lift.VEHICLE, WALKER: lift.PERSON}.items():
        where = view.known & (named == kind) & (view.what == group)
        assert where.sum() > 500
        assert np.median(np.abs(view.far - true)[where]) < (0.01 if kind == ROAD else 0.15), kind


def test_haze_is_as_far_away_as_the_road_that_ends_in_it(small):
    """The network takes both for near, no frame tells more of the haze, and the road's end was not measured."""
    lane = Haze()
    given = filmed(lane, Frames(lane), lambda away, what: np.where(away < in_fog(away) + 0.1, away, 3))
    x = np.arange(given.earth.height.shape[0]) * lidar.CELL + given.earth.low[0]
    given.earth.away[x > 30] = 9
    steady, _ = lift.steadied(given)
    assert steady.thick
    for frame in (3, 9):
        view = lift.look(given, frame, steady)
        true, _, what = lane.cast(view.ring.eye, view.ring.rays.reshape(-1, 3), frame)
        true, what = (v.reshape(view.far.shape) for v in (true, what))
        for kind, group in ((WALL, lift.BUILT), (ROAD, lift.GROUND)):
            some = view.known & (what == kind) & (view.what == group) & (true > 35)
            off = (view.far - np.log(np.where(some, true, 1)))[some]
            assert some.sum() > 1000 and np.abs(np.median(off)) < 0.15 and np.quantile(off, 0.02) > -0.5


def test_in_fog_a_lamp_takes_the_glow_around_it_along():
    what = np.full((300, 800), lift.SKY)
    what[260:], what[90:260, 395:405] = lift.BUILT, lift.THIN
    far = np.log(np.where(what == lift.THIN, 12, 60)).astype(np.float32)
    clear, fog = (np.exp(lift._overhead(far, what, what == lift.TREE, 1, thick)) for thick in (False, True))
    sky = what == lift.SKY
    np.testing.assert_allclose(clear[sky], 60, rtol=0.01)
    np.testing.assert_allclose(fog[70:200, 350:450], 12, rtol=0.1)
    np.testing.assert_allclose(fog[:, :140][sky[:, :140]], 60, rtol=0.01)


def test_a_film_comes_with_what_the_viewer_needs(small, drive, tmp_path):
    _, memory, _ = drive
    lift.write(memory.given, Flat(), tmp_path, frames=(7, 8))
    for name, up, top in (("inside", 0, 0.8), ("behind", lift.LIFT, 0.375)):
        about = json.loads((tmp_path / "views" / name / "views.json").read_text())
        assert about["small"] == 4
        np.testing.assert_allclose(about["round"], [lift.SIDE, top, top - 312 / lift.FOCAL], atol=1e-5)
        assert [one["at"] for one in about["pictures"]] == [7, 8]
        stood = np.array([one["stood"] for one in about["pictures"]]).reshape(2, 4, 3)
        np.testing.assert_allclose(stood[:, 0], [[7 * STEP, 0, up], [8 * STEP, 0, up]], atol=1e-5)
        np.testing.assert_allclose(stood[0, 1:], [[0, -1, 0], [0, 0, 1], [1, 0, 0]], atol=1e-5)
        picture, few = (
            np.asarray(Image.open(tmp_path / part)) for part in (f"{name}/008.jpg", f"views/{name}/small/008.png")
        )
        assert picture.shape == (312, 544, 3) and few.shape == (78, 544)
        code, people, cars, told = np.split(few.astype(float), 4, 1)
        assert (code == 255).mean() > 0.1 and people.max() == cars.max() == 255
        sees = picture[2::4, 2::4].astype(float)[people == 255]
        np.testing.assert_allclose(np.median(sees, 0), [200, 40, 40], atol=8)
        assert (told == 255).mean() > (0.99 if name == "inside" else 0.3)
        assert told.min() >= 50


def test_a_distance_is_coded_in_even_steps():
    away = np.full((lift.HIGH, lift.WIDE), 1.0)
    away[:, 40:80], away[:, 80:120], away[:, 120:160], away[:, 160:] = 20, 400, 900, 5
    kind = np.full(away.shape, lift.GROUND)
    kind[:, 100:120] = lift.SKY
    code = lift.strip(np.log(away), kind, np.ones(away.shape))[:, : lift.WIDE // lift.SMALL]
    middle, near = (round(1 + 254 * np.log(d) / np.log(400)) for d in (20, 5))
    assert (code == code[0]).all()
    assert code[0, 2::5][:9].tolist() == [1, 1, middle, middle, 254, 255, 254, 254, near]


def test_the_bonnet_is_what_stays_while_the_street_goes_by():
    street = np.random.default_rng(1).uniform(60, 190, (41, HEIGHT - 480, WIDTH)).astype(np.float32)
    middle = (np.arange(WIDTH) > 420) & (np.arange(WIDTH) < 900)
    for shown, lower in ((True, 0), (middle, 34), (False, None)):  # where little of its edge is seen it lies lower
        assert lift.lowered(np.where(lift.bonnet(0)[480:] & shown, 100, street)) == lower
    assert not lift.bonnet(None).any() and lift.bonnet(0).sum() > lift.bonnet(34).sum() > 50_000


def test_a_car_right_ahead_reaches_a_little_below_the_edge_of_the_bonnet():
    names, owners = np.zeros((2, 1, HEIGHT // 2, WIDTH // 2), np.uint8)
    names[0, 250:], names[0, 200:320, 100:140] = CAR, CAR  # the car that films, and another
    owners[0, 250:], owners[0, 200:320, 100:140] = 1, 2
    hood = np.arange(HEIGHT)[:, None].repeat(WIDTH, 1) >= 580
    own = lift.Given.own(SimpleNamespace(names=names, owners=owners, bonnet=hood), 0)
    assert own[580:, :200].all() and own[580:, 280:].all() and not own[:580].any()
    assert not own[580:638, 201:279].any() and own[642:, 201:279].all()


@pytest.fixture
def wet(monkeypatch) -> tuple[lift.Ring, np.ndarray, np.ndarray]:
    """What a frame shows of a road with yellow lines, dry and with lights that are mirrored in it."""
    for name, value in FULL.items():
        monkeypatch.setattr(lift, name, value)
    ring = lift.Ring(Lane(), 0, lift.COARSE)
    dry = np.full((HEIGHT, WIDTH, 3), 90, np.float32)
    board = Image.new("L", (WIDTH, HEIGHT))
    for x in (380, 900):
        ImageDraw.Draw(board).line([(640, 300), (x, 700)], fill=255, width=5)
    dry[np.asarray(board) > 0] = 190, 160, 60
    lights = np.zeros_like(dry)
    for i, colour in enumerate([(120, 10, 10), (10, 110, 70), (120, 10, 10), (110, 100, 20)]):
        way = np.abs(ring.around - (0.35 - 0.22 * i)).argmin()  # a stripe that stands upright in the picture
        x, y = ring.x[:, way], np.arange(HEIGHT)
        at = np.interp(y + 0.5, ring.y[:, way], x)
        lights += np.exp(-(((np.arange(WIDTH) + 0.5 - at[:, None]) / 5) ** 2))[..., None] * np.array(colour)
    lights[:330] = 0
    return ring, dry, dry + lights


def test_a_wet_road_is_one_that_mirrors_lights(wet):
    ring, dry, shining = wet
    assert lift.mirrors([(ring, shining), (ring, shining)]) and not lift.mirrors([(ring, dry), (ring, dry)])


def test_lights_in_the_road_go_on_towards_the_camera(wet):
    ring, dry, shining = wet
    wide = len(ring.around)
    road = (ring.slope[:, None] < -0.08) & (ring.slope[:, None] > -0.3) & np.ones((1, wide), bool)
    view = SimpleNamespace(ring=ring, what=np.where(road, lift.GROUND, lift.SKY), known=road)
    found = lift._lights(view, shining)
    true = ring.of(shining - dry) * road[..., None]
    row = np.abs(ring.slope + 0.2).argmin()
    assert alike(found[row][None], true[row][None], np.ones((1, wide), bool)) > 30
    gap = np.zeros((lift.HIGH, lift.WIDE), bool)
    gap[800:] = True  # what the frame does not show of the picture from above
    memory = SimpleNamespace(looks=[view], lights=[found])
    more = lift._mirrored(memory, 0, gap)
    column = np.abs(ring.around - 0.35).argmin()
    assert more[205, column, 0] > 60 > 30 > more[-1, column, 0] > 2 and not more[:190].any()
    assert np.abs(more[205, column + 20]).max() < 5


def spots(shape: tuple[int, int]) -> lift._Spots:
    y, x = (v.ravel() for v in np.indices(shape))
    return lift._Spots(y, x, np.zeros((len(y), 3)), np.ones(len(y), bool))


def test_a_frame_of_another_light_goes_on_from_what_is_known():
    shape, cells = (80, 120), spots((80, 120))
    here = 4 + 0.3 * np.sin(cells.x / 3)[:, None] * np.ones(3)
    darker = (-0.4 + 0.002 * cells.x)[:, None] + np.array([0.02, 0, -0.02])
    theirs = here + darker
    theirs[(cells.y - 40) ** 2 + (cells.x - 20) ** 2 < 64] -= 1.2  # something dark that is there only
    more = lift._light(here - theirs, (cells.x < 40).astype(np.float32), cells, shape)
    off = np.abs(more + darker).max(1)
    assert np.quantile(off[cells.x < 40], 0.9) < 0.04 and off[cells.x < 80].max() < 0.15


def test_the_frames_that_fill_a_gap_take_turns_without_ragged_edges():
    """Each counts for what is usual at a place as surely as it shows it, and differs from it in broad strokes."""
    shape, cells = (80, 120), spots((80, 120))
    count, every = len(cells.x), np.arange(80 * 120)
    logs = [np.full((count, 3), v, np.float32) for v in (4, 4.1, 5, 5, 4.05)]
    sure = [np.full(count, v, np.float32) for v in (1, 1, 0.2, 0.3, 1)]
    found = [(k, every, much, light, None) for k, (much, light) in enumerate(zip(sure, logs, strict=True))]
    usual, enough = lift._usual(found, count)
    np.testing.assert_allclose(usual, 4.05)
    assert (enough == 1).all() and not lift._usual(found[:1], count)[1].any()
    dots = 0.4 * (np.random.default_rng(1).random(count) < 0.3)
    shadow = 0.8 * (cells.x > 80)
    off = lift._even(np.stack([dots + shadow] * 3, 1), sure[0], cells, shape)[:, 0]
    assert np.abs(off[cells.x < 70] - 0.12).max() < 0.09 and np.abs(off[cells.x > 90] - 0.92).max() < 0.09


def test_the_light_of_a_gap_does_not_drift_from_one_frame_to_the_next():
    """The frame before has filled it in, in the red light of a car that passes there. The next one has no such
    light, and must not take on all of it."""
    shape, cells = (80, 120), spots((80, 120))
    own, sure = (cells.x < 40).astype(np.float32), np.ones(len(cells.x), np.float32)
    away = np.hypot(cells.x - 90, cells.y - 40)
    off = 0.1 + np.exp(-((away / 20) ** 2))[:, None] * np.array([0.6, 0.35, 0.2])
    drifts, kept = lift._light(off, sure, cells, shape), lift._light(off, sure, cells, shape, own)
    assert drifts[away < 5, 0].min() > 0.55 and kept[away < 5, 0].max() < 0.45
    np.testing.assert_allclose(kept[cells.x < 40], 0.1, atol=0.03)
    # Where the frame shows nothing itself, what others have filled in is all there is.
    np.testing.assert_array_equal(lift._light(off, sure, cells, shape, 0 * own), drifts)


def test_the_light_of_rear_lamps_is_told_from_what_is_red_itself():
    """From above it would hang in the air beside the car. A wall of bricks that goes on elsewhere stays red."""
    y, x = np.indices((480, 640))
    car = (x > 300) & (x < 420) & (y > 200) & (y < 330)
    beside = np.hypot((300 - x).clip(0) + (x - 420).clip(0), (200 - y).clip(0) + (y - 330).clip(0))
    grey = np.array([60, 70, 50], np.float32) * np.ones((480, 640, 1), np.float32)
    lit = grey + (150 * np.exp(-beside / 40) * (x < 300))[..., None] * np.array([1, 0.05, 0.05], np.float32)
    far = np.where(car, np.log(lift.SHADE * lift.FOCAL / 130), -np.inf)  # .9 m are 130 pixels
    glow = lift._glow(lit, ~car, far)
    assert glow[65, 72] > 0.5 and glow[65, 50] < 0.15 and not glow[65, :36].any()  # further and further away
    left = np.log(lit[260, 290, 0] + 8) - glow[65, 72] - np.log(grey[260, 290, 0] + 8)
    assert abs(left) < 0.4 and not glow[:, 110:].any()
    bricks = np.where((y < 240)[..., None], np.array([140, 60, 50], np.float32), grey)
    assert lift._glow(bricks, ~car, far).max() < 0.05
    assert not lift._glow(lit, ~car, np.full_like(far, -np.inf)).any()  # there is no car


def test_nothing_gets_lighter_or_more_coloured_than_it_is_seen_anywhere():
    """At the edge of the bonnet the road mirrors the blue of the sky, and in another frame it is grey. Next to
    it a bright sky is seen where the other frame shows something dark."""
    shape, cells = (80, 120), spots((80, 120))
    grey, blue = np.full(3, 4.4), np.array([3.8, 3.95, 4.25])
    known = cells.x < 40
    here, theirs = np.where(known[:, None], blue, 0), np.tile(grey, (len(cells.x), 1))
    theirs[known & (cells.y > 60)] = 3.2
    here[known & (cells.y > 60)] = 5.0
    sure = known.astype(np.float32)
    more = lift._light(here - theirs, sure, cells, shape)
    bounds = lift._around(here, sure, cells, shape)
    seen = lift._parted(here)[known]
    assert (bounds[0][known] <= seen + 1e-5).all() and (bounds[1][known] >= seen - 1e-5).all()
    for axis in (1, 2):  # no edge anywhere
        steps = np.abs(np.diff(bounds.reshape(2, *shape, 4), axis=axis))
        assert (steps < np.array(lift.SLOPES) + 1e-4).all()
    kept = lift._within(theirs, more, bounds)
    np.testing.assert_allclose((theirs + kept)[known], (theirs + more)[known], atol=0.02)
    filled = (theirs + kept)[~known]
    assert (theirs + more)[~known].mean(1).max() > 5.1 and filled.mean(1).max() < 5.01
    assert np.ptp(filled, 1).max() < np.ptp(blue) + 0.01


def test_the_light_of_the_road_goes_on_where_nobody_saw_it():
    shape, cells = (96, 180), spots((96, 180))
    light = np.repeat((3 + 0.004 * cells.y + 0.002 * cells.x)[:, None], 3, 1).astype(np.float32)
    known = (cells.x > 90) & (cells.y < 60)
    line = np.abs(cells.x - 120) < 3
    on = lift._goes_on(np.where(line[:, None], light + 1, light), known.astype(np.float32), cells, shape)
    np.testing.assert_allclose(on[known], light[known], atol=0.06)
    assert light[known].min() - 0.02 < on.min() and on.max() < light[known].max() + 0.02
    assert np.abs(np.diff(on.reshape(*shape, 3), axis=1)).max() < 0.02  # no edge anywhere
    assert np.isfinite(lift._goes_on(light, np.zeros(len(light)), cells, shape)).all()


def test_wide_gaps_are_painted_and_narrow_ones_left():
    picture = np.full((1248, 2176, 3), 120, np.float32)
    gap = np.zeros(picture.shape[:2], bool)
    gap[700:1248, 200:2100] = gap[100:200, 300:420] = gap[300:308, 100:900] = True
    picture[gap] = 0  # what is hidden must not be mixed into what the painter is shown
    done, painted = (painter := Flat())(picture, gap)
    assert len(painter.shown) > 2
    for shown, hidden in painter.shown:
        assert not shown[:, hidden].any()
        assert 255 * shown[1, ~hidden].min() > 108  # 120 is around the gaps, and 200 what was painted before
    wide = gap.copy()
    wide[300:308] = False
    assert painted[wide].all() and not painted[300:308].any()
    np.testing.assert_allclose(done[wide], np.broadcast_to([10, 200, 30], (wide.sum(), 3)), atol=2)
    from scipy import ndimage

    near = ndimage.distance_transform_edt(~wide) <= lift.Painter.RIM + 1
    assert not painted[~near].any() and (done[~near & ~gap] == 120).all()


def test_what_is_known_between_narrow_gaps_is_not_painted_over():
    picture = np.full((1248, 2176, 3), 120, np.float32)
    gap, narrow = np.zeros((2, *picture.shape[:2]), bool)
    for at in range(304, 700, 20):  # a mesh of gaps, 8 pixels wide and 12 apart, beside a wide one
        narrow[300:700, at : at + 8] = narrow[at : at + 8, 300:700] = True
    gap[300:700, 760:900] = True
    gap[496:504, 690:770] = True  # and one of them leads into it
    gap |= narrow
    picture[gap] = 0
    done, painted = (painter := Flat())(picture, gap)
    assert painted[300:700, 760:900].all() and not painted[:, :740].any()
    np.testing.assert_array_equal(done[:, :740], picture[:, :740])
    assert all(not shown[:, hidden].any() for shown, hidden in painter.shown)
    untouched = Flat()
    assert not untouched(picture, narrow)[1].any() and not untouched.shown
