"""The road of a street as one sharp picture from above.

Gaussians lie on the ground like coins of nine centimetres, too coarse for lines and arrows. But the ground is a
surface, so the frames of the video can be laid on it. Each spot takes its colour from those that saw it from the
closest, without what stood in the way, after they were made equally bright and moved onto each other. Behind the
place where the car started nobody looked. The road goes on there as it began, with its lines.
"""

from __future__ import annotations

import io
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

import numpy as np

from worldgauge.scene import FRAMES, Object
from worldgauge.street import Street, View, spread, unbent

FINEST, LARGEST = 0.02, 4096  # metres across one pixel, and how many of them a phone takes in a row
STEP = 0.5  # metres between two heights
ASIDE, BEYOND, BACK = 13, 26, 9  # metres to both sides of the car's way, ahead of its end and behind its start
REACH = 24  # metres from which a picture still shows the ground well enough
SOFT = 18  # rows out of 288 over which a picture fades out next to what it does not show clearly
HOLE = 40  # square metres of a spot that nobody saw, up to which it is filled with what lies around it
PARTS = (72, 128)  # rows and columns in which a picture is compared with the road that passes there
BEGINS = 8  # metres of the road that tell how it looks behind the start


@dataclass
class Road:
    low: np.ndarray  # the corner with the smallest x and y
    cell: float
    colour: np.ndarray  # rows along y, columns along x, from 0 to 1
    known: np.ndarray  # how far each colour is to be trusted
    height: np.ndarray  # rows along y, `STEP` apart

    def pack(self) -> bytes:
        """Eight numbers, the heights and the picture."""
        from PIL import Image

        pixels, held = np.dstack([self.colour, self.known]).clip(0, 1), io.BytesIO()
        Image.fromarray((pixels * 255).round().astype(np.uint8)).save(held, "AVIF", quality=68, speed=4)
        (high, wide), (rows, columns) = self.known.shape, self.height.shape
        head = np.array([wide, high, *self.low, self.cell, columns, rows, STEP], "<f4")
        return head.tobytes() + self.height.astype("<f4").tobytes() + held.getvalue()


@dataclass
class Plan:
    """The ground cut into squares, and how high it lies."""

    low: np.ndarray
    cell: float
    wide: int
    tall: int
    height: np.ndarray

    @classmethod
    def around(cls, street: Street) -> Plan:
        first, last = street.camera(0), street.camera(FRAMES - 1)
        way = [street.camera(f)[:2, 3] for f in range(0, FRAMES, 4)]
        way = np.stack([first[:2, 3] - BACK * first[:2, 2], *way, last[:2, 3] + BEYOND * last[:2, 2]])
        low, high = way.min(0) - ASIDE, way.max(0) + ASIDE
        cell = max(FINEST, float((high - low).max()) / LARGEST)
        wide, tall = np.ceil((high - low) / cell).astype(int)
        columns, rows = np.ceil((high - low) / STEP).astype(int)
        return cls(low, cell, wide, tall, heights(street, low, (rows, columns)))

    def middles(self, index: np.ndarray) -> np.ndarray:
        return self.low + (np.stack([index % self.wide, index // self.wide], 1) + 0.5) * self.cell

    def level(self, place: np.ndarray) -> np.ndarray:
        from scipy import ndimage

        at = (place[:, ::-1] - self.low[::-1]) / STEP - 0.5
        return ndimage.map_coordinates(self.height, at.T, order=1, mode="nearest")


@dataclass
class Look:
    """The squares that one picture shows, and how its camera has to be moved so that it lies on the others."""

    view: View
    index: np.ndarray
    weight: np.ndarray
    moved: np.ndarray = field(default_factory=lambda: np.zeros(6))  # metres along three axes, turns around them

    def ways(self, plan: Plan) -> np.ndarray:
        """How each of its squares would move on the ground for each of those six."""
        place = plan.middles(self.index)
        x, y, down = (np.c_[place, plan.level(place)] - self.view.pose[:3, 3]).T
        down, none = np.minimum(down, -0.3), np.zeros(len(x))
        along_x = [none + 1, none, -x / down, -x * y / down, down + x * x / down, -y]
        along_y = [none, none + 1, -y / down, -down - y * y / down, x * y / down, x]
        return np.stack([along_x, along_y]).transpose(2, 1, 0)

    def part(self, plan: Plan, index: np.ndarray) -> np.ndarray:
        """In which part of the picture some squares are."""
        place = plan.middles(index)
        x, y, _ = onto(self.view, np.c_[place, plan.level(place)])
        rows, columns = (np.stack([y, x], 1) * PARTS / self.view.picture.shape[:2]).astype(int).T
        return rows.clip(0, PARTS[0] - 1) * PARTS[1] + columns.clip(0, PARTS[1] - 1)

    def colours(self, plan: Plan, picture: np.ndarray) -> np.ndarray:
        """Of its squares, one row each, from a picture with any number of colours."""
        from scipy import ndimage

        place = plan.middles(self.index) + np.einsum("nkd,k->nd", self.ways(plan), self.moved)
        x, y, _ = onto(self.view, np.c_[place, plan.level(place)])
        find = lambda p: ndimage.map_coordinates(p, [y - 0.5, x - 0.5], np.float32, order=1, mode="nearest")  # noqa: E731
        return np.stack([find(picture[..., k]) for k in range(picture.shape[2])], 1)


def onto(view: View, place: np.ndarray) -> np.ndarray:
    """Where a picture shows places, and how far ahead of its camera they are."""
    rows, columns = view.picture.shape[:2]
    x, y, z = ((place - view.pose[:3, 3]) @ view.pose[:3, :3]).T
    focal = rows / 2 / np.tan(0.5)
    return np.stack([x / z * focal + columns / 2, y / z * focal + rows / 2, z])


def heights(street: Street, low: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Of the ground, from the Gaussians that `pave` laid: flat ones that were never turned."""
    from scipy import ndimage

    cloud = street.cloud
    laid = (cloud.thing == 0) & (cloud.size[:, 2] < 0.006) & (np.abs(cloud.turn[:, 0]) > 0.9995)
    at = np.floor((cloud.place[laid, :2] - low) / STEP).astype(int)
    inside = ((at >= 0) & (at < shape[::-1])).all(1)
    index, place = at[inside, 1] * shape[1] + at[inside, 0], cloud.place[laid][inside]
    count = np.bincount(index, minlength=shape[0] * shape[1]).reshape(shape)
    total = np.bincount(index, place[:, 2], shape[0] * shape[1]).reshape(shape)
    nearest = ndimage.distance_transform_edt(count == 0, return_distances=False, return_indices=True)
    level = (total / np.maximum(count, 1))[tuple(nearest)]
    # What stands on the ground, a hedge or the foot of a tree, lifts it here and there, but not over metres.
    return ndimage.gaussian_filter(ndimage.grey_opening(level, 9, mode="nearest"), 1.2, mode="nearest")


def behind(things: Iterable[Object], eye: np.ndarray, rays: np.ndarray, long: np.ndarray) -> np.ndarray:
    """Which rays go through the box of a road user before they have gone so far."""
    hidden = np.zeros(len(rays), bool)
    for thing in things:
        turn, half = thing.pose[:3, :3], thing.size / 2 + 0.15
        with np.errstate(divide="ignore"):
            sides = (np.stack([-half, half]) - (eye - thing.pose[:3, 3]) @ turn)[:, None] / (rays @ turn)
        enters, leaves = sides.min(0).max(1), sides.max(0).min(1)
        hidden |= (enters < leaves) & (leaves > 0) & (enters < long)
    return hidden


def look(street: Street, plan: Plan, view: View) -> Look | None:
    """What a picture shows of the ground, without what stands before it."""
    from scipy import ndimage

    pose, eye, (rows, columns) = view.pose, view.pose[:3, 3], view.picture.shape[:2]
    # How far away the ground is in every direction, and how far away the street is there.
    lens = unbent(512, 288)
    across, down = np.meshgrid(np.arange(lens.width) + 0.5, np.arange(lens.height) + 0.5)
    rays = lens.rays(np.c_[across.ravel(), down.ravel()]) @ pose[:3, :3].T
    falling = np.maximum(-rays[:, 2], 1e-3)
    long = (eye[2] - plan.level(eye[None, :2])) / falling
    for _ in range(4):
        long = (eye[2] - plan.level(eye[:2] + rays[:, :2] * long[:, None].clip(0, 60))) / falling
    _, far = street.draw(view.frame, pose, lens=lens, far=True)
    lifted = np.abs(far.ravel() - long) * falling  # how high above the ground, or below, is what is seen there
    lifted[behind(street.objects(view.frame), eye, rays, long)] = 1  # some road users have holes, or are thin
    clear = ndimage.binary_erosion((lifted < 0.07).reshape(far.shape), iterations=3, border_value=1)
    near = [((np.arange(n) + 0.5) * m / n).astype(int) for n, m in zip(clear.shape, (rows, columns), strict=True)]
    clear &= view.clear(street)[np.ix_(*near)]
    fades = (ndimage.distance_transform_edt(clear) / SOFT).clip(0, 1) ** 2

    start = np.maximum((eye[:2] - REACH - plan.low) / plan.cell, 0).astype(int)
    end = np.minimum((eye[:2] + REACH - plan.low) / plan.cell, (plan.wide, plan.tall)).astype(int)
    index = (np.arange(start[1], end[1])[:, None] * plan.wide + np.arange(start[0], end[0])).ravel()
    place = plan.middles(index)
    ahead = (place - eye[:2]) @ pose[:2, 2] > 1
    index, place = index[ahead], place[ahead]
    place = np.c_[place, plan.level(place)]
    x, y, z = onto(view, place)
    shown = np.flatnonzero((z > 0.5) & (x > 1) & (x < columns - 1) & (y > 1) & (y < rows - 1))
    scale = lens.height / rows
    fades = fades[(y[shown] * scale).astype(int), (x[shown] * scale).astype(int)]
    shown, fades = shown[fades > 0], fades[fades > 0]
    x, y, away = x[shown], y[shown], place[shown] - eye
    reach, focal = np.linalg.norm(away, axis=1), rows / 2 / np.tan(0.5)
    covers = reach**3 / np.maximum(-away[:, 2], 0.3) / focal**2  # square metres under one pixel
    rim = np.minimum.reduce([x, columns - x, y, rows - y]) / (0.12 * rows)
    weight = fades * (1e-3 / covers) ** 2 * rim.clip(0, 1) * ((REACH - reach) / 4).clip(0, 1)
    some = weight > 0
    if some.sum() < 1000:
        return None
    return Look(view, index[shown][some].astype(np.int32), weight[some].astype(np.float32))


def together(plan: Plan, looks: list[Look], colours: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The sum of all pictures, each as heavy as it is to be trusted, and those weights."""
    total = np.zeros((plan.tall * plan.wide, colours[0].shape[1]), np.float32)
    sure = np.zeros(plan.tall * plan.wide, np.float32)
    for seen, colour in zip(looks, colours, strict=True):
        total[seen.index] += colour * seen.weight[:, None]
        sure[seen.index] += seen.weight
    return total, sure


def settle(plan: Plan, looks: list[Look], rounds: int = 6) -> None:
    """Moves the pictures onto each other. They are off by some centimetres, since nobody measured where a
    generated video was filmed from. Steps of Lucas and Kanade's method, against the mean of the others."""
    from scipy import ndimage

    usual = np.array([0.05, 0.05, 0.05, 0.003, 0.003, 0.003])  # metres, and radians
    grey = [(s.view.picture.astype(np.float32) @ np.float32([0.3, 0.6, 0.1]))[..., None] / 255 for s in looks]
    for _ in range(rounds):
        colours = [s.colours(plan, g) for s, g in zip(looks, grey, strict=True)]
        colours = [c - np.median(c) for c in colours]
        total, sure = together(plan, looks, colours)
        mean = (total[:, 0] / np.maximum(sure, 1e-20)).reshape(plan.tall, plan.wide)
        mean = ndimage.gaussian_filter(mean, 1.5)
        slope = [np.gradient(mean, plan.cell, axis=a).ravel() for a in (1, 0)]
        for seen, colour in zip(looks, colours, strict=True):
            others = sure[seen.index] - seen.weight
            some = others > 0.1 * seen.weight
            index = seen.index[some]
            off = (total[index, 0] - (seen.weight * colour[:, 0])[some]) / others[some] - colour[some, 0]
            along = sum(s[index, None] * seen.ways(plan)[some, :, d] for d, s in enumerate(slope))
            weight = np.sqrt(seen.weight[some]) * np.exp(-((off / 0.15) ** 2))
            hold = 1e-3 * weight.sum() * np.diag((0.05 / usual) ** 2)  # what shows no lines stays where it is
            step = np.linalg.solve((along * weight[:, None]).T @ along + hold, (along * weight[:, None]).T @ off)
            seen.moved = seen.moved + step.clip(-2 * usual, 2 * usual)
        middle = np.mean([s.moved for s in looks], 0)
        for seen in looks:
            seen.moved = (seen.moved - middle).clip(-8 * usual, 8 * usual)


def even(plan: Plan, looks: list[Look]) -> list[np.ndarray]:
    """What each picture shows of the ground, as bright as the others are there."""
    colours = [s.colours(plan, s.view.picture) / 255 for s in looks]
    gains = np.ones((len(looks), 3), np.float32)
    for _ in range(3):
        total, sure = together(plan, looks, [c * g for c, g in zip(colours, gains, strict=True)])
        total /= np.maximum(sure, 1e-20)[:, None]
        for i, (seen, colour) in enumerate(zip(looks, colours, strict=True)):
            some = slice(None, None, max(1, len(seen.index) // 20000))
            gains[i] = np.median((total[seen.index[some]] + 0.02) / (colour[some] + 0.02), 0).clip(0.7, 1.4)
        gains /= gains.mean(0)
    return [c * g for c, g in zip(colours, gains, strict=True)]


def dim(plan: Plan, looks: list[Look], colours: list[np.ndarray]) -> np.ndarray:
    """How much darker or brighter each part of the picture is than the road that passes there, as a logarithm, in
    72 x 128 parts. What is always at the same spot of the picture belongs to the car that films."""
    from scipy import ndimage

    # Pictures from further away are blurred, but as bright as the others, so here they have nearly as much to say.
    looks = [replace(seen, weight=seen.weight**0.25) for seen in looks]
    total, sure = together(plan, looks, colours)
    parts, off = [], []
    for seen, colour in zip(looks, colours, strict=True):
        some = np.arange(0, len(seen.index), max(1, len(seen.index) // 40000))
        others = sure[seen.index[some]] - seen.weight[some]
        some, others = some[others > 0.1 * seen.weight[some]], others[others > 0.1 * seen.weight[some]]
        index = seen.index[some]
        rest = (total[index] - colour[some] * seen.weight[some, None]) / others[:, None]
        off.append(np.log((colour[some].mean(1) + 0.02) / (rest.mean(1).clip(0) + 0.02)))
        parts.append(seen.part(plan, index))
    parts, off = np.concatenate(parts), np.concatenate(off)
    order = np.lexsort((off, parts))
    ends = np.searchsorted(parts[order], np.arange(PARTS[0] * PARTS[1] + 1))
    found = off[order][np.minimum((ends[:-1] + ends[1:]) // 2, len(off) - 1)]
    found[np.diff(ends) < 20] = 0
    return ndimage.median_filter(found.reshape(PARTS), 3).ravel()


def goes_on(plan: Plan, street: Street, colour: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The road behind the start as it began: every spot has the colour that is usual so far aside, and broken
    lines are mirrored. Gives that colour for every square, and which of them are behind the start."""
    from scipy import ndimage

    pose = street.camera(0)
    start, along = pose[:2, 3], pose[:2, 2] / np.linalg.norm(pose[:2, 2])
    aside = np.array([-along[1], along[0]])
    s, d = np.arange(-BACK, 16, plan.cell), np.arange(-ASIDE, ASIDE, plan.cell)
    place = start + s[:, None, None] * along + d[None, :, None] * aside
    at = ((place - plan.low) / plan.cell - 0.5)[..., ::-1].transpose(2, 0, 1)
    seen = ndimage.map_coordinates(known.astype(np.float32), at, order=0) > 0
    rows, first = np.arange(len(s))[:, None], np.where(seen.any(0), seen.argmax(0), len(s))
    begins = seen & (rows < first + BEGINS / plan.cell)
    enough = begins.sum(0) > 0.3 * BEGINS / plan.cell
    if not enough.any():
        return colour, np.zeros_like(known)
    first = np.interp(d, d[enough], first[enough]).astype(int)
    strip = np.stack([ndimage.map_coordinates(colour[..., k], at, np.float32, order=1) for k in range(3)], 2)
    usual = np.nanmedian(np.where(begins[..., None], strip, np.nan)[:, enough], 0)
    usual = np.stack([np.interp(d, d[enough], usual[:, k]) for k in range(3)], 1).astype(np.float32)
    # A broken line comes and goes, at least three times, and is narrow, with none close to it.
    more = np.where(seen[..., None], strip - usual, 0)
    painted = ndimage.binary_opening(np.abs(more).max(2) > 0.06, np.ones((round(0.5 / plan.cell), 1)))
    share = painted.sum(0) / np.maximum(seen.sum(0), 1)
    broken = ((painted[1:] & ~painted[:-1]).sum(0) > 2) & (share > 0.15) & (share < 0.7)
    close, count = ndimage.label(ndimage.binary_dilation(broken, iterations=round(0.3 / plan.cell)))
    broken &= np.append(False, np.bincount(close, minlength=count + 1)[1:] * plan.cell < 1)[close]
    mirrored = 2 * first - rows
    more = np.take_along_axis(more * painted[..., None], mirrored.clip(0, len(s) - 1)[..., None], 0)
    strip = usual + more * (broken & (rows < first) & (mirrored < len(s)))[..., None]

    y, x = np.indices(known.shape)
    off = plan.low + (np.stack([x, y], -1) + 0.5) * plan.cell - start
    row, column = ((v / plan.cell).astype(int) for v in (off @ along + BACK, off @ aside + ASIDE))
    inside = (row >= 0) & (row < len(s)) & (column >= 0) & (column < len(d))
    row, column = row.clip(0, len(s) - 1), column.clip(0, len(d) - 1)
    after = (row - first[column]) * plan.cell
    asked = (column >= enough.argmax()) & (column < len(d) - enough[::-1].argmax())
    asked, usual = asked & inside, strip[row, column]
    # The light may change along the way: how far the road is from what is usual where it begins is carried on.
    off = colour - usual
    tells = 1.0 * (known & asked & (after < BEGINS) & (np.abs(off).max(2) < 0.06))[..., None]
    return usual + spread(off * tells, tells), asked & (after < 0.2)


def lay(street: Street, views: Iterable[View]) -> Road:
    """`views` are what the car filmed, without the bend of its lens."""
    from scipy import ndimage

    plan = Plan.around(street)
    looks = [seen for view in views if (seen := look(street, plan, view))]
    darker = dim(plan, looks, even(plan, looks))
    for seen in looks:
        seen.weight *= np.exp(-((darker[seen.part(plan, seen.index)] / 0.2) ** 2))
    settle(plan, looks)
    total, sure = together(plan, looks, even(plan, looks))
    shape = (plan.tall, plan.wide)
    known = sure.reshape(shape) > 0
    colour = total.reshape(*shape, 3) / np.maximum(sure, 1e-20).reshape(*shape, 1)
    begun, unseen = goes_on(plan, street, colour, known)
    colour = spread(colour * known[..., None], 1.0 * known[..., None])
    colour[unseen & ~known] = begun[unseen & ~known]
    known |= unseen
    holes, count = ndimage.label(~known)
    small = np.bincount(holes.ravel(), minlength=count + 1) * plan.cell**2 < HOLE
    small[np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))] = small[0] = False
    known |= small[holes]
    inner = ndimage.distance_transform_edt(np.pad(ndimage.binary_opening(known, iterations=2), 1))[1:-1, 1:-1]
    return Road(plan.low, plan.cell, colour, (inner * plan.cell / 0.3).clip(0, 1), plan.height)
