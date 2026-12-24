"""Was each object of the scene drawn, and in the right place?

An object is asked about only in frames where the scene says it can be seen well. In each of them all objects are
paired with all detections at once, so that each detection stands for one object. It fits an object if their
outlines agree, or if it is as large and less than an arm's length beside it. Whoever is left over may also be
somebody who was drawn a few steps from their place. An object is missing where nothing fits it. Where something
does that stands for a neighbour, or something too faint to be sure of, there is no telling. Nor is there where a
second model of another kind has been asked and does not agree.

The place of what was found is compared in metres: the bottom edge of the detection is followed along the camera's
rays down to the height the object stands on.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from worldgauge.detect import Detection
from worldgauge.scene import HEIGHT, WIDTH, Object, Scene, Sight

# Which detections may stand for which labels. A detector calls a van a car one moment and a truck the next.
_VEHICLES = frozenset({"car", "truck", "bus", "train"})
_RIDERS = frozenset({"person", "bicycle", "motorcycle"})
MATCHES: Mapping[str, frozenset[str]] = {
    "Automobile": _VEHICLES,
    "Heavy_truck": _VEHICLES,
    "Bus": _VEHICLES,
    "Train_or_tram_car": _VEHICLES,
    "Trolley_bus": _VEHICLES,
    "Other_vehicle": _VEHICLES,
    "Trailer": _VEHICLES,
    "Person": frozenset({"person"}),
    "Rider": _RIDERS,
}


@dataclass(frozen=True, slots=True)
class Rules:
    """When an object is asked about, and when a detection counts as it."""

    share: float = 0.6  # of the object that no other object hides
    height: float = 24  # pixels from top to bottom
    margin: float = 4  # pixels to the edge of the picture
    agreement: float = 0.3  # shared area of the outlines over their joint area, for one drawn in its place
    aside: float = 0.8  # metres to the left or right, for one drawn beside it,
    lower: float = 0.7  # metres up or down the picture,
    taller: float = 1.7  # and times as high or as low; the three count together
    astray: float = 2.5  # times as far, for one who is left over
    sure: float = 0.5  # how sure the detector must be of one who is left over, or was never found more clearly
    habit: float = 2.0  # what it counts for to have been found for sure in all other frames, if two could be meant
    shown: float = 0.1  # how much of a place the second model must see somebody in for somebody to be there
    glimpse: float = 0.1  # of an object must be in view before it can be what the detector saw
    frames: int = 4  # looks at an object before anything is said about it
    stranger_score: float = 0.6  # how sure the detector must be of something the scene does not have
    stranger_cover: float = 0.3  # and how little of it may lie in the outline of something it does have


@dataclass(frozen=True, slots=True)
class Shift:
    """How far from its place an object was drawn, in metres."""

    right: float
    beyond: float
    doubt: float  # how far `beyond` moves when the bottom edge is three pixels off


@dataclass(slots=True)
class Look:
    """One object in one frame."""

    frame: int
    outline: np.ndarray
    distance: float
    found: Detection | None
    shift: Shift | None
    clear: bool = True  # not if what stands there is a neighbour or too faint, or if the two models disagree
    rival: str | None = None  # the neighbour it was who stands there

    @property
    def there(self) -> bool | None:
        """Whether it was drawn, or None if there is no telling."""
        return self.found is not None if self.clear else None


@dataclass(slots=True)
class Finding:
    """One object over a whole video."""

    object: str
    kind: str
    looks: list[Look] = field(default_factory=list)

    @property
    def drawn(self) -> float:
        """The share of the looks in which it was found."""
        return sum(look.there is True for look in self.looks) / len(self.looks)

    @property
    def state(self) -> str:
        """What there is to say of the whole video. It takes more to call something missing than drawn."""
        looks = len(self.looks)
        there, nobody = (sum(look.there is answer for look in self.looks) for answer in (True, False))
        if 4 * nobody >= 3 * looks and 8 * there <= looks:
            return "missing"
        if 2 * there >= looks and there >= 3 * nobody:
            return "drawn"
        return "at times" if there and nobody and 2 * (there + nobody) >= looks else "unclear"

    @property
    def rival(self) -> str | None:
        """The neighbour that somebody drawn once stands for as well, in at least half of the looks. One of the two
        is missing then, and there is no telling which."""
        (key, times), *_ = Counter(look.rival for look in self.looks if look.rival).most_common(1) or [(None, 0)]
        return key if 2 * times >= len(self.looks) else None

    @property
    def distance(self) -> float:
        return float(np.median([look.distance for look in self.looks]))

    def shift(self, doubt: float = 1.0) -> Shift | None:
        """The middle one of the shifts that can be measured to within `doubt` metres."""
        sure = [s for look in self.looks if look.clear and (s := look.shift) and s.doubt <= doubt]
        if not sure:
            return None
        return Shift(*(float(np.median([getattr(s, k) for s in sure])) for k in ("right", "beyond", "doubt")))


@dataclass(frozen=True, slots=True)
class Stranger:
    """A road user in the video where the scene has none."""

    frame: int
    found: Detection


@dataclass(slots=True)
class Verdict:
    findings: list[Finding]
    strangers: list[Stranger]


def asked(scene: Scene, frames: Iterable[int], rules: Rules = Rules()) -> dict[str, list[tuple[int, Sight]]]:
    """The objects that a video of this scene will be asked about, with the frames they are looked at in."""
    out: dict[str, list[tuple[int, Sight]]] = {}
    for frame in frames:
        kinds = {o.id: o.kind for o in scene.objects(frame)}
        for key, sight in scene.look(frame).items():
            if kinds[key] in MATCHES and in_question(sight, rules):
                out.setdefault(key, []).append((frame, sight))
    return {key: looks for key, looks in out.items() if len(looks) >= rules.frames}


def _matches(thing: Object) -> frozenset[str]:
    """Some riders sit in a cabin, and that looks like a small car."""
    closed = thing.kind == "Rider" and thing.size[1] > 1.2
    return MATCHES[thing.kind] | (_VEHICLES if closed else frozenset())


def _agreement(a: np.ndarray, b: np.ndarray) -> float:
    across = min(a[2], b[2]) - max(a[0], b[0])
    down = min(a[3], b[3]) - max(a[1], b[1])
    if across <= 0 or down <= 0:
        return 0.0
    shared = across * down
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def _whole(detections: Sequence[Detection]) -> list[Detection]:
    """Without the ones that show only the legs of somebody who was also found as a whole."""
    kept: list[Detection] = []
    for d in sorted(detections, key=lambda d: -d.score):
        left, top, right, bottom = d.box
        legs = d.kind == "person" and any(
            k.kind == "person"
            and min(right, k.box[2]) - max(left, k.box[0]) > (right - left) / 2
            and bottom - top < 0.8 * (tall := k.box[3] - k.box[1])
            and abs(bottom - k.box[3]) < 0.08 * tall
            for k in kept
        )
        if not legs:
            kept.append(d)
    return kept


def _misfit(sight: Sight, height: float, box: np.ndarray, rules: Rules, astray: float) -> float:
    """How badly a detection fits an object this many metres high. From 1 on it is another one."""
    outline = sight.outline
    tall = outline[3] - outline[1]
    metre = tall / height  # in pixels, at that distance
    aside = (box[0] + box[2] - outline[0] - outline[2]) / 2 / metre
    lower = (box[3] - outline[3]) / metre
    taller = np.log((box[3] - box[1]) / tall)
    if taller < 0:  # what is hidden cannot be part of the detection
        taller = min(0.0, taller - np.log(sight.visible))
    parts = aside / rules.aside / astray, lower / rules.lower / astray, taller / np.log(rules.taller)
    agreement = _agreement(outline, box)
    return min(float(np.linalg.norm(parts)), 1 - agreement if agreement >= rules.agreement else 1.0)


def _cheapest(cost: np.ndarray) -> np.ndarray:
    """A column for every row, no column twice, with the least sum. By shortest paths, one row after the other
    (Jonker and Volgenant 1987)."""
    rows, columns = cost.shape
    paid, off = np.zeros(rows + 1), np.zeros(columns + 1)
    owner = np.zeros(columns + 1, int)  # the row that has each column, from 1; column 0 is where a path starts
    for row in range(1, rows + 1):
        owner[0], at = row, 0
        least, before, done = np.full(columns + 1, np.inf), np.zeros(columns + 1, int), np.zeros(columns + 1, bool)
        while owner[at]:
            done[at] = True
            here = np.r_[np.inf, cost[owner[at] - 1] - paid[owner[at]] - off[1:]]
            closer = ~done & (here < least)
            least[closer], before[closer] = here[closer], at
            after = int(np.where(done, np.inf, least).argmin())
            step = least[after]
            paid[owner[done]] += step
            off[done] -= step
            least[~done] -= step
            at = after
        while at:
            owner[at] = owner[before[at]]
            at = before[at]
    chosen = np.empty(rows, int)
    chosen[owner[1:][owner[1:] > 0] - 1] = np.flatnonzero(owner[1:])
    return chosen


@dataclass(slots=True)
class _View:
    """What could be meant by what in one frame."""

    keys: list[str]
    shares: np.ndarray  # how much of each object there is to be seen
    detections: list[Detection]
    misfit: np.ndarray  # one row for every object
    astray: np.ndarray  # the same for one who was drawn a few steps from their place


def _view(
    things: Mapping[str, Object], sights: Mapping[str, Sight], found: Sequence[Detection], rules: Rules
) -> _View:
    detections = _whole(found)
    keys = [key for key, sight in sights.items() if sight.visible >= rules.glimpse and things[key].kind in MATCHES]
    near, far = np.ones((2, len(keys), len(detections)))
    for i, key in enumerate(keys):
        sight, height = sights[key], things[key].size[2]
        for j, d in enumerate(detections):
            if d.kind in _matches(things[key]):
                near[i, j] = _misfit(sight, height, d.box, rules, 1)
                far[i, j] = _misfit(sight, height, d.box, rules, rules.astray)
    return _View(keys, np.array([sights[key].visible for key in keys]), detections, near, far)


def _paired(views: Sequence[_View], misfits: Sequence[np.ndarray], habit: float) -> list[dict[str, int]]:
    """Which detection stands for each object in every frame. Where two could be meant, the one in plain view comes
    before the one behind it, and the one who was found more often and more clearly in the other frames before the
    one who was not: nobody turns into a neighbour halfway through a video."""
    looks = Counter(key for view in views for key in view.keys)
    often: dict[str, float] = dict.fromkeys(looks, 0.0)
    for _ in range(12):  # it settles after a few
        pairs = []
        for view, misfit in zip(views, misfits, strict=True):
            rows, columns = misfit.shape
            cost = np.full((rows, columns + rows), np.inf)
            cost[np.arange(rows), columns + np.arange(rows)] = 0  # to stay without
            used = np.array([habit * often[key] / looks[key] for key in view.keys])
            gain = view.shares[:, None] * (1 - misfit + used[:, None])
            cost[:, :columns] = np.where(misfit < 1, -gain, np.inf)
            pairs.append({key: int(j) for key, j in zip(view.keys, _cheapest(cost), strict=True) if j < columns})
        before, often = often, dict.fromkeys(looks, 0.0)
        for view, some in zip(views, pairs, strict=True):
            for key, j in some.items():
                often[key] += view.detections[j].score
        if often == before:
            break
    return pairs


def _pairs(views: Sequence[_View], rules: Rules) -> list[dict[str, int]]:
    """The same, and then whoever is left over for the objects that were hardly found."""
    pairs = _paired(views, [v.misfit for v in views], rules.habit)
    looks, often = Counter(key for v in views for key in v.keys), Counter(key for some in pairs for key in some)
    misfits = []
    for v, taken in zip(views, pairs, strict=True):
        misfit = v.astray.copy()
        misfit[:, [j for j, d in enumerate(v.detections) if j in taken.values() or d.score < rules.sure]] = 1
        misfit[[i for i, key in enumerate(v.keys) if key in taken or often[key] >= looks[key] / 2]] = 1
        misfits.append(misfit)
    more = _paired(views, misfits, rules.habit)
    often += Counter(key for some in more for key in some)
    return [
        taken | {key: j for key, j in some.items() if often[key] >= looks[key] / 2}
        for taken, some in zip(pairs, more, strict=True)
    ]


def in_question(sight: Sight, rules: Rules) -> bool:
    box = sight.outline
    return (
        box is not None
        and sight.visible >= rules.share
        and box[3] - box[1] >= rules.height
        and box[0] >= rules.margin
        and box[1] >= rules.margin
        and box[2] <= WIDTH - rules.margin
        and box[3] <= HEIGHT - rules.margin
    )


def _standing(scene: Scene, camera_pose: np.ndarray, box: np.ndarray, floor: float) -> np.ndarray | None:
    """The place in the world under the middle of the box's bottom edge, at the height of the floor."""
    ray = camera_pose[:3, :3] @ scene.camera.rays(np.array([[(box[0] + box[2]) / 2, box[3]]]))[0]
    if ray[2] > -1e-3:
        return None
    start = camera_pose[:3, 3]
    return start + ray * (floor - start[2]) / ray[2]


def _shift(scene: Scene, frame: int, thing: Object, expected: np.ndarray, found: np.ndarray) -> Shift | None:
    pose = scene.camera_pose(frame)
    floor = thing.pose[2, 3] - thing.size[2] / 2
    lower = found + np.array([0, 0, 0, 3.0])
    places = [_standing(scene, pose, box, floor) for box in (expected, found, lower)]
    if any(place is None for place in places):
        return None
    here, there, nearer = (place[:2] for place in places)
    ahead = here - pose[:2, 3]
    ahead /= np.linalg.norm(ahead)
    step = there - here
    return Shift(
        right=float(step @ (ahead[1], -ahead[0])),
        beyond=float(step @ ahead),
        doubt=float(np.linalg.norm(there - nearer)),
    )


def _covered(box: np.ndarray, outlines: Sequence[np.ndarray]) -> float:
    """The largest share of the box that lies in one of the outlines."""
    area = (box[2] - box[0]) * (box[3] - box[1])
    best = 0.0
    for o in outlines:
        across, down = min(box[2], o[2]) - max(box[0], o[0]), min(box[3], o[3]) - max(box[1], o[1])
        if across > 0 and down > 0:
            best = max(best, across * down / area)
    return best


def judge(
    scene: Scene,
    seen: Mapping[int, Sequence[Detection]],
    rules: Rules = Rules(),
    filled: Mapping[int, Mapping[str, float]] | None = None,
) -> Verdict:
    """What became of each object, from the detections in some of the video's frames, and if a second model was
    asked, from how much of every object's place it saw filled."""
    findings: dict[str, Finding] = {}
    strangers: list[Stranger] = []
    frames = sorted(seen)
    things = [{o.id: o for o in scene.objects(frame)} for frame in frames]
    sights = [{key: s for key, s in scene.look(frame).items() if s.outline is not None} for frame in frames]
    views = [_view(*known, seen[frame], rules) for *known, frame in zip(things, sights, frames, strict=True)]
    pairs = _pairs(views, rules)
    best: dict[str, float] = {}
    for view, taken in zip(views, pairs, strict=True):
        for key, j in taken.items():
            best[key] = max(best.get(key, 0), view.detections[j].score)
    for frame, known, sight_of, view, taken in zip(frames, things, sights, views, pairs, strict=True):
        for key, sight in sight_of.items():
            thing = known[key]
            if thing.kind not in MATCHES or not in_question(sight, rules):
                continue
            found = view.detections[taken[key]] if key in taken else None
            shift = _shift(scene, frame, thing, sight.outline, found.box) if found else None
            rival = None
            if found:
                clear = best[key] >= rules.sure and (found.shown is None or found.shown >= rules.shown)
            else:
                misfit = view.misfit[view.keys.index(key)]
                clear = not (misfit < 1).any() and (filled or {}).get(frame, {}).get(key, 0) < rules.shown
                if (misfit < 1).any():
                    rival = {j: other for other, j in taken.items()}.get(int(misfit.argmin()))
            finding = findings.setdefault(key, Finding(key, thing.kind))
            finding.looks.append(Look(frame, sight.outline, sight.distance, found, shift, clear, rival))
        outlines = [sight.outline for sight in sight_of.values()]
        strangers += [
            Stranger(frame, d)
            for i, d in enumerate(view.detections)
            if i not in taken.values()
            and d.score >= rules.stranger_score
            and d.box[3] - d.box[1] >= rules.height
            and _covered(d.box, outlines) < rules.stranger_cover
        ]
    return Verdict([f for f in findings.values() if len(f.looks) >= rules.frames], strangers)
