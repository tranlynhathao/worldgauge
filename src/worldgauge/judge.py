"""Was each object of the scene drawn, and in the right place?

An object is asked about only in frames where the scene says it can be seen well. A detection fits it if their
outlines agree, or if it is as large and less than an arm's length beside it. The detections are followed through
the video first, and each figure stands for one object only, the one whose way it goes: whoever stands in the
right place for a moment and then walks elsewhere is somebody else. Figures that are left over may also be
somebody who was drawn a few steps from their place and goes the same way there.

An object is missing where nothing fits it. Where something does that stands for a neighbour, or something too
faint to be sure of, there is no telling. Nor is there if a second model of another kind has been asked and does
not see the figure in any fair share of the frames.

The place of what was found is compared in metres: the bottom edge of the detection is followed along the
camera's rays down to the height the object stands on.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from worldgauge import track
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
    astray: float = 2.0  # times as far, for one who is left over: fewer decoys pass for drawn than with more
    sure: float = 0.5  # how sure the detector must be of somebody in a tenth of the frames in which it finds them
    habit: float = 2.0  # what it counts for to have been found for sure in all other frames, if two could be meant
    shown: float = 0.1  # how much of a place the second model must see somebody in for somebody to be there,
    agreed: float = 0.2  # and in how many of the frames in which somebody was found
    glimpse: float = 0.1  # of an object must be in view before it can be what the detector saw
    frames: int = 30  # of the video in which it must be in plain view before anything is said about it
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
    pasted: tuple[int, int] | None = None  # how many were seen, of how many who were pasted in its place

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
            seen, pasted = self.pasted or (0, 0)  # where they are overlooked too, nobody is known to be missing
            return "missing" if 4 * seen >= 3 * pasted else "unclear"
        if 2 * there >= looks and there >= 3 * nobody:
            return "drawn"
        return "at times" if there and nobody and 2 * (there + nobody) >= looks else "unclear"

    @property
    def rival(self) -> str | None:
        """The neighbour whose figure is the only one here, in at least three quarters of the looks. If two are
        drawn as one, one of them is missing, and there is no telling which."""
        (key, times), *_ = Counter(look.rival for look in self.looks if look.rival).most_common(1) or [(None, 0)]
        return key if 4 * times >= 3 * len(self.looks) and not self.drawn else None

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
    frames = sorted(frames)
    for frame in frames:
        kinds = {o.id: o.kind for o in scene.objects(frame)}
        for key, sight in scene.look(frame).items():
            if kinds[key] in MATCHES and in_question(sight, rules):
                out.setdefault(key, []).append((frame, sight))
    return {key: looks for key, looks in out.items() if len(looks) * _step(frames) >= rules.frames}


def _step(frames: Sequence[int]) -> int:
    """How many frames of the video each of these stands for."""
    return int(np.median(np.diff(frames))) if len(frames) > 1 else 1


def closed(thing: Object) -> bool:
    """Some riders sit in a cabin, and that looks like a small car."""
    return thing.kind == "Rider" and thing.size[1] > 1.2


def _matches(thing: Object) -> frozenset[str]:
    return MATCHES[thing.kind] | (_VEHICLES if closed(thing) else frozenset())


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    """The shared area of two boxes over their joint area."""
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


def _apart(sight: Sight, height: float, box: np.ndarray, rules: Rules) -> np.ndarray:
    """How far a detection is beside and below an object this many metres high, and how much taller it is, each as
    a share of what may be."""
    outline = sight.outline
    tall = outline[3] - outline[1]
    metre = tall / height  # in pixels, at that distance
    aside = (box[0] + box[2] - outline[0] - outline[2]) / 2 / metre
    lower = (box[3] - outline[3]) / metre
    taller = np.log((box[3] - box[1]) / tall)
    if taller < 0:  # what is hidden cannot be part of the detection
        taller = min(0.0, taller - np.log(sight.visible))
    return np.array([aside / rules.aside, lower / rules.lower, taller / np.log(rules.taller)])


def _misfit(apart: np.ndarray, outline: np.ndarray, box: np.ndarray, rules: Rules) -> float:
    """How badly a detection fits an object. From 1 on it is another one."""
    far, shared = float(np.linalg.norm(apart)), agreement(outline, box)
    return min(far, 1 - shared) if shared >= rules.agreement else far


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

    rows: np.ndarray  # the objects, as numbers
    shares: np.ndarray  # how much of each object there is to be seen
    detections: list[Detection]
    tracks: np.ndarray  # the number of the track of every detection
    apart: np.ndarray  # how far each object is from each detection, in three ways
    misfit: np.ndarray  # and how badly the two fit


def _views(
    keys: Mapping[str, int],
    things: Sequence[Mapping[str, Object]],
    sights: Sequence[Mapping[str, Sight]],
    frames: Sequence[int],
    seen: Mapping[int, Sequence[Detection]],
    rules: Rules,
) -> list[_View]:
    views, found = [], [_whole(seen[frame]) for frame in frames]
    for known, sight_of, detections, tracks in zip(
        things, sights, found, track.follow(frames, found), strict=True
    ):
        here = [key for key, s in sight_of.items() if key in keys and s.visible >= rules.glimpse]
        apart = np.zeros((len(here), len(detections), 3))
        misfit = np.full(apart.shape[:2], np.inf)
        for i, key in enumerate(here):
            sight, thing = sight_of[key], known[key]
            for j, d in enumerate(detections):
                if d.kind in _matches(thing):
                    apart[i, j] = _apart(sight, thing.size[2], d.box, rules)
                    misfit[i, j] = _misfit(apart[i, j], sight.outline, d.box, rules)
        rows, shares = (
            np.array([keys[key] for key in here], int),
            np.array([sight_of[key].visible for key in here]),
        )
        views.append(_View(rows, shares, detections, tracks, apart, misfit))
    return views


def _paired(
    views: Sequence[_View], misfits: Sequence[np.ndarray], count: int, rules: Rules
) -> tuple[np.ndarray, np.ndarray]:
    """The object that each track stands for, or -1, and how much speaks for that. In every frame an object has one
    figure at most, and a rider one more for what they ride. Where two could be meant, the one in plain view comes
    before the one behind it, and the one who was found more often and more clearly in the other frames before the
    one who was not."""
    tracks = 1 + max((int(view.tracks.max(initial=-1)) for view in views), default=-1)
    fit, weight, looks = np.zeros((count, tracks)), np.zeros((count, tracks)), np.zeros(count)
    for view, misfit in zip(views, misfits, strict=True):
        known = np.isfinite(misfit) * view.shares[:, None]
        fit[np.ix_(view.rows, view.tracks)] += known * np.clip(1 - misfit, -1, 1)
        weight[np.ix_(view.rows, view.tracks)] += known
        looks[view.rows] += 1
    mean, may = fit / np.maximum(weight, 1e-9), fit > 0
    ridden = [np.array([track.GROUPS.get(d.kind) == 1 for d in view.detections], bool) for view in views]
    while True:
        often = np.zeros(count)
        for _ in range(12):  # it settles after a few
            held, before, often = np.zeros((count, tracks), bool), often, np.zeros(count)
            for view, below in zip(views, ridden, strict=True):
                rows, columns = view.rows, view.tracks
                used = rules.habit * before[rows] / looks[rows]
                gain = view.shares[:, None] * (mean[np.ix_(rows, columns)] + used[:, None])
                gain[~may[np.ix_(rows, columns)]] = -np.inf
                best = np.zeros(len(rows))
                for part in (~below, below):
                    some = np.flatnonzero(part)
                    # Everybody may also stay without.
                    cost = np.full((len(rows), len(some) + len(rows)), np.inf)
                    cost[:, : len(some)] = -gain[:, some]
                    cost[np.arange(len(rows)), len(some) + np.arange(len(rows))] = 0
                    for i, j in enumerate(_cheapest(cost)):
                        if j < len(some):
                            held[rows[i], columns[some[j]]] = True
                            best[i] = max(best[i], view.detections[some[j]].score)
                often[rows] += best
            if (often == before).all():
                break
        owner = np.where(held, fit, -np.inf).argmax(0) if tracks else np.zeros(0, int)
        clash = held & (np.arange(count)[:, None] != owner)
        if not clash.any():
            break
        may &= ~clash  # a figure that two would have at different times is that of the one whom it fits better
    owner, worth = np.where(held.any(0), owner, -1), np.zeros(tracks)
    for view in views:
        share = np.zeros(count)
        share[view.rows] = view.shares
        scores = np.array([d.score for d in view.detections])
        whose = owner[view.tracks]
        worth[view.tracks] += (whose >= 0) * share[whose] * (mean[whose, view.tracks] + rules.habit * scores)
    return owner, worth


def _evidence(whose: Sequence[np.ndarray], views: Sequence[_View], count: int) -> np.ndarray:
    """How sure the detector is of each track or object, in the best tenth of the frames in which it finds it. One
    lucky frame is not enough."""
    every, scores = (
        np.concatenate([np.zeros(0, int), *whose]),
        [d.score for view in views for d in view.detections],
    )
    return np.array(
        [np.quantile(np.array(scores)[every == i], 0.9) if (every == i).any() else 0 for i in range(count)]
    )


def _owners(views: Sequence[_View], count: int, rules: Rules) -> list[np.ndarray]:
    """The object that each detection stands for, or -1: first by the places, then whoever is left over for the
    objects that were hardly found."""
    owner, worth = _paired(views, [view.misfit for view in views], count, rules)
    sure = _evidence([view.tracks for view in views], views, len(owner)) >= rules.sure
    looks = np.bincount(np.concatenate([np.zeros(0, int), *(view.rows for view in views)]), minlength=count)

    def often(owner: np.ndarray) -> np.ndarray:
        times = np.zeros(count)
        for view in views:
            whose = owner[view.tracks]
            times[np.intersect1d(whose[whose >= 0], view.rows)] += 1
        return times

    hardly, misfits = often(owner) < looks / 2, _astray(views, count, len(owner), rules)
    for view, misfit in zip(views, misfits, strict=True):
        misfit[~hardly[view.rows]] = np.inf
        misfit[:, (owner[view.tracks] >= 0) | ~sure[view.tracks]] = np.inf
    more, value = _paired(views, misfits, count, rules)
    enough = often(np.where(owner >= 0, owner, more)) >= looks / 2
    astray = (owner < 0) & (more >= 0) & enough[more]
    return _one_at_a_time(views, np.where(astray, more, owner), np.where(astray, value, worth))


def _astray(views: Sequence[_View], count: int, tracks: int, rules: Rules) -> list[np.ndarray]:
    """How badly each detection fits an object that may have been drawn a few steps from its place, but goes where
    the object goes all the same: always as far beside it, and on the same side."""
    way, weight = np.zeros((count, tracks, 3)), np.full((count, tracks, 1), 1e-9)
    for view in views:
        known = (np.isfinite(view.misfit) * view.shares[:, None])[..., None]
        way[np.ix_(view.rows, view.tracks)] += known * view.apart * (1, 1, 0)  # there is no being taller elsewhere
        weight[np.ix_(view.rows, view.tracks)] += known
    way /= weight
    out = []
    for view in views:
        steps = way[np.ix_(view.rows, view.tracks)]
        far = np.hypot(*(np.linalg.norm(part, axis=-1) for part in (steps / rules.astray, view.apart - steps)))
        out.append(np.where(np.isfinite(view.misfit), far, np.inf))
    return out


def _one_at_a_time(views: Sequence[_View], owner: np.ndarray, worth: np.ndarray) -> list[np.ndarray]:
    """The object that each detection stands for. Two figures seen at the same time are not the same one: of those
    the one stays for which more speaks. Tracks that only touch where one takes over from the other both stay."""
    there = np.zeros((len(views), len(owner)), bool)
    below = np.zeros(len(owner), bool)  # what is ridden is seen together with the rider
    for seen, view in zip(there, views, strict=True):
        seen[view.tracks] = True
        below[view.tracks] = [track.GROUPS.get(d.kind) == 1 for d in view.detections]
    owner, order = owner.copy(), np.argsort(-worth, kind="stable")
    for i in np.unique(owner[owner >= 0]):
        for part in (below, ~below):
            kept: list[int] = []
            for t in order[(owner[order] == i) & part[order]]:
                both = (there[:, [t]] & there[:, kept]).sum(0)
                if (4 * both >= np.minimum(there[:, t].sum(), there[:, kept].sum(0))).any():
                    owner[t] = -1
                else:
                    kept.append(t)
    out = []
    for view in views:
        whose = owner[view.tracks]
        for i in np.unique(whose[whose >= 0]):
            for part in (below, ~below):
                same = np.flatnonzero((whose == i) & part[view.tracks])
                whose[np.delete(same, worth[view.tracks[same]].argmax()) if len(same) else same] = -1
        out.append(whose)
    return out


def _joined(detections: Sequence[Detection]) -> Detection | None:
    """A rider and what they ride, as one."""
    if len(detections) < 2:
        return detections[0] if detections else None
    boxes, shown = np.stack([d.box for d in detections]), [d.shown for d in detections if d.shown is not None]
    best = max(detections, key=lambda d: d.score)
    box = np.r_[boxes[:, :2].min(0), boxes[:, 2:].max(0)]
    return Detection(best.kind, best.score, box, max(shown) if shown else None)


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
    names = sorted({o.id for known in things for o in known.values() if o.kind in MATCHES})
    keys = {name: i for i, name in enumerate(names)}
    views = _views(keys, things, sights, frames, seen, rules)
    owners = _owners(views, len(names), rules)
    evidence = _evidence(owners, views, len(names))
    found: list[dict[int, Detection]] = [{} for _ in names]  # what shows each object, by frame
    for frame, view, whose in zip(frames, views, owners, strict=True):
        for i in np.unique(whose[whose >= 0]):
            found[i][frame] = _joined([view.detections[j] for j in np.flatnonzero(whose == i)])
    # It is the same figure all along: what both models see in some of the frames is there in the others too.
    agreed = [np.mean([d.shown is None or d.shown >= rules.shown for d in one.values()] or 0) for one in found]
    certain = (evidence >= rules.sure) & (np.array(agreed) >= rules.agreed)
    for frame, known, sight_of, view, whose in zip(frames, things, sights, views, owners, strict=True):
        for key, sight in sight_of.items():
            if key not in keys or not in_question(sight, rules):
                continue
            thing, i, rival = known[key], keys[key], None
            if shows := found[i].get(frame):
                clear, shift = bool(certain[i]), _shift(scene, frame, thing, sight.outline, shows.box)
            else:
                misfit = view.misfit[view.rows == i][0]
                fits = (misfit < 1).any()
                # Whoever was there just before and is again just after was only hidden or overlooked.
                lost = all(any(0 < way * (f - frame) <= track.LOST for f in found[i]) for way in (-1, 1))
                full = (filled or {}).get(frame, {}).get(key, 0) >= rules.shown
                clear, shift = not (fits or lost or full), None
                if fits and (other := whose[misfit.argmin()]) >= 0:
                    rival = names[other]
            finding = findings.setdefault(key, Finding(key, thing.kind))
            finding.looks.append(Look(frame, sight.outline, sight.distance, shows, shift, clear, rival))
        outlines = [sight.outline for sight in sight_of.values()]
        strangers += [
            Stranger(frame, d)
            for d, one in zip(view.detections, whose, strict=True)
            if one < 0
            and d.score >= rules.stranger_score
            and d.box[3] - d.box[1] >= rules.height
            and _covered(d.box, outlines) < rules.stranger_cover
        ]
    enough = rules.frames / _step(frames)
    return Verdict([f for f in findings.values() if len(f.looks) >= enough], strangers)
