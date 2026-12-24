"""Was each object of the scene drawn, and in the right place?

An object is asked about only in frames where the scene says it can be seen well. In each of them the closest
detection of its kind counts as the object if their outlines agree. Its place is then compared in metres: the
bottom edge of the detection is followed along the camera's rays down to the height the object stands on.
"""

from __future__ import annotations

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
    agreement: float = 0.3  # shared area of the outlines over their joint area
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


@dataclass(slots=True)
class Finding:
    """One object over a whole video."""

    object: str
    kind: str
    looks: list[Look] = field(default_factory=list)

    @property
    def drawn(self) -> float:
        """The share of the looks in which it was found."""
        return sum(look.found is not None for look in self.looks) / len(self.looks)

    @property
    def distance(self) -> float:
        return float(np.median([look.distance for look in self.looks]))

    def shift(self, doubt: float = 1.0) -> Shift | None:
        """The middle one of the shifts that can be measured to within `doubt` metres."""
        sure = [s for look in self.looks if (s := look.shift) and s.doubt <= doubt]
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


def _agreement(a: np.ndarray, b: np.ndarray) -> float:
    across = min(a[2], b[2]) - max(a[0], b[0])
    down = min(a[3], b[3]) - max(a[1], b[1])
    if across <= 0 or down <= 0:
        return 0.0
    shared = across * down
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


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


def judge(scene: Scene, seen: Mapping[int, Sequence[Detection]], rules: Rules = Rules()) -> Verdict:
    """What became of each object, from the detections in some of the video's frames."""
    findings: dict[str, Finding] = {}
    strangers: list[Stranger] = []
    for frame, detections in sorted(seen.items()):
        things = {o.id: o for o in scene.objects(frame)}
        sights = {key: s for key, s in scene.look(frame).items() if s.outline is not None}
        pairs = [
            (sight.visible >= rules.glimpse, _agreement(sight.outline, d.box), key, i)
            for key, sight in sights.items()
            for i, d in enumerate(detections)
            if d.kind in MATCHES.get(things[key].kind, ())
        ]
        # The best agreement first; a detection stands for one object only. What is hidden comes last: the detector
        # cannot have seen it, and it would take the detection of the object before it.
        taken: dict[str, int] = {}
        for _, agreement, key, i in sorted(pairs, reverse=True):
            if agreement >= rules.agreement and key not in taken and i not in taken.values():
                taken[key] = i
        for key, sight in sights.items():
            thing = things[key]
            if thing.kind not in MATCHES or not in_question(sight, rules):
                continue
            found = detections[taken[key]] if key in taken else None
            shift = _shift(scene, frame, thing, sight.outline, found.box) if found else None
            finding = findings.setdefault(key, Finding(key, thing.kind))
            finding.looks.append(Look(frame, sight.outline, sight.distance, found, shift))
        outlines = [sight.outline for sight in sights.values()]
        strangers += [
            Stranger(frame, d)
            for i, d in enumerate(detections)
            if i not in taken.values()
            and d.score >= rules.stranger_score
            and d.box[3] - d.box[1] >= rules.height
            and _covered(d.box, outlines) < rules.stranger_cover
        ]
    return Verdict([f for f in findings.values() if len(f.looks) >= rules.frames], strangers)
