# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["numpy", "pillow"]
# ///
"""Makes the viewer's people, web/people.pack, out of avatars and animations of the Microsoft Rocketbox library.

The library is (c) 2020 Microsoft, under the MIT licence, whose words are in the file. Its people keep their
shape, clothes, hair and main bones; their fingers and faces do not move. The bicycle, and how they sit on it, are
made here.

    uv run rebuild/people.py FOLDER web/people.pack

What is needed of the library is fetched into FOLDER the first time.
"""

# ruff: noqa: RUF005 (what is added here are vectors)
import gzip
import io
import json
import struct
import sys
import urllib.request
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

LIBRARY = (
    "https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/0943055db6ec570bcef9f2c8b41c9e5467c808f9/"
)
# Who is in it, and the name of their pictures. The child comes last.
PEOPLE = {
    "Female_Adult_04": "f004", "Male_Adult_07": "m013", "Female_Adult_14": "f017", "Male_Adult_10": "m024",
    "Female_Adult_09": "f009", "Male_Adult_05": "m009", "Female_Adult_05": "f005", "Male_Adult_12": "m007",
    "Male_Child_01": "cm001",
}  # fmt: skip
CLIPS = {
    "walk": "Assets/Animations/all_animations_max_motextr_xy/{}_walk_neutral.max.fbx",
    "stand": "Assets/Animations/all_animations_max_motextr_static/{}_idle_neutral_02.max.fbx",
}
# The bones that move, each after the one it hangs on.
LIMBS = ["Clavicle", "UpperArm", "Forearm", "Hand", "Thigh", "Calf", "Foot", "Toe0"]
SIDES = [f"{s} {bone}" for s in "LR" for bone in LIMBS]
BONES = ["Pelvis", "Spine", "Spine1", "Spine2", "Neck", "Head", *SIDES]
ABOVE = {"Spine": "Pelvis", "Spine1": "Spine", "Spine2": "Spine1", "Neck": "Spine2", "Head": "Neck"} | {
    f"{s} {bone}": above if above in ("Spine2", "Pelvis") else f"{s} {above}"
    for s in "LR"
    for bone, above in {
        "Clavicle": "Spine2", "UpperArm": "Clavicle", "Forearm": "UpperArm", "Hand": "Forearm",
        "Thigh": "Pelvis", "Calf": "Thigh", "Foot": "Calf", "Toe0": "Foot",
    }.items()
}  # fmt: skip
PARENTS = [BONES.index(ABOVE[b]) if b in ABOVE else -1 for b in BONES]
SECOND = 46186158000  # of an FBX file's clock
# From the library's axes (to the left, up, ahead, in cm) to the viewer's (ahead, to the left, up, in metres).
AXES = np.array([[0, 0, 0.01, 0], [0.01, 0, 0, 0], [0, 0.01, 0, 0], [0, 0, 0, 1]])
TURN = AXES[:3, :3] * 100

ARRAYS = {b"f": "<f4", b"d": "<f8", b"l": "<i8", b"i": "<i4", b"b": "u1"}
PLAIN = {b"Y": "<h", b"C": "<?", b"I": "<i", b"F": "<f", b"D": "<d", b"L": "<q"}


def home(name: str) -> str:
    return f"Assets/Avatars/{'Children' if 'Child' in name else 'Adults'}/{name}"


def fetch(folder: Path, name: str) -> Path:
    path = folder / Path(name).name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(LIBRARY + name) as reply:
            path.write_bytes(reply.read())
    return path


class Node:
    """A node of a binary FBX file: its name, its values and the nodes in it."""

    def __init__(self, data: bytes, at: int, wide: bool):
        head = "<QQQ" if wide else "<III"
        self.end, count, size = struct.unpack_from(head, data, at)
        at += struct.calcsize(head)
        self.name = data[at + 1 : at + 1 + data[at]].decode()
        at += 1 + data[at]
        after, self.values, self.inner = at + size, [], []
        for _ in range(count if self.end else 0):
            kind = data[at : at + 1]
            at += 1
            if kind in PLAIN:
                self.values.append(struct.unpack_from(PLAIN[kind], data, at)[0])
                at += struct.calcsize(PLAIN[kind])
            elif kind in ARRAYS:
                number, packed, size = struct.unpack_from("<III", data, at)
                size = size if packed else number * np.dtype(ARRAYS[kind]).itemsize
                raw = data[at + 12 : at + 12 + size]
                self.values.append(np.frombuffer(zlib.decompress(raw) if packed else raw, ARRAYS[kind], number))
                at += 12 + size
            else:
                size = struct.unpack_from("<I", data, at)[0]
                raw = data[at + 4 : at + 4 + size]
                self.values.append(raw.decode("utf8", "replace") if kind == b"S" else raw)
                at += 4 + size
        at = after
        while at < self.end:
            node = Node(data, at, wide)
            if not node.end:
                break
            self.inner.append(node)
            at = node.end

    def __getitem__(self, name: str) -> "Node":
        return next(n for n in self.inner if n.name == name)

    def value(self, name: str):
        return next((n.values[0] for n in self.inner if n.name == name), None)

    @property
    def called(self) -> str:
        return self.values[1].split("\0")[0].removeprefix("Bip01 ").removeprefix("Bip02 ")


class File:
    """The objects of an FBX file by their numbers, and what is linked to what."""

    def __init__(self, path: Path):
        data = path.read_bytes()
        assert data[:18] == b"Kaydara FBX Binary", path
        wide, at, top = struct.unpack_from("<I", data, 23)[0] >= 7500, 27, []
        while (node := Node(data, at, wide)).end:
            top.append(node)
            at = node.end
        top = {n.name: n for n in top}
        self.objects = {n.values[0]: n for n in top["Objects"].inner}
        self.links = [n.values[1:] for n in top["Connections"].inner]

    def below(self, node: Node, kind: str) -> list[Node]:
        ends = (self.objects.get(a) for a, b, *_ in self.links if b == node.values[0])
        return [n for n in ends if n and n.name == kind]


def turned(x, y, z) -> np.ndarray:
    """Turns by so many degrees about x, then y, then z, as matrices for columns."""
    (cx, cy, cz), (sx, sy, sz) = np.cos(np.radians([x, y, z])), np.sin(np.radians([x, y, z]))
    rows = [
        [cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],
        [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
        [-sy, sx * cy, cx * cy],
    ]
    return np.moveaxis(np.array(rows), (0, 1), (-2, -1))


def clip(path: Path) -> dict[str, np.ndarray]:
    """Where every bone is in every frame, thirty a second, as frames x 4 x 4 matrices in the library's axes."""
    file = File(path)
    models = {i: n for i, n in file.objects.items() if n.name == "Model"}
    above = {a: b for a, b, *_ in file.links if a in models and b in models}
    moves = {(b, *what): a for a, b, *what in file.links if a in file.objects and b in models and what}
    times = [n.value("KeyTime") for n in file.objects.values() if n.name == "AnimationCurve"]
    first, last = min(t[0] for t in times), max(t[-1] for t in times)
    at = np.arange(first, last + 1, SECOND // 30)

    def own(i: int) -> np.ndarray:
        facts = {p.values[0]: p.values[4:] for p in models[i]["Properties70"].inner}
        got = {}
        for what, usual in (("Lcl Translation", 0), ("Lcl Rotation", 0), ("Lcl Scaling", 1)):
            got[what] = np.tile(np.array(facts.get(what, [usual] * 3)[:3], float), (len(at), 1))
            for a, b, *axis in file.links:
                if b == moves.get((i, what)) and a in file.objects:
                    curve = file.objects[a]
                    values = np.interp(at, curve.value("KeyTime").astype(float), curve.value("KeyValueFloat"))
                    got[what][:, "XYZ".index(axis[0][-1])] = values
        before, after = (turned(*facts.get(f"{p}Rotation", [0, 0, 0])[:3]) for p in ("Pre", "Post"))
        matrix = np.tile(np.eye(4), (len(at), 1, 1))
        matrix[:, :3, :3] = before @ turned(*got["Lcl Rotation"].T) @ after.T * got["Lcl Scaling"][:, None]
        matrix[:, :3, 3] = got["Lcl Translation"]
        return matrix

    done = {}

    def whole(i: int) -> np.ndarray:
        if i not in done:
            done[i] = whole(above[i]) @ own(i) if i in above else own(i)
        return done[i]

    return {n.called: whole(i) for i, n in models.items()}


class Body:
    """One person: every corner of every triangle, the bones, and how much each moves which corner."""

    def __init__(self, path: Path):
        file = File(path)
        shape = next(n for n in file.objects.values() if n.name == "Geometry")
        self.places = shape.value("Vertices").reshape(-1, 3)
        faces = shape.value("PolygonVertexIndex")
        assert (np.flatnonzero(faces < 0) % 3 == 2).all() and len(faces) % 3 == 0, "not all are triangles"
        self.corners = np.where(faces < 0, ~faces, faces)

        def layer(name: str, what: str, wide: int) -> np.ndarray:
            node = shape["LayerElement" + name]
            values, index = node.value(what).reshape(-1, wide), node.value(what + "Index")
            if node.value("MappingInformationType") == "ByPolygonVertex":
                return values if index is None else values[index]
            return values[self.corners if index is None else index[self.corners]]

        self.facing, self.spots = layer("Normal", "Normals", 3), layer("UV", "UV", 2)
        kinds = shape["LayerElementMaterial"].value("Materials")
        self.kinds = np.repeat(np.broadcast_to(kinds, len(faces) // 3), 3)
        mesh = next(n for n in file.objects.values() if n.name == "Model" and n.values[2] == "Mesh")
        facts = {p.values[0]: p.values[4:] for p in mesh["Properties70"].inner}
        assert not {"GeometricRotation", "GeometricScaling"} & facts.keys()
        self.places = self.places + np.array(facts.get("GeometricTranslation", [0, 0, 0])[:3])
        self.pictures = [n.called for n in file.below(mesh, "Material")]
        skin = next(n for n in file.below(shape, "Deformer") if n.values[2] == "Skin")
        self.rest, self.into, self.much = {}, {}, {}
        for part in file.below(skin, "Deformer"):
            bone = file.below(part, "Model")[0].called
            self.rest[bone] = part.value("TransformLink").reshape(4, 4).T
            self.into[bone] = part.value("Transform").reshape(4, 4).T
            self.much[bone] = np.zeros(len(self.places))
            if part.value("Indexes") is not None:
                self.much[bone][part.value("Indexes")] = part.value("Weights")


def relaxed(body: Body, pose: dict[str, np.ndarray]):
    """The corners in the viewer's axes with the hands as in `pose`, which way they face, and how much each main
    bone moves them."""
    whole = np.zeros((len(body.places), 4, 4))
    much = np.zeros((len(body.places), len(BONES)))
    for bone, share in body.much.items():
        holds = next((b for b in BONES if b == bone), None)
        if holds is None:
            holds = f"{bone[0]} Hand" if "Finger" in bone else "Head"
        move = body.rest[bone] @ body.into[bone]
        if "Finger" in bone:
            there, here = (np.linalg.inv(at[holds]) @ at[bone] for at in (pose, body.rest))
            there[:3, 3] *= np.linalg.norm(here[:3, 3]) / np.linalg.norm(there[:3, 3])  # a child's hand is smaller
            move = body.rest[holds] @ there @ body.into[bone]
        whole += share[:, None, None] * move
        much[:, BONES.index(holds)] += share
    total = much.sum(1, keepdims=True).clip(1e-9)  # nothing moves a corner that no triangle has
    whole, much = AXES @ (whole / total[..., None]), much / total
    places = np.einsum("nij,nj->ni", whole[:, :3, :3], body.places) + whole[:, :3, 3]
    facing = np.einsum("nij,nj->ni", whole[body.corners, :3, :3], body.facing)
    return places, facing / np.linalg.norm(facing, axis=1, keepdims=True), much


def quaternion(turn: np.ndarray) -> np.ndarray:
    """Quaternions x, y, z, w of ... x 3 x 3 turns."""
    m = turn
    w = np.sqrt(np.maximum(0, 1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2])) / 2
    x = np.sqrt(np.maximum(0, 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2])) / 2
    y = np.sqrt(np.maximum(0, 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2])) / 2
    z = np.sqrt(np.maximum(0, 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2])) / 2
    x, y, z = (np.copysign(v, m[..., i, j] - m[..., j, i]) for v, i, j in ((x, 2, 1), (y, 0, 2), (z, 1, 0)))
    out = np.stack([x, y, z, w], -1)
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.moveaxis(q, -1, 0)
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return np.moveaxis(np.array(rows), (0, 1), (-2, -1))


class Rig:
    """The bones of one person at rest, in the viewer's axes: where each hangs on the one above it."""

    def __init__(self, rest: dict[str, np.ndarray]):
        self.rest = np.stack([AXES @ rest[b] for b in BONES])
        self.rest[:, :3, :3] *= 100
        self.hang = np.zeros((len(BONES), 3))
        for i, above in enumerate(PARENTS):
            if above >= 0:
                self.hang[i] = (np.linalg.inv(self.rest[above]) @ self.rest[i])[:3, 3]

    def pose(self, place: np.ndarray, turns: np.ndarray) -> np.ndarray:
        """Where the bones are, as 4 x 4 each: the hips at `place`, every bone turned so against the one above."""
        out = np.tile(np.eye(4), (len(BONES), 1, 1))
        for i, above in enumerate(PARENTS):
            own = np.eye(4)
            own[:3, :3], own[:3, 3] = turns[i], place if above < 0 else self.hang[i]
            out[i] = own if above < 0 else out[above] @ own
        return out

    def move(self, places: np.ndarray, much: np.ndarray, pose: np.ndarray) -> np.ndarray:
        """The corners as this pose moves them."""
        each = pose @ np.linalg.inv(self.rest)
        at = np.einsum("bij,nj->nbi", each[:, :3], np.c_[places, np.ones(len(places))])
        return np.einsum("nb,nbi->ni", much, at)


def against(pose: np.ndarray) -> np.ndarray:
    """Every bone's turn against the one it hangs on: frames x bones x 3 x 3, from where the bones are."""
    turn = pose[..., :3, :3]
    every = [turn[:, i] if a < 0 else turn[:, a].swapaxes(1, 2) @ turn[:, i] for i, a in enumerate(PARENTS)]
    return np.stack(every, 1)


def bent(a: np.ndarray, b: np.ndarray, one: float, two: float, way: np.ndarray) -> np.ndarray:
    """The joint between two parts of a limb from `a` to `b` that bends towards `way`."""
    line = b - a
    far = min(np.linalg.norm(line), 0.999 * (one + two))
    line = line / np.linalg.norm(line)
    along = (one**2 - two**2 + far**2) / (2 * far)
    side = way - way @ line * line
    return a + along * line + np.sqrt(max(one**2 - along**2, 0)) * side / np.linalg.norm(side)


def frame(along: np.ndarray, hinge: np.ndarray) -> np.ndarray:
    """A turn whose first axis is `along` and whose third is as close to `hinge` as it can be."""
    x = along / np.linalg.norm(along)
    z = hinge - hinge @ x * x
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], 1)


# The bicycle: where things are, in metres ahead of the bottom bracket, to the left of it, and above the road.
WHEEL, BRACKET, AXLES, CRANK = 0.335, 0.285, (0.6, -0.435), 0.17
SADDLE, GRIPS = np.array([-0.19, 0, 0.93]), np.array([0.32, 0.25, 1.0])
RIDE = 24  # frames of one turn of the pedals


def limb(
    rig: Rig, pose: np.ndarray, bones: list[str], start: np.ndarray, target: np.ndarray, way: np.ndarray
) -> None:
    """Lays two bones from `start` to a target, where a third one hangs. Elbows and knees bend about their third
    axis."""
    i, j, k = (BONES.index(b) for b in bones)
    middle = bent(start, target, np.linalg.norm(rig.hang[j]), np.linalg.norm(rig.hang[k]), way)
    hinge = np.cross(middle - start, target - middle)
    for bone, a, b, after in ((i, start, middle, j), (j, middle, target, k)):
        straight = rig.rest[after, :3, 3] - rig.rest[bone, :3, 3]
        turn = frame(b - a, hinge) @ frame(straight, -rig.rest[j, :3, 2]).T
        pose[bone, :3, :3], pose[bone, :3, 3] = turn @ rig.rest[bone, :3, :3], a


def riding(rig: Rig, across: dict[str, np.ndarray], tall: float) -> tuple[np.ndarray, np.ndarray]:
    """Somebody of this height on the bicycle for one turn of the pedals: where the hips are, and the bones' turns.
    `across` is the way from the little finger to the first one of either hand at rest."""
    size, rest, names = tall / 1.75, rig.rest, {b: i for i, b in enumerate(BONES)}  # the bicycle grows with them
    pose, hips, turns = np.tile(np.eye(4), (len(BONES), 1, 1)), [], []

    def hung(bone: str) -> np.ndarray:
        return (pose[PARENTS[names[bone]]] @ [*rig.hang[names[bone]], 1])[:3]

    def lean(bone: str, degrees: float, where: np.ndarray | None = None) -> None:
        """A bone at its place on the one above it, as at rest but leaning ahead by so much."""
        i = names[bone]
        pose[i, :3, :3] = turned(0, degrees, 0) @ rest[i, :3, :3]
        pose[i, :3, 3] = hung(bone) if where is None else where

    for f in range(RIDE):
        lean("Pelvis", 16, SADDLE * size + [0.02, 0, 0.09])
        for bone, degrees in (("Spine", 22), ("Spine1", 31), ("Spine2", 38), ("Neck", 27), ("Head", 8)):
            lean(bone, degrees)
        for side, out in (("L", 1), ("R", -1)):
            thigh, calf, foot, toe, collar, upper, lower, hand = (
                f"{side} {b}" for b in ("Thigh", "Calf", "Foot", "Toe0", "Clavicle", "UpperArm", "Forearm", "Hand")
            )
            turn = -2 * np.pi * f / RIDE + (0 if out > 0 else np.pi)
            pedal = size * np.array([CRANK * np.cos(turn), 0.108 * out, BRACKET + CRANK * np.sin(turn)])
            level = turned(0, 12 + 10 * np.sin(turn + 0.6), 0) @ turned(
                0, 0, -7 * out
            )  # the heel is lower going down
            ball, heel = rest[names[toe], :3, 3], rest[names[foot], :3, 3]
            ankle = pedal + np.array([0, 0, 0.022 + ball[2]]) - level @ (ball - heel)
            limb(rig, pose, [thigh, calf, foot], hung(thigh), ankle, np.array([1, 0.05 * out, 0.4]))
            for bone in (foot, toe):
                pose[names[bone], :3, :3] = level @ rest[names[bone], :3, :3]
            pose[names[foot], :3, 3] = ankle
            pose[names[toe], :3, 3] = hung(toe)
            lean(collar, 34)
            wrist = GRIPS * size * [1, out, 1] + [-0.07, 0.01 * out, 0.05]
            limb(rig, pose, [upper, lower, hand], hung(upper), wrist, np.array([-0.3, 0.6 * out, -0.7]))
            own = rest[names[hand], :3, :3]
            grip = frame(np.array([1, 0, -0.45]), np.array([0, -out, 0])) @ frame(own[:, 0], across[side]).T
            pose[names[hand], :3, :3], pose[names[hand], :3, 3] = grip @ own, wrist
        hips.append(pose[0, :3, 3].copy())
        turns.append(against(pose[None])[0])
    return np.array(hips), np.array(turns)


def tube(line: np.ndarray, radius, sides: int = 10, closed: bool = False, thin: float = 1):
    """A tube along a line of points, open or closed, and flatter one way if `thin` is less than 1: its corners,
    which way they face, and its triangles."""
    line, count = np.asarray(line, float), len(line)
    ahead = np.roll(line, -1, 0) - np.roll(line, 1, 0) if closed else np.gradient(line, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    up = np.array([0, 1.0, 0]) if abs(ahead[:, 1]).max() < 0.9 else np.array([0, 0, 1.0])
    side = np.cross(ahead, up)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    other = np.cross(ahead, side)
    a = np.arange(sides) * 2 * np.pi / sides
    one, two = side[:, None] * np.cos(a)[None, :, None], other[:, None] * np.sin(a)[None, :, None]
    places = line[:, None] + (one * thin + two) * np.broadcast_to(radius, count)[:, None, None]
    facing = one + two * thin
    facing /= np.linalg.norm(facing, axis=-1, keepdims=True)
    i, j = np.meshgrid(np.arange(count if closed else count - 1), np.arange(sides), indexing="ij")
    k, n = (i + 1) % count, (j + 1) % sides
    faces = np.stack([[i, j], [k, j], [i, n], [i, n], [k, j], [k, n]], -1).reshape(2, -1)
    faces = (faces[0] * sides + faces[1]).reshape(-1, 3)
    places, facing = places.reshape(-1, 3), facing.reshape(-1, 3)
    if not closed:  # a flat end on each side
        for end, start, way in ((0, 0, -1), (count - 1, (count - 1) * sides, 1)):
            ring, first = places[start : start + sides], len(places)
            places = np.concatenate([places, ring, line[end : end + 1]])
            facing = np.concatenate([facing, np.tile(way * ahead[end], (sides + 1, 1))])
            s, middle = np.arange(sides), np.full(sides, sides)
            lid = first + np.stack([middle, (s + (way < 0)) % sides, (s + (way > 0)) % sides], 1)
            faces = np.concatenate([faces, lid])
    return places, facing, faces


# What the bicycle is made of, and its colours.
STUFF = {
    "tyre": (24, 24, 26), "rim": (150, 153, 158), "metal": (120, 124, 130),
    "black": (30, 30, 33), "paint": (44, 74, 82), "lamp": (190, 28, 24),
}  # fmt: skip
PARTS = ["frame", "front", "back", "crank", "left", "right"]


def bicycle() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Corners, which way they face, which part they belong to, what they are made of, and the triangles."""
    out = []

    def add(part: str, stuff: str, shape) -> None:
        out.append((*shape, PARTS.index(part), list(STUFF).index(stuff)))

    def circle(r: float, n: int) -> np.ndarray:
        a = np.arange(n) * 2 * np.pi / n
        return np.stack([r * np.cos(a), 0 * a, r * np.sin(a)], 1)

    for part, x in zip(("front", "back"), AXLES, strict=True):
        hub = np.array([x, 0, WHEEL])
        add(part, "tyre", tube(circle(WHEEL - 0.019, 56) + hub, 0.019, 10, True))
        add(part, "rim", tube(circle(WHEEL - 0.043, 48) + hub, 0.0095, 6, True))
        add(part, "metal", tube([hub - [0, 0.035, 0], hub + [0, 0.035, 0]], 0.021, 10))
        for i in range(28):
            a, b = 2 * np.pi * i / 28, 2 * np.pi * (i / 28 + (0.11 if i % 4 < 2 else -0.11))
            side = 0.03 if i % 2 else -0.03
            inner, outer = (
                0.02 * np.array([np.cos(b), 0, np.sin(b)]),
                (WHEEL - 0.045) * np.array([np.cos(a), 0, np.sin(a)]),
            )
            add(part, "rim", tube(np.stack([inner + [0, side, 0], outer]) + hub, 0.0014, 3))
    bracket, front, back = (
        np.array([0, 0, BRACKET]),
        np.array([AXLES[0], 0, WHEEL]),
        np.array([AXLES[1], 0, WHEEL]),
    )
    seat, low, high = np.array([-0.135, 0, 0.72]), np.array([0.415, 0, 0.62]), np.array([0.375, 0, 0.76])
    below = np.array([0, 0, 0.03])
    for a, b, r in (
        (bracket, seat, 165),
        (bracket, low, 185),
        (seat - below, high - below, 155),
        (low, high, 200),
    ):
        add("frame", "paint", tube([a, b], r * 1e-4, 12))
    crown = low + (low - high) * 0.12
    for s in (-1, 1):
        lift = np.array([0, 0.05 * s, 0])
        add("frame", "paint", tube([bracket + lift * 0.5, back + lift * 1.15], 0.009, 8))
        add("frame", "paint", tube([seat + lift * 0.35 - [0, 0, 0.02], back + lift * 1.15], 0.0075, 8))
        t = np.linspace(0, 1, 9)[:, None]
        bend = crown * 0.35 + front * 0.65 - [0.03, 0, 0]
        curve = (1 - t) ** 2 * crown + 2 * t * (1 - t) * bend + t**2 * front + lift
        add("frame", "paint", tube(curve, np.linspace(0.0125, 0.008, 9), 8))
    add("frame", "paint", tube([crown - [0, 0.058, 0], crown + [0, 0.058, 0]], 0.014, 10))
    saddle, stem = SADDLE - [0, 0, 0.03], np.array([0.352, 0, 0.965])
    add("frame", "metal", tube([seat, saddle - [0, 0, 0.015]], 0.0135, 10))
    add("frame", "metal", tube([high, stem], 0.0135, 10))
    x = np.array([-0.125, -0.115, -0.08, -0.03, 0.03, 0.09, 0.135, 0.145])
    rise = np.array([0.018, 0.02, 0.016, 0.008, 0.004, 0.005, 0.002, -0.004])
    wide = np.array([0.03, 0.066, 0.078, 0.062, 0.034, 0.021, 0.017, 0.008])
    add("frame", "black", tube(np.stack([x, 0 * x, rise], 1) + saddle, wide, 16, thin=0.36))
    t = np.linspace(-1, 1, 25)
    ahead = 0.045 * np.cos(np.pi * np.minimum(abs(t), 0.5)) - 0.05 * abs(t)
    bar = np.stack([stem[0] + ahead, 0.32 * t, stem[2] + 0.035 * np.minimum(abs(t) * 2, 1)], 1)
    add("frame", "metal", tube(bar, 0.0115, 10))
    for s in (slice(0, 6), slice(19, 25)):
        add("frame", "black", tube(bar[s], 0.0165, 10))
    ring = circle(0.088, 40) + bracket - [0, 0.05, 0]
    add("crank", "metal", tube(ring, 0.0045, 5, True))
    for i in range(5):
        a = 2 * np.pi * i / 5
        arm = [0.086 * np.cos(a), -0.05, 0.086 * np.sin(a)]
        add("crank", "metal", tube([bracket - [0, 0.05, 0], bracket + arm], 0.006, 5))
    add("crank", "metal", tube([bracket - [0, 0.062, 0], bracket + [0, 0.062, 0]], 0.017, 12))
    for part, s, way in (("left", 1, 1), ("right", -1, -1)):
        pedal = bracket + [CRANK * way, 0.066 * s, 0]
        add("crank", "metal", tube([bracket + [0, 0.066 * s, 0], pedal], [0.0125, 0.0095], 8))
        for x in (-0.028, 0, 0.028):
            add(part, "black", tube([pedal + [x, 0.014 * s, 0], pedal + [x, 0.098 * s, 0]], 0.0115, 6))
        for y in (0.018, 0.094):
            add(part, "black", tube([pedal + [-0.04, y * s, 0], pedal + [0.04, y * s, 0]], 0.008, 6))
    cog = back - [0, 0.05, 0]
    add("back", "metal", tube(circle(0.036, 24) + cog, 0.005, 5, True))
    for up in (1, -1):
        add("frame", "black", tube([cog + [0, 0, 0.037 * up], bracket + [0, -0.05, 0.089 * up]], 0.0042, 5))
    for hub, reach in ((front, (0.42, 2.45)), (back, (0.5, 2.9))):
        a = np.linspace(*reach, 26)
        guard = np.stack([(WHEEL + 0.026) * np.cos(a), 0 * a, (WHEEL + 0.026) * np.sin(a)], 1) + hub
        add("frame", "paint", tube(guard, 0.027, 8, thin=0.12))
        for s in (-0.024, 0.024):
            add("frame", "metal", tube([hub + [0, 1.6 * s, 0], guard[-3] + [0, s, 0]], 0.0022, 4))
    add("frame", "lamp", tube([seat + [-0.022, 0, 0.085], seat + [-0.05, 0, 0.087]], 0.021, 10))
    lamp = high + np.array([[0.012, 0, 0.055], [0.045, 0, 0.053], [0.075, 0, 0.051]])
    add("frame", "rim", tube(lamp, [0.014, 0.031, 0.034], 12))
    places, facing, faces, parts, stuff, first = [], [], [], [], [], 0
    for p, n, f, part, kind in out:
        for whole, more in ((places, p), (facing, n), (faces, f + first)):
            whole.append(more)
        parts.append(np.full(len(p), part))
        stuff.append(np.full(len(p), kind))
        first += len(p)
    return tuple(np.concatenate(v) for v in (places, facing, parts, stuff, faces))


CORNER = [
    ("place", "<i2", 3), ("none", "<i2"), ("facing", "i1", 4),
    ("spot", "<u2", 2), ("bones", "u1", 4), ("much", "u1", 4),
]  # fmt: skip


def packed(places, facing, spots, bones, much, corners) -> tuple[bytes, int, int]:
    """Corners and triangles as the viewer takes them; corners that are the same are written once."""
    rows = np.zeros(len(places), CORNER)
    rows["place"], rows["facing"][:, :3] = (places * 10000).round(), (facing * 127).round()
    rows["spot"], rows["bones"], rows["much"] = (spots.clip(0, 1) * 65535).round(), bones, much
    different, order = np.unique(rows, return_inverse=True)
    assert len(different) < 65536
    order = order.ravel()[corners].astype("<u2")
    return gzip.compress(different.tobytes() + order.tobytes(), 9, mtime=0), len(different), len(order)


def four(much: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The four bones that move a corner most, and their shares of 255."""
    which = np.argsort(-much, 1)[:, :4]
    share = np.take_along_axis(much, which, 1)
    share = share / share.sum(1, keepdims=True).clip(1e-9) * 255
    whole = share.round()
    whole[:, 0] += 255 - whole.sum(1)
    return np.where(whole > 0, which, 0), whole


def clothes(folder: Path, name: str, code: str, kinds: list[str]) -> tuple[Image.Image, dict[str, tuple]]:
    """The pictures of one person side by side, and where each is: left, top, width and height as shares."""
    wide, high = 1536, 1024
    sheet, spots = Image.new("RGBA", (wide, high)), {}
    for kind, box in (("body", (0, 0, 1024)), ("head", (1024, 0, 512)), ("opacity", (1024, 512, 512))):
        if not any(k.endswith(kind) for k in kinds):
            continue
        path = fetch(folder, f"{home(name)}/Textures/{code}_{kind}_color.tga")
        picture = Image.open(path).convert("RGBA" if kind == "opacity" else "RGB")
        if kind == "opacity":  # the colour of the hair goes on where there is none, so that its edges stay clean
            cover = np.asarray(picture).astype(float)
            colour, cover = cover[..., :3], cover[..., 3:] / 255
            mean = (colour * cover).sum((0, 1)) / cover.sum()
            colour = np.where(cover > 0.1, colour, mean)
            picture = Image.fromarray(np.concatenate([colour, cover * 255], 2).round().astype(np.uint8))
        picture = picture.resize((box[2], box[2]), Image.LANCZOS)
        sheet.paste(picture, box[:2])
        spots[kind] = (box[0] / wide, box[1] / high, box[2] / wide, box[2] / high)
    return sheet, spots


def soles(places: np.ndarray, much: np.ndarray) -> list[list[float]]:
    """The corners on which both shoes stand, from the heel to the tip, each after the bone that moves it most."""
    out = []
    for side in "LR":
        foot, toe = (BONES.index(f"{side} {b}") for b in ("Foot", "Toe0"))
        own = np.flatnonzero(much[:, [foot, toe]].sum(1) > 0.5)
        ahead, high = places[own, 0], places[own, 2]
        for i in sorted({own[np.argmin(high + ahead * tilt)] for tilt in (1.2, 0.5, 0, -0.3, -0.7)}):
            out.append([foot if much[i, foot] > much[i, toe] else toe, *places[i].round(4).tolist()])
    return out


class Pack:
    """What the viewer fetches: a few words about everything, and the numbers and pictures one after the other."""

    def __init__(self):
        self.about, self.parts, self.size = {}, [], 0

    def keep(self, data: bytes) -> list[int]:
        """Takes some bytes and tells where they are, from a multiple of four on."""
        at = self.size
        self.parts.append(data + bytes(-len(data) % 4))
        self.size += len(self.parts[-1])
        return [at, len(data)]

    def numbers(self, hips: np.ndarray, turns: np.ndarray) -> dict:
        """Takes a clip: for every frame how the bones are turned, and where the hips are."""
        q = quaternion(turns)
        for i in range(1, len(q)):  # the short way round from frame to frame
            q[i] *= np.where((q[i] * q[i - 1]).sum(-1, keepdims=True) < 0, -1, 1)
        rows = np.concatenate([(q * 32767).round().reshape(len(q), -1), (hips * 10000).round()], 1)
        return {"frames": len(q), "at": self.keep(rows.astype("<i2").tobytes())}

    def write(self, out: Path) -> None:
        head = json.dumps(self.about, separators=(",", ":")).encode()
        head += b" " * (-len(head) % 4)
        out.write_bytes(struct.pack("<4sI", b"WGPP", len(head)) + head + b"".join(self.parts))


def moves(pack: Pack, sex: str, clips: dict, body: Body, rig: Rig, places: np.ndarray, much: np.ndarray) -> None:
    """Takes the clips of the women or the men, as one of them makes them."""

    def feet(hips: np.ndarray, turns: np.ndarray) -> float:
        return min(rig.move(places, much, rig.pose(h, t))[:, 2].min() for h, t in zip(hips, turns, strict=True))

    for kind in CLIPS:
        pose = AXES @ np.stack([clips[sex, kind][b] for b in BONES], 1)
        pose[..., :3, :3] *= 100
        hips, stride = pose[:, 0, :3, 3].copy(), 0.0
        if kind == "walk":  # as if on a moving belt; the last frame is the first of the next stride
            stride = float(np.linalg.norm(hips[-1, :2] - hips[0, :2]))
            hips -= np.linspace(0, 1, len(hips))[:, None] * (hips[-1] - hips[0])
            hips, pose = hips[:-1], pose[:-1]
        else:  # who stands moves so little that every fifth frame will do
            hips, pose = hips[::5], pose[::5]
        turns = against(pose)
        hips[:, :2] -= hips[:, :2].mean(0)
        hips[:, 2] -= feet(hips, turns)
        pack.about["clips"][f"{sex} {kind}"] = pack.numbers(hips, turns) | {"stride": round(stride, 4)}
    tall = np.ptp(places[:, 2])
    hips, turns = riding(
        rig, {s: TURN @ (body.rest[f"{s} Finger1"] - body.rest[f"{s} Finger4"])[:3, 3] for s in "LR"}, tall
    )
    top = rig.move(places, much, rig.pose(hips[0], turns[0]))[:, 2].max()
    facts = {"top": round(float(top), 4), "size": round(tall / 1.75, 4)}
    pack.about["clips"][f"{sex} ride"] = pack.numbers(hips, turns) | facts


def main(folder: str, out: str) -> None:
    folder, pack = Path(folder), Pack()
    pack.about["licence"] = fetch(folder, "LICENSE.md").read_text().strip()
    pack.about |= {"bones": BONES, "parents": PARENTS, "people": [], "clips": {}}
    clips = {(sex, kind): clip(fetch(folder, name.format(sex))) for sex in "fm" for kind, name in CLIPS.items()}
    hips = {}  # how high they are at rest
    for name, code in PEOPLE.items():
        sex = name[0].lower()
        body = Body(fetch(folder, f"{home(name)}/Export/{name}.fbx"))
        rig, used = Rig(body.rest), np.unique(body.corners)
        places, facing, much = relaxed(body, {b: m[0] for b, m in clips[sex, "stand"].items()})
        if sex not in hips:
            moves(pack, sex, clips, body, rig, places[used], much[used])
        legs = rig.rest[0, 2, 3] / hips.setdefault(sex, rig.rest[0, 2, 3])
        sheet, boxes = clothes(folder, name, code, body.pictures)
        spots = np.zeros((len(body.corners), 2))
        for i, picture in enumerate(body.pictures):
            if (here := body.kinds == i).any():
                left, top, wide, high = boxes[picture.split("_")[-1]]
                own = body.spots[here]
                own = own - np.floor(own.reshape(-1, 3, 2).mean(1)).repeat(3, 0)
                spots[here] = np.c_[own[:, 0], 1 - own[:, 1]].clip(0.004, 0.996) * [wide, high] + [left, top]
        bones, shares = (v[body.corners] for v in four(much))
        mesh, corners, count = packed(places[body.corners], facing, spots, bones, shares, np.arange(len(spots)))
        look = io.BytesIO()
        sheet.save(look, "WEBP", quality=84, method=6, alpha_quality=90)
        pack.about["people"].append({
            "name": name, "sex": sex, "child": "Child" in name, "tall": round(float(np.ptp(places[used, 2])), 4),
            "legs": round(float(legs), 4), "corners": corners, "count": count,
            "mesh": pack.keep(mesh), "look": pack.keep(look.getvalue()),
            "hang": rig.hang.round(5).ravel().tolist(), "soles": soles(places[used], much[used]),
            "rest": np.linalg.inv(rig.rest)[:, :3].round(5).ravel().tolist(),
        })  # fmt: skip
        print(name, f"{np.ptp(places[used, 2]):.2f} m, {count // 3} triangles, {len(mesh) + look.tell() >> 10} kB")

    places, facing, parts, stuff, faces = bicycle()
    spots = np.stack([(stuff + 0.5) / len(STUFF), np.full(len(stuff), 0.5)], 1)
    bones = np.pad(parts[:, None], ((0, 0), (0, 3)))
    mesh, corners, count = packed(places, facing, spots, bones, np.array([255, 0, 0, 0]), faces.ravel())
    pack.about["bicycle"] = {
        "parts": PARTS, "colours": list(STUFF.values()),
        "corners": corners, "count": count, "mesh": pack.keep(mesh),
        "wheel": WHEEL, "axles": AXLES, "bracket": BRACKET, "crank": CRANK, "tall": 1.75,
    }  # fmt: skip
    pack.write(Path(out))
    print(f"a bicycle, {count // 3} triangles, and {Path(out).stat().st_size >> 10} kB in all")


if __name__ == "__main__":
    main(*sys.argv[1:])
