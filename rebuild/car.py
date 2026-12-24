# /// script
# requires-python = ">=3.12"
# dependencies = ["fast-simplification==0.1.12", "numpy", "scipy"]
# ///
"""Makes the viewer's car, web/car.gz, out of the Car Concept model of the glTF Sample Assets.

The model is by Eric Chadwick, (c) 2024 Darmstadt Graphics Group GmbH, CC BY 4.0. Its textures, which carry logos,
its interior and most of its triangles are left out.

    uv run rebuild/car.py CarConcept.glb web/car.gz
"""

import gzip
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path

import fast_simplification
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# The viewer's materials by the names of the model's, and how many triangles each part of them keeps at most.
KINDS = {
    "Paint 1 Carmine": (0, 4000), "Paint 2 Carmine": (1, 1200), "Glass": (2, 900),
    "Rim1": (3, 2600), "Rim2": (3, 700),
    "Disc": (3, 200), "Mirror": (2, 40), "Tireside": (4, 900), "Tiretread": (4, 500), "Mechanical": (5, 200),
    None: (5, 140), "Brakelight": (6, 224), "Headlight": (7, 200), "Signallight": (8, 100),
}  # fmt: skip
HIDDEN = ("Interior", "Engine", "Axles", "License", "Wipers")


def read(path: Path) -> list[tuple[str, str | None, np.ndarray, np.ndarray, np.ndarray]]:
    """Every part: its name, its material, its corners and which way they face, and its triangles."""
    data = path.read_bytes()
    size = struct.unpack("<I", data[12:16])[0]
    model, blob = json.loads(data[20 : 20 + size]), data[28 + size :]

    def values(i: int) -> np.ndarray:
        a = model["accessors"][i]
        kind = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
        wide = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        view = model["bufferViews"][a["bufferView"]]
        start, step = view.get("byteOffset", 0) + a.get("byteOffset", 0), view.get("byteStride", 0)
        row = np.dtype(kind).itemsize * wide
        raw = np.frombuffer(blob, np.uint8, (a["count"] - 1) * (step or row) + row, start)
        rows = np.lib.stride_tricks.as_strided(raw, (a["count"], row), (step or row, 1))
        return np.ascontiguousarray(rows).view(kind).reshape(a["count"], wide)

    parts = []

    def walk(i: int, above: np.ndarray) -> None:
        node = model["nodes"][i]
        if "matrix" in node:
            own = np.array(node["matrix"], float).reshape(4, 4).T
        else:
            x, y, z, w = node.get("rotation", (0, 0, 0, 1))
            own = np.eye(4)
            own[:3, :3] = [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
            own[:3, :3] *= node.get("scale", (1, 1, 1))
            own[:3, 3] = node.get("translation", (0, 0, 0))
        own = above @ own
        for part in model["meshes"][node["mesh"]]["primitives"] if "mesh" in node else ():
            name = node.get("name") or model["meshes"][node["mesh"]].get("name") or "?"
            facing = values(part["attributes"]["NORMAL"]) @ np.linalg.inv(own[:3, :3])
            place = values(part["attributes"]["POSITION"]) @ own[:3, :3].T + own[:3, 3]
            kind = model["materials"][part["material"]].get("name")
            parts.append((name, kind, place, facing, values(part["indices"]).reshape(-1, 3).astype(np.int64)))
        for child in node.get("children", ()):
            walk(child, own)

    for root in model["scenes"][model.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))
    return parts


def fewer(place: np.ndarray, facing: np.ndarray, faces: np.ndarray, most: int):
    """The same surface with at most so many triangles. Corners keep the direction the model faces there."""
    facing = facing / np.linalg.norm(facing, axis=1, keepdims=True)
    _, first, same = np.unique(np.round(place, 5), axis=0, return_index=True, return_inverse=True)
    solid = same.ravel()[faces]
    solid = solid[(solid[:, 0] != solid[:, 1]) & (solid[:, 1] != solid[:, 2]) & (solid[:, 0] != solid[:, 2])]
    corners = place[first]
    if len(solid) > most:
        corners, solid = fast_simplification.simplify(
            corners.astype(np.float32), solid.astype(np.int32), 1 - most / len(solid)
        )
    flat = np.cross(corners[solid[:, 1]] - corners[solid[:, 0]], corners[solid[:, 2]] - corners[solid[:, 0]])
    flat /= np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12
    # The mean of the directions the model has close to a corner, without those of another side of an edge.
    away, near = cKDTree(place).query(corners, k=min(16, len(place)))
    options = facing[near[solid]]  # triangles x 3 x 16 x 3
    same = np.einsum("tcoi,ti->tco", options, flat)
    share = np.where(same > np.minimum(0.75, same.max(-1, keepdims=True) - 1e-6), 1 / (away[solid] + 0.003), 0)
    return corners[solid].reshape(-1, 3), (options * share[..., None]).sum(2).reshape(-1, 3)


def lit(place: np.ndarray, facing: np.ndarray) -> np.ndarray:
    """The share of the light from above that reaches every corner past the rest of the car, 1 where nothing is in
    the way. From each of many directions, whatever lies deeper than the first surface is in the shade."""
    corners = place.reshape(-1, 3, 3)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    random = np.random.default_rng(1)
    which = random.choice(len(corners), 1_500_000, p=area / area.sum())
    share = random.dirichlet((1, 1, 1), len(which))
    surface = np.einsum("nc,ncx->nx", share, corners[which])
    directions = random.normal(size=(256, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    directions[:, 2] = np.abs(directions[:, 2])
    start = place + 0.02 * facing
    got, most = np.zeros(len(place)), np.full(len(place), 1e-9)
    for to in directions:
        side = np.cross(to, [1, 0, 0] if abs(to[0]) < 0.9 else [0, 1, 0])
        side /= np.linalg.norm(side)
        axes = np.stack([side, np.cross(to, side)])
        (x, y), (u, v) = (((axes @ p.T + 4) / 0.012).astype(int) for p in (surface, start))
        first = np.full((680, 680), -np.inf)
        np.maximum.at(first, (x, y), surface @ to)
        cosine = (facing @ to).clip(0)
        most += cosine
        got += cosine * (start @ to > first[u, v] - 0.012)
    return np.where(most > 0.05 * len(directions), got / most, 0.25)


def straighten(place: np.ndarray, facing: np.ndarray, kinds: np.ndarray) -> None:
    """The model stands with its front wheels turned. Here every wheel gets an axle straight across the car."""
    for ahead in (1, -1):
        for left in (1, -1):
            beside = (kinds == 4) & (place[:, 0] * ahead > 0.6) & (place[:, 1] * left > 0.5)
            tyre = place[beside]
            hub = (tyre.min(0) + tyre.max(0)) / 2
            axle = np.linalg.eigh(np.cov((tyre - hub).T))[1][:, 0]  # a tyre is thinnest along its axle
            axle *= np.sign(axle[1])
            turn = Rotation.align_vectors([[0, 1, 0]], [axle])[0]
            far = np.linalg.norm(place - hub, axis=1)
            wheel = beside | (np.isin(kinds, (3, 5)) & (far < np.linalg.norm(tyre - hub, axis=1).max()))
            place[wheel] = turn.apply(place[wheel] - hub) + hub
            facing[wheel] = turn.apply(facing[wheel])
            print("wheel", hub.round(3), "turned back by", round(np.degrees(turn.magnitude()), 1), "degrees")


def main(source: str, out: str) -> None:
    by_kind = defaultdict(list)
    for name, material, place, facing, faces in read(Path(source)):
        if material in KINDS and not name.startswith(HIDDEN) and not any(h in name for h in HIDDEN):
            kind, most = KINDS[material]
            by_kind[kind].append(fewer(place, facing, faces, most))
    place = np.concatenate([p for parts in by_kind.values() for p, _ in parts])
    facing = np.concatenate([n for parts in by_kind.values() for _, n in parts])
    kinds = np.concatenate([np.full(len(p), k, np.uint8) for k, parts in by_kind.items() for p, _ in parts])
    place, facing = place[:, [2, 0, 1]], facing[:, [2, 0, 1]]  # ahead, to the left, up
    low, high = place.min(0), place.max(0)
    print("size", (high - low).round(2), "triangles", len(place) // 3)
    middle = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    place = place - middle
    straighten(place, facing, kinds)
    corners = np.zeros(len(place), [("place", "<i2", 3), ("facing", "<i2", 3), ("kind", "<u2")])
    corners["place"] = (place * 10000).round()  # tenths of a millimetre
    corners["facing"] = (facing / np.linalg.norm(facing, axis=1, keepdims=True) * 32767).round()
    facing /= np.linalg.norm(facing, axis=1, keepdims=True)
    corners["kind"] = kinds + 256 * (lit(place, facing) * 255).round().astype(int)  # two bytes
    different, order = np.unique(corners, return_inverse=True)
    data = struct.pack("<2I", len(different), len(order)) + different.tobytes()
    data += order.astype(np.uint16 if len(different) < 65536 else np.uint32).tobytes()
    Path(out).write_bytes(gzip.compress(data, 9, mtime=0))
    print(len(different), "corners,", Path(out).stat().st_size, "bytes")


if __name__ == "__main__":
    main(*sys.argv[1:])
