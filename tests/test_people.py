"""The viewer's people, moved by its own JavaScript: whether they stand, walk and ride a bicycle as people do."""

import gzip
import json
import shutil
import struct

import numpy as np
import pytest
from test_viewer import VIEW, said

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
PACK = VIEW.with_name("people.pack")
PUT = """
import { readFileSync } from 'node:fs';
const { People, open } = await import(process.argv[1]);
const file = readFileSync(new URL('people.pack', process.argv[1])), folk = Object.create(People.prototype);
const { about } = open(file.buffer.slice(file.byteOffset, file.byteOffset + file.length));
Object.assign(folk, { about, shapes: [...about.people, about.bicycle], list: [] });
for (const one of JSON.parse(readFileSync(0, 'utf8'))) folk.put({ at: [0, 0, 0], way: [1, 0], ...one });
const drawn = folk.list.map(p => p.parts.map(({ thing, moves }) => [thing.mesh, thing.corners, moves]));
console.log(JSON.stringify(drawn));
"""
CORNER = [("place", "<i2", 4), ("facing", "i1", 4), ("spot", "<u2", 2), ("bones", "u1", 4), ("much", "u1", 4)]


@pytest.fixture(scope="module")
def pack():
    data = PACK.read_bytes()
    size = struct.unpack_from("<I", data, 4)[0]
    return json.loads(data[8 : 8 + size]), data[8 + size :]


def put(pack, folk: list[dict]) -> list[list[np.ndarray]]:
    """Where the corners of these people are, and those of their bicycles."""
    out = []
    for parts in said(PUT, json.dumps(folk), VIEW.with_name("people.js")):
        out.append([])
        for (at, size), count, moves in parts:
            corners = np.frombuffer(gzip.decompress(pack[1][at : at + size]), CORNER, count)
            moves = np.array(moves).reshape(-1, 3, 4)[corners["bones"]] * corners["much"][..., None, None] / 255
            places = np.c_[corners["place"][:, :3] / 10000, np.ones(count)]
            out[-1].append(np.einsum("nkij,nj->ni", moves, places))
    return out


def test_everybody_stands_upright_on_the_ground(pack):
    people = pack[0]["people"]
    highs = [1.3 if one["child"] else 1.8 for one in people]
    folk = [{"who": i, "high": high, "step": 0, "stride": 0.6, "speed": 0} for i, high in enumerate(highs)]
    for one, high, (places,) in zip(people, highs, put(pack, folk), strict=True):
        assert abs(places[:, 2].min()) < 0.015, one["name"]
        assert abs(places[:, 2].max() - high) < 0.03, one["name"]
        shoes = places[places[:, 2] < 0.05 * high]
        assert shoes[:, 0].max() > 0.06 * high > -shoes[:, 0].min(), one["name"]  # the toes are ahead


def test_a_foot_on_the_ground_stays_where_it_is(pack):
    people, frames = pack[0]["people"], 24
    for i, one in enumerate(people):
        high = one["tall"]
        for share in (1, 0.8, 0.5):
            stride = share * pack[0]["clips"][f"{one['sex']} walk"]["stride"]
            steps = [k / frames for k in range(frames)]
            folk = [{"who": i, "high": high, "step": k, "stride": stride, "speed": 1.3} for k in steps]
            walk = np.array([places for (places,) in put(pack, folk)])
            walk[..., 0] += np.array(steps)[:, None] * stride  # as the body goes on
            assert walk[..., 2].min() > -0.02 and walk[..., 2].min(1).max() < 0.005, one["name"]
            low = (walk[1:, :, 2] < 0.02) & (walk[:-1, :, 2] < 0.02)
            slid = np.linalg.norm(np.diff(walk[..., :2], axis=0), axis=-1)[low]
            assert np.median(slid) < 0.25 * stride / frames, (one["name"], share)


def test_riders_hold_the_bar_and_push_the_pedals(pack):
    grown = [i for i, one in enumerate(pack[0]["people"]) if not one["child"]]
    folk = [{"who": i, "high": 1.75, "far": far, "speed": 4, "rides": True} for i in grown for far in range(5)]
    for places, bicycle in put(pack, folk):
        assert abs(bicycle[:, 2].min()) < 0.01 and places[:, 2].min() > 0.05
        assert abs(places[:, 2].max() - 1.75) < 0.05
        for side in (-1, 1):
            hand = places[(places[:, 1] * side > 0.15) & (places[:, 0] > 0.2) & (places[:, 2] > 0.7)]
            shoe = places[(places[:, 1] * side > 0) & (places[:, 2] < 0.6)]
            shoe = shoe[shoe[:, 2] < shoe[:, 2].min() + 0.03]
            for part in (hand, shoe):
                assert np.linalg.norm(part[:, None] - bicycle[None, ::3], axis=-1).min() < 0.03
