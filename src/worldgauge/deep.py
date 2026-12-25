"""What two networks find in every frame of a video, for `lift`: how far away everything is, and what it is.

Depth Anything 3 (Lin et al. 2025, arXiv 2511.10647) looks at many pictures at once and can be told where their
cameras stood. It expects cameras without a bend, so each frame becomes two pictures, one to each side. EoMT
(Kerssies et al. 2025, arXiv 2503.19108) names the parts of a frame with the words of ADE20K and tells one thing
from the next. Both run on a processor.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from worldgauge.lift import windows
from worldgauge.scene import FRAMES, HEIGHT, WIDTH, Scene

ASIDE, UP, HALF = np.radians(28.5), np.radians(4), np.radians(33)  # where the two look, and how far around it
WIDE, HIGH = 504, 518  # pixels of their pictures
FOCAL = WIDE / 2 / np.tan(HALF)
SIZE = HEIGHT * 3 // 4, WIDTH * 3 // 4  # of the answer, which has the bend of the frame
ALWAYS = range(0, FRAMES, 24)  # frames shown with every window, which hold the windows together
FINEST, LEAST = 0.002, np.log(0.5)  # the steps in which the logarithm of a distance is kept, and what the first is

MODEL, REVISION = "tue-mps/ade20k_panoptic_eomt_large_1280", "6ffa3eea77f099f26d0541a86c7920d24cc743e6"
WORDS = (  # which of Cityscapes' classes the first word stands for that is in a name of ADE20K
    ("skyscraper", 2), ("sky", 10), ("signboard", 7), ("traffic light", 6), ("streetlight", 5), ("pole", 5),
    ("sidewalk", 1), ("path", 1), ("road", 0), ("runway", 0), ("floor", 0), ("minibike", 17), ("bicycle", 18),
    ("person", 11), ("bus", 15), ("truck", 14), ("van", 13), ("car", 13), ("tree", 8), ("palm", 8), ("plant", 8),
    ("flower", 8), ("mountain", 8), ("hill", 8), ("grass", 9), ("field", 9), ("earth", 9), ("dirt", 9),
    ("sand", 9), ("land", 9), ("rock", 9), ("fence", 4), ("railing", 4), ("bannister", 4), ("wall", 3),
    ("building", 2), ("house", 2), ("tower", 2), ("window", 2), ("door", 2), ("bridge", 2), ("booth", 2),
    ("awning", 2), ("seat", 30),
    ("water", 20), ("sea", 20), ("river", 20), ("lake", 20), ("boat", 21), ("ship", 21),  # which it does not have
)  # fmt: skip
OTHER, SINGLE = 30, (5, 6, 7, 11, 13, 14, 15, 17, 18, 21)  # what has no such word, and what comes one by one


class Pair:
    """Two cameras without a bend in the place of one with it."""

    def __init__(self, scene: Scene) -> None:
        y, x = np.mgrid[:HIGH, :WIDE] + 0.5
        rays = np.stack([(x - WIDE / 2) / FOCAL, (y - HIGH / 2) / FOCAL, np.ones_like(x)], -1).reshape(-1, 3)
        c, s = np.cos(UP), np.sin(UP)
        raised = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        self.turns = []
        for a in (-ASIDE, ASIDE):
            self.turns.append(
                np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ raised
            )
        self.places = [scene.camera.project(rays @ t.T).reshape(HIGH, WIDE, 2) for t in self.turns]
        y, x = (np.mgrid[: SIZE[0], : SIZE[1]] + 0.5) * HEIGHT / SIZE[0]
        rays, self.back = scene.camera.rays(np.stack([x, y], -1).reshape(-1, 2)), []
        for turn in self.turns:
            along = rays @ turn
            ahead = np.where(along[:, 2] > 0.2, along[:, 2], np.nan)
            x, y = along[:, 0] / ahead * FOCAL + WIDE / 2, along[:, 1] / ahead * FOCAL + HIGH / 2
            rim = np.minimum.reduce([x, WIDE - x, y, HIGH - y])
            some = np.flatnonzero(rim > 0.5)
            self.back.append((some, x[some], y[some], rim[some].clip(1, 60) / 60, ahead[some]))

    def taken(self, picture: np.ndarray) -> np.ndarray:
        """What they see of a frame, from 0 to 1: 2 x high x wide x 3."""
        from scipy import ndimage

        out = np.empty((2, HIGH, WIDE, 3), np.float32)
        for k, place in enumerate(self.places):
            for c in range(3):
                at = [place[..., 1] - 0.5, place[..., 0] - 0.5]
                out[k, ..., c] = ndimage.map_coordinates(
                    picture[..., c] / np.float32(255), at, order=1, mode="nearest"
                )
        return out

    def joined(self, depth: np.ndarray) -> np.ndarray:
        """From how far ahead of each of them everything is to the logarithm of its distance in the frame, or not a
        number where none of them looks."""
        from scipy import ndimage

        total, much = np.zeros((2, SIZE[0] * SIZE[1]), np.float32)
        for far, (some, x, y, weight, ahead) in zip(depth, self.back, strict=True):
            far = np.log(far.clip(0.1, 2000))
            found = ndimage.map_coordinates(far, [y - 0.5, x - 0.5], order=1, mode="nearest") - np.log(ahead)
            total[some] += weight * found
            much[some] += weight
        return np.where(much > 0, total / np.where(much > 0, much, 1), np.nan).reshape(SIZE)


class Distances:
    """Depth Anything 3. Tells how many metres ahead of its camera everything is, for pictures from 0 to 1."""

    def __init__(self, code: Path, weights: Path) -> None:
        sys.path.insert(0, str(code / "src"))
        from depth_anything_3.cfg import create_object
        from omegaconf import OmegaConf
        from safetensors.torch import load_file

        about = json.loads((weights / "config.json").read_text())["config"]
        self.net = create_object(OmegaConf.create(about)).eval()
        given = {name.removeprefix("model."): v for name, v in load_file(weights / "model.safetensors").items()}
        left = self.net.load_state_dict(given, strict=False)
        if left.unexpected_keys or any("_aux." not in name for name in left.missing_keys):
            raise ValueError(f"these are the weights of another network: {left}")

    def __call__(self, pictures: np.ndarray, poses: np.ndarray) -> np.ndarray:
        import torch

        to = np.linalg.inv(poses)
        to = to @ np.linalg.inv(to[0])  # from where the first camera stood, in a measure that is about one
        to[:, :3, 3] /= max(np.median(np.linalg.norm(np.linalg.inv(to)[:, :3, 3], axis=1)), 0.1)
        lens = np.tile([[FOCAL, 0, WIDE / 2], [0, FOCAL, HIGH / 2], [0, 0, 1]], (len(pictures), 1, 1))
        middle, spread = (np.float32(v)[:, None, None] for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        light = (pictures.transpose(0, 3, 1, 2) - middle) / spread
        with torch.inference_mode():
            out = self.net(*(torch.from_numpy(v[None]).float() for v in (light, to, lens)))
        found = np.tile(np.eye(4), (len(pictures), 1, 1))
        found[:, :3] = out["extrinsics"][0].float().numpy()[:, :3]
        spans = [
            np.linalg.norm(v - v.mean(0), axis=1).sum() for v in (poses[:, :3, 3], np.linalg.inv(found)[:, :3, 3])
        ]
        return out["depth"][0].float().numpy() * (spans[0] / spans[1])


def away(
    scene: Scene,
    frames: Mapping[int, np.ndarray],
    measure: Callable[[np.ndarray, np.ndarray], np.ndarray],
    part: int = 1,
    parts: int = 1,
) -> dict[str, np.ndarray]:
    """How far away everything in a part of the frames is, as `lift.Given` reads it."""
    pair, every = Pair(scene), windows()
    numbers, codes = [], []
    for window in every[len(every) * (part - 1) // parts : len(every) * part // parts]:
        these = sorted({*window.tolist(), *ALWAYS})
        pictures = np.concatenate([pair.taken(frames[f]) for f in these])
        poses = np.repeat([scene.camera_pose(f) for f in these], 2, 0)
        poses[:, :3, :3] = poses[:, :3, :3] @ np.tile(pair.turns, (len(these), 1, 1))
        depth = measure(pictures, poses).reshape(len(these), 2, HIGH, WIDE)
        for frame in window:
            far = (pair.joined(depth[these.index(frame)]) - LEAST) / FINEST
            codes.append(np.nan_to_num(far.round().clip(1, 65535)).astype(np.uint16))
            numbers.append(int(frame))
        print(f"frames {window[0]} to {window[-1]}", file=sys.stderr, flush=True)
    return {"frames": np.array(numbers), "away": np.stack(codes)}


class Names:
    """EoMT. Gives how sure it is of every word for each of its proposals, and which pixels they cover."""

    def __init__(self) -> None:
        import torch
        from transformers import EomtForUniversalSegmentation

        self.net = EomtForUniversalSegmentation.from_pretrained(MODEL, revision=REVISION).eval()
        words = self.net.config.id2label
        self.kinds = np.array([kind(words[i]) for i in sorted(words)], np.uint8)
        # It is shown the frame alone, and not the empty rows below that would make it a square.
        rows, columns = HEIGHT // 16, WIDTH // 16
        self.net.grid_size, self.net.embeddings.position_ids = (rows, columns), torch.arange(rows * columns)[None]

    def __call__(self, picture: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch

        middle, spread = (np.float32(v)[:, None, None] for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        light = (picture.transpose(2, 0, 1) / np.float32(255) - middle) / spread
        with torch.inference_mode():
            out = self.net(pixel_values=torch.from_numpy(light[None]))
            masks = torch.nn.functional.interpolate(
                out.masks_queries_logits, (HEIGHT // 2, WIDTH // 2), mode="bilinear"
            )
            return out.class_queries_logits[0].softmax(-1)[:, :-1].numpy(), masks[0].sigmoid().numpy()


def kind(word: str) -> int:
    return next((number for part, number in WORDS if part in word), OTHER)


def named(sure: np.ndarray, masks: np.ndarray, kinds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What every pixel is, and to which thing it belongs, from 1 on: from proposals, how `sure` each of them is of
    every word, and what the words stand for."""
    flat = masks.reshape(len(masks), -1)
    names = kinds[(sure.T @ flat).argmax(0)]
    best, what = sure.max(1), kinds[sure.argmax(1)]
    things, owners = np.flatnonzero((best > 0.3) & np.isin(what, SINGLE)), np.zeros(flat.shape[1], np.uint8)
    if len(things):
        whose, count = (flat[things] * best[things, None]).argmax(0), 0
        for n, thing in enumerate(things):
            mine = (whose == n) & (flat[thing] > 0.5)
            if mine.sum() >= 12 and count < 254:
                owners[mine] = count = count + 1
    return names.reshape(masks.shape[1:]), owners.reshape(masks.shape[1:])
