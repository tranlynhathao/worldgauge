# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["numpy==2.3.5", "pillow==12.2.0", "torch==2.9.1"]
# [tool.uv.sources]
# torch = { index = "cpu" }
# [[tool.uv.index]]
# name = "cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Lets Real-ESRGAN (Wang et al. 2021) draw finer detail into the key frames of `worldgauge prepare`.

The network enlarges a frame to twice its size. The viewer needs only what that adds: how much brighter or darker
every pixel is than in the frame enlarged evenly, around the middle grey. The file starts with the size of every
picture, in four bytes each. The pictures follow, so that the viewer can use the first before the last is there.
"""

import argparse
import io
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional


class Dense(nn.Module):
    """Five convolutions, each of which sees what all before it found."""

    def __init__(self, wide=64, more=32):
        super().__init__()
        for i in range(5):
            setattr(self, f"conv{i + 1}", nn.Conv2d(wide + i * more, more if i < 4 else wide, 3, 1, 1))

    def forward(self, x):
        seen = [x]
        for conv in (self.conv1, self.conv2, self.conv3, self.conv4):
            seen.append(functional.leaky_relu(conv(torch.cat(seen, 1)), 0.2))
        return x + 0.2 * self.conv5(torch.cat(seen, 1))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = Dense(), Dense(), Dense()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class Network(nn.Module):
    """The generator of Real-ESRGAN x2plus. The names are those of its published weights."""

    def __init__(self):
        super().__init__()
        self.conv_first = nn.Conv2d(12, 64, 3, 1, 1)
        self.body = nn.Sequential(*[Block() for _ in range(23)])
        for name in ("conv_body", "conv_up1", "conv_up2", "conv_hr"):
            setattr(self, name, nn.Conv2d(64, 64, 3, 1, 1))
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

    def forward(self, x):
        x = self.conv_first(functional.pixel_unshuffle(x, 2))
        x = x + self.conv_body(self.body(x))
        for conv in (self.conv_up1, self.conv_up2):
            x = functional.leaky_relu(conv(functional.interpolate(x, scale_factor=2)), 0.2)
        return self.conv_last(functional.leaky_relu(self.conv_hr(x), 0.2))


def finer(network, frame, kind):
    """What the network adds to the brightness of a frame, without what changes only slowly across the picture."""
    picture = torch.from_numpy(frame.copy()).permute(2, 0, 1)[None].float() / 255
    with torch.inference_mode():
        large = network(picture.to(**kind)).float().cpu().clamp(0, 1)
    even = functional.interpolate(picture, scale_factor=2, mode="bilinear")
    added = ((large - even) * torch.tensor([0.299, 0.587, 0.114])[:, None, None]).sum(1, keepdim=True)
    slow = functional.interpolate(functional.avg_pool2d(added, 16), scale_factor=16, mode="bilinear")
    return ((added - slow + 0.5) * 255).round().clamp(0, 255).byte()[0, 0].numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True, help="RealESRGAN_x2plus.pth of its release v0.2.1")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    network = Network()
    network.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True)["params_ema"])
    quick = torch.backends.mps.is_available()
    kind = {"device": "mps" if quick else "cpu", "dtype": torch.float16 if quick else torch.float32}
    network = network.eval().to(**kind)

    with np.load(args.inputs, allow_pickle=False) as given:
        film = given["film"]
    start, pictures = time.time(), []
    for frame in film:
        file = io.BytesIO()
        Image.fromarray(finer(network, frame, kind)).save(file, "webp", quality=80, method=6)
        pictures.append(file.getvalue())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sizes = np.array([len(picture) for picture in pictures], "<u4")
    args.out.write_bytes(sizes.tobytes() + b"".join(pictures))
    print(f"{len(film)} frames, {time.time() - start:.0f} s, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
