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
"""Lets Real-ESRGAN (Wang et al. 2021) draw every frame of `worldgauge frames` at twice its size.

    uv run rebuild/enlarge.py --finer RealESRGAN_x2plus.pth --frames FRAMES --part 1/4 --out OUT

A frame takes about a minute, so machines can share them.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sharpen import Network


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--finer", required=True, help="RealESRGAN_x2plus.pth")
    parser.add_argument("--frames", type=Path, required=True, help="a folder of pictures")
    parser.add_argument("--part", default="1/1", help="which share of them, such as 1/4 for the first quarter")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    part, parts = map(int, args.part.split("/"))
    paths = sorted(args.frames.glob("[0-9]*.[jp][pn]g"))
    args.out.mkdir(parents=True, exist_ok=True)

    finer = Network().eval()
    finer.load_state_dict(torch.load(args.finer, map_location="cpu", weights_only=True)["params_ema"])
    for path in paths[len(paths) * (part - 1) // parts : len(paths) * part // parts]:
        start = time.time()
        frame = torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1)[None]
        with torch.inference_mode():
            picture = finer(frame / 255)[0].clamp(0, 1)
        pixels = (picture * 255).round().byte().permute(1, 2, 0).numpy()
        Image.fromarray(pixels).save(args.out / f"{path.stem}.jpg", quality=96, subsampling=0)
        print(path.stem, f"{time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
