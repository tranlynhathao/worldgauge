# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy==2.3.5", "pillow==12.2.0", "torch==2.8.0"]
# [tool.uv.sources]
# torch = { index = "cpu" }
# [[tool.uv.index]]
# name = "cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Repairs what the camera behind the car sees of a street, with NVIDIA's Harmonizer (arXiv 2602.24096) on a CPU.

The street was filmed by one camera at the front of the car. From behind, much is seen that this camera never
saw well, and the 3D street is torn or smeared there. Harmonizer was trained to turn such pictures into the ones a
camera would have taken. What it draws there is a guess. Real-ESRGAN then doubles the size.

NVIDIA publishes the network for its own GPUs, in half precision. Its code is changed here to run on any CPU.
"""

import argparse
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sharpen import Network
from torch.nn import functional


def rewrite(code: str) -> str:
    """Conversions to bfloat16 (15) become conversions to float32 (6), and the GPU becomes the CPU."""
    parts, last = [], 0
    for found in re.finditer(r"(?<![\w.])15(?![\w.])", code):
        depth, argument, i = 0, 0, found.start() - 1
        while i >= 0 and not (depth == 0 and code[i] in "(["):
            depth += (code[i] in ")]") - (code[i] in "([")
            argument += depth == 0 and code[i] == ","
            i -= 1
        if argument and code.endswith("torch.to", 0, i):
            parts.append(code[last : found.start()] + "6")
            last = found.end()
    return re.sub(r'torch\.device\("cuda[:\d]*"\)', 'torch.device("cpu")', "".join(parts) + code[last:])


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, _: int, centred: bool) -> torch.Tensor:
    """What NVIDIA's Transformer Engine computes on a GPU for the operator of the same name."""
    weight = weight.to(x.dtype)
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (weight + 1 if centred else weight)


ENGINE = torch.library.Library("tex_ts", "DEF")
ENGINE.define("rmsnorm_fwd_inf_ts(Tensor x, Tensor weight, float eps, int sln, bool centred) -> Tensor")
ENGINE.impl("rmsnorm_fwd_inf_ts", rms_norm, "CompositeImplicitAutograd")


def load(path: str) -> torch.jit.ScriptModule:
    """The published network, changed to run in full precision on a CPU."""
    with zipfile.ZipFile(path) as source, zipfile.ZipFile("cpu.pt", "w", zipfile.ZIP_STORED) as out:
        for item in source.infolist():
            if item.filename.endswith(".debug_pkl"):
                continue
            data = source.read(item)
            if item.filename.endswith(".py"):
                data = rewrite(data.decode()).encode()
            out.writestr(item.filename, data)
    network = torch.jit.load("cpu.pt", map_location="cpu").eval()
    for node in network.graph.findAllNodes("prim::Constant"):
        if "value" in node.attributeNames() and node.kindOf("value") == "t":
            value = node.t("value")
            if value.dtype == torch.bfloat16:
                node.t_("value", value.float())
    return network


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", help="harmonizer_nontemporal.pt; without it the views are only enlarged")
    parser.add_argument("--finer", help="RealESRGAN_x2plus.pth; without it they stay as large as they are")
    parser.add_argument(
        "--views", type=Path, required=True, help="a folder of pictures; Harmonizer wants 1024 by 576"
    )
    parser.add_argument("--part", default="0/1", help="which share of them, such as 0/4 for the first quarter")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    part, parts = map(int, args.part.split("/"))
    paths = sorted(args.views.glob("[0-9]*.[jp][pn]g"))
    paths = paths[len(paths) * part // parts : len(paths) * (part + 1) // parts]
    kept = [size for size, wanted in (("small", args.weights), ("large", args.finer)) if wanted]
    for size in kept:
        (args.out / size).mkdir(parents=True, exist_ok=True)

    repair = load(args.weights) if args.weights else None
    bent = args.views / "places.npy"  # of `worldgauge frames`: where the pixels of a straight picture are
    places = torch.from_numpy(np.load(bent))[None] if bent.exists() else None
    if args.finer:
        finer = Network().eval()
        finer.load_state_dict(torch.load(args.finer, map_location="cpu", weights_only=True)["params_ema"])
    for path in paths:
        start = time.time()
        view = torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1)[None].float()
        with torch.inference_mode():
            small = view / 255
            if repair:
                small = repair(view[:, :, None] / 127.5 - 1).reshape(view.shape).add(1).div(2).clamp(0, 1)
            large = finer(small) if args.finer else small
            if places is not None:
                large = functional.grid_sample(large, places, "bicubic", "border", align_corners=False)
        for size in kept:
            picture = {"small": small, "large": large}[size][0].clamp(0, 1)
            pixels = (picture * 255).round().byte().permute(1, 2, 0).numpy()
            Image.fromarray(pixels).save(args.out / size / f"{path.stem}.jpg", quality=96, subsampling=0)
        print(path.stem, f"{time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
