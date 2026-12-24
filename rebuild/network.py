# /// script
# requires-python = "==3.11.*"
# dependencies = [
#   "einops==0.8.1", "numcodecs==0.11.0", "numpy==1.26.4", "nvidia-ncore==18.7.0", "pillow==12.2.0",
#   "pydantic==2.8.2", "pyyaml==6.0", "scipy==1.11.1", "torch==2.7.0", "torchvision==0.22.0", "tqdm==4.66.3",
#   "universal-pathlib==0.3.6", "zarr==2.18.2",
# ]
# [tool.uv.sources]
# torch = { index = "cpu" }
# torchvision = { index = "cpu" }
# [[tool.uv.index]]
# name = "cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Runs NVIDIA's Instant NuRec on the output of `worldgauge prepare`, on the processor and without a graphics card.

It needs older packages than Worldgauge does, so `uv run rebuild/network.py` gives it an environment of its own.
"""

import argparse
import resource
import sys
import time
import types
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--code", type=Path, required=True, help="a copy of github.com/NVIDIA/instant-nurec")
parser.add_argument("--weights", type=Path, required=True)
parser.add_argument("--inputs", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.code))
sys.modules["torch_scatter"] = types.ModuleType(
    "torch_scatter"
)  # used only to merge, which Worldgauge does itself
# Without the package's own start, which loads the exporters and all that they need.
parts = types.ModuleType("instant_nurec.model")
parts.__path__ = [str(args.code / "instant_nurec" / "model")]
sys.modules["instant_nurec.model"] = parts

import torch  # noqa: E402
from instant_nurec.config_schema.models import KelvinDPTDecoderConfig, KelvinModelConfig  # noqa: E402
from instant_nurec.model.static_core import KelvinStaticCore  # noqa: E402

config = KelvinModelConfig(decoder=KelvinDPTDecoderConfig(motion_depth=1))
core = KelvinStaticCore(config)
weights = torch.load(args.weights, map_location="cpu", weights_only=True, mmap=True)
core.load_state_dict(weights, strict=True, assign=True)
core = core.float().eval()

with np.load(args.inputs, allow_pickle=False) as given:
    rgb, rays, fov, poses = (given[k] for k in ("rgb", "rays", "fov", "poses"))
views, height, width = rgb.shape[:3]
to_first = np.linalg.inv(poses[0]) @ poses  # the first picture's camera is the frame of reference
directions = np.einsum("nij,hwj->nhwi", to_first[:, :3, :3], rays)
origins = np.broadcast_to(to_first[:, None, None, :3, 3], directions.shape)
scaled = to_first.copy()
scaled[:, :3, 3] *= config.scene_rescale


def tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array, np.float32))[None]


start = time.time()
with torch.inference_mode():
    out = core(
        tensor(rgb / np.float32(255)),
        tensor(scaled),
        tensor(np.tile(fov, (views, 1))),
        tensor(np.concatenate([origins, directions], -1)),
        tensor(np.broadcast_to(rays[None, ..., 2:], (views, height, width, 1))),
        torch.zeros(1, views, dtype=torch.int64),
    )
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)
print(f"{time.time() - start:.0f} s, {peak:.1f} GB at most, {torch.get_num_threads()} threads")
np.savez(
    args.out,
    position=out.positions[0].numpy().astype(np.float32),
    turn=out.rotations[0].numpy().astype(np.float16),
    size=out.scales[0].numpy().astype(np.float16),
    opacity=out.densities[0, ..., 0].numpy().astype(np.float16),
    colour=out.rgb[0].numpy().astype(np.float16),
    kind=out.semantic_class[0].numpy().astype(np.uint8),
    affine=out.affine_matrix[0].numpy(),
)
