# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["av==19.1.0", "numpy==2.3.5", "pillow==12.2.0"]
# ///
"""Pack the pictures of a video, seen by another camera, for the viewer, as `worldgauge lift` wrote them.

    uv run rebuild/film.py PICTURES VIEWS OUT

A film starts with "WGFM", the length of the text that follows, and that text, in JSON: the size of the pictures,
how they are packed, how many there are from one that can be read alone to the next, and for each the frame it
belongs to, its length, and where it was taken from (the place, then the camera's right, up and ahead). They are
upright cylinders: "round" says how far around they reach to each side, in radians, and the slopes at the upper and
the lower edge. Below each one there are four more pictures side by side, "small" times smaller, of what it shows:
how far away it is, people, vehicles, and how surely it comes from the video.

After the text come the pictures, as a video in H.264, which phones and computers decode in hardware.
"""

import argparse
import io
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image

ALONE = 12


def opened(path: Path, small: Path) -> np.ndarray:
    """A picture, with the small ones that belong to it below."""
    return np.concatenate([np.asarray(Image.open(p).convert("RGB")) for p in (path, small / f"{path.stem}.png")])


def moving(paths: list[Path], small: Path, quality: int) -> tuple[dict, list[bytes]]:
    """The pictures as a video without any that has to wait for a later one, and what a decoder must know of it."""
    with av.open(io.BytesIO(), "w", format="h264") as out:
        video = out.add_stream("libx264", rate=24)
        coder = video.codec_context
        coder.height, coder.width = opened(paths[0], small).shape[:2]
        coder.pix_fmt, coder.color_range, coder.colorspace, coder.color_primaries = "yuv420p", 1, 1, 1
        coder.color_trc = 13  # that of sRGB
        steady = f"keyint={ALONE}:min-keyint={ALONE}:scenecut=0:bframes=0:repeat-headers=1:aq-mode=3"
        coder.options = {"crf": str(quality), "preset": "slow", "x264-params": steady}
        packets = []
        for path in paths:
            frame = av.VideoFrame.from_ndarray(opened(path, small), "rgb24")
            frame = frame.reformat(format="yuv420p", dst_colorspace="ITU709", dst_color_range="MPEG")
            packets += [bytes(packet) for packet in video.encode(frame)]
        packets += [bytes(packet) for packet in video.encode(None)]
    start = packets[0].index(b"\x00\x00\x01\x67") + 4  # its parameters begin with profile and level
    codec = "avc1." + packets[0][start : start + 3].hex()
    return {"size": [coder.width, coder.height], "codec": codec, "alone": ALONE}, packets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("pictures", type=Path, help="a folder of them, one for every frame")
    parser.add_argument("views", type=Path, help="the folder with views.json and the small pictures")
    parser.add_argument("out", type=Path)
    parser.add_argument("--quality", type=int, default=22, help="of H.264, where less is better")
    args = parser.parse_args()
    views = json.loads((args.views / "views.json").read_text())
    paths = sorted(p for p in args.pictures.iterdir() if p.suffix in (".jpg", ".png"))
    if len(paths) != len(views["pictures"]):
        raise SystemExit(f"{len(paths)} pictures, but {len(views['pictures'])} views")
    about, pictures = moving(paths, args.views / "small", args.quality)
    about |= {"round": views["round"], "small": views["small"], "pictures": []}
    for view, picture in zip(views["pictures"], pictures, strict=True):
        about["pictures"].append([view["at"], len(picture), *(round(v, 5) for v in view["stood"])])
    text = json.dumps(about, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with args.out.open("wb") as film:
        film.write(b"WGFM" + len(text).to_bytes(4, "little") + text)
        film.writelines(pictures)
    print(args.out, len(pictures), "pictures", about["size"], f"{args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
