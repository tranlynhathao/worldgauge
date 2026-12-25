# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["av==19.1.0", "numpy==2.3.5", "pillow==12.2.0"]
# ///
"""Pack pictures of one street for the viewer, with what `photograph.mjs` wrote about each of them.

    uv run rebuild/film.py PICTURES VIEWS OUT [--moving]

A film starts with "WGFM", the length of the text that follows, and that text, in JSON: the size of the pictures,
the size and the length of the map, and for each picture the frame it belongs to, its length, and where it was
taken from (the place, then the camera's right, up and ahead). Its lens sees one radian from top to bottom, unless
"zoom" says how much longer it was, or the pictures are upright cylinders: then "round" says how far around they
reach to each side, in radians, and the slopes at the upper and the lower edge. After the text come the map and the
pictures. The map holds how far away things are, 8 pictures to a row: 1 to 254 for 1 m to 400 m in even steps of
its logarithm, 255 for the sky, and 0 where the edge of something is. With "small" there are four more pictures
side by side below each one, so many times smaller, of what it shows: how far away it is, people, vehicles, and
how surely it comes from the video.

Pictures that follow each other are packed as a video in H.264, which phones and computers decode in hardware. The
text then has the name of the codec, and says how many pictures there are from one that can be read alone to the
next.
"""

import argparse
import io
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image

ACROSS, ALONE = 8, 12


def opened(path: Path, small: Path) -> np.ndarray:
    """A picture, with the small ones that belong to it below."""
    picture, below = np.asarray(Image.open(path).convert("RGB")), small / f"{path.stem}.png"
    if not below.exists():
        return picture
    return np.concatenate([picture, np.asarray(Image.open(below).convert("RGB"))])


def still(paths: list[Path], small: Path, quality: int) -> list[bytes]:
    pictures = []
    for path in paths:
        Image.fromarray(opened(path, small)).save(kept := io.BytesIO(), "AVIF", quality=quality, speed=6)
        pictures.append(kept.getvalue())
    return pictures


def moving(paths: list[Path], small: Path, quality: int) -> tuple[list[bytes], str]:
    """The pictures as a video without any that has to wait for a later one, and the name of its codec."""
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
    return packets, "avc1." + packets[0][start : start + 3].hex()


def taken(film: Path) -> tuple[dict, list[bytes]]:
    """The text and the pictures of a film, as they are."""
    with film.open("rb") as file:
        about = json.loads(file.read(int.from_bytes(file.read(8)[4:], "little")))
        file.seek(about["map"][2], io.SEEK_CUR)
        return about, [file.read(picture[1]) for picture in about["pictures"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("pictures", type=Path, help="a folder of them, or a film whose map is to be made anew")
    parser.add_argument("views", type=Path, help="the folder with views.json and, if they are known, far.bin")
    parser.add_argument("out", type=Path)
    parser.add_argument("--moving", action="store_true", help="they follow each other, one for every frame")
    parser.add_argument(
        "--quality", type=int, help="of AVIF (56), where more is better, or of H.264 (22), where less is"
    )
    args = parser.parse_args()
    views, about = json.loads((args.views / "views.json").read_text()), {}
    if args.pictures.is_file():
        old, pictures = taken(args.pictures)
        about = {key: old[key] for key in ("size", "codec", "alone", "zoom") if key in old}
    else:
        paths = sorted(p for p in args.pictures.iterdir() if p.suffix in (".jpg", ".png"))
        small = args.views / "small"
        about["size"] = opened(paths[0], small).shape[1::-1]
        if args.moving:
            pictures, about["codec"] = moving(paths, small, args.quality or 22)
            about["alone"] = ALONE
        else:
            pictures = still(paths, small, args.quality or 56)
    if len(pictures) != len(views["pictures"]):
        raise SystemExit(f"{len(pictures)} pictures, but {len(views['pictures'])} views")
    (wide, high), sheet = views["map"], io.BytesIO()
    if (args.views / "far.bin").exists():
        far = np.fromfile(args.views / "far.bin", np.uint8).reshape(-1, high, wide)
        far = np.concatenate([far, np.zeros((-len(far) % ACROSS, high, wide), np.uint8)])
        far = far.reshape(-1, ACROSS, high, wide).transpose(0, 2, 1, 3).reshape(-1, ACROSS * wide)
        Image.fromarray(far).save(sheet, "WEBP", lossless=True, quality=100, method=6)
    about |= {key: views[key] for key in ("round", "small") if key in views}
    about |= {"map": [wide, high, len(sheet.getvalue())], "pictures": []}
    for view, picture in zip(views["pictures"], pictures, strict=True):
        about["pictures"].append([view["at"], len(picture), *(round(v, 5) for v in view["stood"])])
    text = json.dumps(about, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with args.out.open("wb") as film:
        film.write(b"WGFM" + len(text).to_bytes(4, "little") + text + sheet.getvalue())
        film.writelines(pictures)
    size = args.out.stat().st_size / 1e6
    print(args.out, len(pictures), "pictures", about["size"], about.get("codec", "avif"), f"{size:.1f} MB")


if __name__ == "__main__":
    main()
