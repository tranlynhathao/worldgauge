# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.3.5", "pillow==12.2.0"]
# ///
"""Pack the repaired pictures of one street for the viewer.

    uv run rebuild/film.py PICTURES POSES STREET OUT

The file holds three numbers (count, width, height), where each picture was taken from (twelve floats: the place,
then the camera's right, up and ahead, one axis after the other), the size of each picture, and the pictures.
"""

import glob
import io
import json
import sys

import numpy as np
from PIL import Image


def main(pictures: str, poses: str, street: str, out: str, quality: str = "56") -> None:
    paths = sorted(glob.glob(pictures + "/*.jpg") + glob.glob(pictures + "/*.png"))
    with open(poses) as file:
        stood = np.array(json.load(file)[street], "<f4")
    assert len(paths) == len(stood), (len(paths), len(stood))
    turned = stood[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1).reshape(-1, 9)
    parts = []
    for path in paths:
        picture, held = Image.open(path).convert("RGB"), io.BytesIO()
        picture.save(held, "AVIF", quality=int(quality), speed=6)
        parts.append(held.getvalue())
    with open(out, "wb") as file:
        file.write(np.array([len(parts), *picture.size], "<u4").tobytes())
        file.write(np.hstack([stood[:, :3], turned]).astype("<f4").tobytes())
        file.write(np.array([len(part) for part in parts], "<u4").tobytes())
        file.write(b"".join(parts))
    print(street, len(parts), "pictures", picture.size, f"{sum(map(len, parts)) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:])
