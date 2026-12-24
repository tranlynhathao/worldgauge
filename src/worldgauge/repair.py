"""Labels that agree with the video.

The labels say who should be in a generated video, and the judge says who is. Two things that a detector can be
trained with come out of that. One is the scene's own label files, without whoever the video does not show. The
other is a list of boxes in the picture, in the form of COCO. A box counts only in the frames in which its owner
was found, and lies around the figure that is there, which may be a step beside the place it should have. Whatever
there is no telling of is marked as a crowd, which COCO's tools neither reward nor punish.
"""

from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Iterable, Mapping

import numpy as np

from worldgauge import judge
from worldgauge.cosmos import Video
from worldgauge.scene import FRAMES, HEIGHT, WIDTH, Scene

CATEGORIES = [{"id": i, "name": name} for i, name in enumerate(judge.MATCHES, 1)]
_NUMBER = {c["name"]: c["id"] for c in CATEGORIES}


def labels(tar: bytes, video: Video, said: Mapping[str, str]) -> bytes:
    """The label files of the frames of this video, under their old names. Whoever is missing is left out, and
    with everybody else stands what was said of them."""
    first, out = FRAMES * video.chunk, io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(tar)) as old, tarfile.open(fileobj=out, mode="w") as new:
        for member in old:
            if not member.isfile() or int(member.name.split(".")[1]) not in range(first, first + FRAMES):
                continue
            objects = json.load(old.extractfile(member))
            kept = {k: o | {"in_video": said.get(k, "not asked")} for k, o in objects.items()}
            data = json.dumps({k: o for k, o in kept.items() if o["in_video"] != "missing"}).encode()
            info = tarfile.TarInfo(member.name)
            info.size = len(data)
            new.addfile(info, io.BytesIO(data))
    return out.getvalue()


def _annotation(kind: str, box: Iterable[float], sure: bool, **more) -> dict:
    left, top, right, bottom = (
        np.clip(np.fromiter(box, float), 0, (WIDTH, HEIGHT, WIDTH, HEIGHT)).round(1).tolist()
    )
    wide, high = round(right - left, 1), round(bottom - top, 1)
    where = {"bbox": [left, top, wide, high], "area": round(wide * high, 1)}
    return {"category_id": _NUMBER[kind], **where, "iscrowd": int(not sure), **more}


def boxes(scene: Scene, rows: Iterable[Mapping]) -> dict[int, list[dict]]:
    """The boxes in each frame that was looked at, from what the judge wrote about one video."""
    asked, strangers, out = {}, {}, {}
    for row in rows:
        if "object" not in row:
            strangers.setdefault(row["frame"], []).append(row)
            continue
        found = {frame: box for (frame, _), box in zip(row["looks"], row["boxes"], strict=True)}
        asked[row["object"]] = row["state"], found
    for frame in sorted({*strangers, *(f for _, found in asked.values() for f in found)}):
        here = out[frame] = []
        for key, sight in scene.look(frame).items():
            kind = scene.kinds[key]
            state, found = asked.get(key, ("not asked", {}))
            if kind not in _NUMBER or state == "missing":
                continue
            beside = found.get(frame) if state == "drawn" else None
            box = sight.seen
            if beside:
                box = sight.outline + np.array(beside) * (sight.outline[3] - sight.outline[1])
            here.append(_annotation(kind, box, beside is not None, object=key, said=state))
        for row in strangers.get(frame, ()):
            kind = next(kind for kind, found in judge.MATCHES.items() if row["stranger"] in found)
            here.append(_annotation(kind, row["box"], False, said="not in the scene"))
    return out


def coco(frames: Iterable[tuple[Video, int, list[dict]]]) -> dict:
    """All boxes as one file. The pictures go by the names of their videos and frames."""
    images, annotations = [], []
    for video, frame, here in frames:
        name = {"id": len(images) + 1, "file_name": f"{video}/{frame:06}.jpg", "width": WIDTH, "height": HEIGHT}
        images.append(name)
        for box in here:
            annotations.append({"id": len(annotations) + 1, "image_id": name["id"], **box})
    return {"images": images, "annotations": annotations, "categories": CATEGORIES}
