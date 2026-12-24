"""The labels of a scene made by hand, repaired by what the judge says of its video."""

import io
import json
import tarfile

import numpy as np
from test_judge import THINGS, Road, drawn

from worldgauge import repair
from worldgauge.cli import _findings
from worldgauge.cosmos import Video
from worldgauge.judge import judge
from worldgauge.scene import FRAMES

VIDEO = Video.named("a_1_2_1_Sunny")


def boxes(scene: Road, seen: dict) -> dict[int, dict[str, dict]]:
    """The boxes by the ids of their owners."""
    every = repair.boxes(scene, _findings(VIDEO, judge(scene, seen)))
    return {frame: {box.get("object"): box for box in here} for frame, here in every.items()}


def test_a_perfect_video_keeps_all_its_boxes():
    scene = Road(THINGS)
    for frame, here in boxes(scene, drawn(scene)).items():
        assert here.keys() == THINGS.keys()
        for key, sight in scene.look(frame).items():
            left, top, wide, high = here[key]["bbox"]
            assert np.allclose((left, top, left + wide, top + high), sight.outline, atol=1)
            assert not here[key]["iscrowd"]


def test_whoever_is_missing_has_no_box():
    scene = Road(THINGS)
    for here in boxes(scene, drawn(scene, without="walker")).values():
        assert here.keys() == {"car", "far"}


def test_the_box_goes_where_the_figure_is():
    scene, moved = Road(THINGS), THINGS | {"walker": ("Person", 12.0, -4.5)}
    for frame, here in boxes(scene, drawn(scene, moved=moved)).items():
        there = Road(moved).look(frame)["walker"].outline
        assert abs(here["walker"]["bbox"][0] - there[0]) < 1.5


def test_what_there_is_no_telling_of_is_a_crowd():
    scene = Road(THINGS | {"small": ("Person", 90.0, 5.0)})  # too far away to be asked about
    seen = drawn(scene, without="small")
    seen |= {f: [d for d in found if d.kind != "person"] for f, found in seen.items() if f > 60}
    for here in boxes(scene, seen).values():
        assert here["small"]["iscrowd"] and here["small"]["said"] == "not asked"
        assert here["walker"]["iscrowd"] and here["walker"]["said"] == "at times"
        assert not here["car"]["iscrowd"]


def test_whoever_the_scene_does_not_have_is_a_crowd_too():
    scene = Road(THINGS)
    here = boxes(scene, drawn(scene, moved=THINGS | {"new": ("Automobile", 20.0, 0.0)}))
    strangers = [every[None] for every in here.values() if None in every]
    assert strangers and all(box["iscrowd"] for box in strangers)


def test_the_label_files_lose_whoever_is_missing():
    old, tar = {"car": {"object_type": "Automobile"}, "walker": {"object_type": "Person"}}, io.BytesIO()
    with tarfile.open(fileobj=tar, mode="w") as t:
        for number in range(2 * FRAMES):
            info = tarfile.TarInfo(f"clip.{number:06}.all_object_info.json")
            info.size = len(json.dumps(old))
            t.addfile(info, io.BytesIO(json.dumps(old).encode()))
    new = repair.labels(tar.getvalue(), VIDEO, {"walker": "missing", "car": "drawn"})
    with tarfile.open(fileobj=io.BytesIO(new)) as t:
        files = {m.name: json.load(t.extractfile(m)) for m in t}
    assert list(files) == [f"clip.{number:06}.all_object_info.json" for number in range(FRAMES, 2 * FRAMES)]
    assert all(f == {"car": {"object_type": "Automobile", "in_video": "drawn"}} for f in files.values())


def test_the_boxes_come_as_coco():
    scene = Road(THINGS)
    here = repair.boxes(scene, _findings(VIDEO, judge(scene, drawn(scene))))
    out = repair.coco((VIDEO, frame, boxes) for frame, boxes in here.items())
    images = {image["id"]: image["file_name"] for image in out["images"]}
    assert images[1] == "a_1_2_1_Sunny/000005.jpg" and len(images) == len(here)
    assert len({a["id"] for a in out["annotations"]}) == len(out["annotations"]) == 3 * len(here)
    assert {a["image_id"] for a in out["annotations"]} == images.keys()
    names = {c["id"]: c["name"] for c in out["categories"]}
    assert {names[a["category_id"]] for a in out["annotations"]} == {"Automobile", "Person"}
