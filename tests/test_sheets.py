"""Sheets for a reader, cut out of a road and pictures made by hand."""

import json
from types import SimpleNamespace

import av
import numpy as np
import pytest

from worldgauge import check, cli, cosmos, detect, judge, paste, sheets
from worldgauge.scene import FRAMES, HEIGHT, WIDTH, Lens, Object, Scene

SIZES = {
    "Automobile": (4.5, 1.9, 1.6),
    "Person": (0.6, 0.6, 1.7),
    "Rider": (1.8, 0.7, 1.7),
    "Cabin": (2.6, 1.4, 1.7),
}
CROWD = {
    "walker": ("Person", 12.0, -4.0),
    "far": ("Person", 24.0, 5.0),
    "rider": ("Rider", 15.0, 1.0),
    "cabin": ("Cabin", 13.0, 4.0),
    "car": ("Automobile", 20.0, -1.0),
}


class Road(Scene):
    """Camera 1.5 m above the ground at the origin, looking along x; z is up. It drives on by 4 cm a frame."""

    def __init__(self, things: dict[str, tuple[str, float, float]], clip: str = "a_1_2", chunk: int = 0):
        self.camera = Lens.of(np.array([958.57, 759.57, 1920, 1080, 0, 0.001056, 0, 0, 0, 0, 1])).camera()
        self.clip, self.chunk, self._things = clip, chunk, things

    def camera_pose(self, frame: int) -> np.ndarray:
        pose = np.eye(4)
        pose[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        pose[:3, 3] = 0.04 * frame, 0, 1.5
        return pose

    def objects(self, frame: int) -> list[Object]:
        out = []
        for key, (kind, ahead, left) in self._things.items():
            size, pose = np.array(SIZES[kind]), np.eye(4)
            pose[:3, 3] = ahead, left, size[2] / 2
            out.append(Object(key, "Rider" if kind == "Cabin" else kind, False, size, pose))
        return out


def painted(outlines=(), colour=(200, 30, 30)) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
    frame[:, ::16] = 140  # so that something stands out everywhere
    for left, top, right, bottom in np.round(outlines).astype(int):
        frame[top:bottom, left:right] = colour
    return frame


def test_people_and_vehicles_are_asked_about_apart_and_a_cabin_never():
    road = Road(CROWD)
    assert {p.object for p in sheets.places(road)} == {"walker", "far", "rider"}
    assert {p.object for p in sheets.places(road, within=15)} == {"walker", "rider"}
    assert [(p.object, p.kind) for p in sheets.places(road, vehicles=True)] == [("car", "Automobile")]
    [walker] = (p for p in sheets.places(road) if p.object == "walker")
    looks = dict(judge.asked(road, range(0, FRAMES, 2))["walker"])
    assert len(set(walker.frames)) == 6 and walker.frames[0] == min(looks) and walker.frames[-1] == max(looks)
    for frame, outline in zip(walker.frames, walker.outlines, strict=True):
        assert outline == pytest.approx(looks[frame].outline)


def test_the_place_beside_somebody_is_the_same_in_all_frames_and_nobody_is_there():
    road, sides = Road(CROWD), set()
    for seed in range(4):
        every = sheets.places(road, beside=True, seed=seed)
        of = {(p.set, p.object): p for p in every}
        for (kind, key), place in of.items():
            if kind != "beside":
                continue
            moved = []
            for frame, here, there in zip(place.frames, of["people", key].outlines, place.outlines, strict=True):
                wide = here[2] - here[0]
                moved.append((there[0] - here[0]) / wide)
                assert there - here == pytest.approx([moved[-1] * wide, 0, moved[-1] * wide, 0])
                assert there[0] >= 4 and there[2] <= WIDTH - 4
                for other in road.objects(frame):
                    outline = road.look(frame)[other.id].outline
                    if other.kind in check.PEOPLE and outline[1] < there[3] and outline[3] > there[1]:
                        assert outline[0] >= there[2] + wide or outline[2] <= there[0] - wide
            assert moved == pytest.approx([moved[0]] * 6) and abs(round(moved[0])) in sheets.ASIDE
            sides.add((key, round(moved[0])))
    assert len(sides) > 4
    assert [p.set for p in sheets.places(road)] == ["people"] * 3


def test_a_sheet_marks_what_is_meant_and_nothing_else():
    outline = np.array([600.0, 300.0, 640.0, 400.0])
    frames = [painted([outline], (20 * i, 200, 30)) for i in range(6)]
    page = np.asarray(sheets._sheet(sheets._still(frame, outline) for frame in frames)).astype(int)
    assert page.shape == (808, 1216, 3)
    for i in range(6):
        x, y = i % 3 * 408, i // 3 * 408
        cell = page[y : y + 400, x : x + 400]
        # The window is five times as high as the outline: 100 of 500 lines, so 80 of 400.
        assert np.abs(cell[180:220, 190:210] - (20 * i, 200, 30)).max() <= 1
        marks = np.argwhere((cell == sheets.MARK).all(-1))
        assert marks.min(0) == pytest.approx([155, 179], abs=2) and marks.max(0) == pytest.approx(
            [245, 221], abs=2
        )
        inside = (marks > (160, 185)).all(1) & (marks < (240, 215)).all(1)
        assert not inside.any()
        assert (cell[:35, :35] == 0).all(-1).mean() > 0.5
    assert (page[400:408] == 255).all() and (page[:, 400:408] == 255).all()


@pytest.fixture
def cutouts() -> list[paste.Cutout]:
    """Red figures on a grey street, tall and short."""
    out = []
    for high in (60, 90, 140, 200):
        pixels = np.broadcast_to(np.array([230, 20, 20], np.float32), (high, high // 3, 3))
        light = paste.Light(np.array([95, 95, 95], np.float32), 50.0)
        out.append(paste.Cutout("b_1_2_0_Sunny", 0, pixels, np.ones((high, high // 3), np.float32), light))
    return out


def test_who_is_pasted_in_is_faint_and_the_same_in_every_video(monkeypatch, cutouts):
    road = Road({"far": CROWD["far"]})
    monkeypatch.setattr(detect, "frames", lambda video, wanted: ((f, painted()) for f in wanted))
    where = sheets.places(road, beside=True)
    assert [p.set for p in where] == ["people", "beside"]
    first, again = (list(sheets.cut(name, road, where, cutouts)) for name in ("one.mp4", "two.mp4"))
    assert [p.set for p, _ in first] == ["people", "beside", "faint"]
    assert all((np.asarray(a) == np.asarray(b)).all() for (_, a), (_, b) in zip(first, again, strict=True))
    empty, faint = (np.asarray(picture).astype(int)[:400, :400] for _, picture in first[1:])
    outline = where[1].outlines[0]
    left, top, side = check.window(outline)
    x0, y0, x1, y1 = ((outline - (left, top, left, top)) * 400 / side).astype(int)
    more, there = faint - empty, np.s_[y0 + 20 : y1 - 20, (x0 + x1) // 2 - 4 : (x0 + x1) // 2 + 4]
    assert 40 < more[there][..., 0].mean() < 0.8 * (230 - 95)  # redder, but not as red as they are
    more[y0 - 12 : y1 + 12, x0 - 12 : x1 + 12] = 0
    assert np.abs(more).max() == 0
    assert [p.set for p, _ in sheets.cut("one.mp4", road, where)] == ["people", "beside"]


def test_the_exam_holds_every_look_at_people_once(monkeypatch):
    road = Road(CROWD, "a_1_2", 1)
    monkeypatch.setattr(detect, "frames", lambda video, wanted: ((f, painted()) for f in wanted))
    videos = {cosmos.Video("a_1_2", 1, w): f"{w}.mp4" for w in ("Foggy", "Sunny")}
    some = [("walker", "Person"), ("car", "Automobile"), ("rider", "Rider"), ("far", "Person")]
    looks = [check.Case(v, key, kind, f, True) for f in (10, 40) for v in videos for key, kind in some]
    odd = check.Case(next(iter(videos)), "walker", "Person", 77, False)
    cases = {f"{i:03}": case for i, case in enumerate([*looks, looks[0], looks[6], odd])}
    opened = []

    class Store:
        def scene(self, *stretch):
            opened.append(stretch)
            return road

    pages = list(sheets.exam(cases, Store(), videos))
    numbers = [n for some, _ in pages for n in some]
    assert [len(some) for some, _ in pages] == [6, 6]
    assert numbers == [n for n, c in list(cases.items())[:16] if c.kind in check.PEOPLE]
    assert all(picture.size == (1216, 808) for _, picture in pages)
    assert opened == [("a_1_2", 1)]


def film(path, wide: int, high: int) -> None:
    with av.open(str(path), "w") as file:
        stream = file.add_stream("libx264", rate=24, options={"preset": "ultrafast"})
        of = stream.codec_context
        of.width, of.height, of.pix_fmt = wide, high, "yuv420p"
        picture = np.zeros((high, wide, 3), np.uint8)
        file.mux([*stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")), *stream.encode()])


def test_videos_made_elsewhere_are_known_by_their_names(tmp_path):
    def wanted(**how) -> list[str]:
        of = {"videos": tmp_path, "clip": None, "chunk": None, "weather": None, "part": (1, 1)}
        return [str(video) for video in cli._wanted(SimpleNamespace(**of | how), None)]

    with pytest.raises(SystemExit, match="no such videos"):
        wanted()
    names = ["a_1_2_0_Snowy", "a_1_2_1_my_model", "b_3_4_0_my_model"]
    for name in names:
        film(tmp_path / f"{name}.mp4", 1280, 704)
    assert wanted() == names and wanted(part=(2, 2)) == names[1:2]
    assert wanted(clip="a_1", chunk=0) == wanted(weather="Snowy") == names[:1]
    film(tmp_path / "c_5_6_0_small.mp4", 832, 480)
    with pytest.raises(SystemExit, match="832 x 480 pixels, scale the whole view to 1280 x 704"):
        wanted()
    assert wanted(clip="a") == names[:2]
    film(tmp_path / "snow.mp4", 1280, 704)
    with pytest.raises(SystemExit, match=r"snow\.mp4: call it CLIP_CHUNK_NAME\.mp4"):
        wanted(clip="a")


def test_the_command_writes_a_key_that_the_readers_can_be_counted_with(monkeypatch, tmp_path, cutouts):
    videos = {
        cosmos.Video(clip, 0, w): tmp_path / "v.mp4" for clip in ("a_1_2", "b_1_2") for w in ("Night", "Sunny")
    }
    monkeypatch.setattr(cli, "_wanted", lambda args, store: videos)
    road = {"far": CROWD["far"], "car": CROWD["car"]}
    monkeypatch.setattr(cosmos.Store, "scene", lambda self, clip, chunk: Road(road, clip, chunk))
    monkeypatch.setattr(detect, "frames", lambda video, wanted: ((f, painted()) for f in wanted))
    paste.save(cutouts, tmp_path / "cutouts.png")
    run = ["sheets", "--sample", "-", "--out", str(tmp_path / "out"), "--cutouts", str(tmp_path / "cutouts.png")]
    monkeypatch.setattr("sys.argv", ["worldgauge", *run])
    cli.main()
    rows = [json.loads(line) for line in (tmp_path / "out/key.jsonl").read_text().splitlines()]
    assert {r["set"] for r in rows} == {"people", "beside", "faint"}
    assert len({r["file"] for r in rows}) == len(rows) and all(
        (tmp_path / "out" / r["file"]).exists() for r in rows
    )
    in_weather = {
        w: [{**r, "file": 0, "weather": 0} for r in rows if r["weather"] == w] for w in ("Night", "Sunny")
    }
    assert in_weather["Night"] == in_weather["Sunny"]  # the same places
