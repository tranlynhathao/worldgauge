"""What readers see and what it depends on, on answers of which the truth is known."""

import csv
import gzip
import json
import math
import re
from pathlib import Path

import pytest

from worldgauge import cli, readers

WEATHERS = readers.WEATHERS
FILES = Path(__file__).parent.parent / "measurements/prompts"


def named(drive: int, weather: str) -> bool:
    """Which prompts say that somebody is there: those for good weather, and one more that differs by drive."""
    return weather in ("Morning", "Sunny", "Rainy" if drive % 2 else "Night")


def looked(empty, drives: int = 8, each: int = 4, kind: str = "people") -> list[dict]:
    """Everybody in seven weathers; `empty(drive, person, weather)` of the six stills are without anybody."""
    rows = []
    for drive in range(drives):
        for person in range(each):
            for weather in WEATHERS:
                n = empty(drive, person, weather)
                said = {"one": ["no"] * n + ["yes"] * (6 - n), "two": ["no"] * n + ["beside"] * (6 - n)}
                who = {"clip": f"d{drive}_1_2", "chunk": 0, "object": str(person), "weather": weather}
                rows.append({"set": kind} | who | {"height": 30 if person % 2 else 60, "said": said})
    return rows


def prompts(drives: int = 8, says=named) -> dict:
    return {
        (f"d{d}_1_2", 0, w): readers.NAMED if says(d, w) else "nothing" for d in range(drives) for w in WEATHERS
    }


def test_the_difference_that_was_put_in_is_found_apart_from_the_weather():
    def empty(drive, person, weather):  # rain and night hide the small ones, and a silent prompt hides everybody
        return 2 + 2 * (weather in ("Rainy", "Night")) * (person % 2) + 2 * (not named(drive, weather))

    said = readers.by_prompt(looked(empty), prompts(), draws=500)["people"]
    assert (said["places"], said["drives"]) == (32, 8)
    assert said["more"] == pytest.approx([1 / 3] * 3, abs=1e-4)


def test_bad_weather_alone_is_not_put_down_to_the_prompt():
    def empty(drive, person, weather):
        return 5 if weather in ("Rainy", "Night", "Foggy") else 1

    more = readers.by_prompt(looked(empty), prompts(), draws=500)["people"]["more"]
    assert more == pytest.approx([0] * 3, abs=1e-4)


def test_what_the_data_cannot_tell_is_not_told():
    rows = looked(lambda drive, person, weather: 3)
    assert readers.by_prompt(rows, prompts(says=lambda _, w: w == "Sunny"), draws=200)["people"]["more"] is None
    assert readers.by_prompt(rows, prompts(says=lambda *_: False), draws=200)["people"]["more"] is None
    few = [r for r in rows if r["clip"] < "d4"]
    assert readers.by_prompt(few, prompts(), draws=200)["people"]["more"] is None
    assert readers.by_weather(few, draws=200)["people"]["more"] is None


def test_only_stills_a_reader_is_sure_of_count():
    assert readers.nobody({"one": ["no", "no", "yes", "unsure", "unsure", "beside"]}) == 0.5
    assert readers.nobody({"one": ["no"] + ["unsure"] * 5, "two": ["no"] * 3 + ["yes"] * 3}) == 0.5
    assert readers.missing({"one": ["no"] * 3 + ["yes"] + ["unsure"] * 2, "two": ["no"] * 2 + ["yes"] * 2}) == 0.5
    nothing = {"one": ["unsure"] * 5 + ["no"]}
    assert math.isnan(readers.nobody(nothing)) and math.isnan(readers.missing(nothing))


def test_a_place_that_comes_twice_is_refused():
    rows = looked(lambda *_: 1)
    with pytest.raises(ValueError, match="twice"):
        readers.by_weather(rows + rows[:1])
    with pytest.raises(ValueError, match="no reader looked at people"):
        readers.by_prompt(looked(lambda *_: 1, kind="beside"), prompts())


def test_the_weather_is_compared_within_everybody():
    def empty(drive, person, weather):  # one in four is missing in rain, in snow and at night, and nobody else
        return 6 if person == 0 and weather in ("Rainy", "Snowy", "Night") else 0

    faint = looked(lambda drive, person, weather: 0, kind="faint")
    said = readers.by_weather(looked(empty) + faint, draws=500)
    assert said["people"]["more"] == pytest.approx([0.25] * 3, abs=1e-4)
    assert said["people"]["missing"]["Snowy"] == pytest.approx([0.25] * 3, abs=1e-4)
    assert said["people"]["missing"]["Sunny"] == [0, 0, 0]
    assert said["people"]["missing"]["all"] == pytest.approx([0.25 * 3 / 7] * 3, abs=1e-4)
    assert said["faint"]["more"] == [0, 0, 0]
    assert said["faint"]["people more"] == pytest.approx([0.25] * 3, abs=1e-4)


def test_who_cannot_be_told_in_one_of_the_five_weathers_is_left_out_of_the_difference():
    rows = looked(lambda drive, person, weather: 6 * (person == 0 and weather == "Rainy"))
    for r in rows:
        if r["object"] == "0" and r["weather"] == "Sunny":
            r["said"] = {"one": ["unsure"] * 6, "two": ["unsure"] * 6}
    said = readers.by_weather(rows, draws=200)["people"]
    assert said["told"] == 24 and said["more"] == [0, 0, 0] and said["missing"]["Rainy"][0] == 0.25


@pytest.mark.parametrize(
    ("said", "word"),
    [
        (["no no no no no no"], "missing"),
        (["no no no beside unsure unsure"], "missing"),
        (["yes yes beside no unsure unsure"], "drawn"),
        (["yes yes no no no unsure"], "at times"),
        (["unsure unsure unsure unsure unsure no"], "unclear"),
        (["no no no no no no", "no no no no no yes"], "missing"),
        (["no no no no no no", "yes yes yes yes yes yes"], "unclear"),
        (["no no no no no no", "unsure unsure unsure unsure unsure yes"], "missing"),
    ],
)
def test_a_place_gets_the_judges_word_if_the_readers_agree(said, word):
    assert readers.state({str(i): words.split() for i, words in enumerate(said)}) == word


def test_who_is_missing_where_is_written_for_every_place(monkeypatch, capsys, tmp_path):
    rows = looked(lambda drive, person, weather: 6 * (weather == "Night"), drives=2, each=1)
    (tmp_path / "looked.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    files = ["--looked", str(tmp_path / "looked.jsonl"), "--each", str(tmp_path / "out/who.jsonl")]
    monkeypatch.setattr("sys.argv", ["worldgauge", "readers", *files])
    cli.main()
    assert json.loads(capsys.readouterr().out)["people"]["sheets"] == {"drawn": 12, "missing": 2}
    who = [json.loads(line) for line in (tmp_path / "out/who.jsonl").open()]
    assert len(who) == 14 and who[0].keys() == {"set", "clip", "chunk", "object", "weather", "state"}
    assert {(r["clip"], r["weather"]) for r in who if r["state"] == "missing"} == {
        (f"d{i}_1_2", "Night") for i in range(2)
    }


def test_what_several_readers_said_is_joined_by_sheet():
    rows = looked(lambda *_: 3, drives=2, each=1)
    apart = [r | {"said": {name: r["said"][name]}} for name in ("one", "two") for r in rows]
    assert readers.together(apart) == rows
    with pytest.raises(ValueError, match="one said something twice"):
        readers.together([*apart, apart[0]])


def test_the_exam_counts_what_neither_is_unsure_of():
    person = ["no", "no", "yes", "beside", "unsure", "yes"]
    rows = [
        {
            "set": "exam",
            "cases": ["001"],
            "person": person,
            "said": {"good": ["no", "unsure", "beside", "yes", "no", "yes"]},
        },
        {"set": "exam", "cases": ["002"], "person": person, "said": {"blind": ["no"] * 6}},
    ]
    assert readers.exam(rows) == {
        "good": {"nobody": [1, 1], "somebody": [3, 3], "unsure": 1},
        "blind": {"nobody": [2, 2], "somebody": [0, 3], "unsure": 0},
    }


def test_the_numbers_of_the_readme_come_out_of_the_files(monkeypatch, capsys):
    files = ["--looked", str(FILES / "looked.jsonl.gz"), "--prompts", str(FILES / "prompts.csv.gz")]
    monkeypatch.setattr("sys.argv", ["worldgauge", "readers", *files])
    cli.main()
    said = json.loads(capsys.readouterr().out)
    assert (said["people"]["places"], said["people"]["drives"]) == (96, 38)
    assert [round(100 * v, 1) for v in said["people"]["more"]] == [20.5, 12.4, 29.3]
    assert [round(100 * said[k]["more"][0], 1) for k in ("beside", "faint", "vehicles")] == [-0.4, 1.4, 0.1]
    assert all(said[k]["people more"][1] > 0 for k in ("beside", "faint", "vehicles"))


def test_every_prompt_is_there_with_what_it_says_of_people():
    with gzip.open(FILES / "prompts.csv.gz", "rt", newline="") as lines:
        rows = list(csv.DictReader(lines))
    assert len(rows) == 462 and all(r["prompt"] for r in rows)
    assert {r["people"] for r in rows} == {readers.NAMED, "hardly anybody", "nobody", "nothing"}


def test_the_page_quotes_the_prompts_word_for_word():
    streets = json.loads((FILES.parent / "streets/prompts.json").read_text())
    assert all(sorted(street) == sorted(WEATHERS) for street in streets.values()) and len(streets) == 3
    for prompt in (prompt for street in streets.values() for prompt in street.values()):
        assert all(piece.strip() in prompt["text"] for piece in prompt["people"].split("…"))
        assert prompt["people"] or not re.search(r"(?i)\b(pedestrian|people|person|walk|cycl)", prompt["text"])
