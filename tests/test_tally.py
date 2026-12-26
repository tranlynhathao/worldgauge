"""The count of missing people by weather, on verdicts whose shares are known."""

import json

import pytest

from worldgauge import cli, tally

WEATHERS = ("Foggy", "Golden_hour", "Morning", "Night", "Rainy", "Snowy", "Sunny")


def verdicts(drives: int = 8, each: int = 6) -> list[dict]:
    """In every drive half of the people are far away. All of these are missing in rain, in snow and at night, and
    one in three in the other weathers. Of the people near the car, one in three is missing in any weather."""
    rows = []
    for drive in range(drives):
        for i in range(each):
            far = i % 2 == 1
            for weather in WEATHERS:
                gone = i // 2 == 0 or (far and weather in tally.HARD)
                rows.append(
                    {"clip": f"d{drive}_1_2", "chunk": 0, "weather": weather, "object": f"{i}", "kind": "Person"}
                    | {"metres": 45.0 if far else 12.0, "state": "missing" if gone else "drawn"}
                )
    return rows


def test_the_shares_are_those_that_were_put_in():
    said = tally.by_weather(verdicts(), draws=200)
    assert (said["videos"], said["people"], said["drives"]) == (56, 48, 8)
    assert said["weathers"]["Rainy"]["missing"] == 32 and said["weathers"]["Sunny"]["missing"] == 16
    assert said["weathers"]["Rainy"]["share"] == pytest.approx([2 / 3] * 3, abs=1e-3)  # all drives are alike
    assert said["all"]["more"] == pytest.approx([1 / 3] * 3, abs=1e-3)
    assert said["near"]["more"] == [0, 0, 0] and said["far"]["more"] == pytest.approx([2 / 3] * 3, abs=1e-3)
    assert (said["near"]["people"], said["far"]["people"]) == (24, 24)


def test_one_unlike_drive_makes_the_range_wide():
    rows = verdicts(drives=5)
    for row in rows:
        if row["clip"].startswith("d0"):
            row["state"] = "drawn"
    share, low, high = tally.by_weather(rows, draws=1000)["weathers"]["Rainy"]["share"]
    assert share == pytest.approx(2 / 3 * 4 / 5, abs=1e-3)
    assert low < share - 0.1 and high == pytest.approx(2 / 3, abs=1e-3)


def test_vehicles_and_strangers_do_not_count():
    rows = verdicts(drives=2)
    there = {"clip": "d0_1_2", "chunk": 0, "weather": "Rainy"}
    more = [there | {"object": "car", "kind": "Automobile", "metres": 5.0, "state": "missing"}]
    more.append(there | {"stranger": "Person", "frame": 3, "score": 0.9, "box": [0, 0, 1, 1]})
    assert tally.by_weather(rows + more, draws=50) == tally.by_weather(rows, draws=50)
    with pytest.raises(ValueError, match="nobody"):
        tally.by_weather(more)


def test_who_was_asked_about_in_some_weathers_only_counts_there():
    rows = [r for r in verdicts() if not (r["weather"] == "Snowy" and r["object"] != "0")]
    snow = tally.by_weather(rows, draws=50)["weathers"]["Snowy"]
    assert (snow["missing"], snow["drawn"]) == (8, 0) and snow["share"] == [1, 1, 1]


def looks(rows, reader):
    """Six stills of every place, and what `reader` says of them when it is told the verdict."""
    place = ("clip", "chunk", "weather", "object")
    return [{k: r[k] for k in place} | {"said": {"one": reader(r)}} for r in rows]


def test_readers_who_see_the_same_agree():
    rows = verdicts()
    said = tally.by_reader(rows, looks(rows, lambda r: ["no" if r["state"] == "missing" else "yes"] * 6), draws=50)
    one = said["readers"]["one"]
    gone = sum(r["state"] == "missing" for r in rows)
    assert (said["people"], said["places"]) == (48, len(rows))
    assert one["missing"] == {"places": gone, "agrees": gone, "agrees inside": gone, "share": [1, 1, 1]}
    assert one["drawn"]["share"] == [1, 1, 1]
    assert one["more"] == said["more"] == tally.by_weather(rows, draws=50)["all"]["more"]


def test_somebody_beside_the_outline_is_somebody_but_not_inside():
    rows = verdicts()
    said = tally.by_reader(rows, looks(rows, lambda r: ["beside"] * 5 + ["unsure"]), draws=50)["readers"]["one"]
    assert (said["missing"]["agrees"], said["drawn"]["agrees"]) == (0, said["drawn"]["places"])
    assert (said["missing"]["agrees inside"], said["drawn"]["agrees inside"]) == (said["missing"]["places"], 0)


def test_a_reader_who_is_hardly_ever_sure_agrees_with_nobody():
    rows = verdicts()
    unsure = looks(rows, lambda r: ["no"] + ["unsure"] * 5 if r["object"] == "0" else ["no"] * 6)
    said = tally.by_reader(rows, unsure, draws=50)
    asked = [r for r in rows if r["state"] == "missing"]
    one = said["readers"]["one"]["missing"]
    assert (one["places"], one["agrees"]) == (len(asked), sum(r["object"] != "0" for r in asked))


def test_a_look_at_a_place_without_a_verdict_is_an_error():
    rows = verdicts(drives=2)
    with pytest.raises(ValueError, match="no verdict"):
        tally.by_reader(rows[1:], looks(rows, lambda r: ["no"] * 6))


def test_the_command_writes_what_it_prints(tmp_path, monkeypatch, capsys):
    rows = verdicts(drives=3)
    for name, some in (("judged", rows), ("looked", looks(rows, lambda r: ["no"] * 6))):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in some))
    asked = [
        "worldgauge",
        "tally",
        "--judged",
        str(tmp_path / "judged.jsonl"),
        "--looked",
        str(tmp_path / "looked.jsonl"),
        "--out",
        str(tmp_path / "out.json"),
    ]
    monkeypatch.setattr("sys.argv", asked)
    cli.main()
    said = json.loads(capsys.readouterr().out)
    assert said == json.loads((tmp_path / "out.json").read_text())
    assert said["looked"]["readers"]["one"]["missing"]["share"] == [1, 1, 1]
