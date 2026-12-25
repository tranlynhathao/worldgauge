# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = []
# ///
"""Whether both models find the missing people once they are put back into the videos of the viewer's streets.

    uv run rebuild/completed.py BEFORE AFTER... > measurements/streets/completed.json

BEFORE is what `worldgauge judge` wrote of the videos as they are, and every AFTER what it wrote of one that
`worldgauge complete` made. For everybody who was put back it tells what the judge says now, and in how many of the
frames that were looked at they are.
"""

import json
import sys
from pathlib import Path

STREETS = Path(__file__).parents[1] / "web/streets.json"
PEOPLE = "Person", "Rider"


def completed(streets: list[dict], before: list[dict], after: list[dict]) -> dict:
    """By street, weather and object: the state, in how many frames they are found, and of how many."""
    states = {(r["clip"], r["chunk"], r["weather"], r["object"]): r["state"] for r in before if "object" in r}

    def back(row: dict) -> bool:  # who is missing, and who may be, as only one of two neighbours is there
        rival = states.get((row["clip"], row["chunk"], row["weather"], row.get("rival")))
        return row["state"] == "missing" or (row["state"] == "unclear" and rival == "drawn")

    were = {
        (r["clip"], r["chunk"], r["weather"], r["object"]) for r in before if r.get("kind") in PEOPLE and back(r)
    }
    out = {}
    for row in after:
        if (row["clip"], row["chunk"], row["weather"], row.get("object")) not in were:
            continue
        name = next(s["name"] for s in streets if row["clip"].startswith(s["clip"]) and row["chunk"] == s["chunk"])
        found = sum(there is True for _, there in row["looks"])
        of = out.setdefault(name, {}).setdefault(row["weather"], {})
        of[row["object"]] = [row["state"], found, len(row["looks"])]
    return out


if __name__ == "__main__":
    first, *rest = ([json.loads(line) for line in Path(p).read_text().splitlines()] for p in sys.argv[1:])
    streets = completed(json.loads(STREETS.read_text()), first, [row for rows in rest for row in rows])
    lines = [
        f'"{name}": {{\n  '
        + ",\n  ".join(f'"{w}": {json.dumps(of, sort_keys=True)}' for w, of in sorted(all_.items()))
        for name, all_ in sorted(streets.items())
    ]
    print("{\n " + "},\n ".join(lines) + "}\n}")  # a line for every video
