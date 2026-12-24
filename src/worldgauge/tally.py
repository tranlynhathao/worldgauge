"""What the verdicts on many videos say together: whom each weather leaves out, and how sure that is.

The same stretch of road was drawn in seven weathers, so the same people are asked about in each, and any
difference comes from the weather. Videos of one drive share their streets and often their people, though. The
ranges therefore come from drawing whole drives again, not single people.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np

from worldgauge.check import PEOPLE

STATES = ("missing", "at times", "unclear", "drawn")
HARD, EASY = ("Rainy", "Snowy", "Night"), ("Morning", "Sunny")
_FAR = 30.0  # metres


def _ranges(drives: Sequence[str], share: Callable[[np.ndarray], float], draws: int, seed: int) -> list[float]:
    """A share of the people, and between which values it stays in 95 of 100 other choices of drives."""
    names, of = np.unique(drives, return_inverse=True)
    each, rng = [np.flatnonzero(of == i) for i in range(len(names))], np.random.default_rng(seed)
    again = [
        share(np.concatenate([each[i] for i in rng.integers(0, len(names), len(names))])) for _ in range(draws)
    ]
    return [round(float(x), 4) for x in (share(np.arange(len(of))), *np.nanpercentile(again, (2.5, 97.5)))]


def by_weather(rows: Iterable[Mapping], *, draws: int = 4000, seed: int = 0) -> dict:
    """How many people are missing in each weather, from the output of `judge`: in numbers, and as a share with its
    range. And how many more are missing in rain, in snow and at night than in the morning and in the sun."""
    people: dict[tuple, dict[str, str]] = {}
    metres: dict[tuple, list[float]] = {}
    videos = set()
    for row in rows:
        videos.add((row["clip"], row["chunk"], row["weather"]))
        if row.get("kind") in PEOPLE and "object" in row:
            who = row["clip"], row["chunk"], row["object"]
            people.setdefault(who, {})[row["weather"]] = row["state"]
            metres.setdefault(who, []).append(row["metres"])
    if not people:
        raise ValueError("nobody was asked about")
    weathers = sorted({weather for said in people.values() for weather in said})
    states = np.array([[said.get(weather, "") for weather in weathers] for said in people.values()])
    gone = np.where(states == "", np.nan, states == "missing").astype(float)
    drives, far = [clip.split("_")[0] for clip, _, _ in people], np.array([min(m) > _FAR for m in metres.values()])

    def missing(some: Iterable[str], whom: np.ndarray | None = None) -> Callable[[np.ndarray], float]:
        table = gone[:, [weathers.index(w) for w in some if w in weathers]]
        table = table if whom is None else np.where(whom[:, None], table, np.nan)

        def share(rows: np.ndarray) -> float:
            asked = np.isfinite(table[rows])
            return float(np.nansum(table[rows]) / asked.sum()) if asked.any() else np.nan

        return share

    def more(whom: np.ndarray | None = None) -> dict:
        hard, easy = missing(HARD, whom), missing(EASY, whom)
        return {
            "people": len(people) if whom is None else int(whom.sum()),
            "hard": round(hard(np.arange(len(people))), 4),
            "easy": round(easy(np.arange(len(people))), 4),
            "more": _ranges(drives, lambda rows: hard(rows) - easy(rows), draws, seed),
        }

    out = {"videos": len(videos), "people": len(people), "drives": len(set(drives)), "weathers": {}}
    for i, weather in enumerate(weathers):
        said = {state: int((states[:, i] == state).sum()) for state in STATES}
        out["weathers"][weather] = said | {"share": _ranges(drives, missing([weather]), draws, seed)}
    return out | {"all": more(), "near": more(~far), "far": more(far)}
