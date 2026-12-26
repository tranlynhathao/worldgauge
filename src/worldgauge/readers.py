"""What readers see at marked places of the videos, and what that depends on.

A reader, a person or a model that takes pictures, gets six stills of one place in one video with the corners of
an outline marked. It knows neither the labels nor a verdict. Of each still it says whether somebody is inside the
outline (`yes`), right beside it (`beside`) or not there (`no`), or that it is `unsure`. It counts at a place if it
is sure of at least two of the stills.

The same people are looked at in all seven videos of a stretch of road, so everybody is compared with nobody but
themselves. The videos of one drive share their streets and often their people. So the ranges come from whole
drives: from drawing them again, and from how far the result moves with each of them. On each side the wider end
of the two counts.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import copy

import numpy as np

from worldgauge.tally import EASY, HARD

WEATHERS = ("Foggy", "Golden_hour", "Morning", "Night", "Rainy", "Snowy", "Sunny")
NAMED = "somebody"  # what a prompt says of people on foot: this, or `hardly anybody`, `nobody`, `nothing`
_EMPTY = 0.75  # of the stills that a reader is sure of: with nobody in so many, somebody is missing
_SMALL = 40  # pixels: bad weather hides people below it more than others
_FEWEST = 5  # drives: on fewer nothing is told

Said = Mapping[str, Sequence[str]]  # by reader, its word for every still


def which(row: Mapping) -> str:
    """The sheet that a row is about, whoever has read it."""
    return json.dumps({k: v for k, v in row.items() if k != "said"}, sort_keys=True)


def together(rows: Iterable[Mapping]) -> list[dict]:
    """The rows of several readers as one row for each sheet."""
    out: dict[str, dict] = {}
    for r in rows:
        one = out.setdefault(which(r), {**r, "said": {}})
        if twice := one["said"].keys() & r["said"].keys():
            raise ValueError(f"{', '.join(sorted(twice))} said something twice about one sheet")
        one["said"] |= r["said"]
    return list(out.values())


def exam(rows: Iterable[Mapping]) -> dict[str, dict]:
    """How often each reader sees nobody where a person saw nobody, and somebody where they saw somebody, in the
    place or right beside it. What one of the two is unsure of is left out; how often a reader is, is told."""
    out: dict[str, dict] = {}
    for r in rows:
        for reader, words in r["said"].items():
            its = out.setdefault(reader, {"nobody": [0, 0], "somebody": [0, 0], "unsure": 0})
            for person, word in zip(r["person"], words, strict=True):
                if person != "unsure" and word != "unsure":
                    its["nobody" if person == "no" else "somebody"][0] += (person == "no") == (word == "no")
                    its["nobody" if person == "no" else "somebody"][1] += 1
                its["unsure"] += word == "unsure"
    return out


def _shares(said: Said) -> list[float]:
    """In how many of its sure stills each reader sees nobody. Readers that do not count are left out."""
    sure = [[word == "no" for word in words if word != "unsure"] for words in said.values()]
    return [float(np.mean(some)) for some in sure if len(some) >= 2]


def nobody(said: Said) -> float:
    """The share of the stills in which a reader sees nobody, the mean of the readers."""
    return float(np.mean(some)) if (some := _shares(said)) else np.nan


def state(said: Said) -> str:
    """The judge's word for a place, if the readers agree on one: somebody is `missing` or `drawn` in at least
    three quarters of the stills that a reader is sure of, or else there `at times`."""
    words = {"missing" if s >= _EMPTY else "drawn" if s <= 1 - _EMPTY else "at times" for s in _shares(said)}
    return words.pop() if len(words) == 1 else "unclear"


def missing(said: Said) -> float:
    """The share of the readers that see nobody in at least three quarters of the stills."""
    return float(np.mean([share >= _EMPTY for share in some])) if (some := _shares(said)) else np.nan


class _Sums:
    """The sums of a least squares fit for every drive. What is asked for is its last number."""

    def __init__(self, drive: np.ndarray, a: np.ndarray, b: np.ndarray):
        self.drives, of = np.unique(drive, return_inverse=True)
        of = np.eye(len(self.drives))[of]
        self.a, self.b = np.tensordot(of.T, a, 1), of.T @ b


class _Places:
    """The places of one set by person: what became of each in the seven weathers, and on which drive it was."""

    def __init__(self, rows: Iterable[Mapping], outcome: Callable[[Said], float] = nobody):
        table: dict[tuple, dict[str, float]] = defaultdict(dict)
        height = {}
        for r in rows:
            who = r["clip"], r["chunk"], r["object"]
            if r["weather"] in table[who]:
                raise ValueError(f"{who} comes twice in {r['weather']}")
            table[who][r["weather"]], height[who] = outcome(r["said"]), r["height"]
        self.who = sorted(table)
        self.y = np.array([[table[k].get(w, np.nan) for w in WEATHERS] for k in self.who]).reshape(-1, 7)
        self.small = np.array([height[k] < _SMALL for k in self.who], float)
        self.drive = np.array([k[0].split("_")[0] for k in self.who])

    def only(self, there: np.ndarray) -> _Places:
        """The same people without the weathers in which `there` is False."""
        some = copy(self)
        some.y = np.where(there, self.y, np.nan)
        return some

    def silent(self, prompts: Mapping[tuple, str]) -> _Sums:
        """The sums for how much more often nobody is seen where the prompt does not say that somebody on foot is
        there: within each person, with the weather taken out for small people and for others apart."""
        use = np.isfinite(self.y).sum(1) >= 2
        y, small, there = self.y[use], self.small[use], np.isfinite(self.y[use])
        who = [k for k, one in zip(self.who, use, strict=True) if one]
        said = np.array([[prompts[*k[:2], w] != NAMED for w in WEATHERS] for k in who], float).reshape(-1, 7)
        weather = np.broadcast_to(np.eye(7)[:, 1:], (len(y), 7, 6))
        x = np.concatenate([weather * s[:, None, None] for s in (small, 1 - small)] + [said[..., None]], -1)
        share = (there / there.sum(1, keepdims=True))[..., None]

        def within(v: np.ndarray) -> np.ndarray:
            return (v - (v * share).sum(1, keepdims=True)) * there[..., None]

        x, y = within(x), within(np.nan_to_num(y)[..., None])
        return _Sums(self.drive[use], np.einsum("nja,njb->nab", x, x), np.einsum("nja,njb->na", x, y))


def _solved(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the fit says, and the last row of the inverse. The tiny ridge is for draws without small people."""
    inverse = np.linalg.inv(a + 1e-9 * np.eye(a.shape[-1]))
    return (inverse @ b[..., None])[..., 0], inverse[..., -1, :]


def _ranged(one: _Sums, less: _Sums | None = None, *, fewest: float, draws: int, seed: int) -> list[float] | None:
    """The result of a fit with its range, or how much larger it is than that of another. None if the data cannot
    tell: it rests on fewer than five drives or on a few that weigh as much as less than `fewest`, or the prompts
    cannot be told from the weather."""
    from scipy import stats

    both = [(1, one)] + ([(-1, less)] if less else [])
    every = np.unique(np.concatenate([part.drives for _, part in both]))
    if (n := len(every)) < _FEWEST or not all(len(part.drives) for _, part in both):
        return None
    again = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), draws).astype(float)
    whole, each, push, good, many = 0.0, np.zeros(draws), np.zeros(n), np.ones(draws, bool), np.inf
    for sign, part in both:
        at = np.searchsorted(every, part.drives)
        fits, rows = _solved(np.tensordot(again[:, at], part.a, 1), again[:, at] @ part.b)
        fit, row = _solved(part.a.sum(0), part.b.sum(0))
        whole, each, good = whole + sign * fit[-1], each + sign * fits[:, -1], good & (rows[:, -1] < 1e6)
        push[at] += sign * (part.b - part.a @ fit) @ row
        weight = np.einsum("a,dab,b->d", row, part.a, row)
        many = min(many, weight.sum() ** 2 / (weight**2).sum()) if row[-1] < 1e6 else 0.0
    if many < fewest or good.mean() < 0.99:
        return None
    wide = stats.t.ppf(0.975, max(many - 1, 1)) * np.sqrt((push**2).sum() * n / (n - 1))
    low, high = np.percentile(each[good], (2.5, 97.5))
    return [round(float(v), 6) for v in (whole, min(low, whole - wide), max(high, whole + wide))]


def _mean(value: np.ndarray, drive: np.ndarray, **how) -> list[float] | None:
    """The mean over people with its range."""
    some = np.isfinite(value)
    sums = _Sums(drive[some], np.ones((some.sum(), 1, 1)), value[some][:, None])
    return _ranged(sums, fewest=1, **how)


def _sets(rows: Iterable[Mapping]) -> dict[str, list[Mapping]]:
    out = defaultdict(list)
    for r in rows:
        out[r["set"]].append(r)
    if "people" not in out:
        raise ValueError("no reader looked at people")
    return dict(out)


def _shared(one: _Places, other: _Places, by: int) -> tuple[_Places, _Places]:
    """Both with only those weathers of a person (the first three parts of who they are) or of a stretch (the first
    two) that the other has as well, so that nothing but the place differs."""

    def within(some: _Places, there: _Places) -> _Places:
        seen: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(7, bool))
        for k, y in zip(there.who, there.y, strict=True):
            seen[k[:by]] |= np.isfinite(y)
        return some.only(np.array([seen[k[:by]] for k in some.who]).reshape(-1, 7))

    left = None  # who drops out of one can take their counterpart along
    while left != (now := np.isfinite(one.y).sum() + np.isfinite(other.y).sum()):
        left, one, other = now, within(one, other), within(other, one)
    return one, other


def by_prompt(
    rows: Iterable[Mapping], prompts: Mapping[tuple, str], *, draws: int = 10_000, seed: int = 0
) -> dict:
    """For each set of places: how often nobody is seen there, and how much more often where the prompt does not
    say that somebody on foot is there (`more`). `people more` is by how much that is larger for the people."""
    how = {"fewest": _FEWEST, "draws": draws, "seed": seed}
    every = {name: _Places(some) for name, some in _sets(rows).items()}
    out = {}
    for name, some in every.items():
        out[name] = {
            "places": len(some.who),
            "drives": len(set(some.drive)),
            "nobody": round(float(np.nanmean(some.y)), 6),
            "more": _ranged(some.silent(prompts), **how),
        }
        if name != "people":
            one, other = _shared(every["people"], some, 2 if name == "vehicles" else 3)
            out[name]["people more"] = _ranged(one.silent(prompts), other.silent(prompts), **how)
    return out


def by_weather(rows: Iterable[Mapping], *, draws: int = 10_000, seed: int = 0) -> dict:
    """For each set of places: what the readers saw on how many sheets, the share of the people who are missing
    in each weather and over all seven, and how many more are missing in rain, in snow and at night than in the
    morning and in the sun (`more`), among those with an outcome in all five of these (`told`). `people more` is by
    how much that is larger for the people."""
    how, out, apart = {"draws": draws, "seed": seed}, {}, {}
    for name, some in _sets(rows).items():
        places = _Places(some, missing)
        hard, easy = (places.y[:, [WEATHERS.index(w) for w in part]].mean(1) for part in (HARD, EASY))
        apart[name] = dict(zip(places.who, hard - easy, strict=True))
        out[name] = {
            "places": len(places.who),
            "drives": len(set(places.drive)),
            "sheets": dict(Counter(state(row["said"]) for row in some).most_common()),
            "missing": {w: _mean(places.y[:, i], places.drive, **how) for i, w in enumerate(WEATHERS)}
            | {"all": _mean(places.y.mean(1), places.drive, **how)},
            "told": int(np.isfinite(hard - easy).sum()),
            "more": _mean(hard - easy, places.drive, **how),
        }
    for name in out.keys() - {"people"}:
        pairs = [(k, v - apart[name][k]) for k, v in apart["people"].items() if k in apart[name]]
        drive = np.array([k[0].split("_")[0] for k, _ in pairs])
        out[name]["people more"] = _mean(np.array([v for _, v in pairs]), drive, **how)
    return out
