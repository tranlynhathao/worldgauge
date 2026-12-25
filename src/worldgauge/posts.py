"""The posts that signs stand on, and the pieces of posts that a network of names misses.

A network that names what every pixel shows finds a sign long before it finds the thin post below it, and then
the sign hangs in the air. But a post is easy to look for: it is straight, it is upright, it begins right below the
sign and it ends on the ground. So all lines that fulfil that are tried, and the one that stands out most from what
is to the left and to the right of it is the post, if it does so nearly all the way down. Where it cannot be told
in one frame, it is looked for again where the frames before and after show it.

All pictures here are upright: every column looks one way, and what stands is a column.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import NamedTuple

import numpy as np

# The classes of Cityscapes.
ROAD, POST, SIGN, POSTS = (0, 1, 9), 5, 7, (5, 6, 7)
WALKS, DRIVES = (11, 12, 17, 18), (13, 14, 15, 16)

FAINT = 5.0  # levels that a post has to stand out by, to count as seen in a row of pixels
CLEAR = 20.0  # and from here on it counts for less and less more
NEARLY, TRUST = 0.12, 50000.0  # A foot may be this much nearer or further away than the sign, as a logarithm; what
# is beyond that costs so much, squared. Else a post would go on in its own shadow, or in the mirror of a wet road.


class End(NamedTuple):
    """Where a post may go on: right below a sign, or below a piece of a post."""

    number: int  # of the connected pixels it belongs to
    sign: bool  # whether there is a sign among them
    column: int
    row: int  # the first one below
    aside: int  # how many pixels to each side it may begin
    slants: np.ndarray  # columns to the side for one row down
    widths: list[int]
    whole: bool = False  # whether it is long enough to be all of the post, if there is ground right below it


class Line(NamedTuple):
    """The best straight line below an end."""

    row: int
    columns: np.ndarray  # one for every row
    wide: int
    clear: float  # by how much it stands out, less what is needed to be seen
    seen: float  # in how much of its height, where nobody is in front of it
    shown: float  # how much of it nobody is in front of
    lands: bool  # whether it ends on the ground, or at the next piece of the post


class Known(NamedTuple):
    """A sign and what is known of its post, which is measured in heights of the sign: so it says something about
    the frames before and after too."""

    column: float  # the middle of the sign
    row: int  # and its lowest one
    high: int
    aside: float  # where the post begins, from the middle of the sign
    slant: float
    long: float
    wide: float


def stands_out(picture: np.ndarray, hides: np.ndarray, columns: np.ndarray, wide: int) -> np.ndarray:
    """By how many levels a strip `wide` pixels wide around each of the columns differs from both of its sides, in
    every row: from the one that is more like it. At an edge it does not differ, there it is something between the
    two; and the bright rim that sharpening leaves beside a dark post is much like the sky next to it. Nothing is
    known (NaN) where the strip is behind somebody, and a side where somebody is does not count."""
    seen = ~hides
    total = np.cumsum(np.pad(np.dstack([picture * seen[..., None], seen]), ((0, 0), (1, 0), (0, 0))), 1)

    def mean(first: np.ndarray, last: np.ndarray) -> np.ndarray:
        first, last = (v.clip(0, picture.shape[1]) for v in (first, last))
        part = total[:, last] - total[:, first]
        enough = part[..., 3:] > 0.4 * (last - first)[None, :, None]
        return np.where(enough, part[..., :3] / np.maximum(part[..., 3:], 1), np.nan)

    first, beside = columns - wide // 2, max(4, wide)
    here = mean(first, first + wide)
    left = here - mean(first - 2 - beside, first - 2)
    right = here - mean(first + wide + 2, first + wide + 2 + beside)
    left, right = np.where(np.isnan(left), right, left), np.where(np.isnan(right), left, right)
    most = np.sqrt(np.maximum((left**2).mean(-1), (right**2).mean(-1)))
    return np.maximum((left * right).mean(-1), 0) / np.maximum(most, 1)


def _best(
    end: End, smooth: np.ndarray, names: np.ndarray, known: np.ndarray, cost: np.ndarray | None, rows: int
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Of all lines below an end the one that stands out most: how wide it is, its columns, how much it stands out
    in every row, whether that is shown, and whether something `known` is there. With a `cost` for every row it
    ends where that is best, else it has all of the rows. The outlines of people often have a thin post beside
    them inside; but where a car begins, the post is behind it."""
    down, wide = np.arange(rows), smooth.shape[1]
    reach = int(np.ceil(np.abs(end.slants).max() * rows)) + end.aside
    columns = end.column + np.arange(-reach, reach + 1)
    inside, there = columns.clip(0, wide - 1), np.s_[end.row : end.row + rows]
    known, hides = known[there][:, inside], np.isin(names[there], WALKS)
    car = np.isin(names[there][:, inside], DRIVES)
    ways = np.arange(-end.aside, end.aside + 1)[:, None, None] + end.slants[None, :, None] * down
    ways, best = np.round(ways).astype(int) + reach, None
    behind = np.cumsum(car[down, ways], -1) > 3
    for w in end.widths:
        clear = stands_out(smooth[there], hides, columns, w)
        clear = np.where(clear > CLEAR, np.sqrt(clear * CLEAR), clear) - FAINT
        clear[:, columns != inside] = -2 * FAINT
        clear = np.where(known, np.fmax(clear, 8), clear)
        along = clear[down, ways]
        shown = ~np.isnan(along)
        along = np.where(shown, along, 0)  # hidden rows are worth what the others are
        total = along.cumsum(-1) / np.maximum(shown.cumsum(-1), 0.4 * (down + 1)) * (down + 1)
        total = total[..., -1:] if cost is None else np.where(behind, -np.inf, total - cost)
        i, j, k = np.unravel_index(total.argmax(), total.shape)
        if best is None or total[i, j, k] > best[0]:
            n = rows if cost is None else k + 1
            way = ways[i, j, :n]
            best = total[i, j, k], w, inside[way], along[i, j, :n], shown[i, j, :n], known[down[:n], way]
    return best[1:]


def _board(sign: np.ndarray) -> tuple[int, int, float] | None:
    """The first and the last row of the board of a sign, and how wide it is. The names often make a piece of the
    post a part of the sign."""
    wide = sign.sum(1)
    if wide.max(initial=0) < 8:
        return None
    rows = np.flatnonzero(wide >= 0.5 * wide.max())
    return int(rows[0]), int(rows[-1]), float(np.percentile(wide[rows], 80))


def ends(names: np.ndarray, parts: np.ndarray) -> Iterator[End]:
    from scipy import ndimage

    for number, box in enumerate(ndimage.find_objects(parts), 1):
        mine = parts[box] == number
        board, bottom = _board(mine & (names[box] == SIGN)), int(np.flatnonzero(mine.any(1))[-1])
        high = board[1] - board[0] + 1 if board else 0
        first = max(bottom - 40, board[1] + 2 + round(0.1 * high) if board else 0)
        tail = mine[first : bottom + 1]
        if board and tail.any():
            columns = np.flatnonzero((mine & (names[box] == SIGN))[board[0] : board[1] + 1].any(0))
            if not columns[0] <= np.median(np.nonzero(tail)[1]) <= columns[-1]:
                board = None  # the sign is somewhere else on this post
        wide = tail.sum(1)
        some = np.flatnonzero(wide)
        spread = tail.shape[1] - tail.argmax(1) - tail[:, ::-1].argmax(1)  # as wide as it is in one piece
        single = len(some) and np.median(spread[some]) <= 1.2 * np.median(wide[some]) + 1
        if len(some) >= 12 and single and (board or (names[box][first : bottom + 1][tail] == POST).mean() > 0.5):
            usual = float(np.median(wide[some]))
            middle = (tail * np.arange(tail.shape[1])).sum(1)[some] / wide[some]
            slant, begins = np.polyfit(some, middle, 1)
            if usual <= min(16, 0.5 * len(some)) and abs(slant) <= 0.2:
                column = box[1].start + round(float(begins + slant * some[-1]))
                widths = sorted({max(3, round(usual * k)) for k in (0.7, 1, 1.3)})
                near = 0.03 if len(some) >= 20 else 0.06
                slants = slant + np.linspace(-near, near, 7)
                whole = not board or bottom - board[1] > 1.5 * high
                yield End(number, bool(board), column, box[0].start + bottom + 1, 2, slants, widths, whole)
                continue
        if board and board[2] <= 2 * high:  # else it is the name of a street, which hangs from an arm
            columns = np.nonzero(mine[board[0] : board[1] + 1])[1]
            column = box[1].start + round(float(np.median(columns)))
            widths = [w for w in (3, 5, 7, 9, 12, 15) if w <= max(3, 0.16 * board[2])]
            aside, slants = max(3, round(0.12 * board[2])), np.linspace(-0.12, 0.12, 25)
            yield End(number, True, column, box[0].start + board[1] + 3, aside, slants, widths)


def lines(names: np.ndarray, picture: np.ndarray, far: np.ndarray, ground: np.ndarray) -> Iterator[Line]:
    """Below everything a post may go on from the line that is most like one. That of a sign ends on the ground;
    without a sign nobody can say how far away it is, so it has to end at another piece of a post."""
    from scipy import ndimage

    high, wide = names.shape
    thin, road = np.isin(names, POSTS), np.isin(names, ROAD)
    parts, _ = ndimage.label(thin, np.ones((3, 3)))
    smooth = _smooth(picture)
    for end in ends(names, parts):
        rows = min(high - end.row, 400)
        if rows < 20 or (end.whole and road[min(end.row + 3, high - 1), min(end.column, wide - 1)]):
            continue
        cost = _off(end, far, ground, parts == end.number, road)[end.row : end.row + rows]
        w, at, along, shown, met = _best(end, smooth, names, thin & (parts != end.number), cost, rows)
        if not end.sign:
            n = int(met.argmax()) + 1
            yield Line(end.row, at[:n], w, *_told(along[:n], shown[:n]), bool(met.any()))
            continue
        last = end.row + len(at) - 1
        beside = [(min(last + 4, high - 1), at[-1] + k) for k in (-1, 0, 1)]
        beside += [(last, at[-1] - w - 4), (last, at[-1] + w + 4)]
        lands = sum(road[y, min(max(x, 0), wide - 1)] for y, x in beside) >= 2
        yield Line(end.row, at, w, *_told(along, shown), bool(lands))


def _told(along: np.ndarray, shown: np.ndarray) -> tuple[float, float, float]:
    if not shown.any():
        return -FAINT, 0.0, 0.0
    return float(along[shown].mean()), float((along[shown] > -1).mean()), float(shown.mean())


def _smooth(picture: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    return ndimage.uniform_filter1d(picture.astype(np.float32), 9, axis=0, mode="nearest")


def _off(end: End, far: np.ndarray, ground: np.ndarray, mine: np.ndarray, road: np.ndarray) -> np.ndarray:
    """For every row what it costs if the post of a sign ends there: whether the ground is as far away as the sign.
    The network makes the road seem further away, and what stands on it about half as much."""
    none = np.zeros(len(far))
    if not end.sign:
        return none
    away = float(np.median(far[mine]))
    near = road & np.isfinite(ground) & (np.abs(far - away) < 0.3)
    if near.sum() < 200:
        return none
    column = min(end.column, far.shape[1] - 1)
    off = np.abs(ground[:, column] - away - float(np.median((ground - far)[near])) / 2)
    off = np.where(np.isfinite(off), off, np.where(road[:, column], 1, 0))
    return TRUST * np.maximum(off - NEARLY, 0) ** 2


def missed(names: np.ndarray, picture: np.ndarray, far: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """The pixels of posts that `names` does not know, and of what is in front of them: `far` is the logarithm of
    how far away the network says everything is, `ground` that of how far away the ground is."""
    out = np.zeros(names.shape, bool)
    for line in lines(names, picture, far, ground):
        if line.lands and len(line.columns) >= 4 and line.shown > 0.4 and line.seen > 0.7 and line.clear > 5:
            _draw(out, line)
    return out


def _draw(out: np.ndarray, line: Line) -> None:
    columns = np.r_[np.full(4, line.columns[0]), line.columns] - line.wide // 2
    rows = np.arange(line.row - 4, line.row + len(line.columns)).clip(0)
    for k in range(line.wide):
        out[rows, (columns + k).clip(0, out.shape[1] - 1)] = True


def signs(names: np.ndarray, found: np.ndarray) -> list[Known]:
    """Every sign, and how its post goes on below it, by the names and what else was found."""
    from scipy import ndimage

    parts, _ = ndimage.label(np.isin(names, POSTS) | found, np.ones((3, 3)))
    out = []
    for number, box in enumerate(ndimage.find_objects(parts), 1):
        mine = parts[box] == number
        sign = mine & (names[box] == SIGN)
        board = _board(sign)
        if not board or board[2] > 2 * (board[1] - board[0] + 1):
            continue
        low, high = board[1], board[1] - board[0] + 1
        columns = np.nonzero(sign[board[0] : low + 1])[1]
        first, last = columns.min(), columns.max() + 1
        below = mine[low + 1 :, first:last]
        some = np.flatnonzero(below.any(1))
        middle, known = float(np.median(columns)), (0.0, 0.0, 0.0, 0.0)
        if len(some) > 0.5 * high:
            its = (below * np.arange(first, last)).sum(1)[some] / below.sum(1)[some]
            slant, begins = np.polyfit(some, its, 1)
            known = (begins - middle) / high, slant, (some[-1] + 1) / high, np.median(below.sum(1)[some]) / high
        out.append(Known(box[1].start + middle, int(box[0].start + low), int(high), *map(float, known)))
    return out


def again(
    names: np.ndarray, picture: np.ndarray, found: np.ndarray, others: Sequence[tuple[int, Sequence[Known]]]
) -> np.ndarray:
    """`found`, and with it the posts that the frames before and after show: `others` are the signs of those, with
    how many frames later each of them is."""
    out, smooth = found.copy(), None
    for sign in signs(names, found):
        same = []
        for later, theirs in others:
            for one in theirs:
                off = max(abs(one.column - sign.column), abs(one.row - sign.row)) / sign.high  # near ones are fast
                if one.long > 1 and off < 0.5 + 0.35 * abs(later) and 0.6 < one.high / sign.high < 1.6:
                    same.append((abs(later), one))
        if len(same) < 2:
            continue
        usual = float(np.median([one.long for _, one in same]))
        same = [(later, one) for later, one in same if abs(one.long / usual - 1) < 0.2]
        if sign.long > 0.8 * usual or len(same) < 2:
            continue
        near = np.array([one[3:] for _, one in sorted(same, key=lambda v: v[0])[:4]])
        aside, slant, long, wide = np.median(near, 0)
        rows = min(round(long * sign.high), len(names) - sign.row - 1)
        if rows < 12:
            continue
        widths = sorted({max(3, round(wide * sign.high * k)) for k in (0.7, 1)})
        slants = slant + np.linspace(-0.04, 0.04, 9)
        column = round(sign.column + aside * sign.high)
        end = End(0, True, column, sign.row + 1, max(3, round(0.08 * sign.high)), slants, widths)
        smooth = _smooth(picture) if smooth is None else smooth
        w, at, along, shown, _ = _best(end, smooth, names, np.isin(names, POSTS) | found, None, rows)
        line = Line(end.row, at, w, *_told(along, shown), True)
        if line.shown > 0.25 and line.seen > 0.5 and line.clear > 1:
            _draw(out, line)
    return out
