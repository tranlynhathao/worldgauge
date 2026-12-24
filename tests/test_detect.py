"""Where the detector looks closer."""

import numpy as np

from worldgauge.detect import closer

WIDTH, HEIGHT = 1280, 704


def test_small_outlines_are_whole_in_a_square_with_space_around_them():
    rng = np.random.default_rng(3)
    for _ in range(200):
        tall = rng.uniform(16, 99, rng.integers(1, 12))
        wide = tall * rng.uniform(0.3, 1.5, len(tall))
        left, top = rng.uniform(0, WIDTH - wide), rng.uniform(0, HEIGHT - tall)
        outlines = np.stack([left, top, left + wide, top + tall], 1)
        squares = closer(outlines, WIDTH, HEIGHT)
        assert len(squares) <= len(outlines)
        for x, y, side in squares:
            assert 0 <= x <= WIDTH - side and 0 <= y <= HEIGHT - side
        for a, b, c, d in outlines:
            assert any(
                (a >= x + side / 20 or x == 0)
                and (c <= x + side - side / 20 or x == WIDTH - side)
                and y <= b
                and d <= y + side
                for x, y, side in squares
            )


def test_neighbours_share_a_square_and_large_ones_need_none():
    row = [np.array([400 + 20 * i, 400, 412 + 20 * i, 430.0]) for i in range(6)]
    assert len(closer(row, WIDTH, HEIGHT)) == 1
    assert closer([np.array([400, 300, 460, 420.0])], WIDTH, HEIGHT) == []
