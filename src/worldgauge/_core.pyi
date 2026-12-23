"""The part written in Rust: crates/python."""

import numpy as np
from numpy.typing import NDArray

class Unknown(RuntimeError):
    """What a file repeats lies before the piece."""

def first_block(piece: bytes) -> int | None: ...
def scan(piece: bytes, start: int | None = None) -> list[tuple[str, int, int, int, int]]: ...
def extract(piece: bytes, bit: int, skip: int, size: int) -> bytes: ...

class Camera:
    width: int
    height: int
    def __init__(
        self,
        centre: tuple[float, float],
        angle: tuple[float, float, float, float, float, float],
        skew: tuple[float, float, float],
        calibrated: tuple[float, float],
        scale: float,
        cropped: tuple[float, float],
        size: tuple[int, int],
    ) -> None: ...
    def project(self, points: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def rays(self, pixels: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def look(
        self, poses: NDArray[np.float64], sizes: NDArray[np.float64], step: int = 2
    ) -> tuple[NDArray[np.float64], NDArray[np.int32]]: ...
