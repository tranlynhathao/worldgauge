"""Files inside a huge .tar.gz on a web server, read one at a time.

A .tar.gz has no table of contents and can normally only be read from its start. `build_index` finds every file
in it by jumping from one tar header to the next and reading a few kilobytes at each; `Archive.read` then fetches
one file with one range request.
"""

from __future__ import annotations

import csv
import gzip
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import urllib3

from worldgauge import _core

_BLOCK = 512  # tar's unit
_BEFORE, _AFTER = 40_000, 28_000  # read around the place where a header should be
_STORED = 1 + 5 / 16_383  # how much longer data gets that gzip could not compress


@dataclass(frozen=True, slots=True)
class Entry:
    name: str
    size: int
    offset: int  # byte of the archive to read from
    bit: int  # of that byte where a block starts
    skip: int  # bytes between the block's start and the file


class RemoteFile:
    """A file on a web server, possibly cut into parts, read by position."""

    def __init__(self, urls: Iterable[str], *, connections: int = 64):
        self._urls = list(urls)
        self._http = urllib3.PoolManager(
            num_pools=8,
            maxsize=connections,
            retries=urllib3.Retry(total=6, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504)),
            timeout=urllib3.Timeout(connect=10, read=30),
        )
        self._lock = threading.Lock()
        self._direct: dict[int, tuple[str, float]] = {}
        with ThreadPoolExecutor(8) as pool:
            self._sizes = list(pool.map(self._size, range(len(self._urls))))
        self.size = sum(self._sizes)

    def _locate(self, part: int, *, fresh: bool = False) -> str:
        """The address the part is really served from. Asked for once in a while, not at every read."""
        with self._lock:
            url, until = self._direct.get(part, ("", 0.0))
        if url and not fresh and time.monotonic() < until:
            return url
        reply = self._http.request("HEAD", self._urls[part], redirect=False)
        url = reply.headers.get("Location") or self._urls[part]
        if url.startswith("/"):
            url = urllib3.util.parse_url(self._urls[part])._replace(path=url, query=None).url
        with self._lock:
            self._direct[part] = (url, time.monotonic() + 1200)
        return url

    def _size(self, part: int) -> int:
        reply = self._http.request("GET", self._locate(part), headers={"Range": "bytes=0-0"})
        if reply.status != 206:
            raise OSError(f"{self._urls[part]} answered {reply.status} to a range request")
        return int(reply.headers["Content-Range"].rpartition("/")[2])

    def read(self, offset: int, length: int) -> bytes:
        pieces, start = [], 0
        for part, size in enumerate(self._sizes):
            first, last = max(offset, start) - start, min(offset + length, start + size) - start
            if first < last:
                pieces.append(self._range(part, first, last))
            start += size
        return b"".join(pieces)

    def _range(self, part: int, first: int, last: int) -> bytes:
        for fresh in (False, True):
            reply = self._http.request(
                "GET", self._locate(part, fresh=fresh), headers={"Range": f"bytes={first}-{last - 1}"}
            )
            if reply.status == 206 and len(reply.data) == last - first:
                return reply.data
        raise OSError(f"{self._urls[part]} answered {reply.status} for bytes {first} to {last}")


class Archive:
    def __init__(self, file: RemoteFile, entries: Iterable[Entry]):
        self._file = file
        self.entries = {e.name: e for e in entries}

    def read(self, name: str) -> bytes:
        entry = self.entries[name]
        for back in (0, 1 << 18, 1 << 20, 1 << 22):
            try:
                return self._read(entry, back)
            except _core.Unknown:
                # What it repeats was itself a repeat, of something further back.
                continue
        raise OSError(f"{name} repeats data from more than 4 MB before it")

    def _read(self, entry: Entry, back: int) -> bytes:
        offset = max(0, entry.offset - back)
        length = entry.offset - offset + int((entry.skip + entry.size) * _STORED) + 40_000
        piece = self._file.read(offset, length)
        bit, skip = entry.bit, entry.skip
        if back:
            bit = _core.first_block(piece)
            found = {name: ahead for name, _, _, _, ahead in _core.scan(piece, bit)}
            skip = found[entry.name]
        return _core.extract(piece, bit, skip, entry.size)


def _place(entry: Entry) -> int:
    """Where in the archive the file starts, to within a few kilobytes."""
    return entry.offset + int(entry.skip * _STORED)


def _padded(entry: Entry) -> int:
    """From the file's first byte to the first byte of the next file: its content, filled up, and a header."""
    return -(-entry.size // _BLOCK) * _BLOCK + _BLOCK


def _scan(file: RemoteFile, offset: int, length: int) -> list[Entry]:
    offset = max(0, offset)
    found = _core.scan(file.read(offset, length))
    return [Entry(name, size, offset + bit // 8, bit % 8, skip) for name, size, bit, skip, _ in found]


def _first_header(file: RemoteFile, offset: int, end: int) -> Entry | None:
    """The first file whose header comes after this place, found by reading on."""
    step, overlap = 1 << 20, 40_000
    while offset < end:
        if found := _scan(file, offset, step + overlap):
            return found[0]
        offset += step
    return None


def _next(file: RemoteFile, entry: Entry) -> Entry | None:
    """The file after this one, or nothing at the end of the archive.

    gzip leaves a video as it is, so the next header is where the size says, to a few bytes. Where it is not, gzip
    did save something, and only reading the whole file tells how much.
    """
    place = entry.offset + int((entry.skip + _padded(entry)) * _STORED)
    for found in _scan(file, place - _BEFORE, _BEFORE + _AFTER):
        if abs(_place(found) - place) <= 64 + entry.size // 20_000:
            return found
    whole = file.read(entry.offset, int((entry.skip + _padded(entry)) * _STORED) + _AFTER)
    for name, size, bit, skip, ahead in _core.scan(whole, entry.bit):
        if ahead == entry.skip + _padded(entry):
            return Entry(name, size, entry.offset + bit // 8, bit % 8, skip)
    return None


def build_index(
    file: RemoteFile,
    *,
    first: int = 0,
    last: int | None = None,
    chains: int = 256,
    threads: int = 64,
    progress: Callable[[int], None] = lambda _: None,
) -> list[Entry]:
    """Every file between two places in the archive, in order.

    The stretch is cut into chains that are followed at the same time. Each must end on the header its successor
    began with, so a file that was jumped over is an error and not a gap.
    """
    last = file.size if last is None else last
    starts = [first + (last - first) * i // chains for i in range(chains)]
    with ThreadPoolExecutor(threads) as pool:
        heads = list(pool.map(lambda at: _first_header(file, at, last), starts))
        heads = list({e.name: e for e in heads if e is not None}.values())
        counted, lock = 0, threading.Lock()

        def follow(i: int) -> list[Entry]:
            nonlocal counted
            goal = heads[i + 1].name if i + 1 < len(heads) else None
            chain = [heads[i]]
            while (entry := _next(file, chain[-1])) is not None and entry.name != goal:
                if entry.offset >= last:
                    break
                chain.append(entry)
                with lock:
                    counted += 1
                    progress(counted)
            if goal is not None and (entry is None or entry.name != goal):
                raise RuntimeError(f"no way from {chain[-1]} to {goal}")
            return chain

        return [e for chain in pool.map(follow, range(len(heads))) for e in chain]


def save_index(entries: Iterable[Entry], path: Path) -> None:
    with gzip.open(path, "wt", newline="") as f:
        table = csv.writer(f)
        table.writerow(Entry.__slots__)
        table.writerows((e.name, e.size, e.offset, e.bit, e.skip) for e in entries)


def load_index(path: Path) -> list[Entry]:
    with gzip.open(path, "rt", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        return [Entry(name, *map(int, numbers)) for name, *numbers in rows]
