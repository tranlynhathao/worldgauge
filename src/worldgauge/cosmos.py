"""NVIDIA's Cosmos-Drive-Dreams: 84,000 driving videos generated from labelled scenes.

The labels lie in one small file per clip. The videos lie in one .tar.gz of 713 GB, cut into 17 parts; see
`worldgauge.archive` for how one of them is read without the rest.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import urllib3

from worldgauge.archive import Archive, Entry, RemoteFile
from worldgauge.scene import Scene

REPOSITORY = "nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams"
REVISION = "b405b5dea2a4e2e014d7c77d5ea5a28e77febf56"
ROOT = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}"
VIDEOS = [f"{ROOT}/cosmos_synthetic/single_view/generation.tar.gz.part-{i:03}" for i in range(17)]
CONDITIONS = [f"{ROOT}/cosmos_synthetic/single_view/hdmap.tar.gz"]

WEATHERS = ("Foggy", "Golden_hour", "Morning", "Night", "Rainy", "Snowy", "Sunny")

_LABELS = ("all_object_info", "pose", "ftheta_intrinsic")  # in the order that `Scene` takes them


@dataclass(frozen=True, slots=True, order=True)
class Video:
    clip: str
    chunk: int
    weather: str  # empty for the drawing of the scene that the model was given

    @classmethod
    def named(cls, path: str) -> Video:
        """`generation/{clip}_{chunk}_{weather}.mp4`; a clip is a UUID and two times, joined by underscores."""
        parts = Path(path).stem.split("_")
        return cls("_".join(parts[:3]), int(parts[3]), "_".join(parts[4:]))

    @property
    def drive(self) -> str:
        """Clips of one drive differ only in the time that ends their name."""
        return self.clip.split("_")[0]

    def __str__(self) -> str:
        return "_".join(filter(None, (self.clip, str(self.chunk), self.weather)))


class Store:
    """Fetches files of the dataset once and keeps them in a folder."""

    def __init__(self, folder: Path):
        self.folder = folder
        self._lock, self._fetching = Lock(), {}
        self._http = urllib3.PoolManager(
            maxsize=16,
            retries=urllib3.Retry(total=6, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503)),
            timeout=urllib3.Timeout(connect=10, read=30),
        )

    def _kept(self, name: str, fetch) -> Path:
        path = self.folder / name
        with self._lock:
            mine = self._fetching.setdefault(name, Lock())
        with mine:  # others that want the same file wait for it
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_name(path.name + ".partial")
                partial.write_bytes(fetch())
                partial.rename(path)
        return path

    def has_labels(self, clip: str) -> bool:
        """There are videos of some clips that have no labels."""
        reply = self._http.request("HEAD", f"{ROOT}/all_object_info/{clip}.tar", redirect=False)
        if reply.status not in (200, 302, 307, 404):
            raise OSError(f"all_object_info/{clip}.tar: the server answered {reply.status}")
        return reply.status != 404

    def label(self, kind: str, clip: str) -> bytes:
        def fetch() -> bytes:
            reply = self._http.request("GET", f"{ROOT}/{kind}/{clip}.tar")
            if reply.status != 200:
                raise OSError(f"{kind}/{clip}.tar: the server answered {reply.status}")
            return reply.data

        return self._kept(f"{kind}/{clip}.tar", fetch).read_bytes()

    def forget(self, clip: str) -> None:
        """Deletes the labels of a clip, which take some 16 MB."""
        for kind in _LABELS:
            (self.folder / kind / f"{clip}.tar").unlink(missing_ok=True)

    def scene(self, clip: str, chunk: int) -> Scene:
        with ThreadPoolExecutor(3) as pool:
            files = pool.map(lambda kind: self.label(kind, clip), _LABELS)
        return Scene(clip, chunk, *files)

    def videos(self, entries: Iterable[Entry], *, conditions: bool = False, threads: int = 8) -> dict[Video, Path]:
        """The videos of these entries of the index, as files."""
        entries = list(entries)
        archive = None
        folder = "condition" if conditions else "video"
        if any(not (self.folder / folder / Path(e.name).name).exists() for e in entries):
            archive = Archive(RemoteFile(CONDITIONS if conditions else VIDEOS), entries)

        def one(entry: Entry) -> tuple[Video, Path]:
            name = f"{folder}/{Path(entry.name).name}"
            return Video.named(entry.name), self._kept(name, lambda: archive.read(entry.name))

        with ThreadPoolExecutor(threads) as pool:
            return dict(pool.map(one, entries))
