"""Index an archive over HTTP and read every file back, for content gzip cannot shrink and content it can."""

import gzip
import http.server
import io
import random
import re
import tarfile
import threading
import zlib

import pytest

from worldgauge import _core
from worldgauge.archive import Archive, RemoteFile, build_index, load_index, save_index


def noise(size: int, seed: int) -> bytes:
    return random.Random(seed).randbytes(size)


def text(size: int, seed: int) -> bytes:
    words = [w.encode() for w in ["road", "car", "lane", "truck", "sign", "light", "person", "rain"]]
    return b" ".join(random.Random(seed).choices(words, k=size // 4))[:size]


def pack(files: dict[str, bytes], level: int = 6) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz", compresslevel=level, format=tarfile.GNU_FORMAT) as t:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            t.addfile(info, io.BytesIO(content))
    return out.getvalue()


@pytest.fixture
def serve():
    """Serves pieces of bytes the way a file server does, one URL each, answering range requests only."""
    servers = []

    def start(*parts: bytes) -> list[str]:
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_HEAD(self):
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):
                whole = parts[int(self.path[1:])]
                first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
                piece = whole[first : last + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {first}-{first + len(piece) - 1}/{len(whole)}")
                self.send_header("Content-Length", str(len(piece)))
                self.end_headers()
                self.wfile.write(piece)

            def log_message(self, *_):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return [f"http://127.0.0.1:{server.server_port}/{i}" for i in range(len(parts))]

    yield start
    for server in servers:
        server.shutdown()


def drawing(size: int, seed: int) -> bytes:
    """Mostly noise, with stretches that repeat: gzip saves a part of it, as with a video of a drawing."""
    r = random.Random(seed)
    out = bytearray()
    while len(out) < size:
        out += r.randbytes(r.randrange(2_000, 30_000))
        out += r.randbytes(r.randrange(8, 64)) * r.randrange(20, 80)
    return bytes(out[:size])


FILES = {
    make.__name__: {f"v/{i}.mp4": make(random.Random(i).randrange(200_000, 900_000), i) for i in range(24)}
    for make in (noise, drawing)
}
FILES["mixed"] = {
    f"v/{i}": (noise if i % 3 else drawing)(random.Random(i).choice([700, 40_000, 600_000]), i) for i in range(40)
}


@pytest.mark.parametrize("kind", FILES)
def test_every_file_is_found_and_read_back(serve, tmp_path, kind):
    files = FILES[kind]
    whole = pack(files)
    cut = len(whole) * 2 // 5  # the archive lies in two parts, as the real one does in 17
    file = RemoteFile(serve(whole[:cut], whole[cut:]), connections=8)
    entries = build_index(file, chains=4, threads=8)
    assert [e.name for e in entries] == list(files)
    save_index(entries, tmp_path / "index.csv.gz")
    archive = Archive(file, load_index(tmp_path / "index.csv.gz"))
    for name, content in files.items():
        assert archive.read(name) == content


@pytest.mark.parametrize("make", [noise, drawing])
@pytest.mark.parametrize("level", [1, 9])
def test_reading_starts_anywhere(make, level):
    files = {f"{i}": make(150_000, i) for i in range(8)}
    whole = pack(files, level)
    for start in range(1000, len(whole) * 3 // 4, len(whole) // 13):
        piece = whole[start:]
        for name, size, bit, skip, ahead in _core.scan(piece):
            assert size == len(files[name])
            if ahead > 100_000:  # what the file may copy from has been read by then
                assert _core.extract(piece, bit, skip, size) == files[name]


def test_a_known_block_is_taken_as_the_start():
    # gzip writes a short, repetitive end of a piece with its fixed codes. Such a block is easily mistaken for
    # noise, so the search passes over it, and what comes after must still be counted from it.
    first, second = noise(60_000, 1), noise(60_000, 2)
    whole = pack({"a": first, "b": second})
    [(*_, before), (*_, after)] = _core.scan(whole, 80)
    assert after - before == -(-len(first) // 512) * 512 + 512
    packer = zlib.compressobj(6, zlib.DEFLATED, -15, strategy=zlib.Z_FIXED)
    content = gzip.decompress(whole)
    fixed = packer.compress(content[:1024]) + packer.flush(zlib.Z_FULL_FLUSH)
    packer = zlib.compressobj(6, zlib.DEFLATED, -15)
    piece = fixed + packer.compress(content[1024:]) + packer.flush()
    assert _core.scan(piece, 0)[1][4] == after
    assert _core.scan(piece)[-1][4] < after


def test_a_repeat_of_a_repeat_is_followed_back(serve):
    # Every video starts with the same 200 bytes and says them again every 20 kB: each time gzip points back to
    # the last time, so what they are is only written once, at the very start.
    said = noise(200, 0)
    files = {f"v/{i}": b"".join(said + noise(20_000, 100 * i + j) for j in range(30)) for i in range(5)}
    file = RemoteFile(serve(pack(files)), connections=8)
    archive = Archive(file, build_index(file, chains=2, threads=4))
    for name, content in files.items():
        assert archive.read(name) == content


def test_text_is_refused_rather_than_misread():
    # Words are copied from ever further back, so a file in the middle may not be readable without all before it.
    files = {f"{i}": text(400_000, i) for i in range(6)}
    whole = pack(files, 9)
    refused = 0
    for start in range(0, len(whole) * 3 // 4, len(whole) // 17):
        for name, size, bit, skip, _ in _core.scan(whole[start:]):
            try:
                assert _core.extract(whole[start:], bit, skip, size) == files[name]
            except _core.Unknown:
                refused += 1
    assert refused > 0


def test_noise_is_not_an_archive():
    assert _core.scan(noise(400_000, 1)) == []


def test_a_piece_that_ends_early_is_an_error():
    whole = pack({"a": noise(100_000, 1)})
    [(_, size, bit, skip, _)] = _core.scan(whole)
    with pytest.raises(RuntimeError, match="ends before"):
        _core.extract(whole[:50_000], bit, skip, size)
