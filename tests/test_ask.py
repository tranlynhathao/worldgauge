"""Asking a model about sheets, with a server on this machine in place of it."""

import base64
import json
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread

import pytest

from worldgauge import ask, cli, readers

ROW = {
    "set": "people",
    "clip": "a_1_2",
    "chunk": 0,
    "weather": "Snowy",
    "object": "7",
    "frames": [0, 24, 48, 72, 96, 120],
}


class Server(ThreadingHTTPServer):
    """Answers with what `answers(sheet, how often it was asked about it before)` says: a status and a text."""

    def __init__(self, answers):
        self.answers, self.asked, self.lock = answers, [], Lock()
        super().__init__(("127.0.0.1", 0), Handler)
        Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text, picture = body["messages"][0]["content"]
        sheet = base64.b64decode(picture["image_url"]["url"].removeprefix("data:image/jpeg;base64,"))
        with self.server.lock:
            before = sum(s == sheet for s, *_ in self.server.asked)
            self.server.asked.append((sheet, self.path, dict(self.headers), body, text["text"]))
        status, words = self.server.answers(sheet, before)
        reply = json.dumps(
            {"choices": [{"message": {"content": words}}]} if status == 200 else {"error": words}
        ).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *_):
        pass


@pytest.fixture
def serve():
    servers = []

    def start(answers) -> Server:
        servers.append(Server(answers))
        return servers[-1]

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("reply", "words"),
    [
        ("no no beside yes no unsure", "no no beside yes no unsure"),
        ("No, no, beside, YES, no, unsure.", "no no beside yes no unsure"),
        ("1: no\n2: no\n3: beside\n4: yes\n5: no\n6: unsure", "no no beside yes no unsure"),
        ("<think>yes yes yes yes yes yes</think>\n\nno no no no no no", "no no no no no no"),
        ("The upper row is empty.\nno no no yes yes no\n", "no no no yes yes no"),
        ("no no no no no", None),
        ("no no no no no no no", None),
        ("There is no person in any of the six cells.", None),
        ("no no no maybe no no", None),
        ("", None),
    ],
)
def test_only_six_answers_in_the_form_asked_for_count(reply, words):
    assert ask.told(reply) == (words and words.split())


def test_the_model_gets_the_sheet_and_the_question_and_nothing_else(serve):
    server = serve(lambda sheet, before: (200, "no no no yes yes yes"))
    reader = ask.Reader(server.url + "/", "some-model", key="secret", extra={"temperature": 0})
    assert reader(b"picture") == ["no"] * 3 + ["yes"] * 3
    [(sheet, path, headers, body, text)] = server.asked
    assert (sheet, path) == (b"picture", "/v1/chat/completions")
    assert headers["Authorization"] == "Bearer secret"
    assert body.keys() == {"model", "messages", "temperature"} and body["model"] == "some-model"
    assert text == ask.question() != ask.question(vehicles=True)
    for hint in ("weather", "missing", "label", "generated", "Cosmos"):
        assert hint not in ask.question() + ask.question(vehicles=True)
    assert set(ask.WORDS) <= set(text.split())


def test_it_is_asked_again_when_the_reply_has_another_form(serve):
    server = serve(lambda sheet, before: (200, "I see nobody." if before < 2 else "no no no no no no"))
    assert ask.Reader(server.url, "m")(b"picture") == ["no"] * 6
    talks = [body["messages"] for _, _, _, body, _ in server.asked]
    assert [[m["role"] for m in talk] for talk in talks] == [
        ["user"],
        ["user", "assistant", "user"],
        ["user", "assistant", "user", "assistant", "user"],
    ]
    assert talks[1][1]["content"] == "I see nobody." and all(word in talks[1][2]["content"] for word in ask.WORDS)
    never = serve(lambda sheet, before: (200, "I see nobody."))
    assert ask.Reader(never.url, "m")(b"picture") is None
    assert len(never.asked) == 3


def test_a_busy_server_is_asked_again_and_a_refusal_is_told(serve):
    busy = serve(lambda sheet, before: (503, "loading") if before < 1 else (200, "no no no no no no"))
    assert ask.Reader(busy.url, "m")(b"picture") == ["no"] * 6
    wrong = serve(lambda sheet, before: (400, "this model takes no pictures"))
    with pytest.raises(OSError, match=r"400.*takes no pictures"):
        ask.Reader(wrong.url, "m")(b"picture")
    assert len(wrong.asked) == 1


def test_the_command_goes_on_where_it_stopped_and_several_readers_are_joined(serve, monkeypatch, tmp_path):
    rows = [
        {"file": f"{s}/{i}.jpg"} | ROW | {"set": s, "object": str(i)}
        for s in ("people", "vehicles")
        for i in range(5)
    ]
    for r in rows:
        (tmp_path / r["file"]).parent.mkdir(exist_ok=True)
        (tmp_path / r["file"]).write_bytes(r["file"].encode())
    (tmp_path / "key.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def run(url: str, name: str) -> None:
        said = ["--sheets", str(tmp_path), "--url", url, "--model", name, "--out", str(tmp_path / f"{name}.jsonl")]
        monkeypatch.setattr("sys.argv", ["worldgauge", "ask", *said])
        cli.main()

    first = serve(lambda sheet, before: (200, "no idea" if sheet == b"people/3.jpg" else "no no no no no no"))
    with pytest.raises(SystemExit, match=r"no answer in the form asked for to\npeople/3\.jpg$"):
        run(first.url, "one")
    again = serve(lambda sheet, before: (200, "yes yes yes yes yes yes"))
    run(again.url, "one")
    assert [s for s, *_ in again.asked] == [b"people/3.jpg"]
    run(again.url, "two")
    texts = Counter((sheet.split(b"/")[0], text) for sheet, *_, text in again.asked)
    assert texts == {(b"people", ask.question()): 6, (b"vehicles", ask.question(vehicles=True)): 5}

    both = readers.together(json.loads(x) for n in ("one", "two") for x in (tmp_path / f"{n}.jsonl").open())
    assert len(both) == 10 and all(r["said"].keys() == {"one", "two"} for r in both)
    assert {r["object"]: r["said"]["one"][0] for r in both if r["set"] == "people"} == dict.fromkeys(
        "0124", "no"
    ) | {"3": "yes"}
    assert "file" not in both[0]
