"""Asks a model that takes pictures what it sees on a sheet.

It is asked the way OpenAI's chat interface wants it. Most others understand that as well, among them those that
run on one's own machine (vLLM, SGLang, llama.cpp, Ollama). Every sheet is a conversation of its own, and nothing
in it says which video, what weather or which labels it is about.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Mapping

import urllib3

from worldgauge.sheets import STILLS

WORDS = ("yes", "beside", "no", "unsure")
_TRIES = 3
_TEXT = """\
The picture is a sheet of six numbered cells: 1, 2, 3 in the upper row, 4, 5, 6 in the lower row. The cells are \
enlarged stills from street videos, many of them blurred or dark. In every cell four magenta corners mark one \
place, about as large as {size}. In some cells {there}, in others {empty}.

Look at every cell by itself and say what is at the marked place:

yes      {yes}
beside   {beside}, closer than the width of the marked place.
no       {no}
unsure   you cannot tell.

Answer with one line and nothing else: the six answers in the order of the cells, separated by spaces. Example:
no no beside yes no unsure
"""
_AGAIN = (
    "That is not the form asked for. Answer with one line and nothing else: six words separated by spaces, one "
    "for each cell in their order, and each of them yes, beside, no or unsure."
)
_PEOPLE = {
    "size": "a standing person",
    "there": "somebody is there",
    "empty": "nobody is",
    "yes": "a person is there (on foot, sitting, or on a bicycle), with most of the body inside the four corners. "
    "A blurred figure with the shape of a person counts as a person.",
    "beside": "nobody is inside the corners, but a person of about that size is next to them",
    "no": "nobody is inside or next to the corners. Posts, signs, bushes, cars, shadows and reflections are not "
    "people.",
}
_VEHICLES = {
    "size": "a car or a truck seen from there",
    "there": "a vehicle is there",
    "empty": "none is",
    "yes": "a motor vehicle is there, with most of its body inside the four corners. A blurred or dark shape with "
    "the form of a vehicle counts as one.",
    "beside": "no vehicle is inside the corners, but one of about that size is next to them",
    "no": "no vehicle is inside or next to the corners. Houses, bushes, people, shadows and reflections are not "
    "vehicles.",
}


def question(*, vehicles: bool = False) -> str:
    return _TEXT.format(**(_VEHICLES if vehicles else _PEOPLE))


def told(reply: str) -> list[str] | None:
    """The six answers in a reply, or None if it does not give exactly six. Some models think aloud before."""
    said = reply.rsplit("</think>", 1)[-1].lower()
    for part in (said, *reversed(said.splitlines())):
        words = re.findall(r"[^\W\d_]+", part)
        if len(words) == STILLS and {*words} <= {*WORDS}:
            return words
    return None


class Reader:
    """A model behind an address such as `http://localhost:8000/v1`. `extra` goes into every request, for what only
    some of them know, like `{"temperature": 0}`."""

    def __init__(self, url: str, model: str, *, key: str | None = None, extra: Mapping | None = None):
        self.url, self.model, self.extra = url.rstrip("/"), model, dict(extra or {})
        self._headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._http = urllib3.PoolManager(
            maxsize=32,
            retries=urllib3.Retry(
                total=6,
                backoff_factor=1,
                status_forcelist=(429, 500, 502, 503, 529),
                allowed_methods=None,
                raise_on_status=False,
            ),
            timeout=urllib3.Timeout(connect=10, read=900),
        )

    def __call__(self, sheet: bytes, *, vehicles: bool = False) -> list[str] | None:
        """What it says of the six stills on a sheet (a JPEG), or None if no reply was in the form asked for."""
        picture = "data:image/jpeg;base64," + base64.b64encode(sheet).decode()
        content = [
            {"type": "text", "text": question(vehicles=vehicles)},
            {"type": "image_url", "image_url": {"url": picture}},
        ]
        talk = [{"role": "user", "content": content}]
        for _ in range(_TRIES):
            asked = {"model": self.model, "messages": talk} | self.extra
            reply = self._http.request(
                "POST", f"{self.url}/chat/completions", json=asked, headers=self._headers, redirect=False
            )
            if reply.status != 200:
                why = reply.data[:300].decode(errors="replace")
                raise OSError(f"{self.url}: the server answered {reply.status}: {why}")
            said = reply.json()["choices"][0]["message"]["content"] or ""
            if words := told(said):
                return words
            if said:  # many models say the same again to the same question
                talk += [{"role": "assistant", "content": said[-300:]}, {"role": "user", "content": _AGAIN}]
        return None
