"""Expression tags suggested in the studio, through the automatic markup's own route."""
from __future__ import annotations

import json
import time

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
from starlette.testclient import TestClient  # noqa: E402

from folivox import config  # noqa: E402
from folivox.ui.app import create_app  # noqa: E402

TOKEN = "t0ken"
ANGRY = '"I\'m not a serpent!" said Alice indignantly. "Let me alone!"'
FUN = '"Come, we shall have some fun now!" thought Alice.'
TALE = ("Chapter 1\n\nAlice was beginning to get very tired of sitting by her sister on the bank.\n\n" + ANGRY +
        "\n\n" + FUN + "\n\nThe Pigeon said nothing more.\n")


class ModelSays:
    """A markup language model: every window gets the same answer."""

    def __init__(self, reply: dict):
        self.reply, self.prompts = json.dumps(reply), []

    def complete(self, prompt, system=None, temperature=0.3):
        self.prompts.append(prompt)
        return self.reply

    complete_json = complete


@pytest.fixture
def classic(tmp_path, monkeypatch):
    monkeypatch.setenv("FOLIVOX_CONFIG", str(tmp_path / "config.toml"))
    config.load.cache_clear()
    holder = {"llm": None, "asked": []}

    def llm(name):
        holder["asked"].append(name)
        return holder["llm"]

    app = create_app(token=TOKEN, port=8765, data_dir=tmp_path / "ui", render=lambda b, o, e: o.output,
                     services={"llm": llm})
    c = TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Folivox-Token": TOKEN})
    c.holder, c.data_dir = holder, tmp_path / "ui"
    yield c
    config.load.cache_clear()


def wait(c, bid):
    for _ in range(200):
        st = c.get(f"/api/books/{bid}/llm/status").json()
        if st["state"] != "running":
            return st
        time.sleep(0.05)
    raise AssertionError("the task did not finish")


def test_rules_and_the_model_suggest_tags_through_the_markup_route_and_change_no_audio(classic):
    bid = classic.post("/api/books", files={"file": ("tale.txt", TALE.encode(), "text/plain")}).json()["book_id"]
    blocks = classic.get(f"/api/books/{bid}/text?chapter=0").json()["blocks"]
    angry = next(x["b"] for x in blocks if x["text"] == ANGRY)
    fun = next(x["b"] for x in blocks if x["text"] == FUN)
    classic.holder["llm"] = ModelSays({"tags": {str(fun): {"tag": "excited", "before": "Come"}}})
    r = classic.post(f"/api/books/{bid}/llm/start", json={"task": "tags", "llm": "openrouter"})
    assert r.status_code == 202, r.text
    st = wait(classic, bid)
    assert st["state"] == "done" and st["stats"] == {"suggested": 2}, st
    assert classic.holder["asked"] == ["openrouter"]  # the provider the markup is asked with
    sent = "\n".join(classic.holder["llm"].prompts)
    assert "Let me alone" in sent and "very tired of sitting" not in sent  # only paragraphs with speech
    mk = classic.get(f"/api/books/{bid}/markup").json()
    ch = mk["chapters"]["0"]
    assert ch["marks"] == []  # nothing is read until a person accepts it
    assert ch["suggestions"] == [{"b": angry, "at": 1, "tag": "angry", "by": "rules", "why": "“indignantly”"},
                                 {"b": fun, "at": 1, "tag": "excited", "by": "model", "why": "before “Come”"}]
