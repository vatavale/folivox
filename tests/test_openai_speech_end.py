"""OpenAI's speech models shut down on January 6, 2027: no list offers them from that day on, naming the engine gives an
explanation, and fragments paid for before it can still become a file."""
import json
from datetime import date

import pytest
from test_cloud import Fake, ok, wav_bytes
from typer.testing import CliRunner

from folivox import providers
from folivox.cli import app as cli
from folivox.journal import Journal
from folivox.pipeline import Cancelled, Events, RenderOptions, render, spare_kept_render
from folivox.providers import OPENAI_SPEECH_END, ProviderError
from folivox.tts import ENGINES
from folivox.voicegen import GENERATORS, Job
from folivox.voicegen.cloud import CloudError, Response, cloud_providers
from folivox.voicegen.cloud_apis import OpenAIVoice


@pytest.fixture
def ended(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(providers, "today", lambda: OPENAI_SPEECH_END)


def test_the_day_before_it_still_works_and_the_price_note_warns(monkeypatch):
    monkeypatch.setattr(providers, "today", lambda: date(2027, 1, 5))
    assert "openai" in ENGINES.names() and "openai" in GENERATORS.names() and "openai" in cloud_providers()
    assert "January 6, 2027" in OpenAIVoice.price_note


def test_no_list_offers_it_afterwards(ended):
    assert "openai" not in ENGINES.names() and "openai" not in GENERATORS.names()
    assert "openai" not in cloud_providers() and "gemini" in cloud_providers()
    out = CliRunner().invoke(cli, ["providers"], env={"COLUMNS": "200"}).output
    assert "gpt-4o-mini-tts" not in out and "OpenAI TTS" not in out
    assert "OpenAI-compatible" in out  # markup and speech recognition are other services


def test_naming_it_explains_and_needs_no_key(ended, tmp_path):
    with pytest.raises(ProviderError, match="shut down.*gemini"):
        GENERATORS.create("openai")
    (tmp_path / "b.txt").write_text("A calm morning by the lake.", encoding="utf-8")
    for args in (["render", str(tmp_path / "b.txt"), "--tts", "openai", "--yes"], ["tts-voices", "openai"],
                 ["voices", "speakers", "-g", "openai"]):
        r = CliRunner().invoke(cli, args, env={"COLUMNS": "400"})
        assert r.exit_code == 1 and "OpenAI shut down its speech models" in r.output, args
        assert "Paid cloud engine" not in r.output


def test_a_render_running_past_the_end_goes_on_until_openai_refuses(ended):
    err = {"error": {"message": "The model `tts-1` has been deprecated", "code": "model_not_found"}}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(providers, "today", lambda: date(2027, 1, 5))
        gen = OpenAIVoice(api_key="k", transport=Fake(ok(wav_bytes()), Response(404, json.dumps(err).encode(), {})),
                          model="tts-1")
    job = Job(text="Hi.", lang="en", speaker="alloy")
    assert gen.synth(job)
    with pytest.raises(CloudError, match="OpenAI shut down its speech models"):
        gen.synth(job)


class StopAfter(Events):
    """Cancels the render once ``n`` fragments are done (None: never)."""

    def __init__(self, n=None):
        self.n, self.done = n, 0

    def cancelled(self):
        return self.n is not None and self.done >= self.n

    def chunk_done(self, *a, **kw):
        self.done += 1


def _start_before_the_end(tmp_path, monkeypatch, stop_after):
    """A two-chapter render with OpenAI, stopped after ``stop_after`` fragments."""
    from folivox.voicegen import cloud

    p = tmp_path / "two.fb2"
    one, two = ("".join(f"<p>The {what} was quiet on day {i}.</p>" for i in range(3)) for what in ("lake", "road"))
    p.write_text('<?xml version="1.0" encoding="utf-8"?><FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">'
                 '<description><title-info><book-title>Two</book-title><lang>en</lang></title-info></description><body>'
                 f"<section><title><p>One</p></title>{one}</section><section><title><p>Two</p></title>{two}</section>"
                 "</body></FictionBook>", encoding="utf-8")
    from folivox.readers import read_book

    sent = []

    def transport(method, url, headers, body, timeout):
        if method == "GET":
            return cloud.Response(200, b'{"data": [{"id": "gpt-4o-mini-tts"}]}', {})
        sent.append(body)
        return ok(wav_bytes())

    monkeypatch.setattr(cloud, "urllib_transport", transport)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    opts = dict(output=tmp_path / "o.m4b", tts="openai", tts_voice="coral", qa=False, lang="en", max_chars=60,
                tts_parallel=1)
    b = read_book(p)
    try:
        render(b, RenderOptions(**opts, accept_cloud=True), StopAfter(stop_after))
    except Cancelled:
        pass
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr(providers, "today", lambda: OPENAI_SPEECH_END)
    sent.clear()
    return b, opts, sent


def test_a_finished_book_is_still_written(tmp_path, monkeypatch):
    b, opts, sent = _start_before_the_end(tmp_path, monkeypatch, None)
    (tmp_path / "o.m4b").unlink()
    # another voice or text setting does not matter: the file comes from the journal
    assert render(b, RenderOptions(**{**opts, "tts_voice": "nova", "max_chars": 300})) == tmp_path / "o.m4b"
    assert (tmp_path / "o.m4b").is_file() and not sent


def test_a_half_finished_book_is_saved_beside_the_usual_output(tmp_path, monkeypatch):
    b, opts, sent = _start_before_the_end(tmp_path, monkeypatch, 5)
    (tmp_path / "o.m4b").write_bytes(b"an earlier complete book")
    assert render(b, RenderOptions(**opts)) == tmp_path / "o (finished chapters).m4b"
    assert (tmp_path / "o (finished chapters).m4b").is_file() and not sent
    assert (tmp_path / "o.m4b").read_bytes() == b"an earlier complete book"
    journal = Journal(tmp_path / "o.folivox")
    assert len(journal.pending()) == 3  # the journal is left as it was
    journal.close()


def test_no_finished_chapter_says_where_the_fragments_are(tmp_path, monkeypatch):
    b, opts, _ = _start_before_the_end(tmp_path, monkeypatch, 2)
    with pytest.raises(ProviderError, match="No chapter was finished.*o.folivox"):
        render(b, RenderOptions(**opts))


def test_another_engine_does_not_replace_the_kept_book(tmp_path, monkeypatch):
    _, opts, _ = _start_before_the_end(tmp_path, monkeypatch, None)
    o = RenderOptions(**{**opts, "tts": "gemini"})
    assert "openai" in spare_kept_render(o)
    assert o.output == tmp_path / "o (gemini).m4b" and o.resolved_work_dir() == tmp_path / "o (gemini).folivox"
    o = RenderOptions(**{**opts, "tts": "gemini"}, work_dir=tmp_path / "o.folivox")
    assert spare_kept_render(o) and o.resolved_work_dir() == tmp_path / "o.folivox (gemini)"
    monkeypatch.setattr(providers, "today", lambda: date(2026, 12, 29))  # also in the days before
    o = RenderOptions(**{**opts, "tts": "gemini"})
    assert spare_kept_render(o) and o.output == tmp_path / "o (gemini).m4b"
    o = RenderOptions(**opts)  # the same engine goes on where it stopped
    assert not spare_kept_render(o) and o.output == tmp_path / "o.m4b"


def test_a_damaged_fragment_costs_only_its_chapter(tmp_path, monkeypatch):
    b, opts, _ = _start_before_the_end(tmp_path, monkeypatch, None)
    (tmp_path / "o.m4b").unlink()
    journal = Journal(tmp_path / "o.folivox")
    bad = journal.audio_path(journal.chunks(1)[1].key)
    journal.close()
    bad.write_bytes(b"not audio")
    assert render(b, RenderOptions(**opts)) == tmp_path / "o (finished chapters).m4b"
    assert bad.exists() and not (tmp_path / "o.m4b").exists()


def test_studio_hides_it_and_says_why(ended, tmp_path, monkeypatch):
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient
    from test_ui import TOKEN, upload

    from folivox import config
    from folivox.ui.app import create_app

    monkeypatch.setenv("FOLIVOX_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(config, "keychain_get", lambda name: None)
    config.load.cache_clear()
    app = create_app(token=TOKEN, port=8765, data_dir=tmp_path / "ui")
    with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Folivox-Token": TOKEN}) as c:
        r = c.get("/api/tts/engines").json()
        assert "openai" not in {e["name"] for e in r["engines"]}
        assert r["gone"] == [{"name": "openai", "label": "OpenAI"}]
        assert "openai" not in {p["name"] for p in c.get("/api/gen/providers").json()["providers"]}
        kinds = c.get("/api/settings").json()["kinds"]
        assert "openai" not in {p["name"] for k in ("tts", "voicegen") for p in kinds[k]["providers"]}
        assert "openai" in {p["name"] for p in kinds["llm"]["providers"]}
        up = upload(c)
        job = c.post("/api/jobs", json={"kind": "preview", "book_id": up["book_id"], "acknowledged": True,
                                        "options": {"tts": "openai"}})
        assert job.status_code == 410 and "shut down" in job.json()["error"]


def test_studio_saves_the_finished_chapters(tmp_path, monkeypatch):
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient
    from test_ui import TOKEN, wait_done

    from folivox import config
    from folivox.ui.app import create_app

    monkeypatch.setenv("FOLIVOX_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(config, "keychain_get", lambda name: None)
    config.load.cache_clear()
    _start_before_the_end(tmp_path, monkeypatch, 5)
    app = create_app(token=TOKEN, port=8765, data_dir=tmp_path / "ui", render=render)
    with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Folivox-Token": TOKEN}) as c:
        up = c.post("/api/books", files={"file": ("o.fb2", (tmp_path / "two.fb2").read_bytes(), "text/xml")}).json()
        kept = c.get(f"/api/books/{up['book_id']}/kept", params={"output_dir": str(tmp_path)}).json()["kept"]
        assert kept == {"name": "openai", "label": "OpenAI"}
        elsewhere = c.get(f"/api/books/{up['book_id']}/kept", params={"output_dir": str(tmp_path / "x")}).json()
        assert elsewhere["kept"] is None
        r = c.post("/api/jobs", json={"kind": "render", "book_id": up["book_id"],
                                      "options": {"tts": "openai", "output_dir": str(tmp_path)}})
        assert r.status_code == 202, r.text
        assert wait_done(c, r.json()["id"])["state"] == "done"
    assert (tmp_path / "o (finished chapters).m4b").is_file()
