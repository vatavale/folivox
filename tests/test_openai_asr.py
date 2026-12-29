"""The optional OpenAI speech recognition: a fake server, no network, no keys."""
import email
import io
import json
import urllib.error
from datetime import date

import numpy as np
import pytest

from folivox import providers
from folivox.qa import asr as asr_mod
from folivox.qa.asr import ASR_PROVIDERS, OPENAI_MODEL_ENDS, ASRUnavailable, OpenAIASR

AUDIO = np.zeros(1600, dtype="float32")


@pytest.fixture(autouse=True)
def _setup(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("FOLIVOX_CONFIG", str(tmp_path / "config.toml"))


@pytest.fixture
def server(monkeypatch):
    """Records (url, form fields without the file); ``answers`` are errors (status, message) to give first."""
    calls, answers = [], []

    def urlopen(req, timeout):
        head = f"Content-Type: {req.headers['Content-type']}\r\n\r\n".encode()
        parts = email.message_from_bytes(head + req.data).get_payload()
        form = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True) for p in parts}
        assert form.pop("file").startswith(b"RIFF")
        calls.append((req.full_url, {k: v.decode() for k, v in form.items()}))
        if answers:
            status, message = answers.pop(0)
            body = io.BytesIO(json.dumps({"error": {"message": message}}).encode())
            raise urllib.error.HTTPError(req.full_url, status, "Bad Request", {}, body)
        return io.BytesIO(b'{"text": " Hello. ", "languages": [{"code": "en"}]}')

    monkeypatch.setattr(asr_mod.urllib.request, "urlopen", urlopen)
    return calls, answers


def test_default_model_and_its_fields(server):
    a = OpenAIASR("en")
    assert a.transcribe(AUDIO, 16000, prompt="Names: Ahab") == "Hello."
    assert a.notice == "" and a.model not in OPENAI_MODEL_ENDS
    assert server[0] == [("https://api.openai.com/v1/audio/transcriptions",
                          {"model": "gpt-transcribe", "response_format": "json", "prompt": "Names: Ahab",
                           "languages[]": "en"})]


def test_a_language_the_model_refuses_is_left_to_detection(server):
    calls, answers = server
    answers.append((400, "Unsupported language: lv"))
    a = OpenAIASR("lv")
    assert a.transcribe(AUDIO, 16000) == a.transcribe(AUDIO, 16000) == "Hello."
    assert [f.get("languages[]") for _, f in calls] == ["lv", None, None]  # refused once, not asked again
    a.transcribe(AUDIO, 16000, language="en")
    assert calls[-1][1]["languages[]"] == "en"


def test_other_errors_carry_the_servers_words_and_are_not_repeated(server):
    calls, answers = server
    answers.append((429, "You exceeded your current quota"))
    with pytest.raises(RuntimeError, match="HTTP 429, You exceeded your current quota"):
        OpenAIASR("en").transcribe(AUDIO, 16000)
    assert len(calls) == 1


@pytest.mark.parametrize("model", OPENAI_MODEL_ENDS)
@pytest.mark.parametrize("url", ["https://api.openai.com/v1/", "https://eu.api.openai.com/v1"])
def test_a_retiring_model_warns_then_is_refused(model, url, server, monkeypatch):
    a = OpenAIASR("en", model=model, base_url=url)
    assert model in a.notice and "2027" in a.notice and 'model = "gpt-transcribe"' in a.notice
    a.transcribe(AUDIO, 16000)  # still works, with the field it knows
    assert server[0][0][1]["language"] == "en" and "languages[]" not in server[0][0][1]
    monkeypatch.setattr(providers, "today", lambda: OPENAI_MODEL_ENDS[model])
    with pytest.raises(ASRUnavailable, match=f"shut down the speech recognition model {model} on .*gpt-transcribe"):
        OpenAIASR("en", model=model, base_url=url)


def test_the_model_pinned_in_the_config_is_checked(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text('[asr.openai]\nmodel = "whisper-1"\n', encoding="utf-8")
    assert "February 26, 2027" in ASR_PROVIDERS.create("openai", language="en").notice
    monkeypatch.setattr(providers, "today", lambda: date(2027, 2, 26))
    with pytest.raises(ASRUnavailable, match="whisper-1"):
        ASR_PROVIDERS.create("openai", language="en")


@pytest.mark.parametrize(("model", "sent"), [("whisper-1", "whisper-1"), (None, "gpt-4o-transcribe")])
def test_another_server_is_asked_as_before(model, sent, server, monkeypatch):
    monkeypatch.setattr(providers, "today", lambda: date(2028, 1, 1))
    a = OpenAIASR("en", model=model, base_url="http://localhost:8000/v1")
    a.transcribe(AUDIO, 16000)
    assert a.notice == ""
    assert server[0] == [("http://localhost:8000/v1/audio/transcriptions",
                          {"model": sent, "response_format": "json", "language": "en"})]
