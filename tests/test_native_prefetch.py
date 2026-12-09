"""Native engines send fragment N+1 to the server while the render thread checks fragment N with Whisper: the
request is stage 1 (prepare), run ahead by the pipeline's Prefetcher. Retakes, the journal and Stop work as before."""

import json
import time
import zlib

import pytest
from test_native import fake_engine, private  # noqa: F401 — the fake audio.cpp server and its settings

from folivox.journal import Journal
from folivox.pipeline import Cancelled, Events, RenderOptions, synthesize_pending
from folivox.text.chunk import Chunk
from folivox.tts import native

TEXTS = ["The fox saw the grapes hanging high.", "He jumped and missed them twice over.",
         "At last he walked away from the vine.", "Sour grapes, he said, and went home."]


def seed(key: str, attempt: int = 0) -> int:
    return zlib.crc32(key.encode()) + attempt * 7919


class Ears:
    """Whisper's stand-in: answers from a script (the text itself when none is left) and, while checking a take, waits
    up to ``wait`` seconds for the server to be asked for more than the takes checked so far (the next fragment),
    noting whether it was. The fake server logs a request as it arrives, so it may already be there."""

    def __init__(self, requests, answers=(), wait=1.5):
        self.requests, self.answers, self.wait, self.heard, self.ahead = requests, list(answers), wait, 0, []

    def transcribe(self, audio, sr, **_):
        checked = self.heard + 1  # this take included
        deadline = time.monotonic() + self.wait
        while len(self.requests()) <= checked and time.monotonic() < deadline:
            time.sleep(0.02)
        self.ahead.append(len(self.requests()) > checked)
        self.heard += 1
        return self.answers.pop(0) if self.answers else None


class StopAfter(Events):
    def __init__(self, n):
        self.n, self.done = n, 0

    def chunk_done(self, chunk, take, attempts):
        self.done += 1

    def cancelled(self):
        return self.done >= self.n


def journal(tmp_path, texts):
    j = Journal(tmp_path / "work")
    j.set_plan([("Fables", [Chunk(i, t, t, 0.2) for i, t in enumerate(texts)])], "voice", "settings")
    return j


def opts(tmp_path, **kw):
    return RenderOptions(output=tmp_path / "book.m4b", lang="en", qa_threshold=0.3, max_takes=2, **kw)


class Echo(Ears):
    """Hears each take as the text it was asked for, unless the script says otherwise."""

    def __init__(self, requests, order, answers=(), wait=1.5):
        super().__init__(requests, answers, wait)
        self.order = order

    def transcribe(self, audio, sr, **kw):
        text = self.order.pop(0)
        said = super().transcribe(audio, sr, **kw)
        return text if said is None else said


@pytest.fixture
def engine(fake_engine):  # noqa: F811
    eng = native.NativeCosyVoiceEngine()
    yield eng
    eng.close()


def asked(requests):
    return [(r["input"], r["seed"]) for r in requests()]


def test_the_next_fragment_is_synthesised_while_this_one_is_checked(engine, fake_engine, tmp_path):  # noqa: F811
    voice, requests = fake_engine
    j = journal(tmp_path, TEXTS)
    ears = Echo(requests, list(TEXTS))
    synthesize_pending(j, engine, voice, ears, opts(tmp_path), Events())
    assert ears.ahead == [True, True, True, False]  # the last fragment has nothing after it
    assert asked(requests) == [(t, seed(c.key)) for t, c in zip(TEXTS, j.chunks(), strict=True)]  # once each, in order
    assert j.pending() == []
    j.close()


def test_a_retake_of_one_fragment_while_the_next_is_in_flight_keeps_both(engine, fake_engine, tmp_path):  # noqa: F811
    voice, requests = fake_engine
    j = journal(tmp_path, TEXTS[:3])
    keys = [c.key for c in j.chunks()]
    # the first take of fragment 1 is heard wrong: it is taken again while fragment 2 is already at the server
    ears = Echo(requests, [TEXTS[0], TEXTS[0], TEXTS[1], TEXTS[2]], answers=["Nothing like it at all, no."])
    synthesize_pending(j, engine, voice, ears, opts(tmp_path), Events())
    assert asked(requests) == [(TEXTS[0], seed(keys[0])), (TEXTS[1], seed(keys[1])), (TEXTS[0], seed(keys[0], 1)),
                               (TEXTS[2], seed(keys[2]))]
    takes = [j.take(k) for k in keys]
    assert [t.takes for t in takes] == [2, 1, 1]
    assert takes[0].asr == TEXTS[0] and takes[1].asr == TEXTS[1]  # the retake is kept; fragment 2's early take too
    assert j.pending() == []
    j.close()


def test_stop_while_the_next_fragment_is_in_flight_keeps_only_what_was_checked(engine, fake_engine, tmp_path):  # noqa: F811
    voice, requests = fake_engine
    j = journal(tmp_path, TEXTS)
    keys = [c.key for c in j.chunks()]
    ears = Echo(requests, list(TEXTS))
    with pytest.raises(Cancelled):
        synthesize_pending(j, engine, voice, ears, opts(tmp_path), StopAfter(1))
    assert ears.ahead == [True]  # fragment 2 was at the server when Stop was seen
    assert asked(requests) == [(TEXTS[0], seed(keys[0])), (TEXTS[1], seed(keys[1]))]  # and nothing after it
    assert [c.key for c in j.pending()] == keys[1:]  # its unchecked take is not kept
    assert not any(p.name.endswith(".tmp.flac") for p in j.audio_dir.iterdir())

    # running again reads fragment 2 afresh, with the same seed, and finishes the chapter on the same server
    ears = Echo(requests, list(TEXTS[1:]))
    synthesize_pending(j, engine, voice, ears, opts(tmp_path), Events())
    assert asked(requests)[2:] == [(t, seed(k)) for t, k in zip(TEXTS[1:], keys[1:], strict=True)]
    assert j.pending() == [] and len({r["pid"] for r in requests()}) == 1
    j.close()


def test_a_native_s2_take_is_made_in_stage_one(fake_engine, tmp_path, monkeypatch):  # noqa: F811
    from pathlib import Path

    from folivox.tts import builds, fish, fish_setup, licences

    voice, requests = fake_engine
    monkeypatch.setattr(builds, "detect_hardware", lambda: builds.Hardware("linux", "x86_64", 64.0, 12.0))
    monkeypatch.setattr(fish_setup, "is_ready", lambda b: True)
    monkeypatch.setattr(licences, "require", lambda b: None)
    monkeypatch.setattr(fish, "to_reference_wav", lambda src, dst: Path(src))
    monkeypatch.setattr(builds, "weights_dir", lambda b: tmp_path / "w")
    s2 = fish.FishS2Engine(build="s2pro-native-q8", runtime="native")
    try:
        s2.start(voice)
        made, _ = s2.prepare("Stage one.", voice, 5)
        assert [r["input"] for r in requests()] == ["Stage one."]  # the request went out in prepare
        audio, _ = s2.finish(made, voice)
        assert len(audio) > 0 and json.dumps(requests()[0]["seed"]) == "5"
    finally:
        s2.close()
