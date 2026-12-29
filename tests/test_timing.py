"""Stage timings: every render records where its time went (folivox.timing), in its journal and for the studio."""

from __future__ import annotations

import shutil
import threading
import time
import wave

import numpy as np
import pytest

from folivox import config, pipeline, timing
from folivox import voices as catalog
from folivox.book import Block, BlockKind, Book, Section
from folivox.journal import Journal
from folivox.pipeline import Events, RenderOptions, render
from folivox.qa import asr as asr_mod
from folivox.tts.base import TTSEngine

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is needed to build the audiobook")

ONE = "Anna said hello to everyone in the room. Then the door closed behind her."
TWO = "The second chapter is short. It ends here."


@pytest.fixture(autouse=True)
def private(tmp_path, monkeypatch):
    monkeypatch.setenv("FOLIVOX_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.delenv("FOLIVOX_WORK_DIR", raising=False)
    monkeypatch.delenv("FOLIVOX_CHAPTER_OUTBOX", raising=False)
    monkeypatch.setattr(catalog, "user_voices_dir", lambda: tmp_path / "voices")
    config.load.cache_clear()
    yield
    config.load.cache_clear()


class Speaker(TTSEngine):
    """A local engine that reads each character as 60 ms of tone and takes 10 ms per fragment."""

    name = "tone"

    def synthesize_audio(self, text, voice, seed, speed):
        time.sleep(0.01)
        n = int(len(text) * 0.06 * self.sample_rate)
        return (0.3 * np.sin(np.arange(n) / 5)).astype(np.float32), 0.01


class Listener:
    """Hears nothing in a fragment's first take and the text itself in every later one; 20 ms per take."""

    def __init__(self):
        self.heard: dict[str, int] = {}
        self.calls = 0
        self.source = ""

    def transcribe(self, audio, sr, **kw):
        time.sleep(0.02)
        self.calls += 1
        n = self.heard[self.source] = self.heard.get(self.source, 0) + 1
        return "" if n == 1 else self.source

    def transcribe_file(self, path):
        return "Hello there."


class Watch(Events):
    def __init__(self, listener):
        self.listener, self.got = listener, []

    def chunk_started(self, chunk):
        self.listener.source = chunk.source

    def timings(self, summary):
        self.got.append(summary)


def write_wav(path, seconds=8.0, sr=16000):
    pcm = (3000 * np.sin(np.linspace(0, 3000, int(sr * seconds)))).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def book():
    return Book(title="The Book", authors=["Ann Writer"], lang="en",
                sections=[Section(title="One", blocks=[Block(BlockKind.PARAGRAPH, ONE)]),
                          Section(title="Two", blocks=[Block(BlockKind.PARAGRAPH, TWO)])])


@pytest.fixture
def setup(tmp_path, monkeypatch):
    listener = Listener()
    monkeypatch.setattr(pipeline, "load_engine", lambda opts, events: Speaker())
    monkeypatch.setattr(asr_mod.ASR_PROVIDERS, "create", lambda *a, **k: listener)
    opts = RenderOptions(output=tmp_path / "out" / "The Book.m4b", tts="cosyvoice3", qa=True, max_takes=3,
                         voice_wav=write_wav(tmp_path / "main.wav"), voice_text="Hello there.", stress="none",
                         work_dir=tmp_path / "work")
    return opts, listener


@needs_ffmpeg
def test_a_render_records_where_its_time_went(setup):
    opts, listener = setup
    watch = Watch(listener)
    render(book(), opts, watch)

    journal = Journal(opts.work_dir)
    runs = journal.runs()
    assert [(r["kind"], r["state"]) for r in runs] == [("render", "done")]
    t = runs[0]["timings"]
    assert watch.got == [t]  # the caller gets the same summary, once
    fragments = len(journal.chunks())
    assert t["fragments"] == fragments >= 2
    assert t["takes"] == listener.calls == 2 * fragments  # every first take failed QA and was taken again
    stages = t["stages"]
    for name in ("setup", "plan", "model_load", "synth", "qa", "save", "loudness", "mux"):
        assert name in stages, name
    assert stages["qa"] >= 0.02 * listener.calls
    assert stages["synth"] >= 0.01 * listener.calls
    assert t["retake_seconds"] >= 0.03 * fragments  # the second takes: synthesis and QA
    assert t["per_fragment"]["qa"]["mean"] >= 0.04
    assert t["audio"] > 0 and t["rtf"] == pytest.approx(t["wall"] / t["audio"], rel=0.01)
    assert sum(stages.values()) + t["idle"] >= t["wall"] - 0.01  # every second is a stage or idle
    assert t["idle"] < t["wall"] * 0.5

    # each fragment's own synthesis and QA seconds are kept beside its take
    take = journal.take(journal.chunks()[0].key)
    assert take.qa_seconds >= 0.04 and take.tts_seconds >= 0.02
    journal.close()


@needs_ffmpeg
def test_a_stopped_render_is_recorded_as_cancelled(setup):
    opts, listener = setup

    class Stop(Watch):
        def cancelled(self):
            return bool(listener.calls)

    watch = Stop(listener)
    with pytest.raises(pipeline.Cancelled):
        render(book(), opts, watch)
    runs = Journal(opts.work_dir).runs()
    assert [(r["kind"], r["state"]) for r in runs] == [("render", "cancelled")]
    assert runs[0]["timings"]["fragments"] == 1
    assert len(watch.got) == 1


def test_a_render_process_reports_its_start_up_and_logs_one_line(tmp_path, monkeypatch):
    from folivox import diag
    from folivox.ui.jobs import JobManager

    logged = []
    monkeypatch.setattr(diag, "event", lambda msg, **fields: logged.append((msg, fields)))
    m = JobManager(process_target="render_fakes:timed")
    job = m.start("render", "b", Book(title="t"), RenderOptions(output=tmp_path / "x.m4b"))
    deadline = time.time() + 60
    while job.state == "running" and time.time() < deadline:
        time.sleep(0.05)
    assert job.state == "done"
    b = job.breakdown()
    assert 0 < b["spawn"] < 60  # the child's interpreter and imports, before the render's first line
    assert "started" not in b and job.summary()["timings"] == b
    lines = [f for msg, f in logged if msg == "job timings"]
    assert len(lines) == 1 and lines[0]["job"] == job.id and lines[0]["summary"].startswith("wall 0.0 s · spawn ")


def test_idle_is_the_wall_time_no_stage_covered_and_overlaps_count_once():
    now = [0.0]
    t = timing.Timings(clock=lambda: now[0])
    t.add("synth", 1.0, 4.0)
    t.add("loudness", 3.0, 5.0)  # two stages at once (marked from two threads) count once
    t.add("qa", 6.0, 7.0)
    now[0] = 10.0
    t.stop()
    s = t.summary()
    assert s["wall"] == 10.0
    assert s["stages"] == {"synth": 3.0, "qa": 1.0, "loudness": 2.0}
    assert s["idle"] == 5.0  # 0-1, 5-6, 7-10


def test_stages_from_several_threads_add_up():
    with timing.run() as t:
        def work():
            for _ in range(200):
                with timing.stage("encode"):
                    pass

        threads = [threading.Thread(target=work) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    assert t.counts["encode"] == 800
    with timing.stage("encode"):  # outside a run: nothing recorded, nothing raised
        pass
    assert t.counts["encode"] == 800 and timing.current() is None


def test_the_log_line_names_the_stages_that_took_time():
    line = timing.line({"wall": 338.04, "spawn": 3.1, "idle": 2.3, "fragments": 129, "takes": 131,
                        "rtf": 0.1883, "stages": {"model_load": 5.2, "synth": 257.0, "qa": 30.1, "post": 0.01}})
    assert line == ("wall 338.0 s · spawn 3.1 · model 5.2 · synth 257.0 · qa 30.1 · idle 2.3 · "
                    "129 fragments, 131 takes · RTF 0.188")


@needs_ffmpeg
def test_a_render_shows_the_recognisers_notice(setup):
    opts, listener = setup
    listener.notice = "OpenAI shuts down the speech recognition model whisper-1"
    warnings = []
    watch = Watch(listener)
    watch.warning = warnings.append
    render(book(), opts, watch)
    assert warnings.count(listener.notice) == 1
