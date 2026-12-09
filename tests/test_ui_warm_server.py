"""The studio keeps a native engine's server warm between jobs: it starts the server, lends it to the render process,
and keeps it for FOLIVOX_NATIVE_IDLE seconds after the job, so the next job with the same reader skips the load."""

import json
import os
import sys
import time
import wave
from pathlib import Path

import pytest

from folivox import config
from folivox.book import Book
from folivox.pipeline import RenderOptions
from folivox.tts import native
from folivox.tts import native_setup as ns
from folivox.ui.jobs import JobManager

FAKE = Path(__file__).with_name("native_fakes.py")


@pytest.fixture
def fake_server(tmp_path, monkeypatch):
    """A native runtime whose server only this test process can start: the render process finds a file that does not
    run, so its fragment is read only through a server the studio lends it."""
    srv, model = tmp_path / "audiocpp_server", tmp_path / "m.gguf"
    srv.write_bytes(b"x")
    model.write_bytes(b"x")
    for k in ("FOLIVOX_RUNTIME", ns.BACKEND_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FOLIVOX_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv(ns.DIR_ENV, str(tmp_path / "native"))
    monkeypatch.setenv(ns.SERVER_ENV, str(srv))
    monkeypatch.setenv(ns.BACKEND_ENV, "cpu")  # the fakes are a CPU server
    monkeypatch.setenv(ns.MODEL_ENV, str(model))
    monkeypatch.setattr(native, "server_command", lambda server: [sys.executable, str(FAKE)])
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "requests.jsonl"))
    ref = tmp_path / "ref.wav"
    with wave.open(str(ref), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\0\0" * 24000 * 6)
    monkeypatch.setenv("FAKE_REF", str(ref))
    config.load.cache_clear()
    yield tmp_path
    native.shutdown_all()
    config.load.cache_clear()


def run(m: JobManager, tmp_path: Path, tts: str = "cosyvoice3"):
    job = m.start("render", "b", Book(title="t"), RenderOptions(output=tmp_path / "x.m4b", tts=tts, runtime="native"))
    deadline = time.time() + 60
    while job.state == "running" and time.time() < deadline:
        time.sleep(0.05)
    assert job.state == "done", job.error
    return job


def requests(tmp_path: Path) -> list[dict]:
    p = tmp_path / "requests.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def request_pids(tmp_path: Path) -> list[int]:
    return [r["pid"] for r in requests(tmp_path)]


def warm() -> list[native.Server]:
    return [s for s in native._servers.values() if s.alive()]


def test_the_next_job_with_the_same_reader_uses_the_warm_server(fake_server):
    m = JobManager(process_target="render_fakes:native")
    run(m, fake_server)
    (server,) = warm()  # the render process has ended; its server has not
    assert server.users == 0  # given back before the job reported its end
    run(m, fake_server)
    # both jobs read on the one server, loaded once (by its port: on Windows proc.pid can be a launcher's)
    assert [r["port"] for r in requests(fake_server)] == [server.port] * 2
    assert len(set(request_pids(fake_server))) == 1


def test_a_job_with_another_reader_stops_the_warm_server_first(fake_server):
    m = JobManager(process_target="render_fakes:native")
    run(m, fake_server)
    (server,) = warm()
    m._target = "render_fakes:ok"  # an online reader: the warm server would only hold memory
    run(m, fake_server, tts="elevenlabs")
    assert not server.alive() and warm() == []


def test_with_no_idle_time_the_server_stops_when_the_job_ends(fake_server, monkeypatch):
    monkeypatch.setattr(native, "IDLE_SECONDS", 0.0)  # FOLIVOX_NATIVE_IDLE=0
    run(JobManager(process_target="render_fakes:native"), fake_server)
    assert len(request_pids(fake_server)) == 1 and warm() == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_a_warm_server_that_died_between_jobs_is_started_again(fake_server):
    import signal

    m = JobManager(process_target="render_fakes:native")
    run(m, fake_server)
    (server,) = warm()
    first = server.proc.pid
    os.kill(first, signal.SIGKILL)
    server.proc.wait(10)
    run(m, fake_server)
    pids = request_pids(fake_server)
    assert pids[0] == first and pids[1] != first and pids[1] == warm()[0].proc.pid
