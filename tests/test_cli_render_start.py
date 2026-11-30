"""folivox render starts straight away: the log line it writes first names the package versions without the full
diagnostic report, which imports torch, opens the GPU and runs the CUDA self-test (5 s measured, 2026-12-01)."""

import wave

import numpy as np
from typer.testing import CliRunner

from folivox import cli, diag, pipeline


def write_wav(path, seconds=8.0, sr=16000):
    pcm = (3000 * np.sin(np.linspace(0, 3000, int(sr * seconds)))).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def test_render_logs_versions_without_probing_the_hardware(tmp_path, monkeypatch):
    monkeypatch.setenv("FOLIVOX_CONFIG", str(tmp_path / "config.toml"))
    book = tmp_path / "Ann Writer - A Book.txt"
    book.write_text("Chapter 1\n\nA short line to read.\n", encoding="utf-8")
    probed, logged, rendered = [], [], []

    def probe(*a, **k):
        probed.append(1)
        return {}

    for name in ("hardware", "devices", "ffmpeg_info", "native_summary"):
        monkeypatch.setattr(diag, name, probe)
    monkeypatch.setattr(diag, "event", lambda msg, **f: logged.append((msg, f)))
    monkeypatch.setattr(pipeline, "render", lambda b, opts, events: rendered.append(opts) or opts.output)
    r = CliRunner().invoke(cli.app, ["render", str(book), "--voice", str(write_wav(tmp_path / "v.wav")),
                                     "--voice-text", "Hello there.", "-o", str(tmp_path / "out.m4b")])
    assert r.exit_code == 0, r.output
    assert len(rendered) == 1
    started = [f for msg, f in logged if msg == "render started"]
    assert len(started) == 1 and started[0]["versions"]["numpy"] == np.__version__
    assert probed == []
