"""Smoke and behaviour tests for scripts/perf (CPU only: no GPU, no network).

    uv run pytest scripts/perf/tests -q
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PERF = Path(__file__).resolve().parents[1]
ROOT = PERF.parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
TOOLS = sorted(str(p.relative_to(PERF)) for p in PERF.rglob("*.py") if "tests" not in p.parts)


def run(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([*args], capture_output=True, text=True, env=ENV, cwd=cwd, timeout=120)


@pytest.mark.parametrize("tool", TOOLS)
def test_each_script_shows_its_help(tool, tmp_path):
    r = run(sys.executable, str(PERF / tool), "--help", cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip()


def write_run(d: Path, codes: list[list[int]], wav: bytes) -> Path:
    (d / "wav").mkdir(parents=True)
    (d / "codes.txt").write_text("".join(" ".join(map(str, c)) + "\n" for c in codes))
    (d / "wav" / "f01.wav").write_bytes(wav)
    return d


def test_token_check_passes_identical_runs_and_names_the_first_difference(tmp_path):
    codes = [[2, 11, 12, 13, 14], [1, 21, 22]]
    ref = write_run(tmp_path / "ref", codes, b"RIFF-a")
    same = write_run(tmp_path / "same", codes, b"RIFF-a")
    other = write_run(tmp_path / "other", [codes[0], [1, 21, 99]], b"RIFF-b")
    tool = str(PERF / "audiocpp/s2_token_check.py")
    ok = run(sys.executable, tool, str(ref), str(same), cwd=tmp_path)
    assert ok.returncode == 0 and "IDENTICAL" in ok.stdout and "bit-identical 1/1" in ok.stdout
    bad = run(sys.executable, tool, str(ref), str(other), cwd=tmp_path)
    assert bad.returncode == 1 and "first differing call 1" in bad.stdout


@pytest.mark.parametrize("script", ["bench/bench_native.py", "qa/qa_takes.py"])
def test_speech_goes_through_the_server_of_this_folivox(script, monkeypatch):
    sys.path.insert(0, str(ROOT / "src"))
    spec = importlib.util.spec_from_file_location("perf_script", PERF / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from folivox.tts import native

    calls = []

    class FakeServer:
        port = 1

        def speech(self, text, ref, ref_text, seed, timeout):
            calls.append((text, ref, ref_text, seed, timeout))
            return np.zeros(4, dtype=np.float32), 24000

    monkeypatch.delattr(native, "speech_request", raising=False)
    audio, sr = mod.speech(FakeServer(), "cosyvoice3", "Hello.", Path("r.wav"), "ref text", 7, 0)
    assert sr == 24000 and len(audio) == 4
    assert calls == [("Hello.", Path("r.wav"), "ref text", 7, 0)]
