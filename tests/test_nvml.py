"""Every GPU reading goes through one NVML session that stays open, and nothing starts nvidia-smi: on WSL each
short-lived NVML client (each nvidia-smi, each nvmlInit and nvmlShutdown pair) leaks 13 NVIDIA objects on the Windows
host (microsoft/WSL#42371)."""
from __future__ import annotations

import subprocess

from folivox import bench, nvml
from folivox.tts import native_setup as ns


def every_gpu_reading():
    return (ns.nvidia_info(), ns.nvidia_memory_gb(), ns.visible_gpu(), bench.nvidia_used_mb(), bench.nvidia_cards())


def test_every_gpu_reading_uses_one_nvml_session_that_stays_open(fake_nvml):
    first = every_gpu_reading()
    for _ in range(3):
        assert every_gpu_reading() == first
    assert first == ((581, 8.6), 12.0, "NVIDIA GeForce RTX 3080 Ti (seen by the NVIDIA driver)", 3000,
                     "NVIDIA GeForce RTX 3080 Ti 12.0 GB, driver 581.57")
    assert fake_nvml.calls == ["init"]  # opened once, never shut down


def test_no_gpu_reading_starts_nvidia_smi(monkeypatch, fake_nvml):
    started = []
    real = subprocess.run

    def run(cmd, *a, **kw):
        started.append(cmd)
        if cmd and str(cmd[0]).endswith("nvidia-smi"):
            return subprocess.CompletedProcess(cmd, 0, "581.57, 8.6\n", "")
        return real(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", run)
    every_gpu_reading()
    assert not [c for c in started if c and str(c[0]).endswith("nvidia-smi")]


def test_the_memory_of_the_card_asked_for(fake_nvml):
    fake_nvml.cards.append(("NVIDIA GeForce RTX 3060", 8192, 500))
    assert (ns.nvidia_memory_gb(), ns.nvidia_memory_gb(0), ns.nvidia_memory_gb(1), ns.nvidia_memory_gb(2)) == (
        12.0, 12.0, 8.0, None)
    assert bench.nvidia_used_mb() == 3500
    assert ns.visible_gpu() == "NVIDIA GeForce RTX 3080 Ti, NVIDIA GeForce RTX 3060 (seen by the NVIDIA driver)"


def test_without_nvml_every_reading_is_unknown(monkeypatch, tmp_path):
    monkeypatch.setattr(ns.Path, "exists", lambda self: False)  # no /dev/dxg either
    assert every_gpu_reading() == (None, None, None, None, None)
    assert nvml.session() is None


def test_a_failing_call_is_unknown_and_the_session_stays(fake_nvml):
    fake_nvml.nvmlDeviceGetCudaComputeCapability = lambda *a: 999
    assert ns.nvidia_info() is None
    assert ns.nvidia_memory_gb() == 12.0 and fake_nvml.calls == ["init"]
