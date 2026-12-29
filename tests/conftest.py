import pytest


@pytest.fixture(autouse=True)
def _private_gpu_selftest(tmp_path_factory, monkeypatch):
    """Tests never read or write the real kept CUDA self-test result (folivox.gpu)."""
    from folivox import gpu

    path = tmp_path_factory.mktemp("gpu") / "gpu-selftest.json"
    monkeypatch.setattr(gpu, "selftest_cache_path", lambda: path, raising=False)


@pytest.fixture(autouse=True)
def _private_log_dir(tmp_path_factory, monkeypatch):
    """Tests never write to the real per-user log file."""
    from folivox import diag

    logs = tmp_path_factory.mktemp("logs")
    monkeypatch.setattr(diag, "log_dir", lambda: logs)
    import logging

    for h in list(logging.getLogger(diag.LOGGER).handlers):
        logging.getLogger(diag.LOGGER).removeHandler(h)
        h.close()


@pytest.fixture(autouse=True)
def _before_openai_speech_ends(monkeypatch):
    """OpenAI's speech models shut down on January 6, 2027: the tests of that engine run on a day before it."""
    from datetime import date

    from folivox import providers

    monkeypatch.setattr(providers, "today", lambda: date(2026, 12, 29))


class FakeNvml:
    """The NVIDIA driver's NVML library as folivox.nvml calls it (ctypes arguments)."""

    def __init__(self, cards=(("NVIDIA GeForce RTX 3080 Ti", 12288, 3000),), driver="581.57", cc=(8, 6)):
        self.cards, self.driver, self.cc = list(cards), driver, cc  # (name, total MiB, used MiB)
        self.calls: list[str] = []

    def nvmlInit_v2(self):
        self.calls.append("init")
        return 0

    def nvmlShutdown(self):
        self.calls.append("shutdown")
        return 0

    def nvmlDeviceGetCount_v2(self, n):
        n._obj.value = len(self.cards)
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, i, h):
        if i.value >= len(self.cards):
            return 2
        h._obj.value = i.value + 1
        return 0

    def nvmlDeviceGetName(self, h, buf, n):
        buf.value = self.cards[h.value - 1][0].encode()
        return 0

    def nvmlDeviceGetMemoryInfo_v2(self, h, m):
        _, total, used = self.cards[h.value - 1]
        m._obj.total, m._obj.used, m._obj.free = total * 2**20, used * 2**20, (total - used) * 2**20
        return 0

    def nvmlDeviceGetCudaComputeCapability(self, h, major, minor):
        major._obj.value, minor._obj.value = self.cc
        return 0

    def nvmlSystemGetDriverVersion(self, buf, n):
        buf.value = self.driver.encode()
        return 0


@pytest.fixture(autouse=True)
def _no_nvml_no_nvidia_smi(monkeypatch):
    """Tests never open the real NVML (folivox.nvml sees no NVIDIA driver unless a test installs :class:`FakeNvml`
    with the ``fake_nvml`` fixture) and never start nvidia-smi: on WSL each one leaks NVIDIA objects on the Windows
    host (microsoft/WSL#42371)."""
    import subprocess

    from folivox import nvml

    monkeypatch.setattr(nvml, "_load", lambda: None)
    monkeypatch.setattr(nvml, "_opened", [])

    class NoSmi(subprocess.Popen):
        def __init__(self, args, *a, **kw):
            argv = [args] if isinstance(args, (str, bytes)) else list(args)
            first = str(argv[0]) if argv else ""
            if first.replace("\\", "/").rsplit("/", 1)[-1].split(" ")[0] in ("nvidia-smi", "nvidia-smi.exe"):
                raise AssertionError(f"a test started nvidia-smi: {argv}")
            super().__init__(args, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", NoSmi)


@pytest.fixture
def fake_nvml(monkeypatch):
    """Installs a :class:`FakeNvml` as this process's NVML library and returns it."""
    from folivox import nvml

    fake = FakeNvml()
    monkeypatch.setattr(nvml, "_load", lambda: fake)
    monkeypatch.setattr(nvml, "_opened", [])
    return fake
