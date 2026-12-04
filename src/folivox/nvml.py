"""The NVIDIA driver's NVML library, opened once in this process and kept open for its lifetime.

On WSL every short-lived NVML client leaks objects on the Windows host: each nvidia-smi, and each nvmlInit and
nvmlShutdown pair, leaves 13 behind (microsoft/WSL#42371), and a container health check or a studio page that asks
every few seconds adds up to thousands an hour. A session kept open leaks nothing per query. So Folivox never starts
nvidia-smi and never shuts NVML down: the first reading opens the session, and every later one in this process reuses
it.

Without an NVIDIA driver (macOS, AMD, a CPU-only container) :func:`session` is None and every reading is None.
"""

from __future__ import annotations

import ctypes
import sys
import threading


class NvmlError(RuntimeError):
    """An NVML call failed: the GPU is gone, or the driver stopped answering."""


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _MemoryV2(ctypes.Structure):
    """What nvidia-smi reads: the driver's reserved memory apart from ``used``. The first call counts it as used
    (566 MiB against nvidia-smi's 363 on an idle RTX 3080 Ti)."""
    _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong), ("reserved", ctypes.c_ulonglong),
                ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


MEMORY_V2 = ctypes.sizeof(_MemoryV2) | 2 << 24  # NVML_STRUCT_VERSION(Memory, 2)


def _load():
    """The driver's NVML library, or None (no NVIDIA driver, or macOS)."""
    if sys.platform == "darwin":
        return None
    names = ["nvml.dll"] if sys.platform == "win32" else ["libnvidia-ml.so.1", "/usr/lib/wsl/lib/libnvidia-ml.so.1"]
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


class Session:
    """One open NVML session. Every method raises :class:`NvmlError` when its call fails."""

    def __init__(self, lib):
        self.lib = lib

    def _call(self, fn: str, *args) -> None:
        try:
            rc = getattr(self.lib, fn)(*args)
        except (AttributeError, OSError) as e:
            raise NvmlError(f"{fn}: {e}") from e
        if rc != 0:
            raise NvmlError(f"{fn} returned {rc}")

    def count(self) -> int:
        n = ctypes.c_uint(0)
        self._call("nvmlDeviceGetCount_v2", ctypes.byref(n))
        return int(n.value)

    def _handle(self, index: int):
        h = ctypes.c_void_p()
        self._call("nvmlDeviceGetHandleByIndex_v2", ctypes.c_uint(index), ctypes.byref(h))
        return h

    def name(self, index: int = 0) -> str:
        buf = ctypes.create_string_buffer(96)
        self._call("nvmlDeviceGetName", self._handle(index), buf, ctypes.c_uint(len(buf)))
        return buf.value.decode("utf-8", "replace").strip()

    def memory(self, index: int = 0) -> tuple[int, int, int]:
        """(total, free, used) bytes. The version 2 call where the driver has it (510 on): it counts the driver's
        reserve as used, as nvidia-smi does."""
        h = self._handle(index)
        if getattr(self.lib, "nvmlDeviceGetMemoryInfo_v2", None) is not None:
            m2 = _MemoryV2(version=MEMORY_V2)
            try:
                self._call("nvmlDeviceGetMemoryInfo_v2", h, ctypes.byref(m2))
                return int(m2.total), int(m2.free), int(m2.used)
            except NvmlError:
                pass
        m = _Memory()
        self._call("nvmlDeviceGetMemoryInfo", h, ctypes.byref(m))
        return int(m.total), int(m.free), int(m.used)

    def compute_capability(self, index: int = 0) -> float:
        major, minor = ctypes.c_int(0), ctypes.c_int(0)
        self._call("nvmlDeviceGetCudaComputeCapability", self._handle(index), ctypes.byref(major), ctypes.byref(minor))
        return float(f"{major.value}.{minor.value}")

    def driver_version(self) -> str:
        buf = ctypes.create_string_buffer(96)
        self._call("nvmlSystemGetDriverVersion", buf, ctypes.c_uint(len(buf)))
        return buf.value.decode("ascii", "replace").strip()


_lock = threading.Lock()
_opened: list[Session | None] = []  # empty until the first try; then the session, or None (no NVML here)


def session() -> Session | None:
    """This process's NVML session, opened on the first call and never closed; None without NVML (tried once)."""
    with _lock:
        if not _opened:
            lib = _load()
            s = None
            if lib is not None:
                try:
                    init = getattr(lib, "nvmlInit_v2", None) or lib.nvmlInit
                    s = Session(lib) if init() == 0 else None
                except (AttributeError, OSError):
                    s = None
            _opened.append(s)
        return _opened[0]


def read(fn, default=None):
    """``fn(session)``, or ``default`` without NVML or when a call fails."""
    s = session()
    if s is None:
        return default
    try:
        return fn(s)
    except NvmlError:
        return default


def used_mb() -> int | None:
    """Memory in use on all NVIDIA cards together (MiB), or None without NVML or a card."""
    return read(lambda s: sum(s.memory(i)[2] for i in range(n)) // 2**20 if (n := s.count()) else None)


def cards() -> list[dict] | None:
    """[{name, total_mib}] of every card, or None without NVML or when a call fails."""
    return read(lambda s: [{"name": s.name(i), "total_mib": s.memory(i)[0] // 2**20} for i in range(s.count())])

