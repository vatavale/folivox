"""Is the CUDA GPU worth using? One answer for the TTS engine, the recogniser and ``folivox doctor``.

``torch.cuda.is_available()`` only says a driver is present. A broken cuDNN (another version earlier on PATH)
kills the whole process with a native error that Python cannot catch, and a small card runs out of memory with
the TTS model and Whisper side by side. So "auto" uses CUDA only after a probe in a child process and a memory check.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

MIN_TTS_VRAM_GB = 4.0  # the TTS model alone (Whisper stays on the CPU below 8 GB); `folivox bench` measures it
MIN_WHISPER_VRAM_GB = 8.0  # the speech-recognition model also lives on the GPU next to the TTS model

# A passing self-test is kept on disk for a day, keyed on everything that could change its answer (selftest_key); a CUDA
# failure in a render drops it (selftest_failed). A failing one is never kept: it runs again next time.
SELFTEST_MAX_AGE = 24 * 3600.0
SELFTEST_FILE = "gpu-selftest.json"
DRIVER_FILE = Path("/proc/driver/nvidia/version")  # native Linux; WSL and Windows have none (NVML then)

_PROBE = ("from folivox.gpu import pin_cudnn;pin_cudnn();"
          "import torch;x=torch.randn(1,3,16,16,device='cuda');c=torch.nn.Conv2d(3,4,3).cuda();"
          "c(x).sum().item();torch.cuda.synchronize()")


@lru_cache(maxsize=1)
def pin_cudnn() -> None:
    """Windows: load every cuDNN DLL shipped with torch up front.

    cuDNN 9 loads its sub-libraries lazily, on the first op that needs them. If another cuDNN 9 build is on
    PATH (a CUDA toolkit, another app) or already loaded (ctranslate2 ships a bare cudnn64_9.dll), a late load
    picks that copy and the process dies with
    "Could not load symbol cudnnGetLibConfig. Error code 127". Windows reuses an already loaded DLL of the
    same name, so loading torch's whole set first keeps torch and faster-whisper (ctranslate2) on one build.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        import torch

        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        dlls = sorted(glob.glob(os.path.join(lib, "cudnn*.dll")), key=lambda p: "_" in os.path.basename(p))
        if not dlls:
            return
        os.add_dll_directory(lib)
        os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
        for dll in dlls:  # cudnn64_9.dll first, then the sub-libraries
            try:
                ctypes.WinDLL(dll)
            except OSError:
                pass
    except Exception:  # noqa: BLE001
        pass


@lru_cache(maxsize=1)
def vram_gb() -> float | None:
    try:
        pin_cudnn()
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 1e9
    except Exception:  # noqa: BLE001
        pass
    return None


def missing_arch() -> str | None:
    """The GPU architecture (e.g. "sm_120") when this PyTorch build has no kernels for it, else None.

    An RTX 50 card with a pre-2.7 build fails every op with "no kernel image is available for execution on
    the device"; the installer picks the right build, so the fix is to run it again (``folivox update``).
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        archs = torch.cuda.get_arch_list()
    except Exception:  # noqa: BLE001
        return None
    if not archs:
        return None
    sm = f"sm_{major}{minor}"
    # same-major binaries run on a newer minor (sm_86 kernels on sm_89); PTX ("compute_XY") is JIT-compiled forward
    have = [a.split("_")[-1] for a in archs]
    ok = any(len(h) >= 2 and h[:-1] == str(major) and int(h[-1]) <= minor for h in have if h.isdigit())
    ptx = any(a.startswith("compute_") and a[8:].isdigit() and int(a[8:]) <= major * 10 + minor for a in archs)
    return None if ok or ptx else sm


@lru_cache(maxsize=1)
def cuda_skip_reason() -> str | None:
    """None when CUDA is absent or fine to use; otherwise why "auto" should stay on the CPU. The self-test runs in a
    child process; a pass is kept on disk for SELFTEST_MAX_AGE (see :func:`selftest_key`), so a render does not start
    one more CUDA process to learn what the last one learnt."""
    mem = vram_gb()
    if mem is None:
        return None
    sm = missing_arch()
    if sm:
        return (f"this PyTorch build has no code for your GPU ({sm}); run 'folivox update' "
                "to install the build that supports it")
    if mem < MIN_TTS_VRAM_GB:
        return f"the GPU has only {mem:.1f} GB of memory (at least {MIN_TTS_VRAM_GB:.0f} GB needed)"
    key = selftest_key()
    if key is not None and _passed_before(key):
        return None
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=180)
    except Exception as e:  # noqa: BLE001
        _drop_pass()
        return f"the CUDA self-test could not run ({e})"
    if r.returncode != 0:
        _drop_pass()
        tail = (r.stderr or r.stdout).strip().splitlines()
        return f"the CUDA self-test failed (exit {r.returncode}{': ' + tail[-1][:160] if tail else ''})"
    if key is not None:
        _keep_pass(key)
    return None


def selftest_failed() -> None:
    """A CUDA failure in a render (Whisper or an engine failed to start or run on the GPU, or a render process died):
    the kept pass is dropped, so the next check runs the self-test again, then falls back to the CPU if it fails, as
    without the kept pass."""
    _drop_pass()
    cuda_skip_reason.cache_clear()


def selftest_cache_path() -> Path:
    from platformdirs import user_data_dir

    return Path(user_data_dir("folivox", appauthor=False)) / SELFTEST_FILE


def selftest_key() -> dict | None:
    """What the self-test's answer depends on: the driver, the GPU, the CUDA runtime and torch, Folivox and the
    installed files. None when the driver or the GPU cannot be told (the test then runs every time, as before)."""
    driver, uuid, runtime = driver_version(), gpu_uuid(), torch_versions()
    if not driver or not uuid or runtime is None:
        return None
    from folivox import __version__

    return {"driver": driver, "gpu": uuid, "cuda": runtime[0], "torch": runtime[1], "folivox": __version__,
            "install": _install_id()}


def torch_versions() -> tuple[str, str] | None:
    """(CUDA runtime, torch) of this PyTorch build."""
    try:
        import torch

        return str(torch.version.cuda), str(torch.__version__)
    except Exception:  # noqa: BLE001
        return None


def driver_version() -> str | None:
    """The NVIDIA driver's version, without starting a process: /proc/driver/nvidia/version (native Linux), else this
    process's NVML session (Windows, WSL; folivox.nvml). Never nvidia-smi."""
    try:
        m = re.search(r"Kernel Module(?: for \S+)?\s+(\d+(?:\.\d+)+)",
                      DRIVER_FILE.read_text(encoding="utf-8", errors="replace"))
        if m:
            return m.group(1)
    except OSError:
        pass
    from folivox import nvml

    return nvml.read(lambda s: s.driver_version()) or None


def gpu_uuid() -> str | None:
    """The UUID of CUDA device 0, the one the self-test runs on (torch's view: CUDA_VISIBLE_DEVICES applied)."""
    try:
        import torch

        uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        return str(uuid) if uuid else None
    except Exception:  # noqa: BLE001
        return None


def _install_id() -> str:
    """The identity of the installed folivox and torch files: a new container image, an update or a reinstall brings
    new files, even when the version numbers stay the same."""
    parts = [sys.prefix]
    for mod in ("folivox", "torch"):
        try:
            st = os.stat(sys.modules[mod].__file__)  # type: ignore[arg-type]
            parts.append(f"{mod}:{st.st_ino}:{st.st_mtime_ns}:{st.st_size}")
        except (KeyError, TypeError, OSError):
            parts.append(f"{mod}:?")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _passed_before(key: dict) -> bool:
    try:
        d = json.loads(selftest_cache_path().read_text(encoding="utf-8"))
        age = time.time() - float(d["passed"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return d.get("key") == key and 0 <= age < SELFTEST_MAX_AGE


def _keep_pass(key: dict) -> None:
    """Written under a unique temporary name and renamed: a reader never sees half a record."""
    path = selftest_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    except OSError:
        return  # not kept: the next render runs the test again
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"key": key, "passed": time.time()}, f)
        os.replace(tmp, path)
    except OSError:
        Path(tmp).unlink(missing_ok=True)


def _drop_pass() -> None:
    try:
        selftest_cache_path().unlink(missing_ok=True)
    except OSError:
        pass


def whisper_device() -> str:
    """Device for the speech-recognition QA: the GPU only when it is healthy and has room for both models."""
    mem = vram_gb()
    return "cuda" if mem is not None and mem >= MIN_WHISPER_VRAM_GB and cuda_skip_reason() is None else "cpu"
