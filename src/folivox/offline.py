"""Working without the internet.

Two rules:

* **Cache first, always.** A model from the Hugging Face hub that is already on disk is used straight from the cache,
  without asking the hub whether a newer copy exists (:func:`repo_path`). A render therefore makes no network
  request once its models are downloaded, which matters on networks that drop or intercept connections instead of
  refusing them: there huggingface_hub's own fallback to the cache does not help, and the request fails the render.
* **Offline mode** (``--offline``, ``FOLIVOX_OFFLINE=1`` or ``[network] offline = true`` in config.toml): nothing is
  downloaded at all. ``HF_HUB_OFFLINE`` is set for every library that talks to the hub, and a render checks before it
  starts that every model it needs is on disk (:func:`check_render`), so a missing one is reported up front with the
  command that fetches it, not hours into the book.

``folivox setup --offline`` downloads everything a render may need, so the machine can then go offline.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ENV = "FOLIVOX_OFFLINE"
_TRUE = ("1", "true", "yes", "on")
SETUP_HINT = "Run `folivox setup --offline` once with internet access: it downloads every model a render may need."


class OfflineMissing(RuntimeError):
    """A model is not on disk and offline mode forbids downloading it."""


def enabled() -> bool:
    """Offline mode: ``FOLIVOX_OFFLINE`` (1/true/yes/on, or 0/false to override the config) > ``[network] offline``."""
    raw = os.environ.get(ENV, "").strip().lower()
    if raw:
        return raw in _TRUE
    try:
        from folivox import config

        value = config.section("network").get("offline", False)
    except ValueError:  # a broken config.toml is reported by whatever reads it next
        return False
    return value is True or str(value).strip().lower() in _TRUE


def apply(force: bool = False) -> bool:
    """Turn offline mode on for this process and its children when it is enabled (or ``force``); returns whether it
    is on. Safe to call more than once and after huggingface_hub was imported."""
    if force:
        os.environ[ENV] = "1"
    if not enabled():
        return False
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    import sys

    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:  # read at import time: an already imported hub must be told too
        constants.HF_HUB_OFFLINE = True
    return True


def set_mode(on: bool) -> None:
    """Turn offline mode on or off from the studio: saved as ``[network] offline`` in config.toml and set for this
    process, so the renders it starts from now on follow it (``FOLIVOX_OFFLINE`` here overrides any value the studio
    was started with)."""
    from folivox import config

    config.save_value("network", "offline", bool(on))
    os.environ[ENV] = "1" if on else "0"
    if apply():
        return
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ.pop(name, None)
    import sys

    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:
        constants.HF_HUB_OFFLINE = False


def _complete(path: str | os.PathLike, required: Iterable[str]) -> bool:
    folder = Path(path)
    return folder.is_dir() and all(any(folder.glob(pattern)) for pattern in required)


def cached(repo: str, revision: str | None = None, required: Iterable[str] = ()) -> str | None:
    """The local folder of ``repo`` (at ``revision``) when it is in the hub cache with every ``required`` file (glob
    patterns), else None. Never touches the network."""
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo, revision=revision, local_files_only=True)
    except ImportError:
        return None
    except Exception:  # noqa: BLE001 — LocalEntryNotFoundError and friends: simply not cached
        return None
    return path if _complete(path, required) else None


def repo_path(repo: str, what: str, revision: str | None = None, required: Iterable[str] = ()) -> str:
    """The local folder of a hub model: from the cache without a network request when it is there, else downloaded
    (with retries); in offline mode a missing model raises :class:`OfflineMissing`."""
    required = tuple(required)
    path = cached(repo, revision, required)
    if path is not None:
        return path
    if enabled():
        raise OfflineMissing(f"{what} ({repo}) is not downloaded and offline mode is on. {SETUP_HINT}")
    from huggingface_hub import snapshot_download

    from folivox.tts.weights import watch_repo, with_retries

    with watch_repo(what[:1].upper() + what[1:], repo):
        path = with_retries(lambda: snapshot_download(repo, revision=revision), f"the {what} {repo}")
    if not _complete(path, required):
        raise RuntimeError(f"The {what} download is incomplete: {path}. Run the same command again to finish it")
    return path


# what a render may need, by name: see :func:`status`

@dataclass(frozen=True)
class Item:
    key: str
    label: str
    ready: bool
    note: str = ""


def _asr_item() -> Item:
    from folivox.qa import asr

    label = "Speech recognition for the quality check"
    try:
        repo, required = asr.local_repo()
    except asr.ASRUnavailable as e:
        return Item("asr", label, False, str(e))
    return Item("asr", label, cached(repo, None, required) is not None, repo)


def _voice_item(model_dir: str | os.PathLike | None, llm: str) -> Item:
    from folivox.tts import weights

    try:
        ready = not weights.needs_download(model_dir, llm)
    except Exception as e:  # noqa: BLE001
        return Item("voice", "CosyVoice 3 voice model", False, str(e))
    return Item("voice", "CosyVoice 3 voice model", ready, str(model_dir or weights.default_model_dir()))


def _stress_item() -> Item:
    from folivox.text import stress

    return Item("stress", "Russian stress and ё model (Russian books)", stress.ready(), "ruaccent")


def _phonemes_item() -> Item:
    from folivox.qa import phonemes

    return Item("phonemes", "Phoneme model (English pronunciation check, optional)",
                cached(phonemes.MODEL, phonemes.REVISION, phonemes.REQUIRED) is not None, phonemes.MODEL)


def status(model_dir: str | os.PathLike | None = None, llm: str = "rl", phonemes: bool = False) -> list[Item]:
    """What a local render may need and whether it is on disk (no network). The phoneme model only when asked."""
    items = [_voice_item(model_dir, llm), _asr_item(), _stress_item()]
    if phonemes:
        items.append(_phonemes_item())
    return items


def check_render(opts) -> None:
    """In offline mode, raise :class:`OfflineMissing` before a render starts when it needs the internet: a cloud
    engine or recogniser, or a model that is not on disk. Outside offline mode, nothing."""
    if not enabled():
        return
    from folivox.pipeline import is_cloud

    if is_cloud(opts.tts):
        raise OfflineMissing(f"Offline mode is on, and {opts.tts} is an online engine. Choose a local engine, or "
                             f"turn offline mode off")
    problems = []
    if opts.qa and opts.asr not in ("auto", "mlx-whisper", "faster-whisper"):
        problems.append(f"the {opts.asr} speech recognition is online (use --asr auto, or --no-qa)")
    from folivox.tts import runtime as tts_runtime

    if opts.tts == "cosyvoice3" and not tts_runtime.cosyvoice_native(opts.tts, opts.runtime or None):
        item = _voice_item(opts.model_dir, opts.llm)
        if not item.ready:
            problems.append(f"the {item.label} is not downloaded")
    if opts.qa and opts.asr in ("auto", "mlx-whisper", "faster-whisper"):
        item = _asr_item()
        if not item.ready:
            problems.append(f"the {item.label.lower()} is not downloaded (or render with --no-qa)")
    if opts.lang == "ru" and opts.stress != "none" and not _stress_item().ready:
        problems.append("the Russian stress and ё model is not downloaded (or render with --stress none)")
    if problems:
        raise OfflineMissing("Offline mode is on, but " + "; ".join(problems) + ". " + SETUP_HINT)
