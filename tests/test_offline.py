"""Working without the internet (folivox.offline): models come from the cache without asking the hub, offline mode
never downloads, and a render with its models on disk opens no network connection at all."""

import shutil
import socket
import sys
import types
import wave

import numpy as np
import pytest

from folivox import config, offline, pipeline
from folivox import voices as catalog
from folivox.book import Block, BlockKind, Book, Section
from folivox.pipeline import RenderOptions
from folivox.tts.base import TTSEngine

HUB_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")


@pytest.fixture(autouse=True)
def private(tmp_path, monkeypatch):
    monkeypatch.setenv("FOLIVOX_CONFIG", str(tmp_path / "config.toml"))
    for name in (offline.ENV, *HUB_ENV):  # set, then removed: monkeypatch restores what offline.apply() writes
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setattr(catalog, "user_voices_dir", lambda: tmp_path / "voices")
    config.load.cache_clear()
    yield
    config.load.cache_clear()


class Hub:
    """A stand-in for huggingface_hub.snapshot_download: ``cache`` holds the folders on disk by repo; an online call
    fails ``failures`` times with a network error, then 'downloads' the repo into the cache."""

    def __init__(self, tmp_path, files=("config.json", "model.bin")):
        self.tmp, self.files = tmp_path, files
        self.cache: dict[str, object] = {}
        self.online: list[str] = []
        self.failures = 0

    def folder(self, repo, files=None):
        d = self.tmp / "hub" / repo.replace("/", "--")
        d.mkdir(parents=True, exist_ok=True)
        for name in self.files if files is None else files:
            (d / name).write_bytes(b"x")
        self.cache[repo] = d
        return d

    def __call__(self, repo, revision=None, local_files_only=False, **kw):
        if local_files_only:
            if repo not in self.cache:
                raise FileNotFoundError(f"{repo} is not in the cache")  # LocalEntryNotFoundError in the real hub
            return str(self.cache[repo])
        self.online.append(repo)
        if self.failures:
            self.failures -= 1
            raise ConnectionError("reset by peer")
        return str(self.folder(repo))


@pytest.fixture
def hub(tmp_path, monkeypatch):
    import huggingface_hub

    fake = Hub(tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    monkeypatch.setattr("time.sleep", lambda s: None)
    return fake


def test_a_cached_model_is_used_without_asking_the_hub(hub):
    hub.folder("org/model")
    assert offline.repo_path("org/model", "test model", required=("config.json", "*.bin")).endswith("org--model")
    assert hub.online == []


def test_a_missing_model_is_downloaded_with_retries(hub):
    hub.failures = 2
    path = offline.repo_path("org/model", "test model", required=("model.bin",))
    assert hub.online == ["org/model"] * 3 and path.endswith("org--model")


def test_a_cached_copy_without_its_weights_counts_as_missing(hub):
    hub.folder("org/model", files=("config.json",))  # an interrupted download: the weights never arrived
    offline.repo_path("org/model", "test model", required=("config.json", "model.bin"))
    assert hub.online == ["org/model"]


def test_offline_mode_never_downloads_and_says_how_to_fetch(hub, monkeypatch):
    monkeypatch.setenv(offline.ENV, "1")
    with pytest.raises(offline.OfflineMissing, match="folivox setup --offline"):
        offline.repo_path("org/model", "test model")
    assert hub.online == []


def test_offline_mode_comes_from_the_environment_or_the_config(tmp_path, monkeypatch):
    assert not offline.enabled()
    (tmp_path / "config.toml").write_text("[network]\noffline = true\n")
    config.load.cache_clear()
    assert offline.enabled()
    monkeypatch.setenv(offline.ENV, "0")  # the environment overrides the config either way
    assert not offline.enabled()


def test_offline_mode_tells_every_library_that_talks_to_the_hub(monkeypatch):
    import huggingface_hub.constants as constants

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    assert offline.apply() is False and constants.HF_HUB_OFFLINE is False
    assert offline.apply(force=True) is True
    assert constants.HF_HUB_OFFLINE is True  # already imported: told directly, not only through the environment
    assert all(__import__("os").environ[name] == "1" for name in HUB_ENV)


def test_offline_render_stops_before_it_starts_without_its_models(tmp_path, monkeypatch):
    from folivox.tts import weights

    monkeypatch.setenv(offline.ENV, "1")
    cloud = RenderOptions(output=tmp_path / "b.m4b", tts="openai")
    with pytest.raises(offline.OfflineMissing, match="online engine"):
        offline.check_render(cloud)
    monkeypatch.setattr(weights, "needs_download", lambda *a, **k: True)
    monkeypatch.setattr(offline, "_asr_item", lambda: offline.Item("asr", "Speech recognition", False))
    monkeypatch.setattr("folivox.text.stress.ready", lambda: False)
    local = RenderOptions(output=tmp_path / "b.m4b", tts="cosyvoice3", lang="ru", stress="yo")
    with pytest.raises(offline.OfflineMissing) as e:
        offline.check_render(local)
    for text in ("voice model", "speech recognition", "--no-qa", "stress", "--stress none", "folivox setup --offline"):
        assert text in str(e.value)
    monkeypatch.delenv(offline.ENV)
    offline.check_render(local)  # outside offline mode a missing model is simply downloaded on first use


class Tone(TTSEngine):
    """A local engine that reads every fragment as half a second of tone."""

    name = "tone"

    def synthesize_audio(self, text, voice, seed, speed):
        return (0.3 * np.sin(np.linspace(0, 1000, self.sample_rate // 2))).astype(np.float32), 0.0


def write_wav(path, seconds=8.0, sr=16000):
    pcm = (3000 * np.sin(np.linspace(0, 3000, int(sr * seconds)))).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffmpeg is needed to build the audiobook")
@pytest.mark.parametrize("mode", ["", "1"], ids=["default", "offline-mode"])
def test_a_render_with_its_models_on_disk_opens_no_connection(tmp_path, monkeypatch, hub, mode):
    """The whole render, quality check included: with every model on disk not one connection is attempted, whether
    offline mode is on or not (a network that drops connections instead of refusing them used to fail renders)."""
    from folivox import gpu
    from folivox.tts import weights

    if mode:
        monkeypatch.setenv(offline.ENV, mode)
    monkeypatch.setenv("FOLIVOX_NO_MLX", "1")  # faster-whisper on every machine, mlx-whisper included
    attempts = []

    def no_network(*args, **kwargs):
        attempts.append(args)
        raise OSError("the network is off in this test")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)

    hub.folder("org/faster-whisper-test")  # the recogniser's model is in the cache

    class Whisper:
        def __init__(self, path, device, compute_type):
            assert path == str(hub.cache["org/faster-whisper-test"])  # a local folder, never a repo name

        def transcribe(self, audio, **kw):
            return iter([types.SimpleNamespace(text="Hello to everyone. Then the door closed.", words=None)]), None

    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = Whisper
    fw.utils = types.SimpleNamespace(_MODELS={"large-v3-turbo": "org/faster-whisper-test"})
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", fw.utils)
    monkeypatch.setattr(gpu, "pin_cudnn", lambda: None)
    monkeypatch.setattr(weights, "needs_download", lambda *a, **k: False)  # the voice model is on disk too
    monkeypatch.setattr(pipeline, "load_engine", lambda opts, events: Tone())

    book = Book(title="T", lang="en", sections=[
        Section(title="One", blocks=[Block(BlockKind.PARAGRAPH, "Hello to everyone. Then the door closed.")])])
    opts = RenderOptions(output=tmp_path / "b.m4b", tts="cosyvoice3", voice_wav=write_wav(tmp_path / "m.wav"),
                         voice_text="Hello there.", qa=True, asr="faster-whisper", device="cpu", stress="none",
                         work_dir=tmp_path / "w")
    out = pipeline.render(book, opts)
    assert out.exists() and attempts == [] and hub.online == []
