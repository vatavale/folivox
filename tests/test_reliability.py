"""Failure handling with fakes: no network, no models, no paid calls."""
import shutil
from pathlib import Path

import numpy as np
import pytest
from test_cloud import Fake, ok, wav_bytes
from test_cloud_tts import engine

from folivox.audio import audio_seconds, save
from folivox.journal import Journal, Take
from folivox.pipeline import Cancelled, Events, RenderOptions, _chapter_ok, load_engine, preflight
from folivox.text.chunk import Chunk
from folivox.tts import weights
from folivox.tts.cloud import CloudVoice
from folivox.voicegen.cloud import CloudError

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def tone(seconds=1.0, sr=24000):
    return (0.2 * np.sin(np.linspace(0, 440 * seconds * 6.28, int(sr * seconds)))).astype(np.float32)


def journal_with_take(tmp_path, audio_ok=True):
    j = Journal(tmp_path)
    j.set_plan([("Ch", [Chunk(0, "a", "a", 0.3, "p")])], "v", "s")
    key = j.pending()[0].key
    if audio_ok:
        save(j.audio_path(key), tone(1.0), 24000)
    else:
        j.audio_path(key).write_bytes(b"")
    j.record(Take(key, 1.0, 0.0, "a", 1, 1.0))
    return j, key


# --- journal / crash recovery ---------------------------------------------------------------------
def test_empty_audio_file_is_not_done(tmp_path):
    j, key = journal_with_take(tmp_path, audio_ok=False)
    assert not j.is_done(key) and [c.key for c in j.pending()] == [key]


def test_audit_keeps_good_and_drops_damaged_takes(tmp_path):
    j, key = journal_with_take(tmp_path)
    assert j.audit() == [] and j.is_done(key)
    j.audio_path(key).write_bytes(b"not a flac at all" * 50)  # torn write after power loss
    assert j.audit() == [key]
    assert not j.audio_path(key).exists() and [c.key for c in j.pending()] == [key]


def test_audit_catches_truncated_audio(tmp_path):
    j, key = journal_with_take(tmp_path)
    save(j.audio_path(key), tone(0.2), 24000)  # shorter than recorded 1.0 s
    assert j.audit() == [key]


def test_chapter_cache_is_validated_by_duration(tmp_path):
    f = tmp_path / "001.flac"
    save(f, tone(2.0), 24000)
    assert _chapter_ok(f, 2.0) and not _chapter_ok(f, 9.0) and not _chapter_ok(f, None)
    f.write_bytes(b"junk")
    assert not _chapter_ok(f, 2.0) and audio_seconds(f) is None
    assert not _chapter_ok(tmp_path / "missing.flac", 2.0)


# --- final assemble --------------------------------------------------------------------------------
@needs_ffmpeg
def test_failed_encode_keeps_the_earlier_book(tmp_path, monkeypatch):
    from folivox.audio import assemble as asm

    ch = tmp_path / "c.flac"
    save(ch, tone(1.0), 24000)
    chapters = [asm.ChapterAudio("One", ch, 1.0)]
    out = tmp_path / "book.m4b"
    asm.write_m4b(chapters, out, asm.BookMeta("T"))
    good = out.read_bytes()
    assert good and not list(tmp_path.glob("*.part"))

    def boom(args):
        Path(args[-1]).write_bytes(b"half")
        raise RuntimeError("ffmpeg failed: no space left on device")

    monkeypatch.setattr(asm, "run", boom)
    with pytest.raises(RuntimeError):
        asm.write_m4b(chapters, out, asm.BookMeta("T"))
    assert out.read_bytes() == good and not list(tmp_path.glob("*.part"))


def test_ffmpeg_missing_is_reported_before_synthesis(tmp_path, monkeypatch):
    from folivox.audio import assemble as asm

    monkeypatch.delenv("FOLIVOX_FFMPEG", raising=False)
    monkeypatch.setattr(asm.shutil, "which", lambda *a, **k: None)
    with pytest.raises(asm.FFmpegMissing, match="Install it"):
        preflight(RenderOptions(output=tmp_path / "b.m4b"), Events())


def test_unwritable_output_folder_is_reported_early(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")  # a file where a folder is needed
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    with pytest.raises(RuntimeError, match="Cannot write"):
        preflight(RenderOptions(output=blocker / "sub" / "b.m4b"), Events())


def test_safe_names_work_on_windows_and_cyrillic():
    from folivox.audio.assemble import safe_name

    assert safe_name('Глава 1: «Начало»?') == "Глава 1 «Начало»"
    assert safe_name("The end...  ") == "The end"
    assert safe_name("a/b\\c|d") == "abcd"


def test_work_dir_expands_tilde():
    o = RenderOptions(output=Path("x.m4b"), work_dir=Path("~/folivox-work"))
    assert "~" not in str(o.resolved_work_dir())


# --- local model -----------------------------------------------------------------------------------
def test_gpu_load_failure_falls_back_to_cpu(monkeypatch):
    tried = []

    class Eng:
        device = "cpu"

    def create(name, **opts):
        tried.append(opts["device"])
        if opts["device"] != "cpu":
            raise RuntimeError("MPS backend out of memory")
        return Eng()

    from folivox.tts import ENGINES

    monkeypatch.setattr(ENGINES, "create", create)
    warnings = []

    class Ev(Events):
        def warning(self, m):
            warnings.append(m)

    assert isinstance(load_engine(RenderOptions(output=Path("b.m4b"), device="mps"), Ev()), Eng)
    assert tried == ["mps", "cpu"] and "CPU" in warnings[0]


def test_load_failure_everywhere_has_a_clear_message(monkeypatch):
    from folivox.tts import ENGINES

    def create(name, **opts):
        raise RuntimeError("corrupt checkpoint")

    monkeypatch.setattr(ENGINES, "create", create)
    with pytest.raises(RuntimeError, match="Could not load.*corrupt checkpoint.*weights"):
        load_engine(RenderOptions(output=Path("b.m4b"), device="cpu"), Events())


def test_empty_weight_file_means_incomplete(tmp_path):
    for f in weights.REQUIRED:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_bytes(b"x")
    assert weights.is_complete(tmp_path)
    (tmp_path / "flow.pt").write_bytes(b"")  # interrupted copy
    assert not weights.is_complete(tmp_path)


def test_download_retries_then_succeeds_and_reports_failure(monkeypatch):
    waits, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("reset")
        return "ok"

    assert weights.with_retries(flaky, "w", sleep=waits.append) == "ok" and len(waits) == 2
    with pytest.raises(RuntimeError, match="failed after 2 attempts.*continues"):
        weights.with_retries(lambda: (_ for _ in ()).throw(ConnectionError("down")), "w", attempts=2,
                             sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="No space left"):
        weights.with_retries(lambda: (_ for _ in ()).throw(OSError(28, "full")), "w", sleep=lambda s: None)


# --- cloud outage ----------------------------------------------------------------------------------
VOICE = CloudVoice("openai", "gpt-4o-mini-tts", "coral")


def test_outage_is_waited_out_and_billed_once():
    down = CloudError("Cannot reach the provider: down", "network")
    eng, fake = engine(fake=Fake(down, down, ok(wav_bytes())))
    eng.gen.retries = 0
    eng.sleep, notes = (lambda s: None), []
    eng.on_wait = notes.append
    wav, _ = eng.prepare("Hello there.", VOICE)
    assert wav and len(fake.calls) == 3 and len(notes) == 2
    assert eng.chars_sent == len("Hello there.") and eng.requests == 1


def test_long_outage_gives_up_with_a_resume_hint():
    eng, fake = engine(fake=Fake(CloudError("Cannot reach the provider: down", "network")))
    eng.gen.retries = 0
    eng.sleep, eng.outage_seconds, eng.wait_for = (lambda s: None), 60, 30
    with pytest.raises(CloudError, match="run the same command again"):
        eng.prepare("Hello there.", VOICE)


def test_cancel_during_outage_stops_waiting():
    eng, fake = engine(fake=Fake(CloudError("Cannot reach the provider: down", "network")))
    eng.gen.retries = 0
    eng.sleep, eng.should_stop = (lambda s: None), (lambda: True)
    with pytest.raises(CloudError):
        eng.prepare("Hello there.", VOICE)
    assert len(fake.calls) == 1


def test_auth_error_is_not_retried_and_not_billed():
    eng, fake = engine(fake=Fake(ok({"error": {"message": "bad"}}, status=401)))
    eng.sleep = lambda s: None
    with pytest.raises(CloudError) as e:
        eng.prepare("Hello there.", VOICE)
    assert e.value.kind == "auth" and len(fake.calls) == 1 and eng.chars_sent == 0


def test_cap_is_checked_before_the_request():
    from folivox.tts.cloud import CostCapReached

    eng, fake = engine(max_cost=0.0001)
    with pytest.raises(CostCapReached):
        eng.prepare("x" * 3000, VOICE)
    assert fake.calls == [] and eng.chars_sent == 0


def test_cancel_exception_exists_for_pipeline():
    assert issubclass(Cancelled, Exception)


# --- stuck local synthesis -------------------------------------------------------------------------
def test_stuck_local_fragment_times_out_with_a_resume_hint(monkeypatch):
    import threading

    from folivox.tts.base import Prefetcher, SynthTimeout, TTSEngine

    release = threading.Event()

    class Stuck(TTSEngine):
        def prepare(self, text, voice, seed=0):
            release.wait(10)
            return (text, seed), 0.0

    monkeypatch.setenv("FOLIVOX_SYNTH_TIMEOUT", "0.2")
    pf = Prefetcher(Stuck(), None)
    with pytest.raises(SynthTimeout, match="Progress is saved"):
        pf.synthesize("k", "text", 0)
    pf.close()  # must return although the worker is still blocked
    release.set()


def test_timeout_scales_with_text_and_can_be_disabled(monkeypatch):
    from folivox.tts.base import synth_timeout

    monkeypatch.delenv("FOLIVOX_SYNTH_TIMEOUT", raising=False)
    assert synth_timeout(400) > synth_timeout(10) >= 180
    monkeypatch.setenv("FOLIVOX_SYNTH_TIMEOUT", "0")
    assert synth_timeout(400) == 0


# --- hardware profile, whisper download, download meter ---------------------------------------------
def test_hardware_profile_and_advice():
    from folivox import diag

    hw = diag.hardware()
    assert hw["cores"] and "advice" in hw
    tips = diag.advice({"ram_gb": 4, "device": "cpu", "cores": 2, "vram_gb": None})
    assert any("RAM" in t for t in tips) and any("slower than real time" in t for t in tips)
    assert diag.advice({"ram_gb": 32, "device": "mps", "cores": 12}) == []
    assert any("PyTorch" in t for t in diag.advice({"ram_gb": 32, "device": None}))


def test_whisper_model_download_is_retried(monkeypatch, tmp_path):
    """The recogniser's model is fetched by folivox (retried, resumed) and handed to faster-whisper as a folder."""
    import sys
    import types

    import huggingface_hub

    from folivox.qa.asr import FasterWhisper

    calls, loaded = [], []

    def snapshot_download(repo, revision=None, local_files_only=False, **kw):
        if local_files_only:
            raise FileNotFoundError("not in the cache")
        calls.append(repo)
        if len(calls) < 3:
            raise ConnectionError("reset by peer")
        for name in ("config.json", "model.bin"):
            (tmp_path / name).write_bytes(b"x")
        return str(tmp_path)

    class FakeModel:
        def __init__(self, name, device, compute_type):
            loaded.append(name)

    utils = types.SimpleNamespace(_MODELS={"large-v3-turbo": "org/whisper"})
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel, utils=utils))
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", utils)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.delenv("FOLIVOX_OFFLINE", raising=False)
    FasterWhisper("en", device="cpu")
    assert calls == ["org/whisper"] * 3 and loaded == [str(tmp_path)]


def test_whisper_loads_int8_float16_on_cuda_unless_float16_is_chosen(monkeypatch):
    """The QA's Whisper takes int8 weights with float16 compute on a CUDA card (the same verdicts as float16 on a set of
    78 takes, about 1 GB less of the card); FOLIVOX_WHISPER_COMPUTE=float16 still loads float16, the CPU stays int8, and
    a value it does not know stops before anything loads."""
    import sys
    import types

    from folivox import gpu
    from folivox.qa.asr import FasterWhisper

    loaded = []

    class FakeModel:
        def __init__(self, name, device, compute_type):
            loaded.append((device, compute_type))

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    monkeypatch.setattr(gpu, "pin_cudnn", lambda: None)
    monkeypatch.delenv("FOLIVOX_WHISPER_COMPUTE", raising=False)
    FasterWhisper("en", device="cuda")
    FasterWhisper("en", device="cpu")
    monkeypatch.setenv("FOLIVOX_WHISPER_COMPUTE", "float16")
    FasterWhisper("en", device="cuda")
    assert loaded == [("cuda", "int8_float16"), ("cpu", "int8"), ("cuda", "float16")]
    monkeypatch.setenv("FOLIVOX_WHISPER_COMPUTE", "int4")
    with pytest.raises(ValueError, match="FOLIVOX_WHISPER_COMPUTE"):
        FasterWhisper("en", device="cuda")
    assert len(loaded) == 3


def test_whisper_check_decodes_a_garbled_take_once_and_the_same_way(monkeypatch):
    """A take Whisper cannot make sense of is decoded once, greedily: no sampling fallback (up to six decodes, each
    giving another transcript), so a failing take costs one decode and its verdict does not change between runs."""
    import random
    import sys
    import types

    import numpy as np

    from folivox.qa.asr import FasterWhisper

    decodes = []

    class FakeModel:
        """faster-whisper's temperature fallback: a decode whose compression ratio is too high is retried at each
        next temperature; above 0 the tokens are sampled."""

        def __init__(self, name, device, compute_type):
            pass

        def transcribe(self, audio, temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), **kw):
            temps = temperature if isinstance(temperature, (list, tuple)) else [temperature]
            for t in temps:
                decodes.append(t)
                text = "э э э э э э э э" if t == 0 else " ".join(random.choice("абвгд") for _ in range(8))
                if t == temps[-1] or len(set(text.split())) > 4:  # repetitive output fails the ratio check
                    return iter([types.SimpleNamespace(text=text)]), None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    fw = FasterWhisper("ru", device="cpu")
    garbled = np.zeros(16000, np.float32)
    first = fw.transcribe(garbled, 16000)
    assert decodes == [0.0]
    assert all(fw.transcribe(garbled, 16000) == first for _ in range(5))
    assert len(decodes) == 6


def test_download_meter_speed_and_eta():
    m = weights.DownloadMeter()
    assert m.update(0, 1000, 0.0) == (0.0, None)
    speed, eta = m.update(100, 1000, 1.0)
    assert speed == 100 and eta == 9
    for t in range(2, 30):  # old samples drop out of the window: a stall shows as speed 0
        last = m.update(100, 1000, float(t))
    assert last[0] == 0.0 and last[1] is None
