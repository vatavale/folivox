"""The optional native runtime (audio.cpp): catalog, build choice, safe install, runtime choice, the server engine."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import types
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest

from folivox import config, uninstall
from folivox.providers import ProviderError
from folivox.tts import native, runtime
from folivox.tts import native_setup as ns
from folivox.tts.voice import Voice

FAKE = Path(__file__).with_name("native_fakes.py")


@pytest.fixture(autouse=True)
def private(tmp_path, monkeypatch):
    for k in ("FOLIVOX_RUNTIME", ns.SERVER_ENV, ns.MODEL_ENV, ns.BACKEND_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FOLIVOX_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv(ns.DIR_ENV, str(tmp_path / "native"))
    config.load.cache_clear()
    yield
    native.shutdown_all()
    config.load.cache_clear()


def write_config(tmp_path, text):
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    config.load.cache_clear()


# -- catalog and build choice ------------------------------------------------------------------------------------

def test_catalog_is_pinned():
    cat = ns.load()
    assert cat.release.startswith("v") and cat.download_base.endswith(f"/{cat.release}/")
    assert cat.auto_ok == []  # nothing is the default until its quality gate is recorded
    for b in cat.binaries:
        assert b.assets and all(len(a.sha256) == 64 and a.size > 0 for a in b.assets)
        assert all(a.name.startswith(f"audio-{cat.release}-") for a in b.assets)
    for w in cat.weights.values():
        assert len(w.revision) == 40 and len(w.sha256) == 64 and w.path.endswith(".gguf")


@pytest.mark.parametrize("tag,gpu,expect", [
    ("darwin-arm64", None, "macos-arm64-metal"),
    ("win32-x64", (591, 8.9), "windows-x64-cuda13.3"),
    ("win32-x64", (550, 8.9), "windows-x64-cuda12.4"),
    ("win32-x64", (591, 6.1), "windows-x64-vulkan"),  # Pascal: older than the CUDA builds support
    ("win32-x64", None, "windows-x64-vulkan"),
    ("linux-x64", None, "ubuntu-x64-vulkan-portable"),
    ("linux-x64", (595, 8.6), "ubuntu-x64-cuda12.8"),  # also in Docker, where NVIDIA Vulkan often fails (#8)
    ("linux-x64", (595, 6.1), "ubuntu-x64-vulkan-portable"),
    ("darwin-x64", None, None),
])
def test_build_choice(tag, gpu, expect):
    b = ns.pick_binary("auto", tag, nvidia=lambda: gpu)
    assert (b.id if b else None) == expect


def test_explicit_backend():
    assert ns.pick_binary("vulkan", "win32-x64").id == "windows-x64-vulkan"
    assert ns.pick_binary("metal", "win32-x64") is None


# -- safe unpacking and install ----------------------------------------------------------------------------------

def make_tar(path: Path, members: dict[str, bytes], links: dict[str, str] | None = None):
    with tarfile.open(path, "w:gz") as t:
        for name, data in members.items():
            i = tarfile.TarInfo(name)
            i.size = len(data)
            t.addfile(i, io.BytesIO(data))
        for name, target in (links or {}).items():
            i = tarfile.TarInfo(name)
            i.type, i.linkname = tarfile.SYMTYPE, target
            t.addfile(i)


def test_extract_skips_sources_and_refuses_escapes(tmp_path):
    ok = tmp_path / "ok.tar.gz"
    make_tar(ok, {"./audiocpp_server": b"x", "./src/big.cpp": b"y", "./model_specs/a.json": b"{}"})
    ns.safe_extract(ok, tmp_path / "out")
    assert (tmp_path / "out" / "audiocpp_server").exists() and not (tmp_path / "out" / "src").exists()
    bad = tmp_path / "bad.tar.gz"
    make_tar(bad, {"../evil": b"x"})
    with pytest.raises(ns.NativeError):
        ns.safe_extract(bad, tmp_path / "out2")
    assert not (tmp_path / "evil").exists()
    link = tmp_path / "link.tar.gz"
    make_tar(link, {"a": b"x"}, {"b": "../../etc/passwd"})
    with pytest.raises(ns.NativeError):
        ns.safe_extract(link, tmp_path / "out3")
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(ns.NativeError):
        ns.safe_extract(z, tmp_path / "out4")
    assert not (tmp_path / "evil.txt").exists()


def fake_release(monkeypatch, tmp_path, server_name=None):
    """A one-asset catalog entry whose 'download' is built locally; returns the Binary."""
    data = tmp_path / "asset.tar.gz"
    make_tar(data, {f"./{server_name or ns.SERVER_NAME}": b"#!/bin/sh\n", "./model_specs/x.json": b"{}"})
    a = ns.Asset("audio-v0-bin-test.tar.gz", data.stat().st_size, hashlib.sha256(data.read_bytes()).hexdigest())
    b = ns.Binary("test-metal", "darwin-arm64", "metal", "untested", "", (a,))
    monkeypatch.setattr(ns, "platform_tag", lambda: "darwin-arm64")
    monkeypatch.setattr(ns, "candidates", lambda tag=None: [b])
    monkeypatch.setattr(ns, "version_text", lambda srv: "audio.cpp 0\nbackends: cpu,metal\n")

    def fetch(url, dest, asset, progress):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(data, dest)
    return b, a, fetch


def test_install_verifies_and_registers_engine(tmp_path, monkeypatch):
    b, a, fetch = fake_release(monkeypatch, tmp_path)
    assert ns.server_path() is None and ns.status().problem
    p = ns.Plan(b, None, a.size, [])
    ns.install(p, None, lambda m: None, fetch=fetch)
    assert ns.server_path() is not None and ns.server_path().name == ns.SERVER_NAME
    assert ns.installed_binary()[0].id == "test-metal"
    assert ns.remove() > 0 and ns.server_path() is None


def test_download_checksum_mismatch_is_refused(tmp_path, monkeypatch):
    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(ns.urllib.request, "urlopen", lambda *a, **k: R(b"not what was pinned"))
    asset = ns.Asset("x.zip", 19, "0" * 64)
    with pytest.raises(ns.NativeError, match="checksum"):
        ns._download("https://example.invalid/x.zip", tmp_path / "x.zip", asset, None)
    assert not (tmp_path / "x.zip").exists()


def test_engine_reporting_wrong_backend_is_not_installed(tmp_path, monkeypatch):
    b, a, fetch = fake_release(monkeypatch, tmp_path)
    monkeypatch.setattr(ns, "version_text", lambda srv: "backends: cpu")
    with pytest.raises(ns.NativeError, match="metal"):
        ns.install(ns.Plan(b, None, a.size, []), None, lambda m: None, fetch=fetch)
    assert ns.installed_binary() is None


def test_plan_lists_only_what_is_missing(tmp_path, monkeypatch):
    fake_release(monkeypatch, tmp_path)
    p = ns.plan("q8_0")
    assert p.binary is not None and p.weights is not None and len(p.lines) == 2
    assert p.todo_bytes == p.binary.size + ns.load().weights["q8_0"].size
    with pytest.raises(ns.NativeError):
        ns.plan("fp8")
    monkeypatch.setenv(ns.SERVER_ENV, str(FAKE))
    monkeypatch.setenv("FOLIVOX_NATIVE_BACKEND", "cpu")  # the fakes are a CPU server
    monkeypatch.setenv(ns.MODEL_ENV, str(FAKE))  # a build and a model of your own
    assert ns.plan("q8_0").lines == []


# -- which runtime ------------------------------------------------------------------------------------------------

def test_runtime_precedence_and_validation(tmp_path, monkeypatch):
    assert config.runtime() == "auto"
    write_config(tmp_path, '[runtime]\ninference = "native"\n')
    assert config.runtime() == "native"
    monkeypatch.setenv("FOLIVOX_RUNTIME", "pytorch")
    assert config.runtime() == "pytorch"
    assert config.runtime("native") == "native"
    with pytest.raises(ValueError):
        config.runtime("gpu")


def test_resolve_keeps_pytorch_unless_asked(tmp_path, monkeypatch):
    assert runtime.resolve("cosyvoice3") == "pytorch"  # auto, nothing recorded as checked
    assert runtime.resolve("cosyvoice3", "native") == "native"
    assert runtime.resolve("cosyvoice3", "pytorch") == "pytorch"
    assert runtime.resolve("fish-s2", "native") == "native"  # Fish: picks the native GGUF builds
    assert runtime.resolve("fish-s2") == "pytorch"  # never automatically
    assert runtime.resolve("elevenlabs", "native") == "pytorch"  # a cloud engine has nothing to switch
    b, a, fetch = fake_release(monkeypatch, tmp_path)
    ns.install(ns.Plan(b, None, a.size, []), None, lambda m: None, fetch=fetch)
    monkeypatch.setenv(ns.MODEL_ENV, str(FAKE))
    assert runtime.resolve("cosyvoice3") == "pytorch"
    monkeypatch.setattr(ns.load(), "auto_ok", ["darwin-arm64"])
    assert runtime.resolve("cosyvoice3") == "native"


def test_require_ready_explains(tmp_path):
    with pytest.raises(ProviderError, match="folivox runtime install"):
        runtime.require_ready()


def test_take_key_differs_from_pytorch(tmp_path):
    from folivox.pipeline import SYNTH_VERSION

    s = runtime.take_settings(1.0)
    assert SYNTH_VERSION not in s and s.startswith("cv3-native-") and ns.load().release in s
    assert runtime.take_settings(1.0) != runtime.take_settings(0.9)
    write_config(tmp_path, '[runtime.native]\nweight_type = "f32"\n')
    assert runtime.take_settings(1.0) != s


# -- the engine with a fake server ----------------------------------------------------------------------------------

@pytest.fixture
def fake_engine(tmp_path, monkeypatch):
    srv, model = tmp_path / "audiocpp_server", tmp_path / "m.gguf"
    srv.write_bytes(b"x")
    model.write_bytes(b"x")
    monkeypatch.setenv(ns.SERVER_ENV, str(srv))
    monkeypatch.setenv("FOLIVOX_NATIVE_BACKEND", "cpu")  # the fakes are a CPU server
    monkeypatch.setenv(ns.MODEL_ENV, str(model))
    monkeypatch.setattr(native, "server_command", lambda server: [sys.executable, str(FAKE)])
    monkeypatch.setattr(native.Server, "log_tail", staticmethod(lambda n=600: ""))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "requests.jsonl"))
    wav = tmp_path / "ref.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\0\0" * 24000 * 6)
    monkeypatch.setattr(native, "reference_wav", lambda voice, rate=24000: voice.wav)
    voice = Voice(wav, "Привет, мир.", 6.0)

    def requests():
        p = tmp_path / "requests.jsonl"
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []
    return voice, requests


def test_engine_synthesises_through_the_server(fake_engine):
    voice, requests = fake_engine
    eng = native.NativeCosyVoiceEngine(backend="auto", weights="q8_0", weight_type="f16")
    try:
        assert eng.device.startswith("native:")
        prepared, _ = eng.prepare("Привет, мир! Это проверка.", voice, 7)
        audio, secs = eng.finish(prepared, voice)
        assert audio.dtype == np.float32 and eng.sample_rate == 24000
        assert abs(len(audio) / 24000 - 26 * 0.05) < 0.01
        r = requests()[0]
        assert r["seed"] == 7 and r["reference_text"] == "Привет, мир." and r["voice_ref"] == str(voice.wav)
        assert r["options"]["template_name"] == "zero_shot" and r["model"] == "cosyvoice3"
    finally:
        eng.close()


def test_server_is_shared_and_kept_between_renders(fake_engine):
    voice, requests = fake_engine
    a = native.NativeCosyVoiceEngine()
    a.synthesize("Один.", voice)
    a.close()
    b = native.NativeCosyVoiceEngine()  # within the idle time: the same process, no second model load
    b.synthesize("Два.", voice)
    b.close()
    assert len({r["pid"] for r in requests()}) == 1
    native.shutdown_all()
    assert not a._server.alive()


def test_crashed_server_is_restarted_once(fake_engine, tmp_path, monkeypatch):
    voice, requests = fake_engine
    monkeypatch.setenv("FAKE_MODE", "crash_once")
    monkeypatch.setenv("FAKE_MARK", str(tmp_path / "crashed"))
    eng = native.NativeCosyVoiceEngine()
    try:
        s = eng.synthesize("Сначала упадёт.", voice, seed=1)
        assert len(s.audio) > 0
        assert len({r["pid"] for r in requests()}) == 2
    finally:
        eng.close()


def test_server_error_is_explained(fake_engine, monkeypatch):
    voice, _ = fake_engine
    monkeypatch.setenv("FAKE_MODE", "error")
    eng = native.NativeCosyVoiceEngine()
    try:
        with pytest.raises(ns.NativeError, match="bad reference"):
            eng.synthesize("Текст.", voice)
    finally:
        eng.close()


def test_stuck_server_is_killed(fake_engine, monkeypatch):
    from folivox.tts.base import SynthTimeout

    voice, _ = fake_engine
    monkeypatch.setenv("FAKE_MODE", "hang")
    monkeypatch.setattr(native, "synth_timeout", lambda chars: 1.0)
    eng = native.NativeCosyVoiceEngine()
    try:
        with pytest.raises(SynthTimeout):
            eng.synthesize("Зависнет.", voice)
        assert not eng._server.alive()
    finally:
        eng.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_a_busy_server_is_stopped_without_sigterm(fake_engine, tmp_path, monkeypatch):
    """On SIGTERM audio.cpp frees its model while a request thread still uses it, and that thread aborts: a server
    stopped in the middle of a request (here a stuck one) gets SIGKILL, which it never sees."""
    import signal

    from folivox.tts.base import SynthTimeout

    voice, _ = fake_engine
    mark = tmp_path / "got-sigterm"
    monkeypatch.setenv("FAKE_MODE", "hang")
    monkeypatch.setenv("FAKE_TERM_MARK", str(mark))
    monkeypatch.setattr(native, "synth_timeout", lambda chars: 1.0)
    eng = native.NativeCosyVoiceEngine()
    proc = eng._server.proc
    try:
        with pytest.raises(SynthTimeout):
            eng.synthesize("Зависнет.", voice)
        assert proc.returncode == -signal.SIGKILL
        assert not mark.exists()
    finally:
        eng.close()



@pytest.fixture
def lender(fake_engine, tmp_path, monkeypatch):
    """A server another process would own (here one outside this process's shared servers), lent through borrow_from."""
    owner = native.Server(native.Spec(tmp_path / "audiocpp_server", tmp_path / "m.gguf", "cpu"))
    asked = []

    def lend(spec):
        asked.append(spec)
        owner.start()  # with the test's FAKE_MODE
        return owner.port, owner.proc.pid
    monkeypatch.setattr(native, "_lender", None)
    native.borrow_from(lend)
    yield owner, asked
    owner.stop()


def test_a_borrowed_server_reads_the_fragments_and_is_never_stopped_by_the_borrower(fake_engine, lender):
    voice, requests = fake_engine
    owner, asked = lender
    eng = native.NativeCosyVoiceEngine()
    eng.synthesize("Один.", voice)
    eng.close()
    native.shutdown_all()  # the borrower exits
    assert [r["port"] for r in requests()] == [owner.port]  # its port: on Windows proc.pid can be a launcher's
    assert asked == [eng.spec] and owner.alive()


def test_a_stuck_borrowed_server_is_killed(fake_engine, lender, monkeypatch):
    from folivox.tts.base import SynthTimeout

    voice, _ = fake_engine
    owner, _ = lender
    monkeypatch.setenv("FAKE_MODE", "hang")
    monkeypatch.setattr(native, "synth_timeout", lambda chars: 1.0)
    eng = native.NativeCosyVoiceEngine()
    try:
        with pytest.raises(SynthTimeout):
            eng.synthesize("Зависнет.", voice)
        owner.proc.wait(10)
        assert not owner.alive()  # its owner starts a fresh one for the next job
    finally:
        eng.close()


_CORE_PROBE = """
import json, resource, sys
from pathlib import Path

soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
resource.setrlimit(resource.RLIMIT_CORE, (hard, hard))  # as in the container: unlimited
from folivox import cli
from folivox.tts import native

out = {}

def command():  # stands in for the command typer would run, after main's start-up
    out["self"] = list(resource.getrlimit(resource.RLIMIT_CORE))
    if "--server" in sys.argv:  # an option: main reads a bare first word as a book to render
        native.server_command = lambda server: [sys.executable, FAKE]
        s = native.Server(native.Spec(Path(SERVER), Path(MODEL), "cpu"))
        s.start()
        try:
            limits = Path(f"/proc/{s.proc.pid}/limits").read_text().splitlines()
            out["server"] = next(x for x in limits if x.startswith("Max core file size")).split()[4:6]
        finally:
            s.stop()

cli.app = command
cli.main()
print(json.dumps(out))
"""


def _core_probe(tmp_path, *args):
    import resource

    if resource.getrlimit(resource.RLIMIT_CORE)[1] == 0:
        pytest.skip("this shell allows no core file at all, so a limit of 0 cannot be told apart")
    srv, model = tmp_path / "audiocpp_server", tmp_path / "m.gguf"
    srv.write_bytes(b"x")
    model.write_bytes(b"x")
    code = f"FAKE, SERVER, MODEL = {str(FAKE)!r}, {str(srv)!r}, {str(model)!r}\n" + _CORE_PROBE
    env = {**os.environ, ns.DIR_ENV: str(tmp_path / "native")}
    r = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(os.name == "nt", reason="RLIMIT_CORE is POSIX")
def test_the_cli_forbids_core_files_before_any_command(tmp_path):
    """A crashed server with a model loaded dumped 1.6 to 12.8 GB next to the engine. folivox's start-up sets its
    own core limit to 0, soft and hard, before the command runs, whatever it inherited (unlimited in the container)."""
    assert _core_probe(tmp_path)["self"] == [0, 0]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/<pid>/limits")
def test_a_server_started_by_folivox_writes_no_core_file(tmp_path):
    """The audio.cpp server (here the fake, a real child process) inherits the limit: its own reads 0."""
    assert _core_probe(tmp_path, "--server")["server"] == ["0", "0"]


def test_engine_without_install_says_what_to_do():
    with pytest.raises(ns.NativeError, match="folivox runtime install"):
        native.NativeCosyVoiceEngine()


def test_bad_weight_type_is_refused(fake_engine):
    with pytest.raises(ns.NativeError, match="weight_type"):
        native.NativeCosyVoiceEngine(weight_type="int3")


def test_load_engine_picks_native(fake_engine, tmp_path):
    from folivox.pipeline import Events, RenderOptions, load_engine

    eng = load_engine(RenderOptions(output=tmp_path / "o.m4b", runtime="native"), Events())
    try:
        assert isinstance(eng, native.NativeCosyVoiceEngine)
    finally:
        eng.close()


def test_decode_wav_handles_stereo_and_rejects_garbage():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.array([[1000, 3000]] * 10, "<i2").tobytes())
    x, sr = native.decode_wav(buf.getvalue())
    assert sr == 16000 and x.shape == (10,) and abs(x[0] - 2000 / 32768) < 1e-6
    with pytest.raises(ns.NativeError):
        native.decode_wav(b"no audio here")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_speed_change_shortens_audio():
    x = np.sin(np.arange(24000 * 2) / 20).astype(np.float32)
    y = native.change_speed(x, 24000, 2.0)
    assert 0.45 < len(y) / len(x) < 0.55
    assert native.change_speed(x, 24000, 1.0) is x


# -- diagnostics and uninstall -------------------------------------------------------------------------------------

def test_doctor_and_uninstall_know_the_runtime(tmp_path, monkeypatch):
    from folivox import diag

    n = diag.native_summary()
    assert n["release"] == ns.load().release and "error" not in n
    assert "Native:" in diag.render_report_text({**diag.report(), "native_runtime": n})
    data = tmp_path / "data"
    (data / "native" / "bin").mkdir(parents=True)
    (data / "native" / "bin" / "f").write_bytes(b"x" * 5)
    monkeypatch.setattr(uninstall, "data_dir", lambda: data)
    assert any("Native runtime" in i.label for i in uninstall.plan())


# -- Fish models on the native runtime ------------------------------------------------------------------------------

def test_native_fish_builds_are_in_the_catalog():
    from folivox.tts import builds

    cat = builds.load()
    nat = [b for b in cat.builds if b.backend == "native"]
    assert {b.id for b in nat} == {"s2pro-native-q8", "s2pro-native-bf16", "drama3-native-q2", "drama3-native-q3"}
    for b in nat:
        assert b.status == "untested" and b.files[0]["path"].endswith(".gguf") and len(b.files[0]["sha256"]) == 64
        assert b.size_bytes == b.files[0]["size"] and set(b.platforms) >= {"darwin-arm64", "windows-x86_64"}
    assert builds.is_trusted_org("audio-cpp/audio.cpp-gguf", cat)
    assert not builds.is_trusted_org("Jmica/Drama-3-GGUF", cat)


def test_build_choice_native_only_when_asked():
    from folivox.tts import builds

    win = builds.Hardware("windows", "x86_64", 64.0, 40.0)
    mac = builds.Hardware("darwin", "arm64", 64.0, 50.0)
    assert builds.build_for("fish-s2", None, mac).backend == "mlx"  # the default stays MLX
    assert builds.build_for("fish-s2", None, mac, runtime="native").id == "s2pro-native-q8"
    assert builds.build_for("fish-drama3", None, mac, runtime="native").id.startswith("drama3-native-")
    assert builds.build_for("fish-s2", None, win, runtime="native").id == "s2pro-native-q8"
    with pytest.raises(builds.CatalogError):  # nothing tested for Windows without the native runtime
        builds.build_for("fish-s2", None, win)
    small = builds.Hardware("darwin", "arm64", 16.0, 9.0)
    with pytest.raises(builds.CatalogError):
        builds.build_for("fish-drama3", None, small, runtime="native")


def test_native_fish_engine_round_trip(fake_engine, tmp_path, monkeypatch):
    from folivox.tts import builds, fish, fish_setup, licences

    voice, requests = fake_engine
    monkeypatch.setattr(builds, "detect_hardware", lambda: builds.Hardware("darwin", "arm64", 64.0, 50.0))
    monkeypatch.setattr(fish_setup, "is_ready", lambda b: True)
    monkeypatch.setattr(licences, "require", lambda b: None)
    monkeypatch.setattr(fish, "to_reference_wav", lambda src, dst: Path(src))
    monkeypatch.setattr(builds, "weights_dir", lambda b: tmp_path / "w")
    eng = fish.FishS2Engine(build="auto", runtime="native")
    try:
        assert eng.native and eng.build.id == "s2pro-native-q8"
        s = eng.synthesize("Это Fish.", voice, seed=3)
        assert len(s.audio) > 0 and eng.sample_rate == 24000 and eng.device.startswith("native:")
        r = requests()[0]
        assert r["model"] == "fish_audio" and r["seed"] == 3
        # tags stay whole and a fragment is one generation, so a leading tag covers all of it
        assert r["options"] == {"text_chunk_mode": "tag_aware", "text_chunk_size": str(native.FISH_TEXT_CHUNK)}
    finally:
        eng.close()
    # Drama 3 keeps the server's own chunks: one 600-character generation would stop at its frame budget
    d3 = native.Server(native.Spec(tmp_path / "audiocpp_server", tmp_path / "m.gguf", "cpu", family="fish_drama3"))
    d3.start()
    try:
        d3.speech("[sighs] Это Drama.", voice.wav, voice.transcript, 3, 30)
    finally:
        d3.stop()
    r = requests()[-1]
    assert r["model"] == "fish_drama3" and "options" not in r


def test_the_s2_server_keeps_several_references(fake_engine, tmp_path, monkeypatch):
    """A book read by several speakers alternates voices; with audio.cpp's default of one prepared reference the S2
    server re-encodes the sample at every change of voice."""
    from folivox.tts import builds, fish, fish_setup, licences

    voice, _ = fake_engine
    monkeypatch.setenv("FAKE_CONFIG_LOG", str(tmp_path / "configs.jsonl"))
    monkeypatch.setattr(builds, "detect_hardware", lambda: builds.Hardware("darwin", "arm64", 64.0, 50.0))
    monkeypatch.setattr(fish_setup, "is_ready", lambda b: True)
    monkeypatch.setattr(licences, "require", lambda b: None)
    monkeypatch.setattr(fish, "to_reference_wav", lambda src, dst: Path(src))
    monkeypatch.setattr(builds, "weights_dir", lambda b: tmp_path / "w")
    engine = fish.FishS2Engine(build="auto", runtime="native")
    try:
        engine.synthesize("Two voices.", voice, seed=3)
    finally:
        engine.close()
    cfg = json.loads((tmp_path / "configs.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    (model,) = cfg["models"]
    assert model["family"] == "fish_audio"
    assert model["session_options"]["fish_audio.reference_cache_slots"] >= 4


def _declare(server: Path, family: str, *names: str) -> None:
    """A model_specs/<family>.json beside a (fake) server, in the layout of audio.cpp's releases, declaring these
    session options."""
    specs = server.parent / "model_specs"
    specs.mkdir(exist_ok=True)
    session = [{"name": n, "type": "int", "required": False} for n in names]
    (specs / f"{family}.json").write_text(json.dumps({"family": family, "options": {"session": session}}),
                                          encoding="utf-8")


def _native_fish_started(engine_cls, tmp_path) -> dict:
    """The session options a native Fish engine started its (fake) server with."""
    engine = engine_cls(build="auto", runtime="native")
    try:
        engine.synthesize("One voice.", Voice(tmp_path / "ref.wav", "Hello.", 6.0), seed=3)
    finally:
        engine.close()
        native.shutdown_all()
    cfg = json.loads((tmp_path / "configs.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    return cfg["models"][0]["session_options"]


@pytest.fixture
def native_fish(fake_engine, tmp_path, monkeypatch):
    from folivox.tts import builds, fish, fish_setup, licences

    monkeypatch.setenv("FAKE_CONFIG_LOG", str(tmp_path / "configs.jsonl"))
    monkeypatch.setattr(builds, "detect_hardware", lambda: builds.Hardware("darwin", "arm64", 64.0, 50.0))
    monkeypatch.setattr(fish_setup, "is_ready", lambda b: True)
    monkeypatch.setattr(licences, "require", lambda b: None)
    monkeypatch.setattr(fish, "to_reference_wav", lambda src, dst: Path(src))
    monkeypatch.setattr(builds, "weights_dir", lambda b: tmp_path / "w")
    return fish


def test_s2_gets_the_newer_session_options_only_from_a_server_that_declares_them(native_fish, tmp_path):
    """The codec window with its overlap, and encoded reference voices kept on disk: an older release, which does not
    declare them (or whose model spec cannot be read), is started as before."""
    old = _native_fish_started(native_fish.FishS2Engine, tmp_path)
    assert set(old) == {"fish_audio.reference_cache_slots"}
    _declare(tmp_path / "audiocpp_server", "fish_audio", "reference_cache_slots", "codec_window_frames",
             "codec_overlap", "reference_cache_dir", "cpu_expert_mmap")
    new = _native_fish_started(native_fish.FishS2Engine, tmp_path)
    assert new == {"fish_audio.reference_cache_slots": old["fish_audio.reference_cache_slots"],
                   "fish_audio.codec_window_frames": 32, "fish_audio.codec_overlap": True,
                   "fish_audio.reference_cache_dir": str(ns.root() / "reference-cache")}  # S2 has no experts
    (tmp_path / "model_specs" / "fish_audio.json").write_text("{not json", encoding="utf-8")
    assert _native_fish_started(native_fish.FishS2Engine, tmp_path) == old  # unreadable: nothing newer is sent


def test_drama3_gets_the_newer_session_options_only_from_a_server_that_declares_them(native_fish, tmp_path):
    """Drama 3 also reuses the prefill on a retake and reads its CPU expert banks from the GGUF's mapping."""
    assert _native_fish_started(native_fish.FishDrama3Engine, tmp_path) == {}
    _declare(tmp_path / "audiocpp_server", "fish_drama3", "cpu_expert_layers", "codec_window_frames")
    assert _native_fish_started(native_fish.FishDrama3Engine, tmp_path) == {"fish_drama3.codec_window_frames": 32}
    _declare(tmp_path / "audiocpp_server", "fish_drama3", "cpu_expert_layers", "codec_window_frames",
             "codec_overlap", "reuse_prefill", "cpu_expert_mmap", "reference_cache_dir")
    assert _native_fish_started(native_fish.FishDrama3Engine, tmp_path) == {
        "fish_drama3.codec_window_frames": 32, "fish_drama3.codec_overlap": True,
        "fish_drama3.reuse_prefill": True, "fish_drama3.cpu_expert_mmap": True}


def test_native_fish_slower_than_mlx_is_said_so():
    from folivox.tts import builds

    cat = builds.load()
    assert "MLX build was faster" in builds.speed_note(cat.build("s2pro-native-bf16"), cat)
    assert builds.speed_note(cat.build("drama3-mlx-4bit"), cat) == ""
    assert builds.measured_rtf(cat.build("s2pro-native-q8")) == 2.52


def test_sources_and_build_recipes_are_recorded():
    src = ns.sources()
    assert src["drama3"]["commit"] and len(src["drama3"]["commit"]) == 40 and src["drama3_fork"]["commit"]
    assert {"macos", "linux-cuda", "linux-vulkan", "windows-cuda", "windows-vulkan", "amd-hip"} <= set(src["build"])
    from folivox.tts import native_build

    assert any("build_metal.sh" in x for x in native_build.platform_recipe("darwin-arm64"))
    assert any("build_windows.ps1" in x for x in native_build.platform_recipe("win32-x64"))
    assert any("CUDA_ARCHITECTURES" in x for x in native_build.platform_recipe("linux-x64"))
    assert ns.load().recheck["after_days"] == 60


def test_own_build_is_found(tmp_path, monkeypatch):
    from folivox.tts import native_build

    monkeypatch.delenv(ns.SERVER_ENV, raising=False)
    assert native_build.own_server() is None
    d = native_build.own_dir("drama3")
    d.mkdir(parents=True)
    (d / ns.SERVER_NAME).write_bytes(b"x")
    (d / ns.READY).write_text('{"commit": "x"}')
    assert native_build.own_server() == d / ns.SERVER_NAME
    assert ns.own_server_for("fish_drama3") == d / ns.SERVER_NAME and ns.own_server_for("fish_audio") is None
    assert ns.remove() >= 0 and native_build.own_server() is None


def test_build_refuses_where_it_was_not_run(monkeypatch):
    from folivox.tts import native_build

    monkeypatch.setattr(ns, "platform_tag", lambda: "linux-x64")
    assert "build-help" in native_build.can_build_here()
    with pytest.raises(ns.NativeError):
        native_build.build()


def test_cli_build_help_and_status_say_where_things_come_from():
    from typer.testing import CliRunner

    from folivox.cli_runtime import runtime_app

    r = CliRunner().invoke(runtime_app, ["build-help", "linux-cuda"])
    assert r.exit_code == 0 and "CUDA" in r.output and "0xShug0/audio.cpp" in r.output
    assert "Jmica/Drama-3-GGUF" in r.output
    assert CliRunner().invoke(runtime_app, ["build-help", "beos"]).exit_code == 2
    s = CliRunner().invoke(runtime_app, [])
    assert s.exit_code == 0 and ("measure" in s.output.lower() or "faster" in s.output.lower())


def test_bench_report_is_shareable_and_private():
    from folivox import bench

    rows = [{"device": "native", "actual": "native:metal", "rtf": 0.6, "chars_per_s": 20.0, "load_s": 14,
             "warmup_s": 5, "runtime": "audio.cpp (native)", "detail": "v0.9.4-macos-arm64-metal, backend metal",
             "audio_s": 33.0, "synth_s": 19.8, "chars": 440, "ram_peak_gb": 2.5, "ram_where": "engine process",
             "gpu_card_peak_gb": 3.2},
            {"device": "cuda", "error": "no kernel image"}]
    text = bench.report_text(rows, "cosyvoice3", "ru")
    assert "RTF 0.60" in text and "FAILED no kernel image" in text and "audio.cpp release" in text
    assert "native — OK, audio.cpp (native)" in text and "1.7x faster than real time" in text
    assert "NVIDIA card +3.2 GB" in text and "RAM peak 2.5 GB (engine process)" in text
    assert "/Users/" not in text and "token" not in text.lower()


_VULKAN_LIST = """ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = AMD Radeon(TM) Graphics (AMD proprietary driver) | uma: 1
available_devices=3
Vulkan:0 "AMD Radeon(TM) Graphics" [IGPU]
Vulkan:1 "NVIDIA GeForce RTX 3050 Laptop GPU" [GPU]
CPU:0 "AMD Ryzen 9 5900HX with Radeon Graphics        " [CPU]
select with: --backend <cuda|hip|vulkan|metal|cpu> --device <index>
"""


def _fake_run(out, code=0):
    def run(cmd, **kw):
        assert "--list-devices" in cmd
        return types.SimpleNamespace(returncode=code, stdout=out, stderr="")
    return run


def test_list_devices_parses_only_the_asked_backend(tmp_path):
    devs = ns.list_devices(tmp_path / "srv", "vulkan", run=_fake_run(_VULKAN_LIST))
    assert [(d.index, d.kind) for d in devs] == [(0, "IGPU"), (1, "GPU")]
    assert devs[1].name == "NVIDIA GeForce RTX 3050 Laptop GPU"


def test_pick_device_prefers_discrete_over_integrated(tmp_path):
    devs = ns.list_devices(tmp_path / "srv", "vulkan", run=_fake_run(_VULKAN_LIST))
    assert ns.pick_device(devs).index == 1
    assert ns.pick_device(devs, "0").index == 0  # an explicit number wins
    assert ns.pick_device(devs, "7") is None
    assert ns.pick_device(devs[:1]).index == 0  # only an integrated GPU: use it


def test_choose_device_env_and_backends(tmp_path, monkeypatch):
    lister = lambda server, be: ns.list_devices(server, be, run=_fake_run(_VULKAN_LIST))  # noqa: E731
    monkeypatch.delenv(ns.DEVICE_ENV, raising=False)
    assert ns.choose_device(tmp_path / "srv", "vulkan", "auto", lister=lister) == 1
    assert ns.choose_device(tmp_path / "srv", "cuda", "auto", lister=lister) is None
    monkeypatch.setenv(ns.DEVICE_ENV, "0")
    assert ns.choose_device(tmp_path / "srv", "vulkan", "auto", lister=lister) == 0


def test_server_passes_device(tmp_path, monkeypatch):
    seen = {}

    class P:
        def poll(self): return 1
        returncode = 1

    def popen(cmd, **kw):
        seen["cmd"] = cmd
        return P()

    monkeypatch.setattr(native.subprocess, "Popen", popen)
    s = native.Server(native.Spec(tmp_path / "srv", tmp_path / "m.gguf", "vulkan", device=1))
    with pytest.raises(ns.NativeError):
        s.start()
    assert seen["cmd"][seen["cmd"].index("--device") + 1] == "1"


def test_list_devices_unknown_output_is_none(tmp_path):
    assert ns.list_devices(tmp_path / "srv", "vulkan", run=_fake_run("something new\n")) is None


def test_require_gpu_explains_a_vulkan_without_gpu(tmp_path):
    none_found = "available_devices=1\nCPU:0 \"Some CPU\" [CPU]\n"
    lister = lambda server, be: ns.list_devices(server, be, run=_fake_run(none_found))  # noqa: E731
    with pytest.raises(ns.NativeError, match="no vulkan driver for any GPU"):
        ns.require_gpu(tmp_path / "srv", "vulkan", lister=lister, seen=lambda: None)
    with pytest.raises(ns.NativeError, match="RTX 3070.*no vulkan driver for it"):
        ns.require_gpu(tmp_path / "srv", "vulkan", lister=lister, seen=lambda: "NVIDIA RTX 3070 (seen by NVML)")
    ns.require_gpu(tmp_path / "srv", "cuda", lister=lister)  # other backends are not checked
    ns.require_gpu(tmp_path / "srv", "vulkan", lister=lambda s, b: None)  # unknown output: do not block
    ok = lambda server, be: ns.list_devices(server, be, run=_fake_run(_VULKAN_LIST))  # noqa: E731
    ns.require_gpu(tmp_path / "srv", "vulkan", lister=ok)


@pytest.mark.parametrize("code", [-4, 132, 0xC0000005 - 2**32])
def test_a_crashing_device_listing_means_no_gpu(tmp_path, code):
    lister = lambda server, be: ns.list_devices(server, be, run=_fake_run("", code))  # noqa: E731
    assert lister(tmp_path / "srv", "vulkan") == []
    with pytest.raises(ns.NativeError, match="no vulkan driver"):
        ns.require_gpu(tmp_path / "srv", "vulkan", lister=lister, seen=lambda: None)


def test_bench_report_says_slower_than_real_time_and_unmeasured_memory():
    from folivox import bench

    text = bench.report_text([{"device": "cpu", "actual": "cpu", "rtf": 2.4, "chars_per_s": 5.0, "load_s": 9,
                               "warmup_s": 3}], "cosyvoice3", "en")
    assert "2.4x SLOWER than real time" in text and "not measured for this device" in text


def test_gpu_watch_reports_the_peak_above_the_start():
    from folivox import bench

    seq = iter([1000, 1000, 3048, 2500, 2000, 2000, 2000, 2000])
    w = bench.GpuWatch(every=0.01, read=lambda: next(seq, 2000))
    w.start()
    import time as _t

    _t.sleep(0.2)
    assert abs(w.finish() - 2.0) < 1e-6  # 3048 - 1000 MiB
    assert bench.GpuWatch(read=lambda: None).finish() is None


def test_gpu_watch_samples_through_nvml_in_process_not_nvidia_smi(fake_nvml):
    """#33: the sampler ran nvidia-smi every 0.5 s, a new process (and, under WSL2, a new NVML client) per sample. It
    reads this process's NVML session, which stays open: one init, no shutdown, every card counted in each sample."""
    import time

    from folivox import bench

    used = {0: iter([500, 500, 900]), 1: iter([500, 2548, 600])}
    fake_nvml.cards = [("card A", 12288, 0), ("card B", 12288, 0)]
    real = fake_nvml.nvmlDeviceGetMemoryInfo_v2

    def memory(h, m):
        real(h, m)
        m._obj.used = next(used[h.value - 1], 500) * 2**20
        return 0

    fake_nvml.nvmlDeviceGetMemoryInfo_v2 = memory
    w = bench.GpuWatch(every=0.01)
    w.start()
    time.sleep(0.2)
    assert abs(w.finish() - 2.0) < 1e-6  # (500 + 2548) - (500 + 500) MiB
    assert fake_nvml.calls == ["init"] and w.source == "NVML"
    bench.GpuWatch(every=10).finish()
    assert fake_nvml.calls == ["init"]  # a second watch reuses the session


def test_gpu_watch_counts_used_memory_as_nvidia_smi_does(monkeypatch, fake_nvml):
    """Read on an idle RTX 3080 Ti: NVML's first memory call counts the driver's reserved memory as used (566 MiB),
    where nvidia-smi said 363. nvidia-smi reads the version 2 call, which reports the reserved memory apart."""
    import ctypes

    from folivox import bench, nvml

    def v2(h, mem):
        if mem._obj.version != ctypes.sizeof(mem._obj) | 2 << 24:
            return 25  # NVML_ERROR_ARGUMENT_VERSION_MISMATCH
        mem._obj.reserved, mem._obj.used = 203 * 2**20, 363 * 2**20
        return 0

    def v1(h, mem):
        mem._obj.used = 566 * 2**20
        return 0

    fake_nvml.nvmlDeviceGetMemoryInfo_v2, fake_nvml.nvmlDeviceGetMemoryInfo = v2, v1
    assert bench.GpuWatch(every=10).base == 363
    del fake_nvml.nvmlDeviceGetMemoryInfo_v2  # a driver before 510 has only the first call
    monkeypatch.setattr(type(fake_nvml), "nvmlDeviceGetMemoryInfo_v2", None)
    monkeypatch.setattr(nvml, "_opened", [])
    assert bench.GpuWatch(every=10).base == 566


def test_gpu_watch_without_nvml_measures_nothing_and_starts_nothing():
    import time

    from folivox import bench

    w = bench.GpuWatch(every=0.01)
    w.start()
    time.sleep(0.05)
    assert w.finish() is None and w.source == "NVML"
    row = {"device": "native", "actual": "native:cuda", "rtf": 0.5, "chars_per_s": 20.0, "load_s": 9,
           "warmup_s": 3, "gpu_card_peak_gb": 3.2, "gpu_card_source": "NVML"}
    assert "+3.2 GB at peak (whole card, from NVML)" in bench.report_text([row], "cosyvoice3", "en")


def test_bench_header_names_the_nvidia_card_without_pytorch(monkeypatch):
    from folivox import bench, diag

    monkeypatch.setattr(diag, "hardware", lambda: {"cores": 8, "ram_gb": 16.0, "gpu": None, "vram_gb": None})
    monkeypatch.setattr(bench, "nvidia_cards", lambda: "NVIDIA GeForce RTX 3070 8.0 GB, driver 561.09")
    text = bench.report_text([{"device": "cpu", "error": "x"}], "cosyvoice3", "en")
    assert "GPU: NVIDIA GeForce RTX 3070 8.0 GB, driver 561.09" in text


def test_server_env_puts_bundled_cuda_libraries_first(tmp_path, monkeypatch):
    monkeypatch.setattr(ns.sys, "platform", "linux")
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "libcudart.so.12").write_bytes(b"")
    env = ns.server_env(tmp_path / "audiocpp_server", base={"LD_LIBRARY_PATH": "/opt/x"})
    value = env["LD_LIBRARY_PATH"]  # not split on ":": a Windows path has one after the drive letter
    assert value.startswith(str(tmp_path / "lib") + ":") and value.endswith(":/opt/x")
    monkeypatch.setattr(ns.sys, "platform", "win32")
    assert "LD_LIBRARY_PATH" not in ns.server_env(tmp_path / "audiocpp_server", base={})


@pytest.mark.parametrize("model_gb,gpu_gb,expect", [
    (15.88, 16.0, 9),  # Q2 (GiB) on a 16 GB card: upstream starts at 8
    (18.93, 16.0, 15),  # Q3: 12 upstream
    (15.88, 12.0, 21),  # RTX 3060 12 GB (#8)
    (15.88, 24.0, 0),
    (15.88, None, None),
])
def test_drama3_cpu_expert_layers(model_gb, gpu_gb, expect):
    assert ns.drama3_cpu_expert_layers(model_gb, gpu_gb) == expect


def test_drama3_layers_leave_room_for_the_quality_check(tmp_path, monkeypatch):
    """2026-12-01, RTX 3080 Ti (12,288 MiB), Q3 build: Folivox kept 25 expert layers on the CPU and forgot the Whisper
    model the render's QA holds on the same card; the card spilled into the host's shared memory and a pass of three
    fragments took 202 s against 101 s at 30 layers. Whisper's measured peak (2,348 MiB) now counts, and a card under
    8 GB keeps Whisper on the CPU."""
    monkeypatch.delenv("FOLIVOX_DRAMA3_CPU_EXPERT_LAYERS", raising=False)
    q3 = 20_325_204_480  # drama-3-backbone-8bit-experts-Q3_K_S.gguf, bytes
    assert ns.drama3_residents_gb(12.0) == pytest.approx(2348 / 1024)
    assert ns.drama3_cpu_expert_layers(q3 / 2**30, 12.0, ns.drama3_residents_gb(12.0)) == 31
    assert ns.drama3_residents_gb(6.0) == 0 and ns.drama3_residents_gb(None) == 0
    gguf = tmp_path / "d.gguf"
    gguf.touch()
    if sys.platform == "win32":  # Python extends a file there by writing zeros; a sparse file and SetEndOfFile do not
        for args in (("sparse", "setflag", str(gguf)), ("file", "seteof", str(gguf), str(q3))):
            subprocess.run(["fsutil", *args], check=True, capture_output=True)
    else:
        with gguf.open("r+b") as f:  # sparse: only its size is read
            f.truncate(q3)
    monkeypatch.setattr(ns, "nvidia_memory_gb", lambda index=None: 12.0)
    assert ns.drama3_options(gguf, "cuda", 0) == (("fish_drama3.cpu_expert_layers", 31),)


def test_drama3_options_follow_setting(tmp_path, monkeypatch):
    monkeypatch.delenv("FOLIVOX_DRAMA3_CPU_EXPERT_LAYERS", raising=False)
    gguf = tmp_path / "d.gguf"
    gguf.write_bytes(b"")
    assert ns.drama3_options(gguf, "metal", None) == ()
    assert ns.drama3_options(gguf, "metal", None, configured=6) == (("fish_drama3.cpu_expert_layers", 6),)
    monkeypatch.setenv("FOLIVOX_DRAMA3_CPU_EXPERT_LAYERS", "12")
    assert ns.drama3_options(gguf, "cuda", 0) == (("fish_drama3.cpu_expert_layers", 12),)


def test_native_fit_uses_gpu_memory():
    """#8: on an NVIDIA card the native builds are judged by its memory, not by the system's."""
    from folivox.tts import builds

    cat = builds.load()
    rtx3060 = builds.Hardware("linux", "x86_64", 42.0, 38.0, 12.0)
    assert builds.fit(cat.build("s2pro-native-q8"), rtx3060).level == "ok"
    assert builds.fit(cat.build("s2pro-native-bf16"), rtx3060).level == "no"
    d = builds.fit(cat.build("drama3-native-q2"), rtx3060)
    assert d.level == "tight" and "expert layers" in d.message
    assert builds.fit(cat.build("drama3-native-q2"), builds.Hardware("linux", "x86_64", 16.0, 14.0, 4.0)).level == "no"


def test_runtime_advice_needs_a_pytorch_baseline():
    from folivox.tts import runtime

    # linux-x64 has a native-only measurement (no PyTorch run to compare with): no advice, and no crash
    assert runtime.advice("linux-x64")["level"] == "unmeasured"
    assert runtime.advice("darwin-arm64")["level"] in ("try", "unmeasured")


# ---- the backend of a named server (FOLIVOX_NATIVE_SERVER: your own build) ------------------------------------------


def test_a_named_server_without_its_backend_is_refused_never_run_on_the_cpu(tmp_path, monkeypatch):
    # your own server named, no install record: the backend was then read from that missing record as "cpu" and every
    # render ran on the CPU
    monkeypatch.setenv(ns.SERVER_ENV, str(FAKE))
    monkeypatch.delenv("FOLIVOX_NATIVE_BACKEND", raising=False)
    monkeypatch.setattr(ns, "installed_binary", lambda backend="auto": None)
    with pytest.raises(ns.NativeError, match="FOLIVOX_NATIVE_BACKEND"):
        ns.server_backend()  # was "cpu"
    monkeypatch.setenv("FOLIVOX_NATIVE_BACKEND", "gpu")
    with pytest.raises(ns.NativeError, match="got 'gpu'"):
        ns.server_backend()


def test_a_named_server_runs_on_the_backend_its_variable_says(monkeypatch):
    monkeypatch.setenv(ns.SERVER_ENV, str(FAKE))
    monkeypatch.setenv(ns.BACKEND_ENV, "CUDA")
    monkeypatch.setattr(ns, "installed_binary", lambda backend="auto": (_ for _ in ()).throw(AssertionError("read")))
    assert ns.server_backend() == "cuda"
    assert ns.server_backend("vulkan") == "vulkan"  # an explicit choice still wins


def test_without_a_named_server_the_installed_build_still_says_the_backend(monkeypatch):
    monkeypatch.delenv(ns.SERVER_ENV, raising=False)
    monkeypatch.delenv(ns.BACKEND_ENV, raising=False)
    build = ns.candidates("linux-x64")[0]
    monkeypatch.setattr(ns, "installed_binary", lambda backend="auto": (build, FAKE))
    assert ns.env_backend() is None
    assert ns.server_backend() == build.backend


def test_the_studio_health_check_fails_while_the_named_server_has_no_backend(tmp_path, monkeypatch, capsys):
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from folivox.ui.app import create_app

    monkeypatch.setenv(ns.SERVER_ENV, str(FAKE))
    monkeypatch.delenv(ns.BACKEND_ENV, raising=False)
    c = TestClient(create_app(data_dir=tmp_path))
    assert c.get("/healthz").status_code == 503
    assert "FOLIVOX_NATIVE_BACKEND" in capsys.readouterr().err  # said once, at startup
    monkeypatch.setenv(ns.BACKEND_ENV, "cuda")
    assert TestClient(create_app(data_dir=tmp_path / "b")).get("/healthz").json() == {"ok": True}


@pytest.mark.parametrize(("mode", "seed", "count", "error"), [
    ("empty_tokens", 9, 2, None),
    ("empty_tokens", 5, 6, None),
    ("empty_tokens", 4, 6, "requires generated speech tokens"),
    ("server_error", 9, 1, "unrelated failure"),
])
def test_cosyvoice_empty_tokens(fake_engine, monkeypatch, mode, seed, count, error):
    voice, requests = fake_engine
    monkeypatch.setenv("FAKE_MODE", mode)
    eng = native.NativeCosyVoiceEngine()
    try:
        if error:
            with pytest.raises(ns.NativeError, match=error):
                eng.synthesize("Ah.", voice, seed=seed)
        else:
            assert len(eng.synthesize("Ah.", voice, seed=seed).audio) > 0
        assert [r["seed"] for r in requests()] == list(range(seed, seed + count))
        assert len({r["pid"] for r in requests()}) == 1
    finally:
        eng.close()
