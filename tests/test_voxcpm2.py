"""VoxCPM2 on the native runtime: its model in the catalog, the engine, what its text is made of, and its reference
encoder's room. No server, no weights: a sparse file stands in for the model."""
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from folivox.book import Block, BlockKind, Book, Section
from folivox.journal import Journal
from folivox.tts import native
from folivox.tts import native_setup as ns

# Sentences VoxCPM2 read short on every seed: the words in parentheses and after the sentence's last dash were left
# out (A Scandal in Bohemia).
F012 = ("One night—it was on the twentieth of March, eighteen eighty-eight—I was returning from a journey to a patient "
        "(for I had now returned to civil practice), when my way led me through Baker Street.")
F112 = "I was mad—insane."
F133 = "Rather than I should marry another woman, there are no lengths to which she would not go—none."
MODEL = "VoxCPM2-GGUF/voxcpm2-q8_0.gguf"
MODEL_SIZE = 2955007488


@pytest.fixture(autouse=True)
def private(tmp_path, monkeypatch):
    from folivox import config

    for k in ("FOLIVOX_RUNTIME", ns.SERVER_ENV, ns.MODEL_ENV, ns.BACKEND_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FOLIVOX_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv(ns.DIR_ENV, str(tmp_path / "native"))
    config.load.cache_clear()
    yield
    native.shutdown_all()
    config.load.cache_clear()


def installed(tmp_path, monkeypatch, *declared: str):
    """A (fake) server whose model_specs/voxcpm2.json declares ``declared``, and the model file at its pinned size."""
    server = tmp_path / "bin" / "audiocpp_server"
    (server.parent / "model_specs").mkdir(parents=True)
    server.write_bytes(b"x")
    (server.parent / "model_specs" / "voxcpm2.json").write_text(
        json.dumps({"options": {"session": [{"name": n} for n in declared]}}), encoding="utf-8")
    monkeypatch.setenv(ns.SERVER_ENV, str(server))
    monkeypatch.setenv(ns.BACKEND_ENV, "cpu")
    model = ns.weights_dir() / MODEL
    model.parent.mkdir(parents=True, exist_ok=True)
    model.touch()
    if sys.platform == "win32":  # Python extends a file there by writing zeros; a sparse file and SetEndOfFile do not
        for args in (("sparse", "setflag", str(model)), ("file", "seteof", str(model), str(MODEL_SIZE))):
            subprocess.run(["fsutil", *args], check=True, capture_output=True)
    else:
        with model.open("r+b") as f:  # sparse, at the pinned size
            f.truncate(MODEL_SIZE)
    return server


class Warnings:
    def __init__(self):
        self.warnings = []

    def warning(self, message):
        self.warnings.append(message)

    def __getattr__(self, name):  # every other event is ignored
        return lambda *a, **k: None


def planned(tmp_path, tts, text, pronounce="", engine=None):
    """The fragments plan() makes of one English paragraph for ``tts``: (model input, quality-control text) of each,
    the take settings, and the warnings."""
    from folivox.pipeline import RenderOptions, plan

    lex = []
    if pronounce:
        lex = [tmp_path / "book.pronounce.txt"]
        lex[0].write_text(pronounce, encoding="utf-8")
    book = Book(title="T", lang="en", sections=[Section(title="One", blocks=[Block(BlockKind.PARAGRAPH, text)])])
    opts = RenderOptions(output=tmp_path / "o.m4b", tts=tts, lang="en", stress="none", pronounce=lex)
    j, ev = Journal(tmp_path / f"j-{tts}-{len(list(tmp_path.iterdir()))}"), Warnings()
    plan(book, opts, j, "v", ev, engine)
    out = [(c.text, c.source) for c in j.chunks() if c.kind == "p"]
    settings = j.meta("settings")
    j.close()
    return out, settings, ev.warnings


# ------------------------------------------------------------------ catalog and install


def test_an_install_plans_voxcpm2s_model_by_name():
    p = ns.plan("q8_0", model="voxcpm2")
    assert (p.weights.model, p.weights.key, p.weights.path) == ("voxcpm2", "q8_0", MODEL)
    assert any(line.startswith("VoxCPM2 model (q8_0): 3.0 GB from huggingface.co/audio-cpp/audio.cpp-gguf")
               for line in p.lines)
    assert ns.plan("q8_0").weights.title == "CosyVoice 3"  # the default is still CosyVoice 3's
    with pytest.raises(ns.NativeError):
        ns.plan("f32", model="voxcpm2")  # only q8_0 is pinned


def test_voxcpm2_is_ready_only_with_the_server_and_its_whole_model_file(tmp_path, monkeypatch):
    from folivox.tts import voxcpm2

    assert "not installed" in voxcpm2.problem()
    installed(tmp_path, monkeypatch)
    assert voxcpm2.problem() == ""
    with (ns.weights_dir() / MODEL).open("wb") as f:  # a partial download: not the pinned size
        f.truncate(1000)
    assert "folivox runtime install --model voxcpm2" in voxcpm2.problem()
    monkeypatch.setenv(ns.MODEL_ENV, str(tmp_path / "other.gguf"))  # CosyVoice 3's own file is no VoxCPM2 model
    (tmp_path / "other.gguf").write_bytes(b"x")
    assert "not downloaded" in voxcpm2.problem()


def test_the_studio_lists_voxcpm2_once_it_is_installed(tmp_path, monkeypatch):
    pytest.importorskip("starlette")
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    from folivox.ui.app import create_app

    app = create_app(token="t", port=8765, data_dir=tmp_path / "ui", render=lambda b, o, e: o.output)
    c = TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Folivox-Token": "t"})
    assert "voxcpm2" not in [e["name"] for e in c.get("/api/tts/engines").json()["engines"]]
    installed(tmp_path, monkeypatch)
    engines = c.get("/api/tts/engines").json()["engines"]
    assert [e["name"] for e in engines][:2] == ["cosyvoice3", "voxcpm2"]
    assert engines[1]["local"] and not engines[1]["cloud"] and "en" in engines[1]["languages"]


# ------------------------------------------------------------------ the engine


def test_a_render_starts_voxcpm2_with_the_native_settings_and_its_reference_at_441_khz(tmp_path, monkeypatch):
    from folivox import pipeline
    from folivox.tts import voxcpm2

    installed(tmp_path, monkeypatch)
    specs, rates = [], []
    monkeypatch.setattr(native, "reference_wav", lambda voice, rate=24000: rates.append(rate) or voice.wav)
    server = SimpleNamespace(speech=lambda *a: (np.zeros(48000, dtype=np.float32), 48000))
    monkeypatch.setattr(native, "acquire", lambda spec: specs.append(spec) or server)
    monkeypatch.setattr(native, "release", lambda s, idle=None: None)
    opts = pipeline.RenderOptions(output=tmp_path / "o.m4b", tts="voxcpm2", threads=6)
    engine = pipeline.load_engine(opts, Warnings())
    voice = SimpleNamespace(id="v", wav=tmp_path / "v.wav", transcript="t", duration=10.0)
    audio, _ = engine.synthesize_audio("Hello.", voice, 1, 1.0)
    engine.close()
    assert isinstance(engine, voxcpm2.VoxCPM2Engine) and engine.device == "native:cpu"
    assert specs[0].family == "voxcpm2" and specs[0].model == ns.weights_dir() / MODEL and specs[0].threads == 6
    assert rates == [44100] and engine.sample_rate == 48000 and len(audio) == 48000


def test_a_voxcpm2_take_names_its_model_file_and_its_encoders_room(tmp_path, monkeypatch):
    """The same sample and seed read differently at another room: a take kept from one is not reused at the other."""
    _, plain, _ = planned(tmp_path, "voxcpm2", "Hello there.")
    assert plain == "voxcpm2|v1|q8_0@8df1faf274e1|room=240000|speed=1.0"
    installed(tmp_path, monkeypatch, "audiovae_encoder_sample_capacity")
    _, roomy, _ = planned(tmp_path, "voxcpm2", "Hello there.")
    assert roomy == "voxcpm2|v1|q8_0@8df1faf274e1|room=481280|speed=1.0"


# ------------------------------------------------------------------ the reference's room


def test_the_server_gets_room_for_the_longest_sample_folivox_takes(tmp_path, monkeypatch):
    """Samples of 16.0 s and 15.38 s were refused with a 500: audio.cpp reserves 240,000 samples at 16 kHz."""
    from folivox.tts import voice, voxcpm2

    assert not voxcpm2.reference_fits(16.0, voxcpm2.DEFAULT_CAPACITY)
    assert not voxcpm2.reference_fits(15.38, voxcpm2.DEFAULT_CAPACITY)
    assert voxcpm2.reference_fits(14.85, voxcpm2.DEFAULT_CAPACITY)
    assert voxcpm2.CAPACITY % 640 == 0 and voxcpm2.reference_fits(voice.MAX_SECONDS, voxcpm2.CAPACITY)
    installed(tmp_path, monkeypatch)
    assert voxcpm2.spec().options == ()  # a server that does not declare the option keeps its default
    (tmp_path / "bin" / "model_specs" / "voxcpm2.json").write_text(
        json.dumps({"options": {"session": [{"name": "audiovae_encoder_sample_capacity"}]}}), encoding="utf-8")
    assert voxcpm2.spec().options == (("voxcpm2.audiovae_encoder_sample_capacity", voxcpm2.CAPACITY),)


def test_a_sample_the_server_has_no_room_for_is_refused_before_the_request(tmp_path, monkeypatch):
    from folivox.tts import voxcpm2

    sent = []
    monkeypatch.setattr(native, "reference_wav", lambda voice, rate=24000: voice.wav)
    server = SimpleNamespace(speech=lambda *a: sent.append(a) or (np.zeros(4800, dtype=np.float32), 48000))
    monkeypatch.setattr(native, "acquire", lambda s: server)
    monkeypatch.setattr(native, "release", lambda s, idle=None: None)
    voice = SimpleNamespace(id="v", wav=tmp_path / "v.wav", transcript="x", duration=16.0)
    for options, refused in (((), True), ((("voxcpm2.audiovae_encoder_sample_capacity", voxcpm2.CAPACITY),), False)):
        spec = native.Spec(tmp_path / "s", tmp_path / "m", "cuda", "native", None, family="voxcpm2", options=options)
        monkeypatch.setattr(voxcpm2, "spec", lambda *a, spec=spec, **k: spec)
        engine = voxcpm2.VoxCPM2Engine()
        if refused:
            with pytest.raises(native.NativeError, match=r"too long for VoxCPM2 \(16 s; it takes at most 14 s\)"):
                engine.synthesize_audio("Hello.", voice, 0, 1.0)
            assert sent == []  # never asked: no 500
        else:
            engine.synthesize_audio("Hello.", voice, 0, 1.0)
            assert len(sent) == 1


# ------------------------------------------------------------------ pronunciations by what the engine takes


def test_voxcpm2_gets_respellings_and_every_other_engine_what_it_got_before(tmp_path):
    """VoxCPM2 has no phoneme input (it babbles CosyVoice 3's tokens): it gets the respelling, and a word given only as
    phonemes respelled from them. CosyVoice 3 keeps its tokens; an online engine keeps the word as written (its text,
    and so its bill, unchanged)."""
    lex = "Kvothe* = /K W OW1 TH/\nAhriman = /AA1 R IH0 M AH0 N/\nQuill = /K W IH1 L/ | Kwill\n"
    text = "Kvothe's friend Ahriman met Quill."
    (vox,), _, _ = planned(tmp_path, "voxcpm2", text, lex)
    assert vox == ("Kwohth's friend Ah-rih-muhn met Kwill.", "Kvothe's friend Ahriman met Kwill.")
    (cosy,), _, _ = planned(tmp_path, "cosyvoice3", text, lex)
    assert cosy[0] == "[K][W][OW1][TH]'s friend [AA1][R][IH0][M][AH0][N] met [K][W][IH1][L]."
    cloud = SimpleNamespace(local=False, fragment_chars=300, max_chars=4000, model="m", name="openai",
                            languages=("en",))  # an online engine as plan() sees one
    (online,), _, warnings = planned(tmp_path, "openai", text, lex, engine=cloud)
    assert online[0] == text.replace("Quill", "Kwill")
    assert len(warnings) == 2 and all("an online engine reads it as written" in w for w in warnings)


def test_a_phrase_given_only_as_phonemes_is_read_as_written_by_voxcpm2_with_a_warning(tmp_path):
    (frag,), _, warnings = planned(tmp_path, "voxcpm2", "They sailed to Tir na Nog.",
                                   "Tir na Nog = /T IH1 R N AH0 N OW1 G/\n")
    assert frag[0] == "They sailed to Tir na Nog."
    assert warnings == ["Pronunciations: «Tir na Nog» is given as phonemes only; voxcpm2 reads it as written"]


# ------------------------------------------------------------------ asides as commas


@pytest.mark.parametrize("text, read", [
    (F012, "One night—it was on the twentieth of March, eighteen eighty-eight—I was returning from a journey to a "
           "patient, for I had now returned to civil practice, when my way led me through Baker Street."),
    (F112, "I was mad, insane."),
    (F133, "Rather than I should marry another woman, there are no lengths to which she would not go, none."),
    ("It ended (as it began).", "It ended, as it began."),
    ("From 1914–1918 he served.", "From 1914–1918 he served."),  # a range keeps its en dash
    ("He said -- and then -- he left.", "He said -- and then -- he left."),  # a pair is an aside it reads
    ("MY DEAR MR. SHERLOCK HOLMES,—You did it well.", "MY DEAR MR. SHERLOCK HOLMES, You did it well."),
    ("(He left.) Then she came.", "He left. Then she came."),  # no comma after a sentence's end
    ("Он кивнул. — Иди.", "Он кивнул. — Иди."),  # a dash that opens a sentence is kept
    ("— Ну, — сказал он. — Иди.", "— Ну, — сказал он. — Иди."),
    ("Он сказал: — Иди.", "Он сказал: Иди."),
    ("“Stop—” he cried.", "“Stop,” he cried."),  # the comma goes inside a closing quote
    ('"Who is it?" he cried—"tell me!"', '"Who is it?" he cried, "tell me!"'),
    ("See (a), (b) and (c).", "See a, b and c."),  # a short label just loses its brackets
])
def test_asides_become_commas(text, read):
    from folivox.text.chunk import asides_as_commas

    assert asides_as_commas(text) == read


def test_only_voxcpm2_gets_the_commas_and_quality_control_keeps_the_books_text(tmp_path):
    vox, _, _ = planned(tmp_path, "voxcpm2", f"{F112} {F133}")
    assert "mad, insane." in vox[0][0] and "go, none." in vox[0][0]
    assert "mad—insane." in vox[0][1] and "go—none." in vox[0][1]
    cosy, _, _ = planned(tmp_path, "cosyvoice3", f"{F112} {F133}")
    assert "mad—insane." in cosy[0][0]
