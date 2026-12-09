"""The phoneme check of listed words (folivox.qa.phonemes): a warning, never a retake. No torch, no model.

Fixtures are real outputs: espeak-ng 1.52's IPA for a respelling, faster-whisper large-v3-turbo's word times for a
word-set take (tools/perf/qa/qa_word_evalset.json, CosyVoice 3, a LibriVox voice), and wav2vec2-xlsr-53-espeak-cv-ft's
log-probabilities over the word windows of four takes (tests/fixtures/phoneme_windows.json, written by
tools/perf/qa/qa_phoneme_eval.py --dump, reduced to the tokens the score reads).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from folivox.pipeline import Events
from folivox.qa import phonemes as P
from folivox.qa import words as W

WINDOWS = json.loads((Path(__file__).parent / "fixtures" / "phoneme_windows.json").read_text(encoding="utf-8"))
# espeak-ng 1.52.0 (Debian trixie), "-q -v en-us --ipa --sep= " on "Per-seff-oh-nee watched the shepherds"
ESPEAK_OUT = "p ɜː s ˈɛ f ˈoʊ n ˈiː  w ˈɑː tʃ t  ð ə  ʃ ˈɛ p ɚ d z\n"
# mname-n09-A: the engine read "Ganny-meedy"; Whisper wrote the name, with these times
GANYMEDE = ("Zeus sent his eagle down to the green hills of Troy, and it carried the young shepherd Ganymede up to "
            "the mountain, where he poured wine for the gods at their table.")
GANYMEDE_WORDS = [("Zeus", 0.0, 0.3), ("sent", 0.3, 0.82), ("his", 0.82, 1.06), ("eagle", 1.06, 1.36),
                  ("down", 1.36, 1.62), ("to", 1.62, 1.8), ("the", 1.8, 1.9), ("green", 1.9, 2.14),
                  ("hills", 2.14, 2.42), ("of", 2.42, 2.58), ("Troy,", 2.58, 2.88), ("and", 3.06, 3.38),
                  ("it", 3.38, 3.48), ("carried", 3.48, 3.8), ("the", 3.8, 3.98), ("young", 3.98, 4.14),
                  ("shepherd", 4.14, 4.5), ("Ganymede", 4.5, 5.22), ("up", 5.22, 5.46), ("to", 5.46, 5.62),
                  ("the", 5.62, 5.72), ("mountain,", 5.72, 6.04), ("where", 6.36, 6.72), ("he", 6.72, 6.84),
                  ("poured", 6.84, 7.22), ("wine", 7.22, 7.62), ("for", 7.62, 7.84), ("the", 7.84, 7.92),
                  ("gods", 7.92, 8.26), ("at", 8.26, 8.48), ("their", 8.48, 8.62), ("table.", 8.62, 8.96)]


def _lexicon(tmp_path, text):
    from folivox.text.pronounce import Lexicon

    p = tmp_path / "book.pronounce.txt"
    p.write_text(text, encoding="utf-8")
    return p, Lexicon.load([p])


def test_espeak_runs_as_a_program_and_its_stress_marks_are_dropped(monkeypatch):
    seen = {}

    def run(args, **kw):
        seen["args"], seen["input"] = args, kw.get("input")
        return subprocess.CompletedProcess(args, 0, ESPEAK_OUT, "")

    monkeypatch.setattr(P.shutil, "which", lambda name: "/usr/bin/espeak-ng" if name == "espeak-ng" else None)
    monkeypatch.setattr(P.subprocess, "run", run)
    got = P.espeak_phones("Per-seff-oh-nee watched the shepherds", "en")
    assert got == "p ɜː s ɛ f oʊ n iː w ɑː tʃ t ð ə ʃ ɛ p ɚ d z".split()
    assert seen["args"] == ["/usr/bin/espeak-ng", "-q", "-v", "en-us", "--ipa", "--sep= "]
    assert seen["input"] == "Per-seff-oh-nee watched the shepherds"  # text on stdin, never on the command line
    assert not any(m.startswith(("phonemizer", "espeakng")) for m in sys.modules)  # GPL-3.0: never imported


def test_no_espeak_turns_the_check_off(monkeypatch):
    monkeypatch.setattr(P.shutil, "which", lambda name: None)
    with pytest.raises(P.Unavailable):
        P.espeak_phones("Ganymede", "en")


def test_an_entry_in_phonemes_is_checked_against_its_own_phones():
    assert P.arpabet_phones("[HH][EH0][F][IY1][S][T][AH0][S]") == ["h", "ɛ", "f", "iː", "s", "t", "ə", "s"]
    assert P.arpabet_phones("K W OW1 TH") == ["k", "w", "oʊ", "θ"]


def test_a_listed_word_carries_its_entrys_phonemes(tmp_path):
    """The listed words the word check uses (words.listed) are the ones the phoneme check listens to; an entry
    given in phonemes keeps them, so the check expects the entry's sounds rather than espeak-ng's reading."""
    _, lex = _lexicon(tmp_path, "Tiresias = Tie-ree-see-us\nHephaestus = /HH EH0 F IY1 S T AH0 S/\n"
                                "Ormazd = /AO1 R M AE0 Z D/ | Or-mazd\nGanymede = Gan-ee-meed\n")
    text = lex.apply("Tiresias met Hephaestus, then Ormazd.", quality_control=True)
    got = {m.tokens: m for m in W.listed(text, "en", lex)}
    assert set(got) == {("tie", "ree", "see", "us"), ("hephaestus",), ("or", "mazd")}  # Ganymede is not in it
    assert got[("tie", "ree", "see", "us")].phonemes == ""
    assert got[("hephaestus",)].phonemes.startswith("[HH]")
    assert got[("or", "mazd")].phonemes.startswith("[AO1]") and got[("or", "mazd")].respellings == ("Or-mazd",)


def _window(cid):
    w = WINDOWS[cid]
    return np.array(w["logp"], dtype=np.float32), w["target"], w["start"], w["end"], w["blank"], set(w["vowels"])


@pytest.mark.parametrize("cid,bad", [("mname-n02-A", True), ("n02-A", False), ("mname-n09-A", True),
                                     ("n09-A", False)])
def test_a_misread_name_scores_under_the_threshold_and_a_good_one_over(cid, bad):
    """mname-n02-A: "Lucky-fer" for Lucifer; mname-n09-A: "Ganny-meedy" for Ganymede, Whisper wrote both as the
    name. n02-A and n09-A: the same sentences read right."""
    assert (P.word_gop(*_window(cid)) < P.THRESHOLD) is bad


def test_an_extra_syllable_after_the_name_counts():
    """Ganny-meedy: the phones of Ganymede are all there, then one more vowel; over the word's own frames alone
    the score is that of a good take."""
    logp, target, start, end, blank, vowels = _window("mname-n09-A")
    assert P.word_gop(logp, target, start, end, blank) > P.THRESHOLD
    assert P.word_gop(logp, target, start, end, blank, vowels) < P.THRESHOLD


class _Ear:
    """A stand-in for the model: records what it is asked and answers a fixed score."""

    def __init__(self, gop):
        self.gop, self.asked = gop, []

    def score(self, clip, before, word, after):
        self.asked.append((len(clip) / 16000, before, word, after))
        return self.gop


def test_the_window_runs_from_the_word_before_to_the_word_after(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "espeak_phones", lambda text, lang="en": [text.lower()])
    _, lex = _lexicon(tmp_path, "Ganymede = Ganymede\n")
    items = W.listed(GANYMEDE, "en", lex)
    audio = np.zeros(int(9.2 * 16000), np.float32)
    ear = _Ear(-1.6)
    flags = P.listen(ear, audio, 16000, GANYMEDE, "en", items, GANYMEDE_WORDS)
    (seconds, before, word, after), = ear.asked
    assert (before, word, after) == (["shepherd"], ["ganymede"], ["up"])
    assert seconds == pytest.approx((5.46 + P.PAD) - (4.14 - P.PAD), abs=1e-3)  # "shepherd" to "up"
    assert flags == [P.Flag("Ganymede", "Ganymede", -1.6, 4.5, 5.22)]
    assert P.listen(_Ear(-0.5), audio, 16000, GANYMEDE, "en", items, GANYMEDE_WORDS) == []  # over the threshold
    whole = _Ear(-0.5)
    P.listen(whole, audio, 16000, GANYMEDE, "en", items, None)  # no word times: the whole take
    assert whole.asked[0][0] == pytest.approx(9.2, abs=1e-3)
    assert whole.asked[0][1][-1].endswith("the young shepherd")


def test_a_respelled_entry_is_expected_as_its_respelling(tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(P, "espeak_phones", lambda text, lang="en": said.append(text) or [text.lower()])
    _, lex = _lexicon(tmp_path, "Ganymede = Gan-ee-meed\n")
    text = lex.apply(GANYMEDE, quality_control=True)
    ear = _Ear(-2.0)
    words = [(w if w != "Ganymede" else "Ganimede", a, b) for w, a, b in GANYMEDE_WORDS]
    flags = P.listen(ear, np.zeros(int(9.2 * 16000), np.float32), 16000, text, "en", W.listed(text, "en", lex), words)
    assert ear.asked[0][2] == ["gan-ee-meed"] and "Gan-ee-meed" in said
    assert flags == [P.Flag("Ganymede", "Gan-ee-meed", -2.0, 4.5, 5.22)]


def test_the_setting_comes_from_the_option_then_the_environment_then_the_config(tmp_path, monkeypatch):
    from folivox import config

    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("FOLIVOX_CONFIG", str(cfg))
    monkeypatch.delenv("FOLIVOX_QA_PHONEMES", raising=False)
    config.load.cache_clear()
    assert config.qa_phonemes() == "off"  # opt-in
    cfg.write_text('[qa]\nphonemes = "cpu"\n', encoding="utf-8")
    config.load.cache_clear()
    try:
        assert config.qa_phonemes() == "cpu"
    finally:
        config.load.cache_clear()
    monkeypatch.setenv("FOLIVOX_QA_PHONEMES", "CUDA")
    assert config.qa_phonemes() == "cuda"
    assert config.qa_phonemes("off") == "off"
    with pytest.raises(ValueError, match="off, cpu, cuda"):
        config.qa_phonemes("gpu")


def test_the_cli_refuses_an_unknown_setting(tmp_path):
    from typer.testing import CliRunner

    from folivox.cli import app

    book = tmp_path / "book.txt"
    book.write_text("Chapter 1\n\nZeus sent his eagle down.\n", encoding="utf-8")
    r = CliRunner().invoke(app, ["render", str(book), "--qa-phonemes", "gpu"])
    assert r.exit_code == 2 and "off, cpu, cuda" in r.output


class _Events(Events):
    def __init__(self):
        self.said = []

    def warning(self, message):
        self.said.append(message)


class _Engine:
    sample_rate = 16000
    local = True
    parallel = 1
    max_chars = 300

    def prepare(self, text, voice, seed=0, **kw):
        return None, 0.0

    def finish(self, prepared, voice, speed=1.0):
        return (0.3 * np.sin(np.arange(int(9.2 * 16000)) / 5)).astype(np.float32), 0.0


class _Whisper:
    """Hears the take as the sentence; with word times when asked for them."""

    def __init__(self):
        self.asked = []

    def transcribe(self, audio, sr, language=None):
        self.asked.append("text")
        return GANYMEDE

    def transcribe_words(self, audio, sr, language=None):
        self.asked.append("words")
        return GANYMEDE, GANYMEDE_WORDS


def _render(tmp_path, monkeypatch, setting, gop=-1.6):
    from folivox.journal import Journal
    from folivox.pipeline import RenderOptions, synthesize_pending
    from folivox.text.chunk import Chunk

    made = []

    class Checker:
        def __init__(self, device, model=None):
            made.append(device)

        def score(self, clip, before, word, after):
            return gop

    monkeypatch.setattr(P, "PhonemeChecker", Checker)
    monkeypatch.setattr(P, "espeak_phones", lambda text, lang="en": [text.lower()])
    lex, _ = _lexicon(tmp_path, "Ganymede = Ganymede\n")
    c = Chunk.__new__(Chunk)
    c.__dict__.update(index=0, text=GANYMEDE, source=GANYMEDE, pause_after=0.3, kind="p", speaker=0, markup="",
                      lang="")
    j = Journal(tmp_path / "work")
    j.set_plan([("One", [c])], "v", "s")
    opts = RenderOptions(output=tmp_path / "x.m4b", lang="en", pronounce=(lex,), qa_phonemes=setting, max_takes=1)
    ev, whisper = _Events(), _Whisper()
    synthesize_pending(j, _Engine(), object(), whisper, opts, ev)
    (k,) = j.chunks()
    done = j.is_done(k.key)
    j.close()
    return ev.said, whisper.asked, made, done


def test_a_render_warns_of_a_listed_word_and_keeps_the_take(tmp_path, monkeypatch):
    said, asked, made, done = _render(tmp_path, monkeypatch, "cpu")
    assert asked == ["words"]  # one recognition, with word times
    assert made == ["cpu"]
    assert said == ["Chapter 1, fragment 1: «Ganymede» may not sound like «Ganymede»; listen to it"]
    assert done  # kept: never a retake


def test_a_render_with_the_check_off_never_loads_the_model(tmp_path, monkeypatch):
    said, asked, made, done = _render(tmp_path, monkeypatch, "off")
    assert (said, asked, made, done) == ([], ["text"], [], True)


def test_a_missing_espeak_turns_the_check_off_for_the_render(tmp_path, monkeypatch):
    from folivox.journal import PlannedChunk
    from folivox.pipeline import RenderOptions, _listen

    lex, _ = _lexicon(tmp_path, "Ganymede = Ganymede\n")
    opts = RenderOptions(output=tmp_path / "x.m4b", lang="en", pronounce=(lex,), qa_phonemes="cpu")
    chunk = PlannedChunk(2, 6, "k", GANYMEDE, GANYMEDE, 0.3, "p")
    monkeypatch.setattr(P.shutil, "which", lambda name: None)
    ev = _Events()
    assert _listen(object(), opts, chunk, np.zeros(16000, np.float32), 16000, None, ev, {}) == []
    assert ev.said == ["The phoneme check of listed words is off: espeak-ng is not installed"]
    assert opts.qa_phonemes == "off"
