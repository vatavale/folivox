"""Phoneme check of listed words: does the take say a pronunciation-list entry the way the entry says? A warning only.

Whisper writes a misreading of a known name as the name ("Persy-phone" for Persephone comes out as Persephone), so no
check of its text can tell a right reading from a wrong one. A phoneme recogniser has no language model to correct
it. For each listed word (:func:`folivox.qa.words.listed`) in a kept English take:

1. Whisper's word timestamps give the word's place; the window runs from the word before it to the word after it.
2. espeak-ng gives the expected phones of those three words: the respelling for the listed word, or the entry's own
   phonemes (``/K W OW1 TH/``). espeak-ng is GPL-3.0: it runs as a separate program, never imported or linked.
3. wav2vec2-xlsr-53-espeak-cv-ft (:data:`MODEL`, Apache-2.0) gives per-frame phone log-probabilities over the window;
   a Viterbi CTC alignment of the expected phones gives the listed word's frames.
4. The score is the goodness of pronunciation: the mean over those frames of log P(expected phone) - log P(best phone),
   0 when the model hears exactly the expected phones. Frames between the listed word and its neighbours where the
   model hears a phone (not a blank) count too, expecting silence: an extra syllable at the end of a name
   ("Ganny-meedy") would otherwise fall outside the word.

A word scoring under :data:`THRESHOLD` is a warning for a person to listen to; the take is kept either way. Off unless
turned on (``--qa-phonemes cpu|cuda``, :func:`folivox.config.qa_phonemes`); the model loads the first time a fragment
contains a listed word. tools/perf/qa/qa_phoneme_eval.py measures it.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
from dataclasses import dataclass

import numpy as np

MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
REVISION = "2c733782da5604684829819a5eb744c193fe9398"  # model card: licence apache-2.0 (read 2026-12-01)
REQUIRED = ("config.json", "vocab.json", "*.bin")  # a cached copy counts as downloaded with these (folivox.offline)
# On 28 misread and 48 good name takes (tools/perf/qa/qa_phoneme_eval.py) -1.25 flagged 21 misread and 4 good
THRESHOLD = -1.25
LANGS = {"en"}  # French and Russian names did not separate right from wrong readings
PAD = 0.15  # seconds of audio kept before the word before and after the word after
LONE = 0.6  # seconds taken on each side when the listed word has no neighbour Whisper placed
LOG_HALF = float(np.log(0.5))
_VOWEL_LETTERS = set("aeiouyæɑɐɒɔəɘɚɛɜɝɞɤɨɪɯɵɶʉʊʌʏøœ")
_ESPEAK_VOICE = {"en": "en-us"}
_STRESS = re.compile(r"[ˈˌ]")
_LANG_SWITCH = re.compile(r"\([a-z-]+\)")
# ARPAbet (the pronunciation list's phoneme entries) in the espeak IPA the model's vocabulary uses
_ARPABET = {"AA": "ɑː", "AE": "æ", "AH": "ʌ", "AH0": "ə", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ɜː",
            "ER0": "ɚ", "EY": "eɪ", "IH": "ɪ", "IY": "iː", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "uː", "B": "b",
            "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "dʒ", "K": "k", "L": "l", "M": "m",
            "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w",
            "Y": "j", "Z": "z", "ZH": "ʒ"}


class Unavailable(RuntimeError):
    """espeak-ng, the model or torch is missing: the check is turned off for the render."""


def espeak_phones(text: str, lang: str = "en") -> list[str]:
    """The phones espeak-ng reads ``text`` with, stress marks dropped. Runs the espeak-ng program."""
    if not text.strip():
        return []
    exe = shutil.which("espeak-ng")
    if exe is None:
        raise Unavailable("espeak-ng is not installed")
    voice = _ESPEAK_VOICE.get(lang, lang)
    try:
        r = subprocess.run([exe, "-q", "-v", voice, "--ipa", "--sep= "], input=text, capture_output=True,  # noqa: S603
                           text=True, encoding="utf-8", timeout=20)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Unavailable(f"espeak-ng failed: {e}") from e
    if r.returncode != 0:
        raise Unavailable(f"espeak-ng failed: {r.stderr.strip()[:200]}")
    return _STRESS.sub("", _LANG_SWITCH.sub(" ", r.stdout)).split()


def arpabet_phones(spec: str) -> list[str]:
    """``[K][W][OW1][TH]`` or ``K W OW1 TH`` as the model's phones (an unstressed AH is a schwa, ER a schwar)."""
    out = []
    for sym in spec.replace("[", " ").replace("]", " ").split():
        base = sym.rstrip("012")
        key = base + "0" if sym.endswith("0") and base + "0" in _ARPABET else base
        if key in _ARPABET:
            out.append(_ARPABET[key])
    return out


def ctc_viterbi(logp: np.ndarray, target: list[int], blank: int) -> list[list[int]]:
    """The frames of each target token in the best CTC path that spells ``target``."""
    T = logp.shape[0]
    ext = [blank]
    for t in target:
        ext += [t, blank]
    S = len(ext)
    neg = -1e30
    idx = np.arange(S)
    can_skip = np.array([s >= 2 and ext[s] != blank and ext[s] != ext[s - 2] for s in range(S)])
    em = logp[:, ext]
    dp = np.full(S, neg)
    bp = np.zeros((T, S), dtype=np.int32)
    dp[0] = em[0, 0]
    if S > 1:
        dp[1] = em[0, 1]
    for t in range(1, T):
        step = np.concatenate([[neg], dp[:-1]])
        skip = np.where(can_skip, np.concatenate([[neg, neg], dp[:-2]]), neg)
        best = np.maximum(np.maximum(dp, step), skip)
        bp[t] = np.where(best == dp, idx, np.where(best == step, idx - 1, idx - 2))
        dp = best + em[t]
    s = S - 1 if S == 1 or dp[S - 1] >= dp[S - 2] else S - 2
    frames: list[list[int]] = [[] for _ in target]
    for t in range(T - 1, -1, -1):
        if ext[s] != blank:
            frames[(s - 1) // 2].append(t)
        s = bp[t, s]
    return [sorted(f) for f in frames]


def word_gop(logp: np.ndarray, target: list[int], start: int, end: int, blank: int,
             vowels: set[int] | None = None) -> float | None:
    """Goodness of pronunciation of target[start:end] in ``logp`` (frames x tokens, log-probabilities). The frames
    between it and its neighbours where the best token is not the blank count as well, expecting the blank; one of
    them heard as one of ``vowels`` (token ids) with a probability over a half is an extra syllable and the score is
    at most that frame's own."""
    if not target or start >= end or logp.shape[0] < len(target):
        return None
    frames = ctc_viterbi(logp, target, blank)
    exp: dict[int, int] = {}
    for i in range(start, end):
        for f in frames[i]:
            exp[f] = target[i]
    if not exp:
        return None
    first, last = min(exp), max(exp)
    before = max((f for i in range(start) for f in frames[i]), default=-1)
    after = min((f for i in range(end, len(target)) for f in frames[i]), default=logp.shape[0])
    best = logp.argmax(-1)
    gap = [f for f in [*range(before + 1, first), *range(last + 1, after)] if best[f] != blank]
    for f in gap:
        exp[f] = blank
    score = float(np.mean([logp[f, exp[f]] - logp[f].max() for f in sorted(exp)]))
    if vowels is not None:  # an extra syllable: a vowel heard for sure where none is expected counts on its own
        extra = [float(logp[f, blank] - logp[f, best[f]]) for f in gap
                 if best[f] in vowels and logp[f, best[f]] > LOG_HALF]
        score = min([score, *extra])
    return score


def device(choice: str) -> str:
    """Where the model runs for ``--qa-phonemes cpu|cuda``: "cuda" only when there is a CUDA card."""
    if choice != "cuda":
        return "cpu"
    from folivox import gpu

    return "cuda" if gpu.vram_gb() is not None else "cpu"


@dataclass(frozen=True)
class Flag:
    """A listed word the take may say otherwise than its entry: one to listen to."""
    word: str  # the entry's word
    say: str  # what was expected: the respelling (or the word)
    score: float  # goodness of pronunciation, 0 = as expected
    start: float  # seconds into the take
    end: float


class PhonemeChecker:
    """The phoneme model, loaded on first use. ``device``: "cpu" or "cuda" (float16)."""

    def __init__(self, device: str = "cpu", model: str | None = None):
        self.device, self.path = device, model
        self._model = None
        self._vocab: dict[str, int] = {}
        self._blank = 0
        self._vowels: set[int] = set()
        self._lock = threading.Lock()

    def _load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import Wav2Vec2ForCTC
            except ImportError as e:
                raise Unavailable("torch and transformers are not installed: pip install 'folivox[phonemes]'") from e
            path = self.path
            if path is None:
                from folivox import offline

                # from the cache without asking the hub when it is there (folivox.offline), downloaded the first time
                try:
                    path = offline.repo_path(MODEL, "phoneme model", revision=REVISION, required=REQUIRED)
                except offline.OfflineMissing as e:
                    raise Unavailable(str(e)) from None
            import json
            from pathlib import Path

            self._vocab = json.loads((Path(path) / "vocab.json").read_text(encoding="utf-8"))
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            model = Wav2Vec2ForCTC.from_pretrained(path, torch_dtype=dtype).to(self.device).eval()
            self._blank = model.config.pad_token_id
            self._vowels = {i for p, i in self._vocab.items()
                            if not p.startswith("<") and any(ch in _VOWEL_LETTERS for ch in p)}
            self._model = model

    def logprobs(self, audio16k: np.ndarray) -> np.ndarray:
        import torch

        self._load()
        x = (audio16k - audio16k.mean()) / np.sqrt(audio16k.var() + 1e-7)  # the feature extractor's normalisation
        t = torch.from_numpy(x.astype(np.float32))[None].to(self.device, self._model.dtype)
        with torch.inference_mode():
            logits = self._model(t).logits[0].float()
        return torch.log_softmax(logits, -1).cpu().numpy()

    def ids(self, phones: list[str]) -> list[int]:
        self._load()
        return [self._vocab[p] for p in phones if p in self._vocab]

    def score(self, audio16k: np.ndarray, before: list[str], word: list[str], after: list[str]) -> float | None:
        """GOP of ``word`` (phones) in a window that also holds ``before`` and ``after``."""
        b, w, a = self.ids(before), self.ids(word), self.ids(after)
        if not w:
            return None
        return word_gop(self.logprobs(audio16k), b + w + a, len(b), len(b) + len(w), self._blank, self._vowels)


def listen(checker: PhonemeChecker, audio: np.ndarray, sr: int, source: str, lang: str, listed,
           words=None, threshold: float = THRESHOLD) -> list[Flag]:
    """The listed words (:func:`folivox.qa.words.listed` of ``source``, the check text) the take may say otherwise than
    their entries. ``words``: the recogniser's words of the take as (text, start, end) in seconds; None scores each
    word over the whole take (slower on the CPU)."""
    from folivox.qa import canonical
    from folivox.qa import words as W
    from folivox.qa.asr import _resample

    if not listed:
        return []
    a16 = _resample(audio, sr)
    ref = canonical(source, lang).split()
    if words:
        hw = [(tok, k) for k, (w, _s, _e) in enumerate(words) for tok in canonical(w, lang).split()]
        runs = W.align(ref, [t for t, _ in hw], lang)
    out = []
    for i, item in sorted(W._positions(ref, listed), key=lambda p: p[0]):
        spelling = next((f for f in item.forms if f not in item.respellings), item.forms[0])
        say = item.respellings[0] if item.respellings else spelling
        expected = arpabet_phones(item.phonemes) if item.phonemes else espeak_phones(say, lang)
        j = i + len(item.tokens)
        if not words:
            gop = checker.score(a16, espeak_phones(" ".join(ref[:i]), lang), expected,
                                espeak_phones(" ".join(ref[j:]), lang))
            w0, w1 = 0.0, len(a16) / 16000
        else:
            span = W.hyp_span(runs, i, j)
            if not span:
                continue  # nothing heard there: the text check has failed the take already
            prev = W.hyp_span(runs, i - 1, i) if i > 0 else []
            nxt = W.hyp_span(runs, j, j + 1) if j < len(ref) else []
            ks = [hw[k][1] for k in span]
            w0, w1 = words[min(ks)][1], words[max(ks)][2]
            lo = words[hw[prev[0]][1]][1] if prev else w0 - LONE
            hi = words[hw[nxt[-1]][1]][2] if nxt else w1 + LONE
            clip = a16[max(0, int((lo - PAD) * 16000)):max(0, int((hi + PAD) * 16000))]
            before = espeak_phones(ref[i - 1], lang) if prev else []
            after = espeak_phones(ref[j], lang) if nxt else []
            gop = checker.score(clip, before, expected, after) if len(clip) > 1600 else None
        if gop is not None and gop < threshold:
            out.append(Flag(spelling, say, round(gop, 3), round(w0, 2), round(w1, 2)))
    return out
