"""Quality check of synthesized takes: re-transcribe with Whisper and compare with the source."""

from __future__ import annotations

import re

from folivox import lang as languages


def canonical(text: str, lang: str = "ru") -> str:
    """Text reduced for comparison: numbers as words, lowercase, no punctuation (per language)."""
    return languages.get(lang).canonical(text)


def strip_hallucinations(hypothesis: str, reference: str, lang: str = "ru") -> str:
    """Drop trailing Whisper hallucinations that are not part of the reference text."""
    patterns = [re.compile(rf"\s*{h}\s*$", re.IGNORECASE) for h in languages.get(lang).hallucinations]
    ref = reference.lower()
    changed = True
    while changed:
        changed = False
        for rx in patterns:
            m = rx.search(hypothesis)
            if m and m.group(0).strip().lower().rstrip(".!?…。！？") not in ref:
                hypothesis = hypothesis[: m.start()]
                changed = True
    return hypothesis.strip()
def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str, lang: str = "ru") -> float:
    """Character error rate between canonical forms (0 = identical)."""
    ref, hyp = canonical(reference, lang), canonical(hypothesis, lang)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)


RATE_MIN_CHARS = 40  # a shorter fragment's speaking rate is not judged: a title's pace is mostly its pauses


def _length(reference: str, lang: str) -> int:
    """The check text's length in letters; one CJK character carries about as much as three letters."""
    n = len(canonical(reference, lang))
    return n * 3 if lang in ("zh", "ja", "ko") else n


def threshold_for(reference: str, base: float, lang: str = "ru") -> float:
    """Short colloquial lines («Не-а.», «Покажь.») are where Whisper itself errs most:
    one wrong letter is already 20–30 % CER, so retakes would only burn time."""
    n = _length(reference, lang)
    if not languages.has_rules(lang):
        base *= 1.5  # digits and abbreviations are left to the voice, Whisper writes them its own way
    if n < 15:
        return max(base, 0.35)
    if n < 40:
        return max(base, 0.15)
    return base


TAG_READ_ALOUD = 1.0  # added to a take's score when it says the words of its own tag: always a failed take
_TAG = re.compile(r"\[([^\[\]\n<>|]{1,80})\]|</?(strong|laughter)>")
_PHONEME_MARKUP = re.compile(r"(?:[A-Z]{1,2}[0-2]?\s*)+")  # a custom pronunciation's phonemes: [T AH0]


def tag_words(text: str, lang: str = "ru") -> set[str]:
    """The words of the expression tags written into a fragment's model input (``[whisper]``, ``<strong>``), in
    canonical form; phoneme markup of a custom pronunciation is not a tag. Words under three letters are left out."""
    words: set[str] = set()
    for m in _TAG.finditer(text):
        inside = m.group(1) if m.group(1) is not None else m.group(2)
        if m.group(1) is not None and _PHONEME_MARKUP.fullmatch(inside.strip()):
            continue
        words |= {w for w in canonical(inside, lang).split() if len(w) >= 3}
    return words


def without_tags(text: str) -> str:
    """A model input as the listener should hear it: expression tags removed (phoneme markup is left alone)."""
    def drop(m: re.Match) -> str:
        if m.group(1) is not None and _PHONEME_MARKUP.fullmatch(m.group(1).strip()):
            return m.group(0)
        return " "

    return re.sub(r"\s{2,}", " ", _TAG.sub(drop, text)).strip()


def tags_read_aloud(text: str, reference: str, hypothesis: str, lang: str = "ru") -> list[str]:
    """Words the recogniser heard that belong to a tag of ``text`` (the model input) and are not in ``reference``
    (the text to be heard): the voice read the tag instead of acting on it. Sorted; empty when none."""
    words = tag_words(text, lang)
    if not words:
        return []
    said = set(canonical(reference, lang).split())
    heard = canonical(hypothesis, lang).split()
    return sorted({h for h in heard if h not in said and any(h.startswith(w) for w in words)})


def score(reference: str, hypothesis: str, duration: float, lang: str = "ru", level: str = "low",
          must=()) -> float:
    """Lower is better. CER plus a penalty for speaking rate outside the language's plausible range
    (swallowed words, long silence, babbling) even if Whisper is forgiving; a fragment under
    :data:`RATE_MIN_CHARS` letters (a title, a short line) has no rate penalty, its pace being mostly its pauses.

    ``must``: the fragment's must-hear words (:func:`folivox.qa.words.listed` or :func:`folivox.qa.words.must_hear`).
    A listed word (Words to check) counts as read right whether Whisper writes its spelling or its respelling
    (:func:`folivox.qa.words.as_heard`). Above the low QA level, each word error adds
    :data:`folivox.qa.words.WORD_PENALTY` (more than any threshold, so one fails the take): a content word swapped,
    dropped or added (standard), and a must-hear word not heard as its spelling or respelling (high)."""
    chars = len(canonical(reference, lang))
    n = chars * 3 if lang in ("zh", "ja", "ko") else chars
    if must:
        from folivox.qa import words

        reference, must = words.as_heard(reference, hypothesis, lang, must)
    s = cer(reference, strip_hallucinations(hypothesis, reference, lang), lang)
    if level != "low":
        from folivox.qa import words

        s += words.WORD_PENALTY * words.check(reference, hypothesis, lang, must).count(level)
    lo, hi = languages.get(lang).cps
    if duration > 0 and n >= RATE_MIN_CHARS:
        cps = chars / duration
        if cps < lo:
            s += (lo - cps) / lo
        elif cps > hi:
            s += (cps - hi) / hi
    return round(s, 4)
