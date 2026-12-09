"""A word's reading as syllables of ARPAbet phones with a stress, and the plain respelling of it that an engine
without phoneme input reads ("hih-fee-stuhs" for ``HH IH0 F IY1 S T AH0 S``).

Phones are ARPAbet symbols without the stress digit (``HH``, ``IY``); the stress is the reading's own, so an unstressed
``AH`` is a schwa and a stressed one the vowel of "cup", as in the lexicon's ARPAbet.
"""
from __future__ import annotations

from dataclasses import dataclass

from folivox.text.pronounce import _CONSONANTS as CONSONANTS
from folivox.text.pronounce import _VOWELS as VOWELS

# Consonant pairs English lets a syllable start with: "abroad" is a-broad, "lobster" lob-ster.
ONSETS = frozenset({("P", "L"), ("P", "R"), ("B", "L"), ("B", "R"), ("T", "R"), ("D", "R"), ("K", "L"), ("K", "R"),
                    ("K", "W"), ("G", "L"), ("G", "R"), ("F", "L"), ("F", "R"), ("TH", "R"), ("SH", "R"), ("S", "P"),
                    ("S", "T"), ("S", "K"), ("S", "M"), ("S", "N"), ("S", "L"), ("S", "W"), ("T", "W"), ("D", "W"),
                    ("B", "Y"), ("K", "Y"), ("F", "Y"), ("M", "Y"), ("P", "Y"), ("V", "Y"), ("HH", "Y")})


@dataclass(frozen=True)
class Syl:
    onset: tuple[str, ...]
    nucleus: str
    coda: tuple[str, ...] = ()


@dataclass(frozen=True)
class Reading:
    syls: tuple[Syl, ...]
    stress: int = 0


def syllabify(phones: list[str], stress_at: int | None = None) -> Reading:
    """Phones into syllables, each consonant run split so the next syllable starts with the longest onset English
    allows. ``stress_at``: the index (in ``phones``) of the stressed vowel; None: the first syllable."""
    idx = [i for i, p in enumerate(phones) if p in VOWELS]
    if not idx:
        raise ValueError("a reading needs a vowel")
    syls, start = [], 0
    for k, v in enumerate(idx):
        if k + 1 == len(idx):
            syls.append(Syl(tuple(phones[start:v]), phones[v], tuple(phones[v + 1:])))
            break
        between = phones[v + 1:idx[k + 1]]
        split = 0 if len(between) <= 1 else len(between) - (2 if tuple(between[-2:]) in ONSETS else 1)
        syls.append(Syl(tuple(phones[start:v]), phones[v], tuple(between[:split])))
        start = v + 1 + split
    stress = 0 if stress_at is None else next((k for k, v in enumerate(idx) if v >= stress_at), 0)
    return Reading(tuple(syls), stress)


def from_arpabet(text: str) -> Reading:
    """A reading from ARPAbet ("HH IH0 F IY1 S T AH0 S"); the first vowel marked 1 is the stress. Raises ValueError for
    a symbol that isn't ARPAbet, or no vowel."""
    phones, stress_at = [], None
    for sym in text.upper().split():
        base, digit = sym.rstrip("012"), sym[len(sym.rstrip("012")):]
        if not (base in VOWELS and len(digit) <= 1 or base in CONSONANTS and not digit):
            raise ValueError(f"not ARPAbet: {sym}")
        if digit == "1" and stress_at is None:
            stress_at = len(phones)
        phones.append(base)
    return syllabify(phones, stress_at)


_OPEN = {"AA": "ah", "AE": "a", "AH": "uh", "EH": "eh", "EY": "ay", "IH": "ih", "IY": "ee", "AO": "aw", "OW": "oh",
         "UH": "u", "UW": "oo", "AY": "y", "AW": "ow", "OY": "oy"}
_CLOSED = {**_OPEN, "EH": "e", "IH": "i"}
_CONS = {"TH": "th", "DH": "th", "SH": "sh", "ZH": "zh", "CH": "ch", "JH": "j", "NG": "ng", "Y": "y", "HH": "h"}


def _letters(phones) -> str:
    return "".join(_CONS.get(p, p.lower()) for p in phones)


def _syllable(s: Syl, stressed: bool, carry: str = "") -> str:
    onset, coda = carry + _letters(s.onset), _letters(s.coda)
    if s.nucleus == "ER":
        v = "ur" if stressed else "er"
    elif s.nucleus == "AH":
        v = "u" if stressed and coda else "uh"
    elif s.nucleus == "AY":
        v = "eye" if not onset else ("ie" if coda else "y")
    else:
        v = (_CLOSED if coda else _OPEN)[s.nucleus]
    if onset.endswith("g") and v[:1] in "eiy":
        onset += "h"  # "ghee", not "jee"
    return onset + v + coda


def respell(r: Reading) -> str:
    """The reading as a plain respelling: syllables joined by hyphens, no stress mark ("hih-fee-stuhs")."""
    out, carry = [], ""
    for k, s in enumerate(r.syls):
        if s.nucleus == "AY" and s.coda and k + 1 < len(r.syls):  # "kly-tuhm", not "kliet-uhm"
            out.append(_syllable(Syl(s.onset, s.nucleus), k == r.stress, carry))
            carry = _letters(s.coda)
            continue
        out.append(_syllable(s, k == r.stress, carry))
        carry = ""
    return "-".join(out)
