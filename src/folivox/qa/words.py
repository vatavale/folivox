"""Word-level check of a take: the words of the text the recogniser did not hear.

The character error rate over a whole fragment (:func:`folivox.qa.cer`) lets one wrong word through: in a fragment of
40 words, a swapped word or a misread name is 1-4 % CER, under every QA level (tools/perf/qa).
This module aligns the recognised words with the expected ones and judges each difference on its own:

- a difference in function words only (the, of, и, le) is ignored;
- a content word heard as something that sounds alike (a homophone, a split or joined compound, an ASR spelling
  variant: "north wind" / "northwind", "fold" / "foal") is accepted;
- anything else is a word error: a content word swapped, dropped or added.

"Must hear" words (the book's names, Words to check entries, capitalised words in mid-sentence) are held to a stricter
standard at the high level: what was heard must sound like the spelling or the respelling, not just roughly alike.
Languages written without spaces (zh, ja, ko) are not checked word by word.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

MIN_CHARS = 40  # shorter fragments keep the CER check alone: threshold_for already makes one word count heavily there
WORD_PENALTY = 0.25  # added to the score per word error: more than any QA threshold, so one error fails the take
LEVELS = ("low", "standard", "high")  # low: CER only; standard: + word errors; high: + every must-hear word
_NO_SPACES = ("zh", "ja", "ko")

_FUNCTION = {
    "en": "a an the and or but nor so yet if then than that this these those there here of to in on at by for from "
          "with without into onto upon over under about above below after before between through during against "
          "among around as is am are was were be been being have has had having do does did will would shall should "
          "can could may might must not no it its he him his she her hers they them their theirs we us our ours you "
          "your yours i me my mine who whom whose which what when where why how all any each every some such very "
          "just only also too up down out off again once own same both few more most other s t d ll re ve m o oh "
          "one ones",
    "ru": "и в во не что он на я с со как а то все всё она так его но да ты к у же вы за бы по только ее её мне было "
          "вот от меня еще ещё нет о об из ему теперь когда даже ну ли если уже или ни быть был была были него до "
          "вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем "
          "сам без будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом "
          "почти мой тем чтобы нее неё сейчас куда зачем всех можно при хоть после над тот через эти нас про всего "
          "них какая разве эту моя свою этой перед чуть том им всю между",
    "fr": "le la les l un une des de du d et à a au aux en dans par pour sur sous avec sans ce cet cette ces c qui que "
          "qu quoi dont où il elle ils elles on je j me m te t se s nous vous lui leur leurs y son sa ses mon ma mes "
          "ton ta tes notre nos votre vos ne n pas plus est sont été être ai as ont avait était mais ou donc ni car "
          "si comme",
    "de": "der die das den dem des ein eine einen einem einer eines und oder aber in im an am auf aus bei mit nach von "
          "vom zu zum zur für über unter vor hinter neben zwischen durch gegen ohne um er sie es ich du wir ihr ihn "
          "ihm ihnen sein seine seiner seinen seinem ihre ihren ihrem ist sind war waren hat haben hatte hatten wird "
          "werden wurde nicht kein keine so wie als dass da wenn ob auch noch nur schon sich",
    "es": "el la los las lo un una unos unas de del al a en y o u e que con por para sin sobre entre se su sus le les "
          "me te nos mi tu es son era fue ha han había no como pero más muy ya",
}


def function_words(lang: str) -> frozenset[str]:
    """Words whose loss or change alone does not fail a take: articles, prepositions, pronouns, auxiliaries."""
    from folivox.lang.wordlists import WORDS

    return frozenset(_FUNCTION.get(lang, "").split()) | frozenset(WORDS.get(lang, "").split())


# ---------------------------------------------------------------------------------------------- sound keys

_CYRILLIC = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                     "a b v g d e e Z z i i k l m n o p r s t u f h ts C S S _ i _ e iu ia".split(), strict=True))
_RULES = [(re.compile(p), r) for p, r in (
    ("sh", "S"), ("ch", "C"), ("zh", "Z"), ("ph", "f"), ("th", "t"), ("dh", "d"), ("gh", "g"), ("ck", "k"),
    ("qu", "kv"), ("c(?=[eiy])", "s"), ("c", "k"), ("q", "k"), ("x", "ks"), ("z", "s"), ("w", "v"), ("y", "i"),
    ("(?<=.)h", ""), ("_", ""))]


_ROMANCE = ("fr", "es", "it", "pt", "ca", "ro")


def sound_key(word: str, lang: str = "en") -> str:
    """A rough spelling-independent form of a word: no accents, Cyrillic in Latin letters, letters that sound
    alike merged (ph/f, c/k/s, w/v, y/i), a silent h and doubled letters dropped. Vowels are kept."""
    s = unicodedata.normalize("NFKD", word.lower())
    s = "".join(_CYRILLIC.get(c, c) for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-zA-Z]", "", s)
    s = s.replace("sch", "S" if lang == "de" else "sk")  # school, scholar; German Schule
    if lang in _ROMANCE:
        s = s.replace("qu", "k")  # French, Spanish, Italian, Portuguese: qui, que
    if lang == "fr":
        s = s.replace("ch", "S")  # perché, alléché
    for rx, rep in _RULES:
        s = rx.sub(rep, s)
    return re.sub(r"(.)\1+", r"\1", s)


def _consonants(key: str) -> str:
    return key[:1] + re.sub(r"[aeiou]", "", key[1:])


def _lev(a: str, b: str) -> int:
    from folivox.qa import levenshtein

    return levenshtein(a, b)


def sounds_alike(expected: str, heard: str, lang: str = "en") -> bool:
    """Lenient: a homophone or an ASR spelling variant. One letter in four may differ, or the consonants may
    differ by one in three while the whole word is at most half different (fold / foal, hare / hair)."""
    a, b = sound_key(expected, lang), sound_key(heard, lang)
    if a == b:
        return True
    if not a or not b:
        return False
    d = _lev(a, b) / max(len(a), len(b))
    ca, cb = _consonants(a), _consonants(b)
    dc = _lev(ca, cb) / max(len(ca), len(cb))
    return d <= 0.25 or (dc <= 0.34 and d <= 0.5)


STRICT_LETTERS = 6  # a long must-hear key may differ in one vowel per this many letters (Clytemnestra/Clytaemnestra)


def heard_as(expected: str, heard: str, lang: str = "en") -> bool:
    """Strict, for must-hear words: the same sound key; in a name of STRICT_LETTERS letters or more, the same
    consonants with one vowel off per STRICT_LETTERS letters."""
    a, b = sound_key(expected, lang), sound_key(heard, lang)
    if not a or not b:
        return False
    if a == b:
        return True
    n = max(len(a), len(b))
    return n >= STRICT_LETTERS and _consonants(a) == _consonants(b) and _lev(a, b) <= n // STRICT_LETTERS


# ---------------------------------------------------------------------------------------------- alignment

def align(ref: list[str], hyp: list[str], lang: str = "en") -> list[tuple[str, int, int, int, int]]:
    """Word alignment as (op, i1, i2, j1, j2) runs, like difflib's opcodes: "equal" where the sound keys are equal,
    "diff" for everything between. A substitution costs less the more the words sound alike, so a misheard word
    lines up with the word it stands for rather than with a neighbour."""
    kr = [sound_key(w, lang) for w in ref]
    kh = [sound_key(w, lang) for w in hyp]
    n, m = len(ref), len(hyp)
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[""] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i][j]
            if c == inf:
                continue
            if i < n and c + 1 < cost[i + 1][j]:
                cost[i + 1][j], back[i + 1][j] = c + 1, "d"
            if j < m and c + 1 < cost[i][j + 1]:
                cost[i][j + 1], back[i][j + 1] = c + 1, "i"
            if i < n and j < m:
                a, b = kr[i], kh[j]
                s = 0.0 if a == b else 0.4 + 1.2 * _lev(a, b) / max(len(a), len(b), 1)  # unlike pair > del + ins
                if c + s < cost[i + 1][j + 1]:
                    cost[i + 1][j + 1], back[i + 1][j + 1] = c + s, ("e" if s == 0 else "s")
    path = []
    i, j = n, m
    while i or j:
        op = back[i][j]
        path.append(op)
        i, j = (i - 1, j - 1) if op in "es" else (i - 1, j) if op == "d" else (i, j - 1)
    path.reverse()
    runs: list[tuple[str, int, int, int, int]] = []
    i = j = 0
    for op in path:
        kind = "equal" if op == "e" else "diff"
        di, dj = (1, 1) if op in "es" else (1, 0) if op == "d" else (0, 1)
        if runs and runs[-1][0] == kind:
            runs[-1] = (kind, runs[-1][1], i + di, runs[-1][3], j + dj)
        else:
            runs.append((kind, i, i + di, j, j + dj))
        i, j = i + di, j + dj
    return runs


# ---------------------------------------------------------------------------------------------- must-hear words

_WORD = re.compile(r"[^\W\d_](?:[^\W\d_]|['’\-][^\W\d_])*", re.UNICODE)
_SENTENCE_START = re.compile(r"(?:^|[.!?…:;]\s+|[«“\"(\[—–]\s*)$")


@dataclass(frozen=True)
class MustHear:
    """A word the take must contain: its tokens in the check text and the forms it may be heard as."""
    tokens: tuple[str, ...]
    forms: tuple[str, ...]  # the spelling and the respelling
    respellings: tuple[str, ...] = ()  # the forms that are respellings, heard by their sounds (:func:`said_as`)
    phonemes: str = ""  # a Words to check entry's own phonemes (``[K][W][OW1][TH]``), for folivox.qa.phonemes


def listed(source: str, lang: str = "en", lexicon=None) -> list[MustHear]:
    """The fragment's Words to check entries, each heard right as its spelling or its respelling."""
    return must_hear(source, lang, lexicon, (), capitalised=False)


def must_hear(source: str, lang: str = "en", lexicon=None, names=(), capitalised: bool = True) -> list[MustHear]:
    """The must-hear words of a fragment's check text: Words to check entries (heard as the spelling or the
    respelling), the book's names, and words capitalised in mid-sentence that the fragment never writes in lower
    case (Golgotha in "the road to Golgotha"; not the first word of a sentence)."""
    from folivox.qa import canonical

    if lang in _NO_SPACES:
        return []
    fn = function_words(lang)
    out: dict[tuple[str, ...], set[str]] = {}
    said: dict[tuple[str, ...], set[str]] = {}
    phones: dict[tuple[str, ...], str] = {}

    def add(text: str, *forms: str, respelling: str = "", phonemes: str = "") -> None:
        toks = tuple(canonical(text, lang).split())
        if toks and not all(t in fn for t in toks):
            out.setdefault(toks, set()).update(f for f in (*forms, respelling) if f)
            if respelling:
                said.setdefault(toks, set()).add(respelling)
            if phonemes:
                phones.setdefault(toks, phonemes)

    for e in getattr(lexicon, "entries", None) or ():
        word = e.word.rstrip("*")
        plain = _strip(e.plain) if e.plain else ""
        rich = e.rich if e.phonemes else ""
        if plain and re.search(rf"(?<!\w){re.escape(plain)}", source, re.IGNORECASE):
            # the check text holds it (Lexicon.apply(quality_control=True))
            add(plain, word, respelling=plain, phonemes=rich)
        elif e.pattern.search(source):
            add(word, word, respelling=plain or "", phonemes=rich)  # only phonemes: the check text keeps the word

    def made(toks: tuple[str, ...], forms: set[str]) -> MustHear:
        return MustHear(toks, tuple(sorted(forms)), tuple(sorted(said.get(toks, ()))), phones.get(toks, ""))

    if not capitalised:
        return [made(t, f) for t, f in out.items()]
    for name in names:
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", source, re.IGNORECASE):
            add(name, name)
    lower = {m.group(0).lower() for m in _WORD.finditer(source) if m.group(0)[0].islower()}
    for m in _WORD.finditer(source):
        w = re.sub(r"['’]s$", "", m.group(0))
        if len(w) < 3 or not w[0].isupper() or w.isupper() or w.lower() in lower:
            continue
        if not _SENTENCE_START.search(source[max(0, m.start() - 64):m.start()]):
            add(w, w)
    return [made(t, f) for t, f in out.items()]


def as_heard(reference: str, hypothesis: str, lang: str = "en", must=()) -> tuple[str, list[MustHear]]:
    """The check text with each listed word (a must-hear word with a spelling and a respelling) in the words Whisper
    wrote in its place when they write one of its forms, and the must-hear words to look for in it. A word read right
    then costs nothing whether Whisper writes the name ("Zarathustra") or the respelling the engine was given
    ("Zara-thoos-tra"). "Writes" is the same sound key (:func:`sound_key`: "Zaratustra", "Zara thoos tra" count;
    "Mephisto feels" does not and is judged as before), or for a respelling its sounds (:func:`said_as`: "arimun" for
    "Ah-rih-muhn", "Kuhalin" for "Koo-huh-lin").
    Unchanged text when no form is swapped."""
    from folivox.qa import canonical, levenshtein, strip_hallucinations

    items = [m for m in must if len(m.forms) > 1]
    if not items or lang in _NO_SPACES:
        return reference, list(must)
    ref = canonical(reference, lang).split()
    hyp = canonical(strip_hallucinations(hypothesis, reference, lang), lang).split()
    runs = align(ref, hyp, lang)
    swaps: dict[int, tuple[int, tuple[str, ...]]] = {}
    found: dict[MustHear, set[tuple[str, ...]]] = {}
    for start, item in _positions(ref, items):
        end = start + len(item.tokens)
        if any(s <= start < e or start <= s < end for s, (e, _) in swaps.items()):
            continue  # inside a longer word already swapped
        heard = [hyp[j] for j in hyp_span(runs, start, end)]
        spans = [tuple(heard[a:b]) for a in range(len(heard)) for b in range(a + 1, min(len(heard), a + 4) + 1)]
        if "".join(item.tokens) in {"".join(s) for s in spans}:
            continue  # written as the check text has it
        said = {"".join(canonical(r, lang).split()): r for r in item.respellings}  # as written: its syllables
        forms = {"".join(canonical(f, lang).split()) for f in item.forms} - {""}
        written = [(levenshtein(f, "".join(s)), s) for s in sorted(spans) for f in sorted(forms)
                   if sound_key(f, lang) == sound_key("".join(s), lang)
                   or (f in said and said_as(said[f], "".join(s), lang))]
        if written:
            best = min(written)[1]
            swaps[start] = (end, best)
            found.setdefault(item, set()).add(best)
    if not swaps:
        return reference, list(must)
    out: list[str] = []
    i = 0
    while i < len(ref):
        if i in swaps:
            end, toks = swaps[i]
            out += toks
            i = end
        else:
            out.append(ref[i])
            i += 1
    extra = [MustHear(t, m.forms, m.respellings) for m, ts in found.items() for t in ts]
    return " ".join(out), [*must, *extra]


# a respelling's vowels as the sounds they write; "uh" (the unstressed vowel) is any one vowel
_SAID_VOWELS = (("uh", "*"), ("oo", "u"), ("ee", "i"), ("ih", "i"), ("ah", "a"), ("eh", "e"), ("oh", "o"), ("aw", "o"))


def said_as(respelling: str, heard: str, lang: str = "en") -> bool:
    """Whether ``heard`` writes the sounds of ``respelling``: the same sound key once the respelling's vowels are read
    as the sounds they stand for (oo as u, ee and ih as i, ah as a, oh and aw as o), syllable by syllable, its "uh"
    matching any one vowel, since a recogniser writes that vowel as it likes ("Koo-huh-lin" heard as "Kuhalin",
    "Ah-rih-muhn" as "arimun"). Every consonant and every syllable must be there: "Arir Mun", "Kevin" and "Kulin" are
    not "Ah-rih-muhn" and "Koo-huh-lin", and "thin" is not "uh-thee-nuh"."""
    syllables = []
    for s in respelling.lower().split("-"):
        for spelt, sound in _SAID_VOWELS:
            s = s.replace(spelt, sound)
        syllables.append(s)
    s = "".join(syllables)
    keys = [sound_key(p, lang) for p in s.split("*")]
    keys = keys[:1] + [k[1:] if k.startswith("h") else k for k in keys[1:]]  # an h inside the word is silent there too
    heard_key = sound_key(heard, lang)
    if len("".join(keys)) < 2 or not heard_key:
        return False
    return re.fullmatch("[aeiou]".join(map(re.escape, keys)), heard_key) is not None


def hyp_span(runs, i1: int, i2: int) -> list[int]:
    """The heard tokens aligned with reference tokens i1..i2 (of :func:`align`): one to one in an equal run, the
    whole difference otherwise."""
    out: list[int] = []
    for op, a1, a2, b1, b2 in runs:
        if op == "equal":
            out += [b1 + (i - a1) for i in range(max(a1, i1), min(a2, i2))]
        elif a1 < i2 and i1 < max(a2, a1 + 1):
            out += list(range(b1, b2))
    return sorted(set(out))


def _strip(respelling: str) -> str:
    from folivox.text.pronounce import strip_stress

    return strip_stress(respelling).replace("+", "")


# ---------------------------------------------------------------------------------------------- the check

@dataclass
class WordReport:
    checked: bool = False  # False: too short or a language without spaces; the CER check alone applies
    errors: list[tuple[str, str]] = field(default_factory=list)  # content-word errors: (expected, heard)
    missed: list[tuple[str, str]] = field(default_factory=list)  # must-hear words not heard: (word, heard instead)

    def count(self, level: str) -> int:
        """Word errors that fail a take at ``level``."""
        if level == "standard":
            return len(self.errors)
        if level == "high":
            return len(set(self.errors) | set(self.missed))
        return 0


def check(reference: str, hypothesis: str, lang: str = "en", must=()) -> WordReport:
    """The word errors of a take recognised as ``hypothesis``, against the check text ``reference``."""
    from folivox.qa import canonical, strip_hallucinations

    rep = WordReport()
    ref_c = canonical(reference, lang)
    if lang in _NO_SPACES or len(ref_c) < MIN_CHARS:
        return rep
    rep.checked = True
    ref = ref_c.split()
    hyp = canonical(strip_hallucinations(hypothesis, reference, lang), lang).split()
    fn = function_words(lang)
    runs = align(ref, hyp, lang)
    for op, i1, i2, j1, j2 in runs:
        if op == "equal":
            continue
        r, h = ref[i1:i2], hyp[j1:j2]
        if all(w in fn for w in r + h):
            continue  # only function words differ
        if not _tolerated(r, h, lang, fn):
            rep.errors.append((" ".join(r), " ".join(h)))
    for start, item in _positions(ref, must):
        end = start + len(item.tokens)
        hit = [x for x in runs if x[0] == "diff" and x[1] < end and start < max(x[2], x[1] + 1)]
        if not hit:
            continue  # every token heard exactly
        heard = hyp[min(x[3] for x in hit):max(x[4] for x in hit)]
        said = ref[min(x[1] for x in hit):max(x[2] for x in hit)]
        if heard_as("".join(said), "".join(heard), lang):
            continue  # the same sounds, split or joined otherwise ("north wind" / "northwind")
        if not _heard(item, heard, lang):
            rep.missed.append((" ".join(item.tokens), " ".join(heard)))
    return rep


def _positions(ref: list[str], must) -> list[tuple[int, MustHear]]:
    out = []
    for item in must:
        n = len(item.tokens)
        out += [(i, item) for i in range(len(ref) - n + 1) if tuple(ref[i:i + n]) == item.tokens]
    return out


def _heard(item: MustHear, heard: list[str], lang: str) -> bool:
    """Whether some run of the heard words (up to four, joined) strictly matches the spelling or the respelling."""
    for a in range(len(heard)):
        for b in range(a + 1, min(len(heard), a + 4) + 1):
            joined = "".join(heard[a:b])
            if any(heard_as(f, joined, lang) for f in item.forms):
                return True
    return False


def _tolerated(r: list[str], h: list[str], lang: str, fn) -> bool:
    """Whether expected words ``r`` heard as ``h`` are not a word error: the content words sound alike once split
    or joined words are put together and function words are left aside."""
    rc = [w for w in r if w not in fn]
    hc = [w for w in h if w not in fn]
    if not rc or not hc:
        return False  # a content word dropped or added
    if len(rc) <= 3 and len(hc) <= 3:
        if sounds_alike("".join(rc), "".join(hc), lang) or sounds_alike("".join(r), "".join(h), lang):
            return True
    if len(rc) == len(hc):
        return all(sounds_alike(a, b, lang) for a, b in zip(rc, hc, strict=True))
    return False
