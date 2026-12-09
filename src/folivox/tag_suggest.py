"""Expression tags proposed for a reader to accept: by rules, or by the book's markup language model.

A suggestion never changes the audio. It is kept in the markup apart from the tags (``ChapterMarkup.suggestions``) and
becomes a tag only when a person accepts it; a dismissed one is remembered and not proposed again. Measured on
public-domain chapters (tools/perf/tags/autotag_spike.py): strict rules (speech verbs, adverbs, a word in capitals)
were 0.70 precise on a held-out set, and punctuation cues (ellipses, "!!") over-tagged, so they are left out. The
rules read English only; other languages get suggestions from the language model alone.

The model suggester goes through the same provider, model and consent as the book's markup (``markup_llm``): it
sends only paragraphs with speech, as the automatic markup does, and nothing else.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from folivox import markup as mk

TAGS = ("whisper", "low voice", "laughing", "chuckle", "sigh", "sobbing", "shouting", "screaming", "angry", "sad",
        "excited", "nervous", "emphasis")

VERBS = (  # (pattern over the narration around a line, tag), the first that matches wins
    (r"\bwhisper(?:ed|ing|s)?\b", "whisper"),
    (r"\b(?:murmur|mutter)(?:ed|ing|s)?\b|\bin a low(?:,? \w+)? (?:voice|tone)\b|\bunder (?:his|her|their) breath\b",
     "low voice"),
    (r"\blaugh(?:ed|ing|s)?\b", "laughing"),
    (r"\b(?:chuckl|giggl|titter)(?:ed|ing|es|e)?\b", "chuckle"),
    (r"\bsigh(?:ed|ing|s)?\b|\bwith a sigh\b", "sigh"),
    (r"\b(?:sob|sobb)(?:ed|ing|s)?\b|\bin tears\b|\bweeping\b", "sobbing"),
    (r"\b(?:shout|yell|roar|bawl|bellow|thunder)(?:ed|ing|s)?\b", "shouting"),
    (r"\b(?:scream|shriek|squeal)(?:ed|ing|s)?\b", "screaming"),
    (r"\b(?:angrily|crossly|indignantly|furiously|sharply|fiercely)\b|\b(?:snapped|growled|snarled)\b", "angry"),
    (r"\b(?:sadly|mournfully|sorrowfully|dolefully)\b", "sad"),
    (r"\b(?:eagerly|excitedly|delightedly|joyfully)\b", "excited"),
    (r"\b(?:timidly|nervously|anxiously|hesitatingly)\b", "nervous"),
)
_VERBS = tuple((re.compile(p, re.I), t) for p, t in VERBS)
QUOTE = re.compile(r'"[^"]*"|“[^”]*”|‘[^’]*’(?=\W|$)')
CAPITALS = re.compile(r"(?<![A-Za-z])_([A-Za-z][A-Za-z']*)_(?![A-Za-z])|(?<![A-Za-z])([A-Z]{3,})(?![A-Za-z])")
NOT_EMPHASIS = {"I", "OK"}


@dataclass(frozen=True)
class Suggestion:
    chapter: int
    block: int
    at: int  # offset in the block text: the tag goes in front of the word there
    tag: str
    by: str  # "rules" or "model"
    why: str  # what in the text led to it, for the person deciding


def _first_word(text: str, start: int, end: int) -> int:
    m = re.search(r"\w", text[start:end])
    return start + m.start() if m else start


def _paragraph_rules(text: str) -> list[tuple[int, str, str]]:
    """(offset, tag, why) for one paragraph: at most one per line of speech."""
    quotes = list(QUOTE.finditer(text))
    if not quotes:
        return []
    found: dict[int, tuple[str, str]] = {}  # quote index -> (tag, why)
    edges = [0, *[x for q in quotes for x in (q.start(), q.end())], len(text)]
    for k in range(len(quotes) + 1):  # the narration before quote k (k == len: after the last one)
        narration = text[edges[2 * k]:edges[2 * k + 1]]
        hit = next(((t, m.group(0)) for rx, t in _VERBS if (m := rx.search(narration))), None)
        if hit is None:
            continue
        # an attribution right after a line is about that line ("…," said Alice); otherwise about the next one
        target = k - 1 if k > 0 and re.match(r"\W{0,3}\s*\w", narration) else k
        if 0 <= target < len(quotes) and target not in found:
            found[target] = hit
    out = [(_first_word(text, quotes[k].start(), quotes[k].end()), tag, why) for k, (tag, why) in found.items()]
    for k, q in enumerate(quotes):
        if k in found:
            continue
        m = next((m for m in CAPITALS.finditer(text, q.start(), q.end())
                  if (m.group(1) or m.group(2)) not in NOT_EMPHASIS), None)
        if m:
            out.append((m.start(), "emphasis", m.group(0)))
    return sorted(out)


def by_rules(chapters: list, lang: str) -> list[Suggestion]:
    """Suggestions for every paragraph of ``chapters`` (a book's ``chapters(depth)``), English only."""
    if lang != "en":
        return []
    return [Suggestion(ci, bi, at, tag, "rules", f"“{why}”")
            for ci, ch in enumerate(chapters) for bi, b in enumerate(ch.blocks) if "\n" not in b.text
            for at, tag, why in _paragraph_rules(b.text)]


# ---- the book's markup language model -----------------------------------------------------------------------------

SYSTEM = ("You prepare novels for an audiobook voice model. You answer with one JSON object and nothing else. "
          "You never invent text that is not in the paragraph.")
PROMPT = """Book language: {lang}.
Suggest expression tags for the voice. Allowed tags: {tags}.
Be sparing: an over-tagged audiobook sounds hammy. Suggest a tag for a paragraph ONLY when the text itself says how
a line is delivered (a speech verb or adverb such as "whispered", "laughed", "sighed", "shouted", "angrily", or a
word set apart for emphasis) and a plain, good narration would miss it. Most paragraphs need no tag. At most one tag
per paragraph. "before" is the exact word of the paragraph the tag goes in front of (the first word of the line it is
about, or the emphasised word).

Reply with this JSON: {{"tags": {{"<paragraph number>": {{"tag": str, "before": str}}}}}}, listing only the
paragraphs you tag (an empty object when none needs one).

Paragraphs (numbered [B..]):
{text}"""


def _check(reply: dict) -> dict:
    tags = reply["tags"]
    if not isinstance(tags, dict):
        raise ValueError("tags must be an object")
    return tags


def with_model(chapters: list, lang: str, runner, chapter_filter: set[int] | None = None,
               progress=lambda done, total: None, cancelled=lambda: False) -> list[Suggestion]:
    """Suggestions from the book's markup model (``runner``: a markup_llm.Runner made the way the markup makes it).
    A reply's tag must be on the list and its word must be in the paragraph; anything else is left out."""
    from folivox import markup_llm as ml

    wins = [w for w in ml.windows(chapters, only_speech=True)
            if chapter_filter is None or w.chapter in chapter_filter]
    out: list[Suggestion] = []
    for n, w in enumerate(wins):
        if cancelled():
            break
        prompt = PROMPT.format(lang=ml.LANG_NAMES.get(lang, lang), tags=", ".join(TAGS), text=w.text())
        try:
            tags = runner.ask(SYSTEM, prompt, _check)
        except ValueError:
            continue
        texts = dict(w.blocks)
        for key, item in tags.items():
            try:
                b = int(str(key).lstrip("Bb"))
                tag, before = mk.norm_tag(str(item["tag"])), str(item["before"]).strip()
            except (KeyError, TypeError, ValueError):
                continue
            text = chapters[w.chapter].blocks[b].text if b in texts else ""
            at = _word_at(text, before)
            if tag in TAGS and at is not None:
                out.append(Suggestion(w.chapter, b, at, tag, "model", f"before “{before}”"))
        progress(n + 1, len(wins))
    return out


def _word_at(text: str, word: str) -> int | None:
    """Where ``word`` starts in ``text`` as a whole word, inside a line of speech when it is there too."""
    if not word or not text:
        return None
    hits = [m.start() for m in re.finditer(rf"(?<!\w){re.escape(word)}(?!\w)", text)]
    if not hits:
        return None
    spoken = [h for h in hits if any(q.start() < h < q.end() for q in QUOTE.finditer(text))]
    return (spoken or hits)[0]


# ---- keeping them --------------------------------------------------------------------------------------------------

def _key(d: dict) -> tuple[int, int, str]:
    return int(d["b"]), int(d["at"]), str(d["tag"])


def _sentence_of(text: str, at: int) -> tuple[int, int]:
    starts = [0, *[m.end() for m in re.finditer(r"[.!?…]+[\"”’]*\s+", text)]]
    a = max(s for s in starts if s <= at)
    nxt = [s for s in starts if s > at]
    return a, (nxt[0] if nxt else len(text) + 1)


def add(markup: mk.Markup, found: list[Suggestion], texts: dict[tuple[int, int], str] | None = None) -> int:
    """Keep new suggestions in the markup: not where a tag already is, not one a person dismissed, and at most one
    per sentence (``texts`` maps (chapter, block) to the block text, for the sentence check). Returns how many."""
    n = 0
    for s in found:
        cm = markup.chapter(s.chapter)
        key = (s.block, s.at, mk.norm_tag(s.tag))
        if any((m.block, m.at, m.tag) == key for m in cm.marks) or any(_key(d) == key for d in cm.dismissed):
            continue
        if any(_key(d) == key for d in cm.suggestions):
            continue
        text = (texts or {}).get((s.chapter, s.block))
        if text is not None:
            a, b = _sentence_of(text, s.at)
            if any(d["b"] == s.block and a <= d["at"] < b for d in cm.suggestions) or any(
                    m.block == s.block and a <= m.at < b for m in cm.marks):
                continue
        elif any(d["b"] == s.block and d["at"] == s.at for d in cm.suggestions):
            continue
        cm.suggestions.append({"b": s.block, "at": s.at, "tag": key[2], "by": s.by, "why": s.why})
        n += 1
    for cm in markup.chapters.values():
        cm.suggestions.sort(key=lambda d: (d["b"], d["at"]))
    return n


def _take(markup: mk.Markup, chapter: int, block: int, at: int, tag: str) -> dict | None:
    cm = markup.chapters.get(chapter)
    if cm is None:
        return None
    key = (block, at, mk.norm_tag(tag))
    hit = next((d for d in cm.suggestions if _key(d) == key), None)
    if hit is not None:
        cm.suggestions.remove(hit)
    return hit


def accept(markup: mk.Markup, chapter: int, block: int, at: int, tag: str) -> bool:
    """The suggestion becomes a tag of the book. False when there is no such suggestion."""
    if _take(markup, chapter, block, at, tag) is None:
        return False
    markup.add_mark(chapter, block, at, tag)
    return True


def dismiss(markup: mk.Markup, chapter: int, block: int, at: int, tag: str) -> bool:
    """The suggestion goes, and is not proposed again. False when there is no such suggestion."""
    if _take(markup, chapter, block, at, tag) is None:
        return False
    markup.chapter(chapter).dismissed.append({"b": block, "at": at, "tag": mk.norm_tag(tag)})
    return True
