"""Format-independent book model produced by every reader."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum

# Average Russian narration speed with pauses, characters (incl. spaces) per second.
# Measured on CosyVoice 3 zero-shot output; used only for estimates.
CHARS_PER_SECOND = 14.0


class BlockKind(str, Enum):
    PARAGRAPH = "p"
    SUBTITLE = "subtitle"  # heading inside a chapter that does not start a new one
    EPIGRAPH = "epigraph"
    POEM = "poem"  # one stanza; lines separated by "\n"
    QUOTE = "quote"
    AUTHOR = "author"  # attribution under an epigraph or quote


@dataclass
class Block:
    kind: BlockKind
    text: str


@dataclass
class Section:
    title: str | None = None
    blocks: list[Block] = field(default_factory=list)
    children: list[Section] = field(default_factory=list)

    @property
    def chars(self) -> int:
        own = sum(len(b.text) for b in self.blocks) + len(self.title or "")
        return own + sum(c.chars for c in self.children)

    def is_empty(self) -> bool:
        return not self.blocks and all(c.is_empty() for c in self.children)

    def walk(self) -> Iterator[Section]:
        yield self
        for c in self.children:
            yield from c.walk()


@dataclass
class Chapter:
    """A flat unit of audio output: one chapter marker in the m4b."""

    title: str
    blocks: list[Block]
    # Headings spoken at the start (e.g. ["Часть первая", "Глава 1"]).
    headings: list[str] = field(default_factory=list)

    @property
    def chars(self) -> int:
        return sum(len(b.text) for b in self.blocks) + sum(len(h) for h in self.headings)


@dataclass
class Book:
    title: str = ""
    authors: list[str] = field(default_factory=list)
    lang: str = ""  # ISO 639-1; detected from the text when the file has no metadata
    annotation: str = ""
    year: str = ""
    cover: bytes | None = None
    cover_mime: str | None = None
    sections: list[Section] = field(default_factory=list)
    source_format: str = ""
    # Plain-language notes for the user about how the book will be read (e.g. an unsupported language).
    warnings: list[str] = field(default_factory=list)

    @property
    def author(self) -> str:
        return ", ".join(self.authors)

    @property
    def chars(self) -> int:
        return sum(s.chars for s in self.sections)

    @property
    def estimated_seconds(self) -> float:
        from folivox import lang as languages

        try:
            cps = languages.get(self.lang or "ru").chars_per_second
        except ValueError:
            cps = CHARS_PER_SECOND
        return self.chars / cps

    def chapters(self, max_depth: int = 2) -> list[Chapter]:
        """Flatten the section tree into audio chapters.

        A section becomes a chapter when it has no sub-sections or when ``max_depth`` is
        reached. A parent's title and own blocks (e.g. a part title with an epigraph) are
        prepended to its first child chapter so nothing is lost and nothing is duplicated.
        """
        from folivox import lang as languages

        language = languages.get(self.lang or "ru")
        out: list[Chapter] = []
        intro_fallbacks = 0

        def visit(sec: Section, depth: int, pending_headings: list[str], pending_blocks: list[Block],
                  title_prefix: list[str]):
            heads = pending_headings + ([bare_number_title(sec.title, self.lang)] if sec.title else [])
            if not sec.children or depth >= max_depth:
                blocks = pending_blocks + sec.blocks
                for c in sec.children:
                    blocks += _flatten_blocks(c)
                if not blocks and not heads:
                    return
                nonlocal intro_fallbacks
                names = title_prefix + ([bare_number_title(sec.title, self.lang)] if sec.title else [])
                title = ". ".join(names) if names else (
                    language.intro_label if not out else language.chapter_label.format(n=len(out) + 1))
                if not names and not out:
                    intro_fallbacks += 1
                out.append(Chapter(title=title, blocks=blocks, headings=heads))
                return
            first = True
            kids = [c for c in sec.children if not c.is_empty()]
            if not kids:  # only a title + own blocks
                visit(Section(sec.title, sec.blocks), max_depth, pending_headings, pending_blocks, title_prefix)
                return
            for c in kids:
                prefix = title_prefix + ([sec.title] if sec.title else [])
                visit(c, depth + 1, heads if first else [], (pending_blocks + sec.blocks) if first else [],
                      prefix)
                first = False

        for s in self.sections:
            if not s.is_empty() or s.title:
                visit(s, 1, [], [], [])
        if len(out) == 1 and intro_fallbacks and self.title:
            out[0].title = self.title
        return out


_BARE_NUMBER = re.compile(r"^\s*(\d{1,3}|[IVXLCDM]{1,7})\s*\.?\s*$")


def bare_number_title(title: str, lang: str = "ru") -> str:
    """"7" or "VII" → "Глава 7" / "Chapter VII" (in the book language); other titles unchanged."""
    if not _BARE_NUMBER.match(title):
        return title
    from folivox.lang import get

    return get(lang or "ru").chapter_label.format(n=title.strip().rstrip("."))


def _flatten_blocks(sec: Section) -> list[Block]:
    blocks: list[Block] = []
    if sec.title:
        blocks.append(Block(BlockKind.SUBTITLE, sec.title))
    blocks += sec.blocks
    for c in sec.children:
        blocks += _flatten_blocks(c)
    return blocks


_WS = re.compile(r"[ \t\r\f\v\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
_INVISIBLE = re.compile(r"[\u00ad\u200b-\u200d\u2060\ufeff]")
# Google Docs wraps every styled run in U+200B, so "two\u200b\u200bwords" is a run boundary where a space stood.
# Two or more U+200B between a word character (or closing punctuation: ",\u200b\u200bwho") and the next word
# (or an opening quote / bracket) are that space; a single one, or one after a hyphen, is only dropped.
# Scripts written without spaces never get one inserted.
_ZWSP_GAP = re.compile(r"([\w,.;:!?…)\]»”’\"'])\u200b{2,}(?=[\w“‘«„(\[])")
_NO_SPACE = re.compile(
    "[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef\U00020000-\U0002fa1f]")


def _zwsp_gap(m: re.Match) -> str:
    before, after = m.group(1), m.string[m.end()]
    return before if _NO_SPACE.match(before) or _NO_SPACE.match(after) else before + " "


def clean_text(s: str) -> str:
    """Collapse whitespace, drop soft hyphens / zero-width chars. Keeps "\\n" (poem lines).

    A run of two or more U+200B between word characters becomes a space (a styled-run boundary).
    """
    s = _ZWSP_GAP.sub(_zwsp_gap, s)
    s = _INVISIBLE.sub("", s)
    lines = [_WS.sub(" ", ln).strip() for ln in s.split("\n")]
    return "\n".join(ln for ln in lines if ln)


_PRINT_TITLE = re.compile(r"\s+[-\u2010-\u2015\u2212]\s+"
                          r"(?:Google (?:Docs|Sheets|Slides)|(?:Документы|Таблицы|Презентации) Google)\s*$")


def clean_title(s: str) -> str:
    """Drop the " - Google Docs" (or Sheets / Slides) Chrome adds to the title of a page printed to PDF."""
    return _PRINT_TITLE.sub("", s.strip())


def one_line(s: str) -> str:
    return clean_text(s).replace("\n", " ")
