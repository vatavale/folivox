"""What each engine is given for an expression tag.

Measured on audio.cpp v0.9.4 (2026-12-01, tools/perf/tags): Fish S2 acts on any bracketed direction and never read a
whole one aloud; Drama 3 acts strongly on its own ``[laughs]`` and ``[sighs]`` and on the short documented tags;
CosyVoice 3 reads aloud every tag that is not one of its tokens. So a tag is written in the engine's own spelling, or
not at all: nothing that would be read aloud reaches an engine. CosyVoice 3 gets only laughter, sigh, breath and
emphasis.
"""
from __future__ import annotations

from folivox.markup import known_tags, norm_tag

STRONG = "<strong>"  # CosyVoice 3's emphasis: the planner wraps the next word in <strong>…</strong>

LAUGH = frozenset({"laugh", "laughs", "laughing", "laughter", "chuckle", "chuckles", "chuckling", "giggle", "giggles",
                   "giggling"})
SIGH = frozenset({"sigh", "sighs", "sighing"})
BREATH = frozenset({"breath", "breathe", "breathing", "inhale", "inhales", "exhale", "exhales", "deep breath"})
EMPHASIS = frozenset({"emphasis", "emphasise", "emphasize", "stress", "stressed"})

FISH_FREE = ("fish-s2", "fish")  # Fish S2 and Fish Audio online: any direction, free-form included


def _cosyvoice3(tag: str) -> str:
    if tag in LAUGH:
        return "[laughter]"
    if tag in SIGH:
        return "[sigh]"
    if tag in BREATH:
        return "[breath]"
    if tag in EMPHASIS:
        return STRONG
    return ""


def _drama3(tag: str) -> str:
    if tag in LAUGH:
        return "[laughs]"
    if tag in SIGH:
        return "[sighs]"
    return f"[{tag}]" if tag in known_tags() else ""  # the documented short tags; free-form ones are dropped


def render(engine: str, tag: str) -> str:
    """The text ``engine`` is given for ``tag``: ``[tag]`` in its spelling, :data:`STRONG`, or "" (dropped)."""
    tag = norm_tag(tag)
    if not tag:
        return ""
    if engine in FISH_FREE:
        return f"[{tag}]"
    if engine == "fish-drama3":
        return _drama3(tag)
    if engine == "cosyvoice3":
        return _cosyvoice3(tag)
    return ""


def takes_any(engine: str) -> bool:
    """Whether the engine acts on any expression tag at all (cloud engines other than Fish read the text plain)."""
    return engine in (*FISH_FREE, "fish-drama3", "cosyvoice3")


def dropped(engine: str, used: set[str]) -> set[str]:
    """The tags of ``used`` that ``engine`` does not take."""
    return {t for t in used if not render(engine, t)}
