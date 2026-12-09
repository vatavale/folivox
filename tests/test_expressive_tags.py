"""Expressive tags: QA, tag text limits, bracketed book text, inline tags, the per-engine tag table.

Inputs are the observed outputs of the 2026-12-01 spike (tools/perf/tags/expressive_tags_spike.py),
public-domain text from Alice's Adventures in Wonderland.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ALICE = "Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do."
# what Whisper heard from CosyVoice 3 given "[whisper] " + ALICE (spike run cv, seed 11)
HEARD_PLAIN = "Alice was beginning to get very tired of sitting by her sister on the bank and of having nothing to do."
HEARD_WHISPER = "Whisper, " + HEARD_PLAIN


class _Synth:
    def __init__(self, audio, sample_rate):
        self.audio, self.sample_rate, self.seconds = audio, sample_rate, 0.0


class _Engine:
    sample_rate = 1000
    local = True


class _Says:
    """Stub engine: every take is heard as ``heard`` (tone of a natural length for it)."""

    engine = _Engine()

    def __init__(self, heard: str):
        self.heard, self.calls = heard, []

    def synthesize(self, key, text, seed, speed=1.0):
        self.calls.append(text)
        n = int(len(self.heard) * 0.065 * 1000)
        return _Synth((0.5 * np.sin(np.arange(n) / 3)).astype(np.float32), 1000)


class _Hears:
    def __init__(self, synth):
        self.synth = synth

    def transcribe(self, audio, sr):
        return self.synth.heard


def _take(heard: str, text: str):
    from folivox.pipeline import RenderOptions, _best_take
    from folivox.qa import threshold_for

    synth = _Says(heard)
    opts = RenderOptions(output=Path("x.m4b"), voice_wav=Path("v.wav"), max_takes=2, lang="en")
    sc, _audio, _hyp, attempts = _best_take(synth, _Hears(synth), opts, "k", text, ALICE)
    return sc, threshold_for(ALICE, opts.qa_threshold, "en"), attempts


def test_a_take_that_reads_its_tag_aloud_fails_qa():
    sc, limit, attempts = _take(HEARD_WHISPER, "[whisper] " + ALICE)
    assert sc > limit
    assert len(attempts) == 2  # retaken, as any failed take is
    sc, limit, _ = _take(HEARD_PLAIN, "[whisper] " + ALICE)
    assert sc <= limit  # the same take passes when its tag is not heard


def test_a_word_of_the_book_that_looks_like_the_tag_is_not_a_tag_read_aloud():
    from folivox.qa import tags_read_aloud

    text = "[whisper] She heard a whisper in the hall."
    assert tags_read_aloud(text, "She heard a whisper in the hall.", "She heard a whisper in the hall.", "en") == []


def test_a_multi_word_tag_cut_by_the_server_is_caught():
    from folivox.qa import tags_read_aloud

    # Fish S2, spike case g-default: the server cut "[whisper in small voice]" and read part of it
    text = "and she hoped they would remember [whisper in small voice] her saucer of milk at tea time"
    source = "and she hoped they would remember her saucer of milk at tea time"
    heard = "and she hoped they would remember Small Voice, her saucer of milk at tea time"
    assert tags_read_aloud(text, source, heard, "en") == ["small", "voice"]


def test_phoneme_markup_of_a_pronunciation_is_not_a_tag():
    from folivox.qa import tags_read_aloud

    assert tags_read_aloud("Say [T AH0] now.", "Say now.", "Say tah now.", "en") == []


# ---- tag text --------------------------------------------------------------------------------------------------

SAD = "[speaking slowly and sadly, almost in tears]"  # an S2 free-form tag from the spike: 44 characters


def test_a_long_free_form_tag_imports_from_the_text_form():
    from folivox import markup as mk

    spans, marks = mk.parse_block(f"{SAD} {ALICE}", ALICE)
    assert spans == [mk.Span(-1, 0, len(ALICE), 0, ("speaking slowly and sadly, almost in tears",))]
    assert marks == []
    with pytest.raises(mk.MarkupError):  # a tag longer than 80 characters is still refused
        mk.parse_block(f"[{'x' * 81}] {ALICE}", ALICE)


# ---- bracketed book text ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("lang", ["en", "ru", "de", "pl"])
def test_bracketed_notes_are_dropped_and_other_bracketed_text_is_read(lang):
    from folivox.lang import get

    out = get(lang).normalize("[Illustration: The White Rabbit checks his watch] Alice opened the little door. "
                              "He paused [sic] and went on. [Figure 3] [Plate II] [footnote 2: see above] [1]")
    assert "[" not in out and "]" not in out
    assert "Illustration" not in out and "Rabbit" not in out and "Figure" not in out and "Plate" not in out
    assert "footnote" not in out.lower() and "see above" not in out
    assert "He paused sic and went on." in out
    assert out.startswith("Alice opened the little door.")


def test_a_fish_fragment_no_longer_carries_book_brackets_as_a_direction():
    from folivox.book import Block, BlockKind, Chapter
    from folivox.text.chunk import ChunkOptions, plan_chapter

    door = "Alice opened the little door and looked along the passage."
    ch = Chapter("", [Block(BlockKind.PARAGRAPH, "[Illustration] " + door)])
    chunks = plan_chapter(ch, ChunkOptions(lang="en", local_engine=False, speak_headings=False))
    assert [c.text for c in chunks] == [door]


# ---- inline tags -------------------------------------------------------------------------------------------------

DOOR = "Alice opened the door, and there, to her great surprise, stood the White Rabbit with a pair of gloves."


def _plan(text: str, marks: list[tuple[str, str]], tags: bool = True, ctx=None):
    from folivox.book import Block, BlockKind, Chapter
    from folivox.markup import Markup
    from folivox.text.chunk import ChunkOptions, MarkupContext, plan_chapter

    mk = Markup()
    for word, tag in marks:
        mk.add_mark(0, 0, text.index(word), tag)
    ch = Chapter("", [Block(BlockKind.PARAGRAPH, text)])
    return plan_chapter(ch, ChunkOptions(lang="en", local_engine=False, speak_headings=False),
                        ctx(mk) if ctx else MarkupContext(mk, 0, tags))


def test_an_inline_tag_stays_inside_its_sentence():
    # before: two requests, "…surprise," and "[emphasis] stood the White Rabbit…", with 0.25 s between them
    chunks = _plan(DOOR, [("stood", "emphasis")])
    assert [c.text for c in chunks] == [DOOR.replace("stood", "[emphasis] stood")]
    assert chunks[0].source == DOOR
    assert chunks[0].markup == "[emphasis]"


def test_a_tag_the_engine_does_not_take_leaves_the_sentence_whole():
    chunks = _plan(DOOR, [("stood", "emphasis")], tags=False)
    assert [c.text for c in chunks] == [DOOR]
    assert chunks[0].markup == ""


def test_a_tag_before_a_sentence_goes_with_that_sentence_in_one_request():
    text = "Alice sat down on the bank. She sighed and looked at the river."
    chunks = _plan(text, [("She", "sighs")])
    assert [c.text for c in chunks] == ["Alice sat down on the bank. [sighs] She sighed and looked at the river."]
    assert chunks[0].source == text


def test_a_tag_at_the_start_of_a_paragraph_is_kept():
    chunks = _plan(DOOR, [("Alice", "whisper")])
    assert [c.text for c in chunks] == ["[whisper] " + DOOR]
    assert chunks[0].source == DOOR


def test_two_inline_tags_in_one_fragment():
    chunks = _plan(DOOR, [("and there", "short pause"), ("stood", "emphasis")])
    assert [c.text for c in chunks] == ["Alice opened the door, [short pause] and there, to her great surprise, "
                                        "[emphasis] stood the White Rabbit with a pair of gloves."]
    assert chunks[0].markup == "[short pause][emphasis]"


class _DropsLastSentence(_Says):
    """Long inputs lose their last sentence; tags are acted on, never heard."""

    def __init__(self):
        super().__init__("")

    def synthesize(self, key, text, seed, speed=1.0):
        import re

        from folivox.text.chunk import sentences

        parts = sentences(text, "en")
        spoken = " ".join(parts[:-1]) if len(text) > 50 and len(parts) > 1 else text
        self.heard = re.sub(r"\[[^\]]*\]\s*", "", spoken)
        return super().synthesize(key, text, seed, speed)


def test_a_split_fragment_checks_each_half_without_its_tags():
    from folivox.pipeline import RenderOptions, _best_take

    synth = _DropsLastSentence()
    opts = RenderOptions(output=Path("x.m4b"), voice_wav=Path("v.wav"), max_takes=2, lang="en")
    text = "Alice sat down on the bank of the river. [sighs] She sighed."
    _sc, _audio, hyp, attempts = _best_take(synth, _Hears(synth), opts, "k", text, "Alice sat down on the bank of "
                                            "the river. She sighed.")
    assert hyp.endswith("She sighed.")
    assert len(attempts) == 4  # two failed whole takes, then each half passes at once (its check text has no tag)


# ---- the per-engine tag table ----------------------------------------------------------------------------------

FREE = "speaking slowly and sadly, almost in tears"


@pytest.mark.parametrize(("engine", "tag", "out"), [
    ("fish-s2", "whisper", "[whisper]"), ("fish-s2", FREE, f"[{FREE}]"), ("fish", "laughing", "[laughing]"),
    ("fish-drama3", "laughing", "[laughs]"), ("fish-drama3", "sigh", "[sighs]"),
    ("fish-drama3", "whisper", "[whisper]"), ("fish-drama3", FREE, ""),
    ("cosyvoice3", "laughing", "[laughter]"), ("cosyvoice3", "chuckle", "[laughter]"),
    ("cosyvoice3", "sighs", "[sigh]"),
    ("cosyvoice3", "breath", "[breath]"), ("cosyvoice3", "emphasis", "<strong>"), ("cosyvoice3", "whisper", ""),
    ("cosyvoice3", "pause", ""), ("cosyvoice3", FREE, ""),
    ("openai", "laughing", ""), ("elevenlabs", "sigh", ""),
])
def test_each_engine_gets_its_own_spelling_of_a_tag_or_nothing(engine, tag, out):
    from folivox.tts import tags

    assert tags.render(engine, tag) == out


SERPENT = "I'm not a serpent, said Alice indignantly. Let me alone!"


def test_cosyvoice_gets_only_its_own_tokens_and_nothing_it_would_read_aloud():
    from folivox.text.chunk import MarkupContext

    plain = _plan(SERPENT, [])[0].text
    chunks = _plan(SERPENT, [("not", "emphasis"), ("said", "whisper"), ("Let", "laughing")],
                   ctx=lambda mk: MarkupContext(mk, 0, True, "cosyvoice3"))
    want = plain.replace("not", "<strong>not</strong>", 1).replace("Let", "[laughter] Let")
    assert [c.text for c in chunks] == [want]
    assert chunks[0].source == plain
    assert chunks[0].markup == "<strong>[laughter]"


def test_a_render_tells_the_planner_its_engine():
    from folivox.markup import Markup
    from folivox.pipeline import RenderOptions, tag_context

    opts = RenderOptions(output=Path("x.m4b"), tts="cosyvoice3")
    ctx = tag_context(Markup(), 0, opts)
    assert ctx.tags and ctx.engine == "cosyvoice3"  # before: CosyVoice 3 got no tags at all
    assert not tag_context(Markup(), 0, RenderOptions(output=Path("x.m4b"), tts="openai")).tags



def test_fish_fragments_are_never_longer_than_one_server_chunk(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from folivox.book import Block, BlockKind, Book, Section
    from folivox.journal import Journal
    from folivox.pipeline import Events, RenderOptions, plan
    from folivox.tts import builds, native

    monkeypatch.setattr(builds, "build_for", lambda *a, **k: SimpleNamespace(id="s2", revision="0" * 12))
    long = " ".join([ALICE] * 12)  # about 1,250 characters, one paragraph
    book = Book(title="T", lang="en", sections=[Section(title="One", blocks=[Block(BlockKind.PARAGRAPH, long)])])

    def longest(tts: str) -> int:
        j = Journal(tmp_path / tts)
        plan(book, RenderOptions(output=tmp_path / "o.m4b", tts=tts, max_chars=5000, stress="none"), j, "v", Events())
        n = max(len(c.text) for c in j.chunks())
        j.close()
        return n

    assert longest("fish-s2") <= native.FISH_TEXT_CHUNK  # a server generation never cuts a fragment (or its tag)
    assert longest("cosyvoice3") > native.FISH_TEXT_CHUNK  # other engines keep the length asked for
