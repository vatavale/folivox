"""Expression tags proposed by rules or by the markup's language model, kept apart until a person accepts one.

Public-domain text from Alice's Adventures in Wonderland.
"""
from __future__ import annotations


def _chapter(*paras: str):
    from folivox.book import Block, BlockKind, Chapter

    return Chapter("VII", [Block(BlockKind.PARAGRAPH, p) for p in paras])


ANGRY = '"I\'m not a serpent!" said Alice indignantly. "Let me alone!"'
RIDDLES = '"Come, we shall have some fun now!" thought Alice. "I\'m glad they\'ve begun asking riddles."'
SIGHED = 'Alice sighed wearily. "I think you might do something better with the time," she said.'
BUTTER = '"It was the BEST butter," the March Hare meekly replied.'
SHOUTED = '"Off with her head!" the Queen shouted angrily.'


def test_rules_suggest_a_tag_where_the_text_says_how_a_line_is_spoken():
    from folivox import tag_suggest as ts

    found = ts.by_rules([_chapter(ANGRY, RIDDLES, SIGHED, BUTTER, SHOUTED)], "en")
    assert [(s.block, s.tag) for s in found] == [(0, "angry"), (2, "sigh"), (3, "emphasis"), (4, "shouting")]
    angry, sigh, best, off = found
    assert ANGRY[angry.at:].startswith("I'm not a serpent")  # in front of the line the attribution is about
    assert SIGHED[sigh.at:].startswith("I think")  # the attribution comes first: the next line is the sighed one
    assert BUTTER[best.at:].startswith("BEST")
    assert SHOUTED[off.at:].startswith("Off with her head")
    assert all(s.by == "rules" and s.why for s in found)


def test_rules_leave_other_languages_alone():
    from folivox import tag_suggest as ts

    assert ts.by_rules([_chapter("— Ты куда? — шёпотом спросила соседка.")], "ru") == []


def test_suggestions_are_kept_apart_from_the_marks_and_never_reach_the_audio():
    from folivox import markup as mk
    from folivox import tag_suggest as ts
    from folivox.text.chunk import ChunkOptions, MarkupContext, plan_chapter

    ch = _chapter(ANGRY)
    m = mk.Markup()
    assert ts.add(m, ts.by_rules([ch], "en")) == 1
    assert m.chapters[0].marks == [] and len(m.chapters[0].suggestions) == 1
    back = mk.Markup.from_dict(m.to_dict())
    assert back.chapters[0].suggestions == m.chapters[0].suggestions
    chunks = plan_chapter(ch, ChunkOptions(lang="en", local_engine=False, speak_headings=False),
                          MarkupContext(back, 0, True, "fish-s2"))
    assert all("[" not in c.text for c in chunks)


def test_accepting_a_suggestion_makes_it_a_tag_and_dismissing_one_keeps_it_away():
    from folivox import markup as mk
    from folivox import tag_suggest as ts

    ch = _chapter(ANGRY, SHOUTED)
    m = mk.Markup()
    ts.add(m, ts.by_rules([ch], "en"))
    first, second = m.chapters[0].suggestions
    assert ts.accept(m, 0, first["b"], first["at"], first["tag"])
    assert m.chapters[0].marks == [mk.Mark(0, first["at"], "angry")]
    assert ts.dismiss(m, 0, second["b"], second["at"], second["tag"])
    assert m.chapters[0].suggestions == []
    assert ts.add(m, ts.by_rules([ch], "en")) == 0  # neither the accepted nor the dismissed one comes back
    assert not ts.accept(m, 0, 9, 0, "angry")  # nothing there to accept


class _ModelSays:
    """A language model that answers every window with the same tags."""

    def __init__(self, reply: str):
        self.reply, self.prompts = reply, []

    def complete(self, prompt, system=None, temperature=0.3):
        self.prompts.append(prompt)
        return self.reply

    complete_json = complete


def test_the_model_suggester_places_each_tag_before_the_word_it_names_and_checks_the_tag():
    import json

    from folivox import markup_llm as ml
    from folivox import tag_suggest as ts

    reply = json.dumps({"tags": {"0": {"tag": "whisper", "before": "Let"}, "1": {"tag": "made-up", "before": "Come"},
                                  "3": {"tag": "sad", "before": "nowhere"}}})
    llm = _ModelSays(reply)
    runner = ml.Runner(llm, "fake", ml.Cache(None))
    found = ts.with_model([_chapter(ANGRY, RIDDLES, "No speech here at all.", BUTTER)], "en", runner)
    assert [(s.block, s.tag, ANGRY[s.at:s.at + 3]) for s in found] == [(0, "whisper", "Let")]
    assert found[0].by == "model"
    assert "No speech here" not in llm.prompts[0]  # only paragraphs with speech are sent, as the markup does
