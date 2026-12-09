"""Word-level QA check (folivox.qa.words): swapped words and misread names in full-length fragments.

The fixtures are real recogniser output: faster-whisper large-v3-turbo at temperature 0 on takes of the perf-qa set
(tools/perf/qa, CosyVoice 3, Aesop tr. Townsend and Krylov, public domain). The CER check passed
every one of the swapped-word takes below at the standard level.
"""

from pathlib import Path

import numpy as np
import pytest

from folivox.qa import score, threshold_for
from folivox.qa import words as W

STANDARD, HIGH = 0.10, 0.07

# (reference, what Whisper heard, take seconds, language)
SWAPPED = {
    "swap-f01": ("A Wolf, meeting with a Lamb astray from the fold, resolved not to lay violent hands on him, but "
                 "to find some plea to justify to the Lamb the Wolf's right to eat him.",
                 "A wolf meeting with a goat astray from the foal resolved not to lay violent hands on him, but to "
                 "find some plea to justify to the lamb the wolf's right to eat him.", 13.96, "en"),
    "swap-f04": ("A Crow, half-dead with thirst, came upon a Pitcher which had once been full of water; but when the "
                 "Crow put its beak into the mouth of the Pitcher he found that only very little water was left in "
                 "it, and that he could not reach far enough down to get at it.",
                 "A crow, half dead with thirst, came upon a pitcher, which had once been full of milk, but when the "
                 "crow put its beak into the mouth of the pitcher, he found that only very little water was left in "
                 "it, and that he could not reach far enough down to get at it.", 18.35, "en"),
    "swap-f07": ("A shepherd boy, who watched a flock of sheep near a village, brought out the villagers three or four "
                 "times by crying out, \"Wolf! Wolf!\" and when his neighbours came to help him, laughed at them for "
                 "their pains.",
                 "A shepherd boy who watched a flock of sheep, Mera Castle, brought out the villagers three or four "
                 "times by crying out, Wolf, and when his neighbours came to help him, laughed at them for their "
                 "pains.", 16.94, "en"),
    "swap-f09": ("A Dog, crossing a bridge over a stream with a piece of flesh in his mouth, saw his own shadow in the "
                 "water and took it for that of another Dog, with a piece of meat double his own in size.",
                 "A dog crossing a river over a stream with a piece of flesh in his mouth saw his own shadow in the "
                 "water and took it for that of another dog with a piece of meat double his own in size.", 15.71,
                 "en"),
    "swap-r01": ("Уж сколько раз твердили миру, что лесть гнусна, вредна; но только всё не впрок, и в сердце льстец "
                 "всегда отыщет уголок.",
                 "Уж сколько раз твердили миру, что ложь гнусна, вредна, но только все не впрок, и все целостец "
                 "всегда отыщет уголок.", 15.3, "ru"),
}
NORTH_WIND = ("The North Wind and the Sun disputed as to which was the most powerful, and agreed that he should be "
              "declared the victor who could first strip a wayfaring man of his clothes. The North Wind first tried "
              "his power and blew with all his might.")
MISREAD = {
    "name-f08": ("In a field one summer's day a Grasshopper was hopping about, chirping and singing to its heart's "
                 "content. An Ant passed by, bearing along with great toil an ear of corn he was taking to the nest.",
                 "In a field one summer's day, a grass bobber was hopping about, chirping and singing to its heart's "
                 "content. An ant passed by, bearing along with great toil an ear of corn he was taking to the nest.",
                 13.13, "en"),
    "name-f06": (NORTH_WIND, "The Norse wind and the sun disputed as to which was the most powerful, and agreed that "
                 "he should be declared the victor who could first strip a wayfaring man of his clothes. The north "
                 "wind first tried his power, and blew with all his might.", 18.05, "en"),
}
GOOD = {
    "f06-s23": (NORTH_WIND, "The Northwind and the Sun disputed as to which was the most powerful, and agreed that he "
                "should be declared the victor who could first strip a wayfaring man of his clothes. The Northwind "
                "first tried his power, and blew with all his might.", 17.0, "en"),
    "cv-f16-p1-f01": (SWAPPED["swap-f01"][0], "A wolf meeting with a lamb astray from the foal resolved not to lay "
                      "violent hands on him, but to find some plea to justify to the lamb the wolf's right to eat "
                      "him.", 14.96, "en"),
    "f02-s11": ("The Hare one day ridiculed the short feet and slow pace of the Tortoise, who replied, laughing: "
                "\"Though you be swift as the wind, I will beat you in a race.\" The Hare, believing her assertion to "
                "be simply impossible, assented to the proposal.",
                "The hare one day ridiculed the short feet and slow pace of the tortoise, who replied laughing, Though "
                "you be swift as the wind, I will beat you in a race. The hare, believing her assertion to be simply "
                "impossible, assented to the proposal.", 14.52, "en"),
}


def _lexicon(word, say):
    """A pronunciation list with one entry, as the file line ``word = say`` gives it."""
    from folivox.text.pronounce import Lexicon

    return Lexicon([Lexicon._entry(word, say, 0)])


def _fails(ref, hyp, dur, lang, level, base):
    must = W.must_hear(ref, lang) if level == "high" else ()
    return score(ref, hyp, dur, lang, level, must) > threshold_for(ref, base, lang)


@pytest.mark.parametrize("tid", sorted(SWAPPED))
def test_a_swapped_word_in_a_full_fragment_fails_at_standard_though_its_cer_passes(tid):
    ref, hyp, dur, lang = SWAPPED[tid]
    assert score(ref, hyp, dur, lang) <= threshold_for(ref, STANDARD, lang)  # the gap: CER alone lets it through
    assert _fails(ref, hyp, dur, lang, "standard", STANDARD)
    assert _fails(ref, hyp, dur, lang, "high", HIGH)
    assert not _fails(ref, hyp, dur, lang, "low", 0.14) or score(ref, hyp, dur, lang) > 0.14  # low: CER only


@pytest.mark.parametrize("tid", sorted(MISREAD))
def test_a_misread_name_heard_as_a_near_miss_fails_at_high_only(tid):
    """"Grasspopper" heard as "grass bobber", "Norse Wind" for "North Wind": close enough for the lenient standard
    check, not for a must-hear word (capitalised in mid-sentence) at high."""
    ref, hyp, dur, lang = MISREAD[tid]
    assert not _fails(ref, hyp, dur, lang, "standard", STANDARD)
    assert _fails(ref, hyp, dur, lang, "high", HIGH)


@pytest.mark.parametrize("tid", sorted(GOOD))
def test_good_takes_with_asr_spelling_variants_pass_at_every_level(tid):
    """"Northwind" for "North Wind" (joined), "foal" for "fold" (a near homophone), dropped punctuation."""
    ref, hyp, dur, lang = GOOD[tid]
    for level, base in (("low", 0.14), ("standard", STANDARD), ("high", HIGH)):
        assert not _fails(ref, hyp, dur, lang, level, base), level


def test_the_report_names_the_word_and_what_was_heard():
    ref, hyp, _, lang = SWAPPED["swap-f09"]
    rep = W.check(ref, hyp, lang)
    assert rep.checked and rep.errors == [("bridge", "river")]
    ref, hyp, _, lang = MISREAD["name-f06"]
    rep = W.check(ref, hyp, lang, W.must_hear(ref, lang))
    assert rep.errors == [] and rep.missed == [("north", "norse")]


def test_a_take_that_says_another_word_is_caught_even_when_labelled_good():
    """cv-f16-p1-f10 was rendered as a good take, but Whisper and Parakeet both hear "the cat" where the text says
    "At least": a real misreading the CER check (0.03) passed."""
    ref = ("The Mice once called a meeting to decide on a plan to free themselves of their enemy, the Cat. At least "
           "they wished to find some way of knowing when she was coming, so they might have time to run away.")
    hyp = ("The mice once called a meeting to decide on a plan to free themselves of their enemy, the cat. The cat, "
           "they wished to find some way of knowing when she was coming, so they might have time to run away.")
    assert score(ref, hyp, 16.03, "en") <= STANDARD
    assert W.check(ref, hyp, "en").errors == [("at least", "the cat")]


# Real transcripts of the word set (tools/perf/qa/qa_word_evalset.json, Fish S2 and CosyVoice 3, LibriVox voices):
# names given to the engine as a wrong respelling ("Lucky-fer"), Words to check entries, a native Russian voice.
WORDSET = {
    "mname-n02-A": ("In the poem, Lucifer stands alone upon the burning lake and looks across the dark water toward "
                    "the gates, remembering the morning when he was the brightest of the angels.",
                    "In the poem, Luckyfur stands alone upon the burning lake, and looks across the dark water toward "
                    "the gates, remembering the morning when he was the brightest of the angels.", 9.82, "en"),
    "mname-n10-B": ("Clytemnestra waited at the door of the palace with a smile on her face, while the watchman on the "
                    "roof sang of the beacon fires that announced the fall of Troy.",
                    "Clintumnester waited at the door of the palace with a smile on her face, while the watchman on "
                    "the roof sang of the beacon fires that announced the fall of Troy.", 10.5, "en"),
    "n10-B": ("Clytemnestra waited at the door of the palace with a smile on her face, while the watchman on the roof "
              "sang of the beacon fires that announced the fall of Troy.",
              "Clitamnestra waited at the door of the palace with a smile on her face, while the watchman on the roof "
              "sang of the beacon fires that announced the fall of Troy.", 9.73, "en"),
    "swap-r02-RU2": ("Вороне где-то бог послал кусочек сыру; на ель Ворона взгромоздясь, позавтракать было совсем уж "
                     "собралась, да позадумалась, а сыр во рту держала.",
                     "Вороне где-то бог послал кусочек мяса, на ель ворона, взгромоздясь, позавтракать было совсем уж "
                     "собралась да позадумалась, а сыр во рту держала.", 10.21, "ru"),
    "r02-RU2": ("Вороне где-то бог послал кусочек сыру; на ель Ворона взгромоздясь, позавтракать было совсем уж "
                "собралась, да позадумалась, а сыр во рту держала.",
                "Вороне где-то бог послал кусочек сыру, на ель ворона взгромоздясь, позавтракать было совсем уж "
                "собралась, да позадумалась, а сыр во рту держала.", 11.08, "ru"),
}
BOOK_NAMES = ["Lucifer", "Clytemnestra", "Troy"]


@pytest.mark.parametrize("tid,standard,high", [
    ("mname-n02-A", False, True), ("mname-n10-B", False, True), ("n10-B", False, False),
    ("swap-r02-RU2", True, True), ("r02-RU2", False, False)])
def test_word_set_takes(tid, standard, high):
    """A misread name fails at high (Clytemnestra opens its sentence: it is a must-hear word as one of the book's
    names); Whisper's own spelling of a well-read name (Clitamnestra) and a native Russian take pass."""
    ref, hyp, dur, lang = WORDSET[tid]
    must = W.must_hear(ref, lang, names=BOOK_NAMES)
    assert (score(ref, hyp, dur, lang, "standard") > threshold_for(ref, STANDARD, lang)) is standard
    assert (score(ref, hyp, dur, lang, "high", must) > threshold_for(ref, HIGH, lang)) is high


def test_a_respelled_name_read_as_written_passes_and_read_otherwise_fails_at_high():
    """Words to check: "Zarathustra = Zara-thoos-tra". Whisper writes "Zaratustra" for a take that follows the
    respelling (the spelling's sound), "Zarrytrustone" for one given the wrong respelling "Zarry-thrust-ah"."""

    lex = _lexicon("Zarathustra", "Zara-thoos-tra")
    ref = ("When the old priest spoke of Zara-thoos-tra, the lamps along the wall seemed to burn lower, and the "
           "children in the back row drew closer to their mothers on the narrow benches.")
    must = W.must_hear(ref, "en", lex)
    good = ("When the old priest spoke of Zaratustra, the lamps along a wall seemed to burn lower, and the children in "
            "the back row drew closer to their mothers on the narrow benches.")
    bad = good.replace("Zaratustra", "Zarrytrustone").replace("a wall", "the walls")
    assert score(ref, good, 9.15, "en", "high", must) <= HIGH
    assert score(ref, bad, 10.42, "en", "high", must) > HIGH
    assert score(ref, bad, 10.42, "en", "standard") <= STANDARD  # close enough for the lenient check


# ------------------------------------------------------------------------------------------------ alignment

def test_alignment_lines_up_a_misheard_word_with_the_word_it_stands_for():
    ref = "the wolf saw the lamb by the river".split()
    hyp = "the wolf saw a lam by the river bank".split()
    runs = W.align(ref, hyp)
    diffs = [(ref[i1:i2], hyp[j1:j2]) for op, i1, i2, j1, j2 in runs if op == "diff"]
    assert diffs == [(["the", "lamb"], ["a", "lam"]), ([], ["bank"])]


def test_alignment_of_a_dropped_and_an_added_word():
    runs = W.align("a b c d".split(), "a c d e".split())
    assert [(op, i1, i2, j1, j2) for op, i1, i2, j1, j2 in runs] == [
        ("equal", 0, 1, 0, 1), ("diff", 1, 2, 1, 1), ("equal", 2, 4, 1, 3), ("diff", 4, 4, 3, 4)]


def test_function_words_alone_never_fail_a_take():
    ref = "The shepherd climbed up to the top of the hill with his old dog and sat down on a stone"
    hyp = "The shepherd climbed to top of a hill with the old dog and sat on the stone"
    assert W.check(ref, hyp, "en").errors == []


def test_a_dropped_content_word_is_an_error():
    ref = "The shepherd climbed up to the top of the hill with his old dog and sat down on a stone"
    hyp = "The shepherd climbed up to the top of the hill with his dog and sat down on a stone"
    assert W.check(ref, hyp, "en").errors == [("old", "")]


@pytest.mark.parametrize("a,b,alike", [
    ("fold", "foal", True), ("hare", "hair", True), ("north wind", "northwind", True), ("colour", "color", True),
    ("lamb", "goat", False), ("water", "milk", False), ("bridge", "river", False), ("first", "last", False),
    ("scholar", "soldier", False), ("лесть", "ложь", False), ("сыр", "сыр", True)])
def test_sounds_alike(a, b, alike):
    assert W.sounds_alike(a.replace(" ", ""), b.replace(" ", "")) is alike


def test_a_must_hear_word_must_sound_like_its_spelling_or_respelling():
    assert W.heard_as("Zarathustra", "Zarathustra")
    assert W.heard_as("Clytemnestra", "Clytaemnestra")  # one letter in a long name
    assert W.heard_as("Ganymede", "Ganimede")  # y and i
    assert not W.heard_as("North", "Norse")
    assert not W.heard_as("Lucifer", "Luckyfer")


# ------------------------------------------------------------------------------------------------ must-hear words

def test_must_hear_words_are_names_in_mid_sentence_not_the_first_word_or_a_common_word():
    text = ("Prometheus watched the shepherds gather near Golgotha, and the Fire was bright. The fire burned "
            "on while Persephone slept.")
    got = {m.tokens for m in W.must_hear(text, "en")}
    assert got == {("golgotha",), ("persephone",)}  # Prometheus starts a sentence, fire is also lower case


def test_the_books_names_are_must_hear_words_even_at_the_start_of_a_sentence():
    text = "Prometheus watched the shepherds gather around the first fire he had given them."
    assert ("prometheus",) in {m.tokens for m in W.must_hear(text, "en", names=["Prometheus"])}


def test_a_words_to_check_entry_is_heard_as_its_spelling_or_its_respelling():

    lex = _lexicon("Zarathustra", "Zara-thoos-tra")
    text = lex.apply("When the old priest spoke of Zarathustra, the lamps along the wall seemed to burn lower and "
                     "lower.", quality_control=True)
    assert "Zara-thoos-tra" in text  # what QA compares with (pipeline.finalize)
    must = W.must_hear(text, "en", lex)
    assert [m.forms for m in must] == [("Zara-thoos-tra", "Zarathustra")]
    for heard, ok in (("Zarathustra", True), ("Zara thoos tra", True), ("Zarathoostra", True),
                      ("Zara boos bah", False)):
        hyp = text.replace("Zara-thoos-tra", heard)
        assert (W.check(text, hyp, "en", must).count("high") == 0) is ok, heard


def test_short_fragments_and_languages_without_spaces_keep_the_cer_check_alone():
    assert not W.check("The Fox and the Grapes.", "the fox and the pears", "en").checked
    assert not W.check("狐狸看见一串成熟的葡萄挂在高高的葡萄藤上，它想吃却够不着，于是说葡萄是酸的。",
                       "狐狸看见一串成熟的苹果挂在高高的葡萄藤上，它想吃却够不着，于是说葡萄是酸的。", "zh").checked


# ------------------------------------------------------------------------------------------------ retakes

class _Synth:
    sample_rate = 1000


class _SaysWrongFirst:
    """Stub engine: the first take reads one word wrong, the next ones read the text."""

    class engine:
        local = True
        sample_rate = 1000

    def __init__(self, wrong: tuple[str, str]):
        self.wrong, self.calls, self.last = wrong, 0, ""

    def synthesize(self, key, text, seed, speed=1.0):
        self.calls += 1
        self.last = text.replace(*self.wrong) if self.calls == 1 else text
        s = _Synth()
        s.audio = (0.5 * np.sin(np.arange(int(len(text) * 65)) / 3)).astype(np.float32)
        return s


class _Echo:
    def __init__(self, synth):
        self.synth = synth

    def transcribe(self, audio, sr):
        return self.synth.last


@pytest.mark.parametrize("level,takes", [("low", 1), ("standard", 2), ("high", 2)])
def test_a_swapped_word_is_retaken_from_the_standard_level(level, takes):
    from folivox.pipeline import QA_LEVELS, RenderOptions, _best_take

    ref, _, _, _ = SWAPPED["swap-f09"]
    synth = _SaysWrongFirst(("bridge", "river"))
    opts = RenderOptions(output=Path("x.m4b"), voice_wav=Path("v.wav"), max_takes=3, qa_level=level,
                         qa_threshold=QA_LEVELS[level], lang="en")
    sc, _, hyp, attempts = _best_take(synth, _Echo(synth), opts, "k", ref, ref)
    assert len(attempts) == takes
    assert ("bridge" in hyp) is (takes == 2)


def test_a_misread_name_is_retaken_at_high_only():
    from folivox.pipeline import QA_LEVELS, RenderOptions, _best_take

    ref = ("The pilgrims climbed the stony road to Golgotha in silence, carrying their lanterns low against the "
           "wind, and none of them spoke again until they reached the top of the hill.")
    for level, takes in (("standard", 1), ("high", 2)):
        synth = _SaysWrongFirst(("Golgotha", "Golgoda"))
        opts = RenderOptions(output=Path("x.m4b"), voice_wav=Path("v.wav"), max_takes=3, qa_level=level,
                             qa_threshold=QA_LEVELS[level], lang="en")
        assert len(_best_take(synth, _Echo(synth), opts, "k", ref, ref)[3]) == takes, level


# ---------------------------------------------------------------- listed words, and short fragments
# Word-set takes (written for this check, Fish S2 and CosyVoice 3, stock LibriVox voices), live Whisper transcripts.
TIRESIAS = ("The blind prophet Tie-ree-see-us raised his staff and told the king, in a voice that carried to every "
            "corner of the hall, that the man he was seeking stood before him.")
MEPHISTO = ("In the old play, Meffi-stoffe-leez bows politely to the scholar and offers him youth, wealth and "
            "knowledge, asking only for a small signature written at the bottom of a page.")


def _listed(word, say, text):

    return W.listed(text, "en", _lexicon(word, say))


@pytest.mark.parametrize("ref,hyp,dur,word,say", [
    # n07-B, read right: Whisper writes the name, the check text holds the respelling
    (MEPHISTO, "In the old play, Mephistopheles bows politely to the scholar and offers him youth, wealth and "
               "knowledge, asking only for a small signature written at the bottom of a page.", 12.36,
     "Mephistopheles", "Meffi-stoffe-leez"),
    # n06-B, read right
    (TIRESIAS, "The blind prophet Tiresias raised his staff and told the king, in a voice that carried to every "
               "corner of the hall, that the man he was seeking stood before him.", 10.2, "Tiresias",
     "Tie-ree-see-us"),
])
def test_a_listed_word_written_as_its_spelling_costs_nothing(ref, hyp, dur, word, say):
    """A listed word passes the text check whether Whisper writes its spelling or its respelling."""
    must = _listed(word, say, ref)
    for level in ("low", "standard", "high"):
        assert score(ref, hyp, dur, "en", level, must) == score(ref.replace(say, word), hyp, dur, "en", level)
    assert score(ref, hyp, dur, "en", "standard", must) == 0


def test_a_listed_word_written_otherwise_is_judged_as_before():
    """mname-n07-B: the engine read a wrong respelling; Whisper wrote neither form, so nothing is forgiven."""
    hyp = ("In the old play, Mephisto feels Bose politely to the scholar, and offers him youth, wealth and knowledge, "
           "asking only for a small signature written at the bottom of a page.")
    must = _listed("Mephistopheles", "Meffi-stoffe-leez", MEPHISTO)
    assert score(MEPHISTO, hyp, 11.59, "en", "standard", must) == score(MEPHISTO, hyp, 11.59, "en", "standard")
    assert score(MEPHISTO, hyp, 11.59, "en", "standard", must) > threshold_for(MEPHISTO, STANDARD, "en")


def test_a_swapped_word_still_fails_beside_a_listed_word_written_as_its_spelling():
    """swap-n06-A: the name is forgiven, the swapped word is not."""
    hyp = ("The blind prophet Tiresias raised his sword and told the king, in a voice that carried to every corner "
           "of the hall, that the man he was seeking stood before him.")
    must = _listed("Tiresias", "Tie-ree-see-us", TIRESIAS)
    assert score(TIRESIAS, hyp, 9.01, "en", "standard", must) > threshold_for(TIRESIAS, STANDARD, "en")


def test_a_short_fragment_has_no_rate_penalty_but_keeps_the_text_check():
    """t01-s11: a good title read slowly (22 letters in 4.23 s) failed on its rate alone."""
    title = "The Wolf and the Lamb."
    for level in ("low", "standard", "high"):
        assert score(title, "the wolf and the lamb", 4.23, "en", level) == 0
        assert score(title, "the wolf and the lamp", 4.23, "en", level) > 0  # the text still counts
    assert score(title, "the wolf", 4.23, "en", "standard") > threshold_for(title, STANDARD, "en")
    long = SWAPPED["swap-f09"][0]
    assert score(long, long, 60.0, "en", "standard") > threshold_for(long, STANDARD, "en")  # 40+ letters: judged



# ---------------------------------------------------------------- respelled names
# The names line of a test render on VoxCPM2 and CosyVoice 3, a
# made-up sentence with two public-domain names, each listed with a respelling (Cuchulain's is the one the VoxCPM2 takes
# were read from). Every reader kept it under "Needs review" (0.14 and 0.15 at the standard level) for Whisper's
# spelling of the sounds.
NAMES = "That evening Ah-rih-muhn came in, and Koo-huh-lin followed him."  # the check text holds the respellings
NAMES_LEXICON = "Ahriman = Ah-rih-muhn\nCuchulain = Koo-huh-lin\n"
NAMES_HEARD = [  # (what Whisper heard, take seconds): the kept takes of those renders
    ("that evening arimun came in and kuhalin followed him", 4.74),  # CosyVoice 3
    ("That evening Arich Muhin came in, and Kuhalin followed him.", 4.32),  # VoxCPM2, en-peter-yearsley
    ("That evening Arir Mun came in, and Kuhalin followed him.", 3.58),  # VoxCPM2, en-anna-simon
]


def _names_lexicon(tmp_path):
    from folivox.text.pronounce import Lexicon

    p = tmp_path / "book.pronounce.txt"
    p.write_text(NAMES_LEXICON, encoding="utf-8")
    return Lexicon.load([p])


def test_a_listed_name_carries_its_respelling(tmp_path):
    must = {m.tokens: m for m in W.listed(NAMES, "en", _names_lexicon(tmp_path))}
    assert must[("koo", "huh", "lin")].respellings == ("Koo-huh-lin",)
    assert must[("ah", "rih", "muhn")].respellings == ("Ah-rih-muhn",)


@pytest.mark.parametrize("hyp,dur", NAMES_HEARD)
def test_a_listed_name_heard_as_its_respelling_passes(tmp_path, hyp, dur):
    """Whisper writes a respelled name its own way ("arimun", "kuhalin"): a listed word heard as its spelling or its
    respelling passes the text check."""
    lex = _names_lexicon(tmp_path)
    assert score(NAMES, hyp, dur, "en", "standard", W.listed(NAMES, "en", lex)) <= threshold_for(NAMES, STANDARD, "en")


def test_a_listed_name_heard_as_its_respelling_is_heard_at_high(tmp_path):
    """The high level's must-hear check takes the respelling too; "Arir Mun" (an r more) is still held to it."""
    lex = _names_lexicon(tmp_path)
    hyp, dur = NAMES_HEARD[0]
    assert score(NAMES, hyp, dur, "en", "high", W.must_hear(NAMES, "en", lex)) <= threshold_for(NAMES, HIGH, "en")
    hyp, dur = NAMES_HEARD[2]
    assert score(NAMES, hyp, dur, "en", "high", W.must_hear(NAMES, "en", lex)) > threshold_for(NAMES, HIGH, "en")


def test_a_respelled_name_heard_as_its_respelling_costs_nothing(tmp_path):
    hyp, dur = NAMES_HEARD[0]
    must = W.listed(NAMES, "en", _names_lexicon(tmp_path))
    assert score(NAMES, hyp, dur, "en", "standard", must) == 0


def test_a_listed_name_heard_as_another_word_still_fails(tmp_path):
    """Every other word is checked as today: a name heard as neither form, and a swapped word beside the names."""
    lex = _names_lexicon(tmp_path)
    must = W.listed(NAMES, "en", lex)
    wrong = "that evening arimun came in and kevin followed him"
    swapped = "that evening arimun came in and kuhalin chased him"
    for hyp in (wrong, swapped):
        assert score(NAMES, hyp, 4.74, "en", "standard", must) > threshold_for(NAMES, STANDARD, "en")


def test_best_take_keeps_a_first_take_whose_names_were_heard_as_respelled(tmp_path):
    """The names line is kept on its first take instead of three takes and "Needs review"."""
    from folivox.pipeline import RenderOptions, _best_take

    lex = tmp_path / "book.pronounce.txt"
    lex.write_text(NAMES_LEXICON, encoding="utf-8")
    heard = NAMES_HEARD[0][0]

    class Engine:
        class engine:
            local = True
            sample_rate = 1000

        def synthesize(self, key, text, seed, speed=1.0):
            s = _Synth()
            s.audio = (0.5 * np.sin(np.arange(4740) / 3)).astype(np.float32)
            s.sample_rate = 1000
            return s

    class Whisper:
        def transcribe(self, audio, sr):
            return heard

    opts = RenderOptions(output=Path("x.m4b"), voice_wav=Path("v.wav"), max_takes=3, lang="en", pronounce=(lex,))
    sc, _, _, attempts = _best_take(Engine(), Whisper(), opts, "k", NAMES, NAMES)
    assert len(attempts) == 1 and sc <= STANDARD


def test_a_schwa_is_one_vowel_so_a_shorter_word_is_not_the_respelling():
    """"uh" matched no vowel at all, so "uh-thee-nuh" heard as "thin" passed at every level."""

    ref = "Then uh-thee-nuh came into the great hall of the palace that night."
    must = W.listed(ref, "en", _lexicon("Athena", "uh-THEE-nuh"))
    for hyp in ("then thin came into the great hall of the palace that night",
                "then a thin one came into the great hall of the palace that night"):
        assert score(ref, hyp, 4.0, "en", "standard", must) > threshold_for(ref, STANDARD, "en"), hyp
    assert not W.said_as("Koo-huh-lin", "Kulin")  # a syllable dropped
    assert W.said_as("Koo-huh-lin", "Kuhalin") and W.said_as("Ah-rih-muhn", "arimun")
    # the respelling is read by its syllables: "Bah-hoo" is ah then oo, never a digraph across the hyphen
    assert W.said_as("Bah-hoo", "bahu")
