"""Text fixes for PDFs printed from Google Docs (zero-width runs, page breaks, the print title)."""
from __future__ import annotations

import textwrap

import pymupdf
import pytest

from folivox.book import clean_text, clean_title
from folivox.readers import read_book

Z = "\u200b"
_CMAP = b"""/CIDInit /ProcSet findresource begin 12 dict begin begincmap
/CMapName /Adobe-Identity-UCS def /CMapType 2 def
1 begincodespacerange <00> <FF> endcodespacerange
1 beginbfchar <A4> <200B> endbfchar
endcmap CMapName currentdict /CMap defineresource pop end end"""
_PLACEHOLDER = "\u00a4"  # drawn nowhere, extracted as U+200B through the font's ToUnicode map


def _zw(s: str) -> str:
    return s.replace(Z, _PLACEHOLDER)


def make_pdf(path, pages, title="Doc - Google Docs"):
    """pages: a list of pages, each a list of paragraphs (text, font size); a paragraph is a list of lines.
    ZWSP in the text really reach the text layer, as Chrome's Skia/PDF writes them."""
    doc = pymupdf.open()
    for paras in pages:
        page = doc.new_page(width=420, height=595)
        xref = page.insert_font(fontname="helv")
        cm = doc.get_new_xref()
        doc.update_object(cm, "<<>>")
        doc.update_stream(cm, _CMAP)
        doc.xref_set_key(xref, "ToUnicode", f"{cm} 0 R")
        y = 70.0
        for lines, size, *stray in paras:
            for ln in lines:
                page.insert_text((40, y), _zw(ln), fontname="helv", fontsize=size)
                if stray:  # a lone zero-width span set in another size, as styled runs leave behind
                    page.insert_text((300, y), _PLACEHOLDER, fontname="helv", fontsize=stray[0])
                y += size * 1.3
            y += size * 1.2
    doc.set_metadata({"title": title})
    doc.save(str(path))
    return path


def chunks(book):
    return [b.text for ch in book.chapters() for b in ch.blocks]


# --- zero-width runs -------------------------------------------------------------------------
@pytest.mark.parametrize("raw,want", [
    (f"no{Z}{Z}kind words{Z}{Z}for{Z}{Z}travellers", "no kind words for travellers"),
    (f"To-{Z}day and Mid-{Z}summer", "To-day and Mid-summer"),
    (f"{Z}a line that starts and ends{Z}", "a line that starts and ends"),
    (f"one{Z}{Z}{Z}two", "one two"),
    (f"word{Z}{Z}, next", "word, next"),
    (f"to-{Z}{Z}day", "to-day"),
    (f"a{Z}b", "ab"),
])
def test_clean_text_zero_width(raw, want):
    assert clean_text(raw) == want


def test_double_zwsp_between_cyrillic_words():
    assert clean_text(f"нет{Z}{Z}моральных") == "нет моральных"


# --- title suffix ----------------------------------------------------------------------------
@pytest.mark.parametrize("raw", [
    "Fables of Aesop, Part 1 - Google Docs",
    "Fables of Aesop, Part 1 – Google Docs",
    "Fables of Aesop, Part 1 — Google Docs",
    "Fables of Aesop, Part 1 - Google Docs  ",
])
def test_clean_title_strips_docs(raw):
    assert clean_title(raw) == "Fables of Aesop, Part 1"


@pytest.mark.parametrize("kind", ["Sheets", "Slides"])
def test_clean_title_strips_sheets_slides(kind):
    assert clean_title(f"Budget - Google {kind}") == "Budget"


@pytest.mark.parametrize("raw", ["Notes on Google Docs", "Google Docs - a primer", "Google Docs",
                                 "Docs - Google Docs extra"])
def test_clean_title_leaves_others(raw):
    assert clean_title(raw) == raw


def test_title_from_pdf_metadata_and_filename(tmp_path):
    p = make_pdf(tmp_path / "x.pdf", [[(["Hello there."], 11)]], title="Lecture 1 - Google Docs")
    assert read_book(p).title == "Lecture 1"
    q = make_pdf(tmp_path / "Lecture 2 - Google Docs.pdf", [[(["Hello there."], 11)]], title="")
    assert read_book(q).title == "Lecture 2"


# --- page breaks and run boundaries, end to end ----------------------------------------------
def test_google_docs_like_pdf_end_to_end(tmp_path):
    big = 20
    pages = [
        [([f"{Z}Lecture one{Z}"], big),
         ([f"{Z}There were no{Z}{Z}kind words{Z}{Z}for travellers,{Z}", f"{Z}only what is regarded as{Z}"], 11)],
        [([f"{Z}useful. This is To-{Z}day and Mid-{Z}summer thought.{Z}"], 11),
         ([f"{Z}A paragraph that ends here.{Z}"], 11)],
        [([f"{Z}starts after a full stop.{Z}"], 11),
         ([f"{Z}Closing words, and then a heading{Z}"], 11),
         ([f"{Z}Next heading{Z}"], big)],
        [([f"{Z}lowercase after a heading.{Z}"], 11)],
    ]
    book = read_book(make_pdf(tmp_path / "gd.pdf", pages))
    assert book.title == "Doc"
    text = chunks(book)
    assert ("There were no kind words for travellers, only what is regarded as useful. "
            "This is To-day and Mid-summer thought.") in text
    assert "A paragraph that ends here." in text
    assert "starts after a full stop." in text  # no join after a full stop
    assert "lowercase after a heading." in text
    assert not any("nokind" in t or "\u200b" in t for t in text)


def test_page_break_joins_mid_sentence(tmp_path):
    pages = [[(["The sentence runs on and on, only what is regarded as"], 11)], [(["useful. Then it ends."], 11)]]
    assert chunks(read_book(make_pdf(tmp_path / "a.pdf", pages))) == [
        "The sentence runs on and on, only what is regarded as useful. Then it ends."]


def test_zero_width_span_in_another_size_does_not_block_the_join(tmp_path):
    pages = [[(["The sentence runs on, only what is regarded as"], 11, 20)], [(["useful. Then it ends."], 11)]]
    assert chunks(read_book(make_pdf(tmp_path / "z.pdf", pages))) == [
        "The sentence runs on, only what is regarded as useful. Then it ends."]


@pytest.mark.parametrize("tail,joins", [
    ("only what is regarded as (see below)", True),
    ("it was said; and", True),
    ("and then he said: \"go.\"", False),
    ("he left (quietly.)", False),
    ("really?\u00bb", False),
    ("a list;", True),
])
def test_page_break_sentence_end_rule(tmp_path, tail, joins):
    pages = [[([tail], 11)], [(["next words follow."], 11)]]
    out = chunks(read_book(make_pdf(tmp_path / "e.pdf", pages)))
    assert (len(out) == 1) is joins


def test_paragraph_running_over_three_pages_joins_each_break(tmp_path):
    pages = [[(["First part of a long paragraph that runs on and"], 11)],
             [(["on over the second page of the book and then"], 11)],
             [(["on again until it ends on the third."], 11)]]
    assert chunks(read_book(make_pdf(tmp_path / "t.pdf", pages))) == [
        "First part of a long paragraph that runs on and on over the second page of the book and then "
        "on again until it ends on the third."]


@pytest.mark.parametrize("opener", ["\u00ab", "(", "\"", "[", "\u00ab\""])
def test_page_break_joins_before_a_lowercase_word_after_an_opening_quote(tmp_path, opener):
    pages = [[(["only what is regarded as"], 11)], [([opener + "useful. This is it."], 11)]]
    assert chunks(read_book(make_pdf(tmp_path / "o.pdf", pages))) == [
        "only what is regarded as " + opener + "useful. This is it."]


def test_page_break_opening_quote_then_capital_does_not_join(tmp_path):
    pages = [[(["he walked away and"], 11)], [(["\u00abSo it goes."], 11)]]
    assert len(chunks(read_book(make_pdf(tmp_path / "u.pdf", pages)))) == 2


def test_page_break_after_full_stop_does_not_join(tmp_path):
    pages = [[(["The sentence is over."], 11)], [(["and this one starts lowercase."], 11)]]
    assert chunks(read_book(make_pdf(tmp_path / "b.pdf", pages))) == [
        "The sentence is over.", "and this one starts lowercase."]


def test_page_break_uppercase_start_does_not_join(tmp_path):
    pages = [[(["A paragraph that just stops"], 11)], [(["New paragraph starts here."], 11)]]
    assert chunks(read_book(make_pdf(tmp_path / "c.pdf", pages))) == [
        "A paragraph that just stops", "New paragraph starts here."]


def test_page_break_after_heading_does_not_join(tmp_path):
    pages = [[(["Some body text here."], 11), (["A big heading"], 20)], [(["lowercase text after it."], 11)]]
    out = chunks(read_book(make_pdf(tmp_path / "d.pdf", pages)))
    assert "lowercase text after it." in out
    assert not any("heading lowercase" in t for t in out)


# --- paragraphs inside one block (Chrome puts a whole page in a single block) -------------------
FULL = "word " * 14  # about a full line at 11 pt on a 420 pt page


def make_page_pdf(path, pages, pitch=16.5):
    """pages: lists of (text, extra space above in points). One text line per entry, 11 pt, a fixed pitch."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page(width=420, height=595)
        y = 70.0
        for text, extra in lines:
            y += extra
            page.insert_text((40, y), text, fontname="helv", fontsize=11)
            y += pitch
    doc.set_metadata({"title": "T"})
    doc.save(str(path))
    return path


def _full(n, tag):
    return [(f"{tag}{i} " + FULL.strip(), 0) for i in range(n)]


def test_extra_vertical_space_splits_paragraphs(tmp_path):
    lines = (_full(4, "a") + [("b0 " + FULL.strip(), 7)] + _full(4, "b")[1:] + [("c0 " + FULL.strip(), 7)]
             + _full(3, "c")[1:])
    out = chunks(read_book(make_page_pdf(tmp_path / "g.pdf", [lines])))
    assert [t.split()[0] for t in out] == ["a0", "b0", "c0"]
    assert out[0].count("a") == 4  # all four lines stay in the first paragraph


def test_uniform_spacing_stays_one_paragraph(tmp_path):
    out = chunks(read_book(make_page_pdf(tmp_path / "u.pdf", [_full(12, "a")])))
    assert len(out) == 1


def test_short_sentence_final_line_ends_a_paragraph(tmp_path):
    lines = _full(4, "a") + [("The end of it.", 0)] + _full(4, "b")
    out = chunks(read_book(make_page_pdf(tmp_path / "s.pdf", [lines])))
    assert len(out) == 2 and out[0].endswith("The end of it.") and out[1].startswith("b0")


def test_short_line_without_sentence_end_does_not_split(tmp_path):
    lines = _full(4, "a") + [("a short line,", 0)] + _full(4, "b")
    assert len(chunks(read_book(make_page_pdf(tmp_path / "r.pdf", [lines])))) == 1


def test_paragraph_crossing_a_page_still_joins_after_the_split(tmp_path):
    p1 = _full(3, "a") + [("The end of it.", 0)] + [("b0 " + FULL.strip(), 0)] * 3 + [("and it goes on and", 0)]
    p2 = [("on to the next page.", 0), ("Fresh start here.", 0)] + _full(6, "c")
    out = chunks(read_book(make_page_pdf(tmp_path / "x.pdf", [p1, p2])))
    assert any(t.endswith("and it goes on and on to the next page.") for t in out)
    assert "Fresh start here." in " ".join(out)


# --- regressions the in-page split must not cause (other layouts) -----------------------------
PROSE = ("The house stood at the end of the lane, where the road gave out among the stones. Nobody had lived there "
         "for years. In the spring the swallows came back to the eaves, and the old man who kept the mill would walk "
         "up of an evening to watch them. He did not go in. He said the door was locked; it was not. He said the "
         "floors were rotten, and that may have been true. What he feared he never said, and we did not ask him. ")


def _page(doc, items, x=50, start=70.0):
    """items: (text, size, pitch) lines, or a number for extra space."""
    page = doc.new_page(width=420, height=595)
    y = start
    for it in items:
        if isinstance(it, (int, float)):
            y += it
            continue
        text, size, pitch = it
        page.insert_text((x, y), text, fontsize=size, fontname="tiro")
        y += pitch
    return page


def _save(doc, path, title="T"):
    doc.set_metadata({"title": title})
    doc.save(str(path))
    return path


def test_footnotes_on_the_page_do_not_split_the_body(tmp_path):
    body = textwrap.wrap(("The commentary on this verse has a long history, and the readings given by the older "
                          "schools differ in several places from those that the later editors preferred, though the "
                          "sense is in most cases the same. "), 62)
    notes = textwrap.wrap("1 See the edition of 1834, where the variant is discussed at length. 2 The manuscript has a "
                          "lacuna here; the reading is supplied from the Paris copy. 3 Cf. the note above. " * 3, 95)
    doc = pymupdf.open()
    page = _page(doc, [(ln, 11, 14.5) for ln in body])
    y = 595 - 50 - len(notes) * 9.5
    for ln in notes:
        page.insert_text((50, y), ln, fontsize=7.5, fontname="tiro")
        y += 9.5
    out = chunks(read_book(_save(doc, tmp_path / "f.pdf")))
    assert any(t.startswith("The commentary") and "in most cases the same." in t for t in out)
    assert len(out) <= 2


def test_two_columns_do_not_split_the_left_column(tmp_path):
    html = "".join(f"<p>Para{n} begins here. {PROSE}</p>" for n in range(1, 7))
    story = pymupdf.Story(html=html, user_css="p {text-align: justify; text-indent: 1em; margin: 0; "
                          "font-family: serif; font-size: 9pt; line-height: 1.2}")
    path = tmp_path / "c.pdf"
    wr = pymupdf.DocumentWriter(str(path))
    more = 1
    while more:
        dev = wr.begin_page(pymupdf.Rect(0, 0, 420, 595))
        for r in [(40, 50, 202, 545), (218, 50, 380, 545)]:
            more, _ = story.place(pymupdf.Rect(*r))
            story.draw(dev)
            if not more:
                break
        wr.end_page()
    wr.close()
    doc = pymupdf.open(str(path))
    out = chunks(read_book(_save(doc, tmp_path / "c2.pdf", "Cols")))
    assert len(out) <= 7  # six paragraphs, one may be cut by a column break; never one per short sentence-final line


def test_verse_stanzas_split_only_at_the_gaps(tmp_path):
    ballad = ["O where ha you been, Lord Randal, my son?", "And where ha you been, my handsome young man?",
              "I ha been at the greenwood; mother, mak my bed soon,",
              "For I am wearied wi huntin, and fain wad lie down."]
    hymn = ["Amazing grace! How sweet the sound", "That saved a wretch like me!", "I once was lost, but now am found;",
            "Was blind, but now I see."]
    items = []
    for st in (ballad, hymn, ballad, hymn):
        items += [(ln, 11, 14.3) for ln in st] + [10]
    doc = pymupdf.open()
    _page(doc, items)
    assert len(chunks(read_book(_save(doc, tmp_path / "v.pdf")))) == 4  # one per stanza, never per line


def test_continuous_verse_is_not_split_per_line(tmp_path):
    lines = ["Shall I compare thee to a summer day?", "Thou art more lovely and more temperate:",
             "Rough winds do shake the darling buds of May,", "And summer lease hath all too short a date;",
             "Sometime too hot the eye of heaven shines,", "And often is his gold complexion dimmed.",
             "And every fair from fair sometime declined.", "By chance or nature changing course untrimmed.",
             "But thy eternal summer shall not fade.", "Nor lose possession of that fair thou owest."]
    doc = pymupdf.open()
    _page(doc, [(ln, 11, 14.3) for ln in lines])
    assert len(chunks(read_book(_save(doc, tmp_path / "w.pdf")))) <= 2


def test_tall_inline_glyph_does_not_split_a_paragraph(tmp_path):
    lines = textwrap.wrap(PROSE * 3, 70)
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=595)
    y = 60.0
    for k, ln in enumerate(lines):
        page.insert_text((50, y), ln, fontsize=11, fontname="helv")
        if k == 4:
            page.insert_text((50 + pymupdf.get_text_length(ln, "helv", 11) + 3, y), "\u03a3", fontsize=17,
                             fontname="helv")
        y += 13.5
    assert len(chunks(read_book(_save(doc, tmp_path / "g.pdf")))) == 1


def test_page_ending_in_semicolon_still_joins_the_next_page(tmp_path):
    filler = textwrap.wrap("Every line here is part of one long paragraph of plain prose that goes on and on, " * 6, 70)
    doc = pymupdf.open()
    _page(doc, [(ln, 11, 14.3) for ln in filler[:-1]] + [("and it ends this page with the first point;", 11, 14.3)])
    _page(doc, [("the second point follows on the next page, and the sentence ends here.", 11, 14.3)])
    out = chunks(read_book(_save(doc, tmp_path / "s.pdf")))
    assert any("first point; the second point" in t for t in out)


def test_outline_chapters_keep_a_paragraph_that_crossed_a_page(tmp_path):
    filler = textwrap.wrap("Every line here is part of one long paragraph of plain prose that goes on and on, " * 6, 70)
    doc = pymupdf.open()
    _page(doc, [("Chapter One", 18, 30)] + [(ln, 11, 14.3) for ln in filler[:14]])
    _page(doc, [("and here the long paragraph of chapter one finally comes to its end.", 11, 30),
                ("Chapter Two", 18, 30)] + [(ln, 11, 14.3) for ln in filler[:10]] + [("Fin.", 11, 14.3)])
    doc.set_toc([[1, "1. Beginnings", 1], [1, "2. The Middle Part", 2]])
    book = read_book(_save(doc, tmp_path / "o.pdf"))
    first, second = book.chapters()[0], book.chapters()[1]
    assert any("chapter one finally comes to its end." in b.text for b in first.blocks)
    assert not any("chapter one finally" in b.text for b in second.blocks)


# --- zero-width and title extras -----------------------------------------------------------
@pytest.mark.parametrize("raw,want", [
    (f"Aesop,{Z}{Z}who", "Aesop, who"),
    (f"said:{Z}{Z}Fable", "said: Fable"),
    (f"the word{Z}{Z}\u201ckind\u201d", "the word \u201ckind\u201d"),
    (f"\u0e2a\u0e27\u0e31\u0e2a{Z}{Z}\u0e14\u0e35", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"),
    (f"\u65e5\u672c{Z}{Z}\u8a9e", "\u65e5\u672c\u8a9e"),
    (f"\u65e5\u672c,{Z}{Z}\u8a9e", "\u65e5\u672c,\u8a9e"),
    (f"to-{Z}{Z}day", "to-day"),
])
def test_clean_text_zero_width_after_punctuation_and_cjk(raw, want):
    assert clean_text(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("Заметки - Документы Google", "Заметки"),
    ("Бюджет \u2013 Таблицы Google", "Бюджет"),
    ("Доклад \u2014 Презентации Google", "Доклад"),
    ("Мои Документы Google", "Мои Документы Google"),
])
def test_clean_title_russian_chrome_suffix(raw, want):
    assert clean_title(raw) == want
