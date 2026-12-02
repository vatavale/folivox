from pathlib import Path

import pytest

from folivox.book import BlockKind, Book, Section, bare_number_title
from folivox.readers import UnsupportedFormat, detect_format, read_book
from folivox.readers.headings import heading_level, split_by_headings
from folivox.readers.txt import decode, paragraphs

FIX = Path(__file__).parent / "fixtures"
BOOKS = {
    "fb2": FIX / "book.fb2",
    "epub": FIX / "book.epub",
    "docx": FIX / "book.docx",
    "pdf": FIX / "book.pdf",
    "txt": FIX / "Иван Тестов - Тестовая книга.txt",
}


def all_text(book: Book) -> str:
    return "\n".join(b.text for ch in book.chapters() for b in ch.blocks)


@pytest.mark.parametrize("fmt", BOOKS)
def test_common_shape(fmt):
    book = read_book(BOOKS[fmt])
    assert book.source_format == fmt
    assert book.title == "Тестовая книга"
    assert book.authors == ["Иван Тестов"]
    text = all_text(book)
    assert "Утро выдалось холодным." in text
    assert "— Ты куда? — спросила соседка." in text
    assert "Он купил 3 кг яблок" in text
    assert "сноск" not in text.lower().replace("сноска здесь", "")  # note body skipped
    assert "[1]" not in text
    chapters = book.chapters()
    assert len(chapters) >= 2
    assert any("Утро" in c.title for c in chapters)
    assert book.chars > 200
    assert book.estimated_seconds > 10


@pytest.mark.parametrize("fmt", ["fb2", "epub"])
def test_cover(fmt):
    book = read_book(BOOKS[fmt])
    assert book.cover and book.cover[:2] == b"\xff\xd8"
    assert book.cover_mime == "image/jpeg"


def test_fb2_structure():
    book = read_book(BOOKS["fb2"])
    assert book.year == "2024"
    assert book.annotation == "Короткая аннотация."
    (part,) = book.sections
    assert part.title == "Часть первая"
    assert [b.kind for b in part.blocks] == [BlockKind.EPIGRAPH, BlockKind.AUTHOR]
    assert [c.title for c in part.children] == ["Глава 1. Утро", "2"]
    ch = book.chapters()
    assert ch[0].headings == ["Часть первая", "Глава 1. Утро"]
    assert ch[0].blocks[0].kind == BlockKind.EPIGRAPH  # part epigraph goes with first chapter
    assert ch[1].title == "Часть первая. Глава 2"
    poem = next(b for b in ch[0].blocks if b.kind == BlockKind.POEM)
    assert poem.text == "Мороз и солнце;\nдень чудесный!"
    assert any(b.kind == BlockKind.QUOTE for b in ch[1].blocks)
    assert "Сноска здесь не читается." in all_text(book)


def test_fb2_zip(tmp_path):
    import zipfile

    z = tmp_path / "book.fb2.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.write(BOOKS["fb2"], "book.fb2")
    assert detect_format(z) == "fb2"
    assert read_book(z).title == "Тестовая книга"


def test_epub_anchors_split_one_file():
    book = read_book(BOOKS["epub"])
    assert [s.title for s in book.sections] == ["Глава 1. Утро", "Глава 2", "Глава 3"]
    assert book.sections[2].blocks[0].text == "Короткая третья глава."
    assert book.sections[0].blocks[0].kind == BlockKind.EPIGRAPH
    assert "Текст сноски" not in all_text(book)


def test_docx_heading_levels():
    book = read_book(BOOKS["docx"])
    (part,) = book.sections
    assert part.title == "Часть первая"
    assert [c.title for c in part.children] == ["Глава 1. Утро", "Глава 2"]


def test_pdf_headers_footers_and_page_break():
    book = read_book(BOOKS["pdf"])
    assert [s.title for s in book.sections] == ["Глава 1. Утро", "Глава 2"]
    text = all_text(book)
    assert "Тестовая книга" not in text  # running header
    assert "\n1\n" not in f"\n{text}\n" and "\n2\n" not in f"\n{text}\n"  # page numbers
    assert "продолжается там, где его никто не ждёт." in text


def test_txt_cp1251_and_headings():
    book = read_book(BOOKS["txt"])
    (part,) = book.sections  # title-page line «Иван Тестов» dropped
    assert part.title == "ЧАСТЬ ПЕРВАЯ"
    assert [c.title for c in part.children] == ["ГЛАВА I. Утро", "Глава 2"]
    # hard-wrapped lines joined back into a paragraph
    assert part.children[1].blocks[0].text == "В 1999 году всё было иначе. Цены выросли на 15%, а зарплата — нет."


@pytest.mark.parametrize("line,level", [
    ("Глава 1", 2), ("ГЛАВА XII", 2), ("Глава первая", 2), ("Глава 3. Встреча", 2), ("Первая глава", 2),
    ("Часть вторая", 1), ("ЧАСТЬ 2", 1), ("Книга первая", 1), ("Пролог", 2), ("Эпилог.", 2),
    ("Глава из жизни моего отца, которая начинается с длинного предложения и никак не может закончиться", 0),
    ("Главное — не сдаваться.", 0), ("— Глава 1, — сказал он.", 0), ("Частью плана было уйти", 0),
])
def test_heading_level(line, level):
    assert heading_level(line) == level


def test_split_by_headings_preface():
    secs = split_by_headings(["Вступительный текст.", "Глава 1", "Текст."])
    assert secs[0].title is None and secs[0].blocks[0].text == "Вступительный текст."
    assert secs[1].title == "Глава 1"


def test_paragraphs_line_per_paragraph():
    assert paragraphs("Первая строка.\nВторая строка.\n") == ["Первая строка.", "Вторая строка."]


def test_paragraphs_dehyphenation():
    assert paragraphs("Это длин-\nное слово.\n\nДругой абзац.") == ["Это длинное слово.", "Другой абзац."]


# Saintsbury's preface to Pride and Prejudice (Project Gutenberg #1342, public domain), as Gutenberg wraps it: long
# paragraphs leave 14 % blank lines here (26 % over the whole book), under the 30 % the blank-line test needs.
PRIDE_PREFACE = """\
_Still, all this does not explain her charm, which, taking beauty as a
common form of all heroines, may perhaps consist in the addition to her
playfulness, her wit, her affectionate and natural disposition, of a
certain fearlessness very uncommon in heroines of her type and age.
Nearly all of them would have been in speechless awe of the magnificent
Darcy; nearly all of them would have palpitated and fluttered at the
idea of proposals, even naughty ones, from the fascinating Wickham.
Elizabeth, with nothing offensive, nothing_ viraginous, _nothing of the
“New Woman” about her, has by nature what the best modern (not “new”)
women have by education and experience, a perfect freedom from the idea
that all men may bully her if they choose, and that most will away with
her if they can. Though not in the least “impudent and mannish grown,”
she has no mere sensibility, no nasty niceness about her. The form of
passion common and likely to seem natural in Miss Austen’s day was so
invariably connected with the display of one or the other, or both of
these qualities, that she has not made Elizabeth outwardly passionate.
But I, at least, have not the slightest doubt that she would have
married Darcy just as willingly without Pemberley as with it, and
anybody who can read between lines will not find the lovers’
conversations in the final chapters so frigid as they might have looked
to the Della Cruscans of their own day, and perhaps do look to the Della
Cruscans of this._

_And, after all, what is the good of seeking for the reason of
charm?--it is there. There were better sense in the sad mechanic
exercise of determining the reason of its absence where it is not. In
the novels of the last hundred years there are vast numbers of young
ladies with whom it might be a pleasure to fall in love; there are at
least five with whom, as it seems to me, no man of taste and spirit can
help doing so. Their names are, in chronological order, Elizabeth
Bennet, Diana Vernon, Argemone Lavington, Beatrix Esmond, and Barbara
Grant. I should have been most in love with Beatrix and Argemone; I
should, I think, for mere occasional companionship, have preferred Diana
and Barbara. But to live with and to marry, I do not know that any one
of the four can come into competition with Elizabeth._

_GEORGE SAINTSBURY._
"""


def test_paragraphs_hard_wrapped_prose_keeps_its_paragraphs():
    paras = paragraphs(PRIDE_PREFACE)
    assert len(paras) == 3  # read line by line it was 35 paragraphs, most of them ending mid-sentence
    assert paras[0].startswith("_Still, all this does not explain her charm, which, taking beauty as a common form")
    assert paras[0].endswith("Cruscans of this._")
    assert paras[2] == "_GEORGE SAINTSBURY._"


def test_paragraphs_verse_stays_line_by_line():
    verse = "\n".join(f"Line {i} of the verse," for i in range(1, 25))
    verse = verse.replace("Line 9 ", "\nLine 9 ").replace("Line 17 ", "\nLine 17 ")
    assert len(paragraphs(verse)) == 24


def test_decode_variants():
    s = "Привет, мир! Это обычный русский текст."
    for enc in ("utf-8", "cp1251", "koi8-r"):
        assert decode(s.encode(enc)) == s
    assert decode(b"\xef\xbb\xbf" + s.encode()) == s


def test_unsupported(tmp_path):
    p = tmp_path / "x.mobi"
    p.write_bytes(b"x")
    with pytest.raises(UnsupportedFormat):
        detect_format(p)


def test_chapters_flatten_depth():
    from folivox.book import Block

    p = BlockKind.PARAGRAPH
    scene = Section("Сцена", [Block(p, "b")])
    b = Book(sections=[Section("Часть 1", children=[Section("Глава 1", [Block(p, "a")], children=[scene])])])
    ch = b.chapters(max_depth=2)
    assert len(ch) == 1
    assert [x.text for x in ch[0].blocks] == ["a", "Сцена", "b"]
    assert bare_number_title("12") == "Глава 12"
    assert bare_number_title("XIV.") == "Глава XIV"
    assert bare_number_title("Эпилог") == "Эпилог"


def test_single_untitled_chapter_takes_the_book_title():
    from folivox.book import Block

    b = Book(title="My Story", lang="en", sections=[Section(None, [Block(BlockKind.PARAGRAPH, "Once.")])])
    assert [c.title for c in b.chapters()] == ["My Story"]


def test_single_untitled_chapter_without_book_title_stays_introduction():
    from folivox.book import Block

    b = Book(lang="en", sections=[Section(None, [Block(BlockKind.PARAGRAPH, "Once.")])])
    assert [c.title for c in b.chapters()] == ["Introduction"]


def test_single_real_heading_keeps_its_title():
    from folivox.book import Block

    b = Book(title="My Story", lang="en", sections=[Section("Prologue", [Block(BlockKind.PARAGRAPH, "Once.")])])
    assert [c.title for c in b.chapters()] == ["Prologue"]


def test_untitled_opening_before_real_chapters_keeps_introduction():
    from folivox.book import Block

    p = BlockKind.PARAGRAPH
    b = Book(title="My Story", lang="en", sections=[
        Section(None, [Block(p, "Preface text.")]), Section("One", [Block(p, "a")])])
    assert [c.title for c in b.chapters()] == ["Introduction", "One"]
