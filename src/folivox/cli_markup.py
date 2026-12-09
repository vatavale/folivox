"""``folivox markup``: speakers and expression tags for a book (export, import, check, assign voices)."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

markup_app = typer.Typer(help="Speakers and expression tags: export, import, check, assign voices.",
                         no_args_is_help=True, rich_markup_mode="rich",
                         context_settings={"help_option_names": ["-h", "--help"]})
console = Console()


def _book_and_markup(book_path: Path, depth: int, file: Path | None, must_exist: bool = False):
    from folivox import cli
    from folivox import markup as mk

    book = cli._load(book_path)
    path = file or mk.path_for(book_path)
    if path.is_file():
        try:
            m = mk.Markup.load(path)
        except mk.MarkupError as e:
            console.print(f"[red]{e}[/]")
            raise typer.Exit(2) from None
    elif must_exist:
        console.print(f"[red]No markup yet:[/] {path}. Create one with `folivox markup import` (or in the studio).")
        raise typer.Exit(2)
    else:
        m = mk.Markup(depth=depth)
    return book, m, path


@markup_app.command("export", help="Write the markup (or an empty template) as text or JSON for editing.")
def markup_export(book_path: Path = typer.Argument(..., help="The book file."),
                  output: Path = typer.Option(None, "-o", "--output", help="Default: print to the screen."),
                  fmt: str = typer.Option("text", "--format", help="text | json"),
                  depth: int = typer.Option(2, "--depth", help="Chapter depth (as in render)."),
                  file: Path = typer.Option(None, "--markup", help="Markup file (default: <book>.markup.json).")):
    from folivox import markup as mk

    book, m, _ = _book_and_markup(book_path, depth, file)
    chapters = book.chapters(m.depth if m.chapters else depth)
    if fmt == "json":
        mk.stamp(m, chapters)
        body = json.dumps(m.to_dict(), ensure_ascii=False, indent=1) + "\n"
    elif fmt == "text":
        body = mk.export_text(m, chapters)
    else:
        console.print("[red]--format is text or json[/]")
        raise typer.Exit(2)
    if output:
        output.write_text(body, encoding="utf-8")
        console.print(f"Wrote {output}")
    else:
        print(body, end="")


@markup_app.command("import", help="Read an edited text or JSON file, check it against the book and save it.")
def markup_import(book_path: Path = typer.Argument(...), source: Path = typer.Argument(..., help="Text or JSON file."),
                  depth: int = typer.Option(2, "--depth"),
                  file: Path = typer.Option(None, "--markup", help="Where to save (default: <book>.markup.json).")):
    from folivox import markup as mk

    book = _book_and_markup(book_path, depth, file)[0]
    path = file or mk.path_for(book_path)
    raw = source.read_text(encoding="utf-8")
    try:
        if source.suffix.lower() == ".json" or raw.lstrip().startswith("{"):
            m = mk.Markup.from_dict(json.loads(raw))
            chapters = book.chapters(m.depth)
            m, problems = mk.bind(m, chapters)
            mk.stamp(m, chapters)
            for w in problems:
                console.print(f"[yellow]{w}[/]")
        else:
            m = mk.import_text(raw, book.chapters(depth), mk.Markup(depth=depth))
            m.depth = depth
    except (mk.MarkupError, json.JSONDecodeError) as e:
        console.print(f"[red]Not imported: {e}[/]")
        raise typer.Exit(1) from None
    m.save(path)
    spans = sum(len(c.spans) for c in m.chapters.values())
    marks = sum(len(c.marks) for c in m.chapters.values())
    console.print(f"Saved {path}: {len(m.speakers)} speakers, {spans} spans, {marks} inline tags.")
    odd = mk.unknown_tags(m)
    if odd:
        console.print(f"[yellow]Tags not in the tag list (kept; the models accept free-form tags):[/] "
                      f"{', '.join(sorted(odd))}")


@markup_app.command("speakers", help="List the speakers, their voices and how much each reads.")
def markup_speakers(book_path: Path = typer.Argument(...), depth: int = typer.Option(2, "--depth"),
                    file: Path = typer.Option(None, "--markup")):
    book, m, path = _book_and_markup(book_path, depth, file, must_exist=True)
    from folivox import voices as catalog

    chapters = book.chapters(m.depth)
    chars: dict[int, int] = {s.id: 0 for s in m.speakers}
    for c in m.chapters.values():
        for s in c.spans:
            chars[s.speaker] = chars.get(s.speaker, 0) + s.end - s.start
    t = Table(title=str(path))
    for col in ("Id", "Name", "Voice", "Characters", "Notes"):
        t.add_column(col)
    for s in m.speakers:
        voice = s.voice or "(main voice)"
        if s.voice and catalog.find(s.voice) is None and not Path(s.voice).expanduser().is_file():
            voice += " [red]not found[/]"
        n = chars.get(s.id, 0) if s.id else sum(len(b.text) for ch in chapters for b in ch.blocks) - sum(
            v for k, v in chars.items() if k)
        t.add_row(str(s.id), s.name, voice, str(max(n, 0)), s.notes)
    console.print(t)


@markup_app.command("speaker", help="Add or change a speaker: name, voice (catalog id or file), gender.")
def markup_speaker(book_path: Path = typer.Argument(...),
                   speaker_id: int = typer.Argument(..., help="0 = narrator, 1..15"),
                   name: str = typer.Option(None, "--name"),
                   voice: str = typer.Option(None, "--voice", help="Voice id or file; '' = the main voice"),
                   gender: str = typer.Option(None, "--gender", help="f | m"),
                   depth: int = typer.Option(2, "--depth"), file: Path = typer.Option(None, "--markup")):
    from folivox import markup as mk

    _book, m, path = _book_and_markup(book_path, depth, file)
    try:
        sp = m.ensure_speaker(speaker_id)
    except mk.MarkupError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(2) from None
    if name is not None:
        sp.name = name
    if voice is not None:
        sp.voice = voice
    if gender is not None:
        sp.gender = gender
    m.save(path)
    console.print(f"Saved {path}")


@markup_app.command("check", help="Check the markup against the book: stale chapters, bad spans, tags, voices.")
def markup_check(book_path: Path = typer.Argument(...), depth: int = typer.Option(2, "--depth"),
                 file: Path = typer.Option(None, "--markup")):
    from folivox import markup as mk
    from folivox import voices as catalog

    book, m, path = _book_and_markup(book_path, depth, file, must_exist=True)
    clean, problems = mk.bind(m, book.chapters(m.depth))
    bad = 0
    for w in problems:
        console.print(f"[yellow]{w}[/]")
        bad += 1
    for s in m.speakers:
        if s.voice and catalog.find(s.voice) is None and not Path(s.voice).expanduser().is_file():
            console.print(f"[red]Speaker {s.id} ({s.name}): voice {s.voice!r} not found[/]")
            bad += 1
    for sid in sorted(m.used_speakers() - {s.id for s in m.speakers}):
        console.print(f"[red]Speaker {sid} reads something but is not defined[/]")
        bad += 1
    odd = mk.unknown_tags(clean)
    if odd:
        console.print(f"[yellow]Tags not in the tag list:[/] {', '.join(sorted(odd))}")
    console.print(f"{path}: {len(clean.used_speakers())} speakers read; "
                  f"{'no problems' if not bad else f'{bad} problem(s)'}")
    if bad:
        raise typer.Exit(1)


@markup_app.command("tags", help="List the known expression tags (Fish Audio engines), by category.")
def markup_tags(category: str = typer.Option(None, "--category", help="emotion | tone | sound | effect | pause"),
                model: str = typer.Option(None, "--model", help="s2 | drama3")):
    from folivox import markup as mk

    db = mk.tag_database()
    t = Table(title="Expression tags: write them as [tag] where the effect should happen")
    for col in ("Tag", "Category", "Models"):
        t.add_column(col)
    for x in db["tags"]:
        if (category and x["category"] != category) or (model and model not in x["models"]):
            continue
        t.add_row(f"[{x['tag']}]".replace("[", "\\["), x["category"], ", ".join(x["models"]))
    console.print(t)
    console.print(db["syntax"]["placement"])


@markup_app.command("clear", help="Delete the markup file of the book.")
def markup_clear(book_path: Path = typer.Argument(...), file: Path = typer.Option(None, "--markup")):
    from folivox import markup as mk

    path = file or mk.path_for(book_path)
    if path.is_file():
        path.unlink()
        console.print(f"Deleted {path}")


def _llm(provider: str | None, model: str | None):
    from folivox import markup_llm as ml

    try:
        return ml.make_llm(provider, model)
    except ml.LLMError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(2) from None
    except Exception as e:  # noqa: BLE001 — a missing key, an unknown provider…
        console.print(f"[red]{e}[/]")
        raise typer.Exit(2) from None


def _waiting_for_book() -> None:
    console.print("Another markup run or a batch collection is working on this book; waiting for it to finish…")


def _provider(llm_name: str | None) -> str:
    from folivox import config
    from folivox.llm import LLMS

    return config.provider("llm", llm_name) or LLMS.default


def _price(provider: str, model: str):
    from folivox import markup_cost as mc

    try:
        return mc.price_of(provider, model)
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(2) from None


def _budget(provider: str, model: str, max_cost: float | None):
    """The run's spend counter; refuses a cap it cannot keep (no known price)."""
    from folivox import markup_cost as mc

    try:
        return mc.Budget(_price(provider, model), max_cost)
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(2) from None


def _show_estimate(est, max_cost: float | None) -> None:
    from folivox import markup_cost as mc

    paid = not (est.price is not None and est.price.free)
    console.print(f"[bold yellow]Paid language model: {est.model}[/] ({est.provider})" if paid
                  else f"Language model: {est.model} ({est.provider})")
    from rich.markup import escape

    console.print(f"  {escape(mc.describe(est))}", soft_wrap=True)
    if max_cost is not None:
        console.print(f"  Spending cap: ${max_cost:.2f} — the run stops cleanly and can be resumed.")
    elif paid:
        console.print("  [dim]Tip: --max-cost N stops cleanly before N USD; run the same command again to "
                      "continue.[/]", soft_wrap=True)


def _progress():
    def show(stage: str, done: int, total: int, message: str) -> None:
        console.print(f"  {stage} {done}/{total}  {message}")

    return show


def _chapter_set(spec: str | None, count: int) -> set[int] | None:
    if not spec:
        return None
    from folivox.pipeline import parse_selection

    return set(parse_selection(spec, count))


@markup_app.command("models", help="Which Gemma 4 model suits this computer for the analysis, and what is installed.")
def markup_models():
    from folivox import diag
    from folivox.llm import GEMMA_TIERS, Ollama, recommend_model

    ram = diag.ram_gb()
    have = Ollama().installed()
    rec = recommend_model(ram)
    t = Table(title=f"Gemma 4 for the book analysis ({ram:.0f} GB of memory)" if ram else "Gemma 4")
    for col in ("Model (--model)", "Download", "Needs", "Note", ""):
        t.add_column(col)
    for need, tag, gb, note in GEMMA_TIERS:
        mark = ("recommended" if tag == rec else "") + (" installed" if tag in have else "")
        t.add_row(tag, f"{gb} GB", f"{need}+ GB RAM" if need else "any", note, mark)
    console.print(t)
    console.print("Install with  ollama pull MODEL  (the analysis runs before the audio is made, never together "
                  "with the voice model). Any other Ollama model or an OpenAI-compatible API works too: "
                  "--llm openai --model NAME.")


@markup_app.command("analyse", help="Read the whole book once and list its characters (how many voices it needs).")
def markup_analyse(book_path: Path = typer.Argument(...), depth: int = typer.Option(2, "--depth"),
                   llm_name: str = typer.Option(None, "--llm", help="ollama (default) or openai"),
                   model: str = typer.Option(None, "--model", help="Model name (default: the Gemma 4 that fits)."),
                   sample: int = typer.Option(None, "--sample", help="Only N windows, spread over the book."),
                   fresh: bool = typer.Option(False, "--fresh", help="Start over instead of continuing."),
                   estimate: bool = typer.Option(False, "--estimate", help="Show the calls, tokens and cost of the "
                                                 "run, then stop (nothing is sent)."),
                   max_cost: float | None = typer.Option(None, "--max-cost", show_default="no cap",
                                                         help="Stop cleanly (resumable) before the language model's "
                                                         "spend passes N USD.")):
    from folivox import cli
    from folivox import markup_cost as mc
    from folivox import markup_llm as ml

    book = cli._load(book_path)
    bp, cp = ml.bible_path(book_path), ml.cache_path(book_path)
    try:
        bible = ml.Bible.load(bp) if bp.is_file() and not fresh else ml.Bible()
    except ml.LLMError as e:
        console.print(f"[red]{e}[/] Start over with --fresh.")
        raise typer.Exit(2) from None
    provider = _provider(llm_name)
    chapters = book.chapters(depth)
    if estimate:
        name = _model_name(provider, model)
        _show_estimate(mc.estimate(chapters, book.lang, bible, _price(provider, name),
                                   analyse=mc.analyse_windows(chapters, bible, sample), model=name,
                                   provider=provider), max_cost)
        return
    llm, model_name = _llm(llm_name, model)
    budget = _budget(provider, model_name, max_cost)
    if not budget.price or not budget.price.free:
        _show_estimate(mc.estimate(chapters, book.lang, bible, budget.price,
                                   analyse=mc.analyse_windows(chapters, bible, sample), model=model_name,
                                   provider=provider), max_cost)
    if bible.model and bible.model != model_name:
        console.print(f"[yellow]The list was made with {bible.model}; continuing with {model_name}.[/]")
    cache = ml.open_cache(cp, waiting=_waiting_for_book)
    runner = ml.Runner(llm, model_name, cache, budget=budget)
    console.print(f"Analysing {book.title} with {model_name}…")
    try:
        bible = ml.analyse(chapters, book.lang, runner, bible, max_windows=sample,
                           save=lambda b: b.save(bp), progress=_progress())
    except ml.CostCapReached as e:
        console.print(f"[yellow]{e}[/]")
        raise typer.Exit(3) from None
    except ml.LLMError as e:
        console.print(f"[red]{e}[/] Progress is saved: run the same command again to continue.")
        raise typer.Exit(1) from None
    finally:
        cache.close()
        if budget.spent.calls and not (budget.price and budget.price.free):
            console.print(budget.summary())
    _print_bible(bible)
    console.print(f"Saved {bp}. Next: folivox markup auto {book_path.name}")


def _model_name(provider: str, model: str | None) -> str:
    """The model a run would use, without reaching it (for an estimate)."""
    from folivox import markup_cost as mc

    if model:
        return model
    if mc.is_local(provider) and provider == "ollama":
        from folivox import config, diag
        from folivox.llm import recommend_model

        return config.section("llm.ollama").get("model") or recommend_model(diag.ram_gb())
    return mc.default_model(provider) or provider


def _print_bible(bible) -> None:
    t = Table(title="Characters")
    for col in ("Id", "Name", "Aliases", "Gender", "Age", "Lines", "Speech"):
        t.add_column(col)
    for c in sorted(bible.characters, key=lambda c: -c.lines):
        t.add_row(f"{c.id} shared" if c.shared else str(c.id or "-"), c.name + (" (unnamed)" if c.unnamed else ""),
                  ", ".join(c.aliases[:4]),
                  c.gender or "?", c.age or "?", str(c.lines), c.traits)
    console.print(t)
    n = bible.voices_needed()
    speaking = sum(1 for c in bible.characters if c.lines > 0)
    console.print(f"Voices needed: [bold]{n}[/] (the narrator and {n - 1} character(s) with 3+ lines; "
                  f"{speaking} characters speak in all). Narration: {bible.narration or 'unknown'}-person.")
    _print_id_overflow(bible)


def _print_id_overflow(bible) -> None:
    """Say so when more than 15 characters speak: who shares a speaker id, who has none."""
    shared = [c for c in bible.characters if c.shared]
    if shared:
        console.print(f"More than 15 characters speak: the {len(shared)} who speak least share speaker 14 (men and "
                      "unknown) or 15 (women), one voice for each of the two.")
    left = bible.unassigned()
    if left:
        console.print(f"[yellow]No speaker id left for {len(left)}[/] ({', '.join(c.name for c in left[:6])}"
                      f"{', …' if len(left) > 6 else ''}): the narrator reads them.")


@markup_app.command("characters", help="Show the saved character list of a book.")
def markup_characters(book_path: Path = typer.Argument(...)):
    from folivox import markup_llm as ml

    bp = ml.bible_path(book_path)
    if not bp.is_file():
        console.print(f"[red]No character list yet.[/] Run: folivox markup analyse {book_path}")
        raise typer.Exit(2)
    _print_bible(ml.Bible.load(bp))


@markup_app.command("auto", help="Let a language model mark who speaks each part (and optionally expression tags).")
def markup_auto(book_path: Path = typer.Argument(...), depth: int = typer.Option(2, "--depth"),
                llm_name: str = typer.Option(None, "--llm"), model: str = typer.Option(None, "--model"),
                chapters: str = typer.Option(None, "--chapters", help="Only these chapters, e.g. 1-3,5."),
                expression: bool = typer.Option(False, "--expression-tags/--no-expression-tags",
                                                help="Also place expression tags like [sighs] (off by default)."),
                file: Path = typer.Option(None, "--markup", help="Markup file (default: <book>.markup.json)."),
                fresh: bool = typer.Option(False, "--fresh", help="Forget the saved model replies for this book."),
                best: bool = typer.Option(False, "--best", help="The best quality: look at the characters again once "
                                          "the book is read and ask again about the places the rule check doubts "
                                          "(can take hours; carries on where it stopped)."),
                estimate: bool = typer.Option(False, "--estimate", help="Show the calls, tokens and cost of the run, "
                                              "then stop (nothing is sent)."),
                max_cost: float | None = typer.Option(None, "--max-cost", show_default="no cap",
                                                      help="Stop cleanly (resumable) before the language model's "
                                                      "spend passes N USD."),
                batch: bool = typer.Option(False, "--batch", help="Read and mark through Message Batches at half "
                                           "price (--llm anthropic): rounds of about five minutes each instead of "
                                           "one call at a time."),
                strands: int | None = typer.Option(None, "--batch-strands", min=1, show_default="20",
                                                   help="With --batch: the marking windows are cut into N strands "
                                                   "of consecutive windows, one window of each per round (1 asks "
                                                   "exactly what a run without --batch asks)."),
                read_strands: int | None = typer.Option(None, "--batch-reading", min=0, show_default="8",
                                                        help="With --batch: the reading windows are cut into N "
                                                        "strands that each build their own character list, merged "
                                                        "before marking (0: read one call at a time).")):
    from folivox import cli
    from folivox import markup as mk
    from folivox import markup_cost as mc
    from folivox import markup_llm as ml

    strands = ml.BATCH_MARK_STRANDS if strands is None else strands
    read_strands = ml.BATCH_READ_STRANDS if read_strands is None else read_strands
    book = cli._load(book_path)
    chs = book.chapters(depth)
    bp, cp, mp = ml.bible_path(book_path), ml.cache_path(book_path), file or mk.path_for(book_path)
    provider = _provider(llm_name)
    chosen = _chapter_set(chapters, len(chs))

    def run_estimate(bible, name: str, price) -> mc.Estimate:
        reread = bible.sampled or bible.done_windows < max(bible.total_windows, 1)
        marked = mc.annotate_windows(chs, chosen)
        extra = 8 + round(0.02 * sum(len(w.blocks) for w in marked)) if best else 0  # as the studio counts them
        return mc.estimate(chs, book.lang, bible, price, analyse=mc.analyse_windows(chs, bible) if reread else [],
                           annotate=marked, extra_calls=extra, expression_tags=expression, model=name,
                           provider=provider, batch=batch, batch_reading=bool(batch and read_strands))

    if estimate:
        try:
            bible = ml.Bible.load(bp) if bp.is_file() else ml.Bible()
        except ml.LLMError as e:
            console.print(f"[red]{e}[/]")
            raise typer.Exit(2) from None
        name = _model_name(provider, model)
        _show_estimate(run_estimate(bible, name, _price(provider, name)), max_cost)
        return
    llm, model_name = _llm(llm_name, model)
    if batch and not getattr(llm, "batches", False):
        console.print(f"[red]--batch needs a provider with Message Batches (--llm anthropic), not {provider}.[/]")
        raise typer.Exit(2)
    budget = _budget(provider, model_name, max_cost)
    cache = ml.open_cache(cp, waiting=_waiting_for_book, fresh=fresh)
    runner = ml.Runner(llm, model_name, cache, budget=budget)
    paid = not (budget.price and budget.price.free)
    try:
        bible = ml.Bible.load(bp) if bp.is_file() else ml.Bible()
        if paid:
            _show_estimate(run_estimate(bible, model_name, budget.price), max_cost)
        if bible.sampled or bible.done_windows < max(bible.total_windows, 1):  # a preview is not a full reading
            console.print("Reading the book for its characters first…")
            bible = ml.analyse(chs, book.lang, runner, bible, save=lambda b: b.save(bp), progress=_progress(),
                               strands=read_strands if batch else 0)
        if best:
            console.print("Looking at the characters again…")
            ml.consolidate(chs, book.lang, bible, runner, save=lambda b: b.save(bp), progress=_progress())
        markup = mk.Markup.load(mp) if mp.is_file() else mk.Markup(depth=depth)

        def save(m, b):
            mk.stamp(m, chs)
            m.save(mp)
            b.save(bp)

        console.print(f"Marking speakers with {model_name}{' and expression tags' if expression else ''}…")
        markup, stats = ml.annotate(chs, book.lang, bible, runner, markup, expression_tags=expression,
                                    chapter_filter=chosen, save=save, progress=_progress(), depth=depth,
                                    strands=strands if batch else 0)
        if best:
            console.print("Asking again about the doubtful places…")
            settled, left = ml.second_opinion(chs, book.lang, bible, runner, markup, save=save, progress=_progress())
            console.print(f"{settled} doubtful places settled, {left} left to check "
                          "(they are on the review list in the studio).")
    except ml.CostCapReached as e:
        console.print(f"[yellow]{e}[/]")
        raise typer.Exit(3) from None
    except ml.LLMError as e:
        console.print(f"[red]{e}[/] Progress is saved: run the same command again to continue.")
        raise typer.Exit(1) from None
    except mk.MarkupError as e:  # an unreadable markup file
        console.print(f"[red]{e}[/]")
        raise typer.Exit(2) from None
    finally:
        cache.close()
        if paid and budget.spent.calls:
            console.print(budget.summary())
    markup.expression_tags = markup.expression_tags if not expression else True
    mk.stamp(markup, chs)
    markup.save(mp)
    bible.save(bp)
    console.print(f"Saved {mp}: {stats.blocks} paragraphs that may hold speech: {stats.marked} marked, "
                  f"{stats.narrated} answered as narration (no one speaks in them); "
                  f"{stats.unanswered} left out of the answers and {stats.fell_back} failed (the answer changed the "
                  f"text or the call failed): the narrator reads them; {stats.unknown_speakers} unknown speakers and "
                  f"{stats.dropped_tags} unknown tags dropped.")
    if stats.skipped:
        console.print(f"[yellow]The model left out {stats.skipped} paragraph(s) with speech[/] (asked again, "
                      f"{stats.short_windows} window(s) stayed short): the narrator reads them and they are on the "
                      "review list. Run the same command again to ask about them once more.")
    _print_id_overflow(bible)
    console.print("Check and fix it with `folivox markup export` / `import`, assign voices with "
                  "`folivox markup speaker`.")


COLLECT_WAIT = 30.0  # seconds `markup collect` waits for a run of the same book before it gives up


@markup_app.command("collect", help="Collect the book's Message Batches that no run is waiting for (a run stopped "
                    "while one ran, a send cut off) into its saved replies, and say how many are left.")
def markup_collect(book_path: Path = typer.Argument(...),
                   llm_name: str = typer.Option("anthropic", "--llm", help="The provider the batches went to.")):
    import logging

    from rich.markup import escape

    from folivox import markup_cost as mc
    from folivox import markup_llm as ml

    cp = ml.cache_path(book_path)
    if not cp.is_file():
        console.print(f"No saved replies for {book_path.name}: nothing to collect.")
        return
    llm, model = _llm(llm_name, None)
    if not getattr(llm, "batches", False):
        console.print(f"[red]The {llm_name} provider has no Message Batches.[/]")
        raise typer.Exit(2)
    try:
        price = mc.price_of(_provider(llm_name), model)
    except ValueError:  # a price in the config that is not a number: the counts matter more than the cost
        price = None

    def log(level: int, msg: str) -> None:
        style = "red" if level >= logging.ERROR else "yellow" if level >= logging.WARNING else ""
        console.print(f"[{style}]{escape(msg)}[/]" if style else escape(msg), soft_wrap=True)

    swept = ml.sweep([(cp, book_path.name)], llm, log, price=price, wait=COLLECT_WAIT)
    if swept.skipped:
        console.print("[red]A markup run is working on this book and collects its batches itself; run this again "
                      "once it has finished.[/]")
        raise typer.Exit(1)


@markup_app.command("voices", help="Write English voice-design prompts for the characters; optionally make takes.")
def markup_voices(book_path: Path = typer.Argument(...), depth: int = typer.Option(2, "--depth"),
                  speaker: list[int] = typer.Option(None, "--speaker", help="Only this speaker id (repeatable)."),
                  regenerate: bool = typer.Option(False, "--regenerate", help="Write new prompts even if there are."),
                  llm_name: str = typer.Option(None, "--llm"), model: str = typer.Option(None, "--model"),
                  no_llm: bool = typer.Option(False, "--no-llm", help="Plain prompts from gender and age, no model."),
                  generate: str = typer.Option(None, "--generate", "-g", help="Voice generator (`folivox providers`) "
                                               "to make takes with: qwen3-voicedesign, gemini, elevenlabs…"),
                  tier: str = typer.Option("standard", "--tier", help="Which prompt to generate with: simple | "
                                           "standard | detailed"),
                  takes: int = typer.Option(3, "--takes", help="Takes per speaker."),
                  out: Path = typer.Option(None, "--out", help="Folder for the takes (default: <book>.voices/).")):
    """Prompts are saved in the character list; takes are only written to files for you to listen to."""
    from folivox import cli
    from folivox import markup as mk
    from folivox import markup_llm as ml
    from folivox.voices import character_voice as cv

    book = cli._load(book_path)
    bp, mp = ml.bible_path(book_path), mk.path_for(book_path)
    bible = ml.Bible.load(bp) if bp.is_file() else ml.Bible()
    markup = mk.Markup.load(mp) if mp.is_file() else None
    for sid in speaker or []:
        sp = markup.speaker(sid) if markup else None
        if sp and not any(c.id == sid for c in bible.characters):
            bible.characters.append(ml.Character(name=sp.name, gender=sp.gender, id=sid, lines=1, traits=sp.notes))
    if not bible.characters:
        console.print(f"[red]No characters yet.[/] Run: folivox markup analyse {book_path.name}")
        raise typer.Exit(2)
    chs = book.chapters(markup.depth if markup else depth)
    llm = None if no_llm else _llm(llm_name, model)[0]
    ids = set(speaker) if speaker else None
    n = cv.design_all(bible, book.lang, llm, markup, chs, ids, regenerate, progress=_progress())
    bible.save(bp)
    for c in sorted(bible.characters, key=lambda c: -c.lines):
        if not c.id or not c.voice_prompts or (ids and c.id not in ids):
            continue
        console.print(f"\n[bold]{c.id}  {c.name}[/] ({c.gender or '?'}, {c.age or '?'})")
        for t in cv.TIERS:
            console.print(f"  {t:9} {c.voice_prompts.get(t, '')}", markup=False)
    console.print(f"\n{n} character(s) described; saved in {bp.name}.")
    if not generate:
        console.print("Make takes to listen to with:  folivox markup voices BOOK -g qwen3-voicedesign  "
                      "(or a cloud provider); you choose the voice yourself.")
        return
    _generate_takes(book, book_path, markup, chs, bible, ids, generate, tier, takes, out)


def _generate_takes(book, book_path, markup, chs, bible, ids, generator, tier, takes, out) -> None:
    from folivox.voicegen import GENERATORS
    from folivox.voices import character_voice as cv
    from folivox.voices.design import generate_takes

    if tier not in cv.TIERS:
        console.print(f"[red]--tier is one of {', '.join(cv.TIERS)}[/]")
        raise typer.Exit(2)
    try:
        gen = GENERATORS.create(generator)
    except Exception as e:  # noqa: BLE001
        console.print(f"[red]{e}[/]")
        raise typer.Exit(2) from None
    out = out or book_path.with_name(book_path.stem + ".voices")
    for c in sorted(bible.characters, key=lambda c: -c.lines):
        if not c.id or not c.voice_prompts or (ids and c.id not in ids):
            continue
        texts = cv.sample_texts(markup, chs, c.id, book.lang)
        folder = out / f"{c.id}-{''.join(ch for ch in c.name if ch.isalnum()) or 'speaker'}"
        console.print(f"Making {takes} take(s) for {c.name} with {generator}…")
        paths = generate_takes(gen, texts[:1], book.lang, folder, description=c.voice_prompts[tier], takes=takes,
                               prefix=f"s{c.id}")
        console.print(f"  reads: {texts[0]}", markup=False)
        for p in paths:
            console.print(f"  {p}", markup=False)
    console.print("\nListen, then add the one you like and give it to the speaker:\n"
                  "  folivox voices add NAME take.wav --text \"what the take says\" --gender f\n"
                  "  folivox markup speaker BOOK ID --voice NAME")
