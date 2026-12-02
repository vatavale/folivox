"""Build the fixed fragment set for request_path.py from Aesop's Fables (Project Gutenberg #21, public domain).

Eight passages of about 600 characters (whole sentences, normalised the way Folivox normalises English, each from
another fable) are each cut five ways, with Folivox's own packer (folivox.text.chunk.pack) at a fragment limit of 100,
200, 300, 450 and 600 characters. Every limit reads the same text, so the total time per limit compares fragment
sizes directly. A passage may run across the paragraphs of its fable, as a fragment that joins paragraphs would.

    uv run python scripts/perf/bench/make_request_path_fragments.py pg21.txt > scripts/perf/bench/request_path_fragments.json
"""
from __future__ import annotations

import json
import re
import sys

from folivox import lang as languages
from folivox.text.chunk import pack, sentences

LIMITS = (100, 200, 300, 450, 600)
PASSAGES = 8


def fables(raw: str) -> list[list[str]]:
    """Fables as lists of paragraphs (the moral included). Fables are separated by three or more blank lines and
    each starts with a title block."""
    body = raw.replace("\r\n", "\n").split("*** START OF", 1)[-1].split("*** END OF", 1)[0]
    body = body[body.find("WOLF, meeting with a Lamb"):]  # the first fable's text; before it, the preface
    out = []
    for block in re.split(r"\n\s*\n\s*\n\s*\n", body):
        paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", block) if p.strip()]
        paras = [p for p in paras if len(p) >= 70 or p[-1] in ".!?”\""]  # titles have no full stop
        if sum(len(p) for p in paras) > 80 and not (len(paras) == 1 and len(paras[0]) < 70):
            out.append(paras)
    return out


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2)
    raw = open(sys.argv[1], encoding="utf-8").read()
    en = languages.get("en")
    passages: list[str] = []
    for fable in fables(raw):
        sents = [s for p in fable for s in sentences(en.normalize(p), "en")]
        text = ""
        for s in sents:
            nxt = f"{text} {s}".strip()
            if len(nxt) > 650:
                break
            text = nxt
        if len(text) >= 560:
            passages.append(text)
        if len(passages) == PASSAGES:
            break
    frags = []
    for g, text in enumerate(passages, 1):
        for limit in LIMITS:
            for k, part in enumerate(pack(sentences(text, "en"), limit, 30), 1):
                frags.append({"id": f"P{g}-M{limit}-{k}", "passage": g, "limit": limit, "text": part})
    json.dump({"source": "Aesop's Fables, translated by George Fyler Townsend (Project Gutenberg #21), public domain; "
                         "normalised with folivox.lang en, cut with folivox.text.chunk.pack",
               "limits": list(LIMITS), "passages": passages, "fragments": frags}, sys.stdout, indent=1,
              ensure_ascii=False)
    print()


if __name__ == "__main__":
    main()
