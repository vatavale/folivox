"""Auto-tagging spike (2026-12-01): rules and a language model propose expression tags for dialogue paragraphs.

CPU only, runs with any Python 3.11+ (no Folivox import). Texts: Project Gutenberg plain-text files (public domain):
Alice's Adventures in Wonderland ch. VII, Little Women ch. 1, Pride and Prejudice ch. 1.

    python autotag_spike.py paragraphs --texts DIR                 # numbered dialogue paragraphs (for hand tagging)
    python autotag_spike.py rules --texts DIR --out rules.json
    python autotag_spike.py llm --texts DIR --model ID --out llm-ID.json   (OpenRouter; key in OPENROUTER_API_KEY)
    python autotag_spike.py score --gold autotag_gold.json --pred rules.json [--pred llm.json ...]

A proposal is (paragraph id, tag). The gold set (autotag_gold.json) was tagged by hand with a deliberately sparse
policy: a tag only where the text itself says how the line is delivered (a speech verb or adverb such as "whispered",
"laughed", "sighed", "shouted", "angrily", or an italicised word for emphasis) and where a narrator's plain reading
would miss it. Precision counts proposals that match gold; over-tagging counts proposals on paragraphs gold leaves
untagged.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

CHAPTERS = {  # id prefix: (file, first line text, line text that ends the chapter)
    "al": ("alice.txt", "CHAPTER VII.", "CHAPTER VIII."),
    "lw": ("lw.txt", "PLAYING PILGRIMS", "A MERRY CHRISTMAS"),
    "pp": ("pp.txt", "Chapter I.]", "CHAPTER II."),
}
QUOTES = "\"“”‘’'"
TAGS = ["whisper", "low voice", "laughing", "chuckle", "sigh", "sobbing", "shouting", "screaming", "angry", "sad",
        "excited", "surprised", "nervous", "sarcastic", "emphasis", "short pause", "pause"]


def paragraphs(texts: Path) -> list[dict]:
    out = []
    for pre, (name, start, end) in CHAPTERS.items():
        lines = (texts / name).read_text(encoding="utf-8").splitlines()
        i = next(k for k, ln in enumerate(lines) if ln.strip() == start or (ln.strip().endswith(start) and "[" in ln))
        j = next(k for k in range(i + 1, len(lines)) if lines[k].strip().startswith(end))
        body = "\n".join(lines[i + 1:j])
        paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", body)]
        paras = [p for p in paras if p and not p.startswith("[Illustration") and len(p) > 1]
        n = 0
        for p in paras:
            if any(q in p for q in "\"“”") or re.search(r"(^|\s)‘|’(\s|$)", p):
                out.append({"id": f"{pre}{n:03d}", "text": p})
                n += 1
    return out


# ---- (a) rules --------------------------------------------------------------------------------------------

VERBS = [  # (pattern over the attribution, tag)
    (r"\bwhisper(?:ed|ing|s)?\b", "whisper"),
    (r"\b(?:murmur|mutter)(?:ed|ing|s)?\b|\bin a low(?:,? \w+)? (?:voice|tone)\b|\bunder (?:his|her|their) breath\b", "low voice"),
    (r"\blaugh(?:ed|ing|s)?\b", "laughing"),
    (r"\b(?:chuckl|giggl|titter)(?:ed|ing|es|e)?\b", "chuckle"),
    (r"\bsigh(?:ed|ing|s)?\b|\bwith a sigh\b", "sigh"),
    (r"\b(?:sob|sobb)(?:ed|ing|s)?\b|\bin tears\b|\bweeping\b", "sobbing"),
    (r"\b(?:shout|yell|roar|bawl|bellow|thunder)(?:ed|ing|s)?\b", "shouting"),
    (r"\b(?:scream|shriek|squeal)(?:ed|ing|s)?\b", "screaming"),
    (r"\b(?:angrily|crossly|indignantly|furiously|sharply|fiercely)\b|\b(?:snapped|growled|snarled)\b", "angry"),
    (r"\b(?:sadly|mournfully|sorrowfully|dolefully|melancholy)\b", "sad"),
    (r"\b(?:eagerly|excitedly|delightedly|joyfully)\b", "excited"),
    (r"\b(?:timidly|nervously|anxiously|hesitatingly)\b", "nervous"),
]
EMPHASIS = re.compile(r"(?<![A-Za-z])_([A-Za-z][A-Za-z']*)_(?![A-Za-z])|(?<![A-Za-z])([A-Z]{3,})(?![A-Za-z])")


def narration(p: str) -> str:
    """The text outside quotation marks (where attributions live)."""
    return re.sub(r"[\"“][^\"”]*[\"”]|‘[^’]*’(?=\W|$)", " ", p)


def rules(p: str, strict: bool = False) -> list[str]:
    """Tags for a paragraph. strict keeps only the attribution verbs and adverbs and italic emphasis, dropping the
    punctuation cues (exclamation runs, ellipses and dashes), which over-tag."""
    tags: list[str] = []
    nar = narration(p).lower()
    for pat, tag in VERBS:
        if re.search(pat, nar) and tag not in tags:
            tags.append(tag)
    speech = " ".join(re.findall(r"[\"“]([^\"”]*)[\"”]", p)) or p
    words = [m.group(1) or m.group(2) for m in EMPHASIS.finditer(speech)]
    if any(w and w not in ("I", "OK") for w in words):
        tags.append("emphasis")
    if strict:
        return tags
    if re.search(r"!{2,}|!\s*[\"”]?\s*[\"“]?[^\"”]{0,40}!", speech) and "excited" not in tags and "shouting" not in tags \
            and "angry" not in tags:
        tags.append("excited")
    if re.search(r"\.\.\.|…|—\s*[\"”]|--\s*[\"”]", p):
        tags.append("short pause")
    return tags


# ---- (b/c) a language model ---------------------------------------------------------------------------------

PROMPT = """You add expression tags for an audiobook voice model (Fish Audio S2 Pro) to paragraphs of a novel.
Allowed tags: {tags}.
Be sparing: an over-tagged audiobook sounds hammy. Tag a paragraph ONLY when the text itself says how a line is
delivered (a speech verb or adverb such as "whispered", "laughed", "sighed", "shouted", "angrily", or an italicised
word, written _like this_, for emphasis) and a plain, good narration would miss it. Most paragraphs need no tag.
Never tag narration about something that is not the delivery of the speech in this paragraph.
Answer with JSON only: {{"tags": {{"<paragraph id>": ["tag", ...], ...}}}}, listing only the paragraphs you tag.

Paragraphs:
{paras}"""


def llm(texts: Path, model: str, out: Path) -> None:
    key = os.environ["OPENROUTER_API_KEY"]
    paras = paragraphs(texts)
    result: dict = {"model": model, "tags": {}, "usage": [], "seconds": 0.0}
    t0 = time.time()
    for i in range(0, len(paras), 40):
        batch = paras[i:i + 40]
        body = {"model": model, "temperature": 0, "max_tokens": 4000,
                "response_format": {"type": "json_object"}, "usage": {"include": True},
                "messages": [{"role": "user", "content": PROMPT.format(
                    tags=", ".join(TAGS), paras="\n".join(f"{p['id']}: {p['text']}" for p in batch))}]}
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(),
                                     {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                      "X-Title": "tag-spike"})
        with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310
            ans = json.loads(r.read())
        text = ans["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", text, re.S)
        got = json.loads(m.group(0)).get("tags", {}) if m else {}
        for pid, tags in got.items():
            if any(p["id"] == pid for p in batch):
                result["tags"][pid] = [t for t in tags if t in TAGS]
        result["usage"].append(ans.get("usage", {}))
    result["seconds"] = round(time.time() - t0, 1)
    result["cost_usd"] = round(sum(u.get("cost", 0) or 0 for u in result["usage"]), 5)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("model", "seconds", "cost_usd")}))


# ---- scoring ----------------------------------------------------------------------------------------------

FAMILY = {"low voice": "whisper", "chuckle": "laughing", "screaming": "shouting", "short pause": "pause"}


def fam(t: str) -> str:
    return FAMILY.get(t, t)


def score(gold_path: Path, preds: list[Path]) -> None:
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    g = {pid: {fam(t) for t in tags} for pid, tags in gold["tags"].items()}
    ids = set(gold["sample"])
    for pp in preds:
        pred = json.loads(pp.read_text(encoding="utf-8"))
        p = {pid: {fam(t) for t in tags} for pid, tags in pred["tags"].items() if pid in ids and tags}
        prop = [(pid, t) for pid, ts in p.items() for t in ts]
        gold_pairs = [(pid, t) for pid, ts in g.items() if pid in ids for t in ts]
        hit = sum(1 for pid, t in prop if t in g.get(pid, set()))
        over = sum(1 for pid, _ in prop if not g.get(pid))
        tagged = len(p)
        print(json.dumps({"pred": pp.name, "proposals": len(prop), "precision": round(hit / max(1, len(prop)), 3),
                          "recall": round(hit / max(1, len(gold_pairs)), 3), "gold_tags": len(gold_pairs),
                          "on_untagged_paragraphs": over, "paragraphs_tagged": f"{tagged}/{len(ids)}",
                          "gold_paragraphs_tagged": f"{sum(1 for pid in ids if g.get(pid))}/{len(ids)}",
                          "cost_usd": pred.get("cost_usd"), "seconds": pred.get("seconds")}))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("paragraphs")
    s.add_argument("--texts", required=True)
    s = sub.add_parser("rules")
    s.add_argument("--texts", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--strict", action="store_true")
    s = sub.add_parser("llm")
    s.add_argument("--texts", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--gold", required=True)
    s.add_argument("--pred", action="append", required=True)
    a = ap.parse_args()
    if a.cmd == "paragraphs":
        for p in paragraphs(Path(a.texts)):
            print(f"{p['id']}: {p['text']}")
    elif a.cmd == "rules":
        t0 = time.time()
        tags = {p["id"]: rules(p["text"], a.strict) for p in paragraphs(Path(a.texts))}
        Path(a.out).write_text(json.dumps({"model": "rules-strict" if a.strict else "rules", "tags": tags, "seconds": round(time.time() - t0, 3),
                                           "cost_usd": 0.0}, indent=1), encoding="utf-8")
    elif a.cmd == "llm":
        llm(Path(a.texts), a.model, Path(a.out))
    else:
        score(Path(a.gold), [Path(x) for x in a.pred])


if __name__ == "__main__":
    sys.exit(main())
