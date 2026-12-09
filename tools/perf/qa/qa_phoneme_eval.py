"""The phoneme check of listed words (folivox.qa.phonemes) on misread and good name takes.

Cases: the word set's misread names (qa_word_evalset.json, spoken_variants of kind mispronounced_name) with the good
takes of the same sentences, and the QA eval set's misread names (qa_evalset.json) with their good takes; a word
without a pronunciation entry is checked as if listed as itself. A set is a folder of takes: takes.json (id, kind,
lang, text = the check text, spoken, of, lexicon) and wav/<id>.wav. Each take goes through Folivox's postprocess and
FasterWhisper.transcribe_words (the render's call when a fragment has a listed word), then folivox.qa.phonemes.listen
over the word's window (the render's path), over the whole take (no word times), and over the window without the
widening, with every GOP kept. --dump keeps the windows that tests/fixtures/phoneme_windows.json holds.

    python qa_phoneme_eval.py --sets /sb/words,/sb/evalset --model /sb/xlsr --device cuda --out /sb/runs/phon/cuda.json
    python qa_phoneme_eval.py ... --device cpu --threads 4 --words /sb/runs/phon/cuda.json --out /sb/runs/phon/cpu4.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import soundfile as sf

EVAL_NAMES = {"name-f02": ("f02", "Tortoise"), "name-f08": ("f08", "Grasshopper"), "name-f06": ("f06", "North"),
              "name-t04": ("t04", "Tortoise")}


def cases(roots):
    out = []
    for root in roots:
        takes = json.loads((Path(root) / "takes.json").read_text("utf-8"))
        for t in takes:
            if t["kind"] == "mispronounced_name" and "spoken" in t:
                ref_w, spk_w = t["text"].split(), t["spoken"].split()
                k = next(i for i, (x, y) in enumerate(zip(ref_w, spk_w, strict=False)) if x != y)
                word = ref_w[k].strip(",.;:!?\"'")
                lex = t.get("lexicon") or [[word, word]]
                out.append({**t, "root": root, "bad": True, "lex": lex})
                for g in takes:
                    if g["kind"] == "good" and g["id"].split("-")[0] == t.get("of") and g["text"] == t["text"] \
                            and not any(c["id"] == g["id"] for c in out):
                        out.append({**g, "root": root, "bad": False, "lex": lex})
            elif t["id"] in EVAL_NAMES:
                frag, word = EVAL_NAMES[t["id"]]
                out.append({**t, "root": root, "bad": True, "lex": [[word, word]]})
                for g in takes:
                    if g["id"].startswith(frag + "-s"):
                        out.append({**g, "root": root, "bad": False, "lex": [[word, word]]})
    return out


def reduce(logp, target, start, end, blank, vowels):
    """The window's log-probabilities kept to what word_gop reads: the target tokens, the blank, each frame's best
    token, and one column holding the best of the rest (so each frame's maximum and best token stay the same)."""
    keep = sorted(set(target) | {blank} | set(int(i) for i in logp.argmax(-1)))
    rest = np.delete(logp, keep, axis=1).max(axis=1, initial=-1e9)
    small = np.concatenate([logp[:, keep], rest[:, None]], axis=1)
    at = {t: i for i, t in enumerate(keep)}
    return {"logp": np.round(small, 3).tolist(), "target": [at[t] for t in target], "start": start, "end": end,
            "blank": at[blank], "vowels": sorted(at[v] for v in (vowels or ()) if v in at)}


def lexicon_of(pairs):
    from folivox.text.pronounce import Lexicon

    return Lexicon([Lexicon._entry(word, say, n) for n, (word, say) in enumerate(pairs, 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--words", help="an earlier run's output: its transcripts and word times (no Whisper here)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="the first N cases only (a smoke test)")
    ap.add_argument("--dump", default="", help="case ids whose window log-probabilities to keep, reduced to the "
                    "tokens word_gop reads (test fixtures)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    from folivox.pipeline import postprocess
    from folivox.qa import phonemes as P
    from folivox.qa import words as W

    if a.threads:
        torch.set_num_threads(a.threads)
    cs = cases(a.sets.split(","))
    cs = cs[:a.limit] if a.limit else cs
    audio = {}
    for c in cs:
        x, sr = sf.read(str(Path(c["root"]) / "wav" / f"{c['id']}.wav"), dtype="float32", always_2d=True)
        audio[c["id"]] = (postprocess(x.mean(axis=1), sr), sr)
    rows = {}
    if a.words:
        prev = json.loads(Path(a.words).read_text("utf-8"))["rows"]
        for c in cs:
            rows[c["id"]] = {k: prev[c["id"]][k] for k in ("hyp", "hyp_plain", "words")}
    else:
        from folivox.qa.asr import FasterWhisper

        asr = FasterWhisper(language="en", device=a.device)
        for c in cs[:3]:
            asr.transcribe(*audio[c["id"]])
        tp, tw = [], []
        for c in cs:
            x, sr = audio[c["id"]]
            t0 = time.perf_counter()
            plain = asr.transcribe(x, sr, language=c["lang"])
            t1 = time.perf_counter()
            hyp, words = asr.transcribe_words(x, sr, language=c["lang"])
            t2 = time.perf_counter()
            tp.append(t1 - t0)
            tw.append(t2 - t1)
            rows[c["id"]] = {"hyp": hyp, "hyp_plain": plain, "words": words}
    timing = {}
    if not a.words:
        timing["whisper_plain_median_s"] = round(statistics.median(tp), 4)
        timing["whisper_words_median_s"] = round(statistics.median(tw), 4)
        timing["text_differs"] = [c["id"] for c in cs if rows[c["id"]]["hyp"] != rows[c["id"]]["hyp_plain"]]
    cuda = a.device == "cuda"
    if cuda:
        torch.cuda.synchronize()
        free0 = torch.cuda.mem_get_info()[0]
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    checker = P.PhonemeChecker(a.device, model=a.model)
    checker._load()
    timing["load_s"] = round(time.perf_counter() - t0, 2)
    if cuda:
        torch.cuda.synchronize()
        timing["vram_after_load_mib"] = round((free0 - torch.cuda.mem_get_info()[0]) / 2**20)
    widen = P.word_gop

    def narrow(logp, target, start, end, blank, vowels=None):
        """The bench's GOP: the word's own frames only."""
        if not target or start >= end or logp.shape[0] < len(target):
            return None
        frames = P.ctc_viterbi(logp, target, blank)
        fw = [(f, target[i]) for i in range(start, end) for f in frames[i]]
        return float(np.mean([logp[f, t] - logp[f].max() for f, t in fw])) if fw else None

    def run(c, mode):
        x, sr = audio[c["id"]]
        items = W.listed(c["text"], c["lang"], lexicon_of(c["lex"]))
        words = [tuple(w) for w in rows[c["id"]]["words"]] if not mode.startswith("whole") else None
        P.word_gop = narrow if mode.endswith("narrow") else widen
        try:
            t = time.perf_counter()
            flags = P.listen(checker, x, sr, c["text"], c["lang"], items, words, threshold=1.0)
            if cuda:
                torch.cuda.synchronize()
            return flags, time.perf_counter() - t, len(items)
        finally:
            P.word_gop = widen

    for c in cs[:3]:
        run(c, "window")
    dumps = {}
    for cid in filter(None, a.dump.split(",")):
        c = next(x for x in cs if x["id"] == cid)

        def keep(logp, target, start, end, blank, vowels=None, cid=cid):
            dumps.setdefault(cid, []).append(reduce(logp, target, start, end, blank, vowels))
            return widen(logp, target, start, end, blank, vowels)

        P.word_gop = keep
        try:
            x, sr = audio[c["id"]]
            P.listen(checker, x, sr, c["text"], c["lang"], W.listed(c["text"], c["lang"], lexicon_of(c["lex"])),
                     [tuple(w) for w in rows[c["id"]]["words"]], threshold=1.0)
        finally:
            P.word_gop = widen
    modes = ("window", "narrow", "whole", "whole_narrow") if cuda else ("window",)
    per = {m: [] for m in modes}
    for rep in range(a.repeats):
        for c in cs:
            for m in modes:
                flags, dt, n = run(c, m)
                per[m].append(dt / max(n, 1))
                if rep == 0:
                    rows[c["id"]][m] = [{"word": f.word, "say": f.say, "gop": f.score, "start": f.start, "end": f.end}
                                        for f in flags]
    for m in modes:
        timing[f"{m}_median_s_per_word"] = round(statistics.median(per[m]), 4)
        timing[f"{m}_max_s_per_word"] = round(max(per[m]), 4)
    if cuda:
        timing["torch_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    timing["threads"] = torch.get_num_threads()
    t = time.perf_counter()
    for _ in range(20):
        P.espeak_phones("Per-seff-oh-nee", "en")
    timing["espeak_call_s"] = round((time.perf_counter() - t) / 20, 4)
    print("TIMING " + json.dumps(timing), flush=True)
    out = {"device": a.device, "timing": timing, "dumps": dumps,
           "cases": [{k: c[k] for k in ("id", "bad", "lang", "kind", "text", "lex")} for c in cs], "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
