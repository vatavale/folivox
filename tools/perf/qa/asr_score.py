"""Score recogniser runs (asr_run.py) the way Folivox's QA does, and compare them (qa-asr-bench, 2026-12-01).

Runs in Folivox's Python (folivox.qa: canonical form, score = CER plus the speaking-rate penalty, threshold_for).
For every run: WER/CER on the takes that should pass, verdicts at low/standard/high, false fails by group (English
fragments, titles under 40 canonical characters, Russian, French, a listed name read right), catch rate per bad-take
kind, verdict agreement with the baseline run, speed and memory. With --word-levels, the verdicts come from the
qa-word-check branch's score(level=..., must=words.must_hear(...)) (that branch's folivox first on PYTHONPATH).

    python /perf/asr_score.py --runs '/sb/qa/runs/*.json' --baseline whisper-turbo --out /sb/qa/score.json
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

LEVELS = {"low": 0.14, "standard": 0.10, "high": 0.07}


def group(t, canonical):
    if t["kind"] == "name_ok":
        return "name_ok"
    if t["lang"] != "en":
        return t["lang"]
    return "title" if len(canonical(t["text"], t["lang"])) < 40 else "en"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="glob of asr_run.py outputs")
    ap.add_argument("--baseline", default="whisper-turbo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--word-levels", action="store_true",
                    help="verdicts from the qa-word-check branch's score(level=..., must=must_hear(...)), with that "
                         "branch's folivox first on PYTHONPATH")
    a = ap.parse_args()
    from folivox.qa import canonical, levenshtein, score, strip_hallucinations, threshold_for

    must_of = None
    if a.word_levels:
        from folivox.qa import words

        must_of = words.must_hear

    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sorted(glob.glob(a.runs))]
    sets = {}
    for r in runs:
        if r["set"] not in sets:
            sets[r["set"]] = {t["id"]: t for t in json.loads((Path(r["set"]) / "takes.json").read_text("utf-8"))}
    out = {}
    verdict = {}
    for r in runs:
        takes = sets[r["set"]]
        name = Path(r["set"]).name
        rows = r["passes"][0]
        per = {}
        for i, row in rows.items():
            t = takes[i]
            sc = score(t["text"], row["hyp"], t["dur"], t["lang"])
            v = {lvl: sc <= threshold_for(t["text"], base, t["lang"]) for lvl, base in LEVELS.items()}
            if must_of is not None:
                must = must_of(t["text"], t["lang"])
                v = {lvl: score(t["text"], row["hyp"], t["dur"], t["lang"], level=lvl, must=must)
                     <= threshold_for(t["text"], base, t["lang"]) for lvl, base in LEVELS.items()}
            ref_c = canonical(t["text"], t["lang"])
            hyp_c = canonical(strip_hallucinations(row["hyp"], t["text"], t["lang"]), t["lang"])
            rw, hw = ref_c.split(), hyp_c.split()
            per[i] = {"score": sc, "v": v, "ce": levenshtein(ref_c, hyp_c), "cn": len(ref_c),
                      "we": levenshtein(rw, hw), "wn": len(rw), "hyp": row["hyp"]}
        verdict[(r["label"], name)] = per
        good = [i for i in per if takes[i]["expect"] == "pass" or (takes[i]["kind"] == "good")]
        g = defaultdict(lambda: [0, 0, 0, 0, 0])  # char err, chars, word err, words, takes
        for i in good:
            k = group(takes[i], canonical)
            for j, f in enumerate(("ce", "cn", "we", "wn")):
                g[k][j] += per[i][f]
            g[k][4] += 1
        err = {k: {"cer": round(v[0] / max(v[1], 1), 4), "wer": round(v[2] / max(v[3], 1), 4), "n": v[4]}
               for k, v in sorted(g.items())}
        ff = {lvl: {k: [i for i in good if group(takes[i], canonical) == k and not per[i]["v"][lvl]]
                    for k in g} for lvl in LEVELS}
        # a good take that fails even with a perfect transcript fails on the speaking-rate penalty, not the recogniser
        rate = {i: score(takes[i]["text"], takes[i]["text"], takes[i]["dur"], takes[i]["lang"]) for i in good}
        ff_asr = {lvl: {k: [i for i in v if rate[i] <= threshold_for(takes[i]["text"], LEVELS[lvl], takes[i]["lang"])]
                        for k, v in by.items()} for lvl, by in ff.items()}
        bad = [i for i in per if takes[i]["expect"] == "fail"]
        kinds = sorted({takes[i]["kind"] for i in bad})
        caught = {lvl: {k: f"{sum(1 for i in bad if takes[i]['kind'] == k and not per[i]['v'][lvl])}"
                           f"/{sum(1 for i in bad if takes[i]['kind'] == k)}" for k in kinds} for lvl in LEVELS}
        caught_all = {lvl: f"{sum(1 for i in bad if not per[i]['v'][lvl])}/{len(bad)}" for lvl in LEVELS}
        out[f"{r['label']}@{name}"] = {
            "label": r["label"], "set": name, "takes": len(per), "load_s": r["load_s"],
            "median_take_s": r["median_take_s"], "pass_s": r["pass_s"],
            "median_good_take_s": round(statistics.median(statistics.median(p[i]["s"] for i in good if i in p)
                                                          for p in r["passes"]), 4),
            "gpu_mib": {"before": r.get("gpu_used_before_mib"), "after_warmup": r.get("gpu_used_after_warmup_mib"),
                        "end": r.get("gpu_used_end_mib"), "torch_peak_alloc": r.get("torch_peak_alloc_mib")},
            "errors": err, "false_fails": ff, "false_fails_asr": ff_asr, "caught": caught, "caught_all": caught_all,
            "unstable": r.get("unstable", []),
        }
    for o in out.values():
        base = verdict.get((a.baseline, o["set"]))
        mine = verdict[(o["label"], o["set"])]
        if base:
            o["vs_baseline"] = {lvl: sorted(i for i in mine if i in base and mine[i]["v"][lvl] != base[i]["v"][lvl])
                                for lvl in LEVELS}
    # how many runs pass each take at standard: a consensus label for the unlabelled non-English good takes
    cons = defaultdict(dict)
    for (label, name), per in verdict.items():
        for i, p in per.items():
            cons[name].setdefault(i, {})[label] = p["v"]["standard"]
    detail = {f"{label}@{name}": {i: {"score": p["score"], "hyp": p["hyp"], "v": p["v"]} for i, p in per.items()}
              for (label, name), per in verdict.items()}
    Path(a.out).write_text(json.dumps({"summary": out, "consensus_standard": cons, "detail": detail}, indent=1,
                                      ensure_ascii=False), encoding="utf-8")
    for key, o in out.items():
        print(key, json.dumps({k: o[k] for k in ("median_take_s", "load_s", "caught_all", "errors")},
                              ensure_ascii=False))


if __name__ == "__main__":
    main()
