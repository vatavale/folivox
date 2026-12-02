"""Prepare a QA take set for the recogniser bench (qa-asr-bench, 2026-12-01).

Runs in the sandbox with Folivox's Python. Every take goes through what a render does before the check: Folivox's
postprocess (trim, peak, fade) at the engine's rate, then the 16 kHz resample of folivox.qa.asr. The result is written
as float WAVs plus takes.json (text, language, kind, the verdict a perfect checker would give, the post-processed
duration the speaking-rate penalty uses), so recognisers in other environments need no Folivox.

    python /perf/asr_prep.py --set /pqa/evalset --out /sb/sets/eval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="a folder with manifest.json and takes/ (qa_takes.py)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from folivox.audio import postprocess
    from folivox.qa.asr import _resample

    root, out = Path(a.set), Path(a.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    rows = []
    for t in json.loads((root / "manifest.json").read_text(encoding="utf-8"))["takes"]:
        raw, sr = sf.read(str(root / t["wav"]), dtype="float32")
        if raw.ndim > 1:
            raw = raw.mean(axis=1)
        audio = postprocess(raw, sr)
        dur = len(audio) / sr
        a16 = _resample(audio, sr) if dur > 0.05 else audio[:0]
        sf.write(str(out / "wav" / f"{t['id']}.wav"), a16, 16000, subtype="FLOAT")
        rows.append({k: v for k, v in t.items() if k != "wav"} | {"dur": round(dur, 4), "wav": f"wav/{t['id']}.wav"})
    (out / "takes.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} takes -> {out}")


if __name__ == "__main__":
    main()
