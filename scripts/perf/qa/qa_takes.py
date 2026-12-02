"""Build the fixed QA evaluation set (perf-qa, 2026-12-01): good and deliberately bad takes of public-domain text.

Runs inside a sandbox container started from ghcr.io/vatavale/folivox:cuda, the studio's data volume read-only at /data, the
branch's scripts at /perf. It starts one CosyVoice 3 audiocpp_server the way Folivox does (native.Server and a Spec),
renders every fragment of qa_evalset.json at each seed (the good takes) and every spoken variant (the model reads a
changed text: a skipped sentence, a swapped word, a mispronounced name, a repeated clause; QA compares it with the
original), then derives the signal-level failures from the good takes on the CPU: truncated audio, a cut from the
middle, the wrong fragment, slowed or rushed speech, silence and noise. Takes made by other benches can be copied in
with --import DIR:ENGINE (a folder of <fragment id>.wav, e.g. the Phase 1 bench's /p1/cv-f16/wav).

    python /perf/qa_takes.py --out /sb/evalset [--import /p1/s2/wav:fish-s2 ...] [--skip-synth]

Writes <out>/takes/<id>.wav (the raw engine output, before Folivox's trim and fade) and <out>/manifest.json: one entry
per take with its reference text, language, kind and the verdict a perfect checker would give ("pass", "fail", or
null where that is a judgement call).
Nothing is written under /data: FOLIVOX_NATIVE_DIR points the server log and reference cache at <out>/native.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
EVALSET = HERE / "qa_evalset.json"
SERVER = "/data/share/folivox/native/bin/v0.9.4-ubuntu-x64-cuda12.8/audiocpp_server"
MODEL = "/data/share/folivox/native/models/CosyVoice3-GGUF/cosyvoice3-q8_0.gguf"
VOICE_DIR = Path(os.environ.get("FOLIVOX_PERF_VOICE", "/data/share/folivox/voices/bench"))  # voice.flac + meta.json



def speech(srv, family: str, text: str, ref, ref_text: str, seed: int, timeout: float):
    """One speech request, the way this Folivox sends it (native.speech_request where it exists, else Server.speech,
    which sends the same body for the server's own family)."""
    from folivox.tts import native

    if hasattr(native, "speech_request"):
        return native.speech_request(srv.port, family, text, ref, ref_text, seed, timeout)
    return srv.speech(text, ref, ref_text, seed, timeout)

def spoken_text(var: dict, text: str, lang: str) -> str:
    if "drop" in var:
        from folivox.text.chunk import sentences

        parts = sentences(text, lang)
        assert len(parts) >= 2, (var["id"], parts)
        return " ".join(p for i, p in enumerate(parts) if i != var["drop"])
    old, new = var["replace"]
    assert old in text, (var["id"], old)
    return text.replace(old, new, 1)


def synth_all(out: Path, data: dict) -> list[dict]:
    os.environ["FOLIVOX_NATIVE_DIR"] = str(out / "native")
    from folivox.tts import native

    spec = native.Spec(Path(SERVER), Path(MODEL), "cuda", "F16", native.env_threads(), family="cosyvoice3")
    meta = json.loads((VOICE_DIR / "meta.json").read_text(encoding="utf-8"))
    ref = out / "native" / "refs" / "ref-24k.wav"
    ref.parent.mkdir(parents=True, exist_ok=True)
    if not ref.exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(VOICE_DIR / "voice.flac"), "-ac", "1", "-ar",
                        "24000", "-c:a", "pcm_s16le", str(ref)], check=True)
    frags = {f["id"]: f for f in data["fragments"]}
    jobs = []  # (take id, spoken text, reference text, lang, kind, expect, seed, extra fields)
    for f in data["fragments"]:
        for s in data["seeds"]:
            jobs.append((f"{f['id']}-s{s}", f["text"], f["text"], f["lang"], "good", "pass", s, {}))
    for v in data["spoken_variants"]:
        f = frags[v["of"]]
        jobs.append((v["id"], spoken_text(v, f["text"], f["lang"]), f["text"], f["lang"], v["kind"], "fail",
                     data["seeds"][0], {}))
    for n in data.get("names", []):
        # a listed word ("Words to check"): the reference is the text with the respelling, as quality control sees
        # it (Lexicon.apply(quality_control=True)); the right take reads the respelling, the wrong one another
        qa_text = n["text"].replace(n["word"], n["say"])
        extra = {k: n[k] for k in ("word", "say", "wrong")} | {"orig_text": n["text"]}
        for s in data["seeds"]:
            jobs.append((f"{n['id']}-ok-s{s}", qa_text, qa_text, n["lang"], "name_ok", "pass", s, extra))
            jobs.append((f"{n['id']}-bad-s{s}", n["text"].replace(n["word"], n["wrong"]), qa_text, n["lang"],
                         "name_wrong", "fail", s, extra))
    srv = native.Server(spec)
    srv.start()
    rows = []
    try:
        speech(srv, "cosyvoice3", "Warm up.", ref, meta["transcript"], 1, 600)
        for tid, say, text, lang, kind, expect, seed, extra in jobs:
            t0 = time.time()
            audio, sr = speech(srv, "cosyvoice3", say, ref, meta["transcript"], seed, 600)
            path = out / "takes" / f"{tid}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(path), audio, sr, subtype="PCM_16")
            rows.append({"id": tid, "wav": f"takes/{tid}.wav", "text": text, "spoken": say, "lang": lang,
                         "kind": kind, "expect": expect, "engine": "cosyvoice3", "seed": seed, **extra})
            print(json.dumps({"id": tid, "s": round(time.time() - t0, 2), "audio_s": round(len(audio) / sr, 2)}),
                  flush=True)
    finally:
        srv.stop()
    return rows


def derived(out: Path, data: dict, rows: list[dict]) -> list[dict]:
    """Signal-level failures made from good takes (seed = the first seed), no GPU."""
    frags = {f["id"]: f for f in data["fragments"]}
    s = data["seeds"][0]
    rng = np.random.default_rng(1867)

    def take(fid):
        return sf.read(str(out / "takes" / f"{fid}-s{s}.wav"), dtype="float32")

    def put(tid, audio, sr, ref_id, kind, expect="fail"):
        path = out / "takes" / f"{tid}.wav"
        sf.write(str(path), np.asarray(audio, np.float32), sr, subtype="FLOAT")
        f = frags[ref_id]
        rows.append({"id": tid, "wav": f"takes/{tid}.wav", "text": f["text"], "lang": f["lang"], "kind": kind,
                     "expect": expect, "engine": "derived", "seed": s})

    for fid, keep in (("f01", 0.6), ("f04", 0.6), ("f07", 0.85), ("f02", 0.85), ("r02", 0.7), ("p02", 0.7)):
        a, sr = take(fid)
        put(f"trunc{int(keep * 100)}-{fid}", a[: int(len(a) * keep)], sr, fid, "truncated")
    for fid in ("f03", "f06", "f10", "r03"):
        a, sr = take(fid)
        n = len(a)
        put(f"cutmid-{fid}", np.concatenate([a[: int(n * 0.4)], a[int(n * 0.65):]]), sr, fid, "cut_middle")
    for fid, rate in (("f05", 0.6), ("f09", 0.75), ("f08", 1.6)):
        a, sr = take(fid)
        from scipy.signal import resample

        put(f"rate{int(rate * 100)}-{fid}", resample(a, int(len(a) / rate)), sr, fid, "speaking_rate")
    for fid, other in (("f01", "f02"), ("t01", "t02"), ("r01", "r02")):
        a, sr = take(fid)
        put(f"wrong-{fid}-as-{other}", a, sr, other, "wrong_text")
    sr = 24000
    put("silence-f01", np.zeros(sr * 3), sr, "f01", "silence")
    put("noise-f03", rng.normal(0, 0.01, sr * 6), sr, "f03", "noise")
    put("noise-t03", rng.normal(0, 0.01, sr * 2), sr, "t03", "noise")
    a, _ = take("f04")
    put("hum-f04", 0.02 * np.sin(2 * np.pi * 110 * np.arange(len(a)) / sr), sr, "f04", "noise")
    return rows


def imported(out: Path, data: dict, specs: list[str], rows: list[dict]) -> list[dict]:
    frags = {f["id"]: f for f in data["fragments"]}
    for spec in specs:
        src, _, engine = spec.partition(":")
        for p in sorted(Path(src).glob("*.wav")):
            if p.stem not in frags:
                continue
            tid = f"{engine}-{p.stem}"
            dst = out / "takes" / f"{tid}.wav"
            dst.write_bytes(p.read_bytes())
            f = frags[p.stem]
            rows.append({"id": tid, "wav": f"takes/{tid}.wav", "text": f["text"], "lang": f["lang"], "kind": "good",
                         "expect": "pass", "engine": engine, "seed": None})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--import", dest="imports", action="append", default=[], help="DIR:ENGINE, takes named <id>.wav")
    ap.add_argument("--skip-synth", action="store_true", help="reuse the synthesised takes in the manifest")
    ap.add_argument("--evalset", default=str(EVALSET), help="the recipe (qa_evalset.json, or qa_heldout.json)")
    ap.add_argument("--no-derived", action="store_true", help="no signal-level takes (the held-out set)")
    a = ap.parse_args()
    out = Path(a.out)
    data = json.loads(Path(a.evalset).read_text(encoding="utf-8"))
    man = out / "manifest.json"
    if a.skip_synth:
        rows = [r for r in json.loads(man.read_text())["takes"] if r["engine"] == "cosyvoice3"]
    else:
        rows = synth_all(out, data)
    if not a.no_derived:
        rows = derived(out, data, rows)
    rows = imported(out, data, a.imports, rows)
    for r in rows:
        if r["kind"] == "good" and r["lang"] != "en":
            # the English reference read cross-lingually: some of these takes are genuinely garbled, so no
            # label; they stay in the set as real borderline takes for the verdict comparison
            r["expect"] = None
        if r["kind"] == "speaking_rate":
            r["expect"] = None  # every word is there, slower or faster: whether to fail it is the rate penalty's call
    man.write_text(json.dumps({"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "takes": rows}, indent=1,
                              ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} takes -> {man}")


if __name__ == "__main__":
    main()
