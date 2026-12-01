"""Expressive-tag spike (2026-12-01): which inline tags each audio.cpp engine honours, ignores or reads aloud.

Runs inside a sandbox container started from ghcr.io/vatavale/folivox:cuda, with the studio's data volume mounted read-only at
/data and a writable folder at /sb. Nothing is written under /data: FOLIVOX_NATIVE_DIR points the server log and the
reference cache at /sb/native.

    python expressive_tags_spike.py synth --engine fish-s2 --out /sb/runs/s2 [--seeds 7,11,13] [--server PATH]
    python expressive_tags_spike.py transcribe --run /sb/runs/s2      (CPU Whisper, after the GPU lock is released)
    python expressive_tags_spike.py analyse --run /sb/runs/s2 --samples /sb/samples/s2
    python expressive_tags_spike.py plan-demo            (CPU only: how Folivox's planner cuts a block at an inline mark)

synth: starts one audiocpp_server the way Folivox does (native.Server and a Spec), keeps faster-whisper large-v3-turbo
on the CPU afterwards (transcribe), sends every case of the engine in expressive_tags_cases.json for
each seed, saves the WAV and the transcript. analyse (CPU): duration, loudness of the voiced frames, the longest pause,
median pitch, whether the tag's words were transcribed (read aloud), Folivox's QA score against the text without tags,
and the change against the case's plain twin; it also writes each take as a short m4a for listening.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = HERE / "expressive_tags_cases.json"
DEFAULT_SERVER = "/sb/native/bin/v0.9.4/audiocpp_server"
VOICE_DIR = Path(os.environ.get("FOLIVOX_PERF_VOICE", "/data/share/folivox/voices/bench"))  # voice.flac + meta.json
MODELS = {"fish-s2": "/data/share/folivox/engines/s2pro-native-q8/weights/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf",
          "fish-drama3": "/data/share/folivox/engines/drama3-native-q3/weights/drama-3-backbone-8bit-experts-Q3_K_S.gguf",
          "cosyvoice3": "/data/share/folivox/native/models/CosyVoice3-GGUF/cosyvoice3-q8_0.gguf"}
FAMILY = {"fish-s2": "fish_audio", "fish-drama3": "fish_drama3", "cosyvoice3": "cosyvoice3"}
WHISPER_GLOB = "/data/cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/*"
QA_BASE = 0.10  # Folivox's "standard" QA level
TAG = re.compile(r"\[[^\[\]]{1,80}\]|<\|speaker:\d+\|>|</?strong>|</?laughter>")


def strip_tags(text: str) -> str:
    """The words a listener should hear: every control tag removed, spaces tidied."""
    out = TAG.sub(" ", text)
    out = re.sub(r"\s+([,.!?;:])", r"\1", out)
    return re.sub(r"\s+", " ", out).strip()


def speech(port: int, family: str, text: str, ref: Path, ref_text: str, seed: int, timeout: float,
           options: dict | None = None):
    """Folivox's request (native.speech_request) plus optional request options."""
    from folivox.tts.native import decode_wav

    try:
        from folivox.tts.native import Refused
    except ImportError:  # older Folivox: no Refused class
        from folivox.tts.native import NativeError

        class Refused(NativeError):
            def __init__(self, status, detail):
                super().__init__(f"The native engine refused the request ({status}): {detail}")
                self.status = status

    body = {"model": family, "input": text, "voice_ref": str(ref), "reference_text": ref_text, "seed": int(seed),
            "response_format": "wav"}
    opts = {"template_name": "zero_shot"} if family == "cosyvoice3" else {}
    for k, v in (options or {}).items():
        opts[k] = v if isinstance(v, str) else json.dumps(v)
    if opts:
        body["options"] = opts
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/speech", json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (loopback)
            return decode_wav(r.read())
    except urllib.error.HTTPError as e:
        raise Refused(e.code, e.read()[:400].decode("utf-8", "replace")) from None


def whisper_model(compute_type: str, device: str = "cuda"):
    import glob

    from faster_whisper import WhisperModel

    return WhisperModel(sorted(glob.glob(WHISPER_GLOB))[-1], device=device, compute_type=compute_type, cpu_threads=6)


def transcribe(model, audio, sr: int) -> str:
    from folivox.qa.asr import _resample

    segs, _ = model.transcribe(_resample(audio, sr), language="en", beam_size=1, condition_on_previous_text=False,
                               initial_prompt=None, vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()


def save_wav(path: Path, audio, sr: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr, subtype="PCM_16")


def second_voice(src: Path, dst: Path, semitones: float = -4.0) -> Path:
    """A second speaker made from the reference recording (pitch moved, tempo kept): no third person's voice."""
    if not dst.exists():
        factor = 2 ** (semitones / 12)
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-af",
                        f"asetrate=44100*{factor:.5f},aresample=44100,atempo={1 / factor:.5f}", "-ac", "1",
                        "-ar", "44100", str(dst)], check=True)
    return dst


def synth(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["FOLIVOX_NATIVE_DIR"] = str(out / "native")
    from folivox.tts import fish, native, native_setup
    from folivox.tts.voice import Voice

    family = FAMILY[a.engine]
    model = Path(MODELS[a.engine])
    opts: dict = {}
    if family == "fish_drama3":
        opts["fish_drama3.cpu_expert_layers"] = native_setup.drama3_cpu_expert_layers(
            model.stat().st_size / 2**30, native_setup.nvidia_memory_gb())
    wt = "F16" if family == "cosyvoice3" else "native"  # Folivox's default CosyVoice weight type
    spec = native.Spec(Path(a.server), model, a.backend, wt, a.threads or native.env_threads(), family=family,
                       options=tuple(sorted(opts.items())))
    meta = json.loads((VOICE_DIR / "meta.json").read_text(encoding="utf-8"))
    voice = Voice(VOICE_DIR / "voice.flac", meta["transcript"], 0.0)
    refs = out / "native" / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    if family == "cosyvoice3":
        ref = refs / "ref-24k.wav"
        if not ref.exists():
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(voice.wav), "-ac", "1", "-ar", "24000",
                            "-c:a", "pcm_s16le", str(ref)], check=True)
    else:
        ref = fish.to_reference_wav(voice.wav, refs / "ref-44k.wav")
    ref2 = second_voice(ref, refs / "ref-low-44k.wav") if family != "cosyvoice3" else None
    cases = [c for c in json.loads(CASES.read_text(encoding="utf-8"))["cases"] if a.engine in c["engines"]]
    if a.only:
        keep = set(a.only.split(","))
        cases = [c for c in cases if c["id"] in keep]
    seeds = [int(s) for s in a.seeds.split(",")]
    result = {"engine": a.engine, "server": a.server, "backend": a.backend, "server_version": native_setup.version_text(Path(a.server))
              .strip().splitlines()[:1], "seeds": seeds, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "session_options": dict(spec.options), "rows": []}
    asr = whisper_model(a.whisper) if a.whisper != "none" else None
    srv = native.Server(spec)
    t0 = time.time()
    srv.start()
    result["load_s"] = round(time.time() - t0, 2)
    try:
        speech(srv.port, family, "The warm-up line is short.", ref, voice.transcript, 1, a.timeout)
        for c in cases:
            options = dict(c.get("options", {}))
            if c.get("two_speakers"):
                key = "multi_reference_cond"
                options[key] = [{"text": f"<|speaker:0|>{voice.transcript}", "audio_path": str(ref)},
                                {"text": f"<|speaker:1|>{voice.transcript}", "audio_path": str(ref2)}]
                if family == "fish_audio":
                    options[key] = [{"audio": r["audio_path"], "text": r["text"]} for r in options[key]]
            for seed in seeds:
                row = {"id": c["id"], "seed": seed, "text": c["text"], "options": {k: v for k, v in options.items()
                                                                                   if k != "multi_reference_cond"}}
                t1 = time.time()
                try:
                    audio, sr = speech(srv.port, family, c["text"], ref, voice.transcript, seed, a.timeout, options)
                except Exception as e:  # noqa: BLE001 — a refusal is a result too
                    row["error"] = str(e)[:300]
                    result["rows"].append(row)
                    print(json.dumps(row), flush=True)
                    if not srv.alive():
                        srv.start()
                    continue
                row["wall_s"] = round(time.time() - t1, 2)
                row["audio_s"] = round(len(audio) / sr, 3)
                wav = out / "wav" / f"{c['id']}-s{seed}.wav"
                save_wav(wav, audio, sr)
                row["wav"] = str(wav)
                if asr is not None:
                    row["hyp"] = transcribe(asr, audio, sr)
                result["rows"].append(row)
                print(json.dumps({k: row.get(k) for k in ("id", "seed", "wall_s", "audio_s", "hyp")}), flush=True)
        result["alive_after"] = srv.alive()
    finally:
        srv.stop()
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


def transcribe_run(a) -> None:
    """Whisper on the CPU (int8) for every take of a run that has no transcript yet: kept off the shared GPU."""
    import soundfile as sf

    path = Path(a.run) / "result.json"
    res = json.loads(path.read_text(encoding="utf-8"))
    asr = whisper_model("int8", "cpu")
    for r in res["rows"]:
        if "wav" in r and not r.get("hyp"):
            x, sr = sf.read(r["wav"], dtype="float32")
            r["hyp"] = transcribe(asr, x, sr)
            print(r["id"], r["seed"], r["hyp"], flush=True)
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")


# ---- analysis (CPU) -------------------------------------------------------------------------------------------

FRAME = 0.02


def frames_db(x, sr):
    import numpy as np

    n = int(FRAME * sr)
    k = len(x) // n
    if k == 0:
        return np.array([-120.0])
    f = x[: k * n].reshape(k, n)
    return 10 * np.log10(np.mean(f * f, axis=1) + 1e-12)


def measure(path: str) -> dict:
    import librosa
    import numpy as np
    import soundfile as sf

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    db = frames_db(x, sr)
    gate = db.max() - 35.0
    voiced = db > gate
    idx = np.flatnonzero(voiced)
    first, last = (idx[0], idx[-1]) if idx.size else (0, len(db) - 1)
    longest = cur = 0
    for v in voiced[first:last + 1]:
        cur = 0 if v else cur + 1
        longest = max(longest, cur)
    lin = 10 ** (db[voiced] / 10) if idx.size else np.array([1e-12])
    y = librosa.resample(x, orig_sr=sr, target_sr=16000)
    f0, vflag, _ = librosa.pyin(y, fmin=60, fmax=500, sr=16000, frame_length=1024)
    f0v = f0[vflag & ~np.isnan(f0)] if f0 is not None else np.array([])
    half = len(f0) // 2 if f0 is not None else 0

    def med(a):
        a = a[~np.isnan(a)]
        return round(float(np.median(a)), 1) if a.size else None

    halves_db = [10 * np.log10(np.mean(10 ** (d[d > gate] / 10)) + 1e-12) if (d > gate).any() else None
                 for d in (db[: len(db) // 2], db[len(db) // 2:])]
    return {"dur_s": round(len(x) / sr, 3), "speech_s": round((last - first + 1) * FRAME, 3),
            "voiced_db": round(float(10 * np.log10(lin.mean())), 2), "peak_db": round(float(db.max()), 2),
            "longest_pause_s": round(longest * FRAME, 3), "lead_s": round(first * FRAME, 3),
            "f0_med": round(float(np.median(f0v)), 1) if f0v.size else None,
            "f0_first_half": med(f0[:half]) if f0 is not None else None,
            "f0_second_half": med(f0[half:]) if f0 is not None else None,
            "db_first_half": round(float(halves_db[0]), 2) if halves_db[0] is not None else None,
            "db_second_half": round(float(halves_db[1]), 2) if halves_db[1] is not None else None}


def spoken_tag_words(case: dict, hyp: str) -> list[str]:
    """Words of the tag that the recogniser heard and the plain text does not contain."""
    from folivox.qa import canonical

    ref = set(canonical(strip_tags(case["text"]), "en").split())
    heard = canonical(hyp, "en").split()
    words = set()
    for w in case.get("tag_words", []):
        words |= {h for h in heard if h.startswith(w) and h not in ref}
    return sorted(words)


def analyse(a) -> None:
    from folivox.qa import cer, score, threshold_for

    run = Path(a.run)
    res = json.loads((run / "result.json").read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in json.loads(CASES.read_text(encoding="utf-8"))["cases"]}
    rows = []
    for r in res["rows"]:
        c = cases[r["id"]]
        row = {"id": r["id"], "seed": r["seed"], "twin": c.get("twin"), "tag": c.get("tag", ""), "hyp": r.get("hyp")}
        if "error" in r:
            row["error"] = r["error"]
            rows.append(row)
            continue
        row.update(measure(r["wav"]))
        ref = strip_tags(c["text"])
        sc = score(ref, r["hyp"], r["audio_s"], "en")
        row["cer"] = round(cer(ref, r["hyp"], "en"), 3)
        row["qa_score"], row["qa_limit"] = sc, threshold_for(ref, QA_BASE, "en")
        row["qa_pass"] = sc <= row["qa_limit"]
        row["tag_read_aloud"] = spoken_tag_words(c, r["hyp"])
        rows.append(row)
        if a.samples:
            dst = Path(a.samples) / f"{r['id']}-s{r['seed']}.m4a"
            dst.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", r["wav"], "-c:a", "aac", "-b:a", "96k",
                            str(dst)], check=True)
    by = {(r["id"], r["seed"]): r for r in rows}
    for r in rows:
        tw = by.get((r["twin"], r["seed"])) if r.get("twin") else None
        if tw and "error" not in r and "error" not in tw:
            for k in ("dur_s", "speech_s", "voiced_db", "longest_pause_s", "f0_med"):
                if r.get(k) is not None and tw.get(k) is not None:
                    r["d_" + k] = round(r[k] - tw[k], 3)
    summary = {}
    for cid in dict.fromkeys(r["id"] for r in rows):
        rs = [r for r in rows if r["id"] == cid and "error" not in r]
        errs = [r["error"] for r in rows if r["id"] == cid and "error" in r]
        s = {"n": len(rs), "errors": errs, "tag": cases[cid].get("tag", ""), "twin": cases[cid].get("twin"),
             "read_aloud": sum(1 for r in rs if r["tag_read_aloud"]), "qa_pass": sum(1 for r in rs if r["qa_pass"])}
        for k in ("dur_s", "voiced_db", "longest_pause_s", "f0_med", "cer", "d_dur_s", "d_speech_s", "d_voiced_db",
                  "d_longest_pause_s", "d_f0_med", "db_first_half", "db_second_half", "f0_first_half",
                  "f0_second_half"):
            vals = [r[k] for r in rs if r.get(k) is not None]
            if vals:
                s[k] = round(statistics.median(vals), 3)
        s["hyps"] = [r["hyp"] for r in rs]
        summary[cid] = s
    (run / "analysis.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=1), encoding="utf-8")
    for cid, s in summary.items():
        print(cid, json.dumps({k: v for k, v in s.items() if k != "hyps"}), flush=True)


# ---- planner demo (CPU) ---------------------------------------------------------------------------------------

def plan_demo(_a) -> None:
    """How Folivox (this tree) turns a paragraph with an inline tag into fragments for a Fish engine."""
    from folivox.book import Block, BlockKind, Chapter
    from folivox.markup import Markup
    from folivox.text.chunk import ChunkOptions, MarkupContext, plan_chapter

    text = "Alice opened the door, and there, to her great surprise, stood the White Rabbit with a pair of gloves."
    at = text.index("stood")
    cases = {"no markup": None,
             "delivery tag on the paragraph (span at 0)": ("span", 0),
             "inline mark mid-sentence": ("mark", at)}
    for name, how in cases.items():
        mk = Markup()
        if how and how[0] == "span":
            mk.assign(0, 0, 0, len(text), 0, ("whispering",))
        elif how:
            mk.add_mark(0, 0, how[1], "emphasis")
        ch = Chapter(title="", blocks=[Block(BlockKind.PARAGRAPH, text)])
        chunks = plan_chapter(ch, ChunkOptions(lang="en", local_engine=False, speak_headings=False),
                              MarkupContext(mk, 0, True))
        print(f"== {name}: {len(chunks)} fragment(s)")
        for c in chunks:
            print(f"   tts={c.text!r} pause_after={c.pause_after} qa_text={c.source!r}")
    from folivox.lang import get

    for raw in ("[Illustration: Alice and the Rabbit] Alice sat down.", "He paused [sic] and went on.",
                "See the note [1] below.", "She said <strong>no</strong>."):
        print(f"normalise(en) {raw!r} -> {get('en').normalize(raw)!r}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("--engine", required=True, choices=sorted(MODELS))
    s.add_argument("--out", required=True)
    s.add_argument("--server", default=DEFAULT_SERVER)
    s.add_argument("--seeds", default="7,11,13")
    s.add_argument("--only", default="")
    s.add_argument("--backend", default="cuda", help="cpu runs without the GPU (CosyVoice 3 is quick enough on 8 cores)")
    s.add_argument("--threads", type=int, default=0)
    s.add_argument("--whisper", default="none", help="float16 keeps Whisper on the GPU; none: run transcribe later")
    s.add_argument("--timeout", type=float, default=600)
    an = sub.add_parser("analyse")
    an.add_argument("--run", required=True)
    an.add_argument("--samples", default="")
    t = sub.add_parser("transcribe")
    t.add_argument("--run", required=True)
    sub.add_parser("plan-demo")
    a = p.parse_args()
    {"synth": synth, "transcribe": transcribe_run, "analyse": analyse, "plan-demo": plan_demo}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
