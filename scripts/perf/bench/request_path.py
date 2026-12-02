"""Per-fragment request path trace (2026-12-01, perf-request-path): where one fragment's time goes between Folivox
and the audio.cpp server, and how real-time factor follows fragment length.

Runs inside a sandbox container started from ghcr.io/vatavale/folivox:cuda with this checkout on PYTHONPATH, the studio's data
volume read-only at /data and a writable folder at /sb. It drives the production engine classes
(NativeCosyVoiceEngine, FishS2Engine) and then the production per-fragment steps of pipeline.synthesize_pending:
postprocess, audio.save (FLAC and fsync) and Journal.record (SQLite). Each stage is timed; the server's [TIMING]
lines give the server's own share of every request.

    python request_path.py trace --engine cosyvoice3 --out /sb/out/cv-trace [--repeats 3] [--qa]
    python request_path.py trace --engine fish-s2 --out /sb/out/s2-trace --ids L300-1,L300-2
    python request_path.py qa --takes /sb/out/cv-trace --out /sb/out/cv-trace     (Whisper on saved takes)
    python request_path.py merge --inputs /sb/out/s2-r0 /sb/out/s2-r1 --out /sb/out/s2     (one summary)

Flags:
  --engine     cosyvoice3 | fish-s2
  --repeats    passes over the fragment set (default 3); pass k uses seed attempt k, as a k-th take would
  --rep-start  number of the first pass (default 0): split a long matrix into several runs of one pass each
  --ids        comma-separated fragment ids (default: all of request_path_fragments.json)
  --limits     only the cuts at these fragment limits (default: all five), e.g. 100,600
  --qa         load the render's speech recogniser before the engine, as a render does, and check every take
  --speed      reading speed passed to the engine (1.0 = Folivox's default; CosyVoice runs ffmpeg atempo otherwise)
  --opt K=V    an extra session option for the server (repeatable; Fish builds only), e.g.
               fish_audio.reference_cache_slots=4
  --voices N   alternate N reference voices fragment by fragment (made from the reference voice by small gain changes,
               so their samples differ); shows what a multi-speaker book costs when the server's reference cache is
               too small

Environment (set by the container): FOLIVOX_NATIVE_DIR (server log, refs, registry: inside /sb),
FOLIVOX_NATIVE_SERVER (a copy of the release binary), FOLIVOX_NATIVE_MODEL (the CosyVoice GGUF).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
import urllib.request
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAGMENTS = HERE / "request_path_fragments.json"
VOICE_DIR = Path(os.environ.get("FOLIVOX_PERF_VOICE", "/data/share/folivox/voices/bench"))  # voice.flac + meta.json
TIMING = re.compile(r"^\[TIMING ts=\S+\] (\S+) (\S+)\s*$")


class Clock:
    """Wall time per named stage of the current fragment."""

    def __init__(self):
        self.cur: dict[str, float] = {}

    def add(self, name: str, seconds: float) -> None:
        self.cur[name] = self.cur.get(name, 0.0) + seconds

    def take(self) -> dict[str, float]:
        out, self.cur = self.cur, {}
        return out


CLOCK = Clock()


def no_request_timeout() -> None:
    """A benchmark never stops a server in the middle of a request (2026-12-01 rule after the WSL GPU incident): the
    production per-request limit (base.synth_timeout) kills the server, so here it is two hours. A stalled request
    shows up as an outlier row instead."""
    from folivox.tts import fish, native

    def two_hours(chars: int) -> float:
        return 7200.0

    fish.synth_timeout = native.synth_timeout = two_hours


def stop_requested() -> bool:
    """Touch /sb/STOP to end a pass cleanly between two requests (the server is idle then and is closed normally)."""
    return Path("/sb/STOP").exists()


def instrument() -> None:
    """Time the HTTP exchange (send to headers, body read) and the WAV decode inside native.speech_request."""
    from folivox.tts import native

    real_urlopen = urllib.request.urlopen

    def urlopen(req, *a, **kw):
        t0 = time.perf_counter()
        r = real_urlopen(req, *a, **kw)
        CLOCK.add("http_until_headers", time.perf_counter() - t0)
        real_read = r.read

        def read(*ra):
            t1 = time.perf_counter()
            data = real_read(*ra)
            CLOCK.add("http_body_read", time.perf_counter() - t1)
            return data

        r.read = read
        return r

    urllib.request.urlopen = urlopen
    real_decode = native.decode_wav

    def decode_wav(data):
        t0 = time.perf_counter()
        out = real_decode(data)
        CLOCK.add("decode_wav", time.perf_counter() - t0)
        CLOCK.add("response_bytes", float(len(data)))
        return out

    native.decode_wav = decode_wav
    real_speed = native.change_speed

    def change_speed(audio, sr, speed):
        t0 = time.perf_counter()
        out = real_speed(audio, sr, speed)
        CLOCK.add("change_speed", time.perf_counter() - t0)
        return out

    native.change_speed = change_speed


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


class LogReader:
    """The [TIMING] lines the server wrote since the last call, summed per key (Fish logs one set per text chunk)."""

    def __init__(self, path: Path):
        self.path = path
        self.pos = path.stat().st_size if path.exists() else 0

    def read(self) -> dict:
        if not self.path.exists():
            return {}
        with self.path.open("rb") as f:
            f.seek(self.pos)
            data = f.read()
            self.pos = f.tell()
        out: dict = {}
        for line in data.decode("utf-8", "replace").splitlines():
            m = TIMING.match(line)
            if m:
                v = parse_value(m.group(2))
                if isinstance(v, (int, float)):
                    out[m.group(1)] = out.get(m.group(1), 0) + v
        return out


def load_fragments(ids: str | None, limits: str | None = None) -> list[dict]:
    frags = json.loads(FRAGMENTS.read_text(encoding="utf-8"))["fragments"]
    if ids:
        want = ids.split(",")
        frags = [f for f in frags if f["id"] in want]
    if limits:
        keep = {int(x) for x in limits.split(",")}
        frags = [f for f in frags if f["limit"] in keep]
    return frags


def bench_voice():
    from folivox.tts.voice import Voice

    meta = json.loads((VOICE_DIR / "meta.json").read_text(encoding="utf-8"))
    return Voice(VOICE_DIR / "voice.flac", meta["transcript"], 0.0)


def voice_variants(voice, n: int, folder: Path):
    """n voices whose samples differ (gain steps of 0.5 dB), same transcript: distinct reference-cache entries."""
    import soundfile as sf

    from folivox.tts.voice import Voice

    if n <= 1:
        return [voice]
    audio, sr = sf.read(str(voice.wav), dtype="float32")
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for k in range(n):
        p = folder / f"variant-{k}.flac"
        sf.write(str(p), audio * (10 ** (-0.5 * k / 20)), sr)
        out.append(Voice(p, voice.transcript, voice.duration))  # its id hashes the new sample
    return out


def make_engine(name: str, opts: list[str]):
    from folivox.tts import fish
    from folivox.tts.native import NativeCosyVoiceEngine

    if name == "cosyvoice3":
        return NativeCosyVoiceEngine(weights="q8_0", weight_type="f16")
    if opts:  # extra session options for the Fish server (the spec is a frozen dataclass)
        if not hasattr(fish, "native_spec"):
            raise SystemExit("--opt needs a Folivox whose fish module has native_spec")
        real = fish.native_spec

        def spec_with(build):
            s = real(build)
            extra = {k: parse_value(v) for k, _, v in (o.partition("=") for o in opts)}  # overrides Folivox's own
            return type(s)(**{**s.__dict__, "options": tuple(sorted({**dict(s.options), **extra}.items()))})

        fish.native_spec = spec_with
    return fish.FishS2Engine(build="auto", runtime="native")


def fit(xs: list[float], ys: list[float]) -> dict:
    """Least squares y = a + b x."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx if sxx else 0.0
    return {"intercept": round(my - b * mx, 4), "slope": round(b, 6)}


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 4) if xs else None


def trace(a) -> None:
    from folivox.audio import postprocess, save
    from folivox.journal import Journal, Take, chunk_key
    from folivox.qa import score, threshold_for
    from folivox.tts import native_setup

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    instrument()
    no_request_timeout()
    frags = load_fragments(a.ids, a.limits)
    voice = bench_voice()
    voices = voice_variants(voice, a.voices, out / "voices")
    asr = None
    result: dict = {"engine": a.engine, "repeats": a.repeats, "qa": a.qa, "speed": a.speed, "opts": a.opt,
                    "voices": a.voices, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if a.qa:
        from folivox.qa.asr import ASR_PROVIDERS

        t0 = time.perf_counter()
        asr = ASR_PROVIDERS.create("auto", language="en")
        result["asr_load_s"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    engine = make_engine(a.engine, a.opt)
    if hasattr(engine, "start"):
        engine.start(voice)
    result["engine_load_s"] = round(time.perf_counter() - t0, 2)
    result["device"] = engine.device
    if not engine.device.endswith("cuda"):
        engine.close()
        raise SystemExit(f"the server runs on {engine.device}, not CUDA: name the binary folder as a release is "
                         "named (v0.9.4-ubuntu-x64-cuda12.8) so Folivox sees its backend")
    log = LogReader(native_setup.log_file())
    journal = Journal(out / "work")
    settings = f"trace|{a.engine}"
    rows = []
    try:
        engine.synthesize_audio("Tortoise.", voice, 1, a.speed)  # the render's first request carries the warm-up
        warm = log.read()
        result["warmup_server"] = warm
        CLOCK.take()
        for rep in range(a.rep_start, a.rep_start + a.repeats):
            for i, f in enumerate(frags):
                if stop_requested():
                    result["stopped_early"] = True
                    break
                v = voices[i % len(voices)]
                key = chunk_key(f["text"], v.id, settings)
                seed = zlib.crc32(key.encode()) + rep * 7919  # pipeline._seed(key, attempt)
                t0 = time.perf_counter()
                audio, _ = engine.synthesize_audio(f["text"], v, seed, a.speed)
                t1 = time.perf_counter()
                sr = engine.sample_rate
                audio = postprocess(audio, sr)
                t2 = time.perf_counter()
                hyp = sc = None
                if asr is not None:
                    hyp = asr.transcribe(audio, sr)
                    sc = score(f["text"], hyp, len(audio) / sr, "en")
                t3 = time.perf_counter()
                save(journal.audio_path(f"{key}-{rep}"), audio, sr)
                t4 = time.perf_counter()
                journal.record(Take(f"{key}-{rep}", len(audio) / sr, sc, hyp, 1, t4 - t0))
                t5 = time.perf_counter()
                st = CLOCK.take()
                server = log.read()
                row = {"t_utc": time.strftime("%H:%M:%S", time.gmtime()), "rep": rep, "id": f["id"],
                       "chars": len(f["text"]), "voice": v.id, "seed": seed,
                       "audio_s": round(len(audio) / sr, 3), "engine_s": t1 - t0, "postprocess_s": t2 - t1,
                       "qa_s": (t3 - t2) if asr is not None else None, "save_s": t4 - t3, "journal_s": t5 - t4,
                       "total_s": t5 - t0, **{k + "_s" if k != "response_bytes" else k: v_ for k, v_ in st.items()},
                       "server": server}
                ms = server.get("session.wall_ms")
                http = st.get("http_until_headers", 0) + st.get("http_body_read", 0)
                row["server_s"] = ms / 1000 if ms is not None else None
                row["http_overhead_s"] = (http - ms / 1000) if ms is not None else None
                if asr is not None:
                    row["score"], row["limit"] = sc, threshold_for(f["text"], 0.10, "en")
                    row["hyp"] = hyp
                rows.append(row)
                (out / "takes").mkdir(exist_ok=True)
                import soundfile as sf

                sf.write(str(out / "takes" / f"{f['id']}-r{rep}.wav"), audio, sr, subtype="PCM_16")
                print(json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()
                                  if k not in ("server", "hyp")}), flush=True)
    finally:
        engine.close()
        journal.close()
    result["rows"] = rows
    result["summary"] = summarise(rows)
    (out / "trace.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("SUMMARY " + json.dumps(result["summary"]), flush=True)


STAGES = ("total_s", "engine_s", "server_s", "http_overhead_s", "http_until_headers_s", "http_body_read_s",
          "decode_wav_s", "change_speed_s", "postprocess_s", "qa_s", "save_s", "journal_s")


def summarise(rows: list[dict]) -> dict:
    out: dict = {"per_fragment_median": {k: med([r.get(k) for r in rows]) for k in STAGES}}
    per_limit = {}
    for lim in sorted({r["id"].split("-")[1] for r in rows if r["id"].startswith("P")}, key=lambda s: int(s[1:])):
        rs = [r for r in rows if r["id"].split("-")[1] == lim]
        passes = sorted({r["rep"] for r in rs})

        def per_pass(key, rs=rs, passes=passes):
            return [sum(r[key] or 0 for r in rs if r["rep"] == p) for p in passes]

        chars, audio = per_pass("chars"), per_pass("audio_s")
        tot, srv = per_pass("total_s"), per_pass("server_s")
        per_limit[int(lim[1:])] = {
            "fragments_per_pass": len(rs) // len(passes), "chars_per_pass": chars[0],
            "total_s_per_pass": [round(x, 2) for x in tot], "total_s_median": med(tot),
            "server_s_median": med(srv), "audio_s_median": med(audio),
            "s_per_1000_chars": med([1000 * t / c for t, c in zip(tot, chars, strict=True)]),
            "server_s_per_1000_chars": med([1000 * t / c for t, c in zip(srv, chars, strict=True)]),
            "rtf_median": med([t / au for t, au in zip(tot, audio, strict=True)])}
        if any(r.get("score") is not None for r in rs):
            per_limit[int(lim[1:])]["qa_pass"] = f"{sum(r['score'] <= r['limit'] for r in rs)}/{len(rs)}"
            per_limit[int(lim[1:])]["qa_s_median_per_pass"] = med(per_pass("qa_s"))
    out["per_limit"] = per_limit
    out["fit_total_vs_chars"] = fit([r["chars"] for r in rows], [r["total_s"] for r in rows])
    out["fit_total_vs_audio"] = fit([r["audio_s"] for r in rows], [r["total_s"] for r in rows])
    srv = [r for r in rows if r["server_s"] is not None]
    if srv:
        out["fit_server_vs_audio"] = fit([r["audio_s"] for r in srv], [r["server_s"] for r in srv])
        out["fit_server_vs_chars"] = fit([r["chars"] for r in srv], [r["server_s"] for r in srv])
        keys = sorted({k for r in srv for k in r["server"] if k.endswith("_ms")})
        out["server_ms_median"] = {k: med([r["server"].get(k) for r in srv]) for k in keys}
    return out


def qa(a) -> None:
    """Whisper (the render's own recogniser and score) on the takes a trace saved, without the engine loaded."""
    import soundfile as sf

    from folivox.qa import score, threshold_for
    from folivox.qa.asr import ASR_PROVIDERS

    src = Path(a.takes)
    data = json.loads((src / "trace.json").read_text(encoding="utf-8"))
    texts = {f["id"]: f["text"] for f in json.loads(FRAGMENTS.read_text(encoding="utf-8"))["fragments"]}
    asr = ASR_PROVIDERS.create("auto", language="en")
    for r in data["rows"]:
        audio, sr = sf.read(str(src / "takes" / f"{r['id']}-r{r['rep']}.wav"), dtype="float32")
        t0 = time.perf_counter()
        hyp = asr.transcribe(audio, sr)
        r["qa_s"] = time.perf_counter() - t0
        r["hyp"], r["score"] = hyp, score(texts[r["id"]], hyp, len(audio) / sr, "en")
        r["limit"] = threshold_for(texts[r["id"]], 0.10, "en")
        print(json.dumps({"id": r["id"], "rep": r["rep"], "score": round(r["score"], 3), "limit": r["limit"]}),
              flush=True)
    data["summary"] = summarise(data["rows"])
    (Path(a.out) / "trace.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print("SUMMARY " + json.dumps(data["summary"]["per_limit"]), flush=True)


def merge(a) -> None:
    """One summary over several traces (passes run separately to keep each GPU turn short)."""
    parts = [json.loads((Path(p) / "trace.json").read_text(encoding="utf-8")) for p in a.inputs]
    data = {**parts[0], "rows": [r for p in parts for r in p["rows"]], "merged_from": a.inputs}
    data["summary"] = summarise(data["rows"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "trace.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print("SUMMARY " + json.dumps(data["summary"]), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--engine", required=True, choices=["cosyvoice3", "fish-s2"])
    t.add_argument("--out", required=True)
    t.add_argument("--repeats", type=int, default=3)
    t.add_argument("--rep-start", type=int, default=0, help="first pass number (seed attempt), to split passes "
                   "across runs")
    t.add_argument("--ids")
    t.add_argument("--limits", help="only the cuts at these fragment limits, e.g. 100,600")
    t.add_argument("--qa", action="store_true")
    t.add_argument("--speed", type=float, default=1.0)
    t.add_argument("--opt", action="append", default=[])
    t.add_argument("--voices", type=int, default=1)
    q = sub.add_parser("qa")
    q.add_argument("--takes", required=True)
    q.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--inputs", nargs="+", required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    {"trace": trace, "qa": qa, "merge": merge}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
