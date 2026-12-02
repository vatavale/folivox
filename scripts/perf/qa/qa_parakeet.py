"""Parakeet TDT 0.6B v3 (audio.cpp) as the QA recogniser: speed and verdict agreement with Whisper.

perf-qa, 2026-12-01.

Runs inside the perf-qa sandbox on the take set qa_takes.py builds. It starts audiocpp_server with one parakeet_tdt
model (the audio.cpp-gguf package, downloaded into the sandbox, never into /data), sends every take after Folivox's
postprocess as a 16 kHz WAV to /v1/audio/transcriptions, scores the text with folivox.qa.score and compares the
verdicts with a qa_bench.py run's "base" variant (Whisper large-v3-turbo as the studio runs it).

    python /perf/qa_parakeet.py --set /sb/evalset --whisper /sb/qa/matrix1/results.json --out /sb/qa/parakeet \
        --gguf /sb/models/audiocpp-gguf/Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-f16.gguf [--repeats 3]
"""
from __future__ import annotations

import argparse
import io
import json
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qa_bench import LEVELS, gpu_used, load_takes, verdicts  # noqa: E402

SERVER = Path("/data/share/folivox/native/bin/v0.9.4-ubuntu-x64-cuda12.8/audiocpp_server")


def start(gguf: str, log: Path):
    from folivox.tts import native, native_setup

    port = native.free_port()
    tmp = Path(tempfile.mkdtemp(prefix="pk-"))
    cfg = {"host": "127.0.0.1", "port": port, "backend": "cuda", "lazy_load": False, "max_loaded_models": 1,
           "models": [{"id": "parakeet_tdt", "family": "parakeet_tdt", "path": gguf, "task": "asr",
                       "mode": "offline", "session_options": {}}]}
    (tmp / "server.json").write_text(json.dumps(cfg))
    out = log.open("ab")
    proc = subprocess.Popen([str(SERVER), "--config", str(tmp / "server.json"), "--no-ui", "--log", "--log-file",
                             str(log)], stdout=out, stderr=out, cwd=str(tmp), env=native_setup.server_env(SERVER))
    for _ in range(1200):  # up to 10 min to load
        if proc.poll() is not None:
            raise SystemExit(f"server exited {proc.returncode}: {log.read_text()[-2000:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                data = json.loads(r.read()).get("data") or []
            if data and all(m.get("loaded", True) for m in data):
                return proc, port
        except OSError:
            pass
        time.sleep(0.5)
    # left running: a CUDA process is never killed mid-work (resume-rules-after-reboot.md); report it instead
    raise SystemExit(f"server pid {proc.pid} did not load in 10 min; left running")


def transcribe(port: int, t) -> str:
    from folivox.qa.asr import _multipart, _resample

    if t["dur"] <= 0.05:
        return ""
    buf = io.BytesIO()
    sf.write(buf, _resample(t["audio"], t["sr"]), 16000, format="WAV", subtype="PCM_16")
    body, ctype = _multipart({"model": "parakeet_tdt", "response_format": "json"}, ("file", "take.wav", buf.getvalue()))
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=body, method="POST",
                                 headers={"Content-Type": ctype})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["text"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--whisper", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    takes = load_takes(Path(a.set))
    wh = json.loads(Path(a.whisper).read_text())["variants"]["base"]["passes"][0]["rows"]
    before = gpu_used()
    t0 = time.perf_counter()
    proc, port = start(a.gguf, out / "server.log")
    res = {"gguf": a.gguf, "load_s": round(time.perf_counter() - t0, 2), "passes": []}
    hung = False
    try:
        for t in takes[:3]:
            transcribe(port, t)
        res["gpu_used_delta_mib"] = gpu_used() - before
        for rep in range(a.repeats):
            rows = {}
            for t in takes:
                t1 = time.perf_counter()
                hyp = transcribe(port, t)
                dt = time.perf_counter() - t1
                sc, v = verdicts(t, hyp)
                rows[t["id"]] = {"s": round(dt, 4), "hyp": hyp, "score": sc, "v": v}
            res["passes"].append(rows)
            print(json.dumps({"rep": rep, "pass_s": round(sum(r["s"] for r in rows.values()), 2)}), flush=True)
    except OSError:  # a request timed out or the server went away: leave the server alone, report
        hung = True
        raise
    finally:
        if not hung:  # idle now: no request in flight
            proc.terminate()
            proc.wait(60)
    ids = [t["id"] for t in takes]
    p0 = res["passes"][0]
    per_pass = [statistics.median(p[i]["s"] for i in ids) for p in res["passes"]]
    whisper_med = statistics.median(wh[i]["s"] for i in ids)
    dis = {lvl: [{"id": i, "kind": next(t["kind"] for t in takes if t["id"] == i), "whisper": wh[i]["score"],
                  "parakeet": p0[i]["score"], "hyp": p0[i]["hyp"][:120], "whisper_hyp": wh[i]["hyp"][:120]}
                 for i in ids if p0[i]["v"][lvl] != wh[i]["v"][lvl]] for lvl in LEVELS}
    caught = {lvl: f"{sum(1 for t in takes if t['expect'] == 'fail' and not p0[t['id']]['v'][lvl])}"
                   f"/{sum(1 for t in takes if t['expect'] == 'fail')}" for lvl in LEVELS}
    falsefail = {lvl: [t["id"] for t in takes if t["expect"] == "pass" and not p0[t["id"]]["v"][lvl]] for lvl in LEVELS}
    res["summary"] = {"median_take_s": round(statistics.median(per_pass), 4), "per_pass_median": per_pass,
                      "whisper_base_median_take_s": round(whisper_med, 4), "disagreements": dis,
                      "bad_takes_caught": caught, "good_takes_failed": falsefail,
                      "load_s": res["load_s"], "gpu_used_delta_mib": res.get("gpu_used_delta_mib")}
    (out / f"parakeet-{Path(a.gguf).stem}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("SUMMARY " + json.dumps(res["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
