"""Phase 1 bench (2026-12-01): time one audio.cpp engine on the fixed Aesop fragment set, inside a sandbox container.

Runs with the image's Python (/opt/folivox/bin/python) inside a container started from ghcr.io/vatavale/folivox:cuda, with the
studio's data volume mounted read-only at /data. It starts one audiocpp_server the way Folivox does (native.Server and
a Spec), sends a warm-up clip, then the fragment set --repeats times, and writes result.json and the takes of the
first pass to --out. Nothing is written under /data: FOLIVOX_NATIVE_DIR points the server log, the reference cache
and the server registry at --out.

    python bench_native.py --engine cosyvoice3 --out /sb/results/cv-f16 [--weight-type f16]
    python bench_native.py --engine fish-drama3 --out /sb/results/d3-l28 --opt fish_drama3.cpu_expert_layers=28 \
        --threads 12 --whisper float16 --subset drama3
    python bench_native.py --engine fish-s2 --out ... --env GGML_CUDA_GRAPH_OPT=1 --server /sb/native/bin/v0.9.7/...
    python bench_native.py qa --takes /sb/results/cv-f16/wav --compute-type int8_float16 --out ...   (Whisper only)

Flags:
  --engine         cosyvoice3 | fish-s2 | fish-drama3
  --server         audiocpp_server to run (default: the sandbox copy of v0.9.4)
  --opt K=V        an extra session option (repeatable); Drama 3's cpu_expert_layers defaults to what Folivox picks
  --weight-type    CosyVoice weight_type (f16 = Folivox's default, q8_0, native, bf16)
  --threads N      --threads for the server (default FOLIVOX_NATIVE_THREADS)
  --env K=V        environment for the server only (repeatable), e.g. GGML_CUDA_GRAPH_OPT=1
  --whisper CT     none | float16 | int8_float16: keep faster-whisper large-v3-turbo resident on the GPU (loaded before
                   the server, as a render does) and check every take after it is made, as a render does
  --subset NAME    use a named subset of the fragments (drama3: three fragments)
  --repeats N      passes over the set (default 3); the warm-up clip is not counted
  --wrap CMD       prefix for the server command, e.g. an nsys command line (shell-split)
  --max-fragments  only the first N fragments of the set (for nsys)
  --budget S       stop at a pass boundary when another pass (as long as the last) would end past S seconds of
                   requests; the passes done are written as usual (the driver tops up in a later lock turn)
  --stop-file P    if P exists before a request, stop between requests (server idle), write no result, exit 3
  --timeout S      per-request HTTP timeout; 0 (default) waits forever, since a timeout stops the server mid-request
                   and killing a CUDA process mid-call is what the 2026-12-01 resume rules forbid on WSL
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAGMENTS = HERE / "aesop_fragments.json"
DEFAULT_SERVER = "/sb/native/bin/v0.9.4/audiocpp_server"
VOICE_DIR = Path(os.environ.get("FOLIVOX_PERF_VOICE", "/data/share/folivox/voices/bench"))  # voice.flac + meta.json
MODELS = {"fish-s2": "/data/share/folivox/engines/s2pro-native-q8/weights/Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf",
          "fish-drama3": "/data/share/folivox/engines/drama3-native-q3/weights/drama-3-backbone-8bit-experts-Q3_K_S.gguf",
          "cosyvoice3": "/data/share/folivox/native/models/CosyVoice3-GGUF/cosyvoice3-q8_0.gguf"}
FAMILY = {"fish-s2": "fish_audio", "fish-drama3": "fish_drama3", "cosyvoice3": "cosyvoice3"}
WHISPER_GLOB = "/data/cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/*"
TIMING = re.compile(r"^\[TIMING ts=\S+\] (\S+) (\S+)\s*$")
QA_BASE = 0.10  # Folivox's "standard" QA level


_NVML = None



def speech(srv, family: str, text: str, ref, ref_text: str, seed: int, timeout: float):
    """One speech request, the way this Folivox sends it (native.speech_request where it exists, else Server.speech,
    which sends the same body for the server's own family)."""
    from folivox.tts import native

    if hasattr(native, "speech_request"):
        return native.speech_request(srv.port, family, text, ref, ref_text, seed, timeout)
    return srv.speech(text, ref, ref_text, seed, timeout)

def gpu_mib() -> int:
    """GPU memory used, from NVML inside this process: polling nvidia-smi starts a GPU process on the Windows side
    for every sample, and thousands of them may have broken the WSL GPU bridge on 2026-12-01."""
    import ctypes

    global _NVML
    if _NVML is None:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        lib.nvmlInit_v2()
        h = ctypes.c_void_p()
        lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h))
        _NVML = (lib, h)
    lib, h = _NVML

    class Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]
    m = Mem()
    if lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)) != 0:
        raise RuntimeError("nvmlDeviceGetMemoryInfo failed")
    return int(m.used // 2**20)


def proc_jiffies(pid: int | None) -> int | None:
    """utime+stime of a process and its reaped children (jiffies), or None."""
    if not pid:
        return None
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return sum(int(x) for x in f[11:15])
    except (OSError, IndexError, ValueError):
        return None


def cpu_times() -> tuple[int, int]:
    """(total, idle+iowait) jiffies over all CPUs, from /proc/stat (the host's, inside a container)."""
    f = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
    return sum(f), f[3] + f[4]


class VramWatch:
    """Reads GPU memory through NVML every 2 s; mark(name) starts a new phase, and each phase keeps its peak."""

    def __init__(self):
        self.phase, self.peaks, self.samples = "idle", {}, []
        self.pid = None  # the server's pid, once started: its CPU share is sampled too
        self._stop = threading.Event()
        self.t0 = time.time()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        prev, prev_p = cpu_times(), proc_jiffies(self.pid)
        while not self._stop.is_set():
            try:
                v = gpu_mib()
            except Exception:  # noqa: BLE001
                v = None
            try:
                cur, cur_p = cpu_times(), proc_jiffies(self.pid)
                dt = max(1, cur[0] - prev[0])
                busy = round(100 * (1 - (cur[1] - prev[1]) / dt), 1)  # whole machine, all CPUs
                own = (round(100 * max(0, cur_p - prev_p) / dt, 1)
                       if cur_p is not None and prev_p is not None else 0.0)
                prev, prev_p = cur, cur_p
            except Exception:  # noqa: BLE001
                busy, own = None, None
            if v is not None:
                self.peaks[self.phase] = max(self.peaks.get(self.phase, 0), v)
                self.samples.append((round(time.time() - self.t0, 2), self.phase, v, busy, own))
            self._stop.wait(2.0)

    def cpu_busy_since(self, t_abs: float) -> dict | None:
        """Mean machine CPU busy % (all CPUs = 100) since t_abs (epoch s): total, the server's share, and the rest."""
        xs = [s for s in self.samples if s[0] >= t_abs - self.t0 and len(s) > 4 and s[3] is not None]
        if not xs:
            return None
        tot, own = sum(s[3] for s in xs) / len(xs), sum(s[4] for s in xs) / len(xs)
        return {"total": round(tot, 1), "server": round(own, 1), "others": round(max(0.0, tot - own), 1)}

    def mark(self, phase: str):
        self.phase = phase

    def stop(self):
        self._stop.set()
        self._t.join(2)


def parse_value(v: str):
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


class LogReader:
    """Reads the [TIMING] lines the server wrote since the last call: one dict per request (keys ending in _ms summed
    across a request's text chunks; other numbers keep their last value)."""

    def __init__(self, path: Path):
        self.path, self.pos = path, 0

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
            if not m:
                continue
            k, v = m.group(1), parse_value(m.group(2))
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            if k.endswith("_ms") or k.endswith("frames") or k.endswith("_count") or k.endswith("rows"):
                out[k] = out.get(k, 0) + v
            else:
                out[k] = v
        return out


def whisper_model(compute_type: str):
    import glob

    import torch  # noqa: F401  (loads the pip CUDA libraries, libcublas included, as a render does before Whisper)
    from faster_whisper import WhisperModel

    path = sorted(glob.glob(WHISPER_GLOB))[-1]
    return WhisperModel(path, device="cuda", compute_type=compute_type)


def transcribe(model, audio, sr: int) -> str:
    from folivox.qa.asr import _resample

    segs, _ = model.transcribe(_resample(audio, sr), language="en", beam_size=1, condition_on_previous_text=False,
                               initial_prompt=None, vad_filter=False)
    return " ".join(s.text.strip() for s in segs).strip()


def qa_score(text: str, hyp: str, dur: float):
    from folivox.qa import score, threshold_for

    sc = score(text, hyp, dur, "en")
    lim = threshold_for(text, QA_BASE, "en")
    return sc, lim, sc <= lim


def load_set(subset, max_n):
    data = json.loads(FRAGMENTS.read_text(encoding="utf-8"))
    frags = data["fragments"]
    if subset:
        ids = data["subsets"][subset]
        frags = [f for f in frags if f["id"] in ids]
    if max_n:
        frags = frags[:max_n]
    return frags, data["clip"]


def save_wav(path: Path, audio, sr: int):
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr, subtype="PCM_16")


def parse_kv(s: str):
    k, _, v = s.partition("=")
    return k, parse_value(v)


def bench(a) -> dict:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["FOLIVOX_NATIVE_DIR"] = str(out / "native")  # server log, refs and registry stay in the sandbox
    for kv in a.env:
        k, _, v = kv.partition("=")
        os.environ[k] = v  # native_setup.server_env copies os.environ into the server's environment
    from folivox.tts import fish, native, native_setup
    from folivox.tts.voice import Voice

    if a.wrap:
        prefix = shlex.split(a.wrap)
        native.server_command = lambda server: [*prefix, str(server)]
    server = Path(a.server)
    model = Path(MODELS[a.engine])
    family = FAMILY[a.engine]
    opts = dict(parse_kv(o) for o in a.opt)
    if family == "fish_drama3" and not any(k.endswith("cpu_expert_layers") for k in opts):
        opts["fish_drama3.cpu_expert_layers"] = native_setup.drama3_cpu_expert_layers(
            model.stat().st_size / 2**30, native_setup.nvidia_memory_gb())
    wt = native.WEIGHT_TYPES[a.weight_type.lower()] if family == "cosyvoice3" else "native"
    spec = native.Spec(server, model, "cuda", wt, a.threads or native.env_threads(), family=family,
                       options=tuple(sorted(opts.items())))
    meta = json.loads((VOICE_DIR / "meta.json").read_text(encoding="utf-8"))
    voice = Voice(VOICE_DIR / "voice.flac", meta["transcript"], 0.0)
    if family == "cosyvoice3":
        dst = out / "native" / "refs" / "ref-24k.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(voice.wav), "-ac", "1", "-ar", "24000",
                            "-c:a", "pcm_s16le", str(dst)], check=True)
        ref = dst
    else:
        ref = fish.to_reference_wav(voice.wav, out / "native" / "refs" / "ref-44k.wav")
    frags, clip = load_set(a.subset, a.max_fragments)

    watch = VramWatch()
    time.sleep(1.0)
    result: dict = {"label": a.label or out.name, "engine": a.engine, "server": str(server),
                    "server_version": native_setup.version_text(server).strip().splitlines()[:2],
                    "threads": spec.threads, "env": a.env, "whisper": a.whisper, "subset": a.subset,
                    "repeats": a.repeats, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "loadavg_start": os.getloadavg()}
    asr = None
    if a.whisper != "none":
        watch.mark("whisper_load")
        t0 = time.time()
        asr = whisper_model(a.whisper)
        result["whisper_load_s"] = round(time.time() - t0, 2)
        time.sleep(1.0)
    watch.mark("server_load")
    srv = native.Server(spec)
    result["session_options"] = srv.session_options()
    log = LogReader(native_setup.log_file())
    t0 = time.time()
    srv.start()
    result["load_s"] = round(time.time() - t0, 2)
    watch.pid = srv.proc.pid if srv.proc is not None else None
    if a.wrap:
        watch.pid = None  # the wrapper's pid is not the server's
    watch.mark("loaded")
    time.sleep(1.0)
    log.read()
    runs = []
    stopped = over = False
    try:
        watch.mark("warmup")
        t0 = time.time()
        speech(srv, family, clip["text"], ref, voice.transcript, 1, a.timeout)
        result["warmup_s"] = round(time.time() - t0, 2)
        log.read()
        watch.mark("requests")
        t_req = time.time()
        for rep in range(a.repeats):
            if rep and a.budget:
                spent = time.time() - t_req
                if spent + spent / rep > a.budget:
                    result["budget_stopped_after"] = rep
                    print(f"BUDGET: {rep} passes in {spent:.0f} s; another would pass {a.budget:.0f} s", flush=True)
                    break
            for f in [*frags, clip]:
                if a.stop_file and Path(a.stop_file).exists():
                    stopped = True
                    break
                if a.budget and time.time() - t_req > (1.5 if rep else 1.0) * a.budget:
                    # a slow pass: end the turn between requests and keep only the whole passes
                    result["partial_runs"] = [r for r in runs if r["rep"] == rep]
                    runs = [r for r in runs if r["rep"] != rep]
                    result["budget_stopped_after"] = rep
                    print(f"BUDGET: pass {rep} cut after {time.time() - t_req:.0f} s", flush=True)
                    over = True
                    break
                t0, ns0 = time.time(), time.time_ns()
                audio, sr = speech(srv, family, f["text"], ref, voice.transcript, 7, a.timeout)
                wall, ns1 = time.time() - t0, time.time_ns()
                timing = log.read()
                row = {"rep": rep, "id": f["id"], "chars": len(f["text"]), "wall_s": round(wall, 3),
                       "audio_s": round(len(audio) / sr, 3), "t_ns": [ns0, ns1], "timing": timing,
                       "host_cpu_busy_pct": watch.cpu_busy_since(t0)}
                if asr is not None:
                    t1 = time.time()
                    hyp = transcribe(asr, audio, sr)
                    row["qa_s"] = round(time.time() - t1, 3)
                    row["score"], row["limit"], row["pass"] = qa_score(f["text"], hyp, len(audio) / sr)
                    row["hyp"] = hyp
                if rep == 0:
                    save_wav(out / "wav" / f"{f['id']}.wav", audio, sr)
                runs.append(row)
                print(json.dumps({k: row[k] for k in row if k not in ("timing", "hyp", "t_ns")}), flush=True)
            if stopped or over:
                break
        result["alive_after"] = srv.alive()
    finally:
        watch.mark("stopping")
        if a.wrap and srv.proc is not None and srv.proc.poll() is None:
            import signal

            srv.proc.send_signal(signal.SIGINT)  # a profiler wrapper writes its report on SIGINT; give it time
            try:
                srv.proc.wait(900)
            except subprocess.TimeoutExpired:
                pass
        srv.stop()  # between requests: the server is idle here
        watch.stop()
    if over and not runs:
        print("BUDGET: not one whole pass fitted the turn; partial rows in partial.json", flush=True)
        (out / "partial.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        sys.exit(3)
    if stopped and not runs:
        print("STOPPED by the stop file, between requests; no result written", flush=True)
        sys.exit(3)
    if stopped:  # stopped by the driver (a slow turn): keep the whole passes, as a budget stop does
        last = max(r["rep"] for r in runs)
        result["partial_runs"] = [r for r in runs if r["rep"] == last and len([x for x in runs if x["rep"] == last]) < len(frags) + 1]
        runs = [r for r in runs if r not in result["partial_runs"]]
        result["stopped_by_driver"] = True
        if not runs:
            print("STOPPED by the stop file before a whole pass; partial rows only", flush=True)
            (out / "partial.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
            sys.exit(3)
    result["vram_peak_mib"] = watch.peaks
    result["vram_samples"] = watch.samples
    result["runs"] = runs
    result["summary"] = summarise(runs)
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("SUMMARY " + json.dumps({"label": result["label"], "load_s": result["load_s"], **{
        k: v for k, v in result["summary"].items() if k != "per_fragment_wall_s"}, "vram_peak_mib": watch.peaks}),
          flush=True)
    return result


def spread(xs):
    xs = sorted(xs)
    return {"median": round(statistics.median(xs), 3), "min": round(xs[0], 3), "max": round(xs[-1], 3)}


def summarise(runs: list) -> dict:
    reps = sorted({r["rep"] for r in runs})
    frag = [r for r in runs if not r["id"].startswith("c")]
    pass_wall = [sum(r["wall_s"] for r in frag if r["rep"] == k) for k in reps]
    pass_audio = [sum(r["audio_s"] for r in frag if r["rep"] == k) for k in reps]
    out = {"pass_wall_s": spread(pass_wall), "pass_audio_s": spread(pass_audio),
           "rtf": spread([w / max(au, 1e-6) for w, au in zip(pass_wall, pass_audio)]),
           "clip_wall_s": spread([r["wall_s"] for r in runs if r["id"].startswith("c")]),
           "per_fragment_wall_s": {fid: spread([r["wall_s"] for r in frag if r["id"] == fid])
                                   for fid in dict.fromkeys(r["id"] for r in frag)}}
    keys = set().union(*(r["timing"].keys() for r in frag)) if frag else set()
    stage = {}
    for k in sorted(keys):
        if k.endswith("_ms"):
            per_pass = [sum(r["timing"].get(k, 0) for r in frag if r["rep"] == p) for p in reps]
            if max(per_pass) > 0:
                stage[k] = round(statistics.median(per_pass), 1)
    out["server_ms_per_pass"] = stage
    if any("qa_s" in r for r in runs):
        out["qa_s_per_fragment"] = spread([r["qa_s"] for r in frag])
        out["qa_pass"] = round(sum(1 for r in frag if r.get("pass")) / max(1, len(frag)), 3)
    return out


def qa_only(a) -> dict:
    """Experiment d: Whisper alone on saved takes, --repeats passes, timing, VRAM and the QA verdicts."""
    import soundfile as sf

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads(FRAGMENTS.read_text(encoding="utf-8"))
    texts = {f["id"]: f["text"] for f in [*data["fragments"], data["clip"]]}
    takes = []
    for d in a.takes:
        for p in sorted(Path(d).glob("*.wav")):
            takes.append((Path(d).parent.name, p.stem, p))
    watch = VramWatch()
    time.sleep(1.0)
    watch.mark("load")
    t0 = time.time()
    model = whisper_model(a.compute_type)
    load_s = time.time() - t0
    watch.mark("transcribe")
    rows = []
    for rep in range(a.repeats):
        for src, fid, p in takes:
            audio, sr = sf.read(str(p), dtype="float32")
            t1 = time.time()
            hyp = transcribe(model, audio, sr)
            dt = time.time() - t1
            sc, lim, ok = qa_score(texts[fid], hyp, len(audio) / sr)
            rows.append({"rep": rep, "src": src, "id": fid, "qa_s": round(dt, 3), "score": sc, "limit": lim,
                         "pass": ok, "hyp": hyp, "audio_s": round(len(audio) / sr, 2)})
    watch.stop()
    timed = [r for r in rows if r["rep"] > 0] or rows  # the first pass carries CUDA warm-up
    res = {"compute_type": a.compute_type, "load_s": round(load_s, 2), "vram_peak_mib": watch.peaks, "rows": rows,
           "qa_s": spread([r["qa_s"] for r in timed]),
           "qa_s_per_audio_s": round(sum(r["qa_s"] for r in timed) / sum(r["audio_s"] for r in timed), 4),
           "pass_rate": round(sum(r["pass"] for r in rows) / len(rows), 3)}
    (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("SUMMARY " + json.dumps({k: res[k] for k in ("compute_type", "load_s", "vram_peak_mib", "qa_s",
                                                      "qa_s_per_audio_s", "pass_rate")}), flush=True)
    return res


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "qa":
        ap = argparse.ArgumentParser(prog="bench_native.py qa")
        ap.add_argument("--takes", nargs="+", required=True, help="folders of WAV takes named <fragment id>.wav")
        ap.add_argument("--compute-type", default="float16")
        ap.add_argument("--repeats", type=int, default=3)
        ap.add_argument("--out", required=True)
        ap.add_argument("--label")
        qa_only(ap.parse_args(sys.argv[2:]))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=sorted(FAMILY))
    ap.add_argument("--server", default=DEFAULT_SERVER)
    ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--weight-type", default="f16")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--whisper", default="none", choices=["none", "float16", "int8_float16"])
    ap.add_argument("--subset")
    ap.add_argument("--max-fragments", type=int)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--wrap")
    ap.add_argument("--timeout", type=float, default=0.0)
    ap.add_argument("--stop-file")
    ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--label")
    ap.add_argument("--out", required=True)
    bench(ap.parse_args())


if __name__ == "__main__":
    main()
