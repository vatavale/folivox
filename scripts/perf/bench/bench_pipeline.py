#!/usr/bin/env python3
"""Pipeline regression bench: render a fixed public-domain mini-book per engine in a sandbox container and print
where the time went (folivox.timing's stage breakdown, the median of the repeats) and the real-time factor.

Run it on the GPU host (stdlib only; it drives Docker):

    scripts/perf/bench/bench_pipeline.py                                 # CosyVoice 3, 3 repeats, QA on
    scripts/perf/bench/bench_pipeline.py --engines cosyvoice3,fish-s2 --repeats 3 --label after
    scripts/perf/bench/bench_pipeline.py --engines fish-drama3 --chapters 1 --repeats 1
    scripts/perf/bench/bench_pipeline.py --src ../folivox-base --label before   # another checkout's code, same bench
    scripts/perf/bench/bench_pipeline.py --profile                       # one extra run under py-spy (speedscope JSON)
    scripts/perf/bench/bench_pipeline.py --compare results/before.json results/after.json

What it does, per engine: renders the book --repeats times (a fresh work folder each time, so nothing is reused), each
render after the studio is idle and while it holds the shared GPU lock, given back after each render with nothing
left on the GPU, and reads each run's timings from its journal (the runs table). Results go to
<sandbox>/results/<label>.json and a table to stdout. Code that predates folivox.timing has no runs table: then only
the wall time and the journal's per-fragment times are reported.

The sandbox is a container from the studio's image (default ghcr.io/vatavale/folivox:cuda) with this checkout's src/ mounted
over the installed package, the studio's data volume read-only at /data, a writable folder at /sb, no published ports
and the GPU. Nothing is written to the studio's volumes: the native server's log, reference cache and registry go
to /sb/native (FOLIVOX_NATIVE_DIR), work and output folders to /sb/runs.

Flags:
  --engines LIST     comma-separated: cosyvoice3, fish-s2, fish-drama3 (default cosyvoice3)
  --repeats N        renders per engine (default 3)
  --chapters SPEC    chapters to render, e.g. "1" or "1-2" (default all four, ~3,000 characters)
  --qa / --no-qa     Whisper QA on each take (default on, as in the studio)
  --label NAME       results file name (default: the git commit of --src and the date)
  --src DIR          the checkout whose code runs (default: this one)
  --sandbox DIR      host folder mounted at /sb (default $FOLIVOX_PERF_DIR/perf-observe-sandbox)
  --image IMAGE      default ghcr.io/vatavale/folivox:cuda
  --container NAME   default perf-observe-<folder name of --src> (created when missing, removed with --cleanup)
  --voice DIR        a folder with voice.flac and voice.txt, inside the container (default $FOLIVOX_PERF_VOICE or /data/share/folivox/voices/bench)
  --lock FILES       the GPU locks, comma-separated, taken in this order (default
                     $FOLIVOX_PERF_DIR/perf-gpu.lock); every render
                     runs while they are held, and they are given back after each render
  --jobs-header FILE curl header file for the studio's /api/v2/jobs (never printed); unset: no studio check
  --studio NAME      the live studio container to keep clear of (default folivox)
  --profile          also record one render per engine under py-spy --nonblocking (speedscope JSON in the run
                     folder; never --native, which stops the process mid-GPU-call)
  --cleanup          remove the sandbox container at the end
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import shlex
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
BOOK = "Aesop - Fables for the Bench.txt"
IDLE = {"done", "error", "cancelled", "failed"}
ENGINES = ("cosyvoice3", "fish-s2", "fish-drama3")
VOICE = os.environ.get("FOLIVOX_PERF_VOICE", "/data/share/folivox/voices/bench")
CONFIG = """[runtime]
inference = "native"

[consent.fish-community]
version = "1.0 (2026-10-13)"
sha256 = "733a32442087acbda12ecafe8e71eb8ee5890c89b50ce7ac4ea3777faa3c823e"
accepted_at = "2026-11-18T20:51:33Z"

[consent.fish-research]
version = "2026-03-07"
sha256 = "aa7d9206e9d710590987a3636934f643529c00cd490323594e6206aaa0c32d80"
accepted_at = "2026-11-18T21:57:42Z"
"""
SMI_SHIM = """#!/bin/sh
[ -n "$FOLIVOX_SMI_LOG" ] && echo "$(date +%s.%N) $*" >> "$FOLIVOX_SMI_LOG"
exec /usr/bin/nvidia-smi "$@"
"""
ORDER = ("queue", "spawn", "setup", "asr_load", "voice", "plan", "model_load", "synth", "post", "qa", "save",
         "loudness", "encode", "mux", "deliver", "teardown", "idle")


def sh(cmd: list[str], check: bool = True, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, **kw)


def git_rev(src: Path) -> str:
    r = sh(["git", "-C", str(src), "rev-parse", "--short", "HEAD"], check=False, capture_output=True)
    dirty = sh(["git", "-C", str(src), "status", "--porcelain", "src"], check=False, capture_output=True).stdout
    return (r.stdout.strip() or "unknown") + ("-dirty" if dirty.strip() else "")


# ---- the studio guard and the GPU lock -----------------------------------------------------------------------------
# The studio's image has no ps, pgrep or pkill: processes are found by reading /proc with the image's Python.
FIND = """import os, re, signal, sys
pat, kill = re.compile(sys.argv[1]), len(sys.argv) > 2
for p in filter(str.isdigit, os.listdir("/proc")):
    try:
        cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\\0", b" ").decode(errors="replace").strip()
    except OSError:
        continue
    if int(p) != os.getpid() and cmd and pat.search(cmd):
        print(p, cmd[:120])
        if kill:
            os.kill(int(p), signal.SIGTERM)
"""


def find_procs(container: str, pattern: str, term: bool = False) -> list[str]:
    """Processes in `container` whose command line matches `pattern` ("pid cmdline"); `term`: also SIGTERM them."""
    r = sh(["docker", "exec", container, "python", "-c", FIND, pattern, *(["term"] if term else [])], check=False,
           capture_output=True)
    return [line for line in r.stdout.splitlines() if line.strip()]


def studio_busy(header: str | None, studio: str) -> str | None:
    """Why the studio is busy (a job running, its native server up), or None."""
    if header:
        r = sh(["curl", "-s", "-m", "10", "-H", "@" + header, os.environ.get("FOLIVOX_STUDIO_URL", "http://localhost:8765") + "/api/v2/jobs"], check=False,
               capture_output=True)
        try:
            jobs = json.loads(r.stdout).get("jobs", [])
        except ValueError:
            return "the studio's job list did not answer"
        live = [j.get("state") for j in jobs if j.get("state") not in IDLE]
        if live:
            return f"studio job(s) {live}"
    if find_procs(studio, "audiocpp_server"):
        return "the studio's audiocpp_server is running"
    return None


DXG_FAULTS = ("create_process failed", "did not find packet", "iospace_region failed")


def gpu_fault(dmesg: str | None = None) -> str | None:
    """Why the WSL GPU bridge looks broken (the dxg faults of the 2026-12-01 incident in the kernel log), or None.
    A non-zero count means stop all GPU work and leave the card alone: no driver, WSL or container restarts."""
    if dmesg is None:
        r = sh(["dmesg"], check=False, capture_output=True)
        if r.returncode != 0:
            return f"dmesg could not be read (exit {r.returncode}), so the GPU's health is unknown"
        dmesg = r.stdout
    hits = [line for line in dmesg.splitlines() if any(f in line for f in DXG_FAULTS)]
    return f"{len(hits)} dxg fault(s) in dmesg, the last: {hits[-1].strip()}" if hits else None


def wait_idle(header: str | None, studio: str) -> None:
    while (why := studio_busy(header, studio)) is not None:
        print(f"  waiting: {why}", file=sys.stderr, flush=True)
        time.sleep(60)




class GpuLock:
    """Every lock in `paths` (comma-separated), taken in the order given and given back in reverse. Every GPU user
    takes the shared ones in the same order (a machine-wide lock first), so none of them can deadlock."""

    def __init__(self, paths: str | None):
        self.paths = [p for p in (paths or "").split(",") if p]
        self.fds: list[int] = []

    def __enter__(self):
        t0 = time.time()
        for path in self.paths:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.fds.append(fd)
        if time.time() - t0 > 1:
            print(f"  GPU lock after {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
        return self

    def __exit__(self, *exc):
        while self.fds:
            fd = self.fds.pop()
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


# ---- the sandbox -----------------------------------------------------------------------------------------------------
def prepare(sb: Path) -> None:
    for d in ("native/logs", "native/refs", "native/servers", "config/folivox", "cache", "home", "tmp", "runs",
              "results", "tools"):
        (sb / d).mkdir(parents=True, exist_ok=True)
    for name in ("bin", "models"):  # the studio's installed engine, read-only (links resolve inside the container)
        link = sb / "native" / name
        if not link.is_symlink():
            link.symlink_to(f"/data/share/folivox/native/{name}")
    (sb / "config/folivox/config.toml").write_text(CONFIG, encoding="utf-8")
    # Every nvidia-smi a render starts goes through this shim, which logs it: on WSL each short-lived nvidia-smi
    # leaks host driver objects (microsoft/WSL#42371), so the count per render is part of what the bench reports.
    shim = sb / "tools" / "shim" / "nvidia-smi"
    shim.parent.mkdir(parents=True, exist_ok=True)
    shim.write_text(SMI_SHIM, encoding="utf-8")
    shim.chmod(0o755)


def ensure_container(name: str, image: str, sb: Path, src: Path) -> None:
    r = sh(["docker", "inspect", "-f", "{{.State.Running}}", name], check=False, capture_output=True)
    if r.stdout.strip() == "true":
        return
    if r.returncode == 0:
        sh(["docker", "rm", "-f", name], capture_output=True)
    env = {"PYTHONPATH": "/src/src", "FOLIVOX_NATIVE_DIR": "/sb/native", "XDG_CONFIG_HOME": "/sb/config",
           "XDG_CACHE_HOME": "/sb/cache", "HOME": "/sb/home", "TMPDIR": "/sb/tmp", "HF_HUB_OFFLINE": "1",
           "FOLIVOX_NATIVE_THREADS": "16", "NVIDIA_DRIVER_CAPABILITIES": "compute,utility"}
    cmd = ["docker", "run", "-d", "--name", name, "--gpus", "all", "--user", f"{os.getuid()}:{os.getgid()}",
           "--cap-add", "SYS_PTRACE", "-v", os.environ.get("FOLIVOX_PERF_DATA_VOLUME", "folivox_folivox-data") + ":/data:ro", "-v", f"{sb}:/sb", "-v", f"{src}:/src:ro",
           "-v", f"{HERE}:/bench:ro", "--entrypoint", "sleep"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    sh([*cmd, image, "infinity"], capture_output=True)


def free_gpu(name: str) -> None:
    """Nothing of the sandbox keeps VRAM once the lock is given back: a render's server and Whisper end with its
    process, and anything left over (a crashed render's server) is stopped here."""
    left = find_procs(name, "audiocpp_server|folivox render|py-spy", term=True)
    if left:
        print(f"  stopped what the render left running: {left}", file=sys.stderr, flush=True)


def ensure_pyspy(sb: Path) -> str:
    """py-spy in the sandbox's tools folder, installed from the host: the studio's image has no pip. Its binary is
    static, so the host's wheel runs in the container."""
    if not (sb / "tools" / "bin" / "py-spy").exists():
        sh(["uv", "pip", "install", "-q", "--target", str(sb / "tools"), "py-spy"], capture_output=True)
    return "/sb/tools/bin/py-spy"


# ---- one render ------------------------------------------------------------------------------------------------------
def render(name: str, run_dir: Path, engine: str, a, profile: str | None = None) -> dict:
    """One render in the sandbox; returns the host's wall time and the journal's view of it."""
    inner = Path("/sb") / run_dir.relative_to(a.sandbox)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = inner / "out" / BOOK.replace(".txt", ".m4b")
    voice_text = Path(a.voice_text_file).read_text(encoding="utf-8").strip() if a.voice_text_file else None
    cmd = ["folivox", "render", f"/bench/{BOOK}", "--tts", engine, "--voice", f"{a.voice}/voice.flac",
           "-o", str(out), "--qa" if a.qa else "--no-qa", "--yes"]
    if voice_text is None:
        cmd += ["--voice-text", '"$(cat ' + shlex.quote(f"{a.voice}/voice.txt") + ')"']
    if a.chapters:
        cmd += ["--chapters", a.chapters]
    if profile:
        # --nonblocking: py-spy reads the process's memory without stopping it. The default (and --native, which
        # needs it) ptrace-stops the render 50 times a second, interrupting whatever GPU call is in flight; on WSL an
        # interrupted dxg call is the likely start of the 2026-12-01 GPU bridge failure. Native frames are lost.
        cmd = [profile, "record", "--nonblocking", "--subprocesses", "-r", "50", "-f", "speedscope", "-o",
               str(inner / "profile.speedscope.json"), "--", *cmd]
    line = " ".join(c if c.startswith('"$(') else shlex.quote(c) for c in cmd)
    envs = f"FOLIVOX_WORK_DIR={shlex.quote(str(inner / 'work'))} " \
           f"FOLIVOX_CHAPTER_OUTBOX={shlex.quote(str(inner / 'outbox'))} " \
           f"FOLIVOX_SMI_LOG={shlex.quote(str(inner / 'nvidia-smi.log'))} PATH=/sb/tools/shim:$PATH"
    used = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], check=False,
              capture_output=True).stdout.split()
    t0 = time.time()
    with open(run_dir / "render.log", "w", encoding="utf-8") as log:
        r = sh(["docker", "exec", name, "sh", "-c", f"{envs} {line}"], check=False, stdout=log, stderr=log)
    wall = time.time() - t0
    smi = run_dir / "nvidia-smi.log"
    res = {"engine": engine, "exit": r.returncode, "host_wall": round(wall, 3), "dir": str(run_dir),
           "vram_used_at_start_mib": int(used[0]) if used and used[0].isdigit() else None,
           # the render's own nvidia-smi calls (the bench adds one, on the host, before the render)
           "nvidia_smi_calls": len(smi.read_text(encoding="utf-8").splitlines()) if smi.exists() else 0}
    return {**res, **read_journal(run_dir / "work")}


def read_journal(work: Path) -> dict:
    """The last run's timings from the journal under `work` (folivox.timing's runs table); for code that predates
    it, what the takes table says."""
    db = next(work.glob("*.folivox/journal.sqlite"), None)
    if db is None:
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        try:
            row = con.execute("SELECT timings, state FROM runs ORDER BY id DESC LIMIT 1").fetchone()
            if row:
                return {"timings": json.loads(row[0]), "state": row[1]}
        except sqlite3.OperationalError:  # no runs table
            pass
        takes = con.execute("SELECT duration, synth_seconds, takes FROM takes").fetchall()
        return {"takes_only": {"fragments": len(takes), "audio": round(sum(t[0] for t in takes), 3),
                               "synth_seconds": round(sum(t[1] for t in takes), 3),
                               "takes": sum(t[2] for t in takes)}}
    finally:
        con.close()


# ---- the report ------------------------------------------------------------------------------------------------------
def med(xs: list[float]) -> float:
    return statistics.median(xs) if xs else float("nan")


def summarize(runs: list[dict]) -> dict:
    ok = [r for r in runs if r["exit"] == 0]
    out: dict = {"runs": len(runs), "ok": len(ok), "host_wall": [r["host_wall"] for r in ok]}
    timed = [r["timings"] for r in ok if "timings" in r]
    if timed:
        stages = {}
        for k in ORDER:
            vals = [t.get("stages", {}).get(k, t.get(k)) for t in timed]
            vals = [v for v in vals if v is not None]
            if vals:
                stages[k] = {"median": round(med(vals), 3), "min": min(vals), "max": max(vals)}
        out["stages"] = stages
        for k in ("wall", "audio", "rtf", "synth_rtf", "fragments", "takes", "retake_seconds"):
            vals = [t[k] for t in timed if t.get(k) is not None]
            if vals:
                out[k] = {"median": round(med(vals), 4), "min": min(vals), "max": max(vals)}
    else:
        old = [r["takes_only"] for r in ok if "takes_only" in r]
        if old:
            out["audio"] = {"median": med([o["audio"] for o in old])}
            out["synth_seconds"] = {"median": med([o["synth_seconds"] for o in old])}
            out["rtf"] = {"median": round(med([r["host_wall"] / r["takes_only"]["audio"] for r in ok
                                               if r.get("takes_only", {}).get("audio")]), 4)}
    out["host_wall_median"] = round(med(out["host_wall"]), 3)
    calls = [r["nvidia_smi_calls"] for r in ok if "nvidia_smi_calls" in r]
    if calls:
        out["nvidia_smi_calls"] = {"median": med(calls), "min": min(calls), "max": max(calls)}
    return out


def table(results: dict) -> str:
    lines = []
    for engine, s in results["engines"].items():
        lines.append(f"== {engine}: {s['ok']}/{s['runs']} renders ok, host wall median {s['host_wall_median']:.1f} s "
                     f"({', '.join(f'{w:.1f}' for w in s['host_wall'])})")
        if "stages" in s:
            for k, v in s["stages"].items():
                if v["median"] >= 0.01:
                    lines.append(f"   {k:<11} {v['median']:>8.2f} s   [{v['min']:.2f} .. {v['max']:.2f}]")
        for k in ("wall", "audio", "rtf", "synth_rtf", "fragments", "takes", "retake_seconds", "synth_seconds",
                  "nvidia_smi_calls"):
            if k in s:
                v = s[k]
                extra = f"   [{v['min']} .. {v['max']}]" if "min" in v else ""
                lines.append(f"   {k:<11} {v['median']:>8}{extra}")
    return "\n".join(lines)


def compare(a_path: str, b_path: str) -> str:
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a_path, b_path))
    lines = [f"{'':<24}{a['label']:>14}{b['label']:>14}{'change':>10}"]
    for engine in a["engines"]:
        if engine not in b["engines"]:
            continue
        sa, sb_ = a["engines"][engine], b["engines"][engine]
        rows = [("host wall", sa["host_wall_median"], sb_["host_wall_median"])]
        for k in ORDER:
            va, vb = sa.get("stages", {}).get(k, {}).get("median"), sb_.get("stages", {}).get(k, {}).get("median")
            if va is not None or vb is not None:
                rows.append((k, va, vb))
        for k in ("rtf", "synth_rtf"):
            rows.append((k, sa.get(k, {}).get("median"), sb_.get(k, {}).get("median")))
        lines.append(f"== {engine}")
        for k, va, vb in rows:
            ch = f"{(vb - va) / va * 100:+.1f}%" if va and vb is not None else ""
            fa = f"{va:.3f}" if va is not None else "-"
            fb = f"{vb:.3f}" if vb is not None else "-"
            lines.append(f"   {k:<21}{fa:>14}{fb:>14}{ch:>10}")
    return "\n".join(lines)


def main() -> int:
    big = os.environ.get("FOLIVOX_PERF_DIR") or os.path.expanduser("~/.cache/folivox-perf")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engines", default="cosyvoice3")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--chapters", default=None)
    p.add_argument("--qa", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--label", default=None)
    p.add_argument("--src", type=Path, default=REPO)
    p.add_argument("--sandbox", type=Path, default=Path(big) / "perf-observe-sandbox" if big else None)
    p.add_argument("--image", default=os.environ.get("FOLIVOX_PERF_IMAGE", "ghcr.io/vatavale/folivox:cuda"))
    p.add_argument("--container", default=None)
    p.add_argument("--voice", default=VOICE)
    p.add_argument("--voice-text-file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--lock", default=str(Path(big) / "perf-gpu.lock"))
    p.add_argument("--jobs-header", default=None)
    p.add_argument("--studio", default=os.environ.get("FOLIVOX_STUDIO_CONTAINER", "folivox"))
    p.add_argument("--profile", action="store_true")
    p.add_argument("--cleanup", action="store_true")
    p.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    a = p.parse_args()
    if a.compare:
        print(compare(*a.compare))
        return 0
    if a.sandbox is None:
        p.error("--sandbox is needed")
    engines = [e.strip() for e in a.engines.split(",") if e.strip()]
    bad = [e for e in engines if e not in ENGINES]
    if bad:
        p.error(f"unknown engine(s) {bad}; choose from {', '.join(ENGINES)}")
    a.src = a.src.resolve()
    a.sandbox = a.sandbox.resolve()
    rev = git_rev(a.src)
    label = a.label or f"{rev}-{dt.datetime.now():%Y%m%d-%H%M}"
    name = a.container or f"perf-observe-{a.src.name}"
    prepare(a.sandbox)
    ensure_container(name, a.image, a.sandbox, a.src)
    pyspy = ensure_pyspy(a.sandbox) if a.profile else None
    results = {"label": label, "rev": rev, "src": str(a.src), "qa": a.qa, "chapters": a.chapters,
               "when": dt.datetime.now().isoformat(timespec="seconds"), "engines": {}}
    root = a.sandbox / "runs" / label
    for engine in engines:
        runs = []
        for i in [*range(1, a.repeats + 1), *(["profile"] if pyspy else [])]:
            wait_idle(a.jobs_header, a.studio)
            with GpuLock(a.lock):  # one render per turn: others get the card between renders
                if (fault := gpu_fault()) is not None:  # never start GPU work on a broken bridge
                    print(f"  stopping all GPU work: {fault}", file=sys.stderr, flush=True)
                    return 2
                if studio_busy(a.jobs_header, a.studio):  # a studio job slipped in: give the lock back
                    wait_idle(a.jobs_header, a.studio)
                    continue
                r = render(name, root / f"{engine}-{i}", engine, a, profile=pyspy if i == "profile" else None)
                # Only once the render has ended: its leftovers are idle then. An interrupted render is left to
                # finish, never killed mid-request (on WSL that can break the GPU bridge).
                free_gpu(name)
            print(f"  {engine} #{i}: exit {r['exit']}, {r['host_wall']:.1f} s"
                  + (f", RTF {r['timings'].get('rtf')}" if "timings" in r else ""), file=sys.stderr, flush=True)
            if i != "profile":
                runs.append(r)
        results["engines"][engine] = {**summarize(runs), "each": runs}
    if a.cleanup:  # reached only when every render has ended, so nothing is mid-request
        sh(["docker", "stop", "-t", "30", name], check=False, capture_output=True)
        sh(["docker", "rm", name], check=False, capture_output=True)
    path = a.sandbox / "results" / f"{label}.json"
    path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(table(results))
    print(f"results: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
