"""Whisper QA speed and verdict bench (perf-qa, 2026-12-01).

Runs inside the perf-qa sandbox (see qa_takes.py) on the fixed take set it builds. Every take goes through what a
render does with it: Folivox's postprocess (trim, peak, fade), then the recogniser, then folivox.qa.score against the
fragment's text, and a verdict at each QA level (low 0.14, standard 0.10, high 0.07, through threshold_for).

    python /perf/qa_bench.py --set /sb/evalset --out /sb/qa/run1 [--variants base,notimestamps,...] [--repeats 3]

Variants (faster-whisper large-v3-turbo, the snapshot in the studio's HF cache):
  folivox       folivox.qa.asr.FasterWhisper.transcribe exactly as the mounted branch has it (float16)
  base          the live call written out: beam 1, no VAD, no conditioning, language fixed, temperature fallback
  notimestamps  base + without_timestamps=True
  t0            base + temperature=0 (no fallback re-decodes when a take looks like garbage)
  nots_t0       notimestamps + t0
  vad           base + vad_filter=True
  detect        base with language=None (detected, as for a book language Whisper does not know)
  beam5         base with beam_size=5
  int8          base with compute_type int8_float16
  int8_nots_t0  int8 + without_timestamps + t0
  bf16          base with compute_type bfloat16
  fit           base with chunk_length fitted to the take (shorter encoder input than the 30 s window)
  batched8      BatchedInferencePipeline over 8 takes at once (clip_timestamps, no VAD, no timestamps); time per take
                is the batch's time divided by its size

Timing: one warm-up pass per model, then --repeats passes; within a compute type the variants run interleaved per
pass (A B C A B C ...), so drift hits them alike. Writes <out>/results.json and prints a summary: median seconds per
take (median over takes, per pass, then the median of the passes), seconds per pass, verdict disagreements against
base at each level, and whether a variant's own verdicts changed between passes.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

WHISPER_GLOB = "/data/cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/*"
LEVELS = {"low": 0.14, "standard": 0.10, "high": 0.07}
BASE = dict(beam_size=1, condition_on_previous_text=False, initial_prompt=None, vad_filter=False)
VARIANTS = {
    "folivox": ("float16", None),
    "base": ("float16", {}),
    "notimestamps": ("float16", {"without_timestamps": True}),
    "t0": ("float16", {"temperature": 0.0}),
    "nots_t0": ("float16", {"without_timestamps": True, "temperature": 0.0}),
    "vad": ("float16", {"vad_filter": True}),
    "detect": ("float16", {"language": None}),
    "beam5": ("float16", {"beam_size": 5}),
    "fit": ("float16", {"chunk_length": "fit"}),  # measured no faster (smoke run): not in the default list
    "batched8": ("float16", {"batched": 8}),
    "int8": ("int8_float16", {}),
    "int8_nots_t0": ("int8_float16", {"without_timestamps": True, "temperature": 0.0}),
    "bf16": ("bfloat16", {}),
}


def proc_mib() -> dict:
    """GPU memory per process (nvidia-smi), {pid: MiB}; empty where the driver does not report it (WSL)."""
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    out = {}
    for line in (r.stdout if r.returncode == 0 else "").splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 2 and p[1].isdigit():
            out[int(p[0])] = int(p[1])
    return out


def gpu_used() -> int:
    """Card memory in use (MiB), sampled at the start and end of a group only; -1 when nvidia-smi fails (NVML down)."""
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.split()[0])
    except (IndexError, ValueError):
        return -1


def load_takes(root: Path):
    from folivox.audio import postprocess

    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["takes"]
    out = []
    for t in man:
        raw, sr = sf.read(str(root / t["wav"]), dtype="float32")
        if raw.ndim > 1:
            raw = raw.mean(axis=1)
        audio = postprocess(raw, sr)
        out.append({**t, "audio": audio, "sr": sr, "dur": len(audio) / sr})
    return out


def verdicts(t, hyp):
    from folivox.qa import score, threshold_for

    sc = score(t["text"], hyp, t["dur"], t["lang"])
    return sc, {k: sc <= threshold_for(t["text"], v, t["lang"]) for k, v in LEVELS.items()}


class Runner:
    def __init__(self, model, ct):
        from faster_whisper import BatchedInferencePipeline

        from folivox.qa.asr import FasterWhisper

        self.model, self.ct = model, ct
        self.batched = BatchedInferencePipeline(model)
        self._fv = {}
        self._FW = FasterWhisper

    def folivox(self, lang):
        """The branch's own FasterWhisper.transcribe on this model (the constructor is skipped: no reload)."""
        if lang not in self._fv:
            fw = self._FW.__new__(self._FW)
            super(self._FW, fw).__init__(lang)
            fw._fw = self.model
            self._fv[lang] = fw
        return self._fv[lang]

    def one(self, name, opts, t):
        from folivox.qa.asr import _resample

        if t["dur"] <= 0.05:  # the pipeline does not call the recogniser on an empty take
            return ""
        if opts is None:
            return self.folivox(t["lang"]).transcribe(t["audio"], t["sr"])
        kw = {**BASE, "language": self.folivox(t["lang"]).language, **opts}
        a16 = _resample(t["audio"], t["sr"])
        if kw.get("chunk_length") == "fit":
            kw["chunk_length"] = min(30, int(np.ceil(len(a16) / 16000)) + 1)
        segs, _ = self.model.transcribe(a16, **kw)
        return " ".join(s.text.strip() for s in segs).strip()

    def batch(self, size, ts):
        """Transcribe takes in groups of size: one concatenated array, one clip per take."""
        from folivox.qa.asr import _resample

        hyps, times = {}, {}
        groups = [ts[i:i + size] for i in range(0, len(ts), size)]
        for g in groups:
            live = [t for t in g if t["dur"] > 0.05]
            t0 = time.perf_counter()
            if live:
                langs = {self.folivox(t["lang"]).language for t in live}
                parts, clips, pos = [], [], 0
                for t in live:
                    a = _resample(t["audio"], t["sr"])
                    parts.append(a)
                    clips.append({"start": pos / 16000, "end": (pos + len(a)) / 16000})
                    pos += len(a)
                got = {i: [] for i in range(len(live))}
                if len(langs) == 1:  # one language per batch call; mixed groups go one by one
                    segs, _ = self.batched.transcribe(np.concatenate(parts), language=langs.pop(), beam_size=1,
                                                      condition_on_previous_text=False, vad_filter=False,
                                                      clip_timestamps=clips, batch_size=size,
                                                      without_timestamps=True)
                    for s in segs:
                        i = min(range(len(clips)), key=lambda k: abs(clips[k]["start"] - s.start))
                        got[i].append(s.text.strip())
                else:
                    for i, t in enumerate(live):
                        got[i].append(self.one("nots", {"without_timestamps": True}, t))
                for i, t in enumerate(live):
                    hyps[t["id"]] = " ".join(got[i]).strip()
            dt = time.perf_counter() - t0
            for t in g:
                hyps.setdefault(t["id"], "")
                times[t["id"]] = dt / len(g)
        return hyps, times


def run(a):
    from faster_whisper import WhisperModel

    from folivox import gpu

    # as a render does: whisper_device() imports torch (whose CUDA libraries, cuBLAS among them, CTranslate2 then
    # finds already loaded) and reads the card size
    res_device = gpu.whisper_device()
    takes = load_takes(Path(a.set))
    names = [n for n in a.variants.split(",") if n]
    by_ct = {}
    for n in names:
        by_ct.setdefault(VARIANTS[n][0], []).append(n)
    path = sorted(glob.glob(WHISPER_GLOB))[-1]
    res = {"device": res_device, "takes": [{k: v for k, v in t.items() if k != "audio"} for t in takes],
           "variants": {}, "vram": {}}
    for ct, group in by_ct.items():
        before = gpu_used()
        t0 = time.perf_counter()
        model = WhisperModel(path, device="cuda", compute_type=ct)
        load_s = time.perf_counter() - t0
        r = Runner(model, ct)
        for t in takes[:3]:  # warm-up: CUDA kernels, allocator
            r.one("base", {}, t)
        res["vram"][ct] = {"load_s": round(load_s, 2), "gpu_used_delta_mib_after_warmup": gpu_used() - before,
                           "per_process_mib": proc_mib()}
        for n in group:
            res["variants"][n] = {"compute_type": ct, "passes": []}
        for rep in range(a.repeats):
            for n in group:
                opts = VARIANTS[n][1]
                rows = {}
                tp = time.perf_counter()
                if opts and "batched" in opts:
                    hyps, times = r.batch(opts["batched"], takes)
                    for t in takes:
                        sc, v = verdicts(t, hyps[t["id"]])
                        rows[t["id"]] = {"s": round(times[t["id"]], 4), "hyp": hyps[t["id"]], "score": sc, "v": v}
                else:
                    for t in takes:
                        t1 = time.perf_counter()
                        hyp = r.one(n, opts, t)
                        dt = time.perf_counter() - t1
                        sc, v = verdicts(t, hyp)
                        rows[t["id"]] = {"s": round(dt, 4), "hyp": hyp, "score": sc, "v": v}
                res["variants"][n]["passes"].append({"pass_s": round(time.perf_counter() - tp, 3), "rows": rows})
                print(json.dumps({"variant": n, "rep": rep, "pass_s": res["variants"][n]["passes"][-1]["pass_s"]}),
                      flush=True)
        res["vram"][ct]["gpu_used_delta_mib_end"] = gpu_used() - before
        del r, model
    summarise(res, takes)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


def summarise(res, takes):
    ids = [t["id"] for t in takes]
    ref = res["variants"].get("base") or next(iter(res["variants"].values()))
    ref0 = ref["passes"][0]["rows"]
    summ = {}
    for n, v in res["variants"].items():
        per_pass_med = [statistics.median(p["rows"][i]["s"] for i in ids) for p in v["passes"]]
        per_pass_sum = [sum(p["rows"][i]["s"] for i in ids) for p in v["passes"]]
        good = [t["id"] for t in takes if t["expect"] == "pass" and t["dur"] > 0.05]
        per_pass_good = [statistics.median(p["rows"][i]["s"] for i in good) for p in v["passes"]]
        dis = {lvl: sorted({i for p in v["passes"] for i in ids if p["rows"][i]["v"][lvl] != ref0[i]["v"][lvl]})
               for lvl in LEVELS}
        first = v["passes"][0]["rows"]
        unstable = sorted({i for i in ids for p in v["passes"][1:] if p["rows"][i]["v"] != first[i]["v"]})
        hypdiff = sorted({i for i in ids if first[i]["hyp"] != ref0[i]["hyp"]})
        bad = [t["id"] for t in takes if t["expect"] == "fail"]
        caught = {lvl: f"{sum(1 for i in bad if not first[i]['v'][lvl])}/{len(bad)}" for lvl in LEVELS}
        false_fail = {lvl: [t["id"] for t in takes if t["expect"] == "pass" and not first[t["id"]]["v"][lvl]]
                      for lvl in LEVELS}
        summ[n] = {"compute_type": v["compute_type"], "median_take_s": round(statistics.median(per_pass_med), 4),
                   "median_good_take_s": round(statistics.median(per_pass_good), 4),
                   "pass_s_median": round(statistics.median(per_pass_sum), 3),
                   "pass_s_all": [round(x, 3) for x in per_pass_sum],
                   "verdict_disagreements_vs_base": dis, "own_verdicts_unstable": unstable,
                   "hyp_differs_from_base": len(hypdiff), "bad_takes_caught": caught, "good_takes_failed": false_fail}
    res["summary"] = summ
    print("SUMMARY " + json.dumps(summ, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default=",".join(n for n in VARIANTS if n not in ("fit", "beam5")))
    ap.add_argument("--repeats", type=int, default=3)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
