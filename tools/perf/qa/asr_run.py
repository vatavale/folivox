"""One recogniser over a prepared take set: transcripts, time per take, load time, GPU memory (qa-asr-bench).

Each backend runs in the environment its model recommends; the script only needs numpy and soundfile at the top.

    fw         faster-whisper (CTranslate2) in Folivox's Python, the live call of folivox.qa.asr.FasterWhisper
               (beam 1, temperature 0, language fixed); --model a local CTranslate2 folder or a faster-whisper name
    audiocpp   the studio's audiocpp_server v0.9.4 with one GGUF (--family, --model); 16 kHz PCM WAV uploads to
               /v1/audio/transcriptions, with the language each family expects
    hfcanary   Canary-1b-v2 through transformers, source language = the take's language, greedy

    python /perf/asr_run.py --backend audiocpp --family qwen3_asr --model /sb/models/...gguf --set /sb/sets/eval \
        --out /sb/qa/runs/qwen06-f16-eval.json [--repeats 3] [--langs en,fr,ru]

Timing follows qa_bench.py: three warm-up takes, then --repeats passes over every take; the summary takes the median
over takes per pass and the median of the passes. GPU memory: card-wide used memory read once before loading,
once after the warm-up and once at the end (nvidia-smi, three calls a run, never polled); torch backends also report
their own peak allocation. On WSL the driver gives no per-process figure, so the card-wide deltas include whatever
else changed on the shared card in that minute.
"""
from __future__ import annotations

import argparse
import io
import json
import statistics
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import soundfile as sf

SERVER = Path("/data/share/folivox/native/bin/v0.9.4-ubuntu-x64-cuda12.8/audiocpp_server")
QWEN_LANG = {"en": "English", "fr": "French", "ru": "Russian", "de": "German", "es": "Spanish"}
NEMOTRON_LANG = {"en": "en-US", "fr": "fr-FR", "ru": "ru-RU", "de": "de-DE", "es": "es-ES"}


def gpu_used() -> int:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.split()[0])
    except (IndexError, ValueError):
        return -1


class FW:
    def __init__(self, a):
        from folivox.qa.asr import FasterWhisper

        self.asr = {}
        self.FW, self.model = FasterWhisper, a.model
        self._fw = FasterWhisper("en", model=a.model)  # the load, timed by the caller

    def __call__(self, audio, lang):
        if lang not in self.asr:
            fw = self.FW.__new__(self.FW)
            super(self.FW, fw).__init__(lang)
            fw._fw = self._fw._fw
            self.asr[lang] = fw
        return self.asr[lang].transcribe(audio, 16000)

    def peak(self):
        return None


class AudioCpp:
    def __init__(self, a):
        from folivox.tts import native, native_setup

        self.family = a.family
        port = native.free_port()
        tmp = Path(tempfile.mkdtemp(prefix="acpp-"))
        cfg = {"host": "127.0.0.1", "port": port, "backend": "cuda", "lazy_load": False, "max_loaded_models": 1,
               "models": [{"id": "asr", "family": a.family, "path": a.model, "task": "asr", "mode": "offline",
                           "session_options": json.loads(a.session_options or "{}")}]}
        (tmp / "server.json").write_text(json.dumps(cfg))
        log = Path(a.out).with_suffix(".server.log")
        fh = log.open("ab")
        self.proc = subprocess.Popen([str(SERVER), "--config", str(tmp / "server.json"), "--no-ui", "--log",
                                      "--log-file", str(log)], stdout=fh, stderr=fh, cwd=str(tmp),
                                     env=native_setup.server_env(SERVER))
        self.port = port
        for _ in range(1200):
            if self.proc.poll() is not None:
                raise SystemExit(f"server exited {self.proc.returncode}: {log.read_text()[-2000:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                    data = json.loads(r.read()).get("data") or []
                if data and all(m.get("loaded", True) for m in data):
                    return
            except OSError:
                pass
            time.sleep(0.5)
        raise SystemExit(f"server pid {self.proc.pid} did not load in 10 min; left running")

    def __call__(self, audio, lang):
        from folivox.qa.asr import _multipart

        buf = io.BytesIO()
        sf.write(buf, audio, 16000, format="WAV", subtype="PCM_16")
        fields = {"model": "asr", "response_format": "json"}
        if self.family == "qwen3_asr" and lang in QWEN_LANG:
            fields["language"] = QWEN_LANG[lang]
        elif self.family == "nemotron_asr" and lang in NEMOTRON_LANG:
            fields["language"] = NEMOTRON_LANG[lang]
        body, ctype = _multipart(fields, ("file", "take.wav", buf.getvalue()))
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/audio/transcriptions", data=body,
                                     method="POST", headers={"Content-Type": ctype})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["text"].strip()

    def close(self):  # called only when no request is in flight
        self.proc.terminate()
        self.proc.wait(60)

    def peak(self):
        return None


class HFCanary:
    """Canary-1b-v2 through transformers (CanaryForConditionalGeneration): the model card's second runtime, chosen
    over NeMo here because the .nemo package is 6.4 GB against 3.9 GB of safetensors on a slow link."""

    def __init__(self, a):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.torch = torch
        self.dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[a.dtype]
        self.p = AutoProcessor.from_pretrained(a.model)
        self.m = AutoModelForSpeechSeq2Seq.from_pretrained(a.model, torch_dtype=self.dt).to("cuda").eval()

    def __call__(self, audio, lang):
        inputs = self.p.apply_transcription_request(audio=audio, source_language=lang).to("cuda")
        for k, v in list(inputs.items()):
            if hasattr(v, "is_floating_point") and v.is_floating_point():
                inputs[k] = v.to(self.dt)
        with self.torch.inference_mode():
            ids = self.m.generate(**inputs, max_new_tokens=256, num_beams=1, do_sample=False)
        return self.p.decode(ids, skip_special_tokens=True)[0].strip()

    def peak(self):
        return round(self.torch.cuda.max_memory_allocated() / 2**20)


BACKENDS = {"fw": FW, "audiocpp": AudioCpp, "hfcanary": HFCanary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=BACKENDS)
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", default="")
    ap.add_argument("--session-options", default="")
    ap.add_argument("--dtype", default="bf16", help="hfcanary: fp32, fp16 or bf16")
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--langs", default="", help="only takes in these languages (an English-only model)")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    root = Path(a.set)
    takes = json.loads((root / "takes.json").read_text(encoding="utf-8"))
    if a.langs:
        takes = [t for t in takes if t["lang"] in a.langs.split(",")]
    audio = {t["id"]: sf.read(str(root / t["wav"]), dtype="float32")[0] for t in takes}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    before = gpu_used()
    t0 = time.perf_counter()
    rec = BACKENDS[a.backend](a)
    load_s = time.perf_counter() - t0
    res = {"label": a.label, "backend": a.backend, "model": a.model, "family": a.family, "dtype": a.dtype,
           "set": str(root), "load_s": round(load_s, 2), "gpu_used_before_mib": before, "passes": []}

    def one(t):
        a16 = audio[t["id"]]
        if len(a16) < 800:  # the pipeline does not call the recogniser on an empty take (<= 0.05 s)
            return ""
        return rec(a16, t["lang"])

    try:
        for t in [t for t in takes if len(audio[t["id"]]) >= 800][:3]:
            one(t)
        res["gpu_used_after_warmup_mib"] = gpu_used()
        for rep in range(a.repeats):
            rows = {}
            for t in takes:
                t1 = time.perf_counter()
                hyp = one(t)
                rows[t["id"]] = {"s": round(time.perf_counter() - t1, 4), "hyp": hyp}
            res["passes"].append(rows)
            print(json.dumps({"label": a.label, "rep": rep, "pass_s": round(sum(r["s"] for r in rows.values()), 2)}),
                  flush=True)
    finally:
        res["gpu_used_end_mib"] = gpu_used()
        res["torch_peak_alloc_mib"] = rec.peak()
        if hasattr(rec, "close"):
            rec.close()
    ids = [t["id"] for t in takes]
    res["median_take_s"] = round(statistics.median(statistics.median(p[i]["s"] for i in ids) for p in res["passes"]),
                                 4)
    res["pass_s"] = [round(sum(p[i]["s"] for i in ids), 2) for p in res["passes"]]
    res["unstable"] = sorted(i for i in ids if len({p[i]["hyp"] for p in res["passes"]}) > 1)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("DONE " + json.dumps({k: res[k] for k in ("label", "load_s", "median_take_s", "pass_s",
                                                  "gpu_used_before_mib", "gpu_used_after_warmup_mib",
                                                  "gpu_used_end_mib", "torch_peak_alloc_mib")}), flush=True)


if __name__ == "__main__":
    main()
