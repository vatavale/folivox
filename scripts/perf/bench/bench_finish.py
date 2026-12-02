"""Phase 1, experiment g (2026-12-01): the finishing step on a 10-minute test chapter, CPU only.

Runs inside the perf sandbox (the image's Python, ffmpeg and Folivox). Builds a 10-minute mono WAV from bench takes
(the Aesop fragments, repeated with 0.6 s pauses), then times:
  current   Folivox's build_chapter (ffmpeg loudnorm, dynamic, to FLAC), the outbox AAC encode of that FLAC, and
            write_m4b's second AAC encode of the same FLAC;
  numpy     BS.1770 integrated loudness measured in numpy on the array already in memory, one gain (capped so the
            4x-oversampled true peak stays at or under -1.5 dBTP), FLAC;
  numpy-limiter  the same measurement, then one ffmpeg pass: that gain and alimiter at -2 dBFS, FLAC;
  linear    two-pass ffmpeg loudnorm (measure, then linear=true with the measured values), FLAC;
  copy-m4b  the m4b built from the outbox m4a with the concat demuxer and -c copy instead of a second encode.
Each step runs --repeats times (median and spread). Integrated loudness, LRA and true peak of every output are read
back with ffmpeg's ebur128 filter.

    python bench_finish.py --takes /sb/results/cv-f16/wav --out /sb/finish [--minutes 10] [--repeats 3]
    python bench_finish.py ... --samples /sb/samples   # 30 s excerpts (m4a) of each loudness variant for listening
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter, resample_poly

from folivox.audio import assemble

TARGET_I, TARGET_TP = -18.0, -1.5


def k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """ITU-R BS.1770 K-weighting (high shelf then high pass), coefficients as pyloudnorm derives them for any rate."""
    def biquad(G, Q, fc, kind):
        A = 10 ** (G / 40.0)
        w0 = 2.0 * np.pi * (fc / sr)
        alpha = np.sin(w0) / (2.0 * Q)
        if kind == "high_shelf":
            b0 = A * ((A + 1) + (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha)
            b1 = -2 * A * ((A - 1) + (A + 1) * np.cos(w0))
            b2 = A * ((A + 1) + (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha)
            a0 = (A + 1) - (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha
            a1 = 2 * ((A - 1) - (A + 1) * np.cos(w0))
            a2 = (A + 1) - (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha
        else:  # high pass
            b0 = (1 + np.cos(w0)) / 2
            b1 = -(1 + np.cos(w0))
            b2 = (1 + np.cos(w0)) / 2
            a0 = 1 + alpha
            a1 = -2 * np.cos(w0)
            a2 = 1 - alpha
        return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0
    b, a = biquad(4.0, 1 / np.sqrt(2), 1500.0, "high_shelf")
    y = lfilter(b, a, x)
    b, a = biquad(0.0, 0.5, 38.0, "high_pass")
    return lfilter(b, a, y)


def integrated_lufs(x: np.ndarray, sr: int) -> float:
    y = k_weight(x.astype(np.float64), sr)
    block, step = int(0.4 * sr), int(0.1 * sr)
    n = 1 + max(0, (len(y) - block) // step)
    cs = np.concatenate([[0.0], np.cumsum(y * y)])
    z = (cs[np.arange(n) * step + block] - cs[np.arange(n) * step]) / block
    lk = -0.691 + 10 * np.log10(np.maximum(z, 1e-12))
    z = z[lk > -70]
    rel = -0.691 + 10 * np.log10(z.mean()) - 10
    z = z[-0.691 + 10 * np.log10(z) > rel]
    return float(-0.691 + 10 * np.log10(z.mean()))


def true_peak_db(x: np.ndarray) -> float:
    return float(20 * np.log10(max(np.abs(resample_poly(x, 4, 1)).max(), 1e-9)))


def numpy_normalise(audio: np.ndarray, sr: int, out: Path) -> dict:
    t0 = time.time()
    lufs = integrated_lufs(audio, sr)
    tp = true_peak_db(audio)
    gain = TARGET_I - lufs
    capped = tp + gain > TARGET_TP
    if capped:
        gain = TARGET_TP - tp
    sf.write(str(out), (audio * 10 ** (gain / 20)).astype(np.float32), sr, subtype="PCM_16", format="FLAC")
    return {"s": time.time() - t0, "measured_i": round(lufs, 2), "gain_db": round(gain, 2), "capped": bool(capped)}


def numpy_limiter(audio: np.ndarray, sr: int, out: Path) -> dict:
    """Integrated loudness in numpy, then one ffmpeg pass: the gain to -18 LUFS and alimiter at -2 dBFS (no auto
    level), so speech peaks no longer hold the gain down."""
    t0 = time.time()
    lufs = integrated_lufs(audio, sr)
    t1 = time.time()
    gain = TARGET_I - lufs
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac",
                           "1", "-i", "-", "-af", f"volume={gain:.2f}dB,alimiter=limit=0.794:level=disabled",
                           "-c:a", "flac", "-sample_fmt", "s16", str(out)], input=audio.astype("<f4").tobytes(),
                          capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1500:].decode())
    return {"s": time.time() - t0, "measure_s": t1 - t0, "gain_db": round(gain, 2)}


def ffmpeg(*args: str) -> str:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-y", *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-1500:])
    return r.stderr


def linear_loudnorm(raw: Path, sr: int, out: Path) -> dict:
    t0 = time.time()
    err = ffmpeg("-i", str(raw), "-af", f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA=11:print_format=json", "-f", "null",
                 "-")
    m = json.loads(err[err.rindex("{"):err.rindex("}") + 1])
    t1 = time.time()
    af = (f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA=11:linear=true:measured_I={m['input_i']}:"
          f"measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
          f"offset={m['target_offset']}")
    ffmpeg("-i", str(raw), "-af", af, "-ar", str(sr), "-ac", "1", "-c:a", "flac", str(out))
    return {"s": time.time() - t0, "measure_s": t1 - t0}


def encode_aac(src: Path, out: Path) -> float:
    """The outbox's encode (Outbox._encode without cover and tags)."""
    t0 = time.time()
    ffmpeg("-i", str(src), "-map", "0:a", "-c:a", "aac", "-b:a", "64k", "-ac", "1", "-movflags", "+faststart", "-f",
           "mp4", str(out))
    return time.time() - t0


def copy_m4b(m4a: Path, duration: float, out: Path) -> float:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        lst, meta = Path(tmp) / "list.txt", Path(tmp) / "meta.txt"
        lst.write_text(f"file '{m4a}'\n")
        meta.write_text(";FFMETADATA1\ntitle=Bench\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\n"
                        f"END={int(duration * 1000)}\ntitle=Chapter 1\n")
        ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(meta), "-map", "0:a", "-map_metadata", "1",
               "-map_chapters", "1", "-c", "copy", "-movflags", "+faststart", "-f", "mp4", str(out))
    return time.time() - t0


def loudness(path: Path) -> dict:
    err = ffmpeg("-i", str(path), "-af", "ebur128=peak=true:framelog=quiet", "-f", "null", "-")
    tail = err[err.rfind("Summary:"):]
    g = lambda k: float(re.search(rf"{k}:\s+(-?[\d.]+|-inf)", tail).group(1))  # noqa: E731
    return {"I": g("I"), "LRA": g("LRA"), "TP": g("Peak")}


def spread(xs):
    xs = sorted(xs)
    return {"median": round(statistics.median(xs), 2), "min": round(xs[0], 2), "max": round(xs[-1], 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--samples")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    takes = sorted(Path(a.takes).glob("f*.wav"))
    sr = sf.info(str(takes[0])).samplerate
    pieces, total = [], 0
    while total < a.minutes * 60 * sr:
        for p in takes:
            x, _ = sf.read(str(p), dtype="float32")
            pieces.append((p, 0.6))
            total += len(x) + int(0.6 * sr)
    t = {k: [] for k in ("current_loudnorm", "current_outbox_aac", "current_m4b_aac", "numpy_gain", "numpy_limiter",
                         "linear_loudnorm", "copy_m4b")}
    extra = {}
    for _ in range(a.repeats):
        flac = out / "current.flac"
        t0 = time.time()
        dur = assemble.build_chapter(pieces, flac, sr)
        t["current_loudnorm"].append(time.time() - t0)  # includes reading the takes and the WAV write, as in a render
        t["current_outbox_aac"].append(encode_aac(flac, out / "current-outbox.m4a"))
        t0 = time.time()
        assemble.write_m4b([assemble.ChapterAudio("Chapter 1", flac, dur)], out / "current.m4b",
                           assemble.BookMeta("Bench"))
        t["current_m4b_aac"].append(time.time() - t0)
        audio = np.concatenate([np.concatenate([sf.read(str(p), dtype="float32")[0], np.zeros(int(0.6 * sr),
                                                                                              np.float32)])
                                for p, _ in pieces])
        audio = np.concatenate([np.zeros(int(0.3 * sr), np.float32), audio])
        res = numpy_normalise(audio, sr, out / "numpy.flac")
        t["numpy_gain"].append(res["s"])
        extra["numpy"] = res
        res = numpy_limiter(audio, sr, out / "numpy-limiter.flac")
        t["numpy_limiter"].append(res["s"])
        extra["numpy_limiter"] = res
        raw = out / "raw.wav"
        sf.write(str(raw), audio, sr, subtype="PCM_16")
        res = linear_loudnorm(raw, sr, out / "linear.flac")
        t["linear_loudnorm"].append(res["s"])
        extra["linear_measure_s"] = res["measure_s"]
        encode_aac(out / "numpy-limiter.flac", out / "numpy-outbox.m4a")
        t["copy_m4b"].append(copy_m4b(out / "numpy-outbox.m4a", len(audio) / sr, out / "numpy-copy.m4b"))
    result = {"audio_s": round(total / sr, 1), "sample_rate": sr, "takes": len(takes), "timing_s": {
        k: spread(v) for k, v in t.items()}, "extra": extra, "loudness": {
        name: loudness(out / name) for name in ("raw.wav", "current.flac", "current-outbox.m4a", "current.m4b",
                                                "numpy.flac", "numpy-limiter.flac", "linear.flac", "numpy-outbox.m4a",
                                                "numpy-copy.m4b")}}
    tm = {k: v["median"] for k, v in result["timing_s"].items()}
    result["tail_s"] = {"current": round(tm["current_loudnorm"] + tm["current_outbox_aac"] + tm["current_m4b_aac"], 2),
                        "numpy-limiter+copy": round(tm["numpy_limiter"] + tm["current_outbox_aac"] + tm["copy_m4b"], 2),
                        "linear+copy": round(tm["linear_loudnorm"] + tm["current_outbox_aac"] + tm["copy_m4b"], 2)}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    if a.samples:
        s = Path(a.samples)
        s.mkdir(parents=True, exist_ok=True)
        for name, src in (("current-loudnorm-dynamic", "current.flac"), ("numpy-gain-limiter", "numpy-limiter.flac"),
                          ("loudnorm-linear-2pass", "linear.flac")):
            ffmpeg("-ss", "60", "-t", "30", "-i", str(out / src), "-c:a", "aac", "-b:a", "64k", "-ac", "1",
                   str(s / f"g-finish-{name}.m4a"))
    print(json.dumps({k: result[k] for k in ("audio_s", "timing_s", "tail_s", "loudness", "extra")}, indent=1))


if __name__ == "__main__":
    main()
