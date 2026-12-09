"""Assemble chunk audio into chapters and the final audiobook (m4b with chapters, or mp3s)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from folivox.audio import load

TARGET_LUFS = -18.0  # a chapter's integrated loudness (ITU-R BS.1770)
# One gain to TARGET_LUFS, then a look-ahead peak limiter at -2 dBFS without its automatic level, so the peaks a gain
# lifts too high are held under the ceiling and the rest is left as read. It replaced ffmpeg's loudnorm, a dynamic gain
# with its own measuring pass: on an 11.8-minute chapter (2026-12-01) the same -18.2 LUFS after AAC, a true peak 0.3 dB
# lower, a slightly wider loudness range (6.2 against 5.9 LU), and one ffmpeg pass over the chapter instead of two.
LIMITER = "alimiter=limit=0.794:level=disabled"
TRUE_PEAK_DB = -1.5  # dBTP, what loudnorm promised (TP=-1.5)
TRUE_PEAK_MARGIN = 0.1  # dB under it: ebur128's summary rounds to 0.1 dB


class FFmpegMissing(RuntimeError):
    pass


# Any image (PNG, WebP, a 6000 px scan…) is centre-cropped to a square and becomes a JPEG of at most 1600 px:
# what players expect (square art), and small.
COVER_ARGS = ["-c:v", "mjpeg", "-vf",
              "crop='min(iw,ih)':'min(iw,ih)',scale='min(1600,iw)':-2:flags=lanczos,format=yuvj420p", "-q:v", "3",
              "-disposition:v:0", "attached_pic"]


# GUI-launched apps (macOS Finder/Dock, Windows shortcuts) often lack the shell's PATH
EXTRA_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "C:\\ffmpeg\\bin",
              "C:\\Program Files\\ffmpeg\\bin")


def ffmpeg() -> str:
    exe = os.environ.get("FOLIVOX_FFMPEG") or shutil.which("ffmpeg") or shutil.which(
        "ffmpeg", path=os.pathsep.join(EXTRA_DIRS))
    if not exe:
        raise FFmpegMissing("ffmpeg not found. Install it: macOS — brew install ffmpeg; "
                              "Windows — winget install ffmpeg; Linux — apt install ffmpeg")
    return exe


def run(args: list[str], loglevel: str = "error") -> str:
    """ffmpeg with ``args``; returns its messages at ``loglevel`` and above."""
    # explicit UTF-8: the Windows console code page cannot decode ffmpeg's messages about non-ASCII paths
    proc = subprocess.run([ffmpeg(), "-hide_banner", "-nostats", "-loglevel", loglevel, "-y", *args],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        err = proc.stderr.strip()[-2000:]
        hint = " (the disk may be full)" if "no space left" in err.lower() else ""
        raise RuntimeError(f"ffmpeg failed{hint}:\n{err}")
    return proc.stderr


@dataclass
class ChapterAudio:
    title: str
    path: Path
    duration: float


def _k_weighting(sr: int) -> np.ndarray:
    """BS.1770's K-weighting (a high shelf, then a high pass) as second-order sections, derived for any sample rate."""
    def biquad(gain_db: float, q: float, fc: float, shelf: bool) -> list[float]:
        a = 10 ** (gain_db / 40.0)
        w0 = 2.0 * np.pi * fc / sr
        alpha, cw = np.sin(w0) / (2.0 * q), np.cos(w0)
        if shelf:
            b = [a * ((a + 1) + (a - 1) * cw + 2 * np.sqrt(a) * alpha), -2 * a * ((a - 1) + (a + 1) * cw),
                 a * ((a + 1) + (a - 1) * cw - 2 * np.sqrt(a) * alpha)]
            den = [(a + 1) - (a - 1) * cw + 2 * np.sqrt(a) * alpha, 2 * ((a - 1) - (a + 1) * cw),
                   (a + 1) - (a - 1) * cw - 2 * np.sqrt(a) * alpha]
        else:
            b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
            den = [1 + alpha, -2 * cw, 1 - alpha]
        return [x / den[0] for x in (*b, *den)]

    return np.array([biquad(4.0, 1 / np.sqrt(2), 1500.0, True), biquad(0.0, 0.5, 38.0, False)])


def integrated_lufs(audio: np.ndarray, sr: int) -> float | None:
    """Integrated loudness (ITU-R BS.1770-4) of mono audio: 400 ms blocks every 100 ms, the absolute gate at -70 LUFS
    and the relative one 10 LU under. None for silence or under 400 ms."""
    from scipy.signal import sosfilt

    y = sosfilt(_k_weighting(sr).astype(np.float32), audio.astype(np.float32))
    step = int(0.1 * sr)
    n = len(y) // step
    if n < 4:
        return None
    p = np.square(y[:n * step], dtype=np.float64).reshape(n, step).sum(axis=1)  # each 100 ms
    z = (p[:-3] + p[1:-2] + p[2:-1] + p[3:]) / (4 * step)  # each 400 ms block's mean square
    z = z[-0.691 + 10 * np.log10(np.maximum(z, 1e-30)) > -70]
    if not len(z):
        return None
    z = z[-0.691 + 10 * np.log10(z) > -0.691 + 10 * np.log10(z.mean()) - 10]
    return float(-0.691 + 10 * np.log10(z.mean()))


def build_chapter(parts: list[tuple[Path, float]], out: Path, sample_rate: int, lead_in: float = 0.3) -> float:
    """Concatenate chunk files with the given trailing pauses, bring them to TARGET_LUFS (one gain, peaks limited),
    write FLAC. The true peak stays at or under TRUE_PEAK_DB: when a peak between the samples still passes it after
    the limiter's ceiling (rare in speech), the whole chapter comes down by the difference."""
    import soundfile as sf

    pieces = [np.zeros(int(sample_rate * lead_in), np.float32)]
    for path, pause in parts:
        audio, sr = load(path)
        if sr != sample_rate:
            raise ValueError(f"{path}: sample rate {sr} != {sample_rate}")
        pieces += [audio, np.zeros(int(sample_rate * pause), np.float32)]
    audio = np.concatenate(pieces)
    lufs = integrated_lufs(audio, sample_rate)
    gain = 0.0 if lufs is None else TARGET_LUFS - lufs
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw, limited = Path(tmp) / "raw.wav", Path(tmp) / "limited.wav"
        sf.write(str(raw), audio, sample_rate, subtype="FLOAT")  # floats both ways: rounded to 16 bits once, at the end
        # ebur128 after the limiter reads the true peak of what it wrote (its summary, at the info level)
        log = run(["-i", str(raw), "-af", f"volume={gain:.2f}dB,{LIMITER},ebur128=peak=true:framelog=quiet",
                   "-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_f32le", str(limited)], loglevel="info")
        audio, _ = sf.read(str(limited), dtype="float32")
    peak = re.search(r"True peak:\s+Peak:\s+(-?[\d.]+)", log)
    over = float(peak.group(1)) - (TRUE_PEAK_DB - TRUE_PEAK_MARGIN) if peak else 0.0
    if over > 0:
        audio = audio * np.float32(10 ** (-over / 20))
    tmp_out = out.with_suffix(".tmp.flac")
    try:
        sf.write(str(tmp_out), audio, sample_rate, subtype="PCM_16", format="FLAC")
        tmp_out.replace(out)
    finally:
        tmp_out.unlink(missing_ok=True)
    return len(audio) / sample_rate


def _concat_path(p: Path) -> str:
    return p.resolve().as_posix().replace("'", "'\\''")


def _escape_meta(s: str) -> str:
    for ch in ("\\", "=", ";", "#", "\n", "\r"):
        s = s.replace(ch, "\\" + ch)
    return s


@dataclass
class BookMeta:
    title: str
    author: str = ""
    year: str = ""
    comment: str = ""
    narrator: str = ""
    series: str = ""
    series_part: str = ""
    genre: str = ""


def grouping(meta: BookMeta) -> str:
    """The Grouping tag most audiobook apps read as the series: "Name #3"."""
    return f"{meta.series} #{meta.series_part}".strip() if meta.series and meta.series_part else meta.series


def write_m4b(chapters: list[ChapterAudio], out: Path, meta: BookMeta, cover: bytes | None = None,
              bitrate: str = "64k") -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmpd = Path(tmp)
        lst = tmpd / "list.txt"
        lst.write_text("".join(f"file '{_concat_path(c.path)}'\n" for c in chapters), encoding="utf-8")
        md = [";FFMETADATA1", f"title={_escape_meta(meta.title)}", f"album={_escape_meta(meta.title)}",
              f"artist={_escape_meta(meta.author)}", f"album_artist={_escape_meta(meta.author)}",
              f"genre={_escape_meta(meta.genre or 'Audiobook')}", "encoder=Folivox"]
        if meta.series:
            md.append(f"grouping={_escape_meta(grouping(meta))}")
        if meta.year:
            md.append(f"date={_escape_meta(str(meta.year))}")
        if meta.comment:
            md.append(f"comment={_escape_meta(meta.comment[:1000])}")
        if meta.narrator:
            md.append(f"composer={_escape_meta(meta.narrator)}")
        t = 0
        for c in chapters:
            start, t = t, t + int(round(c.duration * 1000))
            md += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={start}", f"END={t}", f"title={_escape_meta(c.title)}"]
        # newline="\n": text mode would write "\r\n" on Windows, and ffmpeg then reads the escaped line break of a
        # multi-line comment as an escaped "\r" and ends the value there
        (tmpd / "meta.txt").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")

        args = ["-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(tmpd / "meta.txt")]
        maps = ["-map", "0:a", "-map_metadata", "1", "-map_chapters", "1"]
        if cover:
            cov = tmpd / "cover.img"
            cov.write_bytes(cover)
            args += ["-i", str(cov)]
            maps += ["-map", "2:v", *COVER_ARGS]
        # encode next to the target (same volume) and rename: a failed encode never touches an earlier good book
        part = out.with_name(out.name + ".part")
        try:
            run([*args, *maps, "-c:a", "aac", "-b:a", bitrate, "-ac", "1", "-movflags", "+faststart",
                 "-f", "mp4", str(part)])
            if not part.exists() or part.stat().st_size == 0:
                raise RuntimeError("ffmpeg produced an empty file")
            os.replace(part, out)
        finally:
            part.unlink(missing_ok=True)


def safe_name(title: str, limit: int = 80) -> str:
    """A file name part that is valid on Windows, macOS and Linux (no reserved characters, no trailing dot/space)."""
    s = "".join(ch for ch in title if ch not in '<>:"/\\|?*' and ord(ch) >= 32).strip()[:limit].rstrip(" .")
    return s


def write_mp3s(chapters: list[ChapterAudio], out_dir: Path, meta: BookMeta, cover: bytes | None = None,
               bitrate: str = "96k") -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    width = len(str(len(chapters)))
    with tempfile.TemporaryDirectory() as tmp:
        cov = None
        if cover:
            cov = Path(tmp) / "cover.img"
            cov.write_bytes(cover)
        for i, c in enumerate(chapters, 1):
            safe = safe_name(c.title) or f"{i:03d}"
            p = out_dir / f"{i:0{width}d} - {safe}.mp3"
            args = ["-i", str(c.path)]
            maps = ["-map", "0:a"]
            if cov:
                args += ["-i", str(cov)]
                maps += ["-map", "1:v", *COVER_ARGS]
            part = p.with_name(p.name + ".part")
            try:
                run([*args, *maps, "-c:a", "libmp3lame", "-b:a", bitrate, "-ac", "1", "-id3v2_version", "3",
                     "-metadata", f"title={c.title}", "-metadata", f"album={meta.title}",
                     "-metadata", f"artist={meta.author}", "-metadata", f"album_artist={meta.author}",
                     "-metadata", f"track={i}/{len(chapters)}", "-metadata", f"genre={meta.genre or 'Audiobook'}",
                     "-metadata", f"composer={meta.narrator}", "-metadata", f"date={meta.year}",
                     "-metadata", f"comment={meta.comment[:1000]}", "-metadata", f"grouping={grouping(meta)}",
                     "-f", "mp3", str(part)])
                if not part.exists() or part.stat().st_size == 0:
                    raise RuntimeError("ffmpeg produced an empty file")
                os.replace(part, p)
            finally:
                part.unlink(missing_ok=True)
            paths.append(p)
    return paths
