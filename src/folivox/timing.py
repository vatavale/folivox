"""Where a render's wall time goes: per-stage timings, kept in the journal and shown with the job.

A render opens a :class:`Timings` with :func:`run`; code on its path marks stages with :func:`stage`
(``with timing.stage("synth"): ...``), from any thread. Outside a run :func:`stage` does nothing, so the
helpers it wraps (``build_chapter``, an outbox encode) cost nothing extra when called on their own. A stage is
two clock reads and one list append: negligible next to a fragment's seconds.

The summary (:meth:`Timings.summary`) is a small JSON-able dict: total seconds per stage, the wall time, the
"idle" part of the wall no stage covered (overlapping stages count once), per-fragment synthesis and QA spread,
retakes and the real-time factor. The studio adds what happens before the render starts (``spawn``: starting the
render process).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

VERSION = 1

# The stages a render reports, in the order they happen (a summary lists only the ones that took time)
STAGES = ("setup", "asr_load", "voice", "plan", "model_load", "synth", "post", "qa", "save", "loudness", "encode",
          "mux", "deliver", "teardown")
LABELS = {"spawn": "spawn", "setup": "setup", "asr_load": "asr", "voice": "voice", "plan": "plan",
          "model_load": "model", "synth": "synth", "post": "post", "qa": "qa", "save": "save", "loudness": "loudness",
          "encode": "encode", "mux": "mux", "deliver": "deliver", "teardown": "teardown", "idle": "idle"}


class Timings:
    """Stage times of one render. Thread-safe: a stage may be marked from any thread."""

    def __init__(self, clock=time.perf_counter):
        self._clock = clock
        self._lock = threading.Lock()
        self.started = time.time()  # wall clock, for the studio's spawn time (the child's start against its own)
        self._t0 = clock()
        self._end: float | None = None
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self._spans: list[tuple[float, float]] = []
        self.fragments: list[tuple[float, float]] = []  # per kept fragment: (synthesis s, QA s), retakes included
        self.audio = 0.0  # seconds of audio kept in this run
        self.takes = 0  # takes made (retakes included)
        self.retake_seconds = 0.0  # synthesis and QA of the takes after a fragment's first

    def now(self) -> float:
        return self._clock()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t = self._clock()
        try:
            yield
        finally:
            self.add(name, t, self._clock())

    def add(self, name: str, start: float, end: float) -> None:
        with self._lock:
            self.totals[name] = self.totals.get(name, 0.0) + (end - start)
            self.counts[name] = self.counts.get(name, 0) + 1
            self._spans.append((start, end))

    def total(self, name: str) -> float:
        with self._lock:
            return self.totals.get(name, 0.0)

    def fragment(self, synth: float, qa: float, audio: float, takes: int) -> None:
        """One fragment kept: its synthesis and QA seconds (all its takes), its audio length and how many takes."""
        with self._lock:
            self.fragments.append((synth, qa))
            self.audio += audio
            self.takes += takes

    def retake(self, seconds: float) -> None:
        with self._lock:
            self.retake_seconds += seconds

    def stop(self) -> None:
        if self._end is None:
            self._end = self._clock()

    def covered(self) -> float:
        """Seconds of the wall time inside at least one stage."""
        with self._lock:
            spans = sorted(self._spans)
        out, cur_s, cur_e = 0.0, 0.0, None
        for s, e in spans:
            if cur_e is None or s > cur_e:
                if cur_e is not None:
                    out += cur_e - cur_s
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        if cur_e is not None:
            out += cur_e - cur_s
        return out

    def summary(self) -> dict:
        end = self._end if self._end is not None else self._clock()
        wall = end - self._t0
        with self._lock:
            totals, frags = dict(self.totals), list(self.fragments)
        order = [*STAGES, *sorted(set(totals) - set(STAGES))]
        out: dict = {"v": VERSION, "wall": _r(wall), "stages": {k: _r(totals[k]) for k in order if k in totals},
                     "idle": _r(max(0.0, wall - self.covered())), "fragments": len(frags), "takes": self.takes,
                     "retake_seconds": _r(self.retake_seconds), "audio": _r(self.audio)}
        if self.audio > 0:
            out["rtf"] = round(wall / self.audio, 4)
            out["synth_rtf"] = round(totals.get("synth", 0.0) / self.audio, 4)
        if frags:
            out["per_fragment"] = {"synth": spread([f[0] for f in frags]), "qa": spread([f[1] for f in frags])}
        return out


def spread(values: list[float]) -> dict:
    """Mean, median, 90th percentile and maximum, in seconds."""
    v = sorted(values)
    n = len(v)
    return {"mean": _r(sum(v) / n), "p50": _r(v[(n - 1) // 2]), "p90": _r(v[min(n - 1, int(0.9 * n))]),
            "max": _r(v[-1])}


def _r(x: float) -> float:
    return round(x, 3)


_active: Timings | None = None
_active_lock = threading.Lock()


class _Off:
    """What :func:`stage` gives outside a run: nothing is recorded."""

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


_OFF = _Off()


def current() -> Timings | None:
    return _active


def retake(seconds: float) -> None:
    """A take after a fragment's first took ``seconds`` (synthesis and QA; a no-op outside a run)."""
    t = _active
    if t is not None:
        t.retake(seconds)


def stage(name: str):
    """Mark a stage of the running render (a no-op outside one)."""
    t = _active
    return t.stage(name) if t is not None else _OFF


@contextmanager
def run(timings: Timings | None = None) -> Iterator[Timings]:
    """Make ``timings`` (a new one by default) the running render's until the block ends."""
    global _active
    t = timings or Timings()
    with _active_lock:
        before, _active = _active, t
    try:
        yield t
    finally:
        t.stop()
        with _active_lock:
            _active = before


def line(summary: dict) -> str:
    """One log line: ``wall 338.0 s · spawn 3.1 · model 5.2 · synth 257.0 · qa 30.1 · … · idle 2.3 · RTF 0.188``."""
    parts = [f"wall {summary.get('wall', 0):.1f} s"]
    if summary.get("spawn") is not None:
        parts.append(f"{LABELS['spawn']} {summary['spawn']:.1f}")
    for key, secs in (summary.get("stages") or {}).items():
        if secs >= 0.05:
            parts.append(f"{LABELS.get(key, key)} {secs:.1f}")
    parts.append(f"idle {summary.get('idle', 0):.1f}")
    if summary.get("fragments"):
        parts.append(f"{summary['fragments']} fragments, {summary.get('takes', 0)} takes")
    if summary.get("rtf") is not None:
        parts.append(f"RTF {summary['rtf']:.3f}")
    return " · ".join(parts)
