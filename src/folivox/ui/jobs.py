"""One render job at a time; pipeline events are recorded for the browser.

A real render runs in a child process: a native crash there (CUDA/cuDNN, out of memory) kills only the child,
and the server reports it to the browser instead of dying with it. Its models are freed when it exits, except a native
engine's server: the studio starts that one and lends it to the process (folivox.tts.native.borrow_from), and keeps it
warm for FOLIVOX_NATIVE_IDLE seconds after the job, so a next preview or render with the same reader skips the load.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import sys
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from folivox.pipeline import Cancelled, CostCapReached, Events, RenderOptions


class UIEvents(Events):
    """Records every pipeline event as a JSON-able dict; consumers read ``events[n:]``."""

    def __init__(self, job: Job):
        self.job = job
        self.audio = self.synth = 0.0
        self.retakes = 0
        self.meters: dict = {}

    def cancelled(self) -> bool:
        return self.job.cancel_requested.is_set()

    def stage(self, name, detail=""):
        self.job.emit("stage", name=name, detail=detail or name)

    def warning(self, message):
        self.job.emit("warning", message=message)

    def plan(self, total_chars, done_chars, total_chunks, pending_chunks):
        self.job.total_chars, self.job.done_chars = total_chars, done_chars
        self.job.emit("plan", total_chars=total_chars, done_chars=done_chars, total_chunks=total_chunks,
                      pending_chunks=pending_chunks)

    def step(self, step, attempt=1, attempts=1):
        self.job.emit("step", step=step, attempt=attempt, attempts=attempts)

    def download(self, name, done_bytes, total_bytes):
        from folivox.tts.weights import DownloadMeter

        meter = self.meters.setdefault(name, DownloadMeter())
        speed, eta = meter.update(done_bytes, total_bytes, time.time())
        self.job.emit("download", name=name, done=done_bytes, total=total_bytes, speed=speed, eta=eta)

    def spend(self, chars, usd, cap):
        self.job.emit("spend", chars=chars, usd=usd, cap=cap)

    def layout(self, chapters):
        self.job.emit("layout", chapters=chapters)

    def chunk_started(self, chunk):
        self.job.emit("fragment", chapter=chunk.chapter + 1, idx=chunk.idx, key=chunk.key[:10], text=chunk.text[:90])

    def chunk_done(self, chunk, take, attempts):
        self.audio += take.duration
        self.synth += take.synth_seconds
        self.retakes += max(0, len(attempts) - 1)
        self.job.done_chars += len(chunk.source)
        self.job.emit("progress", done_chars=self.job.done_chars, total_chars=self.job.total_chars,
                      rtf=self.synth / self.audio if self.audio else 0, audio=self.audio, retakes=self.retakes,
                      chapter=chunk.chapter + 1, key=chunk.key[:10], text=chunk.text[:90], duration=take.duration,
                      score=take.score, attempts=len(attempts), chars=len(chunk.source))

    def chapter_built(self, index, title, duration):
        self.job.emit("chapter", index=index + 1, title=title, duration=duration)

    def timings(self, summary):
        self.job.emit("timings", **summary)


class Job:
    def __init__(self, kind: str, book_id: str, opts: RenderOptions):
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.book_id, self.opts = kind, book_id, opts
        self.state = "running"  # running | done | cancelled | error
        self.result: str | None = None
        self.error: str | None = None
        self.total_chars = self.done_chars = 0
        self.events: list[dict] = []
        self.cond = threading.Condition()
        self.cancel_requested = threading.Event()
        self.proc = None  # the render child process while it runs
        self.timings: dict | None = None  # where the render's time went (folivox.timing), as it reported it
        self.spawn: float | None = None  # seconds from starting the render process to the render's first line

    def emit(self, type_: str, **data) -> None:
        with self.cond:
            if type_ == "timings":
                self.timings = data
            self.events.append({"type": type_, "t": time.time(), **data})
            self.cond.notify_all()

    def breakdown(self) -> dict | None:
        """The render's stage timings with the process start; None before the render reports them."""
        if self.timings is None:
            return None
        out = {k: v for k, v in self.timings.items() if k != "started"}
        if self.spawn is not None:
            out["spawn"] = round(self.spawn, 3)
        return out

    def finish(self, state: str, type_: str, **data) -> None:
        """Set the final state and record the closing event atomically."""
        with self.cond:
            self.state = state
            self.events.append({"type": type_, "t": time.time(), **data})
            self.cond.notify_all()

    def wait_events(self, start: int, timeout: float = 15.0) -> tuple[list[dict], bool]:
        """Events from index ``start``; blocks up to ``timeout`` for new ones. Second item: no more will come."""
        with self.cond:
            if len(self.events) <= start and self.state == "running":
                self.cond.wait(timeout)
            new = self.events[start:]
            return new, self.state != "running" and start + len(new) >= len(self.events)

    def summary(self) -> dict:
        return {"id": self.id, "kind": self.kind, "book_id": self.book_id, "state": self.state,
                "result": self.result, "error": self.error, "done_chars": self.done_chars,
                "total_chars": self.total_chars, "timings": self.breakdown()}


class JobManager:
    def __init__(self, render: Callable | None = None, process_target: str = "folivox.pipeline:render"):
        self._render = render
        self._target = process_target  # "module:function" the render process runs (tests swap it)
        self.current: Job | None = None
        self.gen_current: Job | None = None  # a voice-generation job; never shown as the render job
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._warm_for: tuple | None = None  # the reader settings of the last job that borrowed a native server
        # Called with a job that finished done, before its "done" event, so a page that reads the book on that event
        # finds what the hook recorded. Its failures are logged and never fail the job.
        self.on_done: Callable[[Job], None] | None = None

    def _done(self, job: Job) -> None:
        if self.on_done is None:
            return
        try:
            self.on_done(job)
        except Exception:  # noqa: BLE001 — the audio is written; a bookkeeping failure must not turn it into an error
            from folivox import diag

            diag.event("job done hook failed", level=40, exc_info=True, job=job.id)

    def busy(self) -> bool:
        return any(j is not None and j.state == "running" for j in (self.current, self.gen_current))

    def start(self, kind: str, book_id: str, book, opts: RenderOptions) -> Job:
        """Start a render; in a child process unless a test injected its own ``render``."""
        with self._lock:
            if self.busy():
                raise RuntimeError("Another job is running")
            job = Job(kind, book_id, opts)
            self.jobs[job.id] = job
            self.current = job
        target = self._run if self._render is not None else self._run_process
        threading.Thread(target=target, args=(job, book), daemon=True, name=f"folivox-job-{job.id}").start()
        return job

    def _run_process(self, job: Job, book) -> None:
        lent: list = []  # the native servers lent to the render process
        try:
            self._run_process_inner(job, book, lent)
        except Exception as e:  # noqa: BLE001 — a failure to start must not leave the job "running" forever
            if job.state == "running":
                job.error = str(e) or type(e).__name__
                job.finish("error", "error", message=job.error)
        finally:
            _give_back(lent)
            from folivox import memory

            memory.release()  # whatever the parent picked up (the child's models went with the child)

    def _lend(self, job: Job, spec, lent: list) -> tuple[int, int] | None:
        """A native server for the render process, started (or found warm) here; None: the process starts its own,
        and reports what fails."""
        from folivox import diag
        from folivox.tts import native

        try:
            native.stop_idle(keep=spec)  # another reader's warm server would hold memory this one needs
            server = native.acquire(spec)
        except Exception as e:  # noqa: BLE001
            diag.event("native server not lent", level=30, job=job.id, error=str(e))
            return None
        lent.append(server)
        self._warm_for = _reader(job.opts)
        return server.port, server.proc.pid

    def _stop_warm(self, every: bool = False) -> None:
        """Stop the warm native servers nobody uses (``every``: all of them, as the studio exits)."""
        if "folivox.tts.native" in sys.modules:  # nothing was ever lent otherwise
            from folivox.tts import native

            if every:
                native.shutdown_all()
            else:
                native.stop_idle()
        self._warm_for = None

    def _run_process_inner(self, job: Job, book, lent: list) -> None:
        from folivox import diag

        if _reader(job.opts) != self._warm_for:
            self._stop_warm()  # a job with another reader (PyTorch, online, another engine) needs the memory
        ctx = mp.get_context("spawn")  # never fork a process that may hold CUDA or Metal state
        # A pipe, not a Queue: Queue.put hands the message to a feeder thread, so events sent just before a native
        # crash (os._exit, SIGSEGV) never reach the parent. Connection.send writes to the pipe synchronously.
        events, child_end = ctx.Pipe(duplex=False)
        answers, answer_end = ctx.Pipe(duplex=False)  # the replies to the child's requests for a native server
        cancel = ctx.Event()
        log = job.opts.resolved_work_dir() / "render-process.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        args = (self._target, book, job.opts, child_end, cancel, str(log), answers)
        proc = ctx.Process(target=_child, args=args, daemon=True, name=f"folivox-render-{job.id}")
        diag.event("job started", job=job.id, kind=job.kind, options=diag.options_summary(job.opts), process=True)
        t0 = time.time()
        proc.start()
        job.proc = proc
        child_end.close()  # only the child holds the write end, so its death shows up as EOF
        answers.close()
        final = None
        while final is None:
            if job.cancel_requested.is_set():
                cancel.set()
            try:
                if not events.poll(0.5):
                    if proc.is_alive():
                        continue
                    if not events.poll(1):  # the last messages may still be in the pipe
                        break
                msg = events.recv()
            except (EOFError, OSError):
                break  # every message sent before the child died has been read
            kind, type_, data = msg
            if kind == "lend":
                with contextlib.suppress(OSError):  # a child that died meanwhile shows up as EOF next
                    answer_end.send(self._lend(job, data, lent))
            elif kind == "event":
                if type_ == "timings" and data.get("started"):
                    job.spawn = max(0.0, data["started"] - t0)
                if type_ == "plan":
                    job.total_chars, job.done_chars = data["total_chars"], data["done_chars"]
                elif type_ == "progress":
                    job.done_chars = data["done_chars"]
                job.emit(type_, **data)
            else:
                final = (type_, data)
        events.close()
        answer_end.close()
        proc.join(timeout=30)
        if proc.is_alive():  # a child stuck after its last message would keep the models in memory
            proc.terminate()
            proc.join(timeout=5)
        _give_back(lent)  # before the job ends: the next job may keep or stop it
        secs = round(time.time() - t0, 1)
        _log_timings(job)
        if final is None:
            code = proc.exitcode
            tail = _tail(log)
            job.error = (f"The render process crashed (exit code {code}). Last output: {tail}" if tail else
                         f"The render process crashed (exit code {code}).")
            diag.event("job crashed", level=40, job=job.id, exitcode=code, tail=tail, seconds=secs)
            from folivox import gpu

            gpu.selftest_failed()  # it may have died of the GPU (a cuDNN or driver fault): test CUDA again next time
            print(f"folivox: {job.error}", file=sys.stderr)
            job.finish("error", "error", message=job.error)
            return
        state, data = final
        if state == "done":
            job.result = data["result"]
            diag.event("job finished", job=job.id, seconds=secs)
            self._done(job)
            job.finish("done", "done", result=job.result)
        elif state == "cancelled":
            diag.event("job cancelled", job=job.id, seconds=secs)
            job.finish("cancelled", "cancelled", **data)
        else:
            job.error = data["message"]
            diag.event("job failed", level=40, job=job.id, error=job.error, traceback=data.get("traceback"))
            job.finish("error", "error", message=job.error)

    def _run(self, job: Job, book) -> None:
        render = self._render
        if render is None:
            from folivox.pipeline import render
        from folivox import diag

        t0 = time.time()
        diag.event("job started", job=job.id, kind=job.kind, options=diag.options_summary(job.opts))
        try:
            result = render(book, job.opts, UIEvents(job))
            job.result = str(result)
            diag.event("job finished", job=job.id, seconds=round(time.time() - t0, 1))
            self._done(job)
            job.finish("done", "done", result=job.result)
        except CostCapReached as e:
            diag.event("job stopped at the spending cap", job=job.id)
            job.finish("cancelled", "cancelled", reason="cost_cap", message=str(e))
        except Cancelled:
            diag.event("job cancelled", job=job.id, seconds=round(time.time() - t0, 1))
            job.finish("cancelled", "cancelled")
        except Exception as e:  # noqa: BLE001 — report any failure to the browser
            job.error = str(e) or type(e).__name__
            diag.event("job failed", level=40, exc_info=True, job=job.id, error=job.error)
            job.finish("error", "error", message=job.error)
        finally:
            _log_timings(job)
            from folivox import memory

            memory.release()  # a paused studio should not keep the models (~20 GB) in memory

    def running_jobs(self) -> list[Job]:
        return [j for j in (self.current, self.gen_current) if j is not None and j.state == "running"]

    def cancel_all(self) -> None:
        """Ask every running job to stop; returns at once (safe in a signal handler)."""
        for job in self.running_jobs():
            job.cancel_requested.set()

    def stop_all(self, wait: float = 8.0) -> None:
        """Cancel every running job and, for a render process that does not stop in ``wait`` seconds, kill it:
        a studio that exits must not leave a child holding the models. The journal keeps the work resumable."""
        self.cancel_all()
        end = time.time() + wait
        for job in list(self.jobs.values()):
            while job.state == "running" and time.time() < end:
                time.sleep(0.05)
            proc = job.proc
            if proc is not None and proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        self._stop_warm(every=True)

    def start_task(self, job: Job, fn: Callable[[Job], str | None]) -> Job:
        """Run ``fn(job)`` in a worker thread as the current voice-generation job (events and cancel as a render)."""
        with self._lock:
            if self.busy():
                raise RuntimeError("Another job is running")
            self.jobs[job.id] = job
            self.gen_current = job
        self._stop_warm()  # its speech recogniser may need the memory

        def run():
            try:
                job.result = fn(job)
                job.finish("done", "done", result=job.result)
            except Cancelled:
                job.finish("cancelled", "cancelled")
            except Exception as e:  # noqa: BLE001 — report any failure to the browser
                job.error = str(e) or type(e).__name__
                job.finish("error", "error", message=job.error)

        threading.Thread(target=run, daemon=True, name=f"folivox-gen-{job.id}").start()
        return job


def _reader(opts: RenderOptions) -> tuple:
    """What picks a job's TTS server; a job with the same keeps the last job's warm server."""
    return opts.tts, opts.runtime, opts.tts_build


def _give_back(lent: list) -> None:
    """Release the servers lent to a render process that has ended: each stays warm for FOLIVOX_NATIVE_IDLE seconds."""
    if lent:
        from folivox.tts import native

        while lent:
            native.release(lent.pop())


class _Sender:
    """Child side of the events pipe: ``put`` is synchronous and thread-safe."""

    def __init__(self, conn):
        self._conn, self._lock = conn, threading.Lock()
        self._lend_lock = threading.Lock()

    def put(self, msg) -> None:
        with self._lock:
            self._conn.send(msg)

    def lender(self, answers):
        """Asks the studio for a native server (see folivox.tts.native.borrow_from) and waits for its answer."""
        def lend(spec):
            with self._lend_lock:  # one request at a time: the answers come back in order
                self.put(("lend", None, spec))
                try:
                    return answers.recv()
                except (EOFError, OSError):
                    return None
        return lend

    def close(self) -> None:
        self._conn.close()


class _ChildJob:
    """What ``UIEvents`` needs from a job, inside the render process: events go to the parent over a pipe."""

    def __init__(self, events, cancel):
        self._events, self.cancel_requested = events, cancel
        self.total_chars = self.done_chars = 0

    def emit(self, type_: str, **data) -> None:
        self._events.put(("event", type_, data))


def _log_timings(job: Job) -> None:
    """One line per job in the studio's log: where its time went."""
    summary = job.breakdown()
    if summary is None:
        return
    from folivox import diag, timing

    diag.event("job timings", job=job.id, kind=job.kind, summary=timing.line(summary), timings=summary)


def _tail(path: Path, lines: int = 6, limit: int = 600) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    keep = [ln.strip() for ln in text.replace("\r", "\n").splitlines() if ln.strip()][-lines:]
    return " | ".join(keep)[-limit:]


def _child(target: str, book, opts: RenderOptions, conn, cancel, log: str, answers=None) -> None:
    """Render process entry point. Native libraries write straight to fds 1 and 2: keep them in a log the
    parent quotes if the process dies without a word. ``answers``: the studio's replies when the process asks it for a
    native server."""
    events = _Sender(conn)
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    for std in (1, 2):
        os.dup2(fd, std)
    sys.stdout = open(1, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False)  # noqa: SIM115
    sys.stderr = open(2, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False)  # noqa: SIM115
    import importlib

    from folivox import offline

    offline.apply()  # the studio's offline mode, inherited through the environment: tell the hub libraries here too
    if answers is not None:
        from folivox.tts import native

        native.borrow_from(events.lender(answers))
    mod, _, fn = target.partition(":")
    try:
        render = getattr(importlib.import_module(mod), fn)
        result = render(book, opts, UIEvents(_ChildJob(events, cancel)))
        events.put(("final", "done", {"result": str(result)}))
    except CostCapReached as e:
        events.put(("final", "cancelled", {"reason": "cost_cap", "message": str(e)}))
    except Cancelled:
        events.put(("final", "cancelled", {}))
    except BaseException as e:  # noqa: BLE001 — report any failure to the parent
        import traceback

        traceback.print_exc()
        events.put(("final", "error", {"message": str(e) or type(e).__name__, "traceback": traceback.format_exc()}))
    finally:
        events.close()


def chapter_files(work_dir: Path) -> dict[int, Path]:
    d = work_dir / "chapters"
    return {int(p.stem): p for p in sorted(d.glob("*.flac"))} if d.exists() else {}

