"""Render stand-ins for the render-process tests: imported by name inside a spawned child."""

import os
import sys


def ok(book, opts, events):
    events.stage("load", "Loading")
    events.plan(10, 0, 1, 1)
    return opts.output


def timed(book, opts, events):
    """Reports its stage timings as a render does, stamped with when it started."""
    import time

    events.timings({"v": 1, "wall": 0.0, "stages": {"synth": 0.0}, "idle": 0.0, "started": time.time()})
    return opts.output


def fail(book, opts, events):
    raise RuntimeError("no voice")


def crash(book, opts, events):
    events.stage("load", "Loading")
    print("Could not load symbol cudnnGetLibConfig. Error code 127", file=sys.stderr, flush=True)
    os._exit(3)


def slow(book, opts, events):
    import time

    from folivox.pipeline import Cancelled

    events.stage("load", "Loading")
    for _ in range(600):
        if events.cancelled():
            raise Cancelled()
        time.sleep(0.1)


def deaf(book, opts, events):
    """A render that never looks at the cancel flag (a model call stuck in native code)."""
    import time

    events.stage("load", "Loading")
    time.sleep(600)


def native(book, opts, events):
    """One fragment on the native CosyVoice 3 engine, its server set up by the test (tests/native_fakes.py)."""
    from pathlib import Path

    from folivox.tts import native
    from folivox.tts.voice import Voice

    native.reference_wav = lambda voice, rate=None: voice.wav  # no ffmpeg: the test's reference is a WAV already
    events.stage("load", "Loading")
    eng = native.NativeCosyVoiceEngine()
    try:
        eng.synthesize("One fragment.", Voice(Path(os.environ["FAKE_REF"]), "A reference.", 6.0))
    finally:
        eng.close()
    return opts.output
