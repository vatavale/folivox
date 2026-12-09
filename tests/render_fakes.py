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
