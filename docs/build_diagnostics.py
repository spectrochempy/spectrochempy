"""Uncaptured phase and stack diagnostics for documentation command-line tools."""

import faulthandler
import sys
import threading
import time
import traceback
from contextlib import contextmanager


@contextmanager
def _phase(name):
    started = time.monotonic()
    stream = sys.__stderr__
    print(f"[docs-build] START {name}", file=stream, flush=True)
    outcome = "OK"
    try:
        yield
    except BaseException as error:
        if not (isinstance(error, SystemExit) and error.code in (None, 0)):
            outcome = "FAILED"
            traceback.print_exc(file=stream)
        raise
    finally:
        print(
            f"[docs-build] {outcome} {name} ({time.monotonic() - started:.1f}s)",
            file=stream,
            flush=True,
        )


@contextmanager
def _diagnostics(interval=120):
    # CPython's native dump_traceback_later watchdog can walk frames while
    # they change. Request each dump from a Python thread holding the GIL.
    # A native call holding the GIL will delay the report until it returns.
    stopped = threading.Event()
    stream = sys.__stderr__

    def report():
        while not stopped.wait(interval):
            print(
                "[docs-build] Still running. Thread stacks follow.",
                file=stream,
                flush=True,
            )
            faulthandler.dump_traceback(file=stream, all_threads=True)

    worker = threading.Thread(target=report, name="docs-diagnostics", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stopped.set()
        worker.join()
