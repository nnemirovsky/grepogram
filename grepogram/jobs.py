"""The jobs running on worker threads, and the wait for them that every teardown goes through.

A job writes through a SQLite connection while holding locks. Closing that connection under it
ends the process in a segmentation fault, and giving a lock up lets the next writer in while this
one is still writing. A repeated Ctrl-C tears the event loop down however the loop's own code is
shielded, so whatever can be reached that way calls :func:`drain` first:
:meth:`grepogram.db.Connection.close` (every index and ``research.db`` connection),
:func:`grepogram.sync.joined_to_thread` and :class:`grepogram.sync.SyncLock`.

It imports nothing of grepogram's, since :mod:`grepogram.db` imports it.
"""

import contextlib
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from types import FrameType
from typing import Any

NOTICE = "grepogram: finishing the current step before stopping, please wait"

_POOL = ThreadPoolExecutor(thread_name_prefix="grepogram")
"""A pool of its own, so a job that still waits for a thread can be cancelled (``asyncio`` hands
no such handle out for its default executor)."""
_running: "set[Future[Any]]" = set()
"""Every job submitted and not yet ended."""
_guard = threading.RLock()
_local = threading.local()
_noticed = False


def submit[T](job: Callable[[], T]) -> "Future[T]":
    """Run ``job`` on a worker thread."""

    def run() -> T:
        _local.in_job = True
        try:
            return job()
        finally:
            _local.in_job = False

    with _guard:
        future = _POOL.submit(run)
        _running.add(future)
    future.add_done_callback(_ended)
    return future


def _ended(future: "Future[Any]") -> None:
    global _noticed
    with _guard:
        _running.discard(future)
        if not _running:
            _noticed = False


def notice() -> None:
    """Say on stderr, once while the jobs last, that a stop is waiting for them."""
    global _noticed
    with _guard:
        if _noticed:
            return
        _noticed = True
    with contextlib.suppress(OSError, ValueError, RuntimeError):
        # RuntimeError: a signal handler met the write it interrupted
        sys.stderr.write(f"{NOTICE}\n")
        sys.stderr.flush()


def drain(*only: "Future[Any]") -> None:
    """Block until ``only``, or every job when none is named, have ended; one still waiting for
    a thread is cancelled instead. Ctrl-C does not cut the wait
    short. The pool stays usable. A no-op on a worker thread's own job, which may close a
    connection it opened and must not wait for itself or its neighbours."""
    if getattr(_local, "in_job", False):
        return
    while True:
        try:
            with _guard:
                waiting = list(only or _running)
            waiting = [job for job in waiting if not job.done() and not job.cancel()]
            if not waiting:
                return
            with _interrupts_held():
                notice()
                wait(waiting)
        except KeyboardInterrupt:
            continue


@contextlib.contextmanager
def _interrupts_held() -> Iterator[None]:
    """Keep SIGINT from raising while the block runs (on the main thread, the only one signals
    reach)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def hold(signum: int, frame: FrameType | None) -> None:
        notice()

    previous = signal.signal(signal.SIGINT, hold)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler if previous is None else previous)
