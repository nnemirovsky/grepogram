"""The jobs running on worker threads, and the wait for them that every teardown goes through.

A job writes through a SQLite connection while holding locks. Closing that connection under it
ends the process in a segmentation fault, and giving a lock up lets the next writer in while this
one is still writing. A repeated Ctrl-C tears the event loop down however the loop's own code is
shielded, so whatever can be reached that way calls :func:`drain` first:
:meth:`grepogram.db.Connection.close` (every index and ``research.db`` connection),
:func:`grepogram.sync.joined_to_thread` and :class:`grepogram.sync.SyncLock`.

A step may also never end, so there is a way out: the :data:`FORCE_AFTER`-th signal of one wait
ends the process (:func:`press`) without closing a connection or releasing a lock, so the writer
dies with it, which the next run repairs like any killed process.

It imports nothing of grepogram's, since :mod:`grepogram.db` imports it.
"""

import contextlib
import os
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from types import FrameType
from typing import Any

NOTICE = "grepogram: finishing the current step, please wait"
FORCE_AFTER = 3
"""Which signal of one wait ends the process. An impatient double press stays short of it."""
STOPPED = "grepogram: stopping at once, the next run repairs what was left unfinished"
EXIT_CODE = 130

_POOL = ThreadPoolExecutor(thread_name_prefix="grepogram")
"""A pool of its own, so a job that still waits for a thread can be cancelled (``asyncio`` hands
no such handle out for its default executor)."""
_running: "set[Future[Any]]" = set()
"""Every job submitted and not yet ended."""
_guard = threading.RLock()
_local = threading.local()
_noticed = False
_presses = 0
_watchers = 0
_watched: Any = None
"""The SIGINT handler :func:`watching` stands in front of."""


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
    global _noticed, _presses
    with _guard:
        _running.discard(future)
        if not _running:
            _noticed = False
            _presses = 0


def notice() -> None:
    """Say on stderr, once while the jobs last, that something is waiting for them to finish."""
    global _noticed
    with _guard:
        if _noticed:
            return
        _noticed = True
    left = FORCE_AFTER - _presses
    times = "once more" if left == 1 else f"{left} more times"
    _say(f"{NOTICE} (press Ctrl-C {times} to stop at once)")


def _say(line: str) -> None:
    with contextlib.suppress(OSError, ValueError, RuntimeError):
        # RuntimeError: a signal handler met the write it interrupted
        sys.stderr.write(f"{line}\n")
        sys.stderr.flush()


def press() -> None:
    """Count one signal asking the process to stop, and end it at the :data:`FORCE_AFTER`-th:
    ``os._exit`` runs no teardown, so nothing is closed or unlocked under a job. The count starts
    over once no job is left."""
    global _presses
    _presses += 1
    if _presses >= FORCE_AFTER:
        _say(STOPPED)
        os._exit(EXIT_CODE)


def counting[F: Callable[..., None]](handler: F) -> F:
    """Mark a signal handler that calls :func:`press` itself and never raises: :func:`drain` and
    :func:`watching` leave it installed."""
    handler.counts_presses = True  # type: ignore[attr-defined]
    return handler


@contextlib.contextmanager
def watching() -> Iterator[None]:
    """Count the SIGINTs that arrive while a job runs inside the block, then hand each to the
    handler that was there, so those an event loop takes count like the ones :func:`drain` takes.
    Blocks may overlap without nesting: the first one in installs, the last one out restores."""
    global _watchers, _watched
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    if _watchers == 0:
        current = signal.getsignal(signal.SIGINT)
        if callable(current) and not hasattr(current, "counts_presses"):
            _watched = current
            signal.signal(signal.SIGINT, _count_and_pass_on)
    _watchers += 1
    try:
        yield
    finally:
        _watchers -= 1
        if _watchers == 0 and signal.getsignal(signal.SIGINT) is _count_and_pass_on:
            signal.signal(signal.SIGINT, _watched)


def _count_and_pass_on(signum: int, frame: FrameType | None) -> None:
    if _running:
        press()
    _watched(signum, frame)


def drain(*only: "Future[Any]") -> None:
    """Block until ``only``, or every job when none is named, have ended; one still waiting for
    a thread is cancelled instead. Ctrl-C does not cut the wait short: only :func:`press` ending
    the process does. The pool stays usable. A no-op on a worker thread's own job, which may
    close a connection it opened and must not wait for itself or its neighbours."""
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
    if threading.current_thread() is not threading.main_thread() or hasattr(
        signal.getsignal(signal.SIGINT), "counts_presses"
    ):
        yield
        return

    def hold(signum: int, frame: FrameType | None) -> None:
        press()
        notice()

    previous = signal.signal(signal.SIGINT, hold)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler if previous is None else previous)
