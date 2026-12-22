"""Repeated signals while a worker thread writes: nothing is closed or unlocked under it, and the
third one ends a process whose job never ends."""

import contextlib
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from grepogram import config, db
from grepogram.models import ChatRow, Config, MessageRow, ResearchCfg, Source, TelegramCfg
from grepogram.paths import Paths

NOTICE = "finishing the current step"
STOPPED = "stopping at once"

# Runs on a worker thread until the test creates `release`, using both databases all along, then
# records whether the sync lock was still held.
JOB = """
import pathlib, sys, time
from grepogram import db, sync
from grepogram.paths import Paths

home = pathlib.Path(sys.argv.pop(1))
paths = Paths.from_env()

def step(conns):
    print("STARTED", file=sys.stderr, flush=True)
    while not (home / "release").exists():
        for conn in conns:
            with db.transaction(conn):
                conn.execute("SELECT 1")
        time.sleep(0.01)
    for conn in conns:
        conn.execute("SELECT 1")
    try:
        with sync.SyncLock(paths):
            held = "free"
    except sync.SyncInProgress:
        held = "held"
    (home / "done").write_text(held)
"""

# The shape of a sync: the lock outside, the job in a lane task of its own.
LANE = """
import asyncio
from grepogram import cli, research, tg

async def lane(conns):
    with sync.SyncLock(paths):
        async with asyncio.TaskGroup() as group:
            group.create_task(sync.joined_to_thread(lambda: step(conns), always=True))

tg.make_clients = lambda cfg, paths: None
"""

CLI_SYNC = """
async def fake(accounts, conn, current, paths, budget, embedder):
    await lane([conn])

cli._run_sync = fake
cli.app(["sync"])
"""

CLI_RESEARCH = """
async def fake(accounts, rdb, conn, cfg, paths, session, embedder):
    await lane([conn, rdb])

research.active_session = lambda rdb, session_id: None
cli._research_run = fake
cli.app(["research", "run", "1"])
"""

HTTP = """
from grepogram import mcp as tools

def slow(state, parsed):
    with sync.SyncLock(paths):
        step([state.conn, state.research_store(state.config())])
    return {}

tools._remove_source = slow
tools.SHUTDOWN_GRACE_S = 0
tools.main(["--http", "--port", "0"])
"""

STDIO = """
from grepogram import mcp as tools

def slow(state, parsed):
    with sync.SyncLock(paths):
        step([state.conn, state.research_store(state.config())])
    return {}

tools._remove_source = slow
tools.main([])
"""

# A real index step, stuck inside its transaction once the units and index rows are written.
INDEX = """
import asyncio
from grepogram import cli, config, db, tg
from grepogram.models import SyncReport

tg.make_clients = lambda cfg, paths: None

def stuck(conn, ids):
    print("STARTED", file=sys.stderr, flush=True)
    time.sleep(3600)

async def fake(accounts, conn, current, paths, budget, embedder):
    with sync.SyncLock(paths):
        await sync.index_pending(conn, config.load(paths), db.get_chat(conn, CHAT))
    return SyncReport()

db.mark_indexed = stuck
cli._run_sync = fake
cli.app(["sync"])
"""

CHAT = -1001000000001
CALL = (
    '{"jsonrpc":"2.0","id":1,"method":"tools/call",'
    '"params":{"name":"sources_remove","arguments":{"target":"chat:@news"}}}'
)
INITIALIZE = (
    '{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-06-18",'
    '"capabilities":{},"clientInfo":{"name":"test","version":"1"}}}'
)
INITIALIZED = '{"jsonrpc":"2.0","method":"notifications/initialized"}'


@pytest.fixture
def home(tmp_home: Path) -> Path:
    cfg = Config(
        telegram=TelegramCfg(api_id=1, api_hash="hash"),
        research=ResearchCfg(enabled=True),
        sources=[Source(chat="@news")],
    )
    config.save(cfg, Paths.from_env())
    return tmp_home


@contextlib.contextmanager
def _process(home: Path, code: str) -> Iterator[tuple[subprocess.Popen[str], "Lines"]]:
    env = {**os.environ, "GREPOGRAM_HOME": str(home), "GREPOGRAM_FAKE_MODELS": "1"}
    env.pop("GREPOGRAM_MCP_TOKEN", None)
    process = subprocess.Popen(
        [sys.executable, "-c", JOB + code, str(home)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    lines = Lines(process)
    try:
        yield process, lines
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(30)
        lines.reader.join(30)


class Lines:
    """The stderr of a process, read as it comes."""

    def __init__(self, process: "subprocess.Popen[str]") -> None:
        self.all: list[str] = []
        self._new: queue.Queue[str] = queue.Queue()
        self.reader = threading.Thread(target=self._read, args=(process,))
        self.reader.start()

    def _read(self, process: "subprocess.Popen[str]") -> None:
        assert process.stderr is not None
        for line in process.stderr:
            self.all.append(line)
            self._new.put(line)

    def wait_for(self, text: str) -> str:
        deadline = time.monotonic() + 60
        while True:
            try:
                line = self._new.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise AssertionError(f"no {text!r} in:\n{''.join(self.all)}") from None
            if text in line:
                return line


def _interrupt(process: "subprocess.Popen[str]", lines: Lines, times: int) -> None:
    process.send_signal(signal.SIGINT)
    lines.wait_for(NOTICE)
    for _ in range(times - 1):
        time.sleep(0.2)  # apart, so that they are not delivered as one
        process.send_signal(signal.SIGINT)
    time.sleep(0.2)


def _finishes_the_step(home: Path, process: "subprocess.Popen[str]", lines: Lines) -> None:
    assert process.poll() is None, "".join(lines.all)
    (home / "release").touch()
    code = process.wait(30)
    lines.reader.join(30)
    output = "".join(lines.all)
    assert code >= 0 or code == -signal.SIGINT, output
    assert (home / "done").read_text() == "held", output
    assert "ProgrammingError" not in output
    assert sum(NOTICE in line for line in lines.all) == 1, output


def _insist(process: "subprocess.Popen[str]", lines: Lines, *signals: signal.Signals) -> None:
    """Send ``signals`` in turn until the process is gone, and check that it forced its way out.
    It keeps sending, since signals sent close together can arrive as one."""
    deadline = time.monotonic() + 30
    sent = 0
    while process.poll() is None:
        assert time.monotonic() < deadline, "".join(lines.all)
        process.send_signal(signals[sent % len(signals)])
        sent += 1
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(0.2)
    lines.reader.join(30)
    output = "".join(lines.all)
    assert process.returncode == 130, output
    assert STOPPED in output, output


@contextlib.contextmanager
def _http_call(home: Path) -> Iterator[tuple["subprocess.Popen[str]", Lines]]:
    """An HTTP server with a ``sources_remove`` call whose job is running."""
    headers = {"content-type": "application/json", "accept": "application/json, text/event-stream"}

    def post(url: str) -> None:
        with contextlib.suppress(httpx.HTTPError), httpx.Client(trust_env=False) as client:
            client.post(url, content=CALL, headers=headers, timeout=60)

    with _process(home, HTTP) as (process, lines):
        running = lines.wait_for("Uvicorn running on")
        url = running.split("Uvicorn running on ")[1].split()[0] + "/mcp"
        sender = threading.Thread(target=post, args=(url,))
        sender.start()
        try:
            lines.wait_for("STARTED")
            yield process, lines
        finally:
            (home / "release").touch()
            if process.poll() is None:
                process.kill()
            sender.join(60)


@contextlib.contextmanager
def _stdio_call(home: Path) -> Iterator[tuple["subprocess.Popen[str]", Lines]]:
    """A stdio server with a ``sources_remove`` call whose job is running."""
    with _process(home, STDIO) as (process, lines):
        assert process.stdin is not None
        process.stdin.write(f"{INITIALIZE}\n{INITIALIZED}\n{CALL}\n")
        process.stdin.flush()
        lines.wait_for("STARTED")
        yield process, lines


@pytest.mark.parametrize("times", [1, 2])
@pytest.mark.parametrize("command", [CLI_SYNC, CLI_RESEARCH], ids=["sync", "research-run"])
def test_repeated_ctrl_c_lets_the_cli_step_finish(home: Path, command: str, times: int) -> None:
    with _process(home, LANE + command) as (process, lines):
        lines.wait_for("STARTED")
        _interrupt(process, lines, times)
        _finishes_the_step(home, process, lines)


@pytest.mark.parametrize("command", [CLI_SYNC, CLI_RESEARCH], ids=["sync", "research-run"])
def test_the_third_ctrl_c_leaves_a_cli_step_that_never_ends(home: Path, command: str) -> None:
    with _process(home, LANE + command) as (process, lines):
        lines.wait_for("STARTED")
        _insist(process, lines, signal.SIGINT)
    assert not (home / "done").exists()


@pytest.mark.parametrize(
    "signals",
    [[signal.SIGINT], [signal.SIGTERM], [signal.SIGINT, signal.SIGINT], [signal.SIGTERM] * 2],
    ids=["int", "term", "int-int", "term-term"],
)
def test_the_http_server_finishes_its_step_before_it_stops(
    home: Path, signals: list[signal.Signals]
) -> None:
    with _http_call(home) as (process, lines):
        for number, sent in enumerate(signals):
            if number:
                time.sleep(0.2)  # apart, so that they are not delivered as one
            process.send_signal(sent)
        lines.wait_for(NOTICE)
        _finishes_the_step(home, process, lines)


@pytest.mark.parametrize(
    "signals",
    [[signal.SIGINT], [signal.SIGTERM], [signal.SIGTERM, signal.SIGINT]],
    ids=["int", "term", "mixed"],
)
def test_repeated_signals_leave_an_http_server_whose_step_never_ends(
    home: Path, signals: list[signal.Signals]
) -> None:
    with _http_call(home) as (process, lines):
        _insist(process, lines, *signals)
    assert not (home / "done").exists()


def test_the_third_ctrl_c_leaves_a_stdio_server_whose_step_never_ends(home: Path) -> None:
    with _stdio_call(home) as (process, lines):
        _insist(process, lines, signal.SIGINT)
    assert not (home / "done").exists()


def test_a_run_after_a_forced_exit_repairs_the_index(home: Path) -> None:
    paths = Paths.from_env()
    conn = db.connect(paths)
    try:
        db.migrate(conn)
        db.upsert_chat(conn, ChatRow(id=CHAT, type="supergroup", title="News"))
        rows = [MessageRow(chat_id=CHAT, msg_id=n, date=n, text=f"word{n}") for n in range(1, 51)]
        db.upsert_messages(conn, rows)
    finally:
        conn.close()

    with _process(home, f"CHAT = {CHAT}\n" + INDEX) as (process, lines):
        lines.wait_for("STARTED")
        _insist(process, lines, signal.SIGINT)

    again = INDEX.replace("db.mark_indexed = stuck\n", "")
    with _process(home, f"CHAT = {CHAT}\n" + again) as (process, lines):
        assert process.wait(60) == 0, "".join(lines.all)

    conn = db.connect(paths)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.unindexed_message_ids(conn, CHAT) == []
        assert conn.execute("SELECT count(*) FROM msg_fts").fetchone()[0] == 50
        assert conn.execute("SELECT count(*) FROM units").fetchone()[0] > 0
    finally:
        conn.close()
