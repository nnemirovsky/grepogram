"""Repeated Ctrl-C while a worker thread writes: nothing is closed or unlocked under it."""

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

from grepogram import config
from grepogram.models import Config, ResearchCfg, Source, TelegramCfg
from grepogram.paths import Paths

NOTICE = "finishing the current step"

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


@pytest.mark.parametrize("times", [1, 2, 3, 4])
@pytest.mark.parametrize("command", [CLI_SYNC, CLI_RESEARCH], ids=["sync", "research-run"])
def test_repeated_ctrl_c_lets_the_cli_step_finish(home: Path, command: str, times: int) -> None:
    with _process(home, LANE + command) as (process, lines):
        lines.wait_for("STARTED")
        _interrupt(process, lines, times)
        _finishes_the_step(home, process, lines)


@pytest.mark.parametrize("times", [3, 4])
def test_repeated_ctrl_c_lets_the_http_server_step_finish(home: Path, times: int) -> None:
    call = (
        '{"jsonrpc":"2.0","id":1,"method":"tools/call",'
        '"params":{"name":"sources_remove","arguments":{"target":"chat:@news"}}}'
    )
    headers = {"content-type": "application/json", "accept": "application/json, text/event-stream"}

    def post(url: str) -> None:
        with contextlib.suppress(httpx.HTTPError), httpx.Client(trust_env=False) as client:
            client.post(url, content=call, headers=headers, timeout=60)

    with _process(home, HTTP) as (process, lines):
        running = lines.wait_for("Uvicorn running on")
        url = running.split("Uvicorn running on ")[1].split()[0] + "/mcp"
        sender = threading.Thread(target=post, args=(url,))
        sender.start()
        try:
            lines.wait_for("STARTED")
            # the server has no notice to print until something waits on the job
            process.send_signal(signal.SIGINT)
            for _ in range(times - 1):
                time.sleep(0.2)
                process.send_signal(signal.SIGINT)
            lines.wait_for(NOTICE)
            _finishes_the_step(home, process, lines)
        finally:
            (home / "release").touch()
            sender.join(60)
