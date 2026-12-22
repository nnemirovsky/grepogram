"""The remote pass of :func:`grepogram.index.embed_dirty_units`: what one unit, a dead endpoint,
a rate limit or a swapped model may cost."""

import asyncio
import dataclasses
import json
import random
import sqlite3
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from grepogram import cli, config, db, index, remote, sync
from grepogram.embed import FAKE_DIM, FakeEmbedder, OpenAIEmbedder
from grepogram.models import ChatRow, Config, ModelsCfg, SyncReport, UnitRow
from grepogram.paths import Paths
from grepogram.remote import RemoteError
from grepogram.sync import SyncBudget
from tests.fakes import (
    DyingEndpoint,
    inputs_of,
    like_the_fake,
    openai_embedder,
    vec_rowids,
    vectors_answer,
    with_consent,
)
from tests.fixtures import chat_ru

CHAT = -1001000000900
PROBE = ["grepogram"]


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    return Paths.under(tmp_path / "home")


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _add(conn: sqlite3.Connection, texts: list[str]) -> list[int]:
    if db.get_chat(conn, CHAT) is None:
        db.upsert_chat(conn, ChatRow(id=CHAT, type="supergroup"))
    return db.insert_units(
        conn,
        [
            UnitRow(
                chat_id=CHAT,
                kind="window",
                msg_id_start=n,
                msg_id_end=n,
                msg_ids=[n],
                date_start=n,
                date_end=n,
                text=text,
            )
            for n, text in enumerate(texts, start=db.unit_totals(conn)[0] + 1)
        ],
    )


def _fine(count: int, word: str = "apple") -> list[str]:
    return [f"{word}{n} bank account" for n in range(count)]


type Failure = Callable[[list[str]], httpx.Response]


def _status(code: int) -> Failure:
    return lambda texts: httpx.Response(code)


def _vector_of(value: object) -> Failure:
    def answer(texts: list[str]) -> httpx.Response:
        rows: list[list[object]] = [list(row) for row in like_the_fake(texts)]
        rows = [
            [value] * FAKE_DIM if "POISON" in t else r for t, r in zip(texts, rows, strict=True)
        ]
        return vectors_answer(rows)  # type: ignore[arg-type]

    return answer


def _raising(error: type[httpx.RequestError]) -> Failure:
    def answer(texts: list[str]) -> httpx.Response:
        raise error("boom")

    return answer


FAILURES: dict[str, Failure] = {
    "400": _status(400),
    "404": _status(404),
    "500": _status(500),
    "503": _status(503),
    "not json": lambda texts: httpx.Response(200, content=b"<html>"),
    "null": _vector_of(None),
    "nan": _vector_of(float("nan")),
    "zero": _vector_of(0.0),
    "timeout": _raising(httpx.ReadTimeout),
    "broken off": _raising(httpx.RemoteProtocolError),
}


class Endpoint:
    """Fails a request that holds a POISON text the way ``failure`` says; ``shift`` turns every
    vector into another space, ``on_send`` sees each request first."""

    def __init__(
        self,
        failure: Failure | None = None,
        on_send: Callable[[list[str]], httpx.Response | None] | None = None,
    ) -> None:
        self.failure = failure or _status(500)
        self.on_send = on_send
        self.shift = 0
        self.requests: list[list[str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        self.requests.append(texts)
        if self.on_send is not None and (early := self.on_send(texts)) is not None:
            return early
        if any("POISON" in text for text in texts):
            return self.failure(texts)
        rows = like_the_fake(texts)
        return vectors_answer([row[self.shift :] + row[: self.shift] for row in rows])

    def sent(self, word: str) -> int:
        return sum(any(word in text for text in texts) for texts in self.requests)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda seconds: None)


def _failed(conn: sqlite3.Connection) -> int:
    return db.embed_progress(conn)[1]


# --- one unit never blocks the queue ---------------------------------------------------------


@pytest.mark.parametrize("kind", FAILURES)
def test_a_poisoned_first_unit_never_blocks_the_queue(conn: sqlite3.Connection, kind: str) -> None:
    bad = _add(conn, ["POISON"])
    _add(conn, _fine(20))
    endpoint = Endpoint(FAILURES[kind])
    runs = [index.embed_dirty_units(conn, openai_embedder(endpoint)) for _ in range(3)]
    assert runs == [20, 0, 0]
    assert [unit.id for unit in db.get_dirty_units(conn, 50)] == bad
    assert _failed(conn) == 1


@pytest.mark.parametrize("kind", FAILURES)
def test_budgeted_passes_get_past_a_poisoned_unit_and_stop_sending_it(
    conn: sqlite3.Connection, kind: str
) -> None:
    _add(conn, ["POISON"])
    _add(conn, _fine(20))
    clock = Clock()

    def spend(texts: list[str]) -> None:
        slow = kind == "timeout" and any("POISON" in text for text in texts)
        clock.now += 30.0 if slow else 0.01

    endpoint = Endpoint(FAILURES[kind], on_send=spend)
    for _ in range(3):
        index.embed_dirty_units(
            conn, openai_embedder(endpoint), budget=SyncBudget(20.0, clock=clock)
        )
    assert db.count_dirty_units(conn) == 1
    seen = endpoint.sent("POISON")
    index.embed_dirty_units(conn, openai_embedder(endpoint), budget=SyncBudget(20.0, clock=clock))
    assert endpoint.sent("POISON") == seen


def test_a_server_too_slow_for_a_full_batch_is_sent_smaller_ones(
    conn: sqlite3.Connection,
) -> None:
    _add(conn, _fine(32))

    def slow(texts: list[str]) -> None:
        if len(texts) > 4:
            raise httpx.ReadTimeout("slow")

    endpoint = Endpoint(on_send=slow)
    assert index.embed_dirty_units(conn, openai_embedder(endpoint, batch=16)) == 32
    assert sum(len(texts) == 8 for texts in endpoint.requests) == remote.BACKGROUND_BUDGET.tries
    assert max(len(texts) for texts in endpoint.requests) == 8


# --- a dead or misconfigured endpoint --------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "requests"),
    [
        ("400", 2),
        ("404", 2),
        ("500", 4),
        ("not json", 2),
        ("timeout", 4),
        ("broken off", 4),
        ("connect", 3),
    ],
)
def test_a_dead_endpoint_stops_the_pass_early_and_marks_nothing(
    conn: sqlite3.Connection, kind: str, requests: int
) -> None:
    _add(conn, _fine(100))
    failure = FAILURES.get(kind) or _raising(httpx.ConnectError)
    endpoint = Endpoint(on_send=failure)
    with pytest.raises(RemoteError):
        index.embed_dirty_units(conn, openai_embedder(endpoint))
    # the unit, once, and the probe after it unless no connection was made
    assert len(endpoint.requests) == requests
    assert [len(texts) for texts in endpoint.requests] == [1] * requests
    assert (db.count_dirty_units(conn), _failed(conn)) == (100, 0)


def test_an_endpoint_that_takes_only_the_probe_has_every_unit_set_aside(
    conn: sqlite3.Connection,
) -> None:
    _add(conn, _fine(100))
    endpoint = Endpoint(on_send=lambda t: None if t == PROBE else httpx.Response(500))
    assert index.embed_dirty_units(conn, openai_embedder(endpoint)) == 0
    assert _failed(conn) == 100
    mended = openai_embedder(Endpoint())
    assert index.embed_dirty_units(conn, mended) == 100


def test_an_endpoint_that_dies_among_single_requests_marks_nothing(
    conn: sqlite3.Connection,
) -> None:
    _add(conn, _fine(100))
    probes: list[int] = []

    def dies(texts: list[str]) -> httpx.Response:
        if texts == PROBE and not probes:
            probes.append(1)
            return vectors_answer(like_the_fake(texts))
        return httpx.Response(503)

    with pytest.raises(RemoteError, match="503"):
        index.embed_dirty_units(conn, openai_embedder(Endpoint(on_send=dies)))
    assert _failed(conn) == 0


@pytest.mark.parametrize("status", [401, 403, 429])
def test_a_refused_key_or_spent_quota_stops_at_once(conn: sqlite3.Connection, status: int) -> None:
    _add(conn, _fine(20))
    endpoint = Endpoint(on_send=lambda t: httpx.Response(status, headers={"Retry-After": "900"}))
    with pytest.raises(RemoteError, match=str(status)):
        index.embed_dirty_units(conn, openai_embedder(endpoint), wait=cli._QuotaWaits(conn))
    assert len(endpoint.requests) == 1
    assert _failed(conn) == 0


# --- failed units never starve new ones ------------------------------------------------------


def test_refused_units_do_not_use_up_every_budget(conn: sqlite3.Connection) -> None:
    _add(conn, [f"POISON {n}" for n in range(120)])
    _add(conn, _fine(5, "fresh"))
    clock = Clock()

    def spend(texts: list[str]) -> None:
        clock.now += 0.02

    endpoint = Endpoint(_status(413), on_send=spend)
    for _ in range(4):
        index.embed_dirty_units(
            conn, openai_embedder(endpoint), budget=SyncBudget(1.5, clock=clock)
        )
    assert db.count_dirty_units(conn) == _failed(conn) == 120
    _add(conn, _fine(5, "later"))
    before = endpoint.sent("POISON")
    budget = SyncBudget(1.5, clock=clock)
    assert index.embed_dirty_units(conn, openai_embedder(endpoint), budget=budget) == 5
    assert endpoint.sent("POISON") == before


@pytest.mark.parametrize(
    ("per_minute", "poisoned", "batch"),
    [(3, 0, 4), (3, 1, 4), (5, 3, 4), (10, 1, 32), (10, 9, 32), (3, 0, 1)],
)
def test_every_rate_limit_window_makes_progress(
    conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
    per_minute: int,
    poisoned: int,
    batch: int,
) -> None:
    _add(conn, [f"POISON {n}" for n in range(poisoned)])
    _add(conn, _fine(100))
    used = [0]

    def limit(texts: list[str]) -> httpx.Response | None:
        used[0] += 1
        if used[0] > per_minute:
            return httpx.Response(429, headers={"Retry-After": "60"})
        return None

    monkeypatch.setattr("time.sleep", lambda seconds: used.__setitem__(0, 0))
    endpoint = Endpoint(_status(413), on_send=limit)
    done = index.embed_dirty_units(
        conn, openai_embedder(endpoint, batch), wait=cli._QuotaWaits(conn)
    )
    assert done == 100
    assert db.count_dirty_units(conn) == poisoned


# --- a failed unit is not lost ---------------------------------------------------------------


def test_a_failed_unit_is_tried_last_by_embed_and_again_after_a_settings_change(
    conn: sqlite3.Connection,
) -> None:
    _add(conn, ["POISON"])
    index.embed_dirty_units(
        conn, openai_embedder(Endpoint(on_send=lambda t: None, failure=_status(400)))
    )
    _add(conn, _fine(3))
    endpoint = Endpoint(_status(400))
    index.embed_dirty_units(conn, openai_embedder(endpoint))
    order = [n for n, texts in enumerate(endpoint.requests) if "POISON" in texts]
    assert order and order[0] > 0
    budgeted = Endpoint(_status(400))
    index.embed_dirty_units(conn, openai_embedder(budgeted), budget=SyncBudget())
    assert budgeted.requests == []
    mended = Endpoint(on_send=lambda t: vectors_answer(like_the_fake(t)))
    changed = openai_embedder(mended, max_seq_length=256)
    assert index.embed_dirty_units(conn, changed, budget=SyncBudget()) == 1
    assert db.embed_progress(conn) == (0, 0)


def test_a_reembed_forgets_what_failed(conn: sqlite3.Connection) -> None:
    ids = _add(conn, ["POISON"])
    db.set_embed_failed(conn, ids, "x")
    db.set_embed_slow(conn, ids)
    db.reset_embedded(conn)
    assert db.embed_progress(conn) == (1, 0)
    assert db.slow_unit_ids(conn, "x") == []
    assert db.fresh_unit_ids(conn, "x") == ids


# --- parity of a remote embedder -------------------------------------------------------------


def _stored(conn: sqlite3.Connection, texts: list[str]) -> Endpoint:
    """An index of ``texts`` the endpoint's own space wrote, plus one unit still to embed."""
    _add(conn, texts)
    endpoint = Endpoint()
    index.ensure_embedding_space(conn, FakeEmbedder())
    index.embed_dirty_units(conn, FakeEmbedder())
    _add(conn, _fine(1, "new"))
    return endpoint


def test_a_repaired_endpoint_writes_at_once(conn: sqlite3.Connection) -> None:
    endpoint = _stored(conn, _fine(20))
    endpoint.shift = 1
    with pytest.raises(index.QueryParityError, match="mean cosine"):
        index.embed_dirty_units(conn, openai_embedder(endpoint))
    endpoint.shift = 0
    assert index.embed_dirty_units(conn, openai_embedder(endpoint)) == 1


def test_an_endpoint_swapped_at_the_same_url_writes_nothing(conn: sqlite3.Connection) -> None:
    endpoint = _stored(conn, _fine(20))
    assert index.embed_dirty_units(conn, openai_embedder(endpoint)) == 1
    _add(conn, _fine(1, "more"))
    endpoint.shift = 1
    with pytest.raises(index.QueryParityError):
        index.embed_dirty_units(conn, openai_embedder(endpoint))
    assert db.count_dirty_units(conn) == 1
    with pytest.raises(index.QueryParityError):
        index.check_query_parity(conn, openai_embedder(endpoint), remote.QUERY_BUDGET)


def test_a_search_measures_a_failed_parity_again_only_after_a_while(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint = _stored(conn, _fine(20))
    now = [1000.0]
    monkeypatch.setattr("time.time", lambda: now[0])
    endpoint.shift = 1
    for _ in range(2):
        with pytest.raises(index.QueryParityError):
            index.check_query_parity(conn, openai_embedder(endpoint), remote.QUERY_BUDGET)
    assert len(endpoint.requests) == 1
    endpoint.shift = 0
    now[0] += index.PARITY_RETRY_S + 1
    index.check_query_parity(conn, openai_embedder(endpoint), remote.QUERY_BUDGET)
    assert len(endpoint.requests) == 2


@pytest.mark.parametrize("kind", ["400", "500", "null", "timeout"])
def test_a_sampled_text_the_endpoint_will_not_take_is_skipped(
    conn: sqlite3.Connection, kind: str
) -> None:
    endpoint = _stored(conn, ["POISON apple", *_fine(20)])
    endpoint.failure = FAILURES[kind]
    assert index.embed_dirty_units(conn, openai_embedder(endpoint)) == 1


def test_a_parity_sample_the_endpoint_barely_takes_says_so(conn: sqlite3.Connection) -> None:
    endpoint = _stored(conn, [f"POISON {n}" for n in range(10)])
    with pytest.raises(index.QueryParityError, match="too few"):
        index.embed_dirty_units(conn, openai_embedder(endpoint))
    assert db.count_dirty_units(conn) == 1


# --- what a sync says ------------------------------------------------------------------------


def test_a_sync_reports_what_failed_apart_from_what_there_was_no_time_for(
    conn: sqlite3.Connection,
) -> None:
    _add(conn, ["POISON", *_fine(20)])
    clock = Clock()

    def spend(texts: list[str]) -> None:
        clock.now += 1.0

    endpoint = Endpoint(_status(400), on_send=spend)
    report = asyncio.run(
        sync._embed_after_sync(
            conn, openai_embedder(endpoint, batch=4), SyncBudget(4.0, clock=clock), SyncReport()
        )
    )
    assert any(w.startswith("1 units are not embedded: the embedding") for w in report.warnings)
    assert any("sync budget expired" in w for w in report.warnings)


# --- a server slower than a full batch -------------------------------------------------------


class SlowServer(Endpoint):
    """Takes ``cost`` seconds of a simulated clock for each text, one request after another, and
    keeps working on a request its caller gave up on."""

    def __init__(
        self,
        clock: Clock,
        cost: Callable[[str], float],
        failure: Failure | None = None,
        *,
        abandons: bool = True,
    ) -> None:
        super().__init__(failure)
        self.clock = clock
        self.cost = cost
        self.abandons = abandons
        self.busy_until = 0.0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        patience = request.extensions["timeout"]["read"]
        start = max(self.clock.now, 0.0 if self.abandons else self.busy_until)
        finish = start + sum(self.cost(text) for text in texts)
        self.busy_until = finish
        if finish - self.clock.now > patience:
            self.requests.append(texts)
            self.clock.now += patience
            raise httpx.ReadTimeout("slow")
        self.clock.now = finish
        return super().__call__(request)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """The one clock of the pass, its budget, the HTTP layer and the simulated server."""
    clock = Clock()
    monkeypatch.setattr("time.monotonic", clock)
    return clock


@pytest.mark.parametrize(
    ("per_unit", "seconds", "batch"),
    [(0.3, 15.0, 32), (0.4, 15.0, 32), (0.5, 15.0, 32), (0.7, 20.0, 32), (0.5, 20.0, 8)],
)
def test_every_sync_makes_progress_on_a_slow_server(
    conn: sqlite3.Connection, clock: Clock, per_unit: float, seconds: float, batch: int
) -> None:
    _stored(conn, _fine(20))
    server = SlowServer(clock, lambda text: per_unit)
    for n in range(6):
        _add(conn, _fine(40, f"sync{n}x"))
        budget = SyncBudget(seconds, clock=clock)
        assert index.embed_dirty_units(conn, openai_embedder(server, batch), budget=budget) > 0
    assert _failed(conn) == 0


@pytest.mark.parametrize("left", [0.6, 0.9, 1.2, 1.6])
def test_a_mostly_spent_budget_marks_no_good_unit(
    conn: sqlite3.Connection, clock: Clock, left: float
) -> None:
    _stored(conn, _fine(20))
    index.embed_dirty_units(conn, FakeEmbedder())
    _add(conn, ["long apple"])
    server = SlowServer(clock, lambda text: 1.5 if "long" in text else 0.05)
    budget = SyncBudget(20.0, clock=clock)
    clock.now += 20.0 - left
    index.embed_dirty_units(conn, openai_embedder(server), budget=budget)
    assert _failed(conn) == 0
    budget = SyncBudget(20.0, clock=clock)
    assert index.embed_dirty_units(conn, openai_embedder(server), budget=budget) == 1


def test_a_unit_slower_than_what_fetches_leave_does_not_block_the_rest(
    conn: sqlite3.Connection, clock: Clock
) -> None:
    _add(conn, ["long apple", *_fine(5)])
    server = SlowServer(clock, lambda text: 8.0 if "long" in text else 0.1)
    for _ in range(3):
        budget = SyncBudget(20.0, clock=clock)
        clock.now += 15.0
        index.embed_dirty_units(conn, openai_embedder(server), budget=budget)
    assert db.count_dirty_units(conn) == 1


@pytest.mark.parametrize("per_unit", [2.0, 1.7])
def test_a_server_still_busy_with_an_abandoned_request_is_not_given_up_on(
    conn: sqlite3.Connection, clock: Clock, per_unit: float
) -> None:
    _add(conn, _fine(320))
    server = SlowServer(clock, lambda text: per_unit, abandons=False)
    assert index.embed_dirty_units(conn, openai_embedder(server, batch=32)) == 320


def test_long_texts_after_short_ones_are_asked_for_again_in_fewer(
    conn: sqlite3.Connection, clock: Clock
) -> None:
    _add(conn, [*_fine(31), *_fine(40, "long")])
    server = SlowServer(clock, lambda text: 2.0 if "long" in text else 0.01, abandons=False)
    assert index.embed_dirty_units(conn, openai_embedder(server, batch=32)) == 71
    assert _failed(conn) == 0


# --- many failing units in a row -------------------------------------------------------------


@pytest.mark.parametrize("kind", ["500", "null"])
@pytest.mark.parametrize(("bad", "good", "budgeted"), [(60, 200, False), (40, 3, True)])
def test_a_run_of_failing_units_is_passed_in_one_run(
    conn: sqlite3.Connection, clock: Clock, kind: str, bad: int, good: int, budgeted: bool
) -> None:
    _add(conn, [f"POISON {n}" for n in range(bad)])
    _add(conn, _fine(good))
    budget = SyncBudget(20.0, clock=clock) if budgeted else None
    done = index.embed_dirty_units(
        conn, openai_embedder(Endpoint(FAILURES[kind]), 32), budget=budget
    )
    assert done == good
    assert db.count_dirty_units(conn) == _failed(conn) == bad


def test_timeouts_in_a_row_stop_the_pass_once_they_cost_too_much(
    conn: sqlite3.Connection, clock: Clock
) -> None:
    _add(conn, [f"POISON {n}" for n in range(100)])
    server = SlowServer(clock, lambda text: 100.0 if "POISON" in text else 0.01)
    with pytest.raises(RemoteError) as failure:
        index.embed_dirty_units(conn, openai_embedder(server))
    assert "answers" in failure.value.hint
    assert clock.now < 2 * index.FAILURES_LOST_S
    assert 0 < _failed(conn) < 30


# --- random runs -----------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_random_runs_keep_the_invariants(
    conn: sqlite3.Connection, clock: Clock, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    rng = random.Random(seed)
    monkeypatch.setattr("time.sleep", lambda s: setattr(clock, "now", clock.now + s))
    kinds = ["400", "500", "null", "nan", "zero", "broken off", "timeout"]
    batch = rng.choice([1, 4, 8, 32])
    slowest = rng.choice([0.1, 0.8, 1.5])
    costs: dict[str, float] = {}
    bad: set[str] = set()
    failing: dict[str, str] = {}

    def add(count: int) -> None:
        cluster = rng.choice(["", "", *kinds[:-1]])
        for n in range(count):
            kind = cluster if n < 12 else ""
            if rng.random() < 0.1:
                kind = rng.choice(kinds)
            text = f"u{len(costs)}x bank {'POISON ' + kind if kind else ''}".strip()
            costs[text] = 40.0 if kind == "timeout" else rng.uniform(0.01, slowest)
            if kind:
                bad.add(text)
                failing[text] = kind
            _add(conn, [text])

    def answer(texts: list[str]) -> httpx.Response:
        return FAILURES[failing[next(t for t in texts if t in failing)]](texts)

    abandons = rng.random() < 0.5
    server = SlowServer(clock, lambda text: costs.get(text, 0.01), answer, abandons=abandons)
    dead = False
    server.on_send = lambda texts: httpx.Response(503) if dead else None
    embedder = openai_embedder(server, batch)

    def marked() -> set[str]:
        ids = db.failed_unit_ids(conn, embedder.failure_key)
        return {unit.text for unit in db.get_units_by_ids(conn, ids)}

    def state() -> list[tuple[object, ...]]:
        rows = conn.execute("SELECT dirty, embed_slow, embed_failed FROM units ORDER BY id")
        return [tuple(row) for row in rows]

    def one_pass(budgeted: bool) -> None:
        clock.now = max(clock.now, server.busy_until)
        budget = None
        if budgeted:
            given = rng.uniform(30.0, 60.0)
            budget = SyncBudget(given, clock=clock)
            clock.now += given - rng.uniform(1.0, given)  # what the fetch took
        left = None if budget is None else budget.remaining
        sent, before = len(server.requests), state()
        unmarked = bool(db.slow_unit_ids(conn, embedder.failure_key)) or bool(
            db.fresh_unit_ids(conn, embedder.failure_key)
        )
        try:
            index.embed_dirty_units(conn, embedder, budget=budget)
        except RemoteError:
            pass
        assert len(server.requests) - sent <= (12 if dead else 6 * len(before) + 20)
        assert marked() <= bad
        if not dead and unmarked and (left is None or left > 9 * slowest + 1):
            assert state() != before, "a pass with time for a unit changed nothing"

    add(rng.randint(20, 60))
    for _ in range(rng.randint(2, 6)):
        dead = rng.random() < 0.3
        add(rng.randint(0, 40))
        one_pass(rng.random() < 0.7)
    dead = False
    for _ in range(60):
        one_pass(True)
    assert {u.text for u in db.get_dirty_units(conn, len(costs))} <= bad
    assert not db.fresh_unit_ids(conn, embedder.failure_key)
    one_pass(False)
    assert {u.text for u in db.get_dirty_units(conn, len(costs))} <= bad


# --- what failing units cost -----------------------------------------------------------------


def _timed(clock: Clock, monkeypatch: pytest.MonkeyPatch, failure: Failure) -> SlowServer:
    """A server on the one simulated clock, which every wait moves too."""
    monkeypatch.setattr("time.sleep", lambda s: setattr(clock, "now", clock.now + s))
    return SlowServer(clock, lambda text: 0.02, failure)


def test_a_share_of_failing_units_costs_little_more_than_the_work(
    conn: sqlite3.Connection, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    _add(conn, [f"POISON {n}" if n % 10 == 0 else f"apple{n} bank" for n in range(1000)])
    server = _timed(clock, monkeypatch, _status(500))
    assert index.embed_dirty_units(conn, openai_embedder(server, 32)) == 900
    # three tries of each failing unit alone would add 150 s of backoff alone
    assert clock.now < 200
    started = clock.now
    _add(conn, _fine(3, "fresh"))
    assert index.embed_dirty_units(conn, openai_embedder(server, 32)) == 3
    assert clock.now - started < 15


def test_failures_with_nothing_embedded_stop_the_pass_after_a_while(
    conn: sqlite3.Connection, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    _add(conn, _fine(400))

    def refuses(texts: list[str]) -> httpx.Response | None:
        if texts == PROBE:
            return None
        clock.now += 10.0
        return httpx.Response(500)

    server = _timed(clock, monkeypatch, _status(500))
    server.on_send = refuses
    with pytest.raises(RemoteError, match="500"):
        index.embed_dirty_units(conn, openai_embedder(server))
    assert clock.now < 1.5 * index.FAILURES_LOST_S
    assert 0 < _failed(conn) < 100


@pytest.mark.parametrize("budget", [None, SyncBudget()])
def test_a_unit_sent_alone_is_tried_once_without_a_limit(
    conn: sqlite3.Connection, budget: SyncBudget | None
) -> None:
    _add(conn, ["POISON"])
    endpoint = Endpoint()
    assert index.embed_dirty_units(conn, openai_embedder(endpoint), budget=budget) == 0
    assert endpoint.sent("POISON") == 1
    assert _failed(conn) == 1


def test_a_unit_sent_alone_still_waits_out_a_short_rate_limit(conn: sqlite3.Connection) -> None:
    _add(conn, _fine(1))
    answers = [httpx.Response(429, headers={"Retry-After": "1"})]
    endpoint = Endpoint(on_send=lambda texts: answers.pop() if answers else None)
    assert index.embed_dirty_units(conn, openai_embedder(endpoint)) == 1


def test_a_long_pass_without_a_limit_logs_how_far_it_is(
    conn: sqlite3.Connection, clock: Clock, caplog: pytest.LogCaptureFixture
) -> None:
    _add(conn, ["POISON", *_fine(200)])
    server = SlowServer(clock, lambda text: 2.0, _status(400))
    with caplog.at_level("INFO", logger="grepogram.index"):
        index.embed_dirty_units(conn, openai_embedder(server))
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("embedding:")]
    assert 3 < len(lines) <= clock.now / index.PROGRESS_S
    assert lines[-1].endswith("1 set aside, " + lines[-1].rsplit(", ", 1)[1])
    assert not any("bank" in line or "POISON" in line for line in lines)


# --- what the size follows -------------------------------------------------------------------


def test_a_wait_for_a_rate_limit_is_not_taken_for_slowness(
    conn: sqlite3.Connection, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    free = [0.0]

    def limit(texts: list[str]) -> httpx.Response | None:
        """One request every 20 s, the answer naming the seconds until the next."""
        left = free[0] - clock.now
        if left > 0:
            return httpx.Response(429, headers={"Retry-After": str(int(left) + 1)})
        free[0] = clock.now + 20.0
        return None

    _add(conn, _fine(320))
    server = _timed(clock, monkeypatch, _status(500))
    server.on_send = limit
    assert (
        index.embed_dirty_units(conn, openai_embedder(server, 32), wait=cli._QuotaWaits(conn))
        == 320
    )
    sizes = [len(texts) for texts in server.requests]
    assert sizes.count(32) >= 8


def test_a_request_size_cut_by_a_short_outage_grows_back(conn: sqlite3.Connection) -> None:
    _add(conn, _fine(400))
    outage = [remote.BACKGROUND_BUDGET.tries]

    def once(texts: list[str]) -> httpx.Response | None:
        if len(texts) == 8 and outage[0]:
            outage[0] -= 1
            return httpx.Response(503)
        return None

    endpoint = Endpoint(on_send=once)
    assert index.embed_dirty_units(conn, openai_embedder(endpoint)) == 400
    assert len(endpoint.requests[-2]) == 8


def test_a_budgeted_pass_samples_fewer_parity_texts(conn: sqlite3.Connection) -> None:
    endpoint = _stored(conn, _fine(20))
    index.embed_dirty_units(conn, openai_embedder(endpoint), budget=SyncBudget(20.0))
    assert len(endpoint.requests[0]) == index.PARITY_MIN_SAMPLE


# --- the fixture chats -----------------------------------------------------------------------


@pytest.fixture
def loaded(conn: sqlite3.Connection) -> chat_ru.Loaded:
    return chat_ru.load(conn)


@pytest.fixture
def embedded(conn: sqlite3.Connection, loaded: chat_ru.Loaded) -> None:
    """The fixture chats embedded with the fake."""
    index.embed_dirty_units(conn, FakeEmbedder())


def test_slices_split_into_requests_stay_committed_when_one_fails(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded
) -> None:
    total = db.count_dirty_units(conn)
    endpoint = DyingEndpoint(3, 400)
    with pytest.raises(RemoteError, match="400"):
        index.embed_dirty_units(conn, openai_embedder(endpoint, 2), batch=4)
    # a remote slice is one request; the refused one is followed by the probe, refused too
    assert endpoint.requests == [1, 2, 2, 2, 1]
    assert db.count_dirty_units(conn) == total - 5


@pytest.mark.parametrize("batch", [2, 1000])
def test_reembed_probes_with_one_request_of_the_batch_size(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, batch: int
) -> None:
    total, _ = db.unit_totals(conn)
    endpoint = DyingEndpoint(1)
    index.ensure_embedding_space(conn, openai_embedder(endpoint, batch), reembed=True)
    assert endpoint.requests == [min(total, batch, index.EMBED_BATCH)]


# --- a confirmation withdrawn during a pass --------------------------------------------------


@pytest.mark.parametrize(
    ("batch", "allowed", "kept"),
    [(4, 1, 1), (2, 2, 2)],
    ids=["after one request", "after two"],
)
def test_a_withdrawn_confirmation_stops_the_pass_before_the_next_request(
    conn: sqlite3.Connection,
    loaded: chat_ru.Loaded,
    paths: Paths,
    monkeypatch: pytest.MonkeyPatch,
    batch: int,
    allowed: int,
    kept: int,
) -> None:
    monkeypatch.setenv("GREPOGRAM_TEST_KEY", "test-key-value")
    cfg = Config(
        models=ModelsCfg(
            embed="text-embedding-test",
            embed_provider="openai",
            embed_endpoint="https://api.example.com/v1",
            embed_api_key_env="GREPOGRAM_TEST_KEY",
            embed_dim=2,
            embed_batch=1,
        )
    )
    config.save(with_consent(cfg, "embed"), paths)
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if len(sent) == allowed:
            config.update(
                paths,
                lambda c: dataclasses.replace(
                    c, models=dataclasses.replace(c.models, embed_consent="")
                ),
            )
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    embedder = OpenAIEmbedder(config.load(paths), transport=httpx.MockTransport(handle))
    total = db.count_dirty_units(conn)
    assert total > batch
    with pytest.raises(remote.ConsentWithdrawn):
        index.embed_dirty_units(conn, embedder, batch=batch)
    assert len(sent) == allowed
    assert len(vec_rowids(conn)) == kept
    assert db.count_dirty_units(conn) == total - kept


# --- a remote bulk embedder ------------------------------------------------------------------


def _poison(conn: sqlite3.Connection, position: int) -> int:
    unit_id = int(conn.execute("SELECT id FROM units ORDER BY id").fetchall()[position][0])
    conn.execute("UPDATE units SET text = 'POISON ' || text WHERE id = ?", (unit_id,))
    return unit_id


@pytest.mark.parametrize(("status", "batch"), [(400, 4), (413, 1), (422, 1000)])
def test_a_refused_unit_is_left_out_and_the_pass_goes_on(
    conn: sqlite3.Connection,
    loaded: chat_ru.Loaded,
    caplog: pytest.LogCaptureFixture,
    status: int,
    batch: int,
) -> None:
    total = db.count_dirty_units(conn)
    bad = _poison(conn, 1)
    endpoint = Endpoint(_status(status))
    assert index.embed_dirty_units(conn, openai_embedder(endpoint, batch)) == total - 1
    assert [unit.id for unit in db.get_dirty_units(conn, total)] == [bad]
    assert "failed on the text of 1 units" in caplog.text
    # the next run meets it first and still gets past it
    assert index.embed_dirty_units(conn, openai_embedder(endpoint, batch)) == 0
    assert db.count_dirty_units(conn) == 1


@pytest.mark.parametrize("left", [5.0, 100.0])
def test_a_budgeted_pass_caps_each_request_by_the_time_left(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, left: float
) -> None:
    timeouts: list[float] = []

    def handle(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"]["read"])
        return vectors_answer(like_the_fake(inputs_of(request)))

    budget = SyncBudget(left, clock=Clock())
    index.embed_dirty_units(conn, openai_embedder(handle, 4), budget=budget)
    assert timeouts
    assert max(timeouts) == pytest.approx(min(left, remote.BACKGROUND_BUDGET.seconds), abs=0.5)


def test_a_cancelled_pass_stops_at_the_next_request(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded
) -> None:
    budget = SyncBudget()
    sizes: list[int] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sizes.append(len(inputs_of(request)))
        budget.cancel()
        return vectors_answer(like_the_fake(inputs_of(request)))

    assert index.embed_dirty_units(conn, openai_embedder(handle, 2), budget=budget) == 1
    assert sizes == [1]


def test_a_request_the_budget_cut_short_ends_the_pass_quietly(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded
) -> None:
    clock = Clock()

    def handle(request: httpx.Request) -> httpx.Response:
        clock.now = 100.0
        raise httpx.ReadTimeout("slow")

    budget = SyncBudget(5.0, clock=clock)
    assert index.embed_dirty_units(conn, openai_embedder(handle, 2), budget=budget) == 0


def test_a_remote_embedder_serving_the_stored_model_is_checked_once_and_writes(
    conn: sqlite3.Connection, embedded: None
) -> None:
    db.set_meta(conn, db.META_EMBED_MODEL, "fake")
    requests: list[list[str]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(inputs_of(request))
        return vectors_answer(like_the_fake(inputs_of(request)))

    for _ in range(2):
        index.check_query_parity(conn, openai_embedder(handle))
    assert len(requests) == 1


def test_a_remote_embedder_of_another_space_writes_and_answers_nothing(
    conn: sqlite3.Connection, embedded: None
) -> None:
    conn.execute("UPDATE units SET dirty = 1 WHERE id = (SELECT max(id) FROM units)")
    vectors = len(vec_rowids(conn))

    def handle(request: httpx.Request) -> httpx.Response:
        rows = like_the_fake(inputs_of(request))
        return vectors_answer([row[1:] + row[:1] for row in rows])

    other = openai_embedder(handle)
    with pytest.raises(index.QueryParityError, match=r"mean cosine -?0\.\d{4}.*--reembed"):
        index.embed_dirty_units(conn, other)
    with pytest.raises(index.QueryParityError):
        index.check_query_parity(conn, other, remote.QUERY_BUDGET)
    assert (len(vec_rowids(conn)), db.count_dirty_units(conn)) == (vectors, 1)
    # a re-embed replaces the space, so it is not held to the old one
    index.ensure_embedding_space(conn, other, reembed=True)


# --- a request that kills the server ---------------------------------------------------------


class Mortal(Endpoint):
    """A server that dies on a request ``kills`` accepts, breaking it off, and refuses every
    connection for ``back`` seconds."""

    def __init__(self, clock: Clock, kills: Callable[[list[str]], bool], back: float) -> None:
        super().__init__()
        self.clock = clock
        self.kills = kills
        self.back = back
        self.down_until = 0.0
        self.crashes = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.clock.now < self.down_until:
            raise httpx.ConnectError("refused")
        if self.kills(inputs_of(request)):
            self.crashes += 1
            self.down_until = self.clock.now + self.back
            raise httpx.RemoteProtocolError("broken off")
        return super().__call__(request)


def _runs(
    conn: sqlite3.Connection, clock: Clock, server: Mortal, budgeted: bool, left: int = 0
) -> int:
    """Passes an hour apart until only ``left`` units wait; how many it took."""
    for run in range(1, 7):
        clock.now += 3600.0
        budget = SyncBudget(20.0, clock=clock) if budgeted else None
        try:
            index.embed_dirty_units(conn, openai_embedder(server, 32), budget=budget)
        except RemoteError as exc:
            assert "may have died" in exc.hint
        if db.count_dirty_units(conn) == left:
            return run
    raise AssertionError(f"{db.count_dirty_units(conn)} units still wait")


@pytest.fixture
def waits_pass(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda s: setattr(clock, "now", clock.now + s))


@pytest.mark.usefixtures("waits_pass")
@pytest.mark.parametrize("budgeted", [False, True])
@pytest.mark.parametrize("back", [2.0, 10.0, 40.0])
def test_a_text_that_kills_the_server_does_not_block_the_rest(
    conn: sqlite3.Connection, clock: Clock, back: float, budgeted: bool
) -> None:
    _add(conn, ["POISON", *_fine(50)])
    server = Mortal(clock, lambda texts: any("POISON" in text for text in texts), back)
    assert _runs(conn, clock, server, budgeted, left=1) <= 2
    # the run after that names the text, and no budgeted pass sends it again
    seen = server.crashes
    for _ in range(3):
        clock.now += 3600.0
        index.embed_dirty_units(
            conn, openai_embedder(server, 32), budget=SyncBudget(20.0, clock=clock)
        )
    assert server.crashes == seen
    assert _failed(conn) == 1


@pytest.mark.usefixtures("waits_pass")
@pytest.mark.parametrize("budgeted", [False, True])
def test_a_request_size_that_kills_the_server_does_not_block_the_queue(
    conn: sqlite3.Connection, clock: Clock, budgeted: bool
) -> None:
    _add(conn, _fine(200))
    server = Mortal(clock, lambda texts: len(texts) > 3, 10.0)
    assert _runs(conn, clock, server, budgeted) <= 2
    assert server.crashes == 1
    assert _failed(conn) == 0


@pytest.mark.usefixtures("waits_pass")
@pytest.mark.parametrize("budgeted", [False, True])
def test_a_parity_request_that_kills_the_server_is_sent_one_text_at_a_time(
    conn: sqlite3.Connection, clock: Clock, budgeted: bool
) -> None:
    _stored(conn, _fine(20))
    server = Mortal(clock, lambda texts: len(texts) > 2, 10.0)
    assert _runs(conn, clock, server, budgeted) <= 2
    assert server.crashes == 1
    assert _failed(conn) == 0


@pytest.mark.parametrize("budgeted", [False, True])
def test_a_plain_outage_marks_nothing(conn: sqlite3.Connection, budgeted: bool) -> None:
    _stored(conn, _fine(20))
    endpoint = Endpoint(on_send=_raising(httpx.ConnectError))
    with pytest.raises(RemoteError) as failure:
        index.embed_dirty_units(
            conn, openai_embedder(endpoint), budget=SyncBudget(20.0) if budgeted else None
        )
    assert len(endpoint.requests) == remote.BACKGROUND_BUDGET.tries
    assert "may have died" not in failure.value.hint
    marks = conn.execute("SELECT count(*) FROM units WHERE embed_slow > 0 OR embed_failed > ''")
    assert marks.fetchone()[0] == 0
