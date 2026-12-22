import asyncio
import dataclasses
import json
import math
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from grepogram import cli, config, db, embed, filters, index, remote, sync, tg, units
from grepogram.embed import FAKE_DIM, FakeEmbedder, ModelUnavailable, OpenAIEmbedder
from grepogram.index import EmbeddingSpaceMismatch
from grepogram.models import (
    DEFAULT_ACCOUNT,
    ChatRow,
    Config,
    Filters,
    MessageRow,
    ModelsCfg,
    Source,
    SyncReport,
    UnitRow,
    UnitsCfg,
)
from grepogram.paths import Paths
from grepogram.remote import RemoteError
from grepogram.sync import SyncBudget, SyncLock
from tests.fakes import FakeClient, make_channel, make_dialog, make_folder, make_user
from tests.fixtures import chat_ru, tl

ARG = chat_ru.ARG_ID
GEO = chat_ru.GEO_ID
CFG = chat_ru.CFG
ALL = Filters()
FANOUT = CFG.search.vec_fanout_max
JUNE = filters.parse_when("2024-06")

BASE = 1_705_314_600  # 2024-01-15 10:30:00 UTC
CHAT = -1001000000300
SYNC_CFG = Config(
    units=UnitsCfg(window_gap_min=30, window_max_msgs=5, window_max_chars=400, thread_max_msgs=4),
    sources=[Source(folder="Argentina")],
)
CONFIG = '[telegram]\napi_id = 12345\napi_hash = "fakehash"\n\n[[sources]]\nfolder = "Argentina"\n'

runner = CliRunner()


class CountingEmbedder(FakeEmbedder):
    """The fake, recording every slice of texts it embeds."""

    def __init__(self, dim: int = FAKE_DIM) -> None:
        super().__init__(dim=dim)
        self.batches: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return super().embed(texts)

    @property
    def embedded(self) -> list[str]:
        return [text for batch in self.batches for text in batch]


class OtherModel(FakeEmbedder):
    name = "other-model"


class ShortEmbedder(FakeEmbedder):
    """Answers one vector too few."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return super().embed(texts[:-1])


class Clock:
    """An injectable monotonic clock for :class:`SyncBudget`."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def loaded(conn: sqlite3.Connection) -> chat_ru.Loaded:
    return chat_ru.load(conn)


@pytest.fixture
def embedder() -> CountingEmbedder:
    return CountingEmbedder()


@pytest.fixture
def embedded(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedder: CountingEmbedder
) -> CountingEmbedder:
    """The fixture chats embedded with the fake."""
    index.embed_dirty_units(conn, embedder)
    embedder.batches.clear()
    return embedder


@pytest.fixture
def chat(conn: sqlite3.Connection) -> ChatRow:
    return db.upsert_chat(
        conn, ChatRow(id=CHAT, type="supergroup", title="Test chat", source_id="folder:Argentina")
    )


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    return Paths.under(tmp_path / "home")


def _msg(msg_id: int, minutes: int = 0, text: str = "", reply_to: int | None = None) -> MessageRow:
    return MessageRow(
        chat_id=CHAT,
        msg_id=msg_id,
        date=BASE + minutes * 60,
        from_id=1,
        from_name="Alice",
        reply_to_msg_id=reply_to,
        text=text,
    )


def _unit(msg_ids: list[int], text: str) -> UnitRow:
    return UnitRow(
        chat_id=CHAT,
        kind="window",
        msg_id_start=min(msg_ids),
        msg_id_end=max(msg_ids),
        msg_ids=msg_ids,
        date_start=BASE,
        date_end=BASE + 60,
        text=text,
    )


def _sync(conn: sqlite3.Connection, chat: ChatRow, rows: Iterable[MessageRow]) -> list[int]:
    """Store ``rows``, rebuild the units and index them, as one sync of ``chat`` does."""
    ids = db.upsert_messages(conn, rows)
    delta = units.rebuild_for_chat(conn, chat, CFG, ids)
    index.index_chat(conn, chat, ids, delta)
    return ids


def _vec_rowids(conn: sqlite3.Connection) -> list[int]:
    if not db.has_vec_table(conn):
        return []
    return sorted(int(row[0]) for row in conn.execute("SELECT rowid FROM unit_vec"))


def _unit_ids(conn: sqlite3.Connection) -> set[int]:
    return {int(row[0]) for row in conn.execute("SELECT id FROM units")}


def _units(conn: sqlite3.Connection) -> dict[int, UnitRow]:
    return {u.id: u for u in db.get_units_by_ids(conn, _unit_ids(conn)) if u.id is not None}


def _units_with(conn: sqlite3.Connection, chat_id: int, msg_id: int) -> set[int]:
    """Ids of every unit of a chat whose ``msg_ids`` include ``msg_id``."""
    return {u.id for u in db.get_units(conn, chat_id) if u.id is not None and msg_id in u.msg_ids}


def _ids(hits: list[tuple[int, float]]) -> list[int]:
    return [rowid for rowid, _ in hits]


@contextmanager
def _knn_statements(conn: sqlite3.Connection) -> Iterator[list[str]]:
    """Collects the vec0 KNN statements (bound values expanded) run inside the block."""
    seen: list[str] = []
    conn.set_trace_callback(seen.append)
    try:
        yield seen
    finally:
        conn.set_trace_callback(None)
        seen[:] = [sql for sql in seen if "MATCH" in sql]


# --- ensure_embedding_space ------------------------------------------------------------------


def test_ensure_embedding_space_creates_the_table_and_records_the_space(
    conn: sqlite3.Connection,
) -> None:
    index.ensure_embedding_space(conn, FakeEmbedder())
    assert db.vec_dim(conn) == FAKE_DIM
    assert db.get_meta(conn, db.META_EMBED_MODEL) == "fake"
    assert not conn.in_transaction


def test_ensure_embedding_space_keeps_a_matching_space(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    before = _vec_rowids(conn)
    index.ensure_embedding_space(conn, FakeEmbedder())
    assert _vec_rowids(conn) == before
    assert db.count_dirty_units(conn) == 0


def test_ensure_embedding_space_rejects_another_model_or_width(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    before = _vec_rowids(conn)
    with pytest.raises(EmbeddingSpaceMismatch, match=r"fake \(256-d\).*fake \(8-d\).*--reembed"):
        index.ensure_embedding_space(conn, FakeEmbedder(dim=8))
    with pytest.raises(EmbeddingSpaceMismatch, match="other-model"):
        index.ensure_embedding_space(conn, OtherModel())
    with pytest.raises(EmbeddingSpaceMismatch):
        index.embed_dirty_units(conn, OtherModel())
    assert _vec_rowids(conn) == before
    assert db.vec_dim(conn) == FAKE_DIM
    assert db.get_meta(conn, db.META_EMBED_MODEL) == "fake"
    assert db.count_dirty_units(conn) == 0


def test_ensure_embedding_space_rejects_a_table_of_another_width(conn: sqlite3.Connection) -> None:
    db.ensure_vec_table(conn, 4)
    with pytest.raises(EmbeddingSpaceMismatch, match=r"an unknown model \(4-d\)"):
        index.ensure_embedding_space(conn, FakeEmbedder())
    assert db.get_meta(conn, db.META_EMBED_MODEL) is None


def test_check_embedding_space_is_read_only(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedder: CountingEmbedder
) -> None:
    index.check_embedding_space(conn, embedder)
    assert not db.has_vec_table(conn) and db.get_meta(conn, db.META_EMBED_MODEL) is None
    index.embed_dirty_units(conn, embedder)
    before = _vec_rowids(conn)
    index.check_embedding_space(conn, FakeEmbedder())
    with pytest.raises(EmbeddingSpaceMismatch, match=r"fake \(256-d\).*fake \(8-d\).*--reembed"):
        index.check_embedding_space(conn, FakeEmbedder(dim=8))
    with pytest.raises(EmbeddingSpaceMismatch, match="fake.*other-model"):
        index.check_embedding_space(conn, OtherModel())
    assert _vec_rowids(conn) == before
    assert db.get_meta(conn, db.META_EMBED_MODEL) == "fake"
    assert db.count_dirty_units(conn) == 0
    assert not conn.in_transaction


def test_ensure_embedding_space_reembed_rebuilds_for_a_new_width(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    all_ids = _unit_ids(conn)
    small = FakeEmbedder(dim=8)
    index.ensure_embedding_space(conn, small, reembed=True)
    assert db.vec_dim(conn) == 8
    assert _vec_rowids(conn) == []
    assert db.count_dirty_units(conn) == len(all_ids)
    assert all(u.embedded_model is None for u in _units(conn).values())
    assert index.embed_dirty_units(conn, small) == len(all_ids)
    assert _vec_rowids(conn) == sorted(all_ids)
    assert index.knn(conn, small.embed_query("ВНЖ"), ALL, 3, FANOUT) != []


def test_ensure_embedding_space_reembed_clears_a_matching_space_too(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    all_ids = _unit_ids(conn)
    index.ensure_embedding_space(conn, embedded, reembed=True)
    assert db.vec_dim(conn) == FAKE_DIM
    assert _vec_rowids(conn) == []
    assert db.count_dirty_units(conn) == len(all_ids)
    assert index.embed_dirty_units(conn, embedded) == len(all_ids)
    assert _vec_rowids(conn) == sorted(all_ids)


# --- embed_dirty_units -----------------------------------------------------------------------


def test_embed_dirty_units_embeds_every_unit_once(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedder: CountingEmbedder
) -> None:
    all_units = _units(conn)
    assert all(u.dirty and u.embedded_model is None for u in all_units.values())
    assert index.embed_dirty_units(conn, embedder) == len(all_units)
    assert _vec_rowids(conn) == sorted(all_units)
    assert embedder.embedded == [all_units[unit_id].text for unit_id in sorted(all_units)]
    after = _units(conn)
    assert all(not u.dirty and u.embedded_model == "fake" for u in after.values())
    assert db.count_dirty_units(conn) == 0
    embedder.batches.clear()
    assert index.embed_dirty_units(conn, embedder) == 0
    assert embedder.batches == []
    assert _vec_rowids(conn) == sorted(all_units)
    assert not conn.in_transaction


def test_embed_dirty_units_walks_the_units_in_slices(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedder: CountingEmbedder
) -> None:
    total = len(_unit_ids(conn))
    assert index.embed_dirty_units(conn, embedder, batch=10) == total
    assert [len(batch) for batch in embedder.batches] == [10, 10, total - 20]
    assert _vec_rowids(conn) == sorted(_unit_ids(conn))
    with pytest.raises(ValueError, match="batch"):
        index.embed_dirty_units(conn, embedder, batch=0)


def test_embed_dirty_units_stops_between_slices_when_the_budget_expires(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, monkeypatch: pytest.MonkeyPatch
) -> None:
    total = len(_unit_ids(conn))
    clock = Clock()
    embedder = CountingEmbedder()
    original = embedder.embed

    def slow_embed(texts: list[str]) -> list[list[float]]:
        clock.now += 20
        return original(texts)

    monkeypatch.setattr(embedder, "embed", slow_embed)
    budget = SyncBudget(10, clock=clock)
    assert index.embed_dirty_units(conn, embedder, batch=10, budget=budget) == 10
    assert len(_vec_rowids(conn)) == 10
    assert db.count_dirty_units(conn) == total - 10
    assert index.embed_dirty_units(conn, embedder, batch=10, budget=SyncBudget(0)) == 0
    embedder.batches.clear()
    assert index.embed_dirty_units(conn, embedder) == total - 10
    assert len(embedder.embedded) == total - 10
    assert db.count_dirty_units(conn) == 0
    assert _vec_rowids(conn) == sorted(_unit_ids(conn))


def test_embed_dirty_units_re_embeds_only_units_marked_dirty_again(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    all_units = _units(conn)
    target = min(all_units)
    conn.execute("UPDATE units SET dirty = 1 WHERE id = ?", (target,))
    assert index.embed_dirty_units(conn, embedded) == 1
    assert embedded.batches == [[all_units[target].text]]
    assert _vec_rowids(conn) == sorted(all_units)
    assert db.count_dirty_units(conn) == 0


def test_embed_dirty_units_does_not_store_zero_vectors(
    conn: sqlite3.Connection, chat: ChatRow
) -> None:
    embedder = FakeEmbedder()
    stamps = "2024 01 15 10 30"
    assert embedder.embed_query(stamps) == [0.0] * FAKE_DIM
    ids = db.insert_units(conn, [_unit([1], stamps), _unit([2], "hello world")])
    assert index.embed_dirty_units(conn, embedder) == 2
    assert _vec_rowids(conn) == [ids[1]]
    assert db.count_dirty_units(conn) == 0
    with db.transaction(conn):
        conn.execute("UPDATE units SET text = ? WHERE id = ?", (stamps, ids[1]))
    conn.execute("UPDATE units SET dirty = 1 WHERE id = ?", (ids[1],))
    assert index.embed_dirty_units(conn, embedder) == 1
    assert _vec_rowids(conn) == []
    assert index.knn(conn, embedder.embed_query("hello world"), ALL, 5, FANOUT) == []


def test_embed_dirty_units_rejects_a_short_answer(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded
) -> None:
    with pytest.raises(RuntimeError, match="vectors for"):
        index.embed_dirty_units(conn, ShortEmbedder())
    assert _vec_rowids(conn) == []
    assert db.count_dirty_units(conn) == len(_unit_ids(conn))
    assert not conn.in_transaction


# --- vectors follow the units ----------------------------------------------------------------


def test_recut_window_drops_the_old_vector_and_knn_stays_within_units(
    conn: sqlite3.Connection, chat: ChatRow, embedder: CountingEmbedder
) -> None:
    _sync(conn, chat, [_msg(1, 0, "где открыть счёт?"), _msg(2, 1, "в Galicia", reply_to=1)])
    assert index.embed_dirty_units(conn, embedder) == 2
    old_ids = _unit_ids(conn)
    assert _vec_rowids(conn) == sorted(old_ids)
    query = embedder.embed_query("счёт в Galicia")
    assert set(_ids(index.knn(conn, query, ALL, 10, FANOUT))) == old_ids

    _sync(conn, chat, [_msg(3, 2, "спасибо")])
    new_ids = _unit_ids(conn)
    recut = old_ids - new_ids
    assert len(recut) == 1
    assert {_units(conn)[unit_id].kind for unit_id in old_ids & new_ids} == {"thread"}
    assert set(_vec_rowids(conn)) == old_ids & new_ids
    assert set(_ids(index.knn(conn, query, ALL, 10, FANOUT))) == old_ids & new_ids

    assert index.embed_dirty_units(conn, embedder) == 1
    assert _vec_rowids(conn) == sorted(new_ids)
    hits = set(_ids(index.knn(conn, query, ALL, 10, FANOUT)))
    assert hits == new_ids
    assert hits & _units_with(conn, CHAT, 3)


def test_delete_chat_removes_the_chats_vectors(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    arg_ids = {u.id for u in db.get_units(conn, ARG)}
    query = embedded.embed_query("TBC Magti Tbilisi")
    assert {_units(conn)[r].chat_id for r in _ids(index.knn(conn, query, ALL, 3, FANOUT))} == {GEO}
    db.delete_chat(conn, GEO)
    assert set(_vec_rowids(conn)) == arg_ids
    hits = index.knn(conn, query, ALL, 10, FANOUT)
    assert hits and set(_ids(hits)) <= arg_ids


def test_delete_unit_vectors_with_vectors_present(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    all_ids = _unit_ids(conn)
    query = embedded.embed_query("ВНЖ")
    top = _ids(index.knn(conn, query, ALL, 3, FANOUT))
    index.delete_unit_vectors(conn, top[:2])
    assert set(_vec_rowids(conn)) == all_ids - set(top[:2])
    after = _ids(index.knn(conn, query, ALL, 3, FANOUT))
    assert after[0] == top[2]
    assert not set(top[:2]) & set(after)
    assert _unit_ids(conn) == all_ids


# --- knn -------------------------------------------------------------------------------------


def test_knn_is_empty_without_a_table_or_vectors(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded
) -> None:
    query = FakeEmbedder().embed_query("ВНЖ")
    assert index.knn(conn, query, ALL, 5, FANOUT) == []
    db.ensure_vec_table(conn, FAKE_DIM)
    assert index.knn(conn, query, ALL, 5, FANOUT) == []
    assert not conn.in_transaction


def test_knn_ranks_by_cosine_distance_and_bridges_the_paraphrase(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    pair = chat_ru.PARAPHRASE
    ru = index.knn(conn, embedded.embed_query(pair.query_ru), ALL, 5, FANOUT)
    en = index.knn(conn, embedded.embed_query(pair.query_en), ALL, 5, FANOUT)
    assert _ids(ru) == _ids(en)
    assert len(ru) == 5
    distances = [distance for _, distance in ru]
    assert distances == sorted(distances)
    assert all(0.0 <= distance <= 2.0 for distance in distances)
    assert set(_ids(ru)) <= _unit_ids(conn)
    arg_top = _ids(
        index.knn(conn, embedded.embed_query(pair.query_ru), Filters(chat_ids={ARG}), 3, FANOUT)
    )
    assert _units_with(conn, ARG, pair.en_msg_id) & set(arg_top)
    assert _units_with(conn, ARG, pair.ru_msg_id) & set(arg_top)


def test_knn_fans_out_per_chat_and_merges(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    all_units = _units(conn)
    query = embedded.embed_query("SIM card Claro")
    with _knn_statements(conn) as seen:
        hits = index.knn(conn, query, Filters(chat_ids={ARG, GEO}), 5, FANOUT)
    assert len(seen) == 2
    assert all("chat_id = " in sql and " k = 5" in sql for sql in seen)
    assert len(hits) == 5
    assert [d for _, d in hits] == sorted(d for _, d in hits)
    assert {all_units[r].chat_id for r in _ids(hits)} == {ARG, GEO}
    only_geo = _ids(index.knn(conn, query, Filters(chat_ids={GEO}), 5, FANOUT))
    assert all(all_units[r].chat_id == GEO for r in only_geo)
    geo_in_merge = [r for r in _ids(hits) if all_units[r].chat_id == GEO]
    assert geo_in_merge == only_geo[: len(geo_in_merge)]
    assert index.knn(conn, query, Filters(chat_ids={ARG, GEO}), 1, FANOUT) == hits[:1]


def test_knn_over_fetches_and_post_filters_beyond_the_fan_out(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    all_units = _units(conn)
    query = embedded.embed_query("SIM card Claro")
    with _knn_statements(conn) as seen:
        hits = index.knn(conn, query, Filters(chat_ids={ARG, GEO}), 5, fanout_max=1)
    assert len(seen) == 1
    assert "chat_id = " not in seen[0] and " k = 20" in seen[0]
    assert hits == index.knn(conn, query, ALL, 5, FANOUT)
    with _knn_statements(conn) as seen:
        geo = index.knn(conn, query, Filters(chat_ids={GEO}), 5, fanout_max=0)
    assert len(seen) == 1 and "chat_id = " not in seen[0] and " k = 20" in seen[0]
    assert geo and len(geo) <= 5
    assert all(all_units[r].chat_id == GEO for r in _ids(geo))
    with _knn_statements(conn) as seen:
        index.knn(conn, query, ALL, 5, FANOUT)
    assert len(seen) == 1
    assert "chat_id = " not in seen[0] and " k = 5" in seen[0]


@pytest.mark.parametrize(
    ("chat_ids", "fanout"),
    [(None, FANOUT), ({ARG, GEO}, FANOUT), ({ARG, GEO}, 1)],
    ids=["plain", "per-chat", "post-filter"],
)
def test_knn_applies_date_bounds_as_metadata_constraints(
    conn: sqlite3.Connection,
    loaded: chat_ru.Loaded,
    embedded: CountingEmbedder,
    chat_ids: set[int] | None,
    fanout: int,
) -> None:
    all_units = _units(conn)
    query = embedded.embed_query("Galicia счёт")
    with _knn_statements(conn) as seen:
        recent = index.knn(conn, query, Filters(chat_ids=chat_ids, since=JUNE), 5, fanout)
    assert seen and all(f"date_start >= {JUNE}" in sql for sql in seen)
    assert recent and all(all_units[r].date_start >= JUNE for r in _ids(recent))
    with _knn_statements(conn) as seen:
        older = index.knn(conn, query, Filters(chat_ids=chat_ids, until=JUNE - 1), 5, fanout)
    assert seen and all(f"date_start <= {JUNE - 1}" in sql for sql in seen)
    assert len(older) == 5 and all(all_units[r].date_start < JUNE for r in _ids(older))
    assert not set(_ids(recent)) & set(_ids(older))
    window = Filters(chat_ids=chat_ids, since=JUNE - 1, until=JUNE - 1)
    assert index.knn(conn, query, window, 5, fanout) == []


def test_knn_edge_cases(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    query = embedded.embed_query("ВНЖ")
    assert index.knn(conn, query, ALL, 0, FANOUT) == []
    assert index.knn(conn, query, Filters(chat_ids=set()), 5, FANOUT) == []
    assert index.knn(conn, [0.0] * FAKE_DIM, ALL, 5, FANOUT) == []
    with pytest.raises(EmbeddingSpaceMismatch, match="8 dimensions"):
        index.knn(conn, FakeEmbedder(dim=8).embed_query("ВНЖ"), ALL, 5, FANOUT)
    assert not conn.in_transaction


# --- wiring into sync ------------------------------------------------------------------------


ALICE = make_user(1, "Alice", "Liddell", username="alice")
BOB = make_user(2, "Bob")
ARG_CHANNEL = make_channel(1000000300, "Argentina chat", username="arg_chat", megagroup=True)


def _client(messages: list[object]) -> FakeClient:
    return FakeClient(
        dialogs=[make_dialog(ALICE), make_dialog(BOB), make_dialog(ARG_CHANNEL)],
        folders=[make_folder(3, "Argentina", include=[ARG_CHANNEL])],
        messages={CHAT: messages},
        me=make_user(42, "Me"),
    )


async def _run(
    client: FakeClient,
    conn: sqlite3.Connection,
    paths: Paths,
    embedder: FakeEmbedder | None = None,
    budget: SyncBudget | None = None,
) -> SyncReport:
    async with tg.connected(client):
        return await sync.sync_all(
            {DEFAULT_ACCOUNT: client}, conn, SYNC_CFG, paths, budget or SyncBudget(), embedder
        )


async def test_sync_all_embeds_the_units_it_built(
    conn: sqlite3.Connection, paths: Paths, embedder: CountingEmbedder
) -> None:
    client = _client(
        [
            tl.message(CHAT, 1, "where do I open an account?", sender=1),
            tl.message(CHAT, 2, "try Galicia", sender=2, reply_to=tl.reply_header(1)),
            tl.message(CHAT, 3, "anyone around?", sender=2, date=tl.at(200)),
        ]
    )
    report = await _run(client, conn, paths, embedder)
    assert report.new == 3 and report.chats_done == [CHAT]
    assert report.warnings == []
    ids = _unit_ids(conn)
    assert ids and _vec_rowids(conn) == sorted(ids)
    assert db.count_dirty_units(conn) == 0
    assert len(embedder.embedded) == len(ids)
    assert db.get_meta(conn, db.META_EMBED_MODEL) == "fake"
    query = embedder.embed_query("open an account")
    assert _ids(index.knn(conn, query, ALL, 1, FANOUT))[0] in _units_with(conn, CHAT, 1)

    old_open = _units_with(conn, CHAT, 3)
    embedder.batches.clear()
    client.messages[CHAT].append(tl.message(CHAT, 4, "yes, still here", sender=1, date=tl.at(202)))
    report = await _run(client, conn, paths, embedder)
    assert report.new == 1 and report.warnings == []
    new_ids = _unit_ids(conn)
    assert not old_open & new_ids
    assert _vec_rowids(conn) == sorted(new_ids)
    fresh = new_ids - ids
    assert fresh == _units_with(conn, CHAT, 4)
    assert embedder.embedded == [u.text for u in db.get_units_by_ids(conn, fresh)]
    assert db.count_dirty_units(conn) == 0


async def test_sync_all_without_an_embedder_leaves_units_dirty(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    report = await _run(_client([tl.message(CHAT, 1, "hello", sender=1)]), conn, paths)
    assert report.new == 1 and report.warnings == []
    assert db.count_dirty_units(conn) == len(_unit_ids(conn)) > 0
    assert not db.has_vec_table(conn)


async def test_a_cancelled_sync_stops_the_embedding_instead_of_detaching_it(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Embedding is the long step a cancelled run must not leave running behind its back: the
    cancellation expires the budget the step paces itself against, so it stops at the batch
    boundary it is at while the sync lock still covers it."""
    budget = SyncBudget()
    entered = threading.Event()

    class BlockingEmbedder(FakeEmbedder):
        """Holds a batch until the run is cancelled; bounded, so a lost abort fails the test."""

        def __init__(self) -> None:
            super().__init__()
            self.aborted = False

        def embed(self, texts: list[str]) -> list[list[float]]:
            entered.set()
            for _ in range(500):
                if budget.expired:
                    self.aborted = True
                    break
                time.sleep(0.01)
            return super().embed(texts)

    embedder = BlockingEmbedder()
    client = _client([tl.message(CHAT, 1, "hello", sender=1)])
    task = asyncio.create_task(_run(client, conn, paths, embedder, budget))
    for _ in range(500):
        if entered.is_set():
            break
        await asyncio.sleep(0.01)
    assert entered.is_set()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert embedder.aborted
    assert _vec_rowids(conn) == sorted(_unit_ids(conn))
    with SyncLock(paths):  # released, and only once the worker stopped writing
        pass


async def test_sync_all_reports_a_changed_model_as_a_warning(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client([tl.message(CHAT, 1, "hello", sender=1)])
    first = await _run(client, conn, paths, FakeEmbedder())
    assert first.warnings == []
    client.messages[CHAT].append(tl.message(CHAT, 2, "world", sender=2, date=tl.at(1)))
    report = await _run(client, conn, paths, FakeEmbedder(dim=8))
    assert report.new == 1 and report.chats_done == [CHAT]
    (warning,) = report.warnings
    assert warning.startswith("dense index not updated:") and "--reembed" in warning
    assert db.vec_dim(conn) == FAKE_DIM
    assert db.count_dirty_units(conn) > 0
    assert [m.text for m in db.get_messages(conn, CHAT)] == ["hello", "world"]


async def test_sync_all_passes_its_budget_on_and_warns_about_units_left_over(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[object] = []

    def stub(
        c: sqlite3.Connection,
        embedder: FakeEmbedder,
        batch: int = index.EMBED_BATCH,
        budget: object = None,
    ) -> int:
        seen.append(budget)
        return 0

    monkeypatch.setattr(index, "embed_dirty_units", stub)
    budget = SyncBudget()
    client = _client([tl.message(CHAT, 1, "hello", sender=1)])
    report = await _run(client, conn, paths, FakeEmbedder(), budget)
    assert seen == [budget]
    (warning,) = report.warnings
    pending = db.count_dirty_units(conn)
    assert pending > 0
    assert warning.startswith(f"{pending} units are not embedded yet")
    assert "grepogram embed" in warning


# --- cli -------------------------------------------------------------------------------------


def _cli_db(tmp_home: Path) -> Paths:
    """The fixture chats loaded into the index under ``GREPOGRAM_HOME``."""
    paths = Paths.from_env()
    connection = cli._open_db(paths)
    try:
        chat_ru.load(connection)
    finally:
        connection.close()
    return paths


def _inspect(paths: Paths) -> tuple[int | None, int, int, int]:
    """``(vec_dim, dirty units, stored vectors, units)`` of the index on disk."""
    connection = db.connect(paths)
    try:
        return (
            db.vec_dim(connection),
            db.count_dirty_units(connection),
            len(_vec_rowids(connection)),
            len(_unit_ids(connection)),
        )
    finally:
        connection.close()


def test_cli_embed_embeds_dirty_units(tmp_home: Path) -> None:
    paths = _cli_db(tmp_home)
    total = _inspect(paths)[3]
    result = runner.invoke(cli.app, ["embed"])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == f"embedded {total} units (fake, {FAKE_DIM}-d)"
    assert _inspect(paths) == (FAKE_DIM, 0, total, total)
    again = runner.invoke(cli.app, ["embed"])
    assert again.exit_code == 0, again.output
    assert again.stdout.strip() == f"dense index is up to date (fake, {FAKE_DIM}-d)"


def test_cli_embed_reembed_rebuilds_for_a_new_model(
    tmp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _cli_db(tmp_home)
    total = _inspect(paths)[3]
    assert runner.invoke(cli.app, ["embed"]).exit_code == 0
    monkeypatch.setattr(embed, "load_embedder", lambda cfg: FakeEmbedder(dim=8))
    refused = runner.invoke(cli.app, ["embed"])
    assert refused.exit_code == 1
    assert "fake (8-d)" in refused.stderr and "--reembed" in refused.stderr
    assert _inspect(paths) == (FAKE_DIM, 0, total, total)
    rebuilt = runner.invoke(cli.app, ["embed", "--reembed"])
    assert rebuilt.exit_code == 0, rebuilt.output
    assert rebuilt.stdout.strip() == f"embedded {total} units (fake, 8-d)"
    assert _inspect(paths) == (8, 0, total, total)


def test_cli_embed_fails_without_the_model(tmp_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _cli_db(tmp_home)

    def unavailable(cfg: Config) -> FakeEmbedder:
        raise ModelUnavailable("torch is not installed")

    monkeypatch.setattr(embed, "load_embedder", unavailable)
    result = runner.invoke(cli.app, ["embed"])
    assert result.exit_code == 1
    assert "error: cannot load the embedding model: torch is not installed" in result.stderr
    assert _inspect(paths)[0] is None


def test_cli_embed_refuses_while_a_sync_runs(tmp_home: Path) -> None:
    paths = _cli_db(tmp_home)
    with SyncLock(paths):
        result = runner.invoke(cli.app, ["embed"])
    assert result.exit_code == 1
    assert "another sync is running" in result.stderr
    assert _inspect(paths)[0] is None


def test_cli_sync_embeds_and_only_warns_without_the_model(
    tmp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = Paths.from_env()
    paths.ensure_dirs()
    paths.config_file.write_text(CONFIG)
    paths.session_file.touch()
    client = _client([tl.message(CHAT, 1, "hello", sender=1)])
    monkeypatch.setattr(tg, "make_client", lambda *_: client)
    result = runner.invoke(cli.app, ["sync"])
    assert result.exit_code == 0, result.output
    assert "new messages: 1" in result.stdout
    assert "warning" not in result.stderr
    assert _inspect(paths) == (FAKE_DIM, 0, 1, 1)

    def unavailable(cfg: Config) -> FakeEmbedder:
        raise ModelUnavailable("torch is not installed")

    monkeypatch.setattr(embed, "load_embedder", unavailable)
    client.messages[CHAT].append(tl.message(CHAT, 2, "world", sender=2, date=tl.at(1)))
    result = runner.invoke(cli.app, ["sync"])
    assert result.exit_code == 0, result.output
    assert "new messages: 1" in result.stdout
    assert "warning: dense index not updated: torch is not installed" in result.stderr
    assert _inspect(paths) == (FAKE_DIM, 1, 0, 1)


# --- added by the review fixes --------------------------------------------------------------


def test_ensure_embedding_space_reembed_on_a_fresh_database(conn: sqlite3.Connection) -> None:
    db.upsert_chat(conn, ChatRow(id=CHAT, type="supergroup"))
    db.insert_units(conn, [_unit([1], "one")])
    index.ensure_embedding_space(conn, FakeEmbedder(), reembed=True)
    assert db.vec_dim(conn) == FAKE_DIM
    assert db.get_meta(conn, db.META_EMBED_MODEL) == "fake"
    assert db.count_dirty_units(conn) == 1


def test_knn_fan_out_boundary_and_post_filter_shortfall(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    all_units = _units(conn)
    query = embedded.embed_query("SIM card Claro")
    with _knn_statements(conn) as seen:
        per_chat = index.knn(conn, query, Filters(chat_ids={ARG, GEO}), 5, fanout_max=2)
    assert len(seen) == 2 and all("chat_id = " in sql for sql in seen)
    assert per_chat == index.knn(conn, query, Filters(chat_ids={ARG, GEO}), 5, fanout_max=1)
    geo_units = [u for u in all_units.values() if u.chat_id == GEO]
    k = len(all_units) + 10
    with _knn_statements(conn) as seen:
        post_filtered = index.knn(conn, query, Filters(chat_ids={GEO}), k, fanout_max=0)
    assert len(seen) == 1 and "chat_id = " not in seen[0]
    assert 0 < len(post_filtered) <= len(geo_units) < k
    assert all(all_units[r].chat_id == GEO for r in _ids(post_filtered))


def test_knn_date_bounds_are_inclusive_on_the_stored_data(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, embedded: CountingEmbedder
) -> None:
    all_units = _units(conn)
    query = embedded.embed_query("Galicia счёт")
    everything = _ids(index.knn(conn, query, ALL, len(all_units), FANOUT))
    assert everything
    oldest = min(everything, key=lambda unit_id: all_units[unit_id].date_start)
    edge = all_units[oldest].date_start
    assert oldest in _ids(index.knn(conn, query, Filters(since=edge), len(all_units), FANOUT))
    assert oldest not in _ids(
        index.knn(conn, query, Filters(since=edge + 1), len(all_units), FANOUT)
    )
    assert oldest in _ids(index.knn(conn, query, Filters(until=edge), len(all_units), FANOUT))
    assert index.knn(conn, query, Filters(until=edge - 1), len(all_units), FANOUT) == []


# --- query parity -----------------------------------------------------------------------------


def _query_embedder(
    inner: FakeEmbedder | None = None, settings: tuple[object, ...] = ("a",)
) -> embed.QueryEmbedder:
    return embed.QueryEmbedder(inner or CountingEmbedder(), settings, 512)


def _other_space() -> CountingEmbedder:
    """The same id and width, other vectors: what another quantization would look like."""

    class Shifted(CountingEmbedder):
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [row[1:] + row[:1] for row in super().embed(texts)]

    return Shifted()


def _inner(wrapper: embed.QueryEmbedder) -> CountingEmbedder:
    assert isinstance(wrapper.inner, CountingEmbedder)
    return wrapper.inner


def test_parity_passes_for_the_same_model_and_is_measured_once(
    conn: sqlite3.Connection, embedded: CountingEmbedder
) -> None:
    query = _query_embedder()
    index.check_query_parity(conn, query)
    index.check_query_parity(conn, query)
    (sample,) = _inner(query).batches
    assert 1 < len(sample) <= index.PARITY_SAMPLE
    short = [unit for unit in _units(conn).values() if len(unit.text) <= query.sample_chars]
    units_by_date = sorted(short, key=lambda unit: (unit.date_start, unit.id))
    assert units_by_date[0].text in sample
    assert units_by_date[-1].text in sample


def test_parity_is_measured_again_for_other_settings_or_another_model(
    conn: sqlite3.Connection, embedded: CountingEmbedder
) -> None:
    index.check_query_parity(conn, _query_embedder())
    changed = _query_embedder(settings=("b",))
    index.check_query_parity(conn, changed)
    assert len(_inner(changed).batches) == 1
    db.set_meta(conn, db.META_EMBED_MODEL, "another")
    renamed = _query_embedder()
    renamed.name = "another"
    with pytest.raises(index.QueryParityError, match="no vectors"):
        index.check_query_parity(conn, renamed)


def test_parity_fails_with_the_measured_value_and_logs_no_text(
    conn: sqlite3.Connection, embedded: CountingEmbedder, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("DEBUG")
    query = _query_embedder(_other_space())
    for _ in range(2):
        with pytest.raises(index.QueryParityError, match=r"mean cosine -?0\.\d{4}"):
            index.check_query_parity(conn, query)
    assert len(_inner(query).batches) == 1
    assert not any(unit.text in caplog.text for unit in _units(conn).values())


def test_reembed_forgets_the_parity_results(
    conn: sqlite3.Connection, embedded: CountingEmbedder
) -> None:
    index.check_query_parity(conn, _query_embedder())
    index.ensure_embedding_space(conn, CountingEmbedder(), reembed=True)
    keys = conn.execute("SELECT key FROM meta WHERE key LIKE 'query_parity:%'").fetchall()
    assert keys == []


@pytest.mark.parametrize("failing", [True, False])
def test_a_query_embedder_writes_only_after_a_passed_check(
    conn: sqlite3.Connection, embedded: CountingEmbedder, failing: bool
) -> None:
    conn.execute("UPDATE units SET dirty = 1 WHERE id = (SELECT max(id) FROM units)")
    query = _query_embedder(_other_space() if failing else None)
    if failing:
        with pytest.raises(index.QueryParityError, match="grepogram embed"):
            index.embed_dirty_units(conn, query)
        assert db.count_dirty_units(conn) == 1
    else:
        assert index.embed_dirty_units(conn, query) == 1
        assert db.count_dirty_units(conn) == 0


def test_a_query_embedder_never_starts_an_index(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded
) -> None:
    dirty = db.count_dirty_units(conn)
    query = _query_embedder()
    with pytest.raises(index.QueryParityError, match="no vectors"):
        index.embed_dirty_units(conn, query)
    assert db.count_dirty_units(conn) == dirty
    assert db.vec_dim(conn) is None
    assert _inner(query).batches == []


def _write_query_config(paths: Paths) -> None:
    paths.config_file.write_text(
        CONFIG + '\n[models]\nquery_provider = "local"\nlocal_backend = "onnx"\n'
        'sync_embedder = "query"\n'
    )


def test_cli_sync_uses_the_query_embedder_and_reembed_the_bulk_one(
    tmp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = Paths.from_env()
    paths.ensure_dirs()
    _write_query_config(paths)
    paths.session_file.touch()
    client = _client([tl.message(CHAT, 1, "hello world", sender=1)])
    monkeypatch.setattr(tg, "make_client", lambda *_: client)

    first = runner.invoke(cli.app, ["sync"])
    assert first.exit_code == 0, first.output
    assert "warning: dense index not updated" in first.stderr
    assert "grepogram embed" in first.stderr
    assert _inspect(paths) == (None, 1, 0, 1)

    loaded: list[str] = []
    bulk = embed.load_embedder

    def spy(cfg: Config) -> embed.Embedder:
        loaded.append("bulk")
        return bulk(cfg)

    monkeypatch.setattr(embed, "load_embedder", spy)
    assert runner.invoke(cli.app, ["embed", "--reembed"]).exit_code == 0
    assert loaded == ["bulk"]

    client.messages[CHAT].append(tl.message(CHAT, 2, "another day", sender=1, date=tl.at(90)))
    second = runner.invoke(cli.app, ["sync"])
    assert second.exit_code == 0, second.output
    assert "warning" not in second.stderr
    assert loaded == ["bulk"]
    assert _inspect(paths)[1] == 0


def _batched_remote(sizes: list[int], answers: int, batch: int) -> embed.OpenAIEmbedder:
    """A remote embedder whose endpoint stops after ``answers`` requests."""

    def answer(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        sizes.append(len(texts))
        if len(sizes) > answers:
            return httpx.Response(400)
        data = [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(texts))]
        return httpx.Response(200, json={"data": data})

    models = ModelsCfg(
        embed_provider="openai",
        embed_endpoint="http://tei:8080/v1",
        embed_dim=2,
        embed_batch=batch,
    )
    consent = remote.fingerprint("embed", "openai", models.embed_endpoint, models.embed)
    cfg = Config(models=dataclasses.replace(models, embed_consent=consent))
    return embed.OpenAIEmbedder(cfg, transport=httpx.MockTransport(answer))


def test_slices_split_into_requests_stay_committed_when_one_fails(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded
) -> None:
    total = db.count_dirty_units(conn)
    sizes: list[int] = []
    with pytest.raises(RemoteError, match="400"):
        index.embed_dirty_units(conn, _batched_remote(sizes, 3, 2), batch=4)
    # a remote slice is one request; the refused one is followed by the probe, refused too
    assert sizes == [2, 2, 2, 2, 1]
    assert db.count_dirty_units(conn) == total - 6


@pytest.mark.parametrize("batch", [2, 1000])
def test_reembed_probes_with_one_request_of_the_batch_size(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, batch: int
) -> None:
    total, _ = db.unit_totals(conn)
    sizes: list[int] = []
    index.ensure_embedding_space(conn, _batched_remote(sizes, 1, batch), reembed=True)
    assert sizes == [min(total, batch, index.EMBED_BATCH)]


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
    consent = remote.consent_value(cfg, "embed")
    config.save(replace(cfg, models=replace(cfg.models, embed_consent=consent)), paths)
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if len(sent) == allowed:
            config.update(paths, lambda c: replace(c, models=replace(c.models, embed_consent="")))
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    embedder = OpenAIEmbedder(config.load(paths), transport=httpx.MockTransport(handle))
    total = db.count_dirty_units(conn)
    assert total > batch
    with pytest.raises(remote.ConsentWithdrawn):
        index.embed_dirty_units(conn, embedder, batch=batch)
    assert len(sent) == allowed
    assert len(_vec_rowids(conn)) == kept
    assert db.count_dirty_units(conn) == total - kept


# --- a remote bulk embedder ------------------------------------------------------------------


def _endpoint(
    handle: Callable[[httpx.Request], httpx.Response], batch: int = 32, **models: object
) -> embed.OpenAIEmbedder:
    cfg = ModelsCfg(
        embed_provider="openai",
        embed_endpoint="http://tei:8080/v1",
        embed_dim=FAKE_DIM,
        embed_batch=batch,
    )
    cfg = dataclasses.replace(cfg, **models)  # type: ignore[arg-type]
    consent = remote.fingerprint("embed", "openai", cfg.embed_endpoint, cfg.embed)
    return OpenAIEmbedder(
        Config(models=dataclasses.replace(cfg, embed_consent=consent)),
        transport=httpx.MockTransport(handle),
    )


def _inputs(request: httpx.Request) -> list[str]:
    texts = json.loads(request.content)["input"]
    assert isinstance(texts, list)
    return texts


def _answer(vectors: list[list[float]]) -> httpx.Response:
    data = [{"index": i, "embedding": vector} for i, vector in enumerate(vectors)]
    return httpx.Response(200, json={"data": data})


def _like_the_fake(texts: list[str]) -> list[list[float]]:
    """The vectors the fake would store, a featureless text made non-zero."""
    return [v if any(v) else [1.0] + v[1:] for v in FakeEmbedder().embed(texts)]


class _Refusing:
    """An endpoint that refuses a request holding a text with ``poison`` in it."""

    def __init__(self, poison: str, status: int = 400) -> None:
        self.poison = poison
        self.status = status
        self.sizes: list[int] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        texts = _inputs(request)
        self.sizes.append(len(texts))
        if any(self.poison in text for text in texts):
            return httpx.Response(self.status)
        return _answer(_like_the_fake(texts))


def _poison(conn: sqlite3.Connection, position: int) -> int:
    unit_id = sorted(_units(conn))[position]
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
    endpoint = _Refusing("POISON", status)
    assert index.embed_dirty_units(conn, _endpoint(endpoint, batch)) == total - 1
    assert [unit.id for unit in db.get_dirty_units(conn, total)] == [bad]
    assert "refused the text of 1 units" in caplog.text
    # the next run meets it first and still gets past it
    assert index.embed_dirty_units(conn, _endpoint(endpoint, batch)) == 0
    assert db.count_dirty_units(conn) == 1


def test_an_endpoint_refusing_everything_stops_after_one_probe(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded
) -> None:
    total = db.count_dirty_units(conn)
    endpoint = _Refusing("")
    with pytest.raises(RemoteError, match="400"):
        index.embed_dirty_units(conn, _endpoint(endpoint, 8))
    assert endpoint.sizes == [8, 1]
    assert db.count_dirty_units(conn) == total


@pytest.mark.parametrize("left", [5.0, 100.0])
def test_a_budgeted_pass_caps_each_request_by_the_time_left(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded, left: float
) -> None:
    timeouts: list[float] = []

    def handle(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"]["read"])
        return _answer(_like_the_fake(_inputs(request)))

    budget = SyncBudget(left, clock=Clock())
    index.embed_dirty_units(conn, _endpoint(handle, 4), budget=budget)
    assert timeouts
    assert max(timeouts) == pytest.approx(min(left, remote.BACKGROUND_BUDGET.seconds), abs=0.5)


def test_a_cancelled_pass_stops_at_the_next_request(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded
) -> None:
    budget = SyncBudget()
    sizes: list[int] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sizes.append(len(_inputs(request)))
        budget.cancel()
        return _answer(_like_the_fake(_inputs(request)))

    assert index.embed_dirty_units(conn, _endpoint(handle, 2), budget=budget) == 2
    assert sizes == [2]


def test_a_request_the_budget_cut_short_ends_the_pass_quietly(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded
) -> None:
    clock = Clock()

    def handle(request: httpx.Request) -> httpx.Response:
        clock.now = 100.0
        raise httpx.ReadTimeout("slow")

    budget = SyncBudget(5.0, clock=clock)
    assert index.embed_dirty_units(conn, _endpoint(handle, 2), budget=budget) == 0


def test_a_remote_embedder_serving_the_stored_model_is_checked_once_and_writes(
    conn: sqlite3.Connection, embedded: CountingEmbedder
) -> None:
    db.set_meta(conn, db.META_EMBED_MODEL, "fake")
    requests: list[list[str]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(_inputs(request))
        return _answer(_like_the_fake(_inputs(request)))

    for _ in range(2):
        index.check_query_parity(conn, _endpoint(handle, embed="fake"))
    assert len(requests) == 1


def test_a_remote_embedder_of_another_space_writes_and_answers_nothing(
    conn: sqlite3.Connection, embedded: CountingEmbedder
) -> None:
    conn.execute("UPDATE units SET dirty = 1 WHERE id = (SELECT max(id) FROM units)")
    vectors = len(_vec_rowids(conn))

    def handle(request: httpx.Request) -> httpx.Response:
        rows = _like_the_fake(_inputs(request))
        return _answer([row[1:] + row[:1] for row in rows])

    other = _endpoint(handle, embed="fake")
    with pytest.raises(index.QueryParityError, match=r"mean cosine -?0\.\d{4}.*--reembed"):
        index.embed_dirty_units(conn, other)
    with pytest.raises(index.QueryParityError):
        index.check_query_parity(conn, other, remote.QUERY_BUDGET)
    assert (len(_vec_rowids(conn)), db.count_dirty_units(conn)) == (vectors, 1)
    # a re-embed replaces the space, so it is not held to the old one
    index.ensure_embedding_space(conn, other, reembed=True)


def test_parity_samples_the_shortest_units_of_an_index_of_long_ones(
    conn: sqlite3.Connection, embedded: CountingEmbedder
) -> None:
    query = _query_embedder()
    query.sample_chars = 1
    index.check_query_parity(conn, query)
    (sample,) = _inner(query).batches
    shortest = min(_units(conn).values(), key=lambda unit: (len(unit.text), unit.id))
    assert shortest.text in sample


def _tilted(cosine: float) -> CountingEmbedder:
    """Every vector turned away from the stored one until their cosine is ``cosine``."""

    class Tilted(CountingEmbedder):
        def embed(self, texts: list[str]) -> list[list[float]]:
            out = []
            for row in super().embed(texts):
                free = row.index(0.0)
                turned = [cosine * value for value in row]
                turned[free] = math.sqrt(1 - cosine**2)
                out.append(turned)
            return out

    return Tilted()


@pytest.mark.parametrize(("cosine", "trusted"), [(0.90, False), (0.97, True)])
def test_the_parity_threshold_lies_between_wrong_pooling_and_int8(
    conn: sqlite3.Connection, embedded: CountingEmbedder, cosine: float, trusted: bool
) -> None:
    query = _query_embedder(_tilted(cosine))
    if trusted:
        index.check_query_parity(conn, query)
    else:
        with pytest.raises(index.QueryParityError, match="0.9000"):
            index.check_query_parity(conn, query)


def test_parity_refuses_an_embedder_that_returns_nan(
    conn: sqlite3.Connection, embedded: CountingEmbedder
) -> None:
    class Broken(CountingEmbedder):
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[math.nan] * self.dim for _ in texts]

    with pytest.raises(index.QueryParityError, match="nan"):
        index.check_query_parity(conn, _query_embedder(Broken()))


def test_parity_samples_the_shortest_units_when_all_are_long(
    conn: sqlite3.Connection, embedded: CountingEmbedder
) -> None:
    query = _query_embedder()
    query.sample_chars = 1
    index.check_query_parity(conn, query)
    assert _inner(query).batches


def test_parity_stands_when_its_result_cannot_be_saved(
    conn: sqlite3.Connection, embedded: CountingEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def busy(*args: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(db, "set_meta", busy)
    index.check_query_parity(conn, _query_embedder())


def test_the_reembed_probe_holds_no_stored_text(
    conn: sqlite3.Connection, loaded: chat_ru.Loaded
) -> None:
    asked: list[list[str]] = []

    class Recording(CountingEmbedder):
        def embed(self, texts: list[str]) -> list[list[float]]:
            asked.append(list(texts))
            return super().embed(texts)

    index.ensure_embedding_space(conn, Recording(), reembed=True)
    assert asked and set(asked[0]) == {index._PROBE_TEXT}
