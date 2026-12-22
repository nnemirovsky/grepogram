"""The extraction pass: its offline half, its network half and the two writers under both.

Nothing here reaches Telegram — ``FakeClient`` answers ``get_messages`` and ``download_media``
from the fixtures registered on it, and the committed ``sample.pdf`` is what a download writes.
"""

import dataclasses
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from telethon import errors
from telethon.tl import functions, types

from grepogram import config, db, extract, index, media, remote, search, sync, tg, units
from grepogram.extract import ExtractError
from grepogram.models import (
    DEFAULT_ACCOUNT,
    ChatRow,
    Config,
    Filters,
    MediaCfg,
    MessageRow,
    Source,
    TelegramCfg,
    UnitsCfg,
)
from grepogram.paths import Paths
from grepogram.sync import SyncBudget
from tests.fakes import FakeClient, FakeWorld, make_channel, make_dialog, make_user, with_consent
from tests.fixtures import tl

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SAMPLE_PDF = FIXTURES / "sample.pdf"
CHAT_ID = -1000000000100
OTHER_ID = -1000000000101
REAL_REGISTRY = extract.registry
REAL_CLIENT = remote.client
AZURE_KEY_ENV = "GREPOGRAM_TEST_OCR_KEY"


def _chat(chat_id: int = CHAT_ID) -> ChatRow:
    return ChatRow(id=chat_id, type="supergroup", title=f"chat {chat_id}", source_id="chat:@x")


def _cfg(**media_kw: Any) -> Config:
    return Config(telegram=TelegramCfg(api_id=1, api_hash="h"), media=MediaCfg(**media_kw))


def _message(chat_id: int, msg_id: int, **overrides: Any) -> MessageRow:
    fields: dict[str, Any] = {
        "chat_id": chat_id,
        "msg_id": msg_id,
        "date": 1_700_000_000 + msg_id,
        "text": "",
    }
    fields.update(overrides)
    return MessageRow(**fields)


def _pdf_row(chat_id: int, msg_id: int, name: str = "note.pdf") -> MessageRow:
    return _message(chat_id, msg_id, media_kind="document", media_filename=name)


def _states(conn: sqlite3.Connection) -> dict[int, int]:
    """``msg_id`` to ``media_state`` for every stored row."""
    rows = conn.execute("SELECT msg_id, media_state FROM messages ORDER BY msg_id")
    return {int(row["msg_id"]): int(row["media_state"]) for row in rows}


def _indexed(conn: sqlite3.Connection) -> dict[int, int]:
    rows = conn.execute("SELECT msg_id, indexed FROM messages ORDER BY msg_id")
    return {int(row["msg_id"]): int(row["indexed"]) for row in rows}


def _text(conn: sqlite3.Connection, msg_id: int) -> str | None:
    row = conn.execute("SELECT extracted_text FROM messages WHERE msg_id = ?", (msg_id,)).fetchone()
    value = row["extracted_text"]
    return None if value is None else str(value)


def _fetches(client: FakeClient) -> list[dict[str, Any]]:
    """What the pass asked Telegram to re-fetch, one entry per ``get_messages`` batch."""
    return [args for name, args in client.calls if name == "get_messages"]


ACCOUNT = [
    make_channel(100, "chat", username="xchat", megagroup=True),
    make_channel(101, "other chat", megagroup=True),
    make_channel(900, "News", username="news"),
]
"""The dialogs of the account these tests run against: the two chats and the channel.

The discussion group (901) is deliberately not one of them — it is indexed through the channel's
link and the account never joined it, which is the one chat the pass has to resolve through
``GetFullChannelRequest`` rather than through the dialog list.
"""


def _news_full() -> types.messages.ChatFull:
    """``GetFullChannelRequest`` on the channel, answering with its linked group among ``chats``.

    That answer is what caches the group: Telethon writes the peers of every result into the
    session, which is the whole of how a link-only group becomes addressable by id.
    """
    return types.messages.ChatFull(
        full_chat=types.ChannelFull(
            id=900,
            about="",
            read_inbox_max_id=0,
            read_outbox_max_id=0,
            unread_count=0,
            chat_photo=types.PhotoEmpty(id=0),
            notify_settings=types.PeerNotifySettings(),
            bot_info=[],
            pts=0,
            linked_chat_id=901,
        ),
        chats=[ACCOUNT[2], make_channel(901, "News chat", megagroup=True)],
        users=[],
    )


def _client(**kwargs: Any) -> FakeClient:
    """A ``FakeClient`` as ``grepogram extract`` meets one: the account's dialogs, cache empty.

    ``tg.make_client`` hands the command a private in-memory copy of the session file holding the
    data centre and the auth key alone, so nothing is addressable by bare id until the pass warms
    the cache itself (:func:`grepogram.accounts.warm_peer_cache`). Every client here starts that
    way, which is what makes these tests able to fail when it does not.
    """
    kwargs.setdefault("dialogs", [make_dialog(entity) for entity in ACCOUNT])
    kwargs.setdefault("responses", {functions.channels.GetFullChannelRequest: _news_full()})
    return FakeClient(**kwargs)


def _pdf_client(*msg_ids: int, chat_id: int = CHAT_ID, name: str = "note.pdf") -> FakeClient:
    """A client holding one PDF message per id, each downloading the committed fixture."""
    payload = SAMPLE_PDF.read_bytes()
    return _client(
        messages={chat_id: [tl.document_message(chat_id, i, name) for i in msg_ids]},
        downloads={(chat_id, i): payload for i in msg_ids},
    )


def _stub(text: str = "stub text") -> extract.Extractor:
    """An extractor that reads nothing and answers ``text`` — a registry entry with no library."""
    return lambda _: text


@pytest.fixture(autouse=True)
def one_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin what this build can read, so no assertion here depends on the machine it runs on.

    ``document`` is what CI can run (pypdf and python-docx are in the dev group); ``photo`` needs
    a Mac carrying the ``media`` extra, so it is deliberately absent and the tests that want it
    register their own.
    """
    monkeypatch.setattr(
        extract, "registry", lambda cfg: ({"document": extract.extract_document}, None)
    )


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    """A home for the sync lock the extract-then-sync crossing takes."""
    return Paths.under(tmp_path / "home")


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Downloads land in a directory the test can look inside after the pass has ended."""
    directory = tmp_path / "scratch"
    directory.mkdir()

    def visible() -> Any:
        class _Kept:
            def __enter__(self) -> Path:
                return directory

            def __exit__(self, *_: Any) -> None:
                return None

        return _Kept()

    monkeypatch.setattr(media, "_scratch", visible)
    return directory


# --- the writers -------------------------------------------------------------------------


def test_set_media_text_stores_the_text_and_flags_the_row(conn: sqlite3.Connection) -> None:
    """The one transition that changes a rendered line is the one that flags a rebuild."""
    db.upsert_chat(conn, _chat())
    [row_id] = db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    db.mark_indexed(conn, [row_id])
    db.set_media_text(conn, row_id, "recognised text")
    assert _text(conn, 1) == "recognised text"
    assert _states(conn) == {1: db.MEDIA_EXTRACTED}
    assert _indexed(conn) == {1: 0}
    assert not conn.in_transaction


def test_set_media_state_writes_the_state_and_leaves_indexed_alone(
    conn: sqlite3.Connection,
) -> None:
    db.upsert_chat(conn, _chat())
    ids = db.upsert_messages(conn, [_pdf_row(CHAT_ID, i) for i in (1, 2)])
    db.mark_indexed(conn, ids)
    db.set_media_state(conn, ids, db.MEDIA_SKIPPED)
    assert _states(conn) == {1: db.MEDIA_SKIPPED, 2: db.MEDIA_SKIPPED}
    assert _indexed(conn) == {1: 1, 2: 1}
    assert _text(conn, 1) is None
    assert not conn.in_transaction


def test_set_media_state_handles_more_ids_than_one_in_list(conn: sqlite3.Connection) -> None:
    db.upsert_chat(conn, _chat())
    ids = db.upsert_messages(conn, [_pdf_row(CHAT_ID, i) for i in range(1, db.IN_BATCH + 3)])
    db.set_media_state(conn, ids, db.MEDIA_UNSUPPORTED)
    assert set(_states(conn).values()) == {db.MEDIA_UNSUPPORTED}


def test_move_media_state_moves_only_the_named_kinds(conn: sqlite3.Connection) -> None:
    db.upsert_chat(conn, _chat())
    db.upsert_messages(
        conn,
        [
            _message(CHAT_ID, 1, media_kind="video"),
            _pdf_row(CHAT_ID, 2),
            _message(CHAT_ID, 3),
        ],
    )
    moved = db.move_media_state(conn, ["video"], frm=db.MEDIA_PENDING, to=db.MEDIA_UNSUPPORTED)
    assert moved == 1
    assert _states(conn) == {1: db.MEDIA_UNSUPPORTED, 2: db.MEDIA_PENDING, 3: db.MEDIA_PENDING}
    assert db.move_media_state(conn, [], frm=db.MEDIA_PENDING, to=db.MEDIA_DISABLED) == 0
    assert not conn.in_transaction


def test_pending_queries_see_only_media_at_pending(conn: sqlite3.Connection) -> None:
    db.upsert_chat(conn, _chat())
    db.upsert_chat(conn, _chat(OTHER_ID))
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1), _message(CHAT_ID, 2), _pdf_row(OTHER_ID, 1)])
    assert db.count_pending_media(conn) == 2
    # marked channel ids are negative, so ascending order puts the later one first
    assert db.chats_with_pending_media(conn) == [OTHER_ID, CHAT_ID]
    assert [row.chat_id for row in db.messages_pending_media(conn, 10, CHAT_ID)] == [CHAT_ID]
    assert [row.chat_id for row in db.messages_pending_media(conn, 10, OTHER_ID)] == [OTHER_ID]
    assert len(db.messages_pending_media(conn, 1, CHAT_ID)) == 1
    assert db.count_pending_media(conn, [CHAT_ID]) == 1
    assert db.count_pending_media(conn, []) == 0, "an empty scope is not the whole index"
    db.set_media_state(conn, [1], db.MEDIA_UNSUPPORTED)
    assert db.count_pending_media(conn) == 1


# --- the offline half --------------------------------------------------------------------


def _mixed(conn: sqlite3.Connection) -> list[int]:
    """One row of every media kind plus a text row, all freshly stored and pending."""
    db.upsert_chat(conn, _chat())
    rows = [_message(CHAT_ID, i, media_kind=kind) for i, kind in enumerate(media.ALL_KINDS, 1)]
    rows.append(_message(CHAT_ID, len(rows) + 1))
    return db.upsert_messages(conn, rows)


def _kind_states(conn: sqlite3.Connection) -> dict[str | None, int]:
    rows = conn.execute("SELECT media_kind, media_state FROM messages")
    return {row["media_kind"]: int(row["media_state"]) for row in rows}


def test_the_offline_pass_parks_every_kind_with_no_extractor(conn: sqlite3.Connection) -> None:
    _mixed(conn)
    extractors = {"document": extract.extract_document}
    parked, disabled, requeued = media.resolve_offline_states(conn, _cfg(), extractors)  # type: ignore[arg-type]
    assert (parked, disabled, requeued) == (len(media.ALL_KINDS) - 1, 0, 0)
    states = _kind_states(conn)
    assert states["document"] == db.MEDIA_PENDING
    assert states["photo"] == db.MEDIA_UNSUPPORTED
    assert states["voice"] == db.MEDIA_UNSUPPORTED
    assert states["video_note"] == db.MEDIA_UNSUPPORTED
    assert states[None] == db.MEDIA_PENDING, "a row with no media is not the pass's business"


def test_the_offline_pass_parks_documents_no_extractor_can_read(conn: sqlite3.Connection) -> None:
    """``document`` is ``sync.document_kind``'s fallback, so most attachments wear that kind.

    Deciding on the stored filename is what keeps a 5 MB spreadsheet from being re-fetched,
    downloaded in full and only then refused by the dispatcher — every run, and again under
    ``--retry-failed``.
    """
    db.upsert_chat(conn, _chat())
    names = ["note.pdf", "form.DOCX", "prices.xlsx", "photos.zip", "archive.pdf.gz", "readme"]
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, i, n) for i, n in enumerate(names, 1)])
    db.upsert_messages(conn, [_message(CHAT_ID, 7, media_kind="document")])
    parked, _, _ = media.resolve_offline_states(
        conn, _cfg(), {"document": extract.extract_document}
    )
    assert parked == 4
    assert _states(conn) == {
        1: db.MEDIA_PENDING,
        2: db.MEDIA_PENDING,
        3: db.MEDIA_UNSUPPORTED,
        4: db.MEDIA_UNSUPPORTED,
        5: db.MEDIA_UNSUPPORTED,
        6: db.MEDIA_UNSUPPORTED,
        7: db.MEDIA_PENDING,
    }


def test_retry_failed_does_not_requeue_a_document_nothing_can_read(
    conn: sqlite3.Connection,
) -> None:
    """``--retry-failed`` lifts every unsupported row back into the queue; the suffix rule then
    puts this one straight back, so a run cannot download it again."""
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1, "prices.xlsx"), _pdf_row(CHAT_ID, 2)])
    db.set_media_state(conn, [1, 2], db.MEDIA_UNSUPPORTED)
    media.resolve_offline_states(
        conn, _cfg(), {"document": extract.extract_document}, retry_failed=True
    )
    assert _states(conn) == {1: db.MEDIA_UNSUPPORTED, 2: db.MEDIA_PENDING}


async def test_a_document_nothing_can_read_is_never_downloaded(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """End to end: no ``get_messages``, no ``download_media``, and no failed row to retry."""
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1, "prices.xlsx")])
    client = _client(
        messages={CHAT_ID: [tl.document_message(CHAT_ID, 1, "prices.xlsx")]},
        downloads={(CHAT_ID, 1): b"x" * 5_000_000},
    )
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert (report.unsupported, report.failed, report.remaining) == (1, 0, 0)
    assert client.calls == []
    assert _states(conn) == {1: db.MEDIA_UNSUPPORTED}


def test_the_offline_pass_changes_no_indexed_value(conn: sqlite3.Connection) -> None:
    """The hazard this whole design is built around.

    Most kinds have no extractor, so flagging here would mark tens of thousands of rows across
    every chat — and ``sync._sync_chats``' deferred ``index_pending`` loop has no budget check,
    so the next 20-second auto-sync inside a ``search`` would rebuild and re-embed all of them.
    """
    ids = _mixed(conn)
    db.mark_indexed(conn, ids)
    before = _indexed(conn)
    media.resolve_offline_states(conn, _cfg(ocr=False), {"document": extract.extract_document})
    assert _indexed(conn) == before
    assert set(before.values()) == {1}


def test_a_disabled_kind_is_parked_and_requeued_when_it_comes_back(
    conn: sqlite3.Connection,
) -> None:
    _mixed(conn)
    extractors: Any = {"document": extract.extract_document, "photo": extract.ocr_image}
    _, disabled, _ = media.resolve_offline_states(conn, _cfg(documents=False), extractors)
    assert disabled == 1
    assert _kind_states(conn)["document"] == db.MEDIA_DISABLED
    assert _kind_states(conn)["photo"] == db.MEDIA_PENDING
    _, _, requeued = media.resolve_offline_states(conn, _cfg(), extractors)
    assert requeued == 1
    assert _kind_states(conn)["document"] == db.MEDIA_PENDING


def test_a_kind_that_is_both_switched_off_and_unreadable_here_is_unsupported(
    conn: sqlite3.Connection,
) -> None:
    """No extractor is the stronger fact: switching it back on must not queue the unreadable."""
    _mixed(conn)
    media.resolve_offline_states(conn, _cfg(ocr=False), {"document": extract.extract_document})
    assert _kind_states(conn)["photo"] == db.MEDIA_UNSUPPORTED
    media.resolve_offline_states(conn, _cfg(), {"document": extract.extract_document})
    assert _kind_states(conn)["photo"] == db.MEDIA_UNSUPPORTED


def test_disabled_kinds_follow_the_two_switches() -> None:
    assert media.disabled_kinds(_cfg()) == set()
    assert media.disabled_kinds(_cfg(ocr=False)) == {"photo"}
    assert media.disabled_kinds(_cfg(documents=False)) == {"document"}
    assert media.disabled_kinds(_cfg(ocr=False, documents=False)) == {"photo", "document"}


async def test_the_offline_states_are_resolved_with_no_client_call_at_all(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not one of the tens of thousands of parked rows costs a Telegram request."""
    ids = _mixed(conn)
    db.mark_indexed(conn, ids)
    monkeypatch.setattr(
        extract,
        "registry",
        lambda cfg: ({"document": extract.extract_document, "photo": _stub()}, None),
    )
    client = _client()
    report = await media.run(
        conn, {DEFAULT_ACCOUNT: client}, _cfg(ocr=False, documents=False), SyncBudget()
    )
    assert client.calls == []
    assert report.disabled == 2
    assert report.unsupported == len(media.ALL_KINDS) - 2
    assert report.extracted == 0
    assert set(_indexed(conn).values()) == {1}


# --- the network half --------------------------------------------------------------------


async def test_a_pdf_is_downloaded_extracted_and_stored(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    # through `_synced`, so the chat carries the units a sync leaves behind: a chat with none is
    # the stranded state the flag is kept raised for, which its own test below covers
    _synced(conn, [_pdf_row(CHAT_ID, 1)], _cfg())
    client = _pdf_client(1)
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert report.extracted == 1
    assert report.remaining == 0
    stored = _text(conn, 1)
    assert stored and "sample pdf" in stored.lower()
    assert _states(conn) == {1: db.MEDIA_EXTRACTED}
    assert _indexed(conn) == {1: 1}, "the pass rebuilt the row it flagged, in the same transaction"
    assert _fetches(client) == [{"chat_id": CHAT_ID, "limit": None, "ids": [1]}]
    assert [name for name, _ in client.calls if name == "download_media"]


async def test_a_dm_under_a_synthetic_id_is_re_fetched_by_its_peer_id(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """A second account's private chat with a person the default account also talks to is stored
    under a synthetic id: the re-fetch and the download name the peer, the text lands on the
    row under that synthetic id, and the default account's conversation is not touched."""
    alice = make_user(1, "Alice")
    db.upsert_chat(conn, ChatRow(id=1, type="user", title="Alice", source_id="chat:@alice"))
    chat = db.upsert_chat(
        conn,
        ChatRow(id=1, type="user", title="Alice", source_id="work/chat:@alice", scope="work"),
        "work",
    )
    assert chat.id == db.SYNTHETIC_BASE and chat.peer_id == 1
    sync.on_chat_synced(conn, chat, _cfg(), db.upsert_messages(conn, [_pdf_row(chat.id, 1)]))
    client = _client(
        dialogs=[make_dialog(alice)],
        messages={1: [tl.document_message(1, 1, "note.pdf")]},
        downloads={(1, 1): SAMPLE_PDF.read_bytes()},
    )
    report = await media.run(conn, {"work": client}, _cfg(), SyncBudget())
    assert report.extracted == 1 and report.warnings == []
    assert _fetches(client) == [{"chat_id": 1, "limit": None, "ids": [1]}]
    [stored] = db.get_messages(conn, chat.id)
    assert stored.extracted_text and "sample pdf" in stored.extracted_text.lower()
    assert db.get_messages(conn, 1) == []


async def test_the_temp_file_is_removed_after_a_success(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    await media.run(conn, {DEFAULT_ACCOUNT: _pdf_client(1)}, _cfg(), SyncBudget())
    assert list(scratch.iterdir()) == []


async def test_the_temp_file_is_removed_after_a_failed_extraction(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    client = _client(
        messages={CHAT_ID: [tl.document_message(CHAT_ID, 1, "note.pdf")]},
        downloads={(CHAT_ID, 1): b"not a pdf at all"},
    )
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert report.failed == 1
    assert _states(conn) == {1: db.MEDIA_FAILED}
    assert list(scratch.iterdir()) == []


async def test_the_temp_file_carries_the_extension_the_dispatcher_reads(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """A name is only ever a suffix here — the rest of it has no business becoming a path."""
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1, name="../../../etc/pass wd.PDF")])
    client = _pdf_client(1, name="../../../etc/pass wd.PDF")
    await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    [call] = [args for name, args in client.calls if name == "download_media"]
    assert Path(str(call["file"])).name == f"{CHAT_ID}_1.pdf"
    assert Path(str(call["file"])).parent == scratch
    assert _states(conn) == {1: db.MEDIA_EXTRACTED}


async def test_a_file_over_the_cap_is_skipped_before_it_is_downloaded(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    db.upsert_chat(conn, _chat())
    ids = db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    db.mark_indexed(conn, ids)
    message = tl.document_message(CHAT_ID, 1, "huge.pdf")
    message.media.document.size = 21 * 1024 * 1024
    client = _client(messages={CHAT_ID: [message]}, downloads={(CHAT_ID, 1): b"never read"})
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert report.skipped == 1
    assert _states(conn) == {1: db.MEDIA_SKIPPED}
    assert _indexed(conn) == {1: 1}, "nothing was read, so nothing needs a rebuild"
    assert not [name for name, _ in client.calls if name == "download_media"]


async def test_a_file_at_the_cap_is_still_downloaded(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    message = tl.document_message(CHAT_ID, 1, "note.pdf")
    message.media.document.size = 20 * 1024 * 1024
    client = _client(
        messages={CHAT_ID: [message]}, downloads={(CHAT_ID, 1): SAMPLE_PDF.read_bytes()}
    )
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert report.extracted == 1


async def test_a_message_telegram_no_longer_returns_is_failed_not_lost(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    report = await media.run(
        conn, {DEFAULT_ACCOUNT: _client(messages={CHAT_ID: []})}, _cfg(), SyncBudget()
    )
    assert report.failed == 1
    assert _states(conn) == {1: db.MEDIA_FAILED}


async def test_media_that_will_not_download_is_failed(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    client = _client(messages={CHAT_ID: [tl.document_message(CHAT_ID, 1, "note.pdf")]})
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert report.failed == 1
    assert _states(conn) == {1: db.MEDIA_FAILED}


async def test_a_failed_extraction_is_retried_only_with_retry_failed(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    broken = _client(
        messages={CHAT_ID: [tl.document_message(CHAT_ID, 1, "note.pdf")]},
        downloads={(CHAT_ID, 1): b"not a pdf at all"},
    )
    assert (await media.run(conn, {DEFAULT_ACCOUNT: broken}, _cfg(), SyncBudget())).failed == 1
    good = _pdf_client(1)
    again = await media.run(conn, {DEFAULT_ACCOUNT: good}, _cfg(), SyncBudget())
    assert (again.extracted, again.requeued) == (0, 0)
    assert good.calls == [], "a failed row stays out of the queue until it is asked for"
    retried = await media.run(
        conn, {DEFAULT_ACCOUNT: good}, _cfg(), SyncBudget(), retry_failed=True
    )
    assert (retried.extracted, retried.requeued) == (1, 1)
    assert _states(conn) == {1: db.MEDIA_EXTRACTED}


async def test_retry_failed_requeues_what_an_earlier_build_could_not_read(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Installing the ``media`` extra is the only way out of ``MEDIA_UNSUPPORTED``."""
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_message(CHAT_ID, 1, media_kind="photo")])
    client = _client(
        messages={CHAT_ID: [tl.photo_message(CHAT_ID, 1)]},
        downloads={(CHAT_ID, 1): b"jpeg bytes"},
    )
    monkeypatch.setattr(extract, "registry", lambda cfg: ({}, None))
    assert (await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())).unsupported >= 1
    assert _states(conn) == {1: db.MEDIA_UNSUPPORTED}
    assert (
        await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget(), retry_failed=True)
    ).requeued == 0
    assert _states(conn) == {1: db.MEDIA_UNSUPPORTED}, "still no extractor, still nothing to queue"
    monkeypatch.setattr(extract, "registry", lambda cfg: ({"photo": _stub("now readable")}, None))
    report = await media.run(
        conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget(), retry_failed=True
    )
    assert (report.requeued, report.extracted) == (1, 1)
    assert _text(conn, 1) == "now readable"


async def test_a_photo_is_read_by_the_registered_extractor(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole point, with the one call CI cannot make replaced: OCR text lands on the row."""
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_message(CHAT_ID, 1, media_kind="photo")])
    monkeypatch.setattr(
        extract, "registry", lambda cfg: ({"photo": lambda path: f"read {path.name}"}, None)
    )
    client = _client(
        messages={CHAT_ID: [tl.photo_message(CHAT_ID, 1)]},
        downloads={(CHAT_ID, 1): b"jpeg bytes"},
    )
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert report.extracted == 1
    assert _text(conn, 1) == f"read {CHAT_ID}_1"


async def test_an_image_holding_no_text_is_extracted_not_failed(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_message(CHAT_ID, 1, media_kind="photo")])
    monkeypatch.setattr(extract, "registry", lambda cfg: ({"photo": _stub("")}, None))
    client = _client(
        messages={CHAT_ID: [tl.photo_message(CHAT_ID, 1)]},
        downloads={(CHAT_ID, 1): b"jpeg bytes"},
    )
    assert (await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())).extracted == 1
    assert _states(conn) == {1: db.MEDIA_EXTRACTED}
    assert _text(conn, 1) == ""


async def test_a_kind_with_no_extractor_that_reaches_the_loop_is_parked_not_downloaded(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The net under the offline pass: nothing is fetched for a kind nothing here can read."""
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_message(CHAT_ID, 1, media_kind="video")])
    monkeypatch.setattr(media, "resolve_offline_states", lambda *_, **__: (0, 0, 0))
    client = _client(
        messages={CHAT_ID: [tl.document_message(CHAT_ID, 1, "clip.mp4")]},
        downloads={(CHAT_ID, 1): b"video bytes"},
    )
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert report.unsupported == 1
    assert _states(conn) == {1: db.MEDIA_UNSUPPORTED}
    assert not [name for name, _ in client.calls if name == "download_media"]


async def test_the_pass_is_off_when_media_enabled_is_false(conn: sqlite3.Connection) -> None:
    db.upsert_chat(conn, _chat())
    ids = db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    db.mark_indexed(conn, ids)
    client = _pdf_client(1)
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(enabled=False), SyncBudget())
    assert client.calls == []
    assert report.extracted == 0
    assert report.remaining == 1
    assert report.warnings and "enabled is false" in report.warnings[0]
    assert _states(conn) == {1: db.MEDIA_PENDING}
    assert _indexed(conn) == {1: 1}


# --- the budget and what a run keeps -------------------------------------------------------


async def test_the_budget_stops_the_pass_and_the_next_run_resumes(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch commits what it read; the rest stays queued and the next run picks it up."""
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, i) for i in (1, 2, 3)])
    client = _pdf_client(1, 2, 3)
    budget = SyncBudget()
    real_read = media._read

    def read_then_run_out(extractor: Any, path: Path) -> str:
        budget.cancel()  # the last thing this run has time for
        return str(real_read(extractor, path))

    monkeypatch.setattr(media, "_read", read_then_run_out)
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), budget)
    assert report.extracted == 1
    assert report.remaining == 2
    assert _states(conn) == {1: db.MEDIA_EXTRACTED, 2: db.MEDIA_PENDING, 3: db.MEDIA_PENDING}
    monkeypatch.setattr(media, "_read", real_read)
    rest = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert rest.extracted == 2
    assert _states(conn) == dict.fromkeys((1, 2, 3), db.MEDIA_EXTRACTED)


async def test_an_expired_budget_reads_nothing_and_still_resolves_the_offline_states(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    _mixed(conn)
    client = _client()
    budget = SyncBudget()
    budget.cancel()
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), budget)
    assert client.calls == []
    assert report.unsupported >= 1
    assert report.extracted == 0


async def test_the_flood_sleep_threshold_shrinks_with_the_time_left(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """A bounded run never lets Telethon sleep through a wait longer than the run has."""
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    client = _pdf_client(1)
    client.flood_sleep_threshold = 120
    await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget(5.0))
    assert client.flood_sleep_threshold == 5
    client.flood_sleep_threshold = 120
    db.set_media_state(conn, [1], db.MEDIA_PENDING)
    await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert client.flood_sleep_threshold == 120, "an unlimited run leaves the configured threshold"


async def test_the_threshold_is_capped_before_the_warm_up_asks_anything(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The warm-up is a Telegram request like any other, and it went out first.

    With the cap applied only inside the per-chat loop, a client still carrying the configured
    120-second ``flood_sleep_threshold`` would sleep a sub-threshold flood wait on ``get_dialogs``
    out in full — a minute against a five-second extraction budget — before a chat was looked at.
    """
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    client = _pdf_client(1)
    client.flood_sleep_threshold = 120
    listed = client.get_dialogs
    seen: list[float] = []

    async def watched(*args: Any, **kwargs: Any) -> list[Any]:
        seen.append(client.flood_sleep_threshold)
        return await listed(*args, **kwargs)

    monkeypatch.setattr(client, "get_dialogs", watched)
    await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget(5.0))

    assert seen == [5], "the budget bounds the warm-up too, not only the extraction behind it"


async def test_a_flood_wait_keeps_what_the_run_earned_and_stops(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    db.upsert_chat(conn, _chat())
    db.upsert_chat(conn, _chat(OTHER_ID))
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 2), _pdf_row(OTHER_ID, 1)])
    # OTHER_ID sorts first (marked ids are negative), so it is read before the flood wait lands
    client = _pdf_client(1, chat_id=OTHER_ID)
    client.failures[CHAT_ID] = errors.FloodWaitError(request=None, capture=30)
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert report.extracted == 1
    assert report.remaining == 1
    assert report.warnings and "flood wait" in report.warnings[0]
    assert _states(conn) == {1: db.MEDIA_EXTRACTED, 2: db.MEDIA_PENDING}


async def test_an_rpc_error_costs_one_chat_its_turn_and_the_rest_runs(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    db.upsert_chat(conn, _chat())
    db.upsert_chat(conn, _chat(OTHER_ID))
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1), _pdf_row(OTHER_ID, 2)])
    payload = SAMPLE_PDF.read_bytes()
    client = _client(
        messages={
            CHAT_ID: [tl.document_message(CHAT_ID, 1, "note.pdf")],
            OTHER_ID: [tl.document_message(OTHER_ID, 2, "note.pdf")],
        },
        downloads={(CHAT_ID, 1): payload, (OTHER_ID, 2): payload},
        failures={CHAT_ID: errors.ChannelPrivateError(request=None)},
    )
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert report.extracted == 1
    assert report.warnings and str(CHAT_ID) in report.warnings[0]
    assert _states(conn) == {1: db.MEDIA_PENDING, 2: db.MEDIA_EXTRACTED}


async def test_a_session_revoked_mid_pass_stops_it_with_the_auth_hint(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """Every ``UnauthorizedError`` is an ``RPCError``, so the handler above read a revoked
    session as one chat that could not be reached and went on downloading with a dead key, chat
    after chat, ending in a wall of warnings and an exit code of zero.

    ``sync._sync_chats`` re-raises it ahead of its own ``RPCError`` handler for exactly this
    reason: only a raised one reaches ``tg.connected``'s ``wrap_auth_errors``, which turns it
    into an ``AuthRequired`` carrying the ``grepogram auth`` hint.
    """
    db.upsert_chat(conn, _chat())
    db.upsert_chat(conn, _chat(OTHER_ID))
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1), _pdf_row(OTHER_ID, 2)])
    client = _pdf_client(1)
    client.failures[OTHER_ID] = errors.AuthKeyUnregisteredError(request=None)

    with pytest.raises(tg.AuthRequired):
        async with tg.connected(client):
            await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())


async def test_an_unresolvable_peer_is_a_warning_not_a_traceback(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """Telethon raises a plain ``ValueError`` — not an ``RPCError`` — for a peer it cannot
    resolve, and `grepogram extract` would end as a traceback rather than a report.

    A chat the account has left is the shape of it: the warm-up reads the dialog list and this
    one is not in it, so nothing can turn its stored id into an ``InputPeer``.
    """
    gone = -1000000000777
    db.upsert_chat(conn, _chat(gone))
    db.upsert_messages(conn, [_pdf_row(gone, 1)])
    client = _client()
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert report.warnings and "Could not find the input entity" in report.warnings[0]
    assert _states(conn) == {1: db.MEDIA_PENDING}


async def test_the_pass_resolves_its_chats_before_it_re_fetches_by_id(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """The whole feature turns on this and nothing else pins it.

    ``tg.make_client`` copies the data centre and the auth key out of the session file, so the
    client `grepogram extract` runs on knows no peer at all — and the pass names a chat by its
    stored id alone. Without the dialog list read first, every chat here raises
    ``ValueError: Could not find the input entity``, ``media read`` stays 0 and the queue never
    drains: the release's headline feature, inert on every real account.
    """
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    client = _pdf_client(1)
    assert client.resolved == set(), "a client built from the session file knows nothing"

    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())

    assert [name for name, _ in client.calls][0] == "get_dialogs", "the dialog list comes first"
    assert (report.extracted, report.warnings) == (1, [])
    assert _states(conn) == {1: db.MEDIA_EXTRACTED}


async def test_a_link_only_discussion_group_is_resolved_through_its_channel(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """The one chat the dialog list cannot warm.

    A discussion group is indexed through the channel's link and the account need not have
    joined it, so it is in ``chats`` with a ``discussion_of`` and in no dialog. Its comments
    carry the photos an OCR is for, and ``GetFullChannelRequest`` on the channel — which *is* a
    dialog — answers with the group among ``full.chats``, which caches it.
    """
    db.upsert_chat(conn, ChatRow(id=GROUP_ID, type="supergroup", title="News chat"))
    db.upsert_messages(conn, [_pdf_row(GROUP_ID, 1)])
    client = _pdf_client(1, chat_id=GROUP_ID)
    assert GROUP_ID not in {int(dialog.id) for dialog in await client.get_dialogs()}
    client.forget_entities()

    unlinked = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert (unlinked.extracted, unlinked.warnings[0].startswith(f"chat {GROUP_ID}")) == (0, True)

    db.upsert_chat(conn, ChatRow(id=GROUP_ID, type="supergroup", discussion_of=CHANNEL_ID))
    client.forget_entities()
    linked = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert (linked.extracted, linked.warnings) == (1, [])
    assert _states(conn) == {1: db.MEDIA_EXTRACTED}


async def test_an_imported_chat_is_never_re_fetched(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """An import has no Telegram history behind it, so its media can never be downloaded.

    ``sources.prunable`` and the deletion sweep both skip such a chat; without the same rule here
    every run asked Telegram about a peer the account cannot resolve.
    """
    db.upsert_chat(conn, _chat())
    db.upsert_chat(
        conn, ChatRow(id=OTHER_ID, type="supergroup", title="Imported", source_id="import:imported")
    )
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1), _pdf_row(OTHER_ID, 2)])
    client = _pdf_client(1)
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert report.extracted == 1
    assert _fetches(client) == [{"chat_id": CHAT_ID, "limit": None, "ids": [1]}]
    assert _states(conn) == {1: db.MEDIA_EXTRACTED, 2: db.MEDIA_PENDING}
    assert (report.remaining, report.unreachable) == (0, 1), (
        "the queue this pass can drain is drained; the import's row is not work to offer"
    )


async def test_an_unavailable_chat_is_never_re_fetched(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """Telegram refuses it, so a request per batch would buy nothing.

    Its rows stay at ``MEDIA_PENDING`` for good, which is why they are not ``remaining``:
    ``remaining`` is the pass's only completion signal — `cli._print_media_report` prints "run
    extract again" for it and a script may loop until it reaches zero — so counting work no run
    can ever do would make that signal permanently wrong."""
    db.upsert_chat(conn, dataclasses.replace(_chat(), unavailable=True))
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    report = await media.run(conn, {DEFAULT_ACCOUNT: _pdf_client(1)}, _cfg(), SyncBudget())
    assert (report.extracted, report.remaining, report.unreachable) == (0, 0, 1)
    assert _states(conn) == {1: db.MEDIA_PENDING}


async def test_a_chat_that_fails_is_not_retried_in_the_same_run(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """The loop must never spin on a batch it cannot resolve."""
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, i) for i in (1, 2)])
    client = _client(failures={CHAT_ID: errors.ChannelPrivateError(request=None)})
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert report.remaining == 2
    assert len([name for name, _ in client.calls if name == "get_messages"]) == 1


# --- reading the size off the re-fetched media ---------------------------------------------


def test_media_size_reads_a_document() -> None:
    message = tl.document_message(CHAT_ID, 1, "note.pdf")
    assert media.media_size(message.media) == 1024


def test_media_size_reads_the_largest_photo_size() -> None:
    photo = tl.photo(1)
    photo.sizes = [
        types.PhotoSizeEmpty("a"),
        types.PhotoSize("m", 320, 240, 1000),
        types.PhotoStrippedSize("i", b"abc"),
        types.PhotoSizeProgressive("y", 800, 600, [500, 9000]),
    ]
    assert media.media_size(types.MessageMediaPhoto(photo=photo)) == 9000


def test_media_size_is_none_when_telegram_reports_none() -> None:
    photo = tl.photo(1)
    photo.sizes = []
    assert media.media_size(types.MessageMediaPhoto(photo=photo)) is None
    assert media.media_size(None) is None
    assert media.media_size(types.MessageMediaPoll(poll=None, results=None)) is None
    document = tl.document(mime_type="application/pdf")
    document.size = 0
    assert media.media_size(types.MessageMediaDocument(document=document)) is None


# --- the seams the pass is built on --------------------------------------------------------


def test_the_scratch_directory_is_removed_with_whatever_is_left_in_it() -> None:
    with media._scratch() as directory:
        assert directory.is_dir()
        (directory / "leftover").write_bytes(b"x")
    assert not directory.exists()


def test_removing_a_file_that_is_not_there_is_not_an_error(tmp_path: Path) -> None:
    media._remove(tmp_path / "never written")
    media._remove(None)
    media._remove(tmp_path)  # a directory: logged, never raised


def test_read_hands_the_path_to_the_extractor(tmp_path: Path) -> None:
    def extractor(path: Path) -> str:
        return f"read {path.name}"

    assert media._read(extractor, tmp_path / "a.pdf") == "read a.pdf"


async def test_an_extract_error_out_of_the_registry_becomes_a_failed_row(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_: Path) -> str:
        raise ExtractError("no")

    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1)])
    monkeypatch.setattr(extract, "registry", lambda cfg: ({"document": boom}, None))
    report = await media.run(conn, {DEFAULT_ACCOUNT: _pdf_client(1)}, _cfg(), SyncBudget())
    assert report.failed == 1


def test_the_temp_name_keeps_only_a_clean_extension() -> None:
    """The stored filename is attacker-shaped text that has no business becoming a path, and the
    only thing about it that matters downstream is the extension the dispatcher reads."""
    assert media._temp_name(_pdf_row(CHAT_ID, 1, "note.pdf")).endswith(".pdf")
    assert media._temp_name(_pdf_row(CHAT_ID, 1, "/etc/passwd")) == f"{CHAT_ID}_1"
    assert media._temp_name(_pdf_row(CHAT_ID, 1, "../../evil.pdf")) == f"{CHAT_ID}_1.pdf"
    assert media._temp_name(_pdf_row(CHAT_ID, 1, "x.p df")) == f"{CHAT_ID}_1.pdf"
    assert media._temp_name(_pdf_row(CHAT_ID, 1, "x.p/../d")) == f"{CHAT_ID}_1"
    assert media._temp_name(_message(CHAT_ID, 1, media_kind="photo")) == f"{CHAT_ID}_1"
    long_suffix = media._temp_name(_pdf_row(CHAT_ID, 1, "x." + "y" * 300))
    assert len(long_suffix) == len(f"{CHAT_ID}_1") + media._SUFFIX_MAX


# --- the re-cut that makes the text searchable ---------------------------------------------


def _units(conn: sqlite3.Connection, chat_id: int = CHAT_ID) -> dict[tuple[int, ...], str]:
    """Every unit of a chat as ``msg_ids`` to text."""
    return {tuple(unit.msg_ids): unit.text for unit in db.get_units(conn, chat_id)}


def _fts(conn: sqlite3.Connection, chat_id: int = CHAT_ID) -> list[str]:
    rows = conn.execute("SELECT raw FROM unit_fts WHERE chat_id = ? ORDER BY rowid", (chat_id,))
    return [str(row["raw"]) for row in rows]


def _synced(conn: sqlite3.Connection, rows: list[MessageRow], cfg: Config) -> ChatRow:
    """A chat with its messages stored and its units cut, exactly as a first sync leaves it."""
    chat = db.upsert_chat(conn, _chat())
    sync.on_chat_synced(conn, chat, cfg, db.upsert_messages(conn, rows))
    return chat


def _text_row(msg_id: int) -> MessageRow:
    return _message(CHAT_ID, msg_id, text=f"message {msg_id}")


async def test_ocr_text_reaches_the_closed_window_the_photo_sits_in(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the whole feature comes down to: without the re-cut the text is written to a column
    nothing renders, because a sync never re-cuts a closed window and clears the flag anyway."""
    cfg = _cfg()
    windows = UnitsCfg(window_gap_min=30, window_max_msgs=3, window_max_chars=4000)
    cfg = Config(telegram=cfg.telegram, media=cfg.media, units=windows)
    photo = _message(CHAT_ID, 2, media_kind="photo")
    _synced(conn, [_text_row(1), photo, *(_text_row(i) for i in (3, 4, 5))], cfg)
    assert "[photo]" in _units(conn)[(1, 2, 3)]

    monkeypatch.setattr(extract, "registry", lambda cfg: ({"photo": _stub("ОТКРЫТО с 9:00")}, None))
    client = _client(
        messages={CHAT_ID: [tl.photo_message(CHAT_ID, 2)]},
        downloads={(CHAT_ID, 2): b"jpeg bytes"},
    )
    assert (await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())).extracted == 1
    assert "[photo] ОТКРЫТО с 9:00" in _units(conn)[(1, 2, 3)]
    assert any("ОТКРЫТО с 9:00" in raw for raw in _fts(conn)), "and it is searchable"
    assert not index.unit_index_gaps(conn, CHAT_ID)


async def test_one_batch_recuts_the_chat_once_not_once_per_message(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fifty photos in one chat would otherwise re-cut and re-embed its tail fifty times."""
    ids = list(range(1, media.BATCH + 1))
    cfg = _cfg()
    _synced(conn, [_message(CHAT_ID, i, media_kind="photo") for i in ids], cfg)
    calls: list[int] = []
    real = units.invalidate_units_for

    def counted(c: sqlite3.Connection, chat: ChatRow, config: Config, rows: Any) -> units.UnitDelta:
        calls.append(len(rows))
        return real(c, chat, config, rows)

    monkeypatch.setattr(units, "invalidate_units_for", counted)
    monkeypatch.setattr(extract, "registry", lambda cfg: ({"photo": _stub("read")}, None))
    client = _client(
        messages={CHAT_ID: [tl.photo_message(CHAT_ID, i) for i in ids]},
        downloads={(CHAT_ID, i): b"jpeg bytes" for i in ids},
    )
    assert (await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())).extracted == len(
        ids
    )
    assert calls == [len(ids)]
    assert all("[photo] read" in text for text in _units(conn).values())


async def test_a_batch_that_read_nothing_recuts_nothing(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _cfg()
    _synced(conn, [_message(CHAT_ID, 1, media_kind="photo")], cfg)
    before = _units(conn)
    calls: list[int] = []

    def never(*_: Any) -> units.UnitDelta:
        calls.append(1)
        return units.UnitDelta()

    monkeypatch.setattr(units, "invalidate_units_for", never)
    monkeypatch.setattr(extract, "registry", lambda cfg: ({"photo": _stub("never reached")}, None))
    client = _client(messages={CHAT_ID: [tl.photo_message(CHAT_ID, 1)]})
    assert (await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())).failed == 1
    assert calls == []
    assert _units(conn) == before


async def test_a_chat_whose_row_is_gone_extracts_without_recutting(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The text is still stored; there is no chat left to cut units for.

    The foreign key takes a chat's messages with it, so this is the guard rather than a path a
    sync can walk — and it is the difference between a stopped pass and a ``None`` attribute
    error inside the worker thread if the two ever come apart.
    """
    cfg = _cfg()
    _synced(conn, [_message(CHAT_ID, 1, media_kind="photo")], cfg)
    monkeypatch.setattr(db, "get_chat", lambda *_: None)
    monkeypatch.setattr(extract, "registry", lambda cfg: ({"photo": _stub("read anyway")}, None))
    client = _client(
        messages={CHAT_ID: [tl.photo_message(CHAT_ID, 1)]},
        downloads={(CHAT_ID, 1): b"jpeg bytes"},
    )
    assert (await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())).extracted == 1
    assert _text(conn, 1) == "read anyway"
    assert "[photo] read anyway" not in " ".join(_units(conn).values())


def _msg_fts(conn: sqlite3.Connection, chat_id: int = CHAT_ID) -> dict[int, str]:
    """``msg_id`` to the text ``msg_fts`` holds for it — a message with no row is absent."""
    rows = conn.execute(
        "SELECT m.msg_id AS msg_id, f.raw AS raw FROM msg_fts f "
        "JOIN messages m ON m.id = f.rowid WHERE m.chat_id = ? ORDER BY m.msg_id",
        (chat_id,),
    )
    return {int(row["msg_id"]): str(row["raw"]) for row in rows}


async def test_the_extracted_text_reaches_msg_fts_and_anchors_the_hit(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``msg_fts`` is what picks the message a hit links to, so the OCR'd photo must be in it.

    Indexing the caption alone left a caption-less photo out of ``msg_fts`` altogether: its unit
    matched, ``best_anchor`` found no message row and fell through to the unit's first message,
    and the hit's deep link pointed at the wrong line.
    """
    cfg = _cfg()
    windows = UnitsCfg(window_gap_min=30, window_max_msgs=6, window_max_chars=4000)
    cfg = Config(telegram=cfg.telegram, media=cfg.media, units=windows)
    rows = [*(_text_row(i) for i in (1, 2, 3)), _message(CHAT_ID, 4, media_kind="photo")]
    _synced(conn, rows, cfg)
    assert 4 not in _msg_fts(conn), "a caption-less photo has nothing to index yet"

    monkeypatch.setattr(extract, "registry", lambda cfg: ({"photo": _stub("ОТКРЫТО с 9:00")}, None))
    client = _client(
        messages={CHAT_ID: [tl.photo_message(CHAT_ID, 4)]},
        downloads={(CHAT_ID, 4): b"jpeg bytes"},
    )
    assert (await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())).extracted == 1
    assert _msg_fts(conn)[4] == "ОТКРЫТО с 9:00"
    hits = search.lexical_messages(conn, "ОТКРЫТО", Filters(), 10)
    assert [hit.anchor_msg_id for hit in hits] == [4]
    unit = db.get_units(conn, CHAT_ID)[0]
    assert unit.id is not None
    assert search.best_anchor(conn, unit, "ОТКРЫТО") == 4


async def test_a_sync_after_an_extraction_keeps_the_text_and_finds_nothing_to_rebuild(
    conn: sqlite3.Connection, scratch: Path, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``extract`` → ``sync``, the crossing ``media._recut`` exists for.

    The pass re-cuts a closed window and clears the flag it raised, both inside its own
    transaction. What that has to survive is the next sync: its per-chat and deferred
    ``index_pending`` loops are unbudgeted, so a flag left standing would be a whole-index
    rebuild for whichever run came next — a 20-second auto-sync inside a ``search`` included —
    and a rebuild that dropped the text would undo the extraction outright.
    """
    windows = UnitsCfg(window_gap_min=30, window_max_msgs=3, window_max_chars=4000)
    cfg = Config(
        telegram=TelegramCfg(api_id=1, api_hash="h"),
        media=MediaCfg(),
        units=windows,
        sources=[Source(chat="@xchat")],
    )
    entity = make_channel(100, "chat", username="xchat", megagroup=True)
    history = [
        tl.message(CHAT_ID, 1, "утро", sender=1),
        tl.photo_message(CHAT_ID, 2, sender=1),
        tl.message(CHAT_ID, 3, "спасибо", sender=1),
        tl.message(CHAT_ID, 4, "ещё вопрос", sender=1, date=tl.at(200)),
    ]
    client = _client(
        dialogs=[make_dialog(entity)],
        folders=[],
        messages={CHAT_ID: history},
        downloads={(CHAT_ID, 2): b"jpeg bytes"},
    )
    async with tg.connected(client):
        await sync.sync_all({DEFAULT_ACCOUNT: client}, conn, cfg, paths, SyncBudget())
    assert "[photo]" in _units(conn)[(1, 2, 3)]

    monkeypatch.setattr(extract, "registry", lambda cfg: ({"photo": _stub("ОТКРЫТО с 9:00")}, None))
    assert (await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())).extracted == 1
    assert db.chats_with_unindexed(conn) == [], "no backlog is handed to the next sync"

    async with tg.connected(client):
        await sync.sync_all({DEFAULT_ACCOUNT: client}, conn, cfg, paths, SyncBudget())
    assert "[photo] ОТКРЫТО с 9:00" in _units(conn)[(1, 2, 3)]
    assert _msg_fts(conn)[2] == "ОТКРЫТО с 9:00"
    assert _text(conn, 2) == "ОТКРЫТО с 9:00"
    assert db.chats_with_unindexed(conn) == []
    assert not index.unit_index_gaps(conn, CHAT_ID)


async def test_a_reordered_answer_still_matches_each_row_by_its_id(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Telegram is asked for a page of ids and each row is matched back by id, never by position.

    ``messages.getMessages`` is documented as one slot per id, but a short or reordered answer
    would otherwise shift one row's outcome onto its neighbour — and the outcome is a state and a
    text written to that row.
    """
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1), _pdf_row(CHAT_ID, 2)])
    client = _client(
        messages={CHAT_ID: [tl.document_message(CHAT_ID, i, "note.pdf") for i in (1, 2)]},
        downloads={(CHAT_ID, 1): SAMPLE_PDF.read_bytes(), (CHAT_ID, 2): b"not a pdf at all"},
    )
    answer = client.get_messages

    async def reversed_answer(*args: Any, **kwargs: Any) -> Any:
        return list(reversed(await answer(*args, **kwargs)))

    monkeypatch.setattr(client, "get_messages", reversed_answer)
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert (report.extracted, report.failed) == (1, 1)
    assert _states(conn) == {1: db.MEDIA_EXTRACTED, 2: db.MEDIA_FAILED}


async def test_a_truncated_answer_leaves_the_rows_it_left_out_for_a_retry(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row with no message in the answer is retryable, not another row's outcome."""
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_pdf_row(CHAT_ID, 1), _pdf_row(CHAT_ID, 2)])
    client = _pdf_client(1, 2)
    answer = client.get_messages

    async def last_only(*args: Any, **kwargs: Any) -> Any:
        return (await answer(*args, **kwargs))[-1:]

    monkeypatch.setattr(client, "get_messages", last_only)
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _cfg(), SyncBudget())
    assert (report.extracted, report.failed) == (1, 1)
    assert _states(conn) == {1: db.MEDIA_FAILED, 2: db.MEDIA_EXTRACTED}
    assert [args["msg_id"] for name, args in client.calls if name == "download_media"] == [2]


# --- the two places a re-cut has to reach -----------------------------------------------------

CHANNEL_ID = -1000000000900
GROUP_ID = -1000000000901
_CHANNEL_SOURCE = Source(chat="@news", comments=True)


def _comments_cfg() -> Config:
    return Config(
        telegram=TelegramCfg(api_id=1, api_hash="h"),
        media=MediaCfg(),
        sources=[_CHANNEL_SOURCE],
    )


def _channel_with_comments(conn: sqlite3.Connection, cfg: Config) -> tuple[ChatRow, ChatRow]:
    """A channel whose linked group holds one text comment and one photo comment on post 10."""
    channel = db.upsert_chat(
        conn,
        ChatRow(
            id=CHANNEL_ID, type="channel", title="News", username="news", source_id="chat:@news"
        ),
    )
    group = db.upsert_chat(
        conn,
        ChatRow(id=GROUP_ID, type="supergroup", title="News chat", discussion_of=CHANNEL_ID),
    )
    comments = [
        _message(GROUP_ID, 1, text="first", comment_of_chat_id=CHANNEL_ID, comment_of_msg_id=10),
        _message(
            GROUP_ID, 2, media_kind="photo", comment_of_chat_id=CHANNEL_ID, comment_of_msg_id=10
        ),
    ]
    sync.on_chat_synced(conn, group, cfg, db.upsert_messages(conn, comments))
    post = _message(CHANNEL_ID, 10, text="the post")
    sync.on_chat_synced(conn, channel, cfg, db.upsert_messages(conn, [post]))
    return channel, group


def _post_thread(conn: sqlite3.Connection) -> str:
    return next(unit.text for unit in db.get_units(conn, CHANNEL_ID) if unit.kind == "thread")


async def test_ocr_on_a_comment_reaches_the_channels_post_thread(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The route the deletion path already knew and this one did not.

    A post thread quotes its comments' rendered lines while listing only the post in ``msg_ids``,
    so no ``json_each`` over ``units.msg_ids`` reaches a comment id: without following
    ``comment_of_*`` the group's window carries the text and the channel's thread keeps the bare
    ``[photo]`` for good, with no flag left that would repair it.
    """
    cfg = _comments_cfg()
    _channel_with_comments(conn, cfg)
    assert "[photo]" in _post_thread(conn)

    monkeypatch.setattr(extract, "registry", lambda cfg: ({"photo": _stub("ОТКРЫТО с 9:00")}, None))
    client = _client(
        messages={GROUP_ID: [tl.photo_message(GROUP_ID, 2)]},
        downloads={(GROUP_ID, 2): b"jpeg bytes"},
    )
    assert (await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())).extracted == 1
    assert "[photo] ОТКРЫТО с 9:00" in _units(conn, GROUP_ID)[(1, 2)], "the group's own window"
    assert "[photo] ОТКРЫТО с 9:00" in _post_thread(conn), "and the channel's post thread"
    assert not index.unit_index_gaps(conn, CHANNEL_ID)
    assert _indexed(conn) == {1: 1, 2: 1, 10: 1}


async def test_a_photo_that_is_not_a_comment_costs_the_channel_nothing(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row with no ``comment_of_*`` names no post, so the follow-through does nothing."""
    cfg = _comments_cfg()
    _channel_with_comments(conn, cfg)
    plain = _message(GROUP_ID, 3, media_kind="photo")
    group = db.get_chat(conn, GROUP_ID)
    assert group is not None
    sync.on_chat_synced(conn, group, cfg, db.upsert_messages(conn, [plain]))
    before = _post_thread(conn)

    monkeypatch.setattr(extract, "registry", lambda cfg: ({"photo": _stub("unrelated")}, None))
    client = _client(
        messages={GROUP_ID: [tl.photo_message(GROUP_ID, 3)]},
        downloads={(GROUP_ID, 3): b"jpeg bytes"},
    )
    assert (await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())).extracted == 1
    assert _post_thread(conn) == before


async def test_a_chat_with_no_units_keeps_the_flag_for_index_stranded(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first sync that stored the rows and died before cutting their units leaves a chat with
    no window at all. ``invalidate_units_for`` reaches nothing there — ``_invalidation_start``
    answers ``None`` for a topic that holds no window — so clearing ``indexed`` would hide the
    rows from ``index_stranded``, the one pass that rebuilds them, and they would sit in no unit
    for good."""
    cfg = _cfg()
    db.upsert_chat(conn, _chat())
    db.upsert_messages(conn, [_message(CHAT_ID, 1, media_kind="photo")])
    assert db.get_units(conn, CHAT_ID) == []

    monkeypatch.setattr(extract, "registry", lambda cfg: ({"photo": _stub("ОТКРЫТО")}, None))
    client = _client(
        messages={CHAT_ID: [tl.photo_message(CHAT_ID, 1)]},
        downloads={(CHAT_ID, 1): b"jpeg bytes"},
    )
    assert (await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())).extracted == 1
    assert _text(conn, 1) == "ОТКРЫТО"
    assert _indexed(conn) == {1: 0}, "the repair keeps its only handle on the row"

    await sync.index_stranded(conn, cfg)
    assert "[photo] ОТКРЫТО" in _units(conn)[(1,)]
    assert _indexed(conn) == {1: 1}


async def test_a_row_a_window_holds_is_unflagged_even_when_nothing_changed(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An extractor that read nothing leaves every unit identical, so the delta is empty — and
    the flag still clears, because the rows *were* covered. Keeping it raised for an empty delta
    would hand the next sync's unbudgeted rebuild loops every photo an OCR found no text on."""
    cfg = _cfg()
    _synced(conn, [_message(CHAT_ID, 1, media_kind="photo")], cfg)
    before = _units(conn)

    monkeypatch.setattr(extract, "registry", lambda cfg: ({"photo": _stub("")}, None))
    client = _client(
        messages={CHAT_ID: [tl.photo_message(CHAT_ID, 1)]},
        downloads={(CHAT_ID, 1): b"jpeg bytes"},
    )
    assert (await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())).extracted == 1
    assert _units(conn) == before
    assert _indexed(conn) == {1: 1}


# --- several accounts ------------------------------------------------------------------------


WORK = "work"
ALICE = make_user(1, "Alice", username="alice")
CLUB = make_channel(300, "Private club", megagroup=True)
CLUB_ID = -1000000000300


def _pdf_message(chat_id: int, msg_id: int) -> types.Message:
    return tl.document_message(chat_id, msg_id, "note.pdf")


def _account_dms(conn: sqlite3.Connection) -> tuple[ChatRow, ChatRow]:
    """Both accounts' private chats with Alice, each holding one pending PDF under its own ids.

    The default account's chat keeps Alice's id; the work account's is filed under a synthetic
    one. Each carries the access hash its own account addresses Alice by, as a resolve records.
    """
    home = db.upsert_chat(conn, ChatRow(id=1, type="user", title="Alice", source_id="chat:@alice"))
    work = db.upsert_chat(
        conn,
        ChatRow(id=1, type="user", title="Alice", source_id="work/chat:@alice", scope=WORK),
        WORK,
    )
    for chat, msg_id in ((home, 1), (work, 7)):
        db.set_chat_access(
            conn, chat.id, chat.scope, access_hash=FakeWorld.access_hash(chat.scope, 1)
        )
        sync.on_chat_synced(
            conn, chat, _cfg(), db.upsert_messages(conn, [_pdf_row(chat.id, msg_id)])
        )
    return home, work


def _world() -> FakeWorld:
    return FakeWorld(entities=[ALICE, CLUB])


def _account_client(
    world: FakeWorld, account: str, msg_id: int, *, members: list[Any] | None = None, **kw: Any
) -> FakeClient:
    """``account``'s client with its own chat with Alice holding the PDF ``msg_id``, cache empty."""
    kw.setdefault("messages", {1: [_pdf_message(1, msg_id)]})
    kw.setdefault("downloads", {(1, msg_id): SAMPLE_PDF.read_bytes()})
    return world.client(account, members=members or [], **kw)


def _requests(client: FakeClient, name: str) -> list[dict[str, Any]]:
    return [args for called, args in client.calls if called == name]


async def test_a_second_accounts_dm_is_extracted_through_that_account(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """Each account's chat with Alice is re-fetched through its own client, by its own message
    ids — and addressed by the access hash the index stored for that account, with no dialog
    walk: the clients start as fresh as ``grepogram extract`` builds them."""
    home_chat, work_chat = _account_dms(conn)
    world = _world()
    home = _account_client(world, DEFAULT_ACCOUNT, 1)
    work = _account_client(world, WORK, 7)

    report = await media.run(conn, {DEFAULT_ACCOUNT: home, WORK: work}, _cfg(), SyncBudget())

    assert (report.extracted, report.warnings, report.chats_unreachable) == (2, [], [])
    assert [(f["chat_id"], f["ids"]) for f in _fetches(home)] == [(1, [1])]
    assert [(f["chat_id"], f["ids"]) for f in _fetches(work)] == [(1, [7])]
    assert _requests(home, "get_dialogs") == [] and _requests(work, "get_dialogs") == []
    assert _text(conn, 1) and _text(conn, 7)
    stored = db.get_messages(conn, work_chat.id)
    assert [row.msg_id for row in stored] == [7] and home_chat.id != work_chat.id


async def test_a_chat_no_connected_account_reaches_is_counted_not_fetched(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """Only the default account is signed in: the work account's chat with Alice is never asked
    about through it — that would read the default account's conversation into the work row —
    and its media is reported as unreachable rather than as work a rerun could do."""
    _, work_chat = _account_dms(conn)
    home = _account_client(_world(), DEFAULT_ACCOUNT, 1)

    report = await media.run(conn, {DEFAULT_ACCOUNT: home}, _cfg(), SyncBudget())

    assert (report.extracted, report.remaining, report.unreachable) == (1, 0, 1)
    assert report.chats_unreachable == [work_chat.id] and report.warnings == []
    assert [f["ids"] for f in _fetches(home)] == [[1]]
    assert _states(conn) == {1: db.MEDIA_EXTRACTED, 7: db.MEDIA_PENDING}


async def test_a_disabled_pass_counts_unreachable_chats_too(conn: sqlite3.Connection) -> None:
    _, work_chat = _account_dms(conn)
    home = _account_client(_world(), DEFAULT_ACCOUNT, 1)
    report = await media.run(conn, {DEFAULT_ACCOUNT: home}, _cfg(enabled=False), SyncBudget())
    assert (report.remaining, report.unreachable, report.chats_unreachable) == (
        1,
        1,
        [work_chat.id],
    )
    assert home.calls == []


def _club(conn: sqlite3.Connection) -> ChatRow:
    """A private supergroup the default account's source covers and both accounts reach."""
    chat = db.upsert_chat(
        conn,
        ChatRow(id=CLUB_ID, type="supergroup", title="Private club", source_id=f"chat:{CLUB_ID}"),
    )
    for account in (DEFAULT_ACCOUNT, WORK):
        db.set_chat_access(
            conn, CLUB_ID, account, access_hash=FakeWorld.access_hash(account, CLUB_ID)
        )
    sync.on_chat_synced(conn, chat, _cfg(), db.upsert_messages(conn, [_pdf_row(CLUB_ID, 5)]))
    return chat


async def test_a_shared_chat_its_primary_account_is_refused_falls_back(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """The default account left the club; the work account is still in it. The club is one
    shared row, so its media is read through the work account instead of being skipped."""
    _club(conn)
    world = FakeWorld(entities=[ALICE, CLUB], messages={CLUB_ID: [_pdf_message(CLUB_ID, 5)]})
    downloads = {(CLUB_ID, 5): SAMPLE_PDF.read_bytes()}
    home = world.client(DEFAULT_ACCOUNT, members=[], downloads=downloads)
    work = world.client(WORK, members=[CLUB], downloads=downloads)

    report = await media.run(conn, {DEFAULT_ACCOUNT: home, WORK: work}, _cfg(), SyncBudget())

    assert (report.extracted, report.warnings) == (1, [])
    assert [f["chat_id"] for f in _fetches(home)] == [CLUB_ID], "the primary account first"
    assert [f["chat_id"] for f in _fetches(work)] == [CLUB_ID]
    assert _requests(work, "get_dialogs") == [], "warmed from the stored access hash"
    assert _states(conn) == {5: db.MEDIA_EXTRACTED}


async def test_a_shared_chat_every_account_is_refused_is_reported_once(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    _club(conn)
    world = FakeWorld(entities=[ALICE, CLUB], messages={CLUB_ID: [_pdf_message(CLUB_ID, 5)]})
    home = world.client(DEFAULT_ACCOUNT, members=[])
    work = world.client(WORK, members=[])

    report = await media.run(conn, {DEFAULT_ACCOUNT: home, WORK: work}, _cfg(), SyncBudget())

    assert report.extracted == 0 and report.remaining == 1
    assert len(report.warnings) == 1
    assert report.warnings[0].startswith(f"account {WORK}: chat {CLUB_ID} (Private club)")
    assert _states(conn) == {5: db.MEDIA_PENDING}


async def test_a_flood_wait_stops_one_account_while_the_other_reads_on(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    _account_dms(conn)
    world = _world()
    flood = errors.FloodWaitError(request=None, capture=600)
    home = _account_client(world, DEFAULT_ACCOUNT, 1, failures={1: flood})
    work = _account_client(world, WORK, 7)

    report = await media.run(conn, {DEFAULT_ACCOUNT: home, WORK: work}, _cfg(), SyncBudget())

    assert report.extracted == 1 and report.remaining == 1
    assert report.warnings == [
        f"account {DEFAULT_ACCOUNT}: flood wait: Telegram asks to wait 600s before more media "
        "requests; run `grepogram extract` again later"
    ]
    assert _states(conn) == {1: db.MEDIA_PENDING, 7: db.MEDIA_EXTRACTED}


async def test_a_flood_wait_on_a_shared_chat_moves_it_to_the_next_account(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """A flood wait is about the account, not the chat: the club the default account is
    flood-limited on is read through the work account, which reaches it too."""
    _club(conn)
    world = FakeWorld(entities=[ALICE, CLUB], messages={CLUB_ID: [_pdf_message(CLUB_ID, 5)]})
    downloads = {(CLUB_ID, 5): SAMPLE_PDF.read_bytes()}
    flood = errors.FloodWaitError(request=None, capture=600)
    home = world.client(
        DEFAULT_ACCOUNT, members=[CLUB], downloads=downloads, failures={CLUB_ID: flood}
    )
    work = world.client(WORK, members=[CLUB], downloads=downloads)

    report = await media.run(conn, {DEFAULT_ACCOUNT: home, WORK: work}, _cfg(), SyncBudget())

    assert report.extracted == 1 and _states(conn) == {5: db.MEDIA_EXTRACTED}
    assert report.warnings == [
        f"account {DEFAULT_ACCOUNT}: flood wait: Telegram asks to wait 600s before more media "
        "requests; run `grepogram extract` again later"
    ]


async def test_a_flood_wait_on_the_fallback_account_leaves_the_chat_queued(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    """The default account is refused the club and the work account, asked in its place, is
    flood-limited: nothing is read, the media stays queued, and each account's warning is its
    own."""
    _club(conn)
    world = FakeWorld(entities=[ALICE, CLUB], messages={CLUB_ID: [_pdf_message(CLUB_ID, 5)]})
    flood = errors.FloodWaitError(request=None, capture=600)
    home = world.client(DEFAULT_ACCOUNT, members=[])
    work = world.client(WORK, members=[CLUB], failures={CLUB_ID: flood})

    report = await media.run(conn, {DEFAULT_ACCOUNT: home, WORK: work}, _cfg(), SyncBudget())

    assert report.extracted == 0 and report.remaining == 1
    assert report.warnings[0] == (
        f"account {WORK}: flood wait: Telegram asks to wait 600s before more media requests; "
        "run `grepogram extract` again later"
    )
    assert report.warnings[1].startswith(f"account {DEFAULT_ACCOUNT}: chat {CLUB_ID}")
    assert _states(conn) == {5: db.MEDIA_PENDING}


async def test_a_rejected_session_names_its_account(
    conn: sqlite3.Connection, scratch: Path
) -> None:
    _account_dms(conn)
    world = _world()
    home = _account_client(world, DEFAULT_ACCOUNT, 1)
    dead = errors.AuthKeyUnregisteredError(request=None)
    work = _account_client(world, WORK, 7, failures={1: dead})

    with pytest.raises(tg.AuthRequired) as raised:
        await media.run(conn, {DEFAULT_ACCOUNT: home, WORK: work}, _cfg(), SyncBudget())

    assert raised.value.account == WORK


# --- remote OCR --------------------------------------------------------------------------


def _azure(monkeypatch: pytest.MonkeyPatch, *, confirmed: bool = True) -> Config:
    """The real registry with remote OCR configured, on a host without Vision."""
    monkeypatch.setattr(extract, "registry", REAL_REGISTRY)
    monkeypatch.setattr(extract, "_ocr_unavailable", lambda: "no Vision here")
    monkeypatch.setenv(AZURE_KEY_ENV, "test-ocr-key")
    cfg = _cfg(
        ocr_provider="azure",
        ocr_endpoint="https://ocr.cognitiveservices.azure.com/",
        ocr_api_key_env=AZURE_KEY_ENV,
    )
    if not confirmed:
        return cfg
    return with_consent(cfg, "ocr")


def _service(
    monkeypatch: pytest.MonkeyPatch, *answers: httpx.Response | Exception
) -> list[httpx.Request]:
    """Answers every OCR client in order, the last answer for ever; returns what was sent."""
    requests: list[httpx.Request] = []
    queue = list(answers)

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    _serve(monkeypatch, handle)
    return requests


def _serve(
    monkeypatch: pytest.MonkeyPatch, handle: Callable[[httpx.Request], httpx.Response]
) -> None:
    """Every OCR client is answered by ``handle``, with no waiting."""
    monkeypatch.setattr(
        remote,
        "client",
        lambda endpoint, env, auth, transport=None, **kwargs: REAL_CLIENT(
            endpoint, env, auth, httpx.MockTransport(handle), **kwargs
        ),
    )
    monkeypatch.setattr(time, "sleep", lambda _: None)


def _photos(conn: sqlite3.Connection, *chat_ids: int) -> FakeClient:
    """Two photos in each chat, and a client holding them."""
    for chat_id in chat_ids:
        db.upsert_chat(conn, _chat(chat_id))
        db.upsert_messages(conn, [_message(chat_id, i, media_kind="photo") for i in (1, 2)])
    return _client(
        messages={c: [tl.photo_message(c, i) for i in (1, 2)] for c in chat_ids},
        downloads={(c, i): b"jpeg bytes" for c in chat_ids for i in (1, 2)},
    )


def _downloads(client: FakeClient) -> int:
    return len([name for name, _ in client.calls if name == "download_media"])


@pytest.mark.parametrize(
    "answer",
    [httpx.Response(401), httpx.Response(429, headers={"Retry-After": "900"}), httpx.Response(404)],
)
async def test_an_endpoint_failure_stops_photos_before_a_second_download(
    conn: sqlite3.Connection,
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: httpx.Response,
) -> None:
    client = _photos(conn, CHAT_ID, OTHER_ID)
    cfg = _azure(monkeypatch)
    requests = _service(monkeypatch, answer)
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())
    assert _downloads(client) == 1
    assert len(requests) == 1
    assert (report.extracted, report.failed, report.remaining, report.disabled) == (0, 0, 0, 0)
    states = conn.execute("SELECT DISTINCT media_state FROM messages").fetchall()
    assert [row[0] for row in states] == [db.MEDIA_DISABLED]
    [warning] = report.warnings
    assert "no more photos are read" in warning
    assert list(scratch.iterdir()) == []


async def test_what_was_read_before_an_endpoint_failure_is_kept(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _photos(conn, CHAT_ID)
    cfg = _azure(monkeypatch)
    location = "https://ocr.cognitiveservices.azure.com/results/1"
    _service(
        monkeypatch,
        httpx.Response(202, headers={"Operation-Location": location}),
        httpx.Response(200, json={"status": "succeeded", "analyzeResult": {"content": "text"}}),
        httpx.Response(403),
    )
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())
    assert (report.extracted, report.remaining) == (1, 0)
    assert _states(conn) == {1: db.MEDIA_EXTRACTED, 2: db.MEDIA_DISABLED}


def _accepted() -> httpx.Response:
    location = "https://ocr.cognitiveservices.azure.com/results/1"
    return httpx.Response(202, headers={"Operation-Location": location})


def _read_as(text: str) -> httpx.Response:
    return httpx.Response(200, json={"status": "succeeded", "analyzeResult": {"content": text}})


def _with_document(conn: sqlite3.Connection, client: FakeClient) -> None:
    """A PDF after the two photos of :data:`CHAT_ID`, read locally."""
    db.upsert_messages(
        conn, [_message(CHAT_ID, 3, media_kind="document", media_filename="plan.pdf")]
    )
    client.messages[CHAT_ID].append(tl.document_message(CHAT_ID, 3, "plan.pdf"))
    client.downloads[(CHAT_ID, 3)] = SAMPLE_PDF.read_bytes()


async def test_documents_are_read_while_the_ocr_endpoint_is_down(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _photos(conn, CHAT_ID)
    _with_document(conn, client)
    cfg = _azure(monkeypatch)
    _service(monkeypatch, httpx.Response(401))
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())
    assert (report.extracted, _downloads(client)) == (1, 2)
    assert _states(conn) == {
        1: db.MEDIA_DISABLED,
        2: db.MEDIA_DISABLED,
        3: db.MEDIA_EXTRACTED,
    }


@pytest.mark.parametrize(
    "failing",
    [
        [httpx.Response(500)] * 3,
        [httpx.ReadTimeout("slow")] * 3,
        [httpx.RemoteProtocolError("dropped")] * 3,
        [httpx.Response(202)],
    ],
    ids=["5xx", "timeout", "broken off", "unusable answer"],
)
async def test_a_photo_the_endpoint_fails_on_is_marked_once_the_next_one_is_read(
    conn: sqlite3.Connection,
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing: list[httpx.Response | Exception],
) -> None:
    client = _photos(conn, CHAT_ID)
    cfg = _azure(monkeypatch)
    _service(monkeypatch, *failing, _accepted(), _read_as("text"))
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())
    assert (report.extracted, report.failed, report.remaining) == (1, 1, 0)
    assert _states(conn) == {1: db.MEDIA_FAILED, 2: db.MEDIA_EXTRACTED}
    [warning] = report.warnings
    assert "failed on a photo" in warning


async def test_two_photos_failing_in_a_row_stop_photos_and_the_queue_still_moves(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _photos(conn, CHAT_ID, OTHER_ID)
    _with_document(conn, client)
    cfg = _azure(monkeypatch)
    requests = _service(monkeypatch, httpx.Response(500))
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())
    assert len(requests) == 6  # three tries for each of the two photos
    assert (report.extracted, report.failed, report.remaining) == (1, 1, 0)
    states = [row[0] for row in conn.execute("SELECT media_state FROM messages ORDER BY id")]
    assert states.count(db.MEDIA_FAILED) == 1 and states.count(db.MEDIA_DISABLED) == 3

    # the next run starts past the photo marked failed
    _service(monkeypatch, _accepted(), _read_as("text"), _accepted(), _read_as("text"))
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _azure(monkeypatch), SyncBudget())
    assert report.requeued == 3 and report.extracted >= 1


async def test_a_lone_failing_photo_is_tried_again_by_the_next_run(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db.upsert_chat(conn, _chat(CHAT_ID))
    db.upsert_messages(conn, [_message(CHAT_ID, 1, media_kind="photo")])
    client = _client(
        messages={CHAT_ID: [tl.photo_message(CHAT_ID, 1)]},
        downloads={(CHAT_ID, 1): b"jpeg bytes"},
    )
    cfg = _azure(monkeypatch)
    _service(monkeypatch, httpx.Response(500))
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())
    assert (report.failed, _states(conn)) == (0, {1: db.MEDIA_DISABLED})
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())
    assert report.requeued == 1


async def test_photos_wait_when_ocr_is_off_while_azure_cannot_be_used(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _photos(conn, CHAT_ID)
    cfg = _azure(monkeypatch, confirmed=False)
    off = dataclasses.replace(cfg, media=dataclasses.replace(cfg.media, ocr=False))
    await media.run(conn, {DEFAULT_ACCOUNT: client}, off, SyncBudget())
    assert set(_states(conn).values()) == {db.MEDIA_DISABLED}


async def test_an_unreadable_photo_fails_alone(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _photos(conn, CHAT_ID)
    cfg = _azure(monkeypatch)
    _service(monkeypatch, httpx.Response(400))
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())
    assert (report.failed, _downloads(client), report.warnings) == (2, 2, [])


async def test_photos_wait_while_remote_ocr_is_not_confirmed(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parked as disabled: confirming is all they wait for, with no --retry-failed."""
    client = _photos(conn, CHAT_ID)
    requests = _service(monkeypatch, httpx.Response(400))
    cfg = _azure(monkeypatch, confirmed=False)
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())
    assert (client.calls, requests) == ([], [])
    assert (report.unsupported, report.disabled, report.remaining) == (0, 0, 0)
    assert set(_states(conn).values()) == {db.MEDIA_DISABLED}
    [warning] = report.warnings
    assert "models remote --ocr" in warning and "2 photos wait" in warning
    [again] = (await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())).warnings
    assert again == warning

    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _azure(monkeypatch), SyncBudget())
    assert (report.requeued, report.failed) == (2, 2)


async def test_a_confirmation_withdrawn_between_photos_stops_the_pass(
    conn: sqlite3.Connection,
    scratch: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _photos(conn, CHAT_ID)
    paths = Paths.under(tmp_path / "home")
    config.save(_azure(monkeypatch), paths)
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            return _read_as("text")
        config.update(
            paths,
            lambda c: dataclasses.replace(c, media=dataclasses.replace(c.media, ocr_consent="")),
        )
        return _accepted()

    _serve(monkeypatch, handle)

    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, config.load(paths), SyncBudget())

    # the photo already submitted is read; the next one is never sent
    assert [request.method for request in requests] == ["POST", "GET"]
    assert (report.extracted, report.remaining) == (1, 0)
    [warning] = report.warnings
    assert "confirmation was withdrawn" in warning and "models remote --ocr" in warning


@pytest.mark.parametrize(
    ("ocr", "pending", "warned"), [(True, True, True), (True, False, False), (False, True, False)]
)
async def test_vision_stands_in_for_azure_and_says_so_while_photos_wait(
    conn: sqlite3.Connection,
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
    ocr: bool,
    pending: bool,
    warned: bool,
) -> None:
    client = _photos(conn, CHAT_ID)
    if not pending:
        conn.execute("UPDATE messages SET media_state = ?", (db.MEDIA_EXTRACTED,))
    cfg = _azure(monkeypatch, confirmed=False)
    cfg = dataclasses.replace(cfg, media=dataclasses.replace(cfg.media, ocr=ocr))
    monkeypatch.setattr(extract, "_ocr_unavailable", lambda: None)
    monkeypatch.setattr(extract, "ocr_image", lambda path: "read by Vision")

    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())

    assert report.extracted == (2 if ocr and pending else 0)
    assert any("macOS Vision instead" in w for w in report.warnings) is warned


async def test_photos_held_while_azure_was_off_limits_stay_held_while_ocr_is_off(
    conn: sqlite3.Connection, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _photos(conn, CHAT_ID)
    cfg = _azure(monkeypatch, confirmed=False)
    await media.run(conn, {DEFAULT_ACCOUNT: client}, cfg, SyncBudget())
    assert set(_states(conn).values()) == {db.MEDIA_DISABLED}
    off = dataclasses.replace(cfg, media=dataclasses.replace(cfg.media, ocr=False))
    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, off, SyncBudget())
    assert (report.requeued, report.extracted) == (0, 0)
    assert set(_states(conn).values()) == {db.MEDIA_DISABLED}
    _service(monkeypatch, _accepted(), _read_as("text"), _accepted(), _read_as("text"))

    report = await media.run(conn, {DEFAULT_ACCOUNT: client}, _azure(monkeypatch), SyncBudget())

    assert (report.requeued, report.extracted) == (2, 2)
