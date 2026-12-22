import asyncio
import contextlib
import copy
import dataclasses
import datetime as dt
import logging
import sqlite3
import stat
import threading
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
import sqlite_vec
from telethon import errors
from telethon.tl import functions, types
from telethon.tl.types import messages as tl_messages
from typer.testing import CliRunner

from grepogram import accounts, cli, db, index, jobs, search, sources, sync, tg, units
from grepogram.config import ConfigError
from grepogram.embed import FakeEmbedder
from grepogram.models import (
    DEFAULT_ACCOUNT,
    AccountRow,
    ChatRow,
    Config,
    Filters,
    MessageRow,
    PruneReport,
    Source,
    SyncCfg,
    SyncReport,
    TelegramCfg,
    UnitsCfg,
)
from grepogram.paths import Paths
from grepogram.sync import SyncBudget, SyncInProgress, SyncLock
from tests.fakes import (
    DyingEndpoint,
    FakeClient,
    FakeWorld,
    make_channel,
    make_dialog,
    make_folder,
    make_group,
    make_user,
    openai_embedder,
)
from tests.fixtures import tl

runner = CliRunner()

ALICE = make_user(1, "Alice", "Liddell", username="alice")
BOB = make_user(2, "Bob")
ME = make_user(42, "Me", "Myself", username="me")
OLD_GROUP = make_group(10, "Old group", migrated_to=101)
ARG = make_channel(100, "Argentina chat", username="arg_chat", megagroup=True)
GEORGIA = make_channel(101, "Georgia chat", megagroup=True)
NEWS = make_channel(200, "News", username="news")
DISC = make_channel(201, "News chat", username="news_chat", megagroup=True)
DISC2 = make_channel(202, "Second news chat", username="news_chat2", megagroup=True)
OTHER = make_channel(203, "Other news", username="other_news")
FORUM_DISC = make_channel(204, "Forum news chat", username="forum_chat", megagroup=True, forum=True)

ALICE_ID = 1
OLD_ID = -10
ARG_ID = -1000000000100
GEORGIA_ID = -1000000000101
NEWS_ID = -1000000000200
DISC_ID = -1000000000201
DISC2_ID = -1000000000202
OTHER_ID = -1000000000203
FORUM_DISC_ID = -1000000000204

TELEGRAM = TelegramCfg(api_id=12345, api_hash="fakehash")
ARG_SOURCE = Source(folder="Argentina")
NEWS_SOURCE = Source(chat="@news", comments=True)
ALICE_SOURCE = Source(chat="@alice")


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    return Paths.under(tmp_path / "home")


def _client(**kwargs: object) -> FakeClient:
    """A client that has already listed its dialogs, which is every sync's starting point.

    ``sync_all`` resolves its sources through a ``DialogCatalog`` before it fetches anything, so
    by the time ``sync_chat`` addresses a chat by id the entity cache holds every dialog; the
    tests that call the inner passes directly state that here instead of routing through a
    resolve they are not about. The passes that do *not* get it for free — ``prune-deleted`` and
    the extraction pass, which walk stored rows on a client built after the sync — start from a
    cold cache in their own tests (:func:`_prune`, ``tests/test_media.py``).
    """
    dialogs = [
        make_dialog(ALICE),
        make_dialog(BOB),
        make_dialog(OLD_GROUP),
        make_dialog(ARG),
        make_dialog(GEORGIA),
        make_dialog(NEWS),
    ]
    kwargs.setdefault("folders", [make_folder(3, "Argentina", include=[ARG])])
    kwargs.setdefault("entities", [DISC])
    kwargs.setdefault("me", ME)
    client = FakeClient(dialogs=dialogs, **kwargs)  # type: ignore[arg-type]
    client.resolved.update(client.entities)
    return client


def _cfg(*entries: Source, edit_refetch: int = 200) -> Config:
    return Config(telegram=TELEGRAM, sync=SyncCfg(edit_refetch=edit_refetch), sources=list(entries))


def _full_channel(
    linked: int | None, *, chats: list[types.Channel] | None = None
) -> tl_messages.ChatFull:
    full = types.ChannelFull(
        id=200,
        about="",
        read_inbox_max_id=0,
        read_outbox_max_id=0,
        unread_count=0,
        chat_photo=types.PhotoEmpty(0),
        notify_settings=types.PeerNotifySettings(),
        bot_info=[],
        pts=0,
        linked_chat_id=linked,
    )
    if chats is None:
        chats = [NEWS, DISC] if linked else [NEWS]
    return tl_messages.ChatFull(full_chat=full, chats=chats, users=[])


def _comments(disc_id: int = DISC_ID) -> dict[tuple[int, int], list[types.Message]]:
    return {
        (NEWS_ID, 1): [
            tl.message(disc_id, 1, "comment one", sender=1, reply_to=tl.reply_header(7)),
            tl.message(disc_id, 2, "reply", sender=2, reply_to=tl.reply_header(1)),
        ],
        (NEWS_ID, 3): [tl.message(disc_id, 9, "late comment", sender=2)],
    }


def _posts(*counts: int | None) -> list[types.Message]:
    """Posts 1..n of the News channel; ``counts`` are the reply counts Telegram reports on them
    (``None`` for a post without a ``MessageReplies`` header). By default the three posts
    :func:`_comments` has threads for: two comments on post 1, none on 2, one on 3."""
    counts = counts or (2, 0, 1)
    return [
        tl.channel_post(NEWS_ID, i, f"post {i}", replies=count)
        for i, count in enumerate(counts, start=1)
    ]


def _news_client(linked: int | None = 201, **kwargs: object) -> FakeClient:
    kwargs.setdefault("messages", {NEWS_ID: _posts()})
    kwargs.setdefault("comments", _comments())
    kwargs.setdefault(
        "responses", {functions.channels.GetFullChannelRequest: _full_channel(linked)}
    )
    return _client(**kwargs)


def _discussion_client(disc: types.Channel) -> FakeClient:
    """A channel whose discussion group is a dialog of its own, in the "News" folder with it,
    and whose history holds the very messages the comment threads return."""
    disc_id = -1000000000000 - disc.id
    comments = _comments(disc_id)
    return FakeClient(
        dialogs=[make_dialog(ALICE), make_dialog(BOB), make_dialog(NEWS), make_dialog(disc)],
        me=ME,
        folders=[make_folder(3, "News", include=[NEWS, disc])],
        messages={
            NEWS_ID: _posts(),
            disc_id: [m for pool in comments.values() for m in pool],
        },
        comments=comments,
        responses={
            functions.channels.GetFullChannelRequest: _full_channel(disc.id, chats=[NEWS, disc])
        },
    )


def _forum_discussion_client() -> FakeClient:
    """A channel whose discussion group is a forum as well as its comment store.

    The group's topic 3 is numbered like the channel's post 3, and messages 3 and 4 sit in that
    topic without being comments on anything — the shape where a single ``topic_id`` could not
    say which of the two id spaces a number came from.
    """
    comments = _comments(FORUM_DISC_ID)
    history = [
        *comments[(NEWS_ID, 1)],
        tl.topic_message(FORUM_DISC_ID, 3, "topic three opens", topic_id=3, sender=1),
        tl.reply_message(
            FORUM_DISC_ID, 4, "still in topic three", reply_to=3, topic_id=3, sender=2
        ),
        *comments[(NEWS_ID, 3)],
    ]
    return FakeClient(
        dialogs=[
            make_dialog(ALICE),
            make_dialog(BOB),
            make_dialog(NEWS),
            make_dialog(FORUM_DISC),
        ],
        me=ME,
        folders=[make_folder(3, "News", include=[NEWS, FORUM_DISC])],
        messages={NEWS_ID: _posts(), FORUM_DISC_ID: history},
        comments=comments,
        responses={
            functions.channels.GetFullChannelRequest: _full_channel(
                FORUM_DISC.id, chats=[NEWS, FORUM_DISC]
            )
        },
    )


def _forum_state(conn: sqlite3.Connection) -> dict[str, object]:
    """What the forum topic of the discussion group looks like: its messages, their topic and
    the window they are filed under."""
    return {
        "topics": {
            m.msg_id: m.topic_id for m in db.get_messages(conn, FORUM_DISC_ID) if m.topic_id
        },
        "windows": sorted(
            (u.topic_id, tuple(u.msg_ids))
            for u in db.get_units(conn, FORUM_DISC_ID)
            if u.kind == "window" and u.topic_id is not None
        ),
    }


def _clock(*ticks: float) -> Callable[[], float]:
    """A monotonic clock returning ``ticks`` in order, then the last value forever."""
    values = iter(ticks)
    last = ticks[-1]

    def read() -> float:
        return next(values, last)

    return read


def _arg_chat(conn: sqlite3.Connection) -> ChatRow:
    chat = db.get_chat(conn, ARG_ID)
    assert chat is not None
    return chat


def _found(conn: sqlite3.Connection, word: str) -> set[int]:
    """The chats whose units a message search for ``word`` reaches — a message no unit holds any
    more is simply not there, so this is what "still searchable" means."""
    hits = search.lexical_messages(conn, word, Filters(), 20)
    return {u.chat_id for u in db.get_units_by_ids(conn, [m.unit_id for m in hits])}


def _texts(conn: sqlite3.Connection, chat_id: int) -> dict[int, str]:
    return {m.msg_id: m.text for m in db.get_messages(conn, chat_id)}


def _fetch_calls(client: FakeClient, chat_id: int) -> list[dict[str, object]]:
    return [kw for name, kw in client.calls if name == "iter_messages" and kw["chat_id"] == chat_id]


async def _run(
    client: FakeClient,
    conn: sqlite3.Connection,
    paths: Paths,
    cfg: Config,
    seconds: float | None = None,
    *,
    clock: Callable[[], float] = time.monotonic,
    recut: bool = True,
) -> SyncReport:
    async with tg.connected(client):
        return await sync.sync_all(
            {DEFAULT_ACCOUNT: client},
            conn,
            cfg,
            paths,
            SyncBudget(seconds, clock=clock),
            recut=recut,
        )


# --- budget ----------------------------------------------------------------------------------


def test_budget_without_seconds_never_expires() -> None:
    budget = SyncBudget()
    assert budget.seconds is None
    assert budget.deadline is None
    assert not budget.expired
    assert budget.remaining is None


def test_budget_expires_by_its_clock() -> None:
    budget = SyncBudget(5, clock=_clock(0, 3, 6, 9))
    assert budget.deadline == 5
    assert budget.remaining == 2
    assert budget.expired
    assert budget.remaining == 0


def test_budget_zero_is_expired_at_once() -> None:
    assert SyncBudget(0).expired


def test_a_cancelled_budget_is_expired_whatever_its_clock_says() -> None:
    """What a cancelled run uses to stop the worker thread it is waiting for."""
    unlimited = SyncBudget()
    unlimited.cancel()
    assert unlimited.expired
    assert unlimited.remaining == 0
    timed = SyncBudget(5, clock=_clock(0))
    assert not timed.expired
    timed.cancel()
    assert timed.expired
    assert timed.remaining == 0


# --- lock ------------------------------------------------------------------------------------


def test_lock_creates_a_private_file_and_releases(paths: Paths) -> None:
    with SyncLock(paths):
        assert paths.lock_file.exists()
        assert stat.S_IMODE(paths.lock_file.stat().st_mode) == 0o600
        with pytest.raises(SyncInProgress):
            with SyncLock(paths):
                pass
    assert paths.lock_file.exists()
    with SyncLock(paths):
        pass


def test_lock_contention_raises_sync_in_progress(paths: Paths) -> None:
    with SyncLock(paths):
        with pytest.raises(SyncInProgress, match="another sync is running") as excinfo:
            with SyncLock(paths):
                pass
        assert str(paths.lock_file) in str(excinfo.value)
    with SyncLock(paths):
        pass


def test_lock_is_released_on_error(paths: Paths) -> None:
    with pytest.raises(RuntimeError):
        with SyncLock(paths):
            raise RuntimeError("boom")
    with SyncLock(paths):
        pass


# --- since -----------------------------------------------------------------------------------


def test_since_of_parses_iso_dates() -> None:
    assert sync.since_of(None) is None
    assert sync.since_of(Source(chat="@a")) is None
    assert sync.since_of(Source(chat="@a", since="2024-03-05")) == dt.datetime(
        2024, 3, 5, tzinfo=dt.UTC
    )
    with pytest.raises(ConfigError, match="chat:@a: since must be an ISO date.*'march'"):
        sync.since_of(Source(chat="@a", since="march"))


# --- sync_chat -------------------------------------------------------------------------------


async def test_first_run_stores_everything_and_records_progress(conn: sqlite3.Connection) -> None:
    client = _client(
        messages={
            ARG_ID: [
                tl.message(ARG_ID, 1, "hello", sender=1),
                tl.message(ARG_ID, 2, "world", sender=2),
                tl.service_message(ARG_ID, 3),
            ]
        }
    )
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup", title="Argentina chat"))
    synced = await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget())
    assert synced.new == 2
    assert synced.complete
    assert not synced.unavailable
    assert synced.discussion is None
    assert synced.migrated_to is None
    assert _texts(conn, ARG_ID) == {1: "hello", 2: "world"}
    assert synced.chat.last_msg_id == 3
    assert synced.chat.last_sync_at is not None
    stored = {m.id for m in db.get_messages(conn, ARG_ID)}
    assert set(synced.new_msg_ids) == stored
    calls = _fetch_calls(client, ARG_ID)
    assert len(calls) == 1
    assert calls[0]["min_id"] == 0
    assert calls[0]["reverse"] is True
    assert calls[0]["offset_date"] is None
    assert calls[0]["limit"] is None


async def test_names_come_from_bound_peers_and_users_are_stored(conn: sqlite3.Connection) -> None:
    client = _client(messages={ARG_ID: [tl.message(ARG_ID, 1, "hi", sender=1)]})
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup", title="Argentina chat"))
    await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget())
    message = db.get_message(conn, ARG_ID, 1)
    assert message is not None
    assert (message.from_id, message.from_name) == (1, "Alice Liddell")
    users = {
        row["id"]: (row["display_name"], row["username"])
        for row in conn.execute("SELECT * FROM users")
    }
    assert users[1] == ("Alice Liddell", "alice")
    assert users[ARG_ID] == ("Argentina chat", "arg_chat")


async def test_outgoing_private_messages_are_attributed_to_me(conn: sqlite3.Connection) -> None:
    client = _client(
        messages={
            ALICE_ID: [
                tl.message(ALICE_ID, 1, "hi", sender=1),
                tl.message(ALICE_ID, 2, "hello", out=True),
            ]
        }
    )
    chat = db.upsert_chat(conn, ChatRow(id=ALICE_ID, type="user", title="Alice Liddell"))
    me = sync.collect_users([ME])[42]
    await sync.sync_chat(client, conn, chat, ALICE_SOURCE, SyncBudget(), me=me)
    rows = {m.msg_id: (m.from_id, m.from_name) for m in db.get_messages(conn, ALICE_ID)}
    assert rows == {1: (1, "Alice Liddell"), 2: (42, "Me Myself")}


async def test_second_run_fetches_only_newer_messages(conn: sqlite3.Connection) -> None:
    client = _client(messages={ARG_ID: [tl.message(ARG_ID, i, f"m{i}", sender=1) for i in (1, 2)]})
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    first = await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget())
    client.messages[ARG_ID].append(tl.message(ARG_ID, 3, "m3", sender=1))
    second = await sync.sync_chat(client, conn, first.chat, ARG_SOURCE, SyncBudget())
    assert second.new == 1
    assert _texts(conn, ARG_ID) == {1: "m1", 2: "m2", 3: "m3"}
    assert second.chat.last_msg_id == 3
    incremental = [c for c in _fetch_calls(client, ARG_ID) if c["reverse"]]
    assert [c["min_id"] for c in incremental] == [0, 2]
    new_row = db.get_message(conn, ARG_ID, 3)
    assert new_row is not None
    assert second.new_msg_ids == [new_row.id]


async def test_edit_refetch_updates_text_and_keeps_row_ids(conn: sqlite3.Connection) -> None:
    client = _client(
        messages={ARG_ID: [tl.message(ARG_ID, i, f"m{i}", sender=1) for i in (1, 2, 3)]}
    )
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    first = await sync.sync_chat(
        client, conn, chat, ARG_SOURCE, SyncBudget(), cfg=Config(sync=SyncCfg(edit_refetch=3))
    )
    assert all(c["limit"] is None for c in _fetch_calls(client, ARG_ID))
    before = db.get_message(conn, ARG_ID, 2)
    assert before is not None
    client.messages[ARG_ID][1] = tl.message(
        ARG_ID, 2, "m2 edited", sender=1, edit_date=tl.at(50), reactions=tl.reactions({"👍": 3})
    )
    client.messages[ARG_ID].append(tl.message(ARG_ID, 4, "m4", sender=1))
    second = await sync.sync_chat(
        client, conn, first.chat, ARG_SOURCE, SyncBudget(), cfg=Config(sync=SyncCfg(edit_refetch=3))
    )
    after = db.get_message(conn, ARG_ID, 2)
    assert after is not None
    assert after.id == before.id
    assert after.text == "m2 edited"
    assert after.reactions_total == 3
    assert after.edit_date is not None
    added = db.get_message(conn, ARG_ID, 4)
    assert added is not None
    assert second.new == 1
    assert second.new_msg_ids == [added.id, after.id]
    refetch = [c for c in _fetch_calls(client, ARG_ID) if c["limit"] is not None]
    assert len(refetch) == 1
    assert refetch[0]["limit"] == 3
    assert refetch[0]["reverse"] is False


def test_differs_ignores_the_columns_a_mapped_row_never_carries() -> None:
    """``extracted_text`` and ``media_state`` are the extraction pass's, and a row Telegram maps
    carries neither. Comparing them would make every extracted message inside the
    ``edit_refetch`` window an edit on every sync, re-cut and re-embedded for ever."""
    stored = MessageRow(
        id=7,
        chat_id=ARG_ID,
        msg_id=2,
        date=100,
        text="",
        media_kind="photo",
        extracted_text="visa office notice",
        media_state=db.MEDIA_EXTRACTED,
    )
    mapped = MessageRow(chat_id=ARG_ID, msg_id=2, date=100, text="", media_kind="photo")
    assert not sync._differs(stored, mapped)
    assert sync._differs(stored, dataclasses.replace(mapped, text="caption"))


async def test_edit_refetch_keeps_extracted_media_text_across_syncs(
    conn: sqlite3.Connection,
) -> None:
    """End to end over the pass that re-reads: the photo's OCR survives, and the message does not
    come back as an edit."""
    client = _client(
        messages={
            ARG_ID: [
                tl.message(ARG_ID, 1, "m1", sender=1),
                tl.photo_message(ARG_ID, 2, "at the embassy", sender=1),
            ]
        }
    )
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    first = await sync.sync_chat(
        client, conn, chat, ARG_SOURCE, SyncBudget(), cfg=Config(sync=SyncCfg(edit_refetch=2))
    )
    row = db.get_message(conn, ARG_ID, 2)
    assert row is not None and row.media_kind == "photo"
    conn.execute(
        "UPDATE messages SET extracted_text = ?, media_state = ? WHERE id = ?",
        ("visa office notice", db.MEDIA_EXTRACTED, row.id),
    )
    again = await sync.sync_chat(
        client, conn, first.chat, ARG_SOURCE, SyncBudget(), cfg=Config(sync=SyncCfg(edit_refetch=2))
    )
    assert again.new_msg_ids == []
    after = db.get_message(conn, ARG_ID, 2)
    assert after is not None
    assert after.extracted_text == "visa office notice"
    assert after.media_state == db.MEDIA_EXTRACTED


def _stored_links(conn: sqlite3.Connection, msg_id: int) -> tuple[tuple[str, str], ...]:
    row = db.get_message(conn, ARG_ID, msg_id)
    assert row is not None and row.id is not None
    return db.message_links(conn, [row.id]).get(row.id, ())


def _linked_history() -> list[types.Message]:
    return [
        tl.button_message(ARG_ID, 1, "join us", {"Join": "https://t.me/+Invite_1"}, sender=1),
        tl.hyperlink_message(
            ARG_ID, 2, "the folder", anchor="folder", url="https://t.me/addlist/Slug", sender=1
        ),
        tl.channel_forward(ARG_ID, 3, "repost", channel=NEWS, post=7, sender=1),
    ]


async def test_sync_stores_links_and_forward_origins(conn: sqlite3.Connection) -> None:
    client = _client(messages={ARG_ID: _linked_history()})
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget(), cfg=_cfg(edit_refetch=3))
    assert _stored_links(conn, 1) == (("button", "+Invite_1"),)
    assert _stored_links(conn, 2) == (("text_url", "addlist/Slug"),)
    assert _stored_links(conn, 3) == ()
    forwarded = db.get_message(conn, ARG_ID, 3)
    assert forwarded is not None
    assert (forwarded.fwd_peer_id, forwarded.fwd_msg_id) == (NEWS_ID, 7)


async def test_edit_refetch_leaves_unchanged_links_alone_and_restores_changed_ones(
    conn: sqlite3.Connection,
) -> None:
    """Links a stored row already carries are not an edit; a bot swapping its buttons with no
    ``edit_date`` is one, and the stored links become exactly the new ones."""
    client = _client(messages={ARG_ID: _linked_history()})
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    cfg = _cfg(edit_refetch=3)
    first = await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget(), cfg=cfg)
    again = await sync.sync_chat(client, conn, first.chat, ARG_SOURCE, SyncBudget(), cfg=cfg)
    assert again.new_msg_ids == []

    client.messages[ARG_ID][0] = tl.button_message(
        ARG_ID, 1, "join us", {"Join": "https://t.me/+Invite_2"}, sender=1
    )
    swapped = await sync.sync_chat(client, conn, again.chat, ARG_SOURCE, SyncBudget(), cfg=cfg)
    row = db.get_message(conn, ARG_ID, 1)
    assert row is not None
    assert swapped.new_msg_ids == [row.id]
    assert _stored_links(conn, 1) == (("button", "+Invite_2"),)


async def test_edit_refetch_gives_rows_stored_before_step_8_their_links_once(
    conn: sqlite3.Connection,
) -> None:
    """A row stored before links were captured has none; the ``edit_refetch`` window re-stores it
    once with what it names, and the next sync finds nothing to do."""
    client = _client(messages={ARG_ID: _linked_history()})
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    cfg = _cfg(edit_refetch=3)
    first = await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget(), cfg=cfg)
    conn.execute("DELETE FROM message_links")
    conn.execute("UPDATE messages SET fwd_peer_id = NULL, fwd_msg_id = NULL, fwd_date = NULL")

    upgraded = await sync.sync_chat(client, conn, first.chat, ARG_SOURCE, SyncBudget(), cfg=cfg)
    assert len(upgraded.new_msg_ids) == 3
    assert _stored_links(conn, 1) == (("button", "+Invite_1"),)
    assert _stored_links(conn, 2) == (("text_url", "addlist/Slug"),)
    forwarded = db.get_message(conn, ARG_ID, 3)
    assert forwarded is not None and forwarded.fwd_msg_id == 7

    settled = await sync.sync_chat(client, conn, upgraded.chat, ARG_SOURCE, SyncBudget(), cfg=cfg)
    assert settled.new_msg_ids == []


def test_differs_compares_links_only_when_the_fresh_row_carries_them() -> None:
    stored = MessageRow(id=7, chat_id=ARG_ID, msg_id=2, date=100, links=(("link", "@news"),))
    assert not sync._differs(stored, dataclasses.replace(stored, id=None))
    assert not sync._differs(stored, dataclasses.replace(stored, id=None, links=None))
    assert sync._differs(stored, dataclasses.replace(stored, links=()))
    assert sync._differs(stored, dataclasses.replace(stored, fwd_msg_id=5))


def _reacted_history() -> list[types.Message]:
    """Three messages numbered from 101, so the chat's rowids and its Telegram ids differ.

    They coincide from 1 in a chat fetched whole into an empty index, which is exactly how a
    reaction refresh handed the wrong id space passes its tests and refreshes nothing in the
    field. ``tl.message`` dates a message at its id in minutes, so 201 opens a second window.
    """
    return [
        tl.message(ARG_ID, 101, "where do I renew a residence permit", sender=1),
        tl.message(
            ARG_ID, 102, "at the migraciones office", sender=2, reactions=tl.reactions({"👍": 2})
        ),
        tl.message(ARG_ID, 103, "thanks", sender=1),
    ]


async def test_edit_refetch_refreshes_the_reaction_total_of_a_closed_window(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The signal only works if it keeps up: a reaction lands days after the window was cut.

    Nothing about the rebuild can deliver it — ``_content_key`` does not see reactions, so
    ``_apply`` keeps the stored row, and a closed window is never re-cut at all — so the refresh
    is a direct ``UPDATE`` on the ``edit_refetch`` path, and this asserts the unit's id survives
    it: a re-cut here would mean the total is being carried by a delete and re-embed instead.
    """
    client = _client(messages={ARG_ID: _reacted_history()})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    reacted = db.get_message(conn, ARG_ID, 102)
    assert reacted is not None and reacted.id != reacted.msg_id
    assert [(u.msg_ids, u.reactions) for u in db.get_units(conn, ARG_ID)] == [([101, 102, 103], 2)]

    client.messages[ARG_ID].append(tl.message(ARG_ID, 201, "any update?", sender=1))
    await _run(client, conn, paths, cfg)
    before = {u.msg_ids[0]: u.id for u in db.get_units(conn, ARG_ID) if u.kind == "window"}
    assert sorted(before) == [101, 201]

    client.messages[ARG_ID][1] = tl.message(
        ARG_ID,
        102,
        "at the migraciones office",
        sender=2,
        reactions=tl.reactions({"👍": 2, "🔥": 5}),
    )
    await _run(client, conn, paths, cfg)
    windows = {u.msg_ids[0]: u for u in db.get_units(conn, ARG_ID) if u.kind == "window"}
    assert {start: unit.id for start, unit in windows.items()} == before
    assert windows[101].reactions == 7
    assert windows[201].reactions == 0
    assert "migraciones" in windows[101].text


async def test_edit_refetch_is_skipped_when_nothing_changed_or_disabled(
    conn: sqlite3.Connection,
) -> None:
    client = _client(messages={ARG_ID: [tl.message(ARG_ID, 1, "m1", sender=1)]})
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    first = await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget())
    unchanged = await sync.sync_chat(client, conn, first.chat, ARG_SOURCE, SyncBudget())
    assert unchanged.new_msg_ids == []
    assert unchanged.new == 0
    assert unchanged.chat.last_sync_at is not None
    client.calls.clear()
    disabled = await sync.sync_chat(
        client, conn, first.chat, ARG_SOURCE, SyncBudget(), cfg=Config(sync=SyncCfg(edit_refetch=0))
    )
    assert disabled.new_msg_ids == []
    assert all(c["limit"] is None for c in _fetch_calls(client, ARG_ID))


# --- deletions -------------------------------------------------------------------------------


def _talk(*ids: int) -> list[types.Message]:
    """Messages numbered from 101, so a chat's rowids and its Telegram ids never coincide.

    ``tl.message`` dates a message at its id in minutes and ``window_gap_min`` is 30, so a run of
    consecutive ids is one window and a jump of a hundred opens the next.
    """
    return [tl.message(ARG_ID, i, f"m{i}", sender=1) for i in ids]


def _unit_index(conn: sqlite3.Connection, chat_id: int) -> set[int]:
    """The ``unit_fts`` rowids of a chat — what the index answers a search from."""
    stored = {unit.id for unit in db.get_units(conn, chat_id)}
    rows = conn.execute("SELECT rowid FROM unit_fts").fetchall()
    return {int(row["rowid"]) for row in rows} & stored


async def test_a_message_deleted_in_telegram_is_dropped_and_its_window_recut(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """``iter_messages`` omits a deleted message rather than yielding a hole, so the deletion is
    the stored id inside the range it covered that it did not return. The row, its ``msg_fts``
    entry and its line in the window unit all go, and the unit's index row follows."""
    client = _client(messages={ARG_ID: _talk(101, 102, 103)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    gone = db.get_message(conn, ARG_ID, 102)
    assert gone is not None and gone.id != gone.msg_id

    del client.messages[ARG_ID][1]
    await _run(client, conn, paths, cfg)

    assert _texts(conn, ARG_ID) == {101: "m101", 103: "m103"}
    assert _windows(conn, ARG_ID) == [[101, 103]]
    text = db.get_units(conn, ARG_ID)[0].text
    assert "m102" not in text and "m103" in text
    indexed = conn.execute("SELECT rowid FROM msg_fts").fetchall()
    assert gone.id not in {int(row["rowid"]) for row in indexed}
    assert _unit_index(conn, ARG_ID) == {unit.id for unit in db.get_units(conn, ARG_ID)}


async def test_a_deletion_inside_a_closed_window_is_noticed(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The case that matters: a rebuild never re-cuts a closed window (``_recut_start`` returns
    ``None``), so without :func:`units.invalidate_units_for` the deleted line would stay in the
    unit's text for good."""
    client = _client(messages={ARG_ID: _talk(101, 102, 103)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    client.messages[ARG_ID].append(tl.message(ARG_ID, 201, "later", sender=1))
    await _run(client, conn, paths, cfg)
    assert _windows(conn, ARG_ID) == [[101, 102, 103], [201]]

    del client.messages[ARG_ID][1]
    await _run(client, conn, paths, cfg)

    assert _windows(conn, ARG_ID) == [[101, 103], [201]]
    closed = next(u for u in db.get_units(conn, ARG_ID) if u.msg_ids == [101, 103])
    assert "m102" not in closed.text


async def test_a_unit_left_with_no_messages_at_all_is_dropped(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A whole window deleted between two that survive — the middle one bounds nothing, so the
    re-cut has no messages to build it from and the unit must go rather than be rebuilt empty."""
    client = _client(messages={ARG_ID: _talk(101, 102, 201, 202, 301)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    assert _windows(conn, ARG_ID) == [[101, 102], [201, 202], [301]]

    client.messages[ARG_ID] = [m for m in client.messages[ARG_ID] if m.id not in (201, 202)]
    await _run(client, conn, paths, cfg)

    assert _texts(conn, ARG_ID) == {101: "m101", 102: "m102", 301: "m301"}
    assert _windows(conn, ARG_ID) == [[101, 102], [301]]
    assert _unit_index(conn, ARG_ID) == {unit.id for unit in db.get_units(conn, ARG_ID)}


async def test_a_stored_id_outside_the_covered_range_is_never_removed(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Only the ids the iteration reached are evidence, and it reaches ``edit_refetch`` of them
    from the newest existing message down. A stored row above where it started or below where it
    stopped was never asked about, so it stays; the full sweep is what answers for those."""
    client = _client(messages={ARG_ID: _talk(101, 102, 103)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)

    del client.messages[ARG_ID][0]
    await _run(client, conn, paths, _cfg(ARG_SOURCE, edit_refetch=2))
    assert _texts(conn, ARG_ID) == {101: "m101", 102: "m102", 103: "m103"}

    del client.messages[ARG_ID][-1]
    await _run(client, conn, paths, cfg)

    assert _texts(conn, ARG_ID) == {101: "m101", 102: "m102", 103: "m103"}
    assert _windows(conn, ARG_ID) == [[101, 102, 103]]


async def test_a_deleted_thread_root_does_not_come_back_in_a_rebuilt_thread_unit(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The primitive re-reads every message it renders. Handed the rows as they were read,
    ``_chain_tops`` would make the deleted root a thread top again and ``build_threads`` would
    render it at the head — the deletion undone in the index by the very step meant to apply it.
    """
    client = _client(
        messages={
            ARG_ID: [
                tl.message(ARG_ID, 100, "hi", sender=1),
                tl.message(ARG_ID, 101, "where do I renew a residence permit", sender=1),
                tl.message(ARG_ID, 102, "at migraciones", sender=2, reply_to=tl.reply_header(101)),
                tl.message(ARG_ID, 301, "later", sender=1),
            ]
        }
    )
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    threads = [u for u in db.get_units(conn, ARG_ID) if u.kind == "thread"]
    assert [u.msg_ids for u in threads] == [[101, 102]]

    client.messages[ARG_ID] = [m for m in client.messages[ARG_ID] if m.id != 101]
    await _run(client, conn, paths, cfg)

    assert db.get_message(conn, ARG_ID, 101) is None
    assert all("residence permit" not in unit.text for unit in db.get_units(conn, ARG_ID))
    assert [u.msg_ids for u in db.get_units(conn, ARG_ID) if u.kind == "thread"] == []
    assert _unit_index(conn, ARG_ID) == {unit.id for unit in db.get_units(conn, ARG_ID)}


async def test_a_service_message_is_not_mistaken_for_a_deletion(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """``run.map`` returns ``None`` for a service message, so it is never stored — and its id is
    still one Telegram answered with, so nothing around it can look deleted either."""
    client = _client(
        messages={
            ARG_ID: [
                tl.message(ARG_ID, 101, "m101", sender=1),
                tl.service_message(ARG_ID, 102),
                tl.message(ARG_ID, 103, "m103", sender=1),
            ]
        }
    )
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    before = _windows(conn, ARG_ID)
    assert _texts(conn, ARG_ID) == {101: "m101", 103: "m103"}

    await _run(client, conn, paths, cfg)

    assert _texts(conn, ARG_ID) == {101: "m101", 103: "m103"}
    assert _windows(conn, ARG_ID) == before


async def test_a_service_message_still_bounds_the_range_a_deletion_is_read_from(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The other half of the same rule: a service id is in ``seen`` although no row is stored.

    ``seen`` is what says how far the iteration reached, and a service message is as much an
    answer as any other. Counting only the ids that mapped to a row would pull ``max(seen)`` back
    below the deleted message, which would then read as "never asked about" and stay indexed for
    good — this pass never reaches it again once a newer message is stored above it.
    """
    client = _client(messages={ARG_ID: _talk(101, 102)})
    cfg = _cfg(ARG_SOURCE, edit_refetch=2)
    await _run(client, conn, paths, cfg)
    assert _texts(conn, ARG_ID) == {101: "m101", 102: "m102"}

    client.messages[ARG_ID] = [
        tl.message(ARG_ID, 101, "m101", sender=1),
        tl.service_message(ARG_ID, 103),
    ]
    await _run(client, conn, paths, cfg)

    assert _texts(conn, ARG_ID) == {101: "m101"}, "102 was deleted between the two runs"
    assert _windows(conn, ARG_ID) == [[101]]


async def test_a_deleted_comment_is_left_to_the_full_sweep(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A discussion group a folder lists directly is a source chat, so this pass runs over its
    comments too — and must leave them alone. The channel's post thread carries a comment's text
    while listing only the post in ``msg_ids``, so no ``json_each`` over ``units.msg_ids`` reaches
    it and nothing here could invalidate that thread; ``prune-deleted`` follows the
    ``comment_of_*`` pair instead. The group's own messages are removed as anywhere else."""
    client = _busy_discussion_client(DISC)
    cfg = _cfg(Source(folder="News", comments=True))
    await _run(client, conn, paths, cfg)
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1", "g1", "g2"]

    # comment 2 and plain message 5 both leave the group; Telegram reports one reply on post 1
    # from now on, so nothing re-fetches the thread and re-stores what was dropped.
    client.messages[DISC_ID] = [m for m in client.messages[DISC_ID] if m.id not in (2, 5)]
    client.comments[(NEWS_ID, 1)] = [m for m in client.comments[(NEWS_ID, 1)] if m.id != 2]
    client.messages[NEWS_ID][0] = tl.channel_post(NEWS_ID, 1, "post 1", replies=1)
    await _run(client, conn, paths, cfg)

    stored = _texts(conn, DISC_ID)
    assert 2 in stored and 5 not in stored
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1", "g1", "g2"]
    thread = next(u for u in db.get_units(conn, NEWS_ID) if u.kind == "thread")
    assert "g2" in thread.text
    window = next(u for u in db.get_units(conn, DISC_ID) if 2 in u.msg_ids)
    assert "g2" in window.text and "g5" not in window.text


# --- the full sweep --------------------------------------------------------------------------


async def _prune(
    client: FakeClient,
    conn: sqlite3.Connection,
    paths: Paths,
    cfg: Config,
    budget: SyncBudget | None = None,
    *,
    chat_id: int | None = None,
    account: str = DEFAULT_ACCOUNT,
) -> PruneReport:
    """Run the sweep the way ``grepogram prune-deleted`` does: on a client of its own.

    The command builds its client from the session file after the sync that filled the index has
    long finished, so its entity cache is empty and every ``get_messages(chat.id, ids=…)`` here
    has to be made resolvable by the sweep itself. Reusing the warm client the fixtures synced
    with is what hid that the sweep resolved nothing at all on a real account.
    """
    client.forget_entities()
    async with tg.connected(client):
        return await sync.prune_deleted(
            {account: client}, conn, cfg, paths, budget or SyncBudget(), chat_id=chat_id
        )


def _forget_access_hashes(conn: sqlite3.Connection) -> None:
    """Drop every stored access hash, as an index synced before they were recorded has none, so
    a warm-up has to take the routes that cost requests: the dialog list, a handle, a channel."""
    conn.execute("UPDATE chat_access SET access_hash = NULL")


def _swept(client: FakeClient) -> list[int]:
    """The chats the sweep asked Telegram about, first asked first."""
    asked = [kw["chat_id"] for name, kw in client.calls if name == "get_messages"]
    return list(dict.fromkeys(int(chat_id) for chat_id in asked))


async def test_the_sweep_reads_a_message_empty_slot_as_a_deletion(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Telethon hands ``MessageEmpty`` over as ``None`` — usually. It is a real TL type and the
    raw object can reach the caller, so both shapes have to read as "this id is gone": treating a
    ``MessageEmpty`` as a live message would make every id look alive and ``prune-deleted``
    silently remove nothing at all.
    """
    client = _client(messages={ARG_ID: _talk(101, 102, 103)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    answer = client.get_messages

    async def with_empties(*args: Any, **kwargs: Any) -> Any:
        got = await answer(*args, **kwargs)
        empty = types.MessageEmpty(id=102, peer_id=tl.peer(ARG_ID))
        return [empty if m is not None and m.id == 102 else m for m in got]

    monkeypatch.setattr(client, "get_messages", with_empties)
    report = await _prune(client, conn, paths, cfg)

    assert (report.removed, report.checked) == (1, 3)
    assert _texts(conn, ARG_ID) == {101: "m101", 103: "m103"}


async def test_the_sweep_never_runs_as_another_telegram_user_than_recorded(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A session file swapped for another user's would answer every stored id empty — that user
    sees none of the recorded user's history — and a sweep that believed it would delete it all.
    The account is left out with a warning, and a chat no other account reaches is left alone."""
    client = _client(messages={ARG_ID: _talk(101, 102, 103)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    db.upsert_account(conn, AccountRow(name=DEFAULT_ACCOUNT, user_id=99, display_name="Earlier"))
    client.me = make_user(7, "Someone", "Else")
    client.messages[ARG_ID] = []

    report = await _prune(client, conn, paths, cfg)

    assert (report.removed, report.checked) == (0, 0)
    assert report.chats_unreachable == [ARG_ID] and report.chats_done == []
    assert sorted(_texts(conn, ARG_ID)) == [101, 102, 103]
    assert _swept(client) == []
    assert any(
        "Telegram user 7" in warning and "not user 99" in warning and "accounts rm" in warning
        for warning in report.warnings
    ), report.warnings


async def test_the_sweep_runs_as_the_recorded_telegram_user(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(messages={ARG_ID: _talk(101, 102, 103)})
    client.me = ME
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    recorded = db.get_account(conn, DEFAULT_ACCOUNT)
    assert recorded is not None and recorded.user_id == ME.id
    client.messages[ARG_ID] = [m for m in client.messages[ARG_ID] if m.id != 102]

    report = await _prune(client, conn, paths, cfg)

    assert report.removed == 1 and report.warnings == []


async def test_the_sweeps_flood_sleep_threshold_shrinks_with_the_time_left(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A bounded sweep never lets Telethon sleep through a wait longer than the run has.

    Same rule as the sync and the extraction pass: the sweep is a whole-index pass of one request
    per hundred stored messages, so it is the most likely of the three to meet a flood wait.
    """
    client = _client(messages={ARG_ID: _talk(101, 102)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    client.flood_sleep_threshold = 120
    await _prune(client, conn, paths, cfg, SyncBudget(5.0))
    assert client.flood_sleep_threshold == 5
    client.flood_sleep_threshold = 120
    await _prune(client, conn, paths, cfg)
    assert client.flood_sleep_threshold == 120, "an unlimited run leaves the configured threshold"


async def test_the_sweep_drops_exactly_the_ids_telegram_answers_nothing_for(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """``get_messages(ids=[…])`` answers one slot per id and leaves the slot of a deleted message
    empty, so here — unlike the edit-refetch pass — an empty slot *is* the deletion. The row, its
    ``msg_fts`` entry and its line in the window all go, and the cursor is cleared once the sweep
    has reached the end of the chat."""
    client = _client(messages={ARG_ID: _talk(101, 102, 103)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    gone = db.get_message(conn, ARG_ID, 102)
    assert gone is not None and gone.id != gone.msg_id

    client.messages[ARG_ID] = [m for m in client.messages[ARG_ID] if m.id != 102]
    report = await _prune(client, conn, paths, cfg)

    assert (report.removed, report.checked) == (1, 3)
    assert report.chats_done == [ARG_ID]
    assert report.chats_remaining == []
    assert _texts(conn, ARG_ID) == {101: "m101", 103: "m103"}
    assert _windows(conn, ARG_ID) == [[101, 103]]
    assert "m102" not in db.get_units(conn, ARG_ID)[0].text
    indexed = {int(row["rowid"]) for row in conn.execute("SELECT rowid FROM msg_fts")}
    assert gone.id not in indexed
    assert _unit_index(conn, ARG_ID) == {unit.id for unit in db.get_units(conn, ARG_ID)}
    assert db.prune_cursor(conn, ARG_ID) == 0


async def test_a_budget_stops_the_sweep_and_the_next_run_resumes_from_the_cursor(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cursor is a Telegram ``msg_id``: ``messages.id`` is an ``INTEGER PRIMARY KEY`` with no
    ``AUTOINCREMENT``, so the rowids this very sweep frees are handed to the next insert."""
    monkeypatch.setattr(sync, "PRUNE_BATCH", 2)
    client = _client(messages={ARG_ID: _talk(101, 102, 103, 104, 105)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    client.messages[ARG_ID] = [m for m in client.messages[ARG_ID] if m.id not in (102, 104)]
    budget = SyncBudget()
    answer = client.get_messages

    async def stop_after_one_page(*args: Any, **kwargs: Any) -> Any:
        page = await answer(*args, **kwargs)
        budget.cancel()
        return page

    monkeypatch.setattr(client, "get_messages", stop_after_one_page)
    first = await _prune(client, conn, paths, cfg, budget)

    assert (first.removed, first.checked) == (1, 2)
    assert first.chats_remaining == [ARG_ID]
    assert db.prune_cursor(conn, ARG_ID) == 102
    assert 104 in _texts(conn, ARG_ID)

    monkeypatch.setattr(client, "get_messages", answer)
    second = await _prune(client, conn, paths, cfg)

    assert (second.removed, second.checked) == (1, 3)
    assert second.chats_done == [ARG_ID]
    assert sorted(_texts(conn, ARG_ID)) == [101, 103, 105]
    assert db.prune_cursor(conn, ARG_ID) == 0


async def test_a_flood_wait_keeps_what_the_sweep_earned(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A flood wait is about the account, so the run ends — with the page it committed before it
    and a cursor that starts the next run where this one stopped."""
    monkeypatch.setattr(sync, "PRUNE_BATCH", 2)
    client = _client(messages={ARG_ID: _talk(101, 102, 103, 104, 105)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    client.messages[ARG_ID] = [m for m in client.messages[ARG_ID] if m.id not in (102, 104)]
    answer = client.get_messages
    pages = 0

    async def flood_after_one_page(*args: Any, **kwargs: Any) -> Any:
        nonlocal pages
        pages += 1
        if pages > 1:
            raise errors.FloodWaitError(request=None, capture=30)
        return await answer(*args, **kwargs)

    monkeypatch.setattr(client, "get_messages", flood_after_one_page)
    report = await _prune(client, conn, paths, cfg)

    assert report.removed == 1
    assert report.chats_remaining == [ARG_ID]
    assert any("flood wait" in warning for warning in report.warnings)
    assert db.prune_cursor(conn, ARG_ID) == 102
    assert 102 not in _texts(conn, ARG_ID)
    assert 104 in _texts(conn, ARG_ID)


async def test_an_error_that_is_not_a_deletion_removes_nothing(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A chat that went private mid-sweep says nothing about what it holds; the sweep must not
    read a refusal as a hundred deletions."""
    client = _client(messages={ARG_ID: _talk(101, 102, 103)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    before = _texts(conn, ARG_ID)

    client.failures[ARG_ID] = errors.ChannelPrivateError(request=None)
    report = await _prune(client, conn, paths, cfg)

    assert (report.removed, report.checked) == (0, 0)
    assert report.chats_remaining == [ARG_ID]
    assert any(str(ARG_ID) in warning for warning in report.warnings)
    assert _texts(conn, ARG_ID) == before
    assert db.prune_cursor(conn, ARG_ID) == 0


async def test_an_answer_that_does_not_line_up_with_the_page_removes_nothing(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A short answer would make every id it left out look deleted at once, so an answer of
    another shape than the question is read as no answer at all."""
    client = _client(messages={ARG_ID: _talk(101, 102, 103)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    answer = client.get_messages

    async def truncated(*args: Any, **kwargs: Any) -> Any:
        return (await answer(*args, **kwargs))[:1]

    monkeypatch.setattr(client, "get_messages", truncated)
    report = await _prune(client, conn, paths, cfg)

    assert (report.removed, report.checked) == (0, 0), "a refused page has checked nothing"
    assert report.chats_remaining == [ARG_ID]
    assert any("did not line up" in warning for warning in report.warnings)
    assert _texts(conn, ARG_ID) == {101: "m101", 102: "m102", 103: "m103"}
    assert db.prune_cursor(conn, ARG_ID) == 0


async def test_a_deleted_comment_invalidates_the_channels_post_thread(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The case Task 12 leaves here. A post thread lists the post alone in ``msg_ids``, so no
    ``json_each`` over ``units.msg_ids`` reaches a comment id — the way from a deleted comment to
    the thread quoting it is the ``comment_of_*`` pair on the comment's own row."""
    client = _busy_discussion_client(DISC)
    cfg = _cfg(Source(folder="News", comments=True))
    await _run(client, conn, paths, cfg)
    before = next(u for u in db.get_units(conn, NEWS_ID) if u.kind == "thread" and u.msg_ids == [1])
    assert "g2" in before.text

    client.messages[DISC_ID] = [m for m in client.messages[DISC_ID] if m.id != 2]
    report = await _prune(client, conn, paths, cfg)

    assert report.removed == 1
    assert db.get_message(conn, DISC_ID, 2) is None
    thread = next(u for u in db.get_units(conn, NEWS_ID) if u.kind == "thread" and u.msg_ids == [1])
    assert "g1" in thread.text
    assert "g2" not in thread.text
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1", "g1"]
    window = next(u for u in db.get_units(conn, DISC_ID) if 1 in u.msg_ids)
    assert 2 not in window.msg_ids
    assert "g20" in window.text
    assert _unit_index(conn, NEWS_ID) == {unit.id for unit in db.get_units(conn, NEWS_ID)}


async def test_the_sweep_of_one_chat_reaches_the_discussion_group_it_links(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """``--chat <channel>`` covers the group as well, or the comments of the channel it was
    pointed at would be the one thing it could not check."""
    client = _busy_discussion_client(DISC)
    cfg = _cfg(Source(folder="News", comments=True))
    await _run(client, conn, paths, cfg)
    client.calls.clear()

    client.messages[DISC_ID] = [m for m in client.messages[DISC_ID] if m.id != 2]
    report = await _prune(client, conn, paths, cfg, chat_id=NEWS_ID)

    assert _swept(client) == [DISC_ID, NEWS_ID]
    assert report.removed == 1
    assert sorted(report.chats_done) == sorted([DISC_ID, NEWS_ID])


async def test_the_sweep_resolves_its_chats_before_it_asks_about_stored_ids(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """``prune-deleted`` builds its own client, so its entity cache is empty when it starts.

    Every id it asks about is a bare stored id and nothing else, which Telethon can only turn
    into a peer once the session knows that peer; without the dialog list read first the very
    first chat raises ``ValueError: Could not find the input entity`` and the sweep removes
    nothing at all. An index with no access hash stored for the chat has only the dialog list
    to learn it from.
    """
    client = _client(messages={ARG_ID: _talk(101, 102)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    _forget_access_hashes(conn)
    client.calls.clear()
    del client.messages[ARG_ID][1]

    report = await _prune(client, conn, paths, cfg)

    asked = [name for name, _ in client.calls if name in ("get_dialogs", "get_messages")]
    assert asked[0] == "get_dialogs", "the dialog list comes before any id is asked about"
    assert (report.removed, report.warnings) == (1, [])
    assert _texts(conn, ARG_ID) == {101: "m101"}


async def test_the_sweep_addresses_its_chats_by_their_stored_access_hash_first(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Every resolve stores the access hash the account addresses a chat by, and that is all a
    by-id request needs: a sweep over chats that carry one reads no dialog list, resolves no
    handle, and asks about its ids straight away on a client that has never seen a peer."""
    client = _client(
        entities=[DISC, OTHER],
        messages={ARG_ID: _talk(101, 102), OTHER_ID: [tl.channel_post(OTHER_ID, 1, "post 1")]},
    )
    cfg = _cfg(ARG_SOURCE, Source(chat="@other_news"))
    await _run(client, conn, paths, cfg)
    assert db.access_hash(conn, OTHER_ID, DEFAULT_ACCOUNT) == OTHER.access_hash
    client.calls.clear()
    del client.messages[ARG_ID][1]

    report = await _prune(client, conn, paths, cfg)

    assert [name for name, _ in client.calls if name in ("get_dialogs", "get_entity")] == []
    assert sorted(report.chats_done) == sorted([ARG_ID, OTHER_ID])
    assert (report.removed, report.warnings) == (1, [])
    assert {ARG_ID, OTHER_ID} <= client.resolved


async def test_a_stored_access_hash_of_another_account_does_not_address_the_chat(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """An access hash is per account: seeding one the account does not own addresses the peer as
    someone else's, Telegram refuses the request, and the chat costs its turn with nothing
    removed — it is never read as a hundred deletions."""
    client = _client(messages={ARG_ID: _talk(101, 102)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    conn.execute("UPDATE chat_access SET access_hash = 7 WHERE chat_id = ?", (ARG_ID,))
    del client.messages[ARG_ID][1]

    report = await _prune(client, conn, paths, cfg)

    assert report.removed == 0 and report.chats_remaining == [ARG_ID]
    assert _texts(conn, ARG_ID) == {101: "m101", 102: "m102"}


async def test_the_sweep_caps_the_flood_sleep_before_the_warm_up_asks_anything(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The warm-up is a Telegram request like any other, and it went out first.

    With the cap applied only inside the per-chat loop, a client still carrying the configured
    120-second ``flood_sleep_threshold`` would sleep a sub-threshold flood wait on ``get_dialogs``
    out in full — far past the whole budget — before the sweep had asked its first question.
    """
    client = _client(messages={ARG_ID: _talk(101, 102)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    _forget_access_hashes(conn)
    listed = client.get_dialogs
    seen: list[float] = []

    async def watched(*args: Any, **kwargs: Any) -> list[Any]:
        seen.append(client.flood_sleep_threshold)
        return await listed(*args, **kwargs)

    monkeypatch.setattr(client, "get_dialogs", watched)
    await _prune(client, conn, paths, cfg, SyncBudget(5))

    assert seen == [5], "the budget bounds the warm-up too, not only the sweep behind it"


async def test_a_chat_the_account_cannot_resolve_costs_that_chat_its_turn(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A plain ``ValueError`` is not an ``RPCError``, so nothing caught it and the first chat the
    account has left ended the whole sweep as a traceback out of `grepogram prune-deleted`."""
    client = _client(messages={ARG_ID: _talk(101, 102)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    gone = -1000000000999
    db.upsert_chat(conn, ChatRow(id=gone, type="supergroup", title="Left", source_id="chat:@left"))
    db.upsert_messages(conn, [MessageRow(chat_id=gone, msg_id=7, date=1)])
    del client.messages[ARG_ID][1]

    report = await _prune(client, conn, paths, cfg)

    assert report.chats_remaining == [gone]
    assert report.chats_done == [ARG_ID]
    assert report.warnings == [f"chat {gone} (Left): Could not find the input entity for {gone}"]
    assert report.removed == 1, "the chats it could resolve were still swept"
    assert db.get_message(conn, gone, 7) is not None, "and the one it could not kept its rows"


async def test_a_session_revoked_mid_sweep_stops_it_with_the_auth_hint(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Every ``UnauthorizedError`` is an ``RPCError``, so the per-chat handler read a revoked
    session as one chat that could not be swept and carried on asking with a dead key, chat
    after chat, ending in a wall of warnings and an exit code of zero.

    ``_sync_chats`` re-raises it ahead of its own ``RPCError`` handler for exactly this reason:
    only a raised one reaches ``tg.connected``'s ``wrap_auth_errors``, which is what turns it
    into an ``AuthRequired`` carrying the ``grepogram auth`` hint.
    """
    client = _client(messages={ARG_ID: _talk(101, 102)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    client.failures[ARG_ID] = errors.AuthKeyUnregisteredError(request=None)

    with pytest.raises(tg.AuthRequired):
        await _prune(client, conn, paths, cfg)


@pytest.mark.parametrize("at", ["dialogs", "username", "channel"])
async def test_the_warm_up_reraises_a_revoked_session_and_swallows_the_rest(
    at: str, conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The warm-up is worth failing a pass for in one case only.

    A chat it cannot resolve is left to the caller's per-chat handler — that is the whole of its
    contract — but a session Telegram has revoked resolves nothing at all, ever, and every one of
    its handlers caught ``RPCError``, of which every ``UnauthorizedError`` is one. The pass behind
    it then reported every chat as unresolvable and exited 0. The re-raise has to lead each
    handler, the ``@handle`` route included.
    """
    client = _client()
    chats = [ChatRow(id=DISC_ID, type="supergroup", title="News chat", discussion_of=NEWS_ID)]
    if at == "username":
        chats = [ChatRow(id=OTHER_ID, type="channel", title="Other news", username="other_news")]
    revoked = errors.AuthKeyUnregisteredError(request=None)
    other: Exception = errors.ChannelPrivateError(request=None)

    def arm(error: Exception) -> None:
        if at == "channel":
            client.responses[functions.channels.GetFullChannelRequest] = error
            return
        if at == "username":
            client.entity_errors["other_news"] = error
            return

        async def raising(*_: Any, **__: Any) -> list[Any]:
            raise error

        monkeypatch.setattr(client, "get_dialogs", raising)

    arm(revoked)
    with pytest.raises(tg.AuthRequired):
        async with tg.connected(client):
            await accounts.warm_peer_cache(client, chats, conn, DEFAULT_ACCOUNT)

    arm(other)
    async with tg.connected(client):
        # anything else is still swallowed: the chat is left to the caller's per-chat handler
        await accounts.warm_peer_cache(client, chats, conn, DEFAULT_ACCOUNT)


async def test_the_sweep_resolves_a_public_chat_the_dialog_list_never_lists(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A channel followed without joining has no dialog at all, so the dialog list cannot warm it.

    A sync never notices, because it reaches such a chat through the ``@name`` its source
    names — and that handle is stored on the row as ``chats.username``. Warming from the dialog
    list alone left ``prune-deleted`` and ``extract`` failing their by-id requests for exactly
    the chats the warm-up was added for.
    """
    client = _client(
        entities=[DISC, OTHER],
        messages={
            OTHER_ID: [tl.channel_post(OTHER_ID, 1, "post 1"), tl.channel_post(OTHER_ID, 2, "gone")]
        },
    )
    cfg = _cfg(Source(chat="@other_news"))
    await _run(client, conn, paths, cfg)
    stored = db.get_chat(conn, OTHER_ID)
    assert stored is not None and stored.username == "other_news"
    assert OTHER_ID not in {dialog.id for dialog in client.dialogs}, "and never a dialog"
    _forget_access_hashes(conn)
    client.calls.clear()
    del client.messages[OTHER_ID][1]

    report = await _prune(client, conn, paths, cfg)

    assert ("get_entity", {"key": "other_news"}) in client.calls
    assert report.chats_done == [OTHER_ID]
    assert (report.removed, report.warnings) == (1, [])
    assert _texts(conn, OTHER_ID) == {1: "post 1"}


async def test_the_warm_up_resolves_a_channel_before_asking_it_for_its_discussion_group(
    conn: sqlite3.Connection,
) -> None:
    """``GetFullChannelRequest`` names the channel, so a channel outside the dialog list cannot
    be asked about either — and the group hanging off it stays unresolvable with it.

    The handle pass therefore runs over the whole list before the first group is asked for, which
    is what makes the second route work for a channel the account follows without joining.
    """
    group = make_channel(205, "Other news chat", megagroup=True)
    group_id = -1000000000205

    def full(request: Any) -> tl_messages.ChatFull:
        if int(request.channel) not in client.resolved:
            raise ValueError(f"Could not find the input entity for {request.channel!r}")
        return _full_channel(group_id, chats=[OTHER, group])

    client = _client(
        entities=[DISC, OTHER, group],
        responses={functions.channels.GetFullChannelRequest: full},
    )
    client.forget_entities()
    chats = [
        ChatRow(id=group_id, type="supergroup", title="Other news chat", discussion_of=OTHER_ID),
        ChatRow(id=OTHER_ID, type="channel", title="Other news", username="other_news"),
    ]

    async with tg.connected(client):
        await accounts.warm_peer_cache(client, chats, conn, DEFAULT_ACCOUNT)

    assert {OTHER_ID, group_id} <= client.resolved


async def test_an_imported_or_unavailable_chat_is_never_asked_about(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Neither can answer for its own history — an import never came from Telegram at all — and
    an empty answer for such a chat would drop every message it holds."""
    client = _client(messages={ARG_ID: _talk(101, 102)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    db.upsert_chat(conn, ChatRow(id=ALICE_ID, type="user", source_id="import:alice"))
    db.upsert_messages(conn, [MessageRow(chat_id=ALICE_ID, msg_id=7, date=1)])
    db.upsert_chat(conn, ChatRow(id=GEORGIA_ID, type="supergroup", unavailable=True))
    db.upsert_messages(conn, [MessageRow(chat_id=GEORGIA_ID, msg_id=8, date=1)])
    client.calls.clear()

    report = await _prune(client, conn, paths, cfg)

    assert _swept(client) == [ARG_ID]
    assert report.chats_done == [ARG_ID]
    assert db.get_message(conn, ALICE_ID, 7) is not None
    assert db.get_message(conn, GEORGIA_ID, 8) is not None


async def test_a_comment_whose_post_is_gone_is_dropped_without_a_rebuild(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The pair names a channel and a post, and this index holds neither for ever: a channel it
    never stored, or one whose post has gone since. The comment still goes."""
    client = _client(messages={ARG_ID: _talk(101, 102, 103)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    db.upsert_chat(conn, ChatRow(id=GEORGIA_ID, type="channel"))
    with db.transaction(conn):
        conn.execute(
            "UPDATE messages SET comment_of_chat_id = ?, comment_of_msg_id = 5 "
            "WHERE chat_id = ? AND msg_id = 102",
            (GEORGIA_ID, ARG_ID),
        )
        conn.execute(
            "UPDATE messages SET comment_of_chat_id = ?, comment_of_msg_id = 5 "
            "WHERE chat_id = ? AND msg_id = 103",
            (NEWS_ID, ARG_ID),
        )

    client.messages[ARG_ID] = [m for m in client.messages[ARG_ID] if m.id == 101]
    report = await _prune(client, conn, paths, cfg)

    assert report.removed == 2
    assert _texts(conn, ARG_ID) == {101: "m101"}


async def test_a_held_sync_lock_stops_the_sweep(conn: sqlite3.Connection, paths: Paths) -> None:
    """The sweep deletes messages and writes index rows, so it holds the lock a sync holds —
    ``db.Connection``'s own lock only serialises threads within one process."""
    client = _client(messages={ARG_ID: _talk(101)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    with SyncLock(paths), pytest.raises(SyncInProgress):
        await _prune(client, conn, paths, cfg)


async def test_a_sweep_with_no_budget_left_asks_about_nothing(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(messages={ARG_ID: _talk(101, 102)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    client.calls.clear()
    budget = SyncBudget()
    budget.cancel()

    report = await _prune(client, conn, paths, cfg, budget)

    assert _swept(client) == []
    assert (report.removed, report.checked) == (0, 0)
    assert report.chats_remaining == [ARG_ID]


async def test_since_skips_older_history_on_the_first_run_only(conn: sqlite3.Connection) -> None:
    client = _client(
        messages={
            ALICE_ID: [
                tl.message(
                    ALICE_ID, 1, "old", sender=1, date=dt.datetime(2024, 12, 31, tzinfo=dt.UTC)
                ),
                tl.message(
                    ALICE_ID, 2, "new", sender=1, date=dt.datetime(2025, 1, 2, tzinfo=dt.UTC)
                ),
            ]
        }
    )
    source = Source(chat="@alice", since="2025-01-01")
    chat = db.upsert_chat(conn, ChatRow(id=ALICE_ID, type="user"))
    first = await sync.sync_chat(client, conn, chat, source, SyncBudget())
    assert _texts(conn, ALICE_ID) == {2: "new"}
    assert _fetch_calls(client, ALICE_ID)[0]["offset_date"] == dt.datetime(
        2025, 1, 1, tzinfo=dt.UTC
    )
    client.messages[ALICE_ID].append(
        tl.message(ALICE_ID, 3, "newer", sender=1, date=dt.datetime(2025, 1, 3, tzinfo=dt.UTC))
    )
    await sync.sync_chat(client, conn, first.chat, source, SyncBudget())
    incremental = [c for c in _fetch_calls(client, ALICE_ID) if c["reverse"]]
    assert incremental[1]["offset_date"] is None
    assert incremental[1]["min_id"] == 2
    assert _texts(conn, ALICE_ID) == {2: "new", 3: "newer"}


async def test_since_keeps_a_message_stamped_at_its_very_midnight(
    conn: sqlite3.Connection,
) -> None:
    """``since`` is passed as that day's UTC midnight and the bound is inclusive there.

    Telethon 1.44 hands ``offset_date`` to ``GetHistoryRequest`` untouched and filters no message
    by date of its own (``_MessagesIter._init``, ``_message_in_range``), so a reversed chunk is
    the complement of the server's exclusive "before this date" cut. The *id* offset is the one
    ``_init`` compensates by hand to stay exclusive under ``reverse`` (``offset_id += 1``), which
    is what shows an uncompensated reversed bound keeps its boundary.
    """
    client = _client(
        messages={
            ALICE_ID: [
                tl.message(
                    ALICE_ID,
                    1,
                    "a second too early",
                    sender=1,
                    date=dt.datetime(2024, 12, 31, 23, 59, 59, tzinfo=dt.UTC),
                ),
                tl.message(
                    ALICE_ID, 2, "midnight", sender=1, date=dt.datetime(2025, 1, 1, tzinfo=dt.UTC)
                ),
            ]
        }
    )
    source = Source(chat="@alice", since="2025-01-01")
    chat = db.upsert_chat(conn, ChatRow(id=ALICE_ID, type="user"))
    await sync.sync_chat(client, conn, chat, source, SyncBudget())
    assert _texts(conn, ALICE_ID) == {2: "midnight"}


async def test_bad_since_is_a_config_error(conn: sqlite3.Connection) -> None:
    chat = db.upsert_chat(conn, ChatRow(id=ALICE_ID, type="user"))
    with pytest.raises(ConfigError, match="since must be an ISO date"):
        await sync.sync_chat(_client(), conn, chat, Source(chat="@alice", since="x"), SyncBudget())


async def test_budget_expiry_stops_after_the_current_batch(conn: sqlite3.Connection) -> None:
    client = _client(
        messages={ARG_ID: [tl.message(ARG_ID, i, f"m{i}", sender=1) for i in range(1, 1201)]}
    )
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    partial = await sync.sync_chat(
        client, conn, chat, ARG_SOURCE, SyncBudget(10, clock=_clock(0, 100))
    )
    assert not partial.complete
    assert partial.new == sync.BATCH_SIZE
    assert len(partial.new_msg_ids) == sync.BATCH_SIZE
    assert partial.chat.last_msg_id == sync.BATCH_SIZE
    assert partial.chat.last_sync_at is None
    assert db.message_counts(conn) == {ARG_ID: sync.BATCH_SIZE}
    resumed = await sync.sync_chat(client, conn, partial.chat, ARG_SOURCE, SyncBudget())
    assert resumed.complete
    assert resumed.new == 700
    assert resumed.chat.last_msg_id == 1200
    assert resumed.chat.last_sync_at is not None
    assert db.message_counts(conn) == {ARG_ID: 1200}
    incremental = [c for c in _fetch_calls(client, ARG_ID) if c["reverse"]]
    assert [c["min_id"] for c in incremental] == [0, sync.BATCH_SIZE]


def test_a_message_allowance_is_counted_apart_from_the_clock() -> None:
    budget = SyncBudget(messages=3)
    assert (budget.messages_left, budget.exhausted, budget.halted) == (3, False, False)
    budget.spend(2)
    budget.spend(-5)  # nothing negative is ever counted
    assert budget.messages_left == 1 and not budget.halted
    budget.spend(4)
    assert (budget.messages_left, budget.exhausted, budget.halted) == (0, True, True)
    assert not budget.expired, "indexing and embedding are paced by the clock alone"
    assert SyncBudget().messages_left is None and not SyncBudget().exhausted
    with pytest.raises(ValueError, match="negative"):
        SyncBudget(messages=-1)


async def test_a_message_allowance_stops_the_fetch_at_its_cap_and_the_next_run_resumes(
    conn: sqlite3.Connection,
) -> None:
    client = _client(
        messages={ARG_ID: [tl.message(ARG_ID, i, f"m{i}", sender=1) for i in range(1, 8)]}
    )
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    budget = SyncBudget(messages=3)
    partial = await sync.sync_chat(client, conn, chat, ARG_SOURCE, budget)
    assert not partial.complete and partial.new == 3 and budget.spent == 3
    assert partial.chat.last_msg_id == 3 and partial.chat.last_sync_at is None
    assert db.message_counts(conn) == {ARG_ID: 3}
    resumed = await sync.sync_chat(client, conn, partial.chat, ARG_SOURCE, SyncBudget(messages=10))
    assert resumed.complete and resumed.new == 4
    assert resumed.chat.last_msg_id == 7 and resumed.chat.last_sync_at is not None


async def test_a_spent_message_allowance_leaves_the_next_chats_for_later(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(
        messages={
            ARG_ID: [tl.message(ARG_ID, 1, "a1", sender=1)],
            ALICE_ID: [tl.message(ALICE_ID, i, f"b{i}", sender=1) for i in range(1, 6)],
        }
    )
    budget = SyncBudget(messages=3)
    report = await sync.sync_all(
        {DEFAULT_ACCOUNT: client}, conn, _cfg(ARG_SOURCE, ALICE_SOURCE), paths, budget
    )
    # whichever chat goes first, the run stores three messages and leaves Alice's unfinished
    assert report.new == 3 and budget.exhausted
    assert ALICE_ID in report.chats_remaining
    assert sum(db.message_counts(conn).values()) == 3


async def test_private_chat_is_marked_unavailable_and_recovers(conn: sqlite3.Connection) -> None:
    client = _client(
        messages={ARG_ID: [tl.message(ARG_ID, 1, "m1", sender=1)]},
        failures={ARG_ID: errors.ChannelPrivateError(request=None)},
    )
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    synced = await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget())
    assert synced.unavailable
    assert synced.chat.unavailable
    assert synced.new_msg_ids == []
    assert db.message_counts(conn) == {}
    client.failures.clear()
    recovered = await sync.sync_chat(client, conn, synced.chat, ARG_SOURCE, SyncBudget())
    assert not recovered.unavailable
    assert not recovered.chat.unavailable
    assert _texts(conn, ARG_ID) == {1: "m1"}


@pytest.mark.parametrize(
    "error",
    [
        errors.ChannelPrivateError(request=None),
        errors.ChatAdminRequiredError(request=None),
        errors.ChannelInvalidError(request=None),
        errors.ChatForbiddenError(request=None),
    ],
)
async def test_every_unavailable_error_marks_the_chat(
    conn: sqlite3.Connection, error: Exception
) -> None:
    client = _client(failures={ARG_ID: error})
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    synced = await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget())
    assert synced.unavailable
    assert _arg_chat(conn).unavailable


async def test_flood_wait_propagates_after_committing_the_batch(conn: sqlite3.Connection) -> None:
    client = _client(failures={ARG_ID: errors.FloodWaitError(request=None, capture=3600)})
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    with pytest.raises(errors.FloodWaitError):
        await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget())
    assert not _arg_chat(conn).unavailable


@pytest.mark.parametrize(
    "error",
    [
        errors.FloodWaitError(request=None, capture=3600),
        errors.AuthKeyUnregisteredError(request=None),
    ],
    ids=["flood-wait", "auth-key-unregistered"],
)
async def test_mid_stream_failure_keeps_the_committed_batches(
    conn: sqlite3.Connection, error: Exception
) -> None:
    client = _client(
        messages={ARG_ID: [tl.message(ARG_ID, i, f"m{i}", sender=1) for i in range(1, 1201)]},
        failures={ARG_ID: (700, error)},
    )
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    with pytest.raises(type(error)):
        await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget())
    assert db.message_counts(conn) == {ARG_ID: sync.BATCH_SIZE}
    stored = _arg_chat(conn)
    assert stored.last_msg_id == sync.BATCH_SIZE
    assert stored.last_sync_at is None
    client.failures.clear()
    resumed = await sync.sync_chat(client, conn, stored, ARG_SOURCE, SyncBudget())
    assert resumed.new == 700 and resumed.complete
    assert db.message_counts(conn) == {ARG_ID: 1200}
    incremental = [c for c in _fetch_calls(client, ARG_ID) if c["reverse"]]
    assert [c["min_id"] for c in incremental] == [0, sync.BATCH_SIZE]


async def test_service_message_alone_advances_progress_without_rows(
    conn: sqlite3.Connection,
) -> None:
    client = _client(messages={ARG_ID: [tl.message(ARG_ID, 1, "hi", sender=1)]})
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    first = await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget())
    client.messages[ARG_ID].append(tl.service_message(ARG_ID, 2))
    second = await sync.sync_chat(client, conn, first.chat, ARG_SOURCE, SyncBudget())
    assert second.complete and second.new == 0 and second.new_msg_ids == []
    assert second.chat.last_msg_id == 2
    assert _texts(conn, ARG_ID) == {1: "hi"}


async def test_forward_origins_bound_by_the_client_are_named_and_stored(
    conn: sqlite3.Connection,
) -> None:
    forwarded = tl.forwarded_message(ARG_ID, 1, "fwd", origin=2)
    forwarded._forward = SimpleNamespace(sender=BOB, chat=None)  # what Telethon binds
    client = _client(messages={ARG_ID: [forwarded]})
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget())
    row = db.get_message(conn, ARG_ID, 1)
    assert row is not None and row.fwd_from == "Bob"
    assert conn.execute("SELECT display_name FROM users WHERE id = 2").fetchone()[0] == "Bob"


# --- channel comments ------------------------------------------------------------------------


async def test_comments_are_stored_under_the_discussion_chat(conn: sqlite3.Connection) -> None:
    client = _news_client()
    news = db.upsert_chat(
        conn, ChatRow(id=NEWS_ID, type="channel", title="News", source_id=NEWS_SOURCE.id)
    )
    synced = await sync.sync_chat(client, conn, news, NEWS_SOURCE, SyncBudget())
    assert synced.new == 3
    assert synced.complete
    assert synced.chat.last_msg_id == 3
    discussion = db.get_chat(conn, DISC_ID)
    assert discussion is not None
    assert discussion.discussion_of == NEWS_ID
    assert discussion.source_id == NEWS_SOURCE.id
    assert discussion.type == "supergroup"
    assert discussion.title == "News chat"
    assert synced.discussion is not None
    assert synced.discussion.chat == discussion
    assert synced.discussion.new == 3
    comments = {m.msg_id: m for m in db.get_messages(conn, DISC_ID)}
    assert {k: v.text for k, v in comments.items()} == {
        1: "comment one",
        2: "reply",
        9: "late comment",
    }
    assert {k: v.comment_of_msg_id for k, v in comments.items()} == {1: 1, 2: 1, 9: 3}
    assert {v.comment_of_chat_id for v in comments.values()} == {NEWS_ID}
    assert {v.topic_id for v in comments.values()} == {None}
    assert comments[1].reply_to_msg_id == 7
    assert comments[2].reply_to_msg_id == 1
    assert comments[1].from_name == "Alice Liddell"
    assert set(synced.discussion.new_msg_ids) == {m.id for m in comments.values()}
    assert isinstance(client.requests[0], functions.channels.GetFullChannelRequest)
    threads = [c["reply_to"] for c in _fetch_calls(client, NEWS_ID) if c["reply_to"] is not None]
    assert threads == [1, 3]


async def test_comment_with_the_same_id_as_a_post_does_not_overwrite_it(
    conn: sqlite3.Connection,
) -> None:
    client = _news_client()
    news = db.upsert_chat(conn, ChatRow(id=NEWS_ID, type="channel", source_id=NEWS_SOURCE.id))
    await sync.sync_chat(client, conn, news, NEWS_SOURCE, SyncBudget())
    post = db.get_message(conn, NEWS_ID, 1)
    comment = db.get_message(conn, DISC_ID, 1)
    assert post is not None and comment is not None
    assert post.text == "post 1"
    assert comment.text == "comment one"
    assert post.id != comment.id
    assert (post.chat_id, post.msg_id) != (comment.chat_id, comment.msg_id)
    assert db.message_counts(conn) == {NEWS_ID: 3, DISC_ID: 3}


async def test_channel_without_discussion_group_stores_posts_only(conn: sqlite3.Connection) -> None:
    client = _news_client(linked=None)
    news = db.upsert_chat(conn, ChatRow(id=NEWS_ID, type="channel", source_id=NEWS_SOURCE.id))
    synced = await sync.sync_chat(client, conn, news, NEWS_SOURCE, SyncBudget())
    assert synced.discussion is None
    assert db.get_chat(conn, DISC_ID) is None
    assert _texts(conn, NEWS_ID) == {1: "post 1", 2: "post 2", 3: "post 3"}
    assert all(c["reply_to"] is None for c in _fetch_calls(client, NEWS_ID))


async def test_a_channel_that_lost_its_discussion_group_stops_carrying_its_comments(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """``GetFullChannelRequest`` answers a channel without a linked group with
    ``linked_chat_id = None``, and the stored link has to go with it: the group's messages stay
    what they are, they just stop being this channel's comments."""
    client = _news_client()
    cfg = _cfg(NEWS_SOURCE)
    await _run(client, conn, paths, cfg)
    assert _thread_texts(conn, NEWS_ID) == {
        1: ["post 1", "comment one", "reply"],
        3: ["post 3", "late comment"],
    }
    client.responses[functions.channels.GetFullChannelRequest] = _full_channel(None)
    report = await _run(client, conn, paths, cfg)
    assert report.warnings == []
    unlinked = db.get_chat(conn, DISC_ID)
    assert unlinked is not None and unlinked.discussion_of is None
    assert db.get_discussion_chat(conn, NEWS_ID) is None
    assert _thread_texts(conn, NEWS_ID) == {}
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1"]
    assert _texts(conn, DISC_ID) == {1: "comment one", 2: "reply", 9: "late comment"}
    assert db.unindexed_message_ids(conn, NEWS_ID) == []


async def test_a_replaced_discussion_group_hands_the_comments_over(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A channel given another discussion group indexes the new one and drops the old link,
    keeping every message both groups hold."""
    client = _news_client(entities=[DISC, DISC2])
    cfg = _cfg(NEWS_SOURCE)
    await _run(client, conn, paths, cfg)
    client.responses[functions.channels.GetFullChannelRequest] = _full_channel(
        202, chats=[NEWS, DISC2]
    )
    client.messages[NEWS_ID] = _posts(1, 0, 0)
    client.comments = {(NEWS_ID, 1): [tl.message(DISC2_ID, 4, "fresh comment", sender=1)]}
    report = await _run(client, conn, paths, cfg)
    assert report.warnings == []
    linked = db.get_discussion_chat(conn, NEWS_ID)
    assert linked is not None and linked.id == DISC2_ID
    old = db.get_chat(conn, DISC_ID)
    assert old is not None and old.discussion_of is None
    assert _texts(conn, DISC_ID) == {1: "comment one", 2: "reply", 9: "late comment"}
    assert _texts(conn, DISC2_ID) == {4: "fresh comment"}
    assert _thread_texts(conn, NEWS_ID) == {1: ["post 1", "fresh comment"]}
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1", "fresh comment"]


async def test_a_group_two_channels_pointed_at_belongs_to_the_last_one(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Telegram links a group to one channel at a time, and so does the index: the channel that
    lost it has its posts rebuilt without the comments that are now another channel's."""
    client = _news_client(entities=[DISC, OTHER])
    cfg = _cfg(NEWS_SOURCE)
    await _run(client, conn, paths, cfg)
    other = db.upsert_chat(
        conn, ChatRow(id=OTHER_ID, type="channel", title="Other", source_id="chat:@other_news")
    )
    linked = await sync.link_discussion_chat(client, conn, other, DEFAULT_ACCOUNT)
    assert linked is not None and linked.id == DISC_ID
    assert db.get_discussion_chat(conn, OTHER_ID) == linked
    assert db.get_discussion_chat(conn, NEWS_ID) is None
    news = db.get_chat(conn, NEWS_ID)
    assert news is not None
    flagged = db.get_messages_by_ids(conn, db.unindexed_message_ids(conn, NEWS_ID))
    assert [post.msg_id for post in flagged] == [1, 3]  # the posts that held the comments
    await sync.index_pending(conn, cfg, news)
    assert _thread_texts(conn, NEWS_ID) == {}
    assert _texts(conn, DISC_ID) == {1: "comment one", 2: "reply", 9: "late comment"}


async def test_a_handed_over_group_gives_the_new_channel_none_of_the_old_comments(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Post ids start at 1 in every channel, so the channel taking a group over must inherit
    nothing that hung under the ids of the channel that lost it: its own post 1 is not the post 1
    they commented on. The comments themselves stay what they are — the group's messages, in the
    windows they were already in, searchable through them the moment the handover commits."""
    client = _news_client(entities=[DISC, OTHER])
    cfg = _cfg(NEWS_SOURCE)
    await _run(client, conn, paths, cfg)
    assert _thread_texts(conn, NEWS_ID) == {
        1: ["post 1", "comment one", "reply"],
        3: ["post 3", "late comment"],
    }
    other_source = Source(chat="@other_news", comments=True)
    other = db.upsert_chat(
        conn,
        ChatRow(
            id=OTHER_ID,
            type="channel",
            title="Other",
            username="other_news",
            source_id=other_source.id,
        ),
    )
    db.upsert_messages(
        conn, [MessageRow(chat_id=OTHER_ID, msg_id=1, date=1_700_000_000, text="other post 1")]
    )
    assert await sync.link_discussion_chat(client, conn, other, DEFAULT_ACCOUNT) is not None
    moved = _cfg(NEWS_SOURCE, other_source)
    await sync.index_pending(conn, moved, other)
    assert _thread_texts(conn, OTHER_ID) == {}
    assert [v.text for v in search.thread(conn, OTHER_ID, 1)] == ["other post 1"]
    assert _texts(conn, DISC_ID) == {1: "comment one", 2: "reply", 9: "late comment"}
    assert {m.comment_of_chat_id for m in db.get_messages(conn, DISC_ID)} == {None}
    assert {m.comment_of_msg_id for m in db.get_messages(conn, DISC_ID)} == {None}
    assert db.unindexed_message_ids(conn, DISC_ID) == []
    hits = search.lexical_units(conn, "comment", Filters(), 5)
    assert {u.chat_id for u in db.get_units_by_ids(conn, [m.unit_id for m in hits])} == {DISC_ID}
    assert [v.text for v in search.context(conn, DISC_ID, 2, before=1, after=1)] == [
        "comment one",
        "reply",
        "late comment",
    ]  # no longer bounded by the post it commented on: the group's own neighbours


def _fake_vectors(conn: sqlite3.Connection, chat_id: int) -> None:
    """A vector row for every unit of a chat, so a cleanup that misses them is visible."""
    db.ensure_vec_table(conn, 4)
    for unit in db.get_units(conn, chat_id):
        conn.execute(
            "INSERT INTO unit_vec(rowid, chat_id, date_start, embedding) VALUES (?, ?, 1, ?)",
            (unit.id, chat_id, sqlite_vec.serialize_float32([1.0, 0.0, 0.0, 0.0])),
        )


def _index_orphans(conn: sqlite3.Connection) -> list[int]:
    """``unit_fts`` and ``unit_vec`` rowids no ``units`` row backs any more."""
    tables = ["unit_fts"] + (["unit_vec"] if db.has_vec_table(conn) else [])
    return [
        int(row[0])
        for table in tables
        for row in conn.execute(
            f"SELECT rowid FROM {table} WHERE rowid NOT IN (SELECT id FROM units)"
        )
    ]


async def test_a_forum_discussion_group_stores_comments_and_topics_side_by_side(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A discussion group can be a forum, and then ``topic_id`` and the comment relation are two
    different things about the same row: topic 3 of the group and post 3 of the channel are the
    same number out of different id spaces."""
    client = _forum_discussion_client()
    cfg = _cfg(NEWS_SOURCE, Source(chat="@forum_chat"))
    await _run(client, conn, paths, cfg)
    group = db.get_chat(conn, FORUM_DISC_ID)
    assert group is not None and group.is_forum and group.discussion_of == NEWS_ID
    stored = {m.msg_id: m for m in db.get_messages(conn, FORUM_DISC_ID)}
    assert {i: m.comment_of_msg_id for i, m in stored.items()} == {
        1: 1,
        2: 1,
        3: None,
        4: None,
        9: 3,
    }
    assert {i: m.topic_id for i, m in stored.items()} == {1: None, 2: None, 3: 3, 4: 3, 9: None}
    assert db.stored_comment_post_ids(conn, FORUM_DISC_ID, NEWS_ID) == [1, 3]
    assert _thread_texts(conn, NEWS_ID) == {
        1: ["post 1", "comment one", "reply"],
        3: ["post 3", "late comment"],
    }
    assert _forum_state(conn) == {"topics": {3: 3, 4: 3}, "windows": [(3, (3, 4))]}


async def test_an_unlink_leaves_the_forum_topics_of_the_group_alone(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The channel loses the group: its comments stop being comments, and the group's own topic
    numbered like one of the channel's posts keeps every message, its topic and its window."""
    client = _forum_discussion_client()
    cfg = _cfg(NEWS_SOURCE, Source(chat="@forum_chat"))
    await _run(client, conn, paths, cfg)
    before = _forum_state(conn)
    news = db.get_chat(conn, NEWS_ID)
    assert news is not None
    client.responses[functions.channels.GetFullChannelRequest] = _full_channel(None)
    assert await sync.link_discussion_chat(client, conn, news, DEFAULT_ACCOUNT) is None
    assert db.get_discussion_chat(conn, NEWS_ID) is None
    assert _forum_state(conn) == before
    assert db.stored_comment_post_ids(conn, FORUM_DISC_ID, NEWS_ID) == []
    assert db.unindexed_message_ids(conn, FORUM_DISC_ID) == []
    assert _texts(conn, FORUM_DISC_ID) == {
        1: "comment one",
        2: "reply",
        3: "topic three opens",
        4: "still in topic three",
        9: "late comment",
    }
    assert [v.text for v in search.thread(conn, NEWS_ID, 3)] == ["post 3"]
    assert _found(conn, "topic") == {FORUM_DISC_ID}


async def test_a_handover_leaves_the_forum_topics_of_the_group_alone(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Another channel takes the group over. Its own post 3 must inherit neither the comments of
    the channel that lost it nor the group's forum topic 3, which was never a comment at all."""
    client = _forum_discussion_client()
    client.entities[FORUM_DISC_ID] = FORUM_DISC
    cfg = _cfg(NEWS_SOURCE, Source(chat="@forum_chat"))
    await _run(client, conn, paths, cfg)
    before = _forum_state(conn)
    other_source = Source(chat="@other_news", comments=True)
    other = db.upsert_chat(
        conn,
        ChatRow(
            id=OTHER_ID,
            type="channel",
            title="Other",
            username="other_news",
            source_id=other_source.id,
        ),
    )
    db.upsert_messages(
        conn, [MessageRow(chat_id=OTHER_ID, msg_id=3, date=1_700_000_000, text="other post 3")]
    )
    linked = await sync.link_discussion_chat(client, conn, other, DEFAULT_ACCOUNT)
    assert linked is not None and linked.id == FORUM_DISC_ID
    assert _forum_state(conn) == before
    assert db.stored_comment_post_ids(conn, FORUM_DISC_ID, NEWS_ID) == []
    assert db.stored_comment_post_ids(conn, FORUM_DISC_ID, OTHER_ID) == []
    await sync.index_pending(conn, _cfg(NEWS_SOURCE, other_source), other)
    assert _thread_texts(conn, OTHER_ID) == {}
    assert [v.text for v in search.thread(conn, OTHER_ID, 3)] == ["other post 3"]


async def test_deleting_the_channel_leaves_the_forum_topics_of_its_group_alone(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """``sources rm`` of the channel deletes it and unlinks the group. The group's forum topic
    numbered like one of the deleted channel's posts is untouched, and its cleared comments are
    searchable right there — no sync in between."""
    client = _forum_discussion_client()
    cfg = _cfg(NEWS_SOURCE, Source(chat="@forum_chat"))
    await _run(client, conn, paths, cfg)
    before = _forum_state(conn)
    removed = sources.remove_source(cfg, conn, sources.parse_target("@news"))
    assert removed.chat_ids == [NEWS_ID]
    assert db.get_chat(conn, NEWS_ID) is None
    group = db.get_chat(conn, FORUM_DISC_ID)
    assert group is not None and group.discussion_of is None
    assert _forum_state(conn) == before
    assert db.stored_comment_post_ids(conn, FORUM_DISC_ID, NEWS_ID) == []
    assert db.unindexed_message_ids(conn, FORUM_DISC_ID) == []
    assert _found(conn, "topic") == {FORUM_DISC_ID}
    assert _found(conn, "comment") == {FORUM_DISC_ID}


async def test_a_cleared_comment_is_searchable_before_any_later_sync(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Removing the channel unmaps the comments its group held. That must not take them out of
    the index even for a moment: nothing cut from a group's rows reads the comment relation, so
    every one of them stays in the window it was in and answers a message search immediately."""
    client = _discussion_client(DISC)
    cfg = _cfg(NEWS_SOURCE, Source(chat="@news_chat"))
    await _run(client, conn, paths, cfg)
    assert _found(conn, "comment") == {DISC_ID}
    sources.remove_source(cfg, conn, sources.parse_target("@news"))
    assert db.get_chat(conn, NEWS_ID) is None
    assert {m.comment_of_chat_id for m in db.get_messages(conn, DISC_ID)} == {None}
    assert db.unindexed_message_ids(conn, DISC_ID) == []
    assert _found(conn, "comment") == {DISC_ID}
    assert _found(conn, "late") == {DISC_ID}


async def test_a_group_deleted_after_an_unlink_leaves_no_thread_quoting_it(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Nothing inside a post thread names the group whose comments it carries — the link does,
    and an unlink is the end of it. So the threads go with the link rather than with the rebuild
    the flagged posts ask for: remove the group's source in between and the comments would sit
    in ``units``, ``unit_fts`` and ``unit_vec`` with nothing left to find them by."""
    client = _news_client()
    cfg = _cfg(NEWS_SOURCE)
    await _run(client, conn, paths, cfg)
    news = db.get_chat(conn, NEWS_ID)
    assert news is not None
    assert _thread_texts(conn, NEWS_ID) != {}
    _fake_vectors(conn, NEWS_ID)
    client.responses[functions.channels.GetFullChannelRequest] = _full_channel(None)
    assert await sync.link_discussion_chat(client, conn, news, DEFAULT_ACCOUNT) is None
    assert _thread_texts(conn, NEWS_ID) == {}
    db.delete_chat(conn, DISC_ID)
    assert _thread_texts(conn, NEWS_ID) == {}
    assert _index_orphans(conn) == []
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1"]
    assert db.get_chat(conn, DISC_ID) is None


async def test_a_group_deleted_after_a_handover_leaves_the_old_channel_clean(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The same for a group another channel takes over: the channel that lost it drops the
    threads it fed there and then, so deleting the group later — its source now belongs to the
    channel holding it — has nothing of it left anywhere."""
    client = _news_client(entities=[DISC, OTHER])
    cfg = _cfg(NEWS_SOURCE)
    await _run(client, conn, paths, cfg)
    other = db.upsert_chat(
        conn, ChatRow(id=OTHER_ID, type="channel", title="Other", source_id="chat:@other_news")
    )
    assert await sync.link_discussion_chat(client, conn, other, DEFAULT_ACCOUNT) is not None
    assert _thread_texts(conn, NEWS_ID) == {}
    db.delete_chat(conn, DISC_ID)
    assert _thread_texts(conn, NEWS_ID) == {}
    assert _index_orphans(conn) == []
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1"]
    flagged = db.get_messages_by_ids(conn, db.unindexed_message_ids(conn, NEWS_ID))
    assert [post.msg_id for post in flagged] == [1, 3]


async def test_an_unresolvable_new_group_still_drops_the_link_to_the_old_one(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Telegram names a group the account cannot resolve: the comments are off for the run, and
    the group the channel held until now stops being its own. It demonstrably is not any more,
    so leaving the link would keep its comments in the channel's threads and in ``search.thread``
    for as long as the new group stays unresolvable."""
    client = _news_client()
    cfg = _cfg(NEWS_SOURCE)
    await _run(client, conn, paths, cfg)
    assert _thread_texts(conn, NEWS_ID) == {
        1: ["post 1", "comment one", "reply"],
        3: ["post 3", "late comment"],
    }
    client.responses[functions.channels.GetFullChannelRequest] = _full_channel(202, chats=[NEWS])
    client.entity_errors[DISC2_ID] = errors.ChannelPrivateError(request=None)
    report = await _run(client, conn, paths, cfg)
    assert len(report.warnings) == 1
    assert "comments of channel" in report.warnings[0] and "unavailable" in report.warnings[0]
    assert db.get_discussion_chat(conn, NEWS_ID) is None
    old = db.get_chat(conn, DISC_ID)
    assert old is not None and old.discussion_of is None
    assert _thread_texts(conn, NEWS_ID) == {}
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1"]
    assert _texts(conn, DISC_ID) == {1: "comment one", 2: "reply", 9: "late comment"}


async def test_a_discussion_group_that_only_fails_to_resolve_keeps_its_link(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The very group the channel already holds, unreachable for one run — a permission blip —
    is not a group it lost: the link stays, the comments stay its own, and nothing is rebuilt."""
    client = _news_client()
    cfg = _cfg(NEWS_SOURCE)
    await _run(client, conn, paths, cfg)
    client.responses[functions.channels.GetFullChannelRequest] = _full_channel(201, chats=[NEWS])
    client.entity_errors[DISC_ID] = errors.ChannelPrivateError(request=None)
    report = await _run(client, conn, paths, cfg)
    assert len(report.warnings) == 1 and "comments of channel" in report.warnings[0]
    linked = db.get_discussion_chat(conn, NEWS_ID)
    assert linked is not None and linked.id == DISC_ID
    assert _thread_texts(conn, NEWS_ID) == {
        1: ["post 1", "comment one", "reply"],
        3: ["post 3", "late comment"],
    }
    assert db.unindexed_message_ids(conn, NEWS_ID) == []


async def test_a_handed_over_group_belongs_to_the_source_that_holds_it_now(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The group's ``source_id`` follows the link (`sources.discussion_source_id`): after it
    moves from one channel to another, removing the channel it left keeps it and removing the
    one holding it now takes its comments along."""
    client = _news_client(entities=[DISC, OTHER])
    cfg = _cfg(NEWS_SOURCE)
    await _run(client, conn, paths, cfg)
    group = db.get_chat(conn, DISC_ID)
    assert group is not None and group.source_id == NEWS_SOURCE.id
    other = db.upsert_chat(
        conn, ChatRow(id=OTHER_ID, type="channel", title="Other", source_id="chat:@other_news")
    )
    handed = await sync.link_discussion_chat(client, conn, other, DEFAULT_ACCOUNT)
    assert handed is not None and handed.id == DISC_ID
    assert handed.source_id == "chat:@other_news"
    moved = _cfg(NEWS_SOURCE, Source(chat="@other_news", comments=True))
    by_source = {
        s.source_id: sorted(c.id for c in s.chats) for s in sources.sources_status(moved, conn)
    }
    assert by_source == {
        NEWS_SOURCE.id: [NEWS_ID],
        "chat:@other_news": sorted([DISC_ID, OTHER_ID]),
    }
    left = sources.remove_source(moved, conn, sources.parse_target("@news"))
    assert left.chat_ids == [NEWS_ID]
    assert db.get_chat(conn, DISC_ID) is not None
    assert _texts(conn, DISC_ID) == {1: "comment one", 2: "reply", 9: "late comment"}
    gone = sources.remove_source(left.config, conn, sources.parse_target("@other_news"))
    assert sorted(gone.chat_ids) == sorted([DISC_ID, OTHER_ID])
    assert db.get_chat(conn, DISC_ID) is None
    assert db.get_messages(conn, DISC_ID) == []


def _imported_group(conn: sqlite3.Connection) -> ChatRow:
    """The channel's discussion group as a Telegram Desktop import left it: tagged
    ``import:<slug>``, ``unavailable``, and holding a row no Telegram id belongs to
    (:func:`grepogram.sources.import_chats`)."""
    stored = db.upsert_chat(
        conn,
        ChatRow(
            id=DISC_ID,
            type="supergroup",
            title="News chat",
            source_id="import:news-chat",
            unavailable=True,
        ),
    )
    db.upsert_messages(
        conn, [MessageRow(chat_id=DISC_ID, msg_id=1, date=1_700_000_000, text="imported comment")]
    )
    return stored


async def test_a_discussion_group_held_as_an_import_is_never_linked(
    conn: sqlite3.Connection,
) -> None:
    """The third writer of ``chats.source_id``, and the one nothing guarded: `db.upsert_chat`
    overwrites the column, so the link would replace ``import:news-chat`` with the channel's
    source and every rule keyed on that prefix would stop applying. The link is refused rather
    than only the tag kept — pointing ``discussion_of`` at the group would store live comments
    into a chat whose rows came out of an export and which no pass may re-fetch.

    A group the account was kicked from still comes back inside ``full.chats``, so nothing else
    here would ever fail on it: this is the shape the import feature exists for."""
    client = _news_client()
    _imported_group(conn)
    news = db.upsert_chat(
        conn, ChatRow(id=NEWS_ID, type="channel", title="News", source_id=NEWS_SOURCE.id)
    )
    with pytest.raises(sync.DiscussionUnavailable) as excinfo:
        await sync.link_discussion_chat(client, conn, news, DEFAULT_ACCOUNT)
    assert "grepogram sources rm import:news-chat" in str(excinfo.value)
    group = db.get_chat(conn, DISC_ID)
    assert group is not None and group.source_id == "import:news-chat"
    assert group.discussion_of is None and group.unavailable
    assert db.get_discussion_chat(conn, NEWS_ID) is None


async def test_a_channel_whose_group_is_an_import_syncs_its_posts_and_keeps_the_import(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The consequences of the refusal, end to end: the run reports why the comments are
    missing and syncs the posts without them, no live comment is stored under the imported
    chat, `sources rm` of the channel's own source leaves that chat and its history alone, and
    the ``import:`` handle both refusal messages tell the user to remove still resolves."""
    client = _news_client()
    _imported_group(conn)
    cfg = _cfg(NEWS_SOURCE)
    report = await _run(client, conn, paths, cfg)
    assert [w for w in report.warnings if "import:news-chat" in w] == report.warnings
    assert report.warnings != []
    assert _texts(conn, NEWS_ID) == {1: "post 1", 2: "post 2", 3: "post 3"}
    assert _texts(conn, DISC_ID) == {1: "imported comment"}
    removed = sources.remove_source(cfg, conn, sources.parse_target("@news"))
    assert removed.chat_ids == [NEWS_ID]
    group = db.get_chat(conn, DISC_ID)
    assert group is not None and group.source_id == "import:news-chat"
    assert _texts(conn, DISC_ID) == {1: "imported comment"}
    found = sources.find_source(removed.config, conn, sources.parse_target("import:news-chat"))
    assert found == "import:news-chat"


async def test_an_imported_group_a_channel_links_is_never_offered_for_pruning(
    conn: sqlite3.Connection,
) -> None:
    """The other consequence of the retag: a channel that came in through a folder would hand
    the group ``folder:News``, and `sources.prunable` offers a ``folder:`` chat the folder does
    not list — which is the whole imported history, for the one reason the tag exists."""
    client = _news_client()
    _imported_group(conn)
    news = db.upsert_chat(
        conn,
        ChatRow(id=NEWS_ID, type="channel", title="News", username="news", source_id="folder:News"),
    )
    with pytest.raises(sync.DiscussionUnavailable):
        await sync.link_discussion_chat(client, conn, news, DEFAULT_ACCOUNT)
    scan = sources.prunable(
        _cfg(Source(folder="News", comments=True)),
        conn,
        sources.FolderMembership(listed={"folder:News": {NEWS_ID}}, failed={}),
    )
    assert [candidate.chat.id for candidate in scan.prunable] == []


@pytest.mark.parametrize(
    "spelling", [str(DISC_ID), "@news_chat", "https://t.me/news_chat", "t.me/c/201"]
)
async def test_a_directly_configured_group_keeps_its_source_whatever_the_spelling(
    conn: sqlite3.Connection, spelling: str
) -> None:
    """``chat =`` takes an id, an ``@username`` and a ``t.me`` link alike, and a group covered by
    such an entry owns its rows under every one of them: the link must not overwrite its
    ``source_id`` with the channel's, which would empty the configured source and let
    ``sources rm`` of the channel delete the group."""
    client = _news_client(entities=[DISC])
    own = Source(chat=spelling)
    db.upsert_chat(
        conn,
        ChatRow(
            id=DISC_ID,
            type="supergroup",
            title="News chat",
            username="news_chat",
            source_id=own.id,
        ),
    )
    news = db.upsert_chat(
        conn, ChatRow(id=NEWS_ID, type="channel", title="News", source_id=NEWS_SOURCE.id)
    )
    linked = await sync.link_discussion_chat(client, conn, news, DEFAULT_ACCOUNT)
    assert linked is not None and linked.source_id == own.id
    cfg = _cfg(NEWS_SOURCE, own)
    by_source = {s.source_id: [c.id for c in s.chats] for s in sources.sources_status(cfg, conn)}
    assert by_source == {NEWS_SOURCE.id: [NEWS_ID], own.id: [DISC_ID]}
    removed = sources.remove_source(cfg, conn, sources.parse_target("@news_chat"))
    assert removed.source_id == own.id and removed.chat_ids == [DISC_ID]
    assert db.get_chat(conn, NEWS_ID) is not None


async def test_removing_a_group_that_is_its_own_source_takes_its_comments_off_the_channel(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The group's messages go with it, so the channel's post threads must not go on quoting
    them — in the units, in ``unit_fts`` and in the vectors. Nothing is left for a later run to
    repair: the channel may never be resolvable again."""
    client = _discussion_client(DISC)
    cfg = _cfg(NEWS_SOURCE, Source(chat="@news_chat"))
    await _run(client, conn, paths, cfg)
    assert _thread_texts(conn, NEWS_ID) == {
        1: ["post 1", "comment one", "reply"],
        3: ["post 3", "late comment"],
    }
    removed = sources.remove_source(cfg, conn, sources.parse_target("@news_chat"))
    assert removed.source_id == "chat:@news_chat" and removed.chat_ids == [DISC_ID]
    assert db.get_chat(conn, DISC_ID) is None
    assert _thread_texts(conn, NEWS_ID) == {}
    assert search.lexical_units(conn, "comment", Filters(), 5) == []
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1"]
    assert _unit_fts_count(conn, NEWS_ID) == len(db.get_units(conn, NEWS_ID))
    posts = db.get_messages_by_msg_id(conn, NEWS_ID, [1, 3])
    assert db.unindexed_message_ids(conn, NEWS_ID) == sorted(
        post.id for post in posts.values() if post.id is not None
    )


async def test_removing_the_channel_leaves_its_discussion_group_whole(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The mirror case: the group is a source of its own and survives its channel. Its own
    windows and threads stay, the link that pointed at a chat which no longer exists goes, and
    with it the posts its messages hung under: they are posts of a channel this index no longer
    holds. Nothing of the group is re-cut for it — its windows never named those posts — so the
    comments stay searchable through the units they are already in."""
    client = _discussion_client(DISC)
    cfg = _cfg(NEWS_SOURCE, Source(chat="@news_chat"))
    await _run(client, conn, paths, cfg)
    before = [(u.kind, u.msg_ids) for u in db.get_units(conn, DISC_ID)]
    removed = sources.remove_source(cfg, conn, sources.parse_target("@news"))
    assert removed.source_id == NEWS_SOURCE.id and removed.chat_ids == [NEWS_ID]
    group = db.get_chat(conn, DISC_ID)
    assert group is not None and group.discussion_of is None
    assert _texts(conn, DISC_ID) == {1: "comment one", 2: "reply", 9: "late comment"}
    assert [(u.kind, u.msg_ids) for u in db.get_units(conn, DISC_ID)] == before
    hits = search.lexical_units(conn, "comment", Filters(), 5)
    assert {u.chat_id for u in db.get_units_by_ids(conn, [m.unit_id for m in hits])} == {DISC_ID}
    assert db.stored_comment_post_ids(conn, DISC_ID, NEWS_ID) == []
    assert db.unindexed_message_ids(conn, DISC_ID) == []
    await sync.index_pending(conn, removed.config, group)
    assert [(u.kind, u.msg_ids) for u in db.get_units(conn, DISC_ID)] == before
    assert {u.topic_id for u in db.get_units(conn, DISC_ID)} == {None}


async def test_removing_a_group_whose_channel_is_gone_leaves_nothing_to_repair(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The channel is unreachable — an account that left it, a deleted channel — so no later
    sync will ever rebuild its posts. The removal itself has to leave the index coherent."""
    client = _discussion_client(DISC)
    cfg = _cfg(NEWS_SOURCE, Source(chat="@news_chat"))
    await _run(client, conn, paths, cfg)
    db.set_chat_unavailable(conn, NEWS_ID)
    sources.remove_source(cfg, conn, sources.parse_target("@news_chat"))
    assert _thread_texts(conn, NEWS_ID) == {}
    assert search.lexical_units(conn, "comment", Filters(), 5) == []
    assert _unit_fts_count(conn, NEWS_ID) == len(db.get_units(conn, NEWS_ID))


async def test_the_unlink_and_the_flags_of_the_posts_it_invalidates_are_one_commit(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kill between clearing the link and flagging the posts that held the group's comments
    would leave post threads full of a group that is not the channel's and nothing saying they
    need a rebuild. Both halves are one transaction, so a failure in the second undoes the
    first and the next run does the whole transition again."""
    client = _news_client()
    cfg = _cfg(NEWS_SOURCE)
    await _run(client, conn, paths, cfg)
    news = db.get_chat(conn, NEWS_ID)
    assert news is not None

    def killed(*args: object, **kwargs: object) -> None:
        raise RuntimeError("killed between the unlink and the flags")

    monkeypatch.setattr(db, "mark_unindexed", killed)
    client.responses[functions.channels.GetFullChannelRequest] = _full_channel(None)
    with pytest.raises(RuntimeError):
        await sync.link_discussion_chat(client, conn, news, DEFAULT_ACCOUNT)
    monkeypatch.undo()
    linked = db.get_discussion_chat(conn, NEWS_ID)
    assert linked is not None and linked.id == DISC_ID
    assert db.unindexed_message_ids(conn, NEWS_ID) == []
    assert not conn.in_transaction
    assert await sync.link_discussion_chat(client, conn, news, DEFAULT_ACCOUNT) is None
    assert db.get_discussion_chat(conn, NEWS_ID) is None
    flagged = db.get_messages_by_ids(conn, db.unindexed_message_ids(conn, NEWS_ID))
    assert [post.msg_id for post in flagged] == [1, 3]


async def test_rows_stranded_in_an_unlinked_group_are_rebuilt_by_the_sweep(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Comment rows a killed run left flagged in a group the channel then loses: no source
    lists that group and no link leads to it any more, so only the sweep over
    ``messages.indexed`` at the end of the run reaches them."""
    client = _news_client()
    cfg = _cfg(NEWS_SOURCE)
    await _run(client, conn, paths, cfg)
    stranded = [m.id for m in db.get_messages(conn, DISC_ID) if m.id is not None]
    db.mark_unindexed(conn, stranded)
    client.responses[functions.channels.GetFullChannelRequest] = _full_channel(None)
    report = await _run(client, conn, paths, cfg)
    assert report.warnings == []
    assert db.get_discussion_chat(conn, NEWS_ID) is None
    assert db.unindexed_message_ids(conn, DISC_ID) == []
    assert db.get_units(conn, DISC_ID) != []
    assert db.chats_with_unindexed(conn) == []


async def test_the_stranded_sweep_repairs_at_most_its_limit_of_chats_per_run(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A backlog — a killed run leaves every chat it had reached flagged — heals over a few
    runs instead of turning one into a full rebuild; chats are taken in id order."""
    client = _news_client()
    cfg = _cfg(NEWS_SOURCE)
    await _run(client, conn, paths, cfg)
    for chat_id in (NEWS_ID, DISC_ID):
        db.mark_unindexed(conn, [m.id for m in db.get_messages(conn, chat_id) if m.id is not None])
    await sync.index_stranded(conn, cfg, limit=1)
    assert db.chats_with_unindexed(conn) == [NEWS_ID]
    await sync.index_stranded(conn, cfg, limit=1)
    assert db.chats_with_unindexed(conn) == []


def _arg_history() -> list[types.Message]:
    """Enough of a chat to cut into more than one unit: a reply thread and two windows."""
    first = tl.message(ARG_ID, 1, "where do I renew a residence permit", sender=1)
    return [
        first,
        tl.message(ARG_ID, 2, "at the migraciones office", sender=2, reply_to=tl.reply_header(1)),
        tl.message(ARG_ID, 3, "thanks", sender=1, reply_to=tl.reply_header(1)),
    ]


async def test_a_full_run_recuts_the_units_of_an_index_an_older_build_cut(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The v0.1.1 upgrade path end to end: the re-cut is its own step after the chat loop and
    the stranded sweep, so nothing is left flagged for the next run's unbudgeted deferred pass."""
    client = _client(messages={ARG_ID: _arg_history()})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    before = [u.id for u in db.get_units(conn, ARG_ID)]
    conn.execute("DELETE FROM meta WHERE key = ?", (db.META_UNIT_RECIPE,))
    monkeypatch.setattr(units, "RECIPE_VERSION", units.RECIPE_VERSION + 1)
    report = await _run(client, conn, paths, cfg)
    assert report.warnings == []
    assert not set(before) & {u.id for u in db.get_units(conn, ARG_ID)}
    assert db.unit_recipe(conn) == units.RECIPE_VERSION
    assert db.recut_markers(conn) == {}
    assert db.chats_with_unindexed(conn) == []


async def test_a_run_that_opts_out_leaves_the_units_alone(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The auto-sync inside a ``search`` call passes ``recut=False`` and must never empty a
    chat's units — whatever budget the user has given that refresh."""
    client = _client(messages={ARG_ID: _arg_history()})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    before = [u.id for u in db.get_units(conn, ARG_ID)]
    conn.execute("DELETE FROM meta WHERE key = ?", (db.META_UNIT_RECIPE,))
    monkeypatch.setattr(units, "RECIPE_VERSION", units.RECIPE_VERSION + 1)
    await _run(client, conn, paths, cfg, recut=False)
    assert [u.id for u in db.get_units(conn, ARG_ID)] == before
    assert db.unit_recipe(conn) is None


async def test_a_short_explicit_run_still_recuts(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The counterpart: an explicit sync makes what progress its budget allows, and a short
    window is not a reason to leave an upgraded index behind."""
    client = _client(messages={ARG_ID: _arg_history()})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    before = [u.id for u in db.get_units(conn, ARG_ID)]
    conn.execute("DELETE FROM meta WHERE key = ?", (db.META_UNIT_RECIPE,))
    monkeypatch.setattr(units, "RECIPE_VERSION", units.RECIPE_VERSION + 1)
    await _run(client, conn, paths, cfg, cfg.search.auto_sync_budget_s)
    assert not set(before) & {u.id for u in db.get_units(conn, ARG_ID)}
    assert db.unit_recipe(conn) == units.RECIPE_VERSION


async def test_a_recut_takes_a_chat_even_when_the_fetch_spent_the_budget(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`recut_pending_chats` runs after the chat loop on the same budget, so on a large index
    the edit-refetch tail alone can leave it nothing — and the MCP ``sync`` tool at its default
    budget would then never advance a pending re-cut, however often it is called. The first
    chat is taken whatever the clock says; the marker carries the rest to the next run."""
    client = _client(messages={ARG_ID: _arg_history()})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    before = [u.id for u in db.get_units(conn, ARG_ID)]
    conn.execute("DELETE FROM meta WHERE key = ?", (db.META_UNIT_RECIPE,))
    monkeypatch.setattr(units, "RECIPE_VERSION", units.RECIPE_VERSION + 1)
    await _run(client, conn, paths, cfg, 30, clock=_clock(0.0, 100.0))
    assert not set(before) & {u.id for u in db.get_units(conn, ARG_ID)}
    assert db.unit_recipe(conn) == units.RECIPE_VERSION


async def test_a_spent_budget_stops_the_recut_after_one_chat_and_says_so(
    conn: sqlite3.Connection, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guarantee is one chat, not the whole run's worth: the rest wait for the next run, and
    the old budget-floor branch's one virtue — saying why it declined — is kept."""
    for chat_id in (ARG_ID, GEORGIA_ID, NEWS_ID):
        db.upsert_chat(conn, ChatRow(id=chat_id, type="supergroup", source_id="chat:x"))
    conn.execute("DELETE FROM meta WHERE key = ?", (db.META_UNIT_RECIPE,))
    seen: list[int] = []

    def counted(_conn: sqlite3.Connection, _cfg: Config, chat: ChatRow) -> bool:
        seen.append(chat.id)
        return True

    monkeypatch.setattr(sync, "_recut_one", counted)
    budget = SyncBudget(30, clock=_clock(0.0, 100.0))
    with caplog.at_level(logging.INFO, logger="grepogram.sync"):
        assert await sync.recut_pending_chats(conn, _cfg(), budget) == 1
    assert seen == [NEWS_ID], "id order, and exactly one of the three"
    assert "2 chats are still cut by an older recipe" in caplog.text
    assert db.unit_recipe(conn) is None, "the recipe is recorded only once every chat is marked"


async def test_a_cancelled_budget_keeps_no_slice_for_the_recut(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancellation is the caller going away — an MCP tool call abandoned, a killed run — so
    there is nothing to hold the sync lock open for, and the marker means nothing is lost."""
    db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup", source_id="chat:x"))
    conn.execute("DELETE FROM meta WHERE key = ?", (db.META_UNIT_RECIPE,))
    monkeypatch.setattr(sync, "_recut_one", lambda *_: pytest.fail("a cancelled run re-cut"))
    budget = SyncBudget()
    budget.cancel()
    assert await sync.recut_pending_chats(conn, _cfg(), budget) == 0


def _v011_index() -> sqlite3.Connection:
    """A database exactly as v0.1.1 left one: the v5 schema, its rows, a unit, and no recipe.

    Every other re-cut test moves :data:`grepogram.units.RECIPE_VERSION` under the code, which
    proves the comparison and not the shipped number. This one is the upgrade an installed
    v0.1.1 actually walks, at the version this build carries. The rows are what
    :func:`grepogram.sync.map_message` writes for :func:`_arg_history`, so the edit-refetch pass
    finds nothing to re-store and the only thing that can move a unit is the re-cut itself.
    """
    connection = db.connect(":memory:")
    for statement in db.MIGRATIONS[db.BASE_VERSION]:
        connection.execute(statement)
    connection.execute("INSERT INTO meta(key, value) VALUES ('schema_version', '5')")
    chat = ChatRow(
        id=ARG_ID,
        type="supergroup",
        title="Argentina chat",
        username="arg_chat",
        source_id="folder:Argentina",
    )
    connection.execute(
        "INSERT INTO chats(id, type, title, username, source_id, last_msg_id, last_sync_at) "
        "VALUES (?, ?, ?, ?, ?, 3, ?)",
        (chat.id, chat.type, chat.title, chat.username, chat.source_id, int(time.time()) - 60),
    )
    names = {
        user_id: user.display_name
        for user_id, user in sync.collect_users([ALICE, BOB]).items()
        if user.display_name
    }
    rows = [
        row for msg in _arg_history() if (row := sync.map_message(msg, chat, names)) is not None
    ]
    for row in rows:
        connection.execute(
            "INSERT INTO messages(chat_id, msg_id, date, from_id, from_name, reply_to_msg_id, "
            "text, indexed) VALUES (?, ?, ?, ?, ?, ?, ?, 1)",
            (
                row.chat_id,
                row.msg_id,
                row.date,
                row.from_id,
                row.from_name,
                row.reply_to_msg_id,
                row.text,
            ),
        )
    connection.execute(
        "INSERT INTO units(chat_id, kind, msg_id_start, msg_id_end, msg_ids, date_start, "
        "date_end, text) VALUES (?, 'window', 1, 3, '[1,2,3]', ?, ?, 'cut by the older rule')",
        (ARG_ID, rows[0].date, rows[-1].date),
    )
    return connection


async def test_an_installed_v011_index_recuts_once_at_the_shipped_recipe(
    paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole upgrade, unpatched: migrating a v5 database records no recipe, the first sync
    re-cuts the chat once and stamps :data:`grepogram.units.RECIPE_VERSION`, and the sync after
    it re-cuts nothing — the re-index a v0.1.1 upgrader pays for happens exactly once."""
    connection = _v011_index()
    assert db.migrate(connection) == db.SCHEMA_VERSION
    assert db.unit_recipe(connection) is None
    before = [u.id for u in db.get_units(connection, ARG_ID)]
    recut: list[int] = []
    original = sync._recut_one

    def counted(conn_: sqlite3.Connection, cfg_: Config, chat: ChatRow) -> bool:
        recut.append(chat.id)
        return original(conn_, cfg_, chat)

    monkeypatch.setattr(sync, "_recut_one", counted)
    cfg = _cfg(ARG_SOURCE)
    await _run(_client(messages={ARG_ID: _arg_history()}), connection, paths, cfg)
    assert recut == [ARG_ID]
    assert db.unit_recipe(connection) == units.RECIPE_VERSION
    assert db.recut_markers(connection) == {}
    after = [u.id for u in db.get_units(connection, ARG_ID)]
    assert not set(before) & set(after)
    assert db.chats_with_unindexed(connection) == []
    recut.clear()
    await _run(_client(messages={ARG_ID: _arg_history()}), connection, paths, cfg)
    assert recut == []
    assert [u.id for u in db.get_units(connection, ARG_ID)] == after
    connection.close()


async def test_a_run_that_opts_out_never_recuts_an_installed_v011_index(
    paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same index under the refresh a ``search`` call runs by itself: nothing starts."""
    connection = _v011_index()
    db.migrate(connection)
    before = [u.id for u in db.get_units(connection, ARG_ID)]
    recut: list[int] = []

    def counted(conn_: sqlite3.Connection, cfg_: Config, chat: ChatRow) -> bool:
        recut.append(chat.id)
        return True

    monkeypatch.setattr(sync, "_recut_one", counted)
    cfg = _cfg(ARG_SOURCE)
    client = _client(messages={ARG_ID: _arg_history()})
    await _run(client, connection, paths, cfg, recut=False)
    assert recut == []
    assert [u.id for u in db.get_units(connection, ARG_ID)] == before
    assert db.unit_recipe(connection) is None
    connection.close()


async def test_comments_are_not_fetched_without_the_flag(conn: sqlite3.Connection) -> None:
    client = _news_client()
    news = db.upsert_chat(conn, ChatRow(id=NEWS_ID, type="channel", source_id="chat:@news"))
    synced = await sync.sync_chat(client, conn, news, Source(chat="@news"), SyncBudget())
    assert synced.discussion is None
    assert client.requests == []
    assert db.get_chat(conn, DISC_ID) is None


async def test_comment_budget_expiry_resumes_from_the_last_finished_post(
    conn: sqlite3.Connection,
) -> None:
    client = _news_client()
    news = db.upsert_chat(conn, ChatRow(id=NEWS_ID, type="channel", source_id=NEWS_SOURCE.id))
    partial = await sync.sync_chat(
        client, conn, news, NEWS_SOURCE, SyncBudget(10, clock=_clock(0, 0, 100))
    )
    assert not partial.complete
    assert partial.chat.last_msg_id == 1
    assert partial.chat.last_sync_at is None
    assert partial.new == 3
    assert partial.discussion is not None and partial.discussion.new == 2
    assert {m.msg_id for m in db.get_messages(conn, DISC_ID)} == {1, 2}
    assert db.message_counts(conn)[NEWS_ID] == 3
    resumed = await sync.sync_chat(client, conn, partial.chat, NEWS_SOURCE, SyncBudget())
    assert resumed.complete
    assert resumed.chat.last_msg_id == 3
    assert resumed.new == 0
    assert resumed.discussion is not None and resumed.discussion.new == 1
    assert {m.msg_id for m in db.get_messages(conn, DISC_ID)} == {1, 2, 9}
    threads = [c["reply_to"] for c in _fetch_calls(client, NEWS_ID) if c["reply_to"] is not None]
    assert threads == [1, 3]


async def test_threads_that_grew_are_re_read_on_later_runs(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _news_client(
        messages={
            NEWS_ID: [
                tl.channel_post(NEWS_ID, 1, "post 1", replies=2),
                tl.channel_post(NEWS_ID, 2, "post 2", replies=0),
                tl.channel_post(NEWS_ID, 3, "post 3", replies=1),
            ]
        }
    )
    cfg = _cfg(NEWS_SOURCE, edit_refetch=10)
    await _run(client, conn, paths, cfg)
    unchanged = await _run(client, conn, paths, cfg)
    assert unchanged.new == 0
    threads = [c["reply_to"] for c in _fetch_calls(client, NEWS_ID) if c["reply_to"] is not None]
    assert threads == [1, 3]
    client.messages[NEWS_ID][1] = tl.channel_post(NEWS_ID, 2, "post 2", replies=1)
    client.comments[(NEWS_ID, 2)] = [tl.message(DISC_ID, 5, "new comment", sender=1)]
    client.comments[(NEWS_ID, 3)].append(tl.message(DISC_ID, 11, "another", sender=1))
    grown = await _run(client, conn, paths, cfg)
    assert grown.new == 1 and grown.chats_done == [NEWS_ID]
    threads = [c["reply_to"] for c in _fetch_calls(client, NEWS_ID) if c["reply_to"] is not None]
    assert threads == [1, 3, 2]
    comments = {m.msg_id: m.comment_of_msg_id for m in db.get_messages(conn, DISC_ID)}
    assert comments == {1: 1, 2: 1, 5: 2, 9: 3}
    (thread,) = [u for u in db.get_units(conn, NEWS_ID) if u.kind == "thread" and u.msg_ids == [2]]
    assert "new comment" in thread.text
    views = search.thread(conn, NEWS_ID, 2)
    assert [v.text for v in views] == ["post 2", "new comment"]
    client.messages[NEWS_ID][2] = tl.channel_post(NEWS_ID, 3, "post 3", replies=2)
    again = await _run(client, conn, paths, cfg)
    assert again.new == 1
    assert {m.msg_id for m in db.get_comment_messages(conn, DISC_ID, NEWS_ID, [3]).get(3, [])} == {
        9,
        11,
    }


async def test_a_re_read_thread_refreshes_the_discussion_groups_reaction_totals(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A group known only through a channel's link is never a source chat, so nothing else runs
    ``refresh_unit_reactions`` over it — and a closed window is never re-cut, so its stored total
    would keep whatever the comments were first fetched with for good.
    """
    client = _news_client(
        messages={NEWS_ID: [tl.channel_post(NEWS_ID, 1, "post 1", replies=2)]},
        comments={
            (NEWS_ID, 1): [
                tl.message(DISC_ID, 1, "comment one", sender=1),
                tl.message(DISC_ID, 2, "reply", sender=2),
            ]
        },
    )
    cfg = _cfg(NEWS_SOURCE, edit_refetch=10)
    await _run(client, conn, paths, cfg)
    windows = {tuple(u.msg_ids): u for u in db.get_units(conn, DISC_ID) if u.kind == "window"}
    assert windows[(1, 2)].reactions == 0

    # the thread grows far enough later to open a new window, so (1, 2) is closed for good
    client.messages[NEWS_ID][0] = tl.channel_post(NEWS_ID, 1, "post 1", replies=3)
    client.comments[(NEWS_ID, 1)] = [
        tl.message(DISC_ID, 1, "comment one", sender=1, reactions=tl.reactions({"👍": 5})),
        tl.message(DISC_ID, 2, "reply", sender=2),
        tl.message(DISC_ID, 3, "much later", sender=1, date=tl.at(600)),
    ]
    await _run(client, conn, paths, cfg)

    after = {tuple(u.msg_ids): u for u in db.get_units(conn, DISC_ID) if u.kind == "window"}
    assert after[(1, 2)].id == windows[(1, 2)].id, "the closed window was refreshed, not re-cut"
    assert after[(1, 2)].reactions == 5


async def test_only_posts_with_replies_cost_a_getreplies_request(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A post Telegram reports no comments on — or without a ``MessageReplies`` header at
    all — is stored without a thread request; the posts with comments still get theirs."""
    client = _news_client(
        messages={NEWS_ID: _posts(2, 0, 1, None, 0)},
        comments={**_comments(), (NEWS_ID, 4): [tl.message(DISC_ID, 40, "unreported", sender=1)]},
    )
    report = await _run(client, conn, paths, _cfg(NEWS_SOURCE))
    assert report.chats_done == [NEWS_ID] and report.warnings == []
    assert _texts(conn, NEWS_ID) == {i: f"post {i}" for i in range(1, 6)}
    threads = [c["reply_to"] for c in _fetch_calls(client, NEWS_ID) if c["reply_to"] is not None]
    assert threads == [1, 3]
    assert {m.msg_id for m in db.get_messages(conn, DISC_ID)} == {1, 2, 9}
    news = db.get_chat(conn, NEWS_ID)
    assert news is not None and news.last_msg_id == 5


def _threads_asked(client: FakeClient, since: int = 0) -> list[int]:
    """The post ids the run made a ``GetReplies`` request for, from call ``since`` onwards."""
    return [
        kw["reply_to"]
        for name, kw in client.calls[since:]
        if name == "iter_messages" and kw["chat_id"] == NEWS_ID and kw["reply_to"] is not None
    ]


async def test_a_flood_wait_on_a_thread_keeps_what_the_batch_earned(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A flood wait leaves the whole run, so the progress the batch made must be written first.

    Without it the posts whose threads are already stored are re-requested on every later run —
    against a channel Telegram is already rate-limiting — and the interrupted thread keeps
    nothing of what it fetched.
    """
    comments = {
        (NEWS_ID, post): [
            tl.message(DISC_ID, 100 * post + i, f"c{post}-{i}", sender=1) for i in (1, 2, 3)
        ]
        for post in range(1, 6)
    }
    client = _news_client(
        messages={NEWS_ID: _posts(3, 3, 3, 3, 3)},
        comments=comments,
        failures={(NEWS_ID, 3): (2, errors.FloodWaitError(request=None, capture=3600))},
    )
    cfg = _cfg(NEWS_SOURCE, edit_refetch=0)

    first = await _run(client, conn, paths, cfg)
    assert first.chats_remaining == [NEWS_ID] and len(first.warnings) == 1
    assert _threads_asked(client) == [1, 2, 3]
    news = db.get_chat(conn, NEWS_ID)
    assert news is not None and news.last_msg_id == 2
    stored = {m.msg_id for m in db.get_messages(conn, DISC_ID)}
    assert stored == {101, 102, 103, 201, 202, 203, 302, 303}  # post 3 keeps the prefix it read

    calls = len(client.calls)
    await _run(client, conn, paths, cfg)
    assert _threads_asked(client, calls) == [3]


async def test_a_thread_stored_in_full_is_not_requested_again(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The rule :func:`_refresh_comments` uses, applied to the incremental pass too: a post whose
    reply count is already stored costs no request when the run resumes over it."""
    client = _news_client(messages={NEWS_ID: _posts(2, 0, 1)})
    cfg = _cfg(NEWS_SOURCE, edit_refetch=0)
    await _run(client, conn, paths, cfg)
    assert _threads_asked(client) == [1, 3]
    news = db.get_chat(conn, NEWS_ID)
    assert news is not None
    db.set_chat_progress(conn, NEWS_ID, 0, news.last_sync_at)

    calls = len(client.calls)
    await _run(client, conn, paths, cfg)
    assert _threads_asked(client, calls) == []
    assert {m.msg_id for m in db.get_messages(conn, DISC_ID)} == {1, 2, 9}


async def test_private_discussion_group_disables_comments_and_keeps_the_posts(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _news_client(
        entities=[],
        responses={
            functions.channels.GetFullChannelRequest: _full_channel(201, chats=[NEWS]),
        },
        entity_errors={DISC_ID: errors.ChannelPrivateError(request=None)},
    )
    report = await _run(client, conn, paths, _cfg(NEWS_SOURCE))
    assert report.chats_done == [NEWS_ID] and report.unavailable == []
    assert report.new == 3
    assert len(report.warnings) == 1
    assert "comments of channel" in report.warnings[0] and "unavailable" in report.warnings[0]
    assert _texts(conn, NEWS_ID) == {1: "post 1", 2: "post 2", 3: "post 3"}
    assert db.get_chat(conn, DISC_ID) is None
    assert all(c["reply_to"] is None for c in _fetch_calls(client, NEWS_ID))


async def test_refused_comment_thread_switches_comments_off_for_the_run(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _news_client(
        messages={
            NEWS_ID: [
                tl.channel_post(NEWS_ID, 1, "post 1", replies=2),
                tl.channel_post(NEWS_ID, 2, "post 2", replies=0),
                tl.channel_post(NEWS_ID, 3, "post 3", replies=1),
            ]
        },
        failures={(NEWS_ID, 1): errors.ChannelPrivateError(request=None)},
    )
    cfg = _cfg(NEWS_SOURCE, edit_refetch=10)
    report = await _run(client, conn, paths, cfg)
    assert report.chats_done == [NEWS_ID] and report.unavailable == []
    assert len(report.warnings) == 1 and "comments of channel" in report.warnings[0]
    assert _texts(conn, NEWS_ID) == {1: "post 1", 2: "post 2", 3: "post 3"}
    news = db.get_chat(conn, NEWS_ID)
    assert news is not None and news.last_msg_id == 3 and not news.unavailable
    assert db.get_messages(conn, DISC_ID) == []
    threads = [c["reply_to"] for c in _fetch_calls(client, NEWS_ID) if c["reply_to"] is not None]
    assert threads == [1]
    client.failures.clear()
    recovered = await _run(client, conn, paths, cfg)
    assert recovered.warnings == [] and recovered.new == 3
    assert {m.msg_id: m.comment_of_msg_id for m in db.get_messages(conn, DISC_ID)} == {
        1: 1,
        2: 1,
        9: 3,
    }


async def test_link_discussion_chat_resolves_the_group_through_get_entity(
    conn: sqlite3.Connection,
) -> None:
    client = _news_client(
        responses={functions.channels.GetFullChannelRequest: _full_channel(201, chats=[NEWS])}
    )
    news = db.upsert_chat(conn, ChatRow(id=NEWS_ID, type="channel", source_id=NEWS_SOURCE.id))
    synced = await sync.sync_chat(client, conn, news, NEWS_SOURCE, SyncBudget())
    assert ("get_entity", {"key": DISC_ID}) in client.calls
    discussion = db.get_chat(conn, DISC_ID)
    assert discussion is not None and discussion.discussion_of == NEWS_ID
    assert synced.discussion is not None and synced.discussion.new == 3


# --- discussion group listed as a chat of its own --------------------------------------------


def _discussion_state(conn: sqlite3.Connection, disc_id: int) -> dict[str, object]:
    chat = db.get_chat(conn, disc_id)
    assert chat is not None
    return {
        "source_id": chat.source_id,
        "discussion_of": chat.discussion_of,
        "topics": {m.msg_id: m.topic_id for m in db.get_messages(conn, disc_id)},
        "comments": {m.msg_id: m.comment_of_msg_id for m in db.get_messages(conn, disc_id)},
        "window_topics": {u.topic_id for u in db.get_units(conn, disc_id) if u.kind == "window"},
    }


@pytest.mark.parametrize(
    ("disc", "config"),
    [
        pytest.param(DISC, [Source(folder="News", comments=True)], id="folder-group-first"),
        pytest.param(
            make_channel(199, "News chat", username="news_chat", megagroup=True),
            [Source(folder="News", comments=True)],
            id="folder-channel-first",
        ),
        pytest.param(
            DISC,
            [Source(chat="@news", comments=True), Source(chat=DISC_ID)],
            id="explicit-sources",
        ),
    ],
)
async def test_discussion_group_listed_by_a_source_keeps_its_history_and_the_comments(
    conn: sqlite3.Connection, paths: Paths, disc: types.Channel, config: list[Source]
) -> None:
    """Whichever of the two syncs first, the group ends up with its whole history, the
    comments carry their post ids, its windows are linear, and its row belongs to the source
    that lists it (the channel's only when none does)."""
    disc_id = -1000000000000 - disc.id
    client = _discussion_client(disc)
    cfg = _cfg(*config)
    expected = {
        "source_id": config[-1].id,
        "discussion_of": NEWS_ID,
        "topics": {1: None, 2: None, 9: None},
        "comments": {1: 1, 2: 1, 9: 3},
        "window_topics": {None},
    }
    first = await _run(client, conn, paths, cfg)
    assert sorted(first.chats_done) == sorted([disc_id, NEWS_ID])
    assert first.unavailable == [] and first.warnings == []
    assert _discussion_state(conn, disc_id) == expected
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1", "comment one", "reply"]
    assert len([c for c in _fetch_calls(client, disc_id) if c["reverse"]]) == 1
    second = await _run(client, conn, paths, cfg)
    assert sorted(second.chats_done) == sorted([disc_id, NEWS_ID]) and second.new == 0
    assert _discussion_state(conn, disc_id) == expected
    assert len([c for c in _fetch_calls(client, disc_id) if c["reverse"]]) == 2
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1", "comment one", "reply"]
    by_source = {s.source_id: [c.id for c in s.chats] for s in sources.sources_status(cfg, conn)}
    if len(config) > 1:
        assert by_source == {config[0].id: [NEWS_ID], config[1].id: [disc_id]}
    else:
        assert by_source == {config[0].id: sorted([disc_id, NEWS_ID])}


async def test_plain_history_refetch_leaves_comments_and_their_post_ids_alone(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _discussion_client(DISC)
    cfg = _cfg(Source(folder="News", comments=True), edit_refetch=10)
    await _run(client, conn, paths, cfg)
    group = db.get_chat(conn, DISC_ID)
    assert group is not None and group.last_sync_at is not None
    again = await sync.sync_chat(client, conn, group, cfg.sources[0], SyncBudget(), cfg=cfg)
    assert again.complete and again.new == 0 and again.new_msg_ids == []
    assert {m.msg_id: m.comment_of_msg_id for m in db.get_messages(conn, DISC_ID)} == {
        1: 1,
        2: 1,
        9: 3,
    }


def _busy_discussion_client(disc: types.Channel) -> FakeClient:
    """:func:`_discussion_client` with general talk around the comments: the group's history is
    1..20 a minute apart and 25..30 two hours later, where 1 and 2 (post 1) and 25 (post 3) are
    the comments."""
    disc_id = -1000000000000 - disc.id
    history = {
        i: tl.message(disc_id, i, f"g{i}", sender=1, date=tl.at(i if i <= 20 else 120 + i))
        for i in [*range(1, 21), *range(25, 31)]
    }
    return FakeClient(
        dialogs=[make_dialog(ALICE), make_dialog(BOB), make_dialog(NEWS), make_dialog(disc)],
        me=ME,
        folders=[make_folder(3, "News", include=[NEWS, disc])],
        messages={
            NEWS_ID: _posts(),
            disc_id: list(history.values()),
        },
        comments={(NEWS_ID, 1): [history[1], history[2]], (NEWS_ID, 3): [history[25]]},
        responses={
            functions.channels.GetFullChannelRequest: _full_channel(disc.id, chats=[NEWS, disc])
        },
    )


def _windows(conn: sqlite3.Connection, chat_id: int) -> list[list[int]]:
    return sorted(u.msg_ids for u in db.get_units(conn, chat_id) if u.kind == "window")


@pytest.mark.parametrize(
    "disc",
    [
        pytest.param(DISC, id="group-first"),
        pytest.param(
            make_channel(199, "News chat", username="news_chat", megagroup=True),
            id="channel-first",
        ),
    ],
)
async def test_discussion_group_history_is_windowed_whichever_side_syncs_first(
    conn: sqlite3.Connection, paths: Paths, disc: types.Channel
) -> None:
    """When the channel syncs first, its comments land in the group at ids 1, 2 and 25 and
    start the group's windows; the history 3..20 that arrives afterwards lies below the open
    window and must still end up in windows — and therefore in search."""
    disc_id = -1000000000000 - disc.id
    client = _busy_discussion_client(disc)
    report = await _run(client, conn, paths, _cfg(Source(folder="News", comments=True)))
    assert report.warnings == [] and sorted(report.chats_done) == sorted([disc_id, NEWS_ID])
    stored = {m.msg_id for m in db.get_messages(conn, disc_id)}
    assert len(stored) == 26
    windows = _windows(conn, disc_id)
    assert windows == [list(range(1, 21)), list(range(25, 31))]
    assert {i for ids in windows for i in ids} == stored
    assert db.containing_unit(conn, disc_id, 10, None) is not None
    assert [m.anchor_msg_id for m in search.lexical_messages(conn, "g10", Filters(), 10)] == [10]
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1", "g1", "g2"]


async def test_late_comment_on_an_older_post_is_windowed_in_the_group(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Run 1 stores post 1's comments (1, 2) and post 3's (25, two hours later); between the
    runs comment 22 lands on post 1 — below the group's open window, which starts at 25."""
    client = _news_client(
        messages={
            NEWS_ID: [
                tl.channel_post(NEWS_ID, 1, "post 1", replies=2),
                tl.channel_post(NEWS_ID, 2, "post 2"),
                tl.channel_post(NEWS_ID, 3, "post 3", replies=1, date=tl.at(130)),
            ]
        },
        comments={
            (NEWS_ID, 1): [
                tl.message(DISC_ID, 1, "c1", sender=1, date=tl.at(0)),
                tl.message(DISC_ID, 2, "c2", sender=2, date=tl.at(1)),
            ],
            (NEWS_ID, 3): [tl.message(DISC_ID, 25, "c25", sender=1, date=tl.at(131))],
        },
    )
    cfg = _cfg(NEWS_SOURCE, edit_refetch=10)
    await _run(client, conn, paths, cfg)
    assert _windows(conn, DISC_ID) == [[1, 2], [25]]
    client.messages[NEWS_ID][0] = tl.channel_post(NEWS_ID, 1, "post 1", replies=3)
    client.comments[(NEWS_ID, 1)].append(tl.message(DISC_ID, 22, "c22", sender=2, date=tl.at(10)))
    grown = await _run(client, conn, paths, cfg)
    assert grown.new == 1 and grown.warnings == []
    assert _windows(conn, DISC_ID) == [[1, 2, 22], [25]]
    assert db.containing_unit(conn, DISC_ID, 22, None) is not None
    assert [m.anchor_msg_id for m in search.lexical_messages(conn, "c22", Filters(), 10)] == [22]
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1", "c1", "c2", "c22"]


def _big_discussion_client(count: int) -> FakeClient:
    """:func:`_discussion_client` with a group history of ``count`` messages, three of which
    are the comments of the channel's posts."""
    history = {i: tl.message(DISC_ID, i, f"g{i}", sender=1) for i in range(1, count + 1)}
    return FakeClient(
        dialogs=[make_dialog(ALICE), make_dialog(BOB), make_dialog(NEWS), make_dialog(DISC)],
        me=ME,
        folders=[make_folder(3, "News", include=[NEWS, DISC])],
        messages={
            NEWS_ID: _posts(),
            DISC_ID: list(history.values()),
        },
        comments={(NEWS_ID, 1): [history[1], history[2]], (NEWS_ID, 3): [history[9]]},
        responses={
            functions.channels.GetFullChannelRequest: _full_channel(201, chats=[NEWS, DISC])
        },
    )


async def test_large_discussion_group_keeps_its_history_across_budgeted_runs(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The group sorts before its channel and takes three budgeted runs; the channel's first
    sync then adds the post ids to the comments without touching the rest."""
    client = _big_discussion_client(1200)
    cfg = _cfg(Source(folder="News", comments=True))
    # the budget is read when it is created, by the loop's check and by the flood-sleep cap
    # before the first chat, then after its first batch: expire right there
    reports = [
        await _run(client, conn, paths, cfg, 10, clock=_clock(0, 0, 0, 100)) for _ in range(3)
    ]
    assert [r.chats_remaining for r in reports] == [
        [DISC_ID, NEWS_ID],
        [DISC_ID, NEWS_ID],
        [NEWS_ID],
    ]
    assert reports[2].chats_done == [DISC_ID]
    assert db.message_counts(conn) == {DISC_ID: 1200}
    units_before = sorted(u.id for u in db.get_units(conn, DISC_ID) if u.id is not None)
    assert len(units_before) >= 40
    fourth = await _run(client, conn, paths, cfg)
    assert fourth.warnings == [] and fourth.chats_done == [NEWS_ID, DISC_ID]
    assert fourth.new == 3
    assert db.message_counts(conn) == {DISC_ID: 1200, NEWS_ID: 3}
    posts = {
        m.msg_id: m.comment_of_msg_id for m in db.get_messages(conn, DISC_ID) if m.comment_of_msg_id
    }
    assert posts == {1: 1, 2: 1, 9: 3}
    assert sorted(u.id for u in db.get_units(conn, DISC_ID) if u.id is not None) == units_before
    assert [v.text for v in search.thread(conn, NEWS_ID, 1)] == ["post 1", "g1", "g2"]


class _VanishingClient(FakeClient):
    """A client whose chat ``gone`` is deleted from the database as its first message arrives —
    a removal that got past the sync lock, seen from the sync's side."""

    def __init__(self, conn: sqlite3.Connection, gone: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._conn = conn
        self._gone = gone

    async def iter_messages(
        self, entity: Any, *args: Any, **kwargs: Any
    ) -> AsyncIterator[types.Message | None]:
        async for msg in super().iter_messages(entity, *args, **kwargs):
            if self._peer_id(entity) == self._gone:
                db.delete_chat(self._conn, self._gone)
            yield msg


async def test_chat_removed_during_the_sync_is_a_warning(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _VanishingClient(
        conn,
        ARG_ID,
        dialogs=[make_dialog(ARG), make_dialog(ALICE)],
        me=ME,
        folders=[make_folder(3, "Argentina", include=[ARG])],
        messages={
            ARG_ID: [tl.message(ARG_ID, 1, "m1", sender=1)],
            ALICE_ID: [tl.message(ALICE_ID, 1, "hi", sender=1)],
        },
    )
    report = await _run(client, conn, paths, _cfg(ARG_SOURCE, ALICE_SOURCE))
    assert report.warnings == [
        f"chat {ARG_ID} (Argentina chat) was removed while it was being synced"
    ]
    assert report.chats_done == [ALICE_ID] and report.chats_remaining == []
    assert report.new == 1
    assert db.get_chat(conn, ARG_ID) is None
    assert db.last_sync_run(conn) is not None


# --- migration -------------------------------------------------------------------------------


async def test_migrated_group_links_the_new_supergroup(conn: sqlite3.Connection) -> None:
    client = _client(messages={OLD_ID: [tl.message(OLD_ID, 1, "old times", sender=1)]})
    old = db.upsert_chat(
        conn, ChatRow(id=OLD_ID, type="group", title="Old group", source_id="chat:-10")
    )
    synced = await sync.sync_chat(client, conn, old, Source(chat=OLD_ID), SyncBudget())
    assert synced.migrated_to is not None
    assert synced.migrated_to.id == GEORGIA_ID
    assert synced.migrated_to.type == "supergroup"
    assert synced.migrated_to.source_id == "chat:-10"
    assert synced.chat.migrated_to == GEORGIA_ID
    assert _texts(conn, OLD_ID) == {1: "old times"}
    client.calls.clear()
    again = await sync.sync_chat(client, conn, synced.chat, Source(chat=OLD_ID), SyncBudget())
    assert again.migrated_to == synced.migrated_to
    assert again.new_msg_ids == []
    assert _fetch_calls(client, OLD_ID) == []
    assert ("get_entity", {"key": OLD_ID}) not in client.calls


async def test_a_migrated_supergroup_inherits_the_group_s_coverage_and_reach(
    conn: sqlite3.Connection,
) -> None:
    """The supergroup is covered by every source that covered the legacy group and reached by
    its account, so removing the group's primary source keeps it while another source still
    covers the group — and a sync that finds it gone checks the migration again instead of
    following a dangling id."""
    folder = Source(folder="Old")
    source = Source(chat=OLD_ID)
    cfg = _cfg(source, folder)
    old = db.upsert_chat(
        conn, ChatRow(id=OLD_ID, type="group", title="Old group", source_id=source.id)
    )
    db.set_source_chats(conn, source.id, [OLD_ID])
    db.set_source_chats(conn, folder.id, [OLD_ID])
    db.set_chat_access(conn, OLD_ID, DEFAULT_ACCOUNT)
    client = _client(messages={OLD_ID: [tl.message(OLD_ID, 1, "old times", sender=1)]})

    synced = await sync.sync_chat(client, conn, old, source, SyncBudget())

    assert synced.migrated_to is not None and synced.migrated_to.id == GEORGIA_ID
    assert db.chat_source_ids(conn, GEORGIA_ID) == sorted([source.id, folder.id])
    assert db.chat_accounts(conn, GEORGIA_ID) == [DEFAULT_ACCOUNT]
    assert db.access_hash(conn, GEORGIA_ID, DEFAULT_ACCOUNT) == GEORGIA.access_hash

    removed = sources.remove_source_id(cfg, conn, source.id)

    assert removed.chat_ids == [] and removed.kept_chat_ids == sorted([OLD_ID, GEORGIA_ID])
    kept = db.get_chat(conn, GEORGIA_ID)
    assert kept is not None and kept.source_id == folder.id

    db.delete_chat(conn, GEORGIA_ID)
    group = db.get_chat(conn, OLD_ID)
    assert group is not None and group.migrated_to == GEORGIA_ID
    again = await sync.sync_chat(client, conn, group, folder, SyncBudget())

    assert again.migrated_to is not None and again.migrated_to.id == GEORGIA_ID
    assert db.chat_source_ids(conn, GEORGIA_ID) == [folder.id]


async def test_a_resolve_listing_only_the_legacy_group_keeps_the_supergroup_covered(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """``chat = -10`` resolves to the legacy group every sync, and a resolve replaces the
    source's coverage with what it listed: the supergroup the group became stays in it."""
    client = _client(messages={OLD_ID: [tl.message(OLD_ID, 1, "old times", sender=1)]})
    cfg = _cfg(Source(chat=OLD_ID))

    await _run(client, conn, paths, cfg)
    await _run(client, conn, paths, cfg)

    assert db.source_chat_ids(conn, "chat:-10") == sorted([OLD_ID, GEORGIA_ID])


async def test_group_without_migration_is_synced_normally(conn: sqlite3.Connection) -> None:
    plain = make_group(11, "Plain group")
    client = _client(entities=[plain], messages={-11: [tl.message(-11, 1, "hi", sender=1)]})
    chat = db.upsert_chat(conn, ChatRow(id=-11, type="group"))
    synced = await sync.sync_chat(client, conn, chat, Source(chat=-11), SyncBudget())
    assert synced.migrated_to is None
    assert _texts(conn, -11) == {1: "hi"}


async def test_migration_check_survives_unresolvable_entities(
    conn: sqlite3.Connection, caplog: pytest.LogCaptureFixture
) -> None:
    gone = make_group(13, "Gone", migrated_to=999)
    client = _client(
        entities=[gone],
        messages={
            -12: [tl.message(-12, 1, "unknown group", sender=1)],
            -13: [tl.message(-13, 1, "moved somewhere", sender=1)],
        },
    )
    unknown = db.upsert_chat(conn, ChatRow(id=-12, type="group", source_id="chat:-12"))
    moved = db.upsert_chat(conn, ChatRow(id=-13, type="group", source_id="chat:-13"))
    with caplog.at_level("WARNING", logger="grepogram.sync"):
        first = await sync.sync_chat(client, conn, unknown, Source(chat=-12), SyncBudget())
        second = await sync.sync_chat(client, conn, moved, Source(chat=-13), SyncBudget())
    assert first.migrated_to is None and _texts(conn, -12) == {1: "unknown group"}
    assert second.migrated_to is None and _texts(conn, -13) == {1: "moved somewhere"}
    stored = db.get_chat(conn, -13)
    assert stored is not None and stored.migrated_to is None
    messages = [record.getMessage() for record in caplog.records]
    assert any("cannot check for migration" in m for m in messages)
    assert any("cannot be resolved" in m for m in messages)


# --- peer ids --------------------------------------------------------------------------------


WORK = "work"
WORK_ALICE_SOURCE = Source(chat="@alice", account=WORK)


def _work_dm(conn: sqlite3.Connection) -> ChatRow:
    """Alice's private chat as a second account stores it, after the default account's.

    The default account's row already holds id 1, so the work account's row of the same peer is
    filed under a synthetic id — the one shape in which a row id and a Telegram id differ.
    """
    db.upsert_chat(
        conn,
        ChatRow(id=ALICE_ID, type="user", title="Alice", username="alice", source_id="chat:@alice"),
    )
    chat = db.upsert_chat(
        conn,
        ChatRow(
            id=ALICE_ID,
            type="user",
            title="Alice",
            username="alice",
            source_id=WORK_ALICE_SOURCE.id,
            scope=WORK,
        ),
        WORK,
    )
    assert (chat.id, chat.peer_id, chat.scope) == (db.SYNTHETIC_BASE, ALICE_ID, WORK)
    return chat


async def test_a_dm_under_a_synthetic_id_syncs_through_its_peer_id(
    conn: sqlite3.Connection,
) -> None:
    """Telegram is asked for peer 1; the rows land under the work account's own row, and the
    default account's conversation with the same person is left exactly as it was."""
    chat = _work_dm(conn)
    client = _client(
        messages={
            ALICE_ID: [
                tl.message(ALICE_ID, 1, "hello from work"),
                tl.message(ALICE_ID, 2, "answer", reply_to=tl.reply_header(1, reply_to_peer=1)),
            ]
        }
    )
    synced = await sync.sync_chat(client, conn, chat, WORK_ALICE_SOURCE, SyncBudget())
    assert synced.new == 2
    assert [kw["chat_id"] for kw in _fetch_calls(client, ALICE_ID)] == [ALICE_ID]
    assert _fetch_calls(client, chat.id) == []
    assert _texts(conn, chat.id) == {1: "hello from work", 2: "answer"}
    assert _texts(conn, ALICE_ID) == {}
    first, second = db.get_messages(conn, chat.id)
    assert first.from_id == ALICE_ID, "an incoming private message comes from the peer"
    assert second.reply_to_msg_id == 1, "a reply header naming the peer is an in-chat reply"
    stored = db.get_chat(conn, chat.id)
    assert stored is not None and stored.last_msg_id == 2


async def test_a_dm_under_a_synthetic_id_is_swept_by_its_peer_id(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    chat = _work_dm(conn)
    client = _client(messages={ALICE_ID: _talk(101, 102, 103)})
    await sync.sync_chat(client, conn, chat, WORK_ALICE_SOURCE, SyncBudget())
    client.messages[ALICE_ID] = [m for m in client.messages[ALICE_ID] if m.id != 102]
    report = await _prune(client, conn, paths, _cfg(), chat_id=chat.id, account=WORK)
    assert (report.removed, report.checked) == (1, 3)
    assert _swept(client) == [ALICE_ID]
    assert _texts(conn, chat.id) == {101: "m101", 103: "m103"}


async def test_a_source_of_another_account_cannot_fetch_a_scoped_chat(
    conn: sqlite3.Connection,
) -> None:
    """A private chat is its account's own: a source of the default account asking for the work
    account's row would read the default account's history into it."""
    chat = _work_dm(conn)
    client = _client(messages={ALICE_ID: [tl.message(ALICE_ID, 1, "not yours")]})
    with pytest.raises(ValueError, match="work's own user"):
        await sync.sync_chat(client, conn, chat, ALICE_SOURCE, SyncBudget())
    assert client.calls == []
    assert _texts(conn, chat.id) == {}


async def test_a_sync_run_skips_a_source_of_an_account_it_has_no_client_for(
    conn: sqlite3.Connection, paths: Paths, caplog: pytest.LogCaptureFixture
) -> None:
    """The run holds the default account's client alone, so the work account's source is not
    resolved at all — neither read through the wrong session nor filed under ``default`` — and
    the other sources go on."""
    chat = _work_dm(conn)
    client = _client(messages={ALICE_ID: [tl.message(ALICE_ID, 1, "hi")]})
    cfg = _cfg(Source(chat="@alice", account=WORK), ARG_SOURCE)
    client.messages[ARG_ID] = [tl.message(ARG_ID, 1, "still synced", sender=2)]
    with caplog.at_level(logging.WARNING, logger="grepogram.sources"):
        await _run(client, conn, paths, cfg)
    assert "account work has no signed-in client" in caplog.text
    assert _texts(conn, ARG_ID) == {1: "still synced"}
    assert _texts(conn, ALICE_ID) == {} and _texts(conn, chat.id) == {}


async def test_a_sync_run_skips_a_scoped_chat_another_accounts_source_names(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Should a resolve ever hand the run another account's private chat under a source it does
    not belong to, the run does not fall over on it: the chat is reported and the others go on."""
    chat = _work_dm(conn)
    default_row = db.get_chat(conn, ALICE_ID)
    assert default_row is not None
    client = _client(messages={ALICE_ID: [tl.message(ALICE_ID, 1, "hi")]})
    cfg = _cfg(Source(chat="@alice", account=WORK), ARG_SOURCE)
    client.messages[ARG_ID] = [tl.message(ARG_ID, 1, "still synced", sender=2)]
    arg = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup", source_id=ARG_SOURCE.id))
    misfiled = dataclasses.replace(default_row, source_id=WORK_ALICE_SOURCE.id)

    async def resolved(*_: object) -> sources.Resolution:
        return sources.Resolution(chats=[misfiled, arg])

    monkeypatch.setattr(sync, "resolve_sources", resolved)
    report = await _run(client, conn, paths, cfg)
    assert any("default's own user" in warning for warning in report.warnings)
    assert _texts(conn, ARG_ID) == {1: "still synced"}
    assert _texts(conn, ALICE_ID) == {} and _texts(conn, chat.id) == {}


async def test_a_scoped_legacy_group_migrating_to_a_supergroup_still_links(
    conn: sqlite3.Connection,
) -> None:
    """The work account's copy of a legacy group sits under a synthetic id; the migration is
    still read off its peer id and the supergroup it became is one shared row, id = peer id."""
    db.upsert_chat(conn, ChatRow(id=OLD_ID, type="group", title="Old group", source_id="chat:-10"))
    source = Source(chat=OLD_ID, account=WORK)
    old = db.upsert_chat(
        conn,
        ChatRow(id=OLD_ID, type="group", title="Old group", source_id=source.id, scope=WORK),
        WORK,
    )
    assert old.id == db.SYNTHETIC_BASE and old.peer_id == OLD_ID
    client = _client(messages={OLD_ID: [tl.message(OLD_ID, 1, "old times", sender=1)]})
    synced = await sync.sync_chat(client, conn, old, source, SyncBudget())
    assert ("get_entity", {"key": OLD_ID}) in client.calls
    assert synced.migrated_to is not None
    assert (synced.migrated_to.id, synced.migrated_to.peer_id) == (GEORGIA_ID, GEORGIA_ID)
    assert synced.migrated_to.scope == "" and synced.migrated_to.source_id == source.id
    assert synced.chat.id == old.id and synced.chat.migrated_to == GEORGIA_ID
    assert _texts(conn, old.id) == {1: "old times"}
    default_group = db.get_chat(conn, OLD_ID)
    assert default_group is not None and default_group.migrated_to is None


def test_a_chat_built_from_an_entity_carries_the_account_it_came_through() -> None:
    """Never the default account's scope by omission: a user another account reached is that
    account's row, while a channel is shared whichever account reached it."""
    user = sync._chat_row_from_entity(ALICE, None, WORK)
    assert (user.id, user.peer_id, user.scope) == (ALICE_ID, ALICE_ID, WORK)
    group = sync._chat_row_from_entity(OLD_GROUP, None, WORK)
    assert group.scope == WORK
    channel = sync._chat_row_from_entity(NEWS, "chat:@news", WORK)
    assert (channel.peer_id, channel.scope) == (NEWS_ID, "")


# --- several accounts ------------------------------------------------------------------------


WORK_ME = make_user(43, "Worker", username="worker")
PRIV = make_channel(300, "Private club", megagroup=True)
PRIV_ID = -1000000000300
BOB_ID = 2


def _world() -> FakeWorld:
    """Two accounts' Telegram: a public channel, a private group, and two people.

    The channel and the group have one history whichever account reads them; the private chats
    are each account's own and are handed to :meth:`FakeWorld.client` per account.
    """
    return FakeWorld(
        entities=[NEWS, PRIV, ALICE, BOB],
        messages={
            NEWS_ID: [tl.channel_post(NEWS_ID, i, f"news {i}") for i in (1, 2)],
            PRIV_ID: [tl.message(PRIV_ID, i, f"club {i}", sender=1) for i in (1, 2, 3)],
        },
    )


def _home(world: FakeWorld, *, members: list[Any] | None = None, **kwargs: Any) -> FakeClient:
    return world.client(
        DEFAULT_ACCOUNT,
        members=[NEWS, PRIV, ALICE] if members is None else members,
        me=ME,
        messages={ALICE_ID: [tl.message(ALICE_ID, 1, "home hello", sender=1)]},
        **kwargs,
    )


def _work(world: FakeWorld, *, members: list[Any] | None = None, **kwargs: Any) -> FakeClient:
    return world.client(
        WORK,
        members=[NEWS, PRIV, ALICE, BOB] if members is None else members,
        me=WORK_ME,
        messages={
            ALICE_ID: [
                tl.message(ALICE_ID, 7, "work hello", sender=1),
                tl.message(ALICE_ID, 8, "work reply", out=True),
            ],
            BOB_ID: [tl.message(BOB_ID, 1, "bob here", sender=2)],
        },
        **kwargs,
    )


async def _run_accounts(
    clients: dict[str, FakeClient],
    conn: sqlite3.Connection,
    paths: Paths,
    cfg: Config,
    *,
    only: list[str] | None = None,
) -> SyncReport:
    async with contextlib.AsyncExitStack() as stack:
        for account, client in clients.items():
            await stack.enter_async_context(tg.connected(client, account))
        return await sync.sync_all(clients, conn, cfg, paths, SyncBudget(), only=only)


def _meet(
    monkeypatch: pytest.MonkeyPatch, client: FakeClient, mine: asyncio.Event, theirs: asyncio.Event
) -> None:
    """Make ``client``'s every fetch wait until the other account has started one: two queues
    run one after the other would wait here for good (and time out)."""
    inner = client.iter_messages

    async def iter_messages(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        mine.set()
        await asyncio.wait_for(theirs.wait(), 5)
        async for message in inner(*args, **kwargs):
            yield message

    monkeypatch.setattr(client, "iter_messages", iter_messages)


def _history_fetches(client: FakeClient, chat_id: int) -> list[dict[str, object]]:
    return [kw for kw in _fetch_calls(client, chat_id) if kw["reverse"]]


async def test_two_accounts_sync_concurrently_into_one_index(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One run, two sessions: each account's sources through its own client, both queues at
    once, and the shared channel both cover fetched once — by its primary source's account."""
    world = _world()
    home, work = _home(world), _work(world)
    started = {DEFAULT_ACCOUNT: asyncio.Event(), WORK: asyncio.Event()}
    _meet(monkeypatch, home, started[DEFAULT_ACCOUNT], started[WORK])
    _meet(monkeypatch, work, started[WORK], started[DEFAULT_ACCOUNT])
    cfg = _cfg(
        Source(chat="@news"),
        Source(chat="@alice"),
        Source(chat="@news", account=WORK),
        Source(chat="@alice", account=WORK),
        Source(chat=BOB_ID, account=WORK),
    )

    report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    assert report.warnings == [] and report.unavailable == []
    assert len(_history_fetches(home, NEWS_ID)) == 1 and _fetch_calls(work, NEWS_ID) == []
    assert _texts(conn, NEWS_ID) == {1: "news 1", 2: "news 2"}
    assert db.chat_accounts(conn, NEWS_ID) == [DEFAULT_ACCOUNT, WORK]
    assert db.access_hash(conn, NEWS_ID, WORK) == FakeWorld.access_hash(WORK, NEWS_ID)
    assert db.access_hash(conn, NEWS_ID, WORK) != db.access_hash(conn, NEWS_ID, DEFAULT_ACCOUNT)
    home_alice = db.get_chat_by_peer(conn, ALICE_ID, DEFAULT_ACCOUNT)
    work_alice = db.get_chat_by_peer(conn, ALICE_ID, WORK)
    assert home_alice is not None and work_alice is not None and home_alice.id != work_alice.id
    assert _texts(conn, home_alice.id) == {1: "home hello"}
    assert _texts(conn, work_alice.id) == {7: "work hello", 8: "work reply"}
    reply = db.get_message(conn, work_alice.id, 8)
    assert reply is not None and (reply.from_id, reply.from_name) == (43, "Worker")
    bob = db.get_chat_by_peer(conn, BOB_ID, WORK)
    assert bob is not None and bob.scope == WORK
    assert db.get_chat_by_peer(conn, BOB_ID, DEFAULT_ACCOUNT) is None
    assert sorted(report.chats_done) == sorted([NEWS_ID, home_alice.id, work_alice.id, bob.id])
    assert report.new == 2 + 1 + 2 + 1
    assert [(a.name, a.user_id) for a in db.list_accounts(conn)] == [
        (DEFAULT_ACCOUNT, 42),
        (WORK, 43),
    ]
    assert db.unindexed_message_ids(conn, work_alice.id) == []


async def test_a_session_of_another_telegram_user_than_recorded_sits_the_run_out(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A work session swapped for another user's never stores that user's chats over the
    recorded one's: the account is left out with a warning and its record stays."""
    db.upsert_account(conn, AccountRow(name=WORK, user_id=99, display_name="Earlier"))
    world = _world()
    home, work = _home(world), _work(world)
    cfg = _cfg(Source(chat="@news"), Source(chat="@alice", account=WORK))

    report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    assert [c for c in work.calls if c[0] == "iter_messages"] == []
    assert db.get_chat_by_peer(conn, ALICE_ID, WORK) is None
    assert any(
        "work" in warning and "not user 99" in warning and "accounts rm work" in warning
        for warning in report.warnings
    ), report.warnings
    assert _texts(conn, NEWS_ID) == {1: "news 1", 2: "news 2"}
    assert [(a.name, a.user_id) for a in db.list_accounts(conn)] == [
        (DEFAULT_ACCOUNT, 42),
        (WORK, 99),
    ]


async def test_a_refused_primary_account_falls_back_to_another_that_reaches_the_chat(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The default account still lists the private group, but Telegram refuses it its history;
    the work account is still in it. The group is one shared row whose primary source is the
    default account's, so the run takes it through the work account instead of reporting it
    unavailable — every run, without the primary ever moving to the work account's source."""
    world = _world()
    cfg = _cfg(Source(chat=PRIV_ID), Source(chat=PRIV_ID, account=WORK))
    for _ in range(2):
        home = _home(world, failures={PRIV_ID: errors.ChannelPrivateError(request=None)})
        work = _work(world)

        report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

        assert report.chats_done == [PRIV_ID] and report.unavailable == []
        stored = db.get_chat(conn, PRIV_ID)
        assert stored is not None and not stored.unavailable
        assert stored.source_id == "chat:-1000000000300", "the primary never flips"
        assert len(_history_fetches(work, PRIV_ID)) == 1
        assert report.warnings == [
            f"account {DEFAULT_ACCOUNT}: chat {PRIV_ID} (Private club): Telegram refused it "
            f"through account {DEFAULT_ACCOUNT}; fetched through account {WORK} instead"
        ]
    assert _texts(conn, PRIV_ID) == {1: "club 1", 2: "club 2", 3: "club 3"}


async def test_an_account_that_left_the_group_resolves_it_by_its_stored_hash(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """After a first sync by both accounts, the default account leaves the group: it has no
    dialog with it any more, but the index remembers the hash it addresses it by, so its source
    still resolves and stays the primary — and the refused fetch goes through the work account."""
    world = _world()
    cfg = _cfg(Source(chat=PRIV_ID), Source(chat=PRIV_ID, account=WORK))
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    world.messages[PRIV_ID].append(tl.message(PRIV_ID, 4, "club 4", sender=1))
    home = _home(world, members=[NEWS, ALICE])
    work = _work(world)

    report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    assert report.chats_done == [PRIV_ID] and report.new == 1
    assert _texts(conn, PRIV_ID)[4] == "club 4"
    assert ("get_entity", {"key": PRIV_ID}) in home.calls, "resolved by the stored hash"
    stored = db.get_chat(conn, PRIV_ID)
    assert stored is not None and stored.source_id == "chat:-1000000000300"
    assert report.warnings == [
        f"account {DEFAULT_ACCOUNT}: chat {PRIV_ID} (Private club): Telegram refused it "
        f"through account {DEFAULT_ACCOUNT}; fetched through account {WORK} instead"
    ]


async def test_a_primary_account_that_cannot_resolve_the_chat_at_all_keeps_it(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The default account's source names a group it has no dialog with and no stored hash
    for, so its source does not resolve; the work account has no source of its own this run —
    yet the index remembers the hash the work account reaches the group by. The chat stays the
    default source's and is fetched through the work account, whose client never reads a
    dialog to find it."""
    world = _world()
    home = _home(world, members=[NEWS, ALICE])
    work = _work(world)
    source = Source(chat=PRIV_ID)
    db.upsert_chat(
        conn, ChatRow(id=PRIV_ID, type="supergroup", title="Private club", source_id=source.id)
    )
    db.set_source_chats(conn, source.id, [PRIV_ID])
    db.set_chat_access(conn, PRIV_ID, WORK, access_hash=FakeWorld.access_hash(WORK, PRIV_ID))

    for _ in range(2):
        report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, _cfg(source))

        assert report.chats_done == [PRIV_ID]
        stored = db.get_chat(conn, PRIV_ID)
        assert stored is not None and stored.source_id == source.id
        assert report.warnings == [
            f"account {DEFAULT_ACCOUNT}: source {source.id} did not resolve (no dialog with id "
            f"{PRIV_ID}: Could not find the input entity for {PRIV_ID}); it keeps the chats it "
            "already covered",
        ], "one warning for one cause: the source's own account cannot address the chat"
    assert _texts(conn, PRIV_ID) == {1: "club 1", 2: "club 2", 3: "club 3"}
    assert [name for name, _ in work.calls if name in ("get_dialogs", "get_entity")] == []
    assert PRIV_ID in work.resolved and PRIV_ID not in home.resolved


async def test_a_chat_every_account_is_refused_stays_unavailable(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Both accounts synced the group once and have left it since: each still resolves it by
    its stored hash, and each is refused. It is reported unavailable, as a single account's run
    would report it, and what was fetched before stays."""
    world = _world()
    cfg = _cfg(Source(chat=PRIV_ID), Source(chat=PRIV_ID, account=WORK))
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    home = _home(world, members=[NEWS, ALICE])
    work = _work(world, members=[NEWS, ALICE, BOB])

    report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    assert report.unavailable == [PRIV_ID] and report.chats_done == []
    assert _texts(conn, PRIV_ID) == {1: "club 1", 2: "club 2", 3: "club 3"}
    stored = db.get_chat(conn, PRIV_ID)
    assert stored is not None and stored.unavailable
    assert stored.source_id == "chat:-1000000000300"


async def test_a_private_chat_is_never_fetched_through_another_account(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Only a shared chat falls back: a private chat refused to its own account is that
    account's alone, and another account's history with the same person is another chat."""
    world = _world()
    home = _home(world, failures={ALICE_ID: errors.ChatForbiddenError(request=None)})
    work = _work(world)
    cfg = _cfg(Source(chat="@alice"), Source(chat="@alice", account=WORK))

    report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    home_alice = db.get_chat_by_peer(conn, ALICE_ID, DEFAULT_ACCOUNT)
    work_alice = db.get_chat_by_peer(conn, ALICE_ID, WORK)
    assert home_alice is not None and work_alice is not None
    assert report.unavailable == [home_alice.id]
    assert _texts(conn, home_alice.id) == {}
    assert _texts(conn, work_alice.id) == {7: "work hello", 8: "work reply"}
    assert len(_history_fetches(work, ALICE_ID)) == 1, "its own chat, once"


async def test_a_flood_wait_stops_one_account_while_the_other_finishes(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A flood wait is about the account: the default account's queue stops at the chat it hit
    and leaves the rest for the next run, while the work account's queue runs to its end."""
    world = _world()
    home = _home(world, failures={NEWS_ID: errors.FloodWaitError(request=None, capture=600)})
    work = _work(world)
    cfg = _cfg(
        Source(chat="@news"),
        Source(chat="@alice"),
        Source(chat=BOB_ID, account=WORK),
        Source(chat="@alice", account=WORK),
    )

    report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    home_alice = db.get_chat_by_peer(conn, ALICE_ID, DEFAULT_ACCOUNT)
    work_alice = db.get_chat_by_peer(conn, ALICE_ID, WORK)
    bob = db.get_chat_by_peer(conn, BOB_ID, WORK)
    assert home_alice is not None and work_alice is not None and bob is not None
    assert report.chats_remaining == [NEWS_ID, home_alice.id]
    assert sorted(report.chats_done) == sorted([bob.id, work_alice.id])
    assert _fetch_calls(home, ALICE_ID) == [], "the rest of the stopped queue waits"
    assert _texts(conn, bob.id) == {1: "bob here"}
    assert report.warnings == [
        f"account {DEFAULT_ACCOUNT}: flood wait: Telegram asks to wait 600s before more history "
        "requests; run sync again later"
    ]


async def test_only_limits_the_run_to_the_chats_the_named_sources_cover(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """``only`` narrows the fetch, not the resolve: the named sources' chats are fetched through
    their primary source's account — the channel the work source names is the default
    account's to fetch — and everything else is left for a full run."""
    world = _world()
    home, work = _home(world), _work(world)
    work_news = Source(chat="@news", account=WORK)
    cfg = _cfg(
        Source(chat="@news"),
        Source(chat="@alice"),
        work_news,
        Source(chat=BOB_ID, account=WORK),
    )

    report = await _run_accounts(
        {DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg, only=[work_news.id]
    )

    assert report.chats_done == [NEWS_ID]
    assert _texts(conn, NEWS_ID) == {1: "news 1", 2: "news 2"}
    assert _fetch_calls(work, NEWS_ID) == [] and len(_history_fetches(home, NEWS_ID)) == 1
    bob = db.get_chat_by_peer(conn, BOB_ID, WORK)
    assert bob is not None, "resolved like every source"
    assert db.message_counts(conn) == {NEWS_ID: 2}
    news = db.get_chat(conn, NEWS_ID)
    assert news is not None and news.source_id == "chat:@news", "the primary did not move"


async def test_only_reports_no_unresolved_source_it_was_not_asked_about(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Every source is resolved whatever ``only`` names, but a run limited to some — a research
    run fetching the chats it just added — warns about theirs alone; a full run still says a
    source did not resolve."""
    world = _world()
    news, gone = Source(chat="@news"), Source(chat="@gone_for_good")
    cfg = _cfg(news, gone)

    limited = await _run_accounts({DEFAULT_ACCOUNT: _home(world)}, conn, paths, cfg, only=[news.id])
    full = await _run_accounts({DEFAULT_ACCOUNT: _home(world)}, conn, paths, cfg)

    assert limited.chats_done == [NEWS_ID] and limited.warnings == []
    [warning] = full.warnings
    assert f"source {gone.id} did not resolve" in warning


async def test_a_rejected_session_names_its_account(conn: sqlite3.Connection, paths: Paths) -> None:
    """Several clients run inside one ``connected`` block each, and none of them can tell whose
    session a rejection came from — so the run says it, with that account's ``auth`` hint."""
    world = _world()
    home = _home(world)
    work = _work(world, failures={BOB_ID: errors.AuthKeyUnregisteredError(request=None)})
    cfg = _cfg(Source(chat="@news"), Source(chat=BOB_ID, account=WORK))

    with pytest.raises(tg.AuthRequired) as raised:
        await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    assert raised.value.account == WORK
    assert raised.value.hint == "run: grepogram auth --account work"


async def test_a_flood_wait_resolving_one_account_stops_only_that_account(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A flood wait while the work account's sources are resolved stops the work account alone:
    its chats wait for the next run, keep their coverage and their primary, and the default
    account's run goes on — it used to end every account's sync with a traceback."""
    world = _world()
    cfg = _cfg(
        Source(chat="@news"),
        Source(chat=BOB_ID, account=WORK),
        Source(chat="@news", account=WORK),
    )
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    bob = db.get_chat_by_peer(conn, BOB_ID, WORK)
    assert bob is not None
    world.messages[NEWS_ID].append(tl.channel_post(NEWS_ID, 3, "news 3"))
    flood = errors.FloodWaitError(request=None, capture=90)
    work = _work(world, responses={functions.messages.GetDialogFiltersRequest: flood})

    report = await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: work}, conn, paths, cfg)

    assert report.chats_done == [NEWS_ID] and report.new == 1
    assert report.chats_remaining == [bob.id], "flooded, so it is the next run's"
    assert report.warnings == [
        f"account {WORK}: flood wait: Telegram asks to wait 90s before more history requests; "
        "run sync again later"
    ]
    assert _fetch_calls(work, BOB_ID) == []
    assert db.chat_source_ids(conn, NEWS_ID) == ["chat:@news", "work/chat:@news"]
    assert db.chat_source_ids(conn, bob.id) == ["work/chat:2"]


async def test_a_flood_wait_on_one_accounts_get_me_leaves_the_others_running(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The very first request of the work account is flood-limited: it sits the run out with a
    warning and its chats are the next run's, while the default account syncs as usual."""
    world = _world()
    cfg = _cfg(Source(chat="@news"), Source(chat=BOB_ID, account=WORK))
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    bob = db.get_chat_by_peer(conn, BOB_ID, WORK)
    assert bob is not None
    work = _work(world)

    async def flooded() -> None:
        raise errors.FloodWaitError(request=None, capture=45)

    monkeypatch.setattr(work, "get_me", flooded)

    report = await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: work}, conn, paths, cfg)

    assert report.chats_done == [NEWS_ID] and report.chats_remaining == [bob.id]
    assert report.warnings == [
        f"account {WORK}: flood wait: Telegram asks to wait 45s before asking who the account "
        "is; it sat this pass out"
    ], "worded like every other pass that asks who an account is (accounts.ask_account)"
    assert [name for name, _ in work.calls] == ["connect", "is_user_authorized", "disconnect"]


async def test_a_telegram_error_resolving_an_account_keeps_its_primary(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The work account's source comes first in the config, so the channel is its to fetch.
    When Telegram fails the work account's resolve, the default account's source — which
    resolves — must not take the channel over for the run and hand it back the next: it stays
    the work source's, and the work account still fetches it by the hash the index stores."""
    world = _world()
    cfg = _cfg(Source(chat="@news", account=WORK), Source(chat="@news"))
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    world.messages[NEWS_ID].append(tl.channel_post(NEWS_ID, 3, "news 3"))
    broken = errors.RPCError(request=None, message="INTERNAL_SERVER_ERROR", code=500)
    home = _home(world)
    work = _work(world, responses={functions.messages.GetDialogFiltersRequest: broken})

    report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    news = db.get_chat(conn, NEWS_ID)
    assert news is not None and news.source_id == "work/chat:@news"
    assert report.chats_done == [NEWS_ID] and _texts(conn, NEWS_ID)[3] == "news 3"
    assert len(_history_fetches(work, NEWS_ID)) == 1 and _fetch_calls(home, NEWS_ID) == []
    [warning] = report.warnings
    assert warning.startswith(f"account {WORK}: its sources could not be resolved (")


async def test_a_rejected_session_while_resolving_names_its_account(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Every client runs inside its own ``connected`` block; left to unwind, the error would be
    claimed by the account connected last. The resolve names the account it was reading."""
    world = _world()
    dead = errors.AuthKeyUnregisteredError(request=None)
    home = _home(world, responses={functions.messages.GetDialogFiltersRequest: dead})
    work = _work(world)
    cfg = _cfg(Source(chat="@news"), Source(chat=BOB_ID, account=WORK))

    with pytest.raises(tg.AuthRequired) as raised:
        await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    assert raised.value.account == DEFAULT_ACCOUNT


async def test_an_absent_accounts_chats_keep_their_primary_and_are_reported(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """With the work account signed out, the channel its source owns is fetched through the
    default account, which reaches it too — and stays the work source's, so nothing moves back
    when the work account signs in again. Its private chat with Bob no account of this run
    reaches: it is said so once, not listed as remaining, which a rerun would not change."""
    world = _world()
    cfg = _cfg(
        Source(chat="@news", account=WORK), Source(chat="@news"), Source(chat=BOB_ID, account=WORK)
    )
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    world.messages[NEWS_ID].append(tl.channel_post(NEWS_ID, 3, "news 3"))

    report = await _run_accounts({DEFAULT_ACCOUNT: _home(world)}, conn, paths, cfg)

    news = db.get_chat(conn, NEWS_ID)
    assert news is not None and news.source_id == "work/chat:@news"
    assert report.chats_done == [NEWS_ID] and _texts(conn, NEWS_ID)[3] == "news 3"
    assert report.chats_remaining == []
    assert report.warnings == [
        "1 chats were not fetched: no account in this run reaches them, and account work "
        "itself is not signed in or not part of it"
    ]


async def test_a_public_chat_outside_the_dialogs_is_read_by_its_stored_hash(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The work account reads the public channel without joining it, so it has no dialog: the
    first sync resolves ``@news`` by name; every later one addresses the stored chat by the hash
    it recorded, and never asks Telegram to resolve the name again."""
    world = _world()
    cfg = _cfg(Source(chat="@news", account=WORK))
    first = _work(world, members=[ALICE, BOB])
    await _run_accounts({WORK: first}, conn, paths, cfg)
    assert ("get_entity", {"key": "@news"}) in first.calls
    world.messages[NEWS_ID].append(tl.channel_post(NEWS_ID, 3, "news 3"))
    again = _work(world, members=[ALICE, BOB])

    report = await _run_accounts({WORK: again}, conn, paths, cfg)

    assert report.chats_done == [NEWS_ID] and _texts(conn, NEWS_ID)[3] == "news 3"
    assert ("get_entity", {"key": "@news"}) not in again.calls
    assert ("get_entity", {"key": NEWS_ID}) in again.calls


VAULT = make_channel(310, "Vault")
VAULT_ID = -1000000000310


async def test_a_fallback_fetch_labels_its_own_warnings_with_its_account(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The work account fetched the channel the default account was refused; the comments the
    work account could not reach are the work account's warning, not the default one's."""
    world = FakeWorld(
        entities=[VAULT], messages={VAULT_ID: [tl.channel_post(VAULT_ID, 1, "vault 1")]}
    )
    refused = errors.ChannelPrivateError(request=None)
    home = world.client(
        DEFAULT_ACCOUNT,
        members=[VAULT],
        me=ME,
        responses={functions.channels.GetFullChannelRequest: refused},
    )
    work = world.client(
        WORK,
        members=[VAULT],
        me=WORK_ME,
        responses={functions.channels.GetFullChannelRequest: _full_channel(311, chats=[])},
    )
    cfg = _cfg(Source(chat=VAULT_ID, comments=True), Source(chat=VAULT_ID, account=WORK))

    report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    assert report.chats_done == [VAULT_ID]
    assert report.warnings[0] == (
        f"account {DEFAULT_ACCOUNT}: chat {VAULT_ID} (Vault): Telegram refused it through "
        f"account {DEFAULT_ACCOUNT}; fetched through account {WORK} instead"
    )
    assert report.warnings[1].startswith(
        f"account {WORK}: comments of channel {VAULT_ID} (Vault) are unavailable"
    )
    assert len(report.warnings) == 2


async def test_a_flood_wait_on_the_fallback_account_stops_that_account(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The default account is refused both shared chats; the work account, asked in its place
    for the first, is flood-limited — so it is not asked for the second, which is reported as
    the default account's refusal left it, and the flood wait is the work account's warning."""
    world = _world()
    for chat_id, source in ((PRIV_ID, f"chat:{PRIV_ID}"), (NEWS_ID, "chat:@news")):
        db.upsert_chat(conn, ChatRow(id=chat_id, type="supergroup", source_id=source))
        db.set_source_chats(conn, source, [chat_id])
        db.set_chat_access(conn, chat_id, WORK, access_hash=FakeWorld.access_hash(WORK, chat_id))
    refused = errors.ChannelPrivateError(request=None)
    home = _home(world, failures={PRIV_ID: refused, NEWS_ID: refused})
    work = _work(world, failures={PRIV_ID: errors.FloodWaitError(request=None, capture=600)})
    cfg = _cfg(Source(chat=PRIV_ID), Source(chat="@news"))

    report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    assert sorted(report.unavailable) == sorted([PRIV_ID, NEWS_ID])
    assert len(_fetch_calls(work, PRIV_ID)) == 1 and _fetch_calls(work, NEWS_ID) == []
    assert report.warnings == [
        f"account {WORK}: flood wait: Telegram asks to wait 600s before more history requests; "
        "run sync again later"
    ]


def _held(
    monkeypatch: pytest.MonkeyPatch, client: FakeClient, peak: list[int], pause: float = 0.01
) -> None:
    """Make ``client``'s fetches yield between messages and record in ``peak[0]`` the most of
    them that were ever running at once."""
    inner = client.iter_messages
    running = 0

    async def iter_messages(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        nonlocal running
        running += 1
        peak[0] = max(peak[0], running)
        try:
            await asyncio.sleep(pause)
            async for message in inner(*args, **kwargs):
                await asyncio.sleep(pause)
                yield message
        finally:
            running -= 1

    monkeypatch.setattr(client, "iter_messages", iter_messages)


def _delayed(
    monkeypatch: pytest.MonkeyPatch, client: FakeClient, chat_id: int, pause: float
) -> None:
    """Make ``client``'s fetch of ``chat_id`` wait ``pause`` seconds before it asks anything."""
    inner = client.iter_messages

    async def iter_messages(entity: Any, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        if client._peer_id(entity) == chat_id:
            await asyncio.sleep(pause)
        async for message in inner(entity, *args, **kwargs):
            yield message

    monkeypatch.setattr(client, "iter_messages", iter_messages)


async def test_a_fallback_through_another_account_waits_for_that_account_s_own_fetch(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default account is refused the shared group and the work account stands in while its
    own queue fetches its private chat: one client never runs two fetches at once."""
    world = _world()
    cfg = _cfg(
        Source(chat=PRIV_ID), Source(chat=PRIV_ID, account=WORK), Source(chat=BOB_ID, account=WORK)
    )
    home = _home(world, failures={PRIV_ID: errors.ChannelPrivateError(request=None)})
    work = _work(world)
    peak = [0]
    _held(monkeypatch, work, peak)

    report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    assert peak == [1], "the fallback took its turn after the work account's own fetch"
    assert len(_history_fetches(work, PRIV_ID)) == 1 and report.unavailable == []
    assert _texts(conn, PRIV_ID) == {1: "club 1", 2: "club 2", 3: "club 3"}
    assert _texts(conn, BOB_ID) == {1: "bob here"}


async def test_a_fallback_never_asks_through_an_account_flood_stopped_while_it_waited(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The work account's own fetch is running when the default account is refused the shared
    group; that fetch then hits a flood wait. The fallback, waiting for the work account's turn,
    finds it stopped and sends nothing through it."""
    world = _world()
    cfg = _cfg(
        Source(chat=PRIV_ID), Source(chat=PRIV_ID, account=WORK), Source(chat=BOB_ID, account=WORK)
    )
    home = _home(world, failures={PRIV_ID: errors.ChannelPrivateError(request=None)})
    work = _work(world, failures={BOB_ID: errors.FloodWaitError(request=None, capture=60)})
    _delayed(monkeypatch, home, PRIV_ID, 0.02)
    _delayed(monkeypatch, work, BOB_ID, 0.05)

    report = await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    assert _fetch_calls(work, PRIV_ID) == [], "not one request through a stopped account"
    assert report.unavailable == [PRIV_ID]
    assert any("wait 60s" in warning for warning in report.warnings)


def _slow(monkeypatch: pytest.MonkeyPatch, client: FakeClient, pause: float = 0.01) -> None:
    """Make ``client`` yield to the event loop between messages, as a network fetch does."""
    inner = client.iter_messages

    async def iter_messages(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        async for message in inner(*args, **kwargs):
            await asyncio.sleep(pause)
            yield message

    monkeypatch.setattr(client, "iter_messages", iter_messages)


def _indexed_cleanly(conn: sqlite3.Connection, chat_id: int) -> bool:
    return (
        bool(db.message_counts(conn).get(chat_id))
        and db.unindexed_message_ids(conn, chat_id) == []
        and not index.unit_index_gaps(conn, chat_id)
    )


async def test_one_account_failing_leaves_the_others_committed_batches_indexed(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The work account's session dies mid-run: the run raises naming it, and the default
    account's queue — cancelled mid-fetch — indexes every batch it committed on its way out."""
    monkeypatch.setattr(sync, "BATCH_SIZE", 1)
    world = _world()
    world.messages[NEWS_ID] = [tl.channel_post(NEWS_ID, i, f"news {i}") for i in range(1, 40)]
    home = _home(world)
    dead = errors.AuthKeyUnregisteredError(request=None)
    work = _work(world, failures={BOB_ID: (0, dead)})
    _slow(monkeypatch, home)

    async def after_a_batch(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        while not db.message_counts(conn).get(NEWS_ID):
            await asyncio.sleep(0.005)
        async for message in failing(*args, **kwargs):
            yield message

    failing = work.iter_messages
    monkeypatch.setattr(work, "iter_messages", after_a_batch)
    cfg = _cfg(Source(chat="@news"), Source(chat=BOB_ID, account=WORK))

    with pytest.raises(tg.AuthRequired) as raised:
        await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    assert raised.value.account == WORK
    assert 0 < db.message_counts(conn)[NEWS_ID] < 39, "cancelled mid-fetch"
    assert _indexed_cleanly(conn, NEWS_ID)


async def test_cancelling_a_run_indexes_what_every_lane_committed_and_frees_the_lock(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An MCP call cancelled while both accounts fetch: each queue indexes what it committed,
    no worker is left writing, and the sync lock is free for the next run."""
    monkeypatch.setattr(sync, "BATCH_SIZE", 1)
    world = _world()
    world.messages[NEWS_ID] = [tl.channel_post(NEWS_ID, i, f"news {i}") for i in range(1, 40)]
    world.messages[PRIV_ID] = [tl.message(PRIV_ID, i, f"club {i}", sender=1) for i in range(1, 40)]
    home, work = _home(world), _work(world)
    _slow(monkeypatch, home)
    _slow(monkeypatch, work)
    cfg = _cfg(Source(chat="@news"), Source(chat=PRIV_ID, account=WORK))
    task = asyncio.create_task(_run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg))
    while not all(db.message_counts(conn).get(chat_id) for chat_id in (NEWS_ID, PRIV_ID)):
        await asyncio.sleep(0.005)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    for chat_id in (NEWS_ID, PRIV_ID):
        assert db.message_counts(conn)[chat_id] < 39, "cancelled mid-fetch"
        assert _indexed_cleanly(conn, chat_id)
    with SyncLock(paths):
        pass


async def test_two_accounts_failing_at_once_are_both_named(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run raises the first failure; the second is logged and noted on it, not lost."""

    async def dead(run: Any, lane: Any) -> None:
        raise tg.AuthRequired("Telegram rejected the session", lane.account)

    monkeypatch.setattr(sync, "_run_lane", dead)
    world = _world()
    cfg = _cfg(Source(chat="@news"), Source(chat=BOB_ID, account=WORK))

    with pytest.raises(tg.AuthRequired) as raised:
        await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)

    assert raised.value.account == DEFAULT_ACCOUNT
    assert any("grepogram auth --account work" in note for note in raised.value.__notes__)


async def test_a_message_allowance_holds_across_concurrent_accounts(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both queues gather a batch at once against one allowance; the first to store it holds
    the allowance and the other stores nothing — never a batch per account past the cap."""
    world = _world()
    world.messages[NEWS_ID] = [tl.channel_post(NEWS_ID, i, f"news {i}") for i in range(1, 11)]
    world.messages[PRIV_ID] = [tl.message(PRIV_ID, i, f"club {i}", sender=1) for i in range(1, 11)]
    home, work = _home(world), _work(world)
    started = {DEFAULT_ACCOUNT: asyncio.Event(), WORK: asyncio.Event()}
    _meet(monkeypatch, home, started[DEFAULT_ACCOUNT], started[WORK])
    _meet(monkeypatch, work, started[WORK], started[DEFAULT_ACCOUNT])
    _slow(monkeypatch, home)
    _slow(monkeypatch, work)
    cfg = _cfg(Source(chat="@news"), Source(chat=PRIV_ID, account=WORK))
    budget = SyncBudget(messages=6)

    async with contextlib.AsyncExitStack() as stack:
        for account, client in {DEFAULT_ACCOUNT: home, WORK: work}.items():
            await stack.enter_async_context(tg.connected(client, account))
        report = await sync.sync_all({DEFAULT_ACCOUNT: home, WORK: work}, conn, cfg, paths, budget)

    assert budget.spent == 6 and report.new == 6
    assert sum(db.message_counts(conn).values()) == 6
    assert sorted(report.chats_remaining) == sorted([NEWS_ID, PRIV_ID])


async def test_the_message_allowance_counts_comments_too(conn: sqlite3.Connection) -> None:
    """A channel's comment threads are new messages like its posts: the cap stops the fetch
    before the threads, and the posts come again with them next run."""
    client = _news_client()
    news = db.upsert_chat(conn, ChatRow(id=NEWS_ID, type="channel", source_id=NEWS_SOURCE.id))
    budget = SyncBudget(messages=2)

    synced = await sync.sync_chat(client, conn, news, NEWS_SOURCE, budget)

    discussion_new = 0 if synced.discussion is None else synced.discussion.new
    assert budget.spent == 2 and synced.new + discussion_new == 2
    assert not synced.complete
    resumed = await sync.sync_chat(client, conn, synced.chat, NEWS_SOURCE, SyncBudget())
    assert resumed.complete
    assert {m.msg_id for m in db.get_messages(conn, DISC_ID)} == {1, 2, 9}


# --- the sweep through several accounts ------------------------------------------------------


def _shared_club() -> Config:
    """Both accounts cover the private group, and both synced it."""
    return _cfg(Source(chat=PRIV_ID), Source(chat=PRIV_ID, account=WORK))


async def test_the_sweep_keeps_what_one_account_cannot_see_but_another_can(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The default account joined after the group began, and the group hides its history from
    new members: it sees messages 1 and 2 as empty. The work account reads them. An empty slot
    through one account is not a deletion while another account that reaches the chat still has
    the message — only what every one of them answers empty goes."""
    world = _world()
    cfg = _shared_club()
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    late = _home(world)
    late.messages[PRIV_ID] = [m for m in late.messages[PRIV_ID] if m.id == 3]
    work = _work(world)

    report = await _prune_accounts({DEFAULT_ACCOUNT: late, WORK: work}, conn, paths, cfg)

    assert (report.removed, report.checked) == (0, 3) and report.chats_done == [PRIV_ID]
    assert _texts(conn, PRIV_ID) == {1: "club 1", 2: "club 2", 3: "club 3"}
    work.messages[PRIV_ID] = [m for m in work.messages[PRIV_ID] if m.id != 2]

    report = await _prune_accounts({DEFAULT_ACCOUNT: late, WORK: work}, conn, paths, cfg)

    assert report.removed == 1 and _texts(conn, PRIV_ID) == {1: "club 1", 3: "club 3"}


async def test_the_sweep_removes_nothing_while_an_account_that_reaches_the_chat_is_absent(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    world = _world()
    cfg = _shared_club()
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    late = _home(world)
    late.messages[PRIV_ID] = [m for m in late.messages[PRIV_ID] if m.id == 3]

    report = await _prune_accounts({DEFAULT_ACCOUNT: late}, conn, paths, cfg)

    assert report.removed == 0 and report.chats_remaining == [PRIV_ID]
    assert _swept(late) == [], "not asked at all"
    [warning] = report.warnings
    assert warning.startswith(f"chat {PRIV_ID} (Private club): account work reaches it")
    assert _texts(conn, PRIV_ID) == {1: "club 1", 2: "club 2", 3: "club 3"}


async def test_a_flood_wait_on_a_shared_chat_stops_the_sweep_of_it(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    world = _world()
    cfg = _shared_club()
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    flooded = _home(world, failures={PRIV_ID: errors.FloodWaitError(request=None, capture=60)})
    work = _work(world)
    work.messages[PRIV_ID] = []

    report = await _prune_accounts({DEFAULT_ACCOUNT: flooded, WORK: work}, conn, paths, cfg)

    assert report.removed == 0 and report.chats_remaining == [PRIV_ID]
    assert report.warnings == [
        f"account {DEFAULT_ACCOUNT}: flood wait: Telegram asks to wait 60s before more "
        "requests; run `grepogram prune-deleted` again later"
    ]
    assert _texts(conn, PRIV_ID) == {1: "club 1", 2: "club 2", 3: "club 3"}


async def test_an_account_refused_the_chat_outright_is_still_a_witness(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The default account fetched the group's history and has since left it: Telegram refuses
    it the chat entirely. The work account may be a late joiner the group hides that history
    from, so its empty answer alone is no proof — nothing of the chat is removed, this run or
    any later one while the default account is still recorded as reaching it. Since no rerun
    changes that, the chat is reported held back, not as one to sweep again, and the warning
    names the account and the `accounts rm` that releases it."""
    world = _world()
    cfg = _shared_club()
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    left = _home(world, members=[NEWS, ALICE])
    work = _work(world)
    work.messages[PRIV_ID] = [m for m in work.messages[PRIV_ID] if m.id != 2]

    for _ in range(2):
        report = await _prune_accounts({DEFAULT_ACCOUNT: left, WORK: work}, conn, paths, cfg)

        assert report.removed == 0 and report.chats_held == [PRIV_ID]
        assert report.chats_remaining == []
        [warning] = report.warnings
        assert warning.startswith(
            f"account {DEFAULT_ACCOUNT}: chat {PRIV_ID} (Private club) is held back: Telegram "
            f"refuses it to account {DEFAULT_ACCOUNT} ("
        )
        assert "nothing was removed" in warning and "will not change that" in warning
        assert f"`grepogram accounts rm {DEFAULT_ACCOUNT}`" in warning
        assert _texts(conn, PRIV_ID) == {1: "club 1", 2: "club 2", 3: "club 3"}
        assert db.prune_cursor(conn, PRIV_ID) == 0


async def test_a_chat_every_witness_is_refused_is_left_to_carry_on_not_held(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """When no recorded account answers at all, the chat is out of everyone's reach rather than
    held back by one of them: each refusal is reported as Telegram gave it, no account is named
    as holding it, and the chat is one a later run (after a sync marks it unavailable) settles."""
    world = _world()
    cfg = _shared_club()
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    refused = {PRIV_ID: errors.ChannelPrivateError(request=None)}
    clients = {
        DEFAULT_ACCOUNT: _home(world, failures=refused),
        WORK: _work(world, failures=refused),
    }

    report = await _prune_accounts(clients, conn, paths, cfg)

    assert report.removed == 0 and report.chats_remaining == [PRIV_ID]
    assert report.chats_held == []
    assert len(report.warnings) == 2
    assert not any("held back" in warning for warning in report.warnings)
    assert _texts(conn, PRIV_ID) == {1: "club 1", 2: "club 2", 3: "club 3"}


# Every state a witness of the sweep can be in, as the default account, and whether its state
# lets message 2 go. Only an answer that leaves it empty does; everything else is "cannot tell".
_EMPTY = "answered empty"
_PRESENT = "answered present"
_ABSENT = "absent from the run"
_OTHER_USER = "another Telegram user"
_WITNESS_STATES: dict[str, bool] = {
    _EMPTY: True,
    _PRESENT: False,
    **{f"refused: {error.__name__}": False for error in accounts.UNAVAILABLE_ERRORS},
    "flood-stopped": False,
    _ABSENT: False,
    _OTHER_USER: False,
    "unaddressable peer": False,
}


def _witness(world: FakeWorld, conn: sqlite3.Connection, state: str) -> dict[str, FakeClient]:
    """The default account's client in ``state`` for the sweep of the private group, or no
    client at all when it is absent."""
    failures: dict[int, Exception] = {}
    if state.startswith("refused: "):
        # every class of UNAVAILABLE_ERRORS is an RPCError, built from the request it answers
        [refusal] = [e for e in accounts.UNAVAILABLE_ERRORS if state == f"refused: {e.__name__}"]
        rpc_error: Any = refusal
        failures[PRIV_ID] = rpc_error(request=None)
    elif state == "flood-stopped":
        failures[PRIV_ID] = errors.FloodWaitError(request=None, capture=60)
    elif state == "unaddressable peer":
        failures[PRIV_ID] = ValueError("Could not find the input entity")
    elif state == _ABSENT:
        return {}
    elif state == _OTHER_USER:
        db.upsert_account(conn, AccountRow(name=DEFAULT_ACCOUNT, user_id=99, display_name="Else"))
    home = _home(world, failures=failures)
    if state == _EMPTY:
        home.messages[PRIV_ID] = [m for m in home.messages[PRIV_ID] if m.id != 2]
    return {DEFAULT_ACCOUNT: home}


@pytest.mark.parametrize("state", list(_WITNESS_STATES))
async def test_the_sweep_through_one_account_deletes_only_on_its_empty_answer(
    conn: sqlite3.Connection, paths: Paths, state: str
) -> None:
    """The group is the default account's alone: message 2 goes only when that account answers
    it empty, and every other state keeps the whole chat."""
    world = _world()
    cfg = _cfg(Source(chat=PRIV_ID))
    await _run_accounts({DEFAULT_ACCOUNT: _home(world)}, conn, paths, cfg)

    report = await _prune_accounts(_witness(world, conn, state), conn, paths, cfg)

    deleted = _WITNESS_STATES[state]
    assert report.removed == int(deleted)
    assert sorted(_texts(conn, PRIV_ID)) == ([1, 3] if deleted else [1, 2, 3])
    if state in (_EMPTY, _PRESENT):
        assert report.chats_done == [PRIV_ID] and report.warnings == []
    elif state in (_ABSENT, _OTHER_USER):
        assert report.chats_unreachable == [PRIV_ID]
    else:
        assert report.chats_remaining == [PRIV_ID] and report.warnings


@pytest.mark.parametrize("state", list(_WITNESS_STATES))
async def test_the_sweep_through_two_accounts_deletes_only_when_both_answer_empty(
    conn: sqlite3.Connection, paths: Paths, state: str
) -> None:
    """Both accounts reach the group and the work account answers message 2 empty: it goes
    only when the default account answers it empty too. Refused, flood-stopped, absent, left
    out as another user or unable to address the peer, the default account cannot tell — and
    the chat keeps everything this run."""
    world = _world()
    cfg = _shared_club()
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    work = _work(world)
    work.messages[PRIV_ID] = [m for m in work.messages[PRIV_ID] if m.id != 2]

    report = await _prune_accounts({**_witness(world, conn, state), WORK: work}, conn, paths, cfg)

    deleted = _WITNESS_STATES[state]
    assert report.removed == int(deleted)
    assert sorted(_texts(conn, PRIV_ID)) == ([1, 3] if deleted else [1, 2, 3])
    if state in (_EMPTY, _PRESENT):
        assert report.chats_done == [PRIV_ID]
    elif state.startswith("refused: "):
        assert report.chats_held == [PRIV_ID] and report.chats_remaining == []
        [warning] = report.warnings
        assert "held back" in warning and f"accounts rm {DEFAULT_ACCOUNT}" in warning
    else:
        assert report.chats_remaining == [PRIV_ID] and report.chats_held == []
        assert report.warnings, "a chat kept for want of an answer says why"
        assert not any("held back" in warning for warning in report.warnings)


def _news_world() -> FakeWorld:
    """A public channel whose discussion group holds the three comments of :func:`_comments`."""
    comments = _comments()
    return FakeWorld(
        entities=[NEWS, DISC, ALICE, BOB],
        messages={NEWS_ID: _posts(), DISC_ID: [m for pool in comments.values() for m in pool]},
        comments=comments,
    )


def _news_reader(world: FakeWorld, account: str, **kwargs: Any) -> FakeClient:
    return world.client(
        account,
        members=[NEWS],
        me=ME if account == DEFAULT_ACCOUNT else WORK_ME,
        responses={
            functions.channels.GetFullChannelRequest: _full_channel(201, chats=[NEWS, DISC])
        },
        **kwargs,
    )


@pytest.mark.parametrize(
    "accounts_", [[DEFAULT_ACCOUNT], [DEFAULT_ACCOUNT, WORK]], ids=["one account", "two accounts"]
)
async def test_an_account_recorded_only_through_the_channel_is_a_witness_of_its_group(
    conn: sqlite3.Connection, paths: Paths, accounts_: list[str]
) -> None:
    """A discussion group is reached through its channel's link, so no account has an access row
    of its own for it: its witnesses are the accounts that reach the channel. Each one of them
    counts — refused the group, it cannot tell, and the comments stay; answering empty, they go."""
    world = _news_world()
    cfg = _cfg(*(Source(chat="@news", comments=True, account=name) for name in accounts_))
    await _run_accounts({name: _news_reader(world, name) for name in accounts_}, conn, paths, cfg)
    group = db.get_chat(conn, DISC_ID)
    assert group is not None and group.discussion_of == NEWS_ID
    assert db.chat_accounts(conn, DISC_ID) == [], "reached only through the channel"
    assert accounts.recorded_reach(conn, group) == accounts_
    assert sorted(_texts(conn, DISC_ID)) == [1, 2, 9]

    def gone_but_two(name: str, **kwargs: Any) -> FakeClient:
        client = _news_reader(world, name, **kwargs)
        client.messages[DISC_ID] = [m for m in client.messages[DISC_ID] if m.id != 2]
        return client

    refused = {DISC_ID: errors.ChannelPrivateError(request=None)}
    clients = {name: gone_but_two(name) for name in accounts_}
    clients[DEFAULT_ACCOUNT] = gone_but_two(DEFAULT_ACCOUNT, failures=refused)

    report = await _prune_accounts(clients, conn, paths, cfg, chat_id=NEWS_ID)

    assert report.removed == 0
    # alone, the refused account leaves the group out of every account's reach; beside one
    # that answers, it holds the group back until `accounts rm`
    assert DISC_ID in (
        report.chats_remaining if accounts_ == [DEFAULT_ACCOUNT] else report.chats_held
    )
    assert sorted(_texts(conn, DISC_ID)) == [1, 2, 9]

    clients = {name: gone_but_two(name) for name in accounts_}
    report = await _prune_accounts(clients, conn, paths, cfg, chat_id=NEWS_ID)

    assert report.removed == 1 and DISC_ID in report.chats_done
    assert sorted(_texts(conn, DISC_ID)) == [1, 9]


async def test_an_account_whose_client_cannot_address_the_chat_is_still_a_witness(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """A ``ValueError`` is the client failing to address the peer — a cache never warmed for
    it — and not Telegram refusing the account: that account may still read the message the
    other one answers empty, so nothing of the chat is removed this run."""
    world = _world()
    cfg = _shared_club()
    await _run_accounts({DEFAULT_ACCOUNT: _home(world), WORK: _work(world)}, conn, paths, cfg)
    lost = _home(world, failures={PRIV_ID: ValueError("Could not find the input entity")})
    work = _work(world)
    work.messages[PRIV_ID] = [m for m in work.messages[PRIV_ID] if m.id != 2]

    report = await _prune_accounts({DEFAULT_ACCOUNT: lost, WORK: work}, conn, paths, cfg)

    assert report.removed == 0 and report.chats_remaining == [PRIV_ID]
    assert report.warnings == [
        f"account {DEFAULT_ACCOUNT}: chat {PRIV_ID} (Private club): Could not find the input entity"
    ]
    assert _texts(conn, PRIV_ID) == {1: "club 1", 2: "club 2", 3: "club 3"}


async def test_a_world_client_reads_as_its_account() -> None:
    """The fake itself: per-account access hashes, and a private group refused to a
    non-member while a public channel reads without joining."""
    world = _world()
    outsider = world.client(WORK, members=[], me=WORK_ME, strict_entities=False)
    assert outsider.entities[NEWS_ID].access_hash == FakeWorld.access_hash(WORK, NEWS_ID)
    assert NEWS.access_hash != outsider.entities[NEWS_ID].access_hash
    assert [m.id async for m in outsider.iter_messages(NEWS_ID) if m is not None] == [2, 1]
    with pytest.raises(errors.ChannelPrivateError):
        [m async for m in outsider.iter_messages(PRIV_ID)]


# --- sync_all --------------------------------------------------------------------------------


async def test_sync_all_resolves_sources_and_runs_hooks(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _news_client(
        messages={
            ARG_ID: [tl.message(ARG_ID, i, f"m{i}", sender=1) for i in (1, 2)],
            NEWS_ID: _posts(2),
            ALICE_ID: [],
        }
    )
    seen: list[tuple[int, list[int]]] = []
    monkeypatch.setattr(
        sync, "on_chat_synced", lambda c, chat, cfg, ids: seen.append((chat.id, ids))
    )
    report = await _run(client, conn, paths, _cfg(ARG_SOURCE, NEWS_SOURCE, ALICE_SOURCE))
    assert report.new == 5
    assert sorted(report.chats_done) == sorted([ARG_ID, NEWS_ID, ALICE_ID])
    assert report.chats_remaining == []
    assert report.unavailable == []
    assert report.warnings == []
    assert {chat_id for chat_id, _ in seen} == {ARG_ID, NEWS_ID, DISC_ID}
    for chat_id, ids in seen:
        assert set(ids) == {m.id for m in db.get_messages(conn, chat_id)}
    assert db.get_chat(conn, DISC_ID) is not None
    assert all(c.last_sync_at is not None for c in db.list_chats(conn) if c.id != DISC_ID)


async def test_sync_all_orders_never_synced_first_then_oldest(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup", last_sync_at=200))
    db.upsert_chat(conn, ChatRow(id=NEWS_ID, type="channel", last_sync_at=100))
    client = _news_client(linked=None, messages={})
    await _run(client, conn, paths, _cfg(ARG_SOURCE, NEWS_SOURCE, ALICE_SOURCE))
    order = [
        kw["chat_id"] for name, kw in client.calls if name == "iter_messages" and kw["reverse"]
    ]
    assert order == [ALICE_ID, NEWS_ID, ARG_ID]


async def test_sync_all_budget_leaves_chats_remaining(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(
        messages={
            ARG_ID: [tl.message(ARG_ID, i, f"m{i}", sender=1) for i in range(1, 1201)],
            ALICE_ID: [tl.message(ALICE_ID, 1, "hi", sender=1)],
        }
    )
    cfg = _cfg(ARG_SOURCE, ALICE_SOURCE)
    async with tg.connected(client):
        report = await sync.sync_all(
            {DEFAULT_ACCOUNT: client},
            conn,
            cfg,
            paths,
            SyncBudget(10, clock=_clock(0, 0, 0, 100)),
        )
    assert report.new == sync.BATCH_SIZE
    assert report.chats_done == []
    assert report.chats_remaining == [ARG_ID, ALICE_ID]
    assert _arg_chat(conn).last_msg_id == sync.BATCH_SIZE
    assert db.message_counts(conn) == {ARG_ID: sync.BATCH_SIZE}
    resumed = await _run(client, conn, paths, cfg)
    assert resumed.new == 701
    assert sorted(resumed.chats_done) == sorted([ARG_ID, ALICE_ID])
    assert resumed.chats_remaining == []
    assert db.message_counts(conn) == {ARG_ID: 1200, ALICE_ID: 1}


async def test_sync_all_reports_unavailable_and_keeps_going(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(
        messages={ALICE_ID: [tl.message(ALICE_ID, 1, "hi", sender=1)]},
        failures={ARG_ID: errors.ChannelPrivateError(request=None)},
    )
    report = await _run(client, conn, paths, _cfg(ARG_SOURCE, ALICE_SOURCE))
    assert report.unavailable == [ARG_ID]
    assert report.chats_done == [ALICE_ID]
    assert report.new == 1
    assert _arg_chat(conn).unavailable


async def test_sync_all_stops_on_flood_wait_with_a_warning(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup", last_sync_at=100))
    db.upsert_chat(conn, ChatRow(id=NEWS_ID, type="channel", last_sync_at=200))
    client = _news_client(
        linked=None,
        messages={ALICE_ID: [tl.message(ALICE_ID, 1, "hi", sender=1)]},
        failures={ARG_ID: errors.FloodWaitError(request=None, capture=3600)},
    )
    report = await _run(client, conn, paths, _cfg(ARG_SOURCE, NEWS_SOURCE, ALICE_SOURCE))
    assert report.chats_done == [ALICE_ID]
    assert report.chats_remaining == [ARG_ID, NEWS_ID]
    assert len(report.warnings) == 1
    assert "flood wait" in report.warnings[0]
    assert "3600" in report.warnings[0]
    assert _fetch_calls(client, NEWS_ID) == []


async def test_sync_all_skips_a_chat_on_other_rpc_errors(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(
        messages={ALICE_ID: [tl.message(ALICE_ID, 1, "hi", sender=1)]},
        failures={ARG_ID: errors.ChatIdInvalidError(request=None)},
    )
    report = await _run(client, conn, paths, _cfg(ARG_SOURCE, ALICE_SOURCE))
    assert report.chats_done == [ALICE_ID]
    assert report.chats_remaining == [ARG_ID]
    assert report.unavailable == []
    assert len(report.warnings) == 1 and str(ARG_ID) in report.warnings[0]
    assert not _arg_chat(conn).unavailable


async def test_sync_all_raises_auth_required(conn: sqlite3.Connection, paths: Paths) -> None:
    with pytest.raises(tg.AuthRequired):
        await _run(_client(authorized=False), conn, paths, _cfg(ARG_SOURCE))
    revoked = _client(failures={ARG_ID: errors.AuthKeyUnregisteredError(request=None)})
    with pytest.raises(tg.AuthRequired):
        await _run(revoked, conn, paths, _cfg(ARG_SOURCE))


async def test_sync_all_refuses_while_another_sync_holds_the_lock(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(messages={})
    with SyncLock(paths):
        with pytest.raises(SyncInProgress):
            await _run(client, conn, paths, _cfg(ARG_SOURCE))
    assert _fetch_calls(client, ARG_ID) == []
    report = await _run(client, conn, paths, _cfg(ARG_SOURCE))
    assert report.chats_done == [ARG_ID]


async def test_sync_all_reads_a_config_loader_once_the_lock_is_held(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The sources come from the config as it is under the lock, so a source removed while the
    caller was still loading its model or connecting is not resolved and fetched again."""
    client = _client(messages={ALICE_ID: [tl.message(ALICE_ID, 1, "hi", sender=1)]})
    loads: list[bool] = []

    def current() -> Config:
        with pytest.raises(SyncInProgress), SyncLock(paths):
            pass
        loads.append(True)
        return _cfg(ALICE_SOURCE)

    async with tg.connected(client):
        report = await sync.sync_all({DEFAULT_ACCOUNT: client}, conn, current, paths, SyncBudget())
    assert loads == [True]
    assert report.chats_done == [ALICE_ID] and report.new == 1
    assert [c.id for c in db.list_chats(conn)] == [ALICE_ID]


async def test_sync_all_syncs_the_supergroup_a_group_migrated_to(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(
        messages={
            OLD_ID: [tl.message(OLD_ID, 1, "old", sender=1)],
            GEORGIA_ID: [tl.message(GEORGIA_ID, 1, "new", sender=1)],
        }
    )
    report = await _run(client, conn, paths, _cfg(Source(chat=OLD_ID)))
    assert report.chats_done == [OLD_ID, GEORGIA_ID]
    assert report.new == 2
    old = db.get_chat(conn, OLD_ID)
    new = db.get_chat(conn, GEORGIA_ID)
    assert old is not None and new is not None
    assert old.migrated_to == GEORGIA_ID
    assert new.source_id == "chat:-10"
    assert _texts(conn, GEORGIA_ID) == {1: "new"}
    client.calls.clear()
    again = await _run(client, conn, paths, _cfg(Source(chat=OLD_ID)))
    assert again.chats_done == [OLD_ID, GEORGIA_ID]
    assert _fetch_calls(client, OLD_ID) == []
    assert _fetch_calls(client, GEORGIA_ID) != []


async def test_sync_all_does_not_queue_a_supergroup_it_already_processed(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(
        messages={
            OLD_ID: [tl.message(OLD_ID, 1, "old", sender=1)],
            GEORGIA_ID: [tl.message(GEORGIA_ID, 1, "new", sender=1)],
        }
    )
    report = await _run(client, conn, paths, _cfg(Source(chat=OLD_ID), Source(chat=GEORGIA_ID)))
    assert sorted(report.chats_done) == sorted([OLD_ID, GEORGIA_ID])
    assert len(report.chats_done) == 2 and report.chats_remaining == []
    assert len([c for c in _fetch_calls(client, GEORGIA_ID) if c["reverse"]]) == 1


async def test_sync_all_with_no_sources_is_empty(conn: sqlite3.Connection, paths: Paths) -> None:
    before = db.last_sync_run(conn)
    report = await _run(_client(), conn, paths, _cfg())
    assert report == SyncReport()
    assert before is None and db.last_sync_run(conn) is not None


async def test_sync_all_stamps_the_run_even_when_no_chat_completes(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(failures={ARG_ID: errors.ChannelPrivateError(request=None)})
    report = await _run(client, conn, paths, _cfg(ARG_SOURCE))
    assert report.unavailable == [ARG_ID] and report.chats_done == []
    assert db.last_sync_at(conn) is None
    assert db.last_sync_run(conn) is not None


@pytest.mark.parametrize(
    ("threshold", "seconds", "expected"),
    [(120, None, 120), (120, 10, 10), (5, 10, 5)],
    ids=["unbounded", "budget-caps", "config-caps"],
)
async def test_sync_all_caps_the_flood_sleep_at_the_budget(
    conn: sqlite3.Connection,
    paths: Paths,
    threshold: int,
    seconds: float | None,
    expected: int,
) -> None:
    client = _client(messages={ALICE_ID: [tl.message(ALICE_ID, 1, "hi", sender=1)]})
    cfg = Config(
        telegram=TELEGRAM,
        sync=SyncCfg(flood_sleep_threshold=threshold),
        sources=[ALICE_SOURCE],
    )
    async with tg.connected(client):
        await sync.sync_all({DEFAULT_ACCOUNT: client}, conn, cfg, paths, SyncBudget(seconds))
    assert client.flood_sleep_threshold == expected


# --- cli -------------------------------------------------------------------------------------


CONFIG = '[telegram]\napi_id = 12345\napi_hash = "fakehash"\n\n[[sources]]\nchat = "@alice"\n'


def _setup(tmp_home: Path, config: str = CONFIG) -> Paths:
    paths = Paths.from_env()
    paths.ensure_dirs()
    paths.config_file.write_text(config)
    paths.session_file.touch()
    return paths


def test_cli_sync_prints_the_report(tmp_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _setup(tmp_home)
    fake = _client(
        messages={ALICE_ID: [tl.message(ALICE_ID, i, f"m{i}", sender=1) for i in (1, 2)]}
    )
    monkeypatch.setattr(tg, "make_client", lambda *_: fake)
    result = runner.invoke(cli.app, ["sync"])
    assert result.exit_code == 0, result.output
    assert "new messages: 2" in result.stdout
    assert "chats synced: 1" in result.stdout
    assert "remaining" not in result.stdout
    assert ("disconnect", {}) in fake.calls
    conn = db.connect(paths)
    try:
        assert db.message_counts(conn) == {ALICE_ID: 2}
    finally:
        conn.close()


def test_cli_sync_smallest_budget_reports_remaining(
    tmp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One second is the smallest budget the CLI takes; an expired one leaves every chat behind."""
    _setup(tmp_home)
    fake = _client(messages={ALICE_ID: [tl.message(ALICE_ID, 1, "m1", sender=1)]})
    monkeypatch.setattr(tg, "make_client", lambda *_: fake)

    def expired(seconds: float) -> SyncBudget:
        return SyncBudget(seconds, clock=_clock(0, seconds + 1))

    monkeypatch.setattr(sync, "SyncBudget", expired)
    result = runner.invoke(cli.app, ["sync", "--budget", "1"])
    assert result.exit_code == 0, result.output
    assert "new messages: 0" in result.stdout
    assert f"chats remaining: 1 ({ALICE_ID}); run sync again" in result.stdout
    assert _fetch_calls(fake, ALICE_ID) == []


def test_cli_sync_prints_warnings_and_unavailable(
    tmp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(tmp_home, CONFIG + '\n[[sources]]\nfolder = "Argentina"\n')
    fake = _client(failures={ARG_ID: errors.FloodWaitError(request=None, capture=60)})
    monkeypatch.setattr(tg, "make_client", lambda *_: fake)
    result = runner.invoke(cli.app, ["sync"])
    assert result.exit_code == 0, result.output
    assert "warning: flood wait" in result.stderr
    fake.failures[ARG_ID] = errors.ChannelPrivateError(request=None)
    result = runner.invoke(cli.app, ["sync"])
    assert result.exit_code == 0, result.output
    assert f"chats unavailable: 1 ({ARG_ID})" in result.stdout


def test_cli_sync_requires_sources_keys_and_session(tmp_home: Path) -> None:
    no_sources = runner.invoke(cli.app, ["sync"])
    assert no_sources.exit_code == 1
    assert "api_id and api_hash" in no_sources.stderr
    paths = Paths.from_env()
    paths.ensure_dirs()
    paths.config_file.write_text('[telegram]\napi_id = 12345\napi_hash = "fakehash"\n')
    empty = runner.invoke(cli.app, ["sync"])
    assert empty.exit_code == 1
    assert "no sources configured" in empty.stderr
    paths.config_file.write_text(CONFIG)
    no_session = runner.invoke(cli.app, ["sync"])
    assert no_session.exit_code == 1
    assert "grepogram auth" in no_session.stderr


def test_cli_sync_reports_lock_and_auth_errors(
    tmp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _setup(tmp_home)
    monkeypatch.setattr(tg, "make_client", lambda *_: _client(messages={}))
    with SyncLock(paths):
        locked = runner.invoke(cli.app, ["sync"])
    assert locked.exit_code == 1
    assert "another sync is running" in locked.stderr
    monkeypatch.setattr(tg, "make_client", lambda *_: _client(authorized=False))
    unauthorized = runner.invoke(cli.app, ["sync"])
    assert unauthorized.exit_code == 1
    assert "grepogram auth" in unauthorized.stderr


@pytest.mark.parametrize("budget", ["-1", "0"], ids=["negative", "zero"])
def test_cli_sync_rejects_a_budget_that_fetches_nothing(tmp_home: Path, budget: str) -> None:
    """``--budget 0`` used to be accepted and then fetch nothing; the MCP tool always refused it."""
    result = runner.invoke(cli.app, ["sync", "--budget", budget])
    assert result.exit_code != 0
    assert "--budget" in result.output


def test_cli_sync_maps_network_errors(tmp_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup(tmp_home)
    offline = _client()

    async def failing_connect() -> None:
        raise ConnectionError("offline")

    monkeypatch.setattr(offline, "connect", failing_connect)
    monkeypatch.setattr(tg, "make_client", lambda *_: offline)
    result = runner.invoke(cli.app, ["sync"])
    assert result.exit_code == 1
    assert "error: telegram error: offline" in result.stderr
    flooded = _client(
        responses={
            functions.messages.GetDialogFiltersRequest: errors.FloodWaitError(
                request=None, capture=30
            )
        }
    )
    monkeypatch.setattr(tg, "make_client", lambda *_: flooded)
    result = runner.invoke(cli.app, ["sync"])
    assert result.exit_code == 0, "a flood wait stops the account, not the command"
    assert "flood wait: Telegram asks to wait 30s" in result.output


# --- indexing what a run committed -----------------------------------------------------------


def _fts_count(conn: sqlite3.Connection, chat_id: int) -> int:
    row = conn.execute("SELECT count(*) FROM msg_fts WHERE chat_id = ?", (chat_id,)).fetchone()
    return int(row[0])


def _unit_fts_count(conn: sqlite3.Connection, chat_id: int) -> int:
    row = conn.execute("SELECT count(*) FROM unit_fts WHERE chat_id = ?", (chat_id,)).fetchone()
    return int(row[0])


def _windowed(conn: sqlite3.Connection, chat_id: int) -> set[int]:
    return {i for u in db.get_units(conn, chat_id) if u.kind == "window" for i in u.msg_ids}


def _threaded_history(count: int) -> list[types.Message]:
    """``count`` messages a minute apart where every third one replies to the one before it."""
    return [
        tl.message(
            ARG_ID,
            i,
            f"w{i} word",
            sender=1,
            date=tl.at(i),
            reply_to=tl.reply_header(i - 1) if i % 3 == 0 else None,
        )
        for i in range(1, count + 1)
    ]


@pytest.mark.parametrize(
    "error",
    [
        errors.FloodWaitError(request=None, capture=999),
        errors.ServerError(request=None, message="INTERNAL"),
    ],
    ids=["flood-wait", "rpc-error"],
)
async def test_batches_committed_before_a_failure_are_indexed_in_the_same_run(
    conn: sqlite3.Connection, paths: Paths, error: Exception
) -> None:
    """The 500 rows stored before the error get their units and ``msg_fts`` rows before the
    run reports, and the next run — which resumes above them — leaves nothing behind."""
    client = _client(messages={ARG_ID: _threaded_history(1200)}, failures={ARG_ID: (700, error)})
    cfg = _cfg(ARG_SOURCE)
    first = await _run(client, conn, paths, cfg)
    assert first.chats_done == [] and first.chats_remaining == [ARG_ID]
    assert len(first.warnings) == 1
    assert db.message_counts(conn) == {ARG_ID: sync.BATCH_SIZE}
    assert _fts_count(conn, ARG_ID) == sync.BATCH_SIZE
    assert db.unindexed_message_ids(conn, ARG_ID) == []
    assert _windowed(conn, ARG_ID) == set(range(1, sync.BATCH_SIZE + 1))
    assert [m.anchor_msg_id for m in search.lexical_messages(conn, "w10", Filters(), 5)] == [10]
    client.failures.clear()
    second = await _run(client, conn, paths, cfg)
    assert second.chats_done == [ARG_ID] and second.new == 700 and second.warnings == []
    assert _fts_count(conn, ARG_ID) == 1200
    assert db.unindexed_message_ids(conn, ARG_ID) == []
    assert _windowed(conn, ARG_ID) == set(range(1, 1201))
    roots = {u.msg_ids[0] for u in db.get_units(conn, ARG_ID) if u.kind == "thread"}
    assert roots == {i - 1 for i in range(1, 1201) if i % 3 == 0}
    for word in ("w10", "w499", "w501", "w900"):
        assert len(search.lexical_messages(conn, word, Filters(), 5)) == 1


async def test_batches_committed_before_an_auth_error_are_indexed_before_it_propagates(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(
        messages={ARG_ID: _threaded_history(1200)},
        failures={ARG_ID: (700, errors.AuthKeyUnregisteredError(request=None))},
    )
    with pytest.raises(tg.AuthRequired):
        await _run(client, conn, paths, _cfg(ARG_SOURCE))
    assert db.message_counts(conn) == {ARG_ID: sync.BATCH_SIZE}
    assert _fts_count(conn, ARG_ID) == sync.BATCH_SIZE
    assert db.unindexed_message_ids(conn, ARG_ID) == []


@pytest.mark.parametrize("seconds", [0, None], ids=["not-reached", "reached"])
async def test_rows_a_crash_left_unindexed_are_indexed_by_the_next_run(
    conn: sqlite3.Connection, paths: Paths, seconds: float | None
) -> None:
    """Rows committed with the progress already advanced past them — what a process killed
    between a batch commit and the rebuild leaves — are picked up whether the run reaches the
    chat or the budget keeps it from fetching anything."""
    db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup", source_id=ARG_SOURCE.id))
    ids = db.upsert_messages(
        conn,
        [
            MessageRow(chat_id=ARG_ID, msg_id=i, date=1_700_000_000 + i * 60, text=f"stranded w{i}")
            for i in (1, 2, 3)
        ],
    )
    db.set_chat_progress(conn, ARG_ID, 3, 1_700_000_000)
    assert db.unindexed_message_ids(conn, ARG_ID) == ids
    client = _client(messages={ARG_ID: []})
    report = await _run(client, conn, paths, _cfg(ARG_SOURCE), seconds)
    if seconds is None:
        assert report.chats_done == [ARG_ID]
    else:
        assert report.chats_remaining == [ARG_ID] and _fetch_calls(client, ARG_ID) == []
    assert db.unindexed_message_ids(conn, ARG_ID) == []
    assert _fts_count(conn, ARG_ID) == 3
    assert [u.msg_ids for u in db.get_units(conn, ARG_ID)] == [[1, 2, 3]]
    assert len(search.lexical_messages(conn, "stranded", Filters(), 5)) == 1


def _thread_texts(conn: sqlite3.Connection, chat_id: int) -> dict[int, list[str]]:
    """Post id → the texts in its post thread, post first."""
    return {
        u.msg_ids[0]: [line.split(": ", 1)[1] for line in u.text.splitlines()]
        for u in db.get_units(conn, chat_id)
        if u.kind == "thread"
    }


async def test_grown_posts_are_flagged_before_their_threads_are_re_read(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Threads that grew are re-read newest post first. When a flood wait stops the re-read
    halfway, the post whose thread was already re-read gets its post thread rebuilt in the
    same run — it was flagged before the reads began, and the run indexes what it committed —
    while the other one waits for the next run."""
    client = _news_client()
    cfg = _cfg(NEWS_SOURCE, edit_refetch=10)
    await _run(client, conn, paths, cfg)
    assert _thread_texts(conn, NEWS_ID) == {
        1: ["post 1", "comment one", "reply"],
        3: ["post 3", "late comment"],
    }
    client.messages[NEWS_ID][0] = tl.channel_post(NEWS_ID, 1, "post 1", replies=3)
    client.comments[(NEWS_ID, 1)].append(tl.message(DISC_ID, 22, "c22", sender=2))
    client.messages[NEWS_ID][2] = tl.channel_post(NEWS_ID, 3, "post 3", replies=2)
    client.comments[(NEWS_ID, 3)].append(tl.message(DISC_ID, 11, "another", sender=1))
    client.failures[(NEWS_ID, 1)] = errors.FloodWaitError(request=None, capture=999)
    stopped = await _run(client, conn, paths, cfg)
    assert stopped.chats_remaining == [NEWS_ID] and "flood wait" in stopped.warnings[0]
    threads = [c["reply_to"] for c in _fetch_calls(client, NEWS_ID) if c["reply_to"] is not None]
    assert threads == [1, 3, 3, 1]
    assert db.unindexed_message_ids(conn, NEWS_ID) == []
    assert db.unindexed_message_ids(conn, DISC_ID) == []
    assert _thread_texts(conn, NEWS_ID) == {
        1: ["post 1", "comment one", "reply"],
        3: ["post 3", "late comment", "another"],
    }
    assert db.containing_unit(conn, DISC_ID, 11, None) is not None
    client.failures.clear()
    resumed = await _run(client, conn, paths, cfg)
    assert resumed.chats_done == [NEWS_ID] and resumed.warnings == [] and resumed.new == 1
    assert _thread_texts(conn, NEWS_ID) == {
        1: ["post 1", "comment one", "reply", "c22"],
        3: ["post 3", "late comment", "another"],
    }
    assert db.unindexed_message_ids(conn, NEWS_ID) == []


async def test_a_cancelled_index_step_joins_its_worker_thread_first() -> None:
    """Cancelling the tool call must not leave a thread writing after the lock is released.

    ``await asyncio.to_thread(...)`` hands the job to the executor and then suspends, so a
    cancellation delivered at that suspension abandons the future rather than the job.
    """
    landed: list[str] = []

    def job() -> str:
        time.sleep(0.2)
        landed.append("job")
        return "done"

    async def call() -> None:
        try:
            await sync.joined_to_thread(job)
        finally:
            landed.append("unwound")

    task = asyncio.create_task(call())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert landed == ["job", "unwound"]


async def test_a_cancelled_index_step_waits_for_its_worker_however_long_it_takes(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wait has no bound, it only logs while it lasts.

    A bounded one would give the :class:`SyncLock` up over a live writer exactly in the case it
    exists for — the rebuild or the embedding backlog that outlasts the bound — and the next
    process would start writing against a database this one has not finished with.
    """
    monkeypatch.setattr(sync, "JOIN_LOG_EVERY", 0.01)
    landed: list[str] = []
    # the job holds until the test releases it, so how long the join waits is decided here and
    # not by the clock: timing this with sleeps made the cancel land after the job had already
    # finished on a loaded runner, and the join then logged once instead of repeatedly
    running = threading.Event()
    release = threading.Event()

    def job() -> str:
        running.set()
        release.wait(10)
        landed.append("job")
        return "done"

    async def call() -> None:
        try:
            await sync.joined_to_thread(job)
        finally:
            landed.append("unwound")

    def waited() -> list[logging.LogRecord]:
        stalled = "still running after its call was cancelled"
        return [r for r in list(caplog.records) if stalled in r.message]

    def release_once_it_has_logged_twice() -> None:
        # on its own thread, so a join that blocked the loop would still end
        while len(waited()) < 2:
            time.sleep(0.005)
        release.set()

    with caplog.at_level("WARNING", logger="grepogram.sync"):
        task = asyncio.create_task(call())
        while not running.is_set():  # the loop must stay free to start the worker
            await asyncio.sleep(0.005)
        threading.Thread(target=release_once_it_has_logged_twice, daemon=True).start()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert landed == ["job", "unwound"]
    assert len(waited()) > 1


@pytest.mark.parametrize("always", [False, True])
async def test_a_job_cancelled_before_it_got_a_thread_does_not_run(
    monkeypatch: pytest.MonkeyPatch, always: bool
) -> None:
    """``always`` is for the step that follows a cancelled fetch: it runs all the same."""
    release = threading.Event()
    ran: list[str] = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(jobs, "_POOL", pool)
        pool.submit(release.wait, 10)
        call = asyncio.create_task(sync.joined_to_thread(lambda: ran.append("ran"), always=always))
        await asyncio.sleep(0.01)
        call.cancel()
        await asyncio.sleep(0.01)
        assert call.done() is not always
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await call
    assert ran == (["ran"] if always else [])


async def test_a_cancelled_job_that_can_be_aborted_is_asked_to_stop() -> None:
    """What keeps the unbounded wait short: the embedding step checks its budget between
    batches, so expiring it ends the job at the next one instead of after the backlog."""
    budget = SyncBudget()
    landed: list[str] = []

    def job() -> str:
        for _ in range(500):  # bounded, so a broken abort fails the test instead of hanging it
            if budget.expired:
                landed.append("aborted")
                return "aborted"
            time.sleep(0.01)
        landed.append("ran to the end")
        return "ran to the end"

    task = asyncio.create_task(sync.joined_to_thread(job, budget.cancel))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert landed == ["aborted"]


@pytest.mark.parametrize("how", ["task", "scope"])
async def test_a_cancelled_join_leaves_the_loop_free_and_the_lock_held(
    tmp_path: Path, how: str
) -> None:
    """The caller waits for its thread with its locks held while everything else on the loop
    runs: a task cancelled once or again, and a cancelled ``anyio`` scope, alike."""
    paths = Paths.under(tmp_path / "home")
    paths.ensure_dirs()
    running, release = threading.Event(), threading.Event()
    landed: list[str] = []
    scope = anyio.CancelScope()

    def job() -> None:
        running.set()
        release.wait(10)
        landed.append("job")
        raise RuntimeError("the job's own failure, which the cancellation outranks")

    async def call() -> None:
        with scope, SyncLock(paths):
            try:
                await sync.joined_to_thread(job)
            finally:
                landed.append("unwound")

    task = asyncio.create_task(call())
    while not running.is_set():
        await asyncio.sleep(0.005)
    # were the loop blocked, nothing below would run before the thread gave up on its own
    for _ in range(2):
        if how == "task":
            task.cancel()
        else:
            scope.cancel()
        await asyncio.sleep(0.05)
        assert not task.done() and landed == []
        with pytest.raises(SyncInProgress), SyncLock(paths):
            pass
    release.set()
    if how == "task":
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await task
        assert scope.cancelled_caught
    assert landed == ["job", "unwound"]
    with SyncLock(paths):
        pass


async def test_joined_to_thread_returns_the_result_and_propagates_failures() -> None:
    assert await sync.joined_to_thread(lambda: 7) == 7

    def explode() -> int:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await sync.joined_to_thread(explode)


async def test_a_job_that_fails_on_its_own_does_not_abort_the_run() -> None:
    """``abort`` expires the budget every account's queue shares; a job that raised has stopped
    already, so only a cancellation may call it — one chat's failure must not end the others."""
    budget = SyncBudget()

    def explode() -> int:
        raise sqlite3.IntegrityError("gone")

    with pytest.raises(sqlite3.IntegrityError):
        await sync.joined_to_thread(explode, budget.cancel)
    assert not budget.expired and not budget.cancelled


async def test_edit_refetch_re_queues_a_photo_replaced_by_a_document(
    conn: sqlite3.Connection,
) -> None:
    """The other direction of the same rule: an edit keeps the extraction, a *replaced*
    attachment discards it. Keeping it would attribute the old file's text to the new one, and
    ``MEDIA_EXTRACTED`` is terminal — nothing would ever read the replacement."""
    cfg = Config(sync=SyncCfg(edit_refetch=2))
    client = _client(messages={ARG_ID: [tl.photo_message(ARG_ID, 1, "at the embassy", sender=1)]})
    chat = db.upsert_chat(conn, ChatRow(id=ARG_ID, type="supergroup"))
    first = await sync.sync_chat(client, conn, chat, ARG_SOURCE, SyncBudget(), cfg=cfg)
    row = db.get_message(conn, ARG_ID, 1)
    assert row is not None
    conn.execute(
        "UPDATE messages SET extracted_text = ?, media_state = ? WHERE id = ?",
        ("visa office notice", db.MEDIA_EXTRACTED, row.id),
    )

    swapped = tl.document_message(ARG_ID, 1, "contract.pdf", sender=1)
    swapped.message = "at the embassy"
    client.messages[ARG_ID] = [swapped]
    again = await sync.sync_chat(client, conn, first.chat, ARG_SOURCE, SyncBudget(), cfg=cfg)
    assert again.new_msg_ids == [row.id], "a different attachment is an edit"
    after = db.get_message(conn, ARG_ID, 1)
    assert after is not None
    assert (after.media_kind, after.media_filename) == ("document", "contract.pdf")
    assert after.extracted_text is None
    assert after.media_state == db.MEDIA_PENDING, "and back in the extraction queue"


def _unit_fts(conn: sqlite3.Connection, chat_id: int) -> list[str]:
    """The text ``unit_fts`` answers a search from for a chat, unit by unit."""
    rows = conn.execute("SELECT raw FROM unit_fts WHERE chat_id = ? ORDER BY rowid", (chat_id,))
    return [str(row["raw"]) for row in rows]


async def test_a_replaced_attachment_cuts_the_old_text_out_of_a_closed_window(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Clearing ``extracted_text`` is only half the reset, and the other half had no owner.

    The unit built from that text still held it, and nothing would ever have repaired it: a
    rebuild does not re-cut a closed window, ``on_chat_synced`` clears ``indexed`` whether or not
    anything was rebuilt, and the row is no longer pending media — so no flag and no queue leads
    back to it. The replaced file's text stayed searchable in ``units`` and ``unit_fts`` for good.
    """
    cfg = Config(
        telegram=TELEGRAM,
        sync=SyncCfg(edit_refetch=200),
        units=UnitsCfg(window_gap_min=30, window_max_msgs=3, window_max_chars=4000),
        sources=[ARG_SOURCE],
    )
    history = [
        tl.message(ARG_ID, 101, "m101", sender=1),
        tl.document_message(ARG_ID, 102, "old.pdf", "at the embassy", sender=1),
        *(tl.message(ARG_ID, i, f"m{i}", sender=1) for i in (103, 104, 105, 106)),
    ]
    client = _client(messages={ARG_ID: list(history)})
    await _run(client, conn, paths, cfg)

    chat = db.get_chat(conn, ARG_ID)
    row = db.get_message(conn, ARG_ID, 102)
    assert chat is not None and row is not None
    with db.transaction(conn):  # what the extraction pass leaves behind
        conn.execute(
            "UPDATE messages SET extracted_text = ?, media_state = ? WHERE id = ?",
            ("отдел виз работает с 9:00", db.MEDIA_EXTRACTED, row.id),
        )
        extracted = db.get_message(conn, ARG_ID, 102)
        assert extracted is not None
        index.index_units(conn, units.invalidate_units_for(conn, chat, cfg, [extracted]))
    holder = db.containing_unit(conn, ARG_ID, 102, None)
    assert holder is not None and 106 not in holder.msg_ids, "the window it sits in is closed"
    assert "отдел виз работает с 9:00" in holder.text
    assert any("отдел виз" in raw for raw in _unit_fts(conn, ARG_ID))

    swapped = list(history)
    swapped[1] = tl.document_message(
        ARG_ID, 102, "new.zip", "at the embassy", mime_type="application/zip", sender=1
    )
    client.messages[ARG_ID] = swapped
    await _run(client, conn, paths, cfg)

    after = db.get_message(conn, ARG_ID, 102)
    assert after is not None
    assert (after.media_filename, after.extracted_text) == ("new.zip", None)
    assert after.media_state == db.MEDIA_PENDING
    stored = [unit.text for unit in db.get_units(conn, ARG_ID)]
    assert not any("отдел виз" in text for text in stored), "the old file's text left the unit"
    assert not any("отдел виз" in raw for raw in _unit_fts(conn, ARG_ID)), "and left unit_fts"
    assert not index.unit_index_gaps(conn, ARG_ID)


async def _prune_accounts(
    clients: dict[str, FakeClient],
    conn: sqlite3.Connection,
    paths: Paths,
    cfg: Config,
    **kw: Any,
) -> PruneReport:
    """The sweep as ``grepogram prune-deleted`` runs it after a sync: fresh clients, one per
    account, whose entity caches know nothing yet."""
    async with contextlib.AsyncExitStack() as stack:
        for account, client in clients.items():
            client.forget_entities()
            client.calls.clear()
            await stack.enter_async_context(tg.connected(client, account))
        return await sync.prune_deleted(clients, conn, cfg, paths, SyncBudget(), **kw)


def _cfg_two_accounts() -> Config:
    return _cfg(
        Source(chat="@alice"),
        Source(chat="@alice", account=WORK),
        Source(chat=PRIV_ID, account=WORK),
    )


async def test_a_sweep_keeps_naming_accounts_once_the_only_other_one_is_left_out(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Whether a warning names its account is decided over every client the pass was handed:
    with the work account left out as another Telegram user, the default account's own flood
    wait still says whose it is, or the report would read as if it came from the work one."""
    world = _world()
    home, work = _home(world), _work(world)
    cfg = _cfg_two_accounts()
    await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)
    db.upsert_account(conn, AccountRow(name=WORK, user_id=99, display_name="Earlier"))
    home.failures[ALICE_ID] = errors.FloodWaitError(request=None, capture=30)

    report = await _prune_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)

    assert len(report.warnings) == 2, report.warnings
    assert report.warnings[0].startswith(f"account {WORK}: ")
    assert report.warnings[1].startswith(f"account {DEFAULT_ACCOUNT}: flood wait"), report.warnings


async def test_the_sweep_asks_each_account_about_its_own_chats_by_stored_hashes(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """After a two-account sync, fresh clients sweep with no dialog walk at all: every chat is
    addressed through the account that reaches it, by the access hash the sync stored for it."""
    world = _world()
    home, work = _home(world), _work(world)
    clients = {DEFAULT_ACCOUNT: home, WORK: work}
    cfg = _cfg_two_accounts()
    await _run_accounts(clients, conn, paths, cfg)
    work.messages[ALICE_ID] = [m for m in work.messages[ALICE_ID] if m.id != 8]
    work.messages[PRIV_ID] = [m for m in work.messages[PRIV_ID] if m.id != 2]

    report = await _prune_accounts(clients, conn, paths, cfg)

    work_alice = db.get_chat_by_peer(conn, ALICE_ID, WORK)
    home_alice = db.get_chat_by_peer(conn, ALICE_ID, DEFAULT_ACCOUNT)
    assert work_alice is not None and home_alice is not None
    assert (report.removed, report.checked) == (2, 1 + 2 + 3)
    assert report.warnings == [] and report.chats_unreachable == []
    assert sorted(report.chats_done) == sorted([PRIV_ID, home_alice.id, work_alice.id])
    assert _swept(home) == [ALICE_ID]
    assert sorted(_swept(work)) == sorted([PRIV_ID, ALICE_ID])
    for client in clients.values():
        assert [name for name, _ in client.calls if name in ("get_dialogs", "get_entity")] == []
    assert _texts(conn, work_alice.id) == {7: "work hello"}
    assert _texts(conn, PRIV_ID) == {1: "club 1", 3: "club 3"}
    assert _texts(conn, home_alice.id) == {1: "home hello"}


async def test_the_sweep_leaves_a_chat_no_connected_account_reaches(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """Only the default account is signed in this time: the work account's chats — its chat
    with Alice above all, whose ids the default account's would misread — are reported and
    never asked about."""
    world = _world()
    home, work = _home(world), _work(world)
    cfg = _cfg_two_accounts()
    await _run_accounts({DEFAULT_ACCOUNT: home, WORK: work}, conn, paths, cfg)
    work_alice = db.get_chat_by_peer(conn, ALICE_ID, WORK)
    home_alice = db.get_chat_by_peer(conn, ALICE_ID, DEFAULT_ACCOUNT)
    assert work_alice is not None and home_alice is not None

    report = await _prune_accounts({DEFAULT_ACCOUNT: home}, conn, paths, cfg)

    assert report.chats_done == [home_alice.id] and report.removed == 0
    assert sorted(report.chats_unreachable) == sorted([PRIV_ID, work_alice.id])
    assert report.warnings == [] and _swept(home) == [ALICE_ID]


# --- forward origins and the link recapture pass ---------------------------------------------


async def test_a_forward_origin_is_remembered_for_the_account_that_fetched_it(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    """The message names its origin by id alone; the chat Telegram hands along with it is the
    one chance to learn how to reach it — its username, and this account's access hash unless
    the entity is ``min``."""
    hidden = copy.copy(make_channel(205, "Min origin", username="min_origin"))
    hidden.min = True
    posts = [
        tl.channel_forward(ARG_ID, 101, "from other", channel=OTHER, post=7, sender=1),
        tl.channel_forward(ARG_ID, 102, "from min", channel=hidden, post=3, sender=1),
    ]
    client = _client(messages={ARG_ID: posts}, entities=[DISC, OTHER, hidden])

    await _run(client, conn, paths, _cfg(ARG_SOURCE))

    stored = {row.msg_id: row for row in db.get_messages(conn, ARG_ID)}
    assert (stored[101].fwd_peer_id, stored[101].fwd_msg_id) == (OTHER_ID, 7)
    assert db.cached_peer_username(conn, OTHER_ID) == "other_news"
    assert db.cached_peer_hash(conn, OTHER_ID, DEFAULT_ACCOUNT) == OTHER.access_hash
    assert db.cached_peer_username(conn, -1000000000205) == "min_origin"
    assert db.cached_peer_hash(conn, -1000000000205, DEFAULT_ACCOUNT) is None, "min: no hash"


def _forget_links(conn: sqlite3.Connection, chat_id: int) -> None:
    """Make ``chat_id``'s rows look stored before schema step 8: no links, no forward origin,
    never read."""
    conn.execute(
        "UPDATE messages SET links_read = 0, fwd_peer_id = NULL, fwd_msg_id = NULL, "
        "fwd_date = NULL WHERE chat_id = ?",
        (chat_id,),
    )
    conn.execute(
        "DELETE FROM message_links WHERE message_id IN (SELECT id FROM messages WHERE chat_id = ?)",
        (chat_id,),
    )


def _history(client: FakeClient) -> list[dict[str, Any]]:
    return [kw for name, kw in client.calls if name == "get_messages"]


async def _recapture(
    client: FakeClient,
    conn: sqlite3.Connection,
    paths: Paths,
    cfg: Config,
    budget: SyncBudget | None = None,
    *,
    chat_id: int | None = None,
) -> Any:
    """The pass as ``grepogram recapture-links`` runs it: on a client of its own, cold."""
    client.forget_entities()
    client.calls.clear()
    async with tg.connected(client):
        return await sync.recapture_links(
            {DEFAULT_ACCOUNT: client}, conn, cfg, paths, budget or SyncBudget(), chat_id=chat_id
        )


async def test_recapture_fills_links_and_origins_of_old_rows_and_nothing_else(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    posts = [
        tl.hyperlink_message(ARG_ID, 101, "flats here", anchor="here", url="https://t.me/flats"),
        tl.channel_forward(ARG_ID, 102, "reposted", channel=OTHER, post=9, sender=1),
        tl.message(ARG_ID, 103, "nothing to see", sender=1),
    ]
    client = _client(messages={ARG_ID: posts}, entities=[DISC, OTHER])
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    _forget_links(conn, ARG_ID)
    conn.execute("DELETE FROM peer_cache")
    before = {row.msg_id: row for row in db.get_messages(conn, ARG_ID)}
    chat_before = db.get_chat(conn, ARG_ID)
    units_before = db.get_units(conn, ARG_ID)
    clock = db.lead_clock(conn)

    report = await _recapture(client, conn, paths, cfg)

    assert (report.checked, report.captured, report.remaining) == (3, 3, 0)
    assert report.chats_done == [ARG_ID] and report.chats_remaining == []
    after = {row.msg_id: row for row in db.get_messages(conn, ARG_ID)}
    links = db.message_links(conn, [row.id for row in after.values() if row.id is not None])
    assert links[after[101].id or 0] == (("text_url", "@flats"),)
    assert (after[102].fwd_peer_id, after[102].fwd_msg_id) == (OTHER_ID, 9)
    assert db.cached_peer_username(conn, OTHER_ID) == "other_news"
    for msg_id, row in after.items():
        was = before[msg_id]
        assert (row.text, row.date, row.edit_date, row.reactions_total) == (
            was.text,
            was.date,
            was.edit_date,
            was.reactions_total,
        )
    assert db.unindexed_message_ids(conn, ARG_ID) == [], "nothing to rebuild"
    assert db.get_units(conn, ARG_ID) == units_before
    assert db.get_chat(conn, ARG_ID) == chat_before, "no sync cursor moves"
    assert db.newest_lead_seq(conn, ARG_ID) > clock, "discovery reads them again"
    assert [kw["ids"] for kw in _history(client)] == [[101, 102, 103]]

    again = await _recapture(client, conn, paths, cfg)
    assert (again.checked, again.captured) == (0, 0) and _history(client) == []


async def test_recapture_passes_over_a_message_telegram_no_longer_has(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(messages={ARG_ID: _talk(101, 102)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    _forget_links(conn, ARG_ID)
    client.messages[ARG_ID] = [m for m in client.messages[ARG_ID] if m.id != 102]

    report = await _recapture(client, conn, paths, cfg)

    assert (report.checked, report.captured) == (2, 1)
    assert [m.msg_id for m in db.get_messages(conn, ARG_ID)] == [101, 102], "prune-deleted's job"
    assert db.recapture_cursor(conn, ARG_ID) == 102
    assert (await _recapture(client, conn, paths, cfg)).checked == 0, "not asked about again"


async def test_recapture_resumes_after_its_budget_and_skips_an_import(
    conn: sqlite3.Connection, paths: Paths
) -> None:
    client = _client(messages={ARG_ID: _talk(101, 102)})
    cfg = _cfg(ARG_SOURCE)
    await _run(client, conn, paths, cfg)
    _forget_links(conn, ARG_ID)
    db.upsert_chat(conn, ChatRow(id=-1009, type="channel", title="old", source_id="import:old"))
    db.upsert_messages(conn, [MessageRow(chat_id=-1009, msg_id=1, date=1, text="t.me/x_chat")])

    spent = await _recapture(client, conn, paths, cfg, SyncBudget(0))
    assert spent.chats_remaining == [ARG_ID] and _history(client) == []
    assert spent.remaining == 2, "an import is never re-read and not counted either"

    done = await _recapture(client, conn, paths, cfg)
    assert done.chats_done == [ARG_ID] and done.remaining == 0
    assert db.count_unread_links(conn) == 1, "the import's row keeps its text fallback"


async def test_recapture_holds_the_sync_lock(conn: sqlite3.Connection, paths: Paths) -> None:
    with SyncLock(paths), pytest.raises(SyncInProgress):
        await _recapture(_client(), conn, paths, _cfg(ARG_SOURCE))


# --- a failing remote embedder ----------------------------------------------------------------


async def test_an_endpoint_failure_ends_the_embedding_and_the_next_run_finishes_it(
    conn: sqlite3.Connection, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = [
        tl.text_message(ARG_ID, n, f"сообщение {n}", date=dt.datetime(2024, n, 1, tzinfo=dt.UTC))
        for n in (1, 2, 3)
    ]
    client = _client(messages={ARG_ID: history})
    cfg = _cfg(Source(chat="@arg_chat"))
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    await _run(client, conn, paths, cfg)
    units_total = db.count_dirty_units(conn)
    assert units_total >= 2

    async with tg.connected(client):
        report = await sync.sync_all(
            {DEFAULT_ACCOUNT: client},
            conn,
            cfg,
            paths,
            SyncBudget(None),
            openai_embedder(DyingEndpoint(1)),
        )

    pending = units_total - 1
    assert db.count_dirty_units(conn) == pending
    assert report.warnings == [
        "embedding stopped: tei: HTTP 503; check the endpoint (`grepogram models "
        f"status`) and try again; {pending} units are not embedded yet, run `grepogram embed` "
        "or sync again"
    ]
    assert not conn.in_transaction
    assert index.embed_dirty_units(conn, FakeEmbedder()) == pending
    assert db.count_dirty_units(conn) == 0
