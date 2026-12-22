"""Index maintenance: the FTS5 tables and the sqlite-vec table, kept in step with ``units``.

Both FTS5 tables are keyed by the parent rowid (``msg_fts.rowid = messages.id``,
``unit_fts.rowid = units.id``) and carry two indexed columns — ``raw``, the text as written, and
``stemmed``, its :func:`~grepogram.stem.stem_text` form — plus the ``chat_id`` and date columns
search filters on as plain ``AND`` predicates. FTS5 has no upsert and rejects a duplicate rowid,
so every (re-)index deletes the old row first: ``DELETE … WHERE rowid = ?`` is a direct lookup,
unlike a delete by an UNINDEXED column, which scans the whole table, and an edit therefore
replaces the row in place under the rowid the message or unit has always had.

:func:`index_chat` is the per-chat step :func:`grepogram.sync.on_chat_synced` runs right after
the unit rebuild, in the same transaction: it indexes the messages a sync inserted or edited and
applies the rebuild's :class:`~grepogram.units.UnitDelta` to ``unit_fts``, dropping the vectors of
deleted units as well once ``unit_vec`` exists so a re-cut window's stale embedding can never
resurface in a KNN. It ends with :func:`repair_unit_index`, the delta-independent half: a delta
only describes what *this* rebuild changed, so an index torn by an older grepogram — one that
committed the rebuild and died before the indexing — would never be repaired by a rerun, whose
rebuild re-cuts the very same units and reports nothing to index. :func:`unit_index_gaps` compares
``units`` with ``unit_fts`` by rowid in both directions instead, and the repair indexes the units
that have no row and drops the rows whose unit is gone.

The dense side is ``unit_vec``, a ``vec0`` table keyed by ``units.id`` as well, with ``chat_id``
as its partition key and ``date_start`` as metadata. Units are inserted ``dirty`` and
:func:`embed_dirty_units` — run once at the end of a sync, or by ``grepogram embed`` — turns them
into vectors slice by slice; a vec0 row can neither be updated in place (the partition key is
immutable) nor inserted twice under one rowid, so a re-embed deletes and inserts. A remote
embedder's pass (:class:`_RemotePass`) also keeps a unit the endpoint fails on from holding up the
others, and remembers it on the unit's row.
:func:`ensure_embedding_space` guards the invariant every distance depends on: all stored vectors
come from the model recorded in ``meta.embed_model`` at the width ``unit_vec`` declares, and a
changed model is an :class:`EmbeddingSpaceMismatch` until ``grepogram embed --reembed`` rebuilds
the table (:func:`check_embedding_space` is the read-only half search runs before a query).
:func:`knn` queries it under the config's fan-out rule: the partition key supports
``=`` only, so a filter over a few chats runs one KNN per chat, while a filter over many runs a
single KNN over-fetched :data:`KNN_OVERFETCH` times deeper and drops the other chats afterwards.
"""

import contextlib
import functools
import hashlib
import json
import logging
import math
import sqlite3
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import sqlite_vec

from grepogram import db, remote
from grepogram.embed import Embedder, OpenAIEmbedder, QueryEmbedder
from grepogram.models import ChatRow, Filters, MessageRow, UnitRow
from grepogram.remote import RemoteError, RemoteQuotaError, RemoteTimeout
from grepogram.stem import stem_text
from grepogram.units import UnitDelta, extracted_line

log = logging.getLogger(__name__)

EMBED_BATCH = 256
_PROBE_TEXT = "grepogram"
"""What a probe sends, before a re-embed drops anything and after a failure: no text of the
user's."""
KNN_OVERFETCH = 4
_MSG_INSERT = "INSERT INTO msg_fts(rowid, raw, stemmed, chat_id, date) VALUES (?, ?, ?, ?, ?)"
_UNIT_INSERT = (
    "INSERT INTO unit_fts(rowid, raw, stemmed, chat_id, date_start) VALUES (?, ?, ?, ?, ?)"
)
_VEC_INSERT = (
    f"INSERT INTO {db.VEC_TABLE}(rowid, chat_id, date_start, embedding) VALUES (?, ?, ?, ?)"
)
_VEC_DELETE = f"DELETE FROM {db.VEC_TABLE} WHERE rowid = ?"


class EmbeddingSpaceMismatch(Exception):
    """The stored vectors come from another model or width than the configured embedder."""


class QueryParityError(EmbeddingSpaceMismatch):
    """An embedder that is not the one the index was built with, a local query copy or a remote
    endpoint, could not be shown to write into the stored vector space."""


QUERY_PARITY_MIN = 0.95
"""The mean cosine a query embedder's vectors must reach against the stored ones.

Measured for ``BAAI/bge-m3`` on 45 synthetic Russian and English texts of 27 to 480 characters,
against its own full-precision vectors (``mps`` fp16 and CPU fp32 agree), as mean cosine with the
lowest single text in parentheses:

- the same model: ONNX fp32 1.000; int8, per channel 0.986 (0.982), one scale per tensor 0.980
  (0.972), a third party's int8 0.980 (0.973);
- to be refused: mean pooling instead of CLS 0.763 (the highest single text 0.826), the encoder
  of ``bge-reranker-v2-m3``, a model of the same width, 0.19 (0.33).

A sample is about eight units, so the value of an int8 copy moves with the units picked; 0.95 is
well below all of them and far above what is wrong. A vector's length does not count, since the
cosine ignores it, and another width is refused before this."""
PARITY_SAMPLE = 8
PARITY_MIN_SAMPLE = 3
"""The fewest sampled texts a remote endpoint has to take for its parity to be judged."""
PARITY_RETRY_S = 60.0
"""How long a search goes on a failed parity of a remote embedder before it measures again."""
FAILED_IN_A_ROW = 5
"""Failures in a row, refusals aside, after which the endpoint is probed again."""
FAILURES_LOST_S = 600.0
"""The time one pass may lose to failures with no unit embedded in between, refusals aside, on an
endpoint that still answers the probe."""
PROGRESS_S = 30.0
"""How often a long remote pass without a budget logs how far it is."""
SET_ASIDE_HINT = (
    "a lower [models] embed_batch may help a slow server, a lower max_seq_length texts it cannot "
    "take; `grepogram embed` tries them again"
)
"""What to do about units a remote embedder set aside."""
GROW_AFTER = 16
"""Requests in a row that have to succeed before a request size that was cut is doubled again."""

type QuotaWait = Callable[[RemoteQuotaError], bool]
"""Waits out a rate limit and says whether the request may be sent again."""
type Send = Callable[[list[str]], list[list[float]]]
"""Sends texts to be embedded and returns their vectors."""


class Budget(Protocol):
    """What :func:`embed_dirty_units` needs from a :class:`~grepogram.sync.SyncBudget`."""

    @property
    def expired(self) -> bool: ...

    @property
    def remaining(self) -> float | None: ...

    @property
    def seconds(self) -> float | None:
        """The whole allowance the run was given."""


def message_index_text(msg: MessageRow) -> str:
    """What of one message ``msg_fts`` holds: its own text and what an extractor read off its
    media, ``""`` when it has neither.

    Both halves, because ``msg_fts`` is what picks the message a hit is anchored on
    (:func:`grepogram.search.best_anchor`) and what the snippet is centred over. Indexing the
    caption alone left a caption-less photo out of the index entirely, so an OCR'd announcement
    made its unit match while the anchor fell through to the unit's first message — a deep link
    to the wrong line, and a snippet centred away from the words that matched.

    The media placeholder itself is deliberately *not* indexed: a unit's line carries it
    (:func:`grepogram.units.message_body`) so a reader can tell a machine read those words off an
    image, but ``[photo]`` as a searchable token would match every captionless photo in the index.
    """
    parts = (msg.text.strip(), extracted_line(msg) if msg.media_kind is not None else "")
    return " ".join(part for part in parts if part)


def index_messages(conn: sqlite3.Connection, message_ids: Iterable[int]) -> int:
    """(Re-)index these ``messages.id`` rows in ``msg_fts``; returns how many were indexed.

    Every id is removed from the index first, then the rows with text are inserted under their
    own rowid. A message with neither text nor extracted media text stays out of the index, and
    an edit that emptied one drops its old row. Ids that are not stored are just removed.
    """
    ids = list(dict.fromkeys(message_ids))
    if not ids:
        return 0
    indexed = ((msg, message_index_text(msg)) for msg in db.get_messages_by_ids(conn, ids))
    rows = [(msg.id, text, stem_text(text), msg.chat_id, msg.date) for msg, text in indexed if text]
    with db.transaction(conn):
        conn.executemany("DELETE FROM msg_fts WHERE rowid = ?", [(msg_id,) for msg_id in ids])
        conn.executemany(_MSG_INSERT, rows)
    return len(rows)


def index_units(conn: sqlite3.Connection, delta: UnitDelta) -> int:
    """Apply a unit rebuild to ``unit_fts``: drop the deleted units, index the inserted ones.

    The inserted ids are removed before insertion too, so applying the same delta twice is
    harmless. Deleted units also lose their vectors (:func:`delete_unit_vectors`); inserted ones
    have none yet and are left to the embedding step. Returns how many units were indexed.
    """
    stale = [*delta.deleted_ids, *delta.inserted_ids]
    if not stale:
        return 0
    with db.transaction(conn):
        conn.executemany("DELETE FROM unit_fts WHERE rowid = ?", [(unit_id,) for unit_id in stale])
        delete_unit_vectors(conn, delta.deleted_ids)
        rows = [
            (unit.id, unit.text, stem_text(unit.text), unit.chat_id, unit.date_start)
            for unit in db.get_units_by_ids(conn, delta.inserted_ids)
        ]
        conn.executemany(_UNIT_INSERT, rows)
    return len(rows)


def delete_unit_vectors(conn: sqlite3.Connection, ids: Iterable[int]) -> None:
    """Drop the vectors of these units from ``unit_vec``; a no-op while the table does not exist."""
    rows = [(unit_id,) for unit_id in dict.fromkeys(ids)]
    if not rows or not db.has_vec_table(conn):
        return
    with db.transaction(conn):
        conn.executemany(_VEC_DELETE, rows)


@dataclass(frozen=True, slots=True)
class IndexGaps:
    """Where ``units`` and ``unit_fts`` disagree in one chat: the two halves of a torn rebuild.

    ``missing`` are units with no ``unit_fts`` row — invisible to lexical unit search though the
    messages behind them are indexed; ``orphans`` are ``unit_fts`` rows whose unit is gone —
    stale text that matches queries and resolves to nothing.
    """

    missing: list[int] = field(default_factory=list)
    orphans: list[int] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.missing or self.orphans)


def unit_index_gaps(conn: sqlite3.Connection, chat_id: int) -> IndexGaps:
    """Units of ``chat_id`` without a ``unit_fts`` row, and ``unit_fts`` rows without a unit.

    Both halves are rowid anti-joins: the first probes ``unit_fts`` by rowid once per unit of the
    chat, the second walks the index's rowids once (a few milliseconds per ten thousand units),
    which is what makes the check cheap enough to run on every sync rather than on demand.
    """
    missing = conn.execute(
        "SELECT id FROM units WHERE chat_id = ? "
        "AND NOT EXISTS (SELECT 1 FROM unit_fts WHERE unit_fts.rowid = units.id)",
        (chat_id,),
    ).fetchall()
    orphans = conn.execute(
        "SELECT rowid AS id FROM unit_fts WHERE chat_id = ? "
        "AND NOT EXISTS (SELECT 1 FROM units WHERE units.id = unit_fts.rowid)",
        (chat_id,),
    ).fetchall()
    return IndexGaps(
        missing=[int(row["id"]) for row in missing], orphans=[int(row["id"]) for row in orphans]
    )


def repair_unit_index(conn: sqlite3.Connection, chat_id: int) -> IndexGaps:
    """Close the gaps :func:`unit_index_gaps` reports; returns what had to be repaired.

    A rebuild and the indexing that follows it are one transaction, so a run of this code leaves
    no gap behind — this repairs an index an older grepogram tore, and it is what makes a rerun
    over the same ``messages.indexed`` rows a real repair: the rebuild finds its units unchanged
    and reports an empty delta, and only a check against the stored units notices that their
    index rows are missing. Orphans lose their vectors too, the way a deleted unit does.
    """
    gaps = unit_index_gaps(conn, chat_id)
    if not gaps:
        return gaps
    with db.transaction(conn):
        conn.executemany(
            "DELETE FROM unit_fts WHERE rowid = ?", [(unit_id,) for unit_id in gaps.orphans]
        )
        delete_unit_vectors(conn, gaps.orphans)
        conn.executemany(
            _UNIT_INSERT,
            [
                (unit.id, unit.text, stem_text(unit.text), unit.chat_id, unit.date_start)
                for unit in db.get_units_by_ids(conn, gaps.missing)
            ],
        )
    log.info(
        "chat %s: repaired the unit index (%d units were missing, %d index rows were orphaned)",
        chat_id,
        len(gaps.missing),
        len(gaps.orphans),
    )
    return gaps


def index_chat(
    conn: sqlite3.Connection, chat: ChatRow, message_ids: Iterable[int], delta: UnitDelta
) -> None:
    """Index what one sync changed in ``chat``: its messages and the units the rebuild reported.

    The delta covers what this rebuild changed; :func:`repair_unit_index` then covers what an
    earlier one left torn, so re-running over the same messages restores full lexical coverage
    instead of finding an empty delta and clearing the flag on rows that were never indexed.
    """
    with db.transaction(conn):
        messages = index_messages(conn, message_ids)
        indexed = index_units(conn, delta)
        gaps = repair_unit_index(conn, chat.id)
    log.debug(
        "chat %s: indexed %d messages, %d units (%d deleted, %d repaired, %d orphans dropped)",
        chat.id,
        messages,
        indexed,
        len(delta.deleted_ids),
        len(gaps.missing),
        len(gaps.orphans),
    )


# --- dense -----------------------------------------------------------------------------------


def check_embedding_space(conn: sqlite3.Connection, embedder: Embedder) -> None:
    """Raise :class:`EmbeddingSpaceMismatch` unless the stored space is ``embedder``'s.

    Read-only: compares ``meta.embed_model`` and the width ``unit_vec`` declares with the
    embedder's name and ``dim``; a database never embedded passes. This is what search checks
    before a KNN, since a model change at the same width would otherwise go unnoticed.
    """
    stored_model = db.get_meta(conn, db.META_EMBED_MODEL)
    table_dim = db.vec_dim(conn)
    if stored_model not in (None, embedder.name) or table_dim not in (None, embedder.dim):
        raise EmbeddingSpaceMismatch(
            f"the dense index was built with {stored_model or 'an unknown model'} "
            f"({table_dim}-d) but the configured model is {embedder.name} "
            f"({embedder.dim}-d); run `grepogram embed --reembed` to rebuild it"
        )


def check_query_parity(
    conn: sqlite3.Connection,
    embedder: Embedder,
    budget: remote.RequestBudget = remote.BACKGROUND_BUDGET,
    *,
    writing: bool = False,
    send: Send | None = None,
    sample: int = PARITY_SAMPLE,
) -> None:
    """Raise :class:`QueryParityError` unless ``embedder`` may be trusted with the stored space.

    Checked are a :class:`~grepogram.embed.QueryEmbedder` and, once the index holds vectors, a
    remote :class:`~grepogram.embed.OpenAIEmbedder`: an endpoint may serve other weights under
    the same model name. A no-op for anything else. The model id names the space, but cannot tell
    another quantization, revision, provider or normalisation apart, so about
    :data:`PARITY_SAMPLE` stored units, old and recent, are embedded again through the document
    path (the stored text is exactly what was embedded) and their mean cosine with the stored
    vectors has to reach :data:`QUERY_PARITY_MIN`.

    The measured value is kept in ``meta`` under the settings it was measured with, for a local
    query copy whether it passes or not. What a remote endpoint serves can change under the same
    settings, so ``writing``, which a pass about to store vectors sets, measures it again, and a
    failure is only kept for :data:`PARITY_RETRY_S`. A query embedder facing an index without
    vectors has nothing to compare with, which fails and is not kept. ``budget`` is each
    request's, for a remote embedder; ``send`` sends its requests another way. ``sample`` is how
    many units are picked.
    """
    if isinstance(embedder, OpenAIEmbedder):
        if not db.has_vectors(conn):
            return
    elif not isinstance(embedder, QueryEmbedder):
        return
    measured = query_parity(conn, embedder, budget, writing=writing, send=send, sample=sample)
    if measured >= QUERY_PARITY_MIN:
        return
    found = f"(mean cosine {measured:.4f}, at least {QUERY_PARITY_MIN} is needed)"
    if isinstance(embedder, OpenAIEmbedder):
        raise QueryParityError(
            f"the remote embedding endpoint does not match the stored vectors {found}; check "
            "[models] embed, embed_endpoint and embed_send_dimensions so that it serves the model "
            "the index was built with, or run `grepogram embed --reembed` to rebuild the index "
            "with it"
        )
    raise QueryParityError(
        f"the local query embedder does not match the stored vectors {found}; run `grepogram "
        "embed` to embed with the bulk model, and check [models] local_backend and onnx_file or "
        'set query_provider = "same" and sync_embedder = "bulk"'
    )


def query_parity(
    conn: sqlite3.Connection,
    embedder: QueryEmbedder | OpenAIEmbedder,
    budget: remote.RequestBudget = remote.BACKGROUND_BUDGET,
    *,
    writing: bool = False,
    send: Send | None = None,
    sample: int = PARITY_SAMPLE,
) -> float:
    """The parity value of ``embedder``, passing or not: the one kept in ``meta`` for these
    settings where :func:`check_query_parity` allows it, else measured now and kept. Raises
    :class:`EmbeddingSpaceMismatch` for another stored space and :class:`QueryParityError` when
    there is nothing to compare with."""
    check_embedding_space(conn, embedder)
    stored_model = db.get_meta(conn, db.META_EMBED_MODEL)
    settings = json.dumps([*embedder.settings, stored_model])
    key = db.META_QUERY_PARITY_PREFIX + hashlib.sha256(settings.encode()).hexdigest()[:16]
    is_remote = isinstance(embedder, OpenAIEmbedder)
    cached = db.get_meta(conn, key)
    if cached is not None and not (is_remote and writing):
        value, _, failed_at = cached.partition(" ")
        if not is_remote or float(value) >= QUERY_PARITY_MIN:
            return float(value)
        if failed_at and time.time() - float(failed_at) < PARITY_RETRY_S:
            return float(value)
    measured = _measure_parity(conn, embedder, budget, send, sample)
    if measured is None:
        raise QueryParityError(
            "the dense index holds no vectors to check the embedder against; "
            "run `grepogram embed` first"
            if isinstance(embedder, QueryEmbedder)
            else "no stored vector can be compared with the remote embedder; "
            "run `grepogram embed --reembed`"
        )
    kept = repr(measured)
    if is_remote and not measured >= QUERY_PARITY_MIN:
        kept = f"{kept} {time.time()!r}"
    try:
        db.set_meta(conn, key, kept)
    except sqlite3.OperationalError:
        log.warning("the parity result was not saved (the index is busy)")
    log.info("embedder parity: mean cosine %.4f", measured)
    return measured


def _measure_parity(
    conn: sqlite3.Connection,
    embedder: QueryEmbedder | OpenAIEmbedder,
    budget: remote.RequestBudget,
    send: Send | None,
    sample: int,
) -> float | None:
    """The mean cosine over the sample, ``None`` when there is no stored vector to sample.

    The sample is units neither side truncates; an index of long units only is sampled from its
    shortest ones instead, and so is one whose sample a remote endpoint takes too little of.
    """
    if not db.has_vectors(conn):
        return None
    picked = _spread(conn, db.parity_unit_ids(conn, embedder.name, embedder.sample_chars), sample)
    shortest = db.shortest_embedded_unit_ids(conn, embedder.name, 4 * PARITY_SAMPLE)
    if not picked:
        picked = _spread(conn, shortest, sample)
    if not picked:
        return None
    if isinstance(embedder, QueryEmbedder):
        units = db.get_units_by_ids(conn, list(picked))
        fresh = embedder.embed([unit.text for unit in units])
        return _mean_cosine(picked, units, fresh)
    if send is None:

        def send(texts: list[str]) -> list[list[float]]:
            return embedder.embed(texts, budget)

    units, fresh = _taken(conn, send, db.get_units_by_ids(conn, list(picked)))
    if len(units) < min(PARITY_MIN_SAMPLE, len(picked)):
        rest = [unit_id for unit_id in shortest if unit_id not in picked]
        other = _spread(conn, rest, sample)
        picked |= other
        more, vectors = _taken(conn, send, db.get_units_by_ids(conn, list(other)))
        units, fresh = [*units, *more], [*fresh, *vectors]
    if len(units) < min(PARITY_MIN_SAMPLE, len(picked)):
        raise QueryParityError(
            f"the remote embedding endpoint took only {len(units)} of {len(picked)} sampled "
            "texts, too few to tell whether it matches the stored vectors; check the endpoint, "
            "or lower [models] max_seq_length"
        )
    return _mean_cosine(picked, units, fresh)


def _taken(
    conn: sqlite3.Connection, send: Send, units: list[UnitRow]
) -> tuple[list[UnitRow], list[list[float]]]:
    """The sampled ``units`` a remote endpoint takes, with their vectors. When a request fails
    for what may be in it and grepogram's own word is accepted, the units go one by one and
    those that fail are left out. A request that took the server down is remembered, and the
    sample goes one by one from then on."""
    if not units:
        return [], []
    probed = False
    if not db.parity_broke_off(conn):
        try:
            return units, send([unit.text for unit in units])
        except RemoteError as exc:
            if not remote.may_be_input(exc):
                raise
            try:
                _probe(send, exc)
            except RemoteError as down:
                if _took_down(exc, down):
                    with contextlib.suppress(sqlite3.OperationalError):
                        db.set_embed_slow(conn, [u.id for u in units if u.id is not None])
                raise
            probed = True
    kept: list[UnitRow] = []
    vectors: list[list[float]] = []
    for unit in units:
        try:
            vectors += send([unit.text])
        except RemoteError as exc:
            if not remote.may_be_input(exc):
                raise
            if not probed:
                _probe(send, exc)
                probed = True
            continue
        kept.append(unit)
    return kept, vectors


def _took_down(failure: RemoteError, after: RemoteError) -> bool:
    """Whether ``failure`` broke off and the probe ``after`` it got no answer at all, which gives
    ``after`` the hint for a server that died."""
    if not isinstance(failure, remote.RemoteBroken) or after.status is not None:
        return False
    if isinstance(after, remote.ConsentWithdrawn):
        return False
    after.hint = (
        "the server may have died on the request; see its log and lower [models] embed_batch "
        "or max_seq_length"
    )
    return True


def _probe(send: Send, failure: RemoteError) -> None:
    """Send a short text of grepogram's own after ``failure``. When that fails too no content
    explains it: the endpoint is down or a setting is wrong, and the error is raised."""
    try:
        send([_PROBE_TEXT])
    except RemoteError as exc:
        if remote.may_be_input(exc):
            raise failure from None
        raise


def _mean_cosine(
    stored: dict[int, list[float]], units: Sequence[UnitRow], fresh: list[list[float]]
) -> float:
    return sum(
        _cosine(stored[unit.id], vector)
        for unit, vector in zip(units, fresh, strict=True)
        if unit.id is not None
    ) / len(units)


def _spread(conn: sqlite3.Connection, ids: Sequence[int], count: int) -> dict[int, list[float]]:
    """Up to ``count`` stored vectors of ``ids``, spread from first to last."""
    picked: dict[int, list[float]] = {}
    wanted = min(count, len(ids))
    for position in range(wanted):
        start = position * (len(ids) - 1) // max(wanted - 1, 1)
        for unit_id in ids[start:]:
            if unit_id in picked:
                continue
            vector = db.unit_vector(conn, unit_id)
            if vector is not None:
                picked[unit_id] = vector
                break
    return picked


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    norms = math.hypot(*left) * math.hypot(*right)
    return sum(a * b for a, b in zip(left, right, strict=True)) / norms if norms else 0.0


def ensure_embedding_space(
    conn: sqlite3.Connection,
    embedder: Embedder,
    reembed: bool = False,
    *,
    parity: bool = True,
    send: Send | None = None,
    sample: int = PARITY_SAMPLE,
) -> None:
    """Make ``unit_vec`` and ``meta`` agree with ``embedder``; ``reembed`` starts from scratch.

    A database never embedded gets its table created and ``embed_model`` recorded. One
    embedded with another model or width raises :class:`EmbeddingSpaceMismatch`
    — vectors from two spaces cannot be compared — unless ``reembed`` is set, which drops the
    vectors, flags every unit dirty and records the new space; ``reembed`` does the same for a
    matching space, which is how a deliberate full re-embed begins and which forgets every
    parity result. A query embedder, and a remote one facing stored vectors, writes nothing
    before :func:`check_query_parity` passes; a re-embed replaces a remote one's space instead.
    ``parity = False`` is a pass with nothing to write, which has nothing to check.

    A re-embed asks the embedder first and drops nothing unless it answers, so a refused key or a
    dead endpoint (:class:`~grepogram.remote.RemoteError`) leaves the stored vectors alone. The
    probe is as many short texts as the pass puts in one request (``models.embed_batch`` for a
    remote embedder), which an endpoint with a lower limit on inputs refuses too.
    """
    if parity and not (reembed and isinstance(embedder, OpenAIEmbedder)):
        check_query_parity(conn, embedder, writing=True, send=send, sample=sample)
    try:
        check_embedding_space(conn, embedder)
    except EmbeddingSpaceMismatch:
        if not reembed:
            raise
    if reembed:
        units, _ = db.unit_totals(conn)
        size = embedder.batch if isinstance(embedder, OpenAIEmbedder) else EMBED_BATCH
        probe = [_PROBE_TEXT] * max(1, min(units, size, EMBED_BATCH))
        if send is None:
            embedder.embed(probe)
        else:
            send(probe)
    with db.transaction(conn):
        if reembed:
            db.ensure_vec_table(conn, embedder.dim, drop=True)
            db.reset_embedded(conn)
            db.drop_query_parity(conn)
            log.info("dense index reset for %s (%d-d)", embedder.name, embedder.dim)
        else:
            db.ensure_vec_table(conn, embedder.dim)
        db.set_meta(conn, db.META_EMBED_MODEL, embedder.name)


def embed_dirty_units(
    conn: sqlite3.Connection,
    embedder: Embedder,
    batch: int = EMBED_BATCH,
    budget: Budget | None = None,
    *,
    wait: QuotaWait | None = None,
) -> int:
    """Embed every unit flagged ``dirty`` and store the vectors; returns how many were embedded.

    Units are read in id order in slices of ``batch``, embedded together and written in one
    transaction per slice — the old vector of a re-embedded unit is deleted first, since vec0
    neither updates in place nor accepts a duplicate rowid — after which they are marked clean
    with ``embedded_model``. A zero vector (a fake embedder's answer to a text without features)
    is not stored: it has no cosine distance and would hold a KNN slot with a ``NULL`` one; the
    unit still counts as embedded. Stops between slices once ``budget`` expires, leaving the
    rest flagged for the next run.

    A remote embedder's pass is :class:`_RemotePass`; ``wait`` waits out its rate limits.

    Raises :class:`EmbeddingSpaceMismatch` when the stored vectors belong to another model, and
    :class:`~grepogram.remote.RemoteError` when a remote embedder fails: the slices already
    written stay, and the rest stays flagged.
    """
    if batch <= 0:
        raise ValueError(f"batch must be positive, got {batch}")
    if isinstance(embedder, QueryEmbedder) and not db.count_dirty_units(conn):
        return 0
    if isinstance(embedder, OpenAIEmbedder):
        done = _RemotePass(conn, embedder, min(batch, embedder.batch), budget, wait).run()
    else:
        ensure_embedding_space(conn, embedder)
        done = 0
        after_id = 0
        while budget is None or not budget.expired:
            units = db.get_dirty_units(conn, batch, after_id)
            if not units:
                break
            after_id = [unit.id for unit in units if unit.id is not None][-1]
            _store_vectors(conn, embedder.name, units, embedder.embed([u.text for u in units]))
            done += len(units)
    if done:
        log.info("embedded %d units with %s", done, embedder.name)
    return done


def waiting(send: Send, wait: QuotaWait | None) -> Send:
    """``send``, repeated for as long as ``wait`` waits out its rate limit."""

    def patient(texts: list[str]) -> list[list[float]]:
        while True:
            try:
                return send(texts)
            except RemoteQuotaError as exc:
                if wait is None or not wait(exc):
                    raise

    return patient


class _RemotePass:
    """One pass of a remote embedder over the dirty units. A slice is at most one request, so
    every answer is stored as it comes, and a budgeted pass gives each request no more than the
    time left.

    A request starts at one unit and at most doubles from there, as far as what the last one
    took says the next fits in half the time it may take. So a slow server is never sent more
    than it manages, and nothing about its speed has to be kept between passes.

    Three queues, in this order: units never failed on; units a budget ran out on, one by one;
    and, without a budget only, units the endpoint failed on under these settings, one by one.
    A request that took the server down leaves its units in the second queue, and while two or
    more wait there every request holds one unit. One that takes it down again, sent alone, is
    remembered as failed, so that no sync sends it any more.
    A budget without a limit, an import's, is one that runs no unit out of time and skips those.
    With no limit a unit sent alone gets one try, since the probe after it tells an outage from
    the unit, and the pass logs how far it is every :data:`PROGRESS_S`.

    A request that fails for what may be in it (:func:`~grepogram.remote.may_be_input`) is taken
    apart: when a short text of grepogram's own is accepted, the units are sent one by one, and
    one that fails is remembered and passed over. When that text fails too, the pass stops.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        embedder: OpenAIEmbedder,
        batch: int,
        budget: Budget | None,
        wait: QuotaWait | None,
    ) -> None:
        self.conn = conn
        self.embedder = embedder
        self.limit = self.most = batch
        self.size = 1
        self.succeeded = 0
        self.patience = GROW_AFTER
        self.budget = budget
        self.unlimited = budget is None or budget.seconds is None
        self.wait = wait
        self.key = embedder.failure_key
        self.failed_after = 0.0
        self.lost = 0.0
        self.total = 0
        self.reported = 0.0
        self.done = 0
        self.failures = 0
        self.answered = False
        self.stopped = False
        self.retrying = False
        self.shrunk = False
        self.streak: list[int] = []
        self.slow: set[int] = set()

    def send(self, texts: list[str], *, alone: bool = False) -> list[list[float]]:
        """One request, its rate limit waited out (:func:`waiting`)."""
        return waiting(functools.partial(self._attempt, alone=alone), self.wait)(texts)

    def _attempt(self, texts: list[str], *, alone: bool) -> list[list[float]]:
        started = time.monotonic()
        try:
            vectors = _request(self.embedder, texts, self.budget, alone)
        except RemoteError:
            self.failed_after = time.monotonic() - started
            raise
        self.answered = True
        return vectors

    @property
    def over(self) -> bool:
        return self.stopped or (self.budget is not None and self.budget.expired)

    def run(self) -> int:
        conn, key = self.conn, self.key
        fresh = db.fresh_unit_ids(conn, key)
        slow = db.slow_unit_ids(conn, key)
        retry = db.failed_unit_ids(conn, key) if self.budget is None else []
        self.slow = set(slow)
        if len(slow) > 1:
            # a request of several may have taken the server down: do not build one like it
            self.limit = self.most = 1
        try:
            ensure_embedding_space(
                conn,
                self.embedder,
                parity=bool(fresh or slow or retry),
                send=self.send,
                sample=PARITY_SAMPLE if self.unlimited else PARITY_MIN_SAMPLE,
            )
        except RemoteError as exc:
            if _out_of_time(exc, self.budget):
                return 0
            raise
        self.total = len(fresh) + len(slow) + len(retry)
        self.reported = time.monotonic()
        try:
            start = 0
            while start < len(fresh) and not self.over:
                ids = fresh[start : start + self.size]
                if self.take(db.get_units_by_ids(conn, ids)):
                    start += len(ids)
            self.singly(slow)
            self.retrying = True
            self.singly(retry)
        finally:
            if self.failures:
                log.warning("the endpoint failed on the text of %d units", self.failures)
        return self.done

    def singly(self, ids: list[int]) -> None:
        for unit_id in ids:
            if self.over:
                break
            self.take(db.get_units_by_ids(self.conn, [unit_id]))

    def take(self, units: list[UnitRow], probed: bool = False) -> bool:
        """Embed ``units`` in one request, taking it apart when it fails for what may be in it.
        ``False`` when they are to be sent again, in smaller requests. ``probed`` marks one unit
        sent on its own after a probe was answered: a failure of it is the unit's."""
        if not units:
            return True
        had = None if self.budget is None else self.budget.remaining
        try:
            vectors = self.send(
                [unit.text for unit in units], alone=self.unlimited and len(units) == 1
            )
        except RemoteError as exc:
            if _out_of_time(exc, self.budget):
                self.cut(units, had)
                return True
            if not remote.may_be_input(exc):
                self.forget_streak()
                raise
            if probed:
                self.fail(units[0], exc, self.failed_after)
                again = True
            else:
                again = self.apart(units, exc, self.failed_after)
            self.progress()
            return again
        _store_vectors(self.conn, self.embedder.name, units, vectors)
        self.done += len(units)
        self.streak.clear()
        self.lost = 0.0
        if not probed:
            self.grow()
            self.pace(len(units))
        self.progress()
        return True

    def progress(self) -> None:
        """Log how far a pass without a limit is, :data:`PROGRESS_S` apart: counts only."""
        if not self.unlimited or time.monotonic() - self.reported < PROGRESS_S:
            return
        self.reported = time.monotonic()
        log.info(
            "embedding: %d units embedded, %d set aside, %d remaining",
            self.done,
            self.failures,
            max(0, self.total - self.done - self.failures),
        )

    def grow(self) -> None:
        """Double a request size that was cut, after enough requests in a row succeeded."""
        self.succeeded += 1
        if self.succeeded >= self.patience and self.limit < self.most:
            self.limit = min(self.most, 2 * self.limit)
            self.succeeded = 0

    def shrink(self, size: int) -> None:
        """Send at most ``size`` units from here, and ask for a longer run before growing."""
        self.limit = self.size = max(1, size)
        self.succeeded = 0
        self.patience *= 2

    def pace(self, sent: int) -> None:
        """Size the next request by what the last one, of ``sent`` units, took to be answered."""
        allowance = remote.BACKGROUND_BUDGET.seconds
        left = None if self.budget is None else self.budget.remaining
        if left is not None:
            allowance = min(allowance, left)
        took = self.embedder.last_took
        fits = int(allowance / 2 * sent / took) if took > 0 else self.limit
        self.size = max(1, min(self.limit, 2 * sent, fits))

    def apart(self, units: list[UnitRow], failure: RemoteError, took: float) -> bool:
        """Take a failed request apart: probe the endpoint, then send its units one by one.
        ``False`` when they are to be sent again instead, in smaller requests."""
        self.succeeded = 0
        if self.budget is not None and self.budget.expired:
            self.cut(units, None)
            return True
        try:
            _probe(self.send, failure)
        except RemoteError as exc:
            took_down = _took_down(failure, exc)
            if took_down:
                self.took_server_down(units)
            if _out_of_time(exc, self.budget):
                if took_down:
                    self.stopped = True
                else:
                    self.cut(units, None)
                return True
            # a server may still be at work on the request given up on: once, ask for less
            timed_out = isinstance(exc, RemoteTimeout) and isinstance(failure, RemoteTimeout)
            if timed_out and self.unlimited and len(units) > 1 and not self.shrunk:
                self.shrunk = True
                self.shrink(len(units) // 8)
                return False
            self.forget_streak()
            raise
        self.streak.clear()
        if len(units) == 1:
            self.fail(units[0], failure, took)
            return True
        before = self.failures
        for unit in units:
            if self.over:
                return True
            self.take([unit], probed=True)
        if self.failures == before and not self.stopped:
            log.warning(
                "the endpoint did not take %d texts in one request and took each alone; "
                "lower [models] embed_batch",
                len(units),
            )
            self.shrink(len(units) // 2)
        return True

    def took_server_down(self, units: list[UnitRow]) -> None:
        """Send ``units`` after the others from now on. One that was waiting there already and
        was sent alone is named by that, and is remembered as failed."""
        ids = [unit.id for unit in units if unit.id is not None]
        db.set_embed_slow(self.conn, ids)
        if len(ids) == 1 and ids[0] in self.slow:
            db.set_embed_failed(self.conn, ids, self.key)

    def cut(self, units: list[UnitRow], had: float | None) -> None:
        """The budget ran out on ``units``, which ends the pass. A unit cut alone goes to the back
        of the queue. One that had half of the budget the run was given, from an endpoint that was
        answering, is one no budgeted pass can afford, and is remembered as failed."""
        self.stopped = True
        ids = [unit.id for unit in units if unit.id is not None]
        if self.retrying or len(ids) != 1:
            return
        db.set_embed_slow(self.conn, ids)
        given = None if self.budget is None else self.budget.seconds
        if self.answered and had is not None and given is not None and had >= given / 2:
            db.set_embed_failed(self.conn, ids, self.key)
            self.failures += 1

    def fail(self, unit: UnitRow, failure: RemoteError, took: float) -> None:
        """Remember that the endpoint failed on ``unit``. Failures in a row are followed by a
        probe, and end the pass once they have cost too much time with nothing embedded."""
        if unit.id is None:
            return
        db.set_embed_failed(self.conn, [unit.id], self.key)
        self.failures += 1
        if failure.status in remote.REFUSED_INPUT:
            return
        self.streak.append(unit.id)
        self.lost += took
        if self.lost >= FAILURES_LOST_S:
            self.confirm_alive(failure)
            failure.hint = (
                "the endpoint answers but failed on the last units, which are set aside; "
                "lower [models] embed_batch or max_seq_length"
            )
            raise failure
        if len(self.streak) >= FAILED_IN_A_ROW:
            self.confirm_alive(failure)

    def confirm_alive(self, failure: RemoteError) -> None:
        """Probe after failures in a row: answered, they were about the units."""
        try:
            _probe(self.send, failure)
        except RemoteError:
            self.forget_streak()
            raise
        self.streak.clear()

    def forget_streak(self) -> None:
        """The endpoint itself stopped working: what failed just before is not held against
        the units."""
        if not self.retrying:
            db.set_embed_failed(self.conn, self.streak, None)


def _request(
    embedder: OpenAIEmbedder, texts: list[str], budget: Budget | None, alone: bool
) -> list[list[float]]:
    """``embedder.embed(texts)``, its retries and waits kept inside ``budget``; ``alone`` gives
    what may be about the text one try."""
    left = None if budget is None else budget.remaining
    usual = remote.BACKGROUND_BUDGET
    if left is None:
        if not alone:
            return embedder.embed(texts)
        return embedder.embed(
            texts, remote.RequestBudget(usual.tries, usual.seconds, input_tries=1)
        )
    return embedder.embed(texts, remote.RequestBudget(usual.tries, min(usual.seconds, left)))


def _out_of_time(exc: RemoteError, budget: Budget | None) -> bool:
    """Whether a request failed only because ``budget`` ran out on it: no answer came."""
    if budget is None or isinstance(exc, remote.ConsentWithdrawn | remote.RemoteMalformed):
        return False
    return (exc.status is None or isinstance(exc, RemoteTimeout)) and budget.expired


def _store_vectors(
    conn: sqlite3.Connection,
    model: str,
    units: Sequence[UnitRow],
    vectors: list[list[float]],
) -> None:
    """One transaction: the vectors of ``units`` replace their old ones and clear their flag."""
    if len(vectors) != len(units):
        raise RuntimeError(
            f"embedder {model} returned {len(vectors)} vectors for {len(units)} texts"
        )
    ids = [unit.id for unit in units if unit.id is not None]
    with db.transaction(conn):
        conn.executemany(_VEC_DELETE, [(unit_id,) for unit_id in ids])
        conn.executemany(
            _VEC_INSERT,
            [
                (unit.id, unit.chat_id, unit.date_start, sqlite_vec.serialize_float32(vector))
                for unit, vector in zip(units, vectors, strict=True)
                if any(vector)
            ],
        )
        db.set_embedded(conn, ids, model)


@dataclass(frozen=True, slots=True)
class _Neighbour:
    rowid: int
    chat_id: int
    distance: float


def knn(
    conn: sqlite3.Connection,
    qvec: Sequence[float],
    filters: Filters,
    k: int,
    fanout_max: int,
) -> list[tuple[int, float]]:
    """The ``k`` units nearest to ``qvec`` under ``filters``, as ``(unit id, cosine distance)``
    nearest first.

    ``[]`` when ``unit_vec`` does not exist or is empty, when the filter selects no chat, and
    for a zero query vector (which has no cosine distance). ``chat_id`` is the partition key and
    supports ``=`` only: a filter over at most ``fanout_max`` chats runs one KNN per chat and
    merges them; a wider filter runs a single KNN ``k *`` :data:`KNN_OVERFETCH` deep and drops
    the other chats' rows afterwards, which may leave fewer than ``k``; no chat filter is one
    plain KNN. ``since`` / ``until`` become ``date_start`` constraints inside the KNN. Raises
    :class:`EmbeddingSpaceMismatch` when ``qvec`` has another width than the table.
    """
    if k <= 0 or not any(qvec) or (filters.chat_ids is not None and not filters.chat_ids):
        return []
    if not db.has_vectors(conn):
        return []
    dim = db.vec_dim(conn)
    if dim != len(qvec):
        raise EmbeddingSpaceMismatch(
            f"the query vector has {len(qvec)} dimensions but {db.VEC_TABLE} stores {dim}; "
            "the embedding model changed, run `grepogram embed --reembed`"
        )
    query = sqlite_vec.serialize_float32(list(qvec))
    chat_ids = None if filters.chat_ids is None else sorted(filters.chat_ids)
    if chat_ids is not None and len(chat_ids) <= fanout_max:
        found = [n for chat_id in chat_ids for n in _neighbours(conn, query, k, filters, chat_id)]
    else:
        found = _neighbours(conn, query, k if chat_ids is None else k * KNN_OVERFETCH, filters)
        if chat_ids is not None:
            wanted = set(chat_ids)
            found = [n for n in found if n.chat_id in wanted]
    found.sort(key=lambda n: (n.distance, n.rowid))
    return [(n.rowid, n.distance) for n in found[:k]]


def _neighbours(
    conn: sqlite3.Connection,
    query: bytes,
    k: int,
    filters: Filters,
    chat_id: int | None = None,
) -> list[_Neighbour]:
    """One vec0 KNN: ``k`` rows nearest to ``query``, within one partition when ``chat_id`` is
    given, within the date bounds of ``filters``; rows without a distance (zero vectors) are
    dropped."""
    sql = f"SELECT rowid, chat_id, distance FROM {db.VEC_TABLE} WHERE embedding MATCH ? AND k = ?"
    params: list[object] = [query, k]
    if chat_id is not None:
        sql += " AND chat_id = ?"
        params.append(chat_id)
    if filters.since is not None:
        sql += " AND date_start >= ?"
        params.append(filters.since)
    if filters.until is not None:
        sql += " AND date_start <= ?"
        params.append(filters.until)
    return [
        _Neighbour(int(row["rowid"]), int(row["chat_id"]), float(row["distance"]))
        for row in conn.execute(sql, params)
        if row["distance"] is not None
    ]
