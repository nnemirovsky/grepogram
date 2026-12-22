"""A developer's eval of search quality and latency: rerankers and query embedders.

``python -m grepogram.search_eval run --queries FILE --out REPORT`` runs the real
:func:`grepogram.search.search` (hybrid, top :data:`K`) over the user's index once per variant and
writes a JSON report; ``... compare REPORT...`` prints reports side by side. It is not a CLI
command and not part of the plugin. It never syncs, embeds units or edits the config; the one
thing it writes to ``index.db`` is what any search writes, the cached parity result.

**Variants** are every pairing of the two sides:

- the embedder answering queries: ``bulk`` (``models.embed_provider``) and, when the config names
  another one (``query_provider = "local"``), ``query``;
- the reranker: ``local`` (``models.rerank``, or the shipped model when that key names a remote
  one) and, when ``rerank_provider`` is remote, ``configured``.

A remote side is used only when it is confirmed for what the eval sends it, else its variants are
``refused`` before any text leaves. A confirmation made with ``query_provider = "local"`` does not
cover queries, so it does not cover ``bulk`` here. A variant whose search fell back (dense side
or rerank unavailable, parity check failed) is ``failed`` when that hit every query and
``degraded`` when it hit some, with the reason and the count, and gets no metrics.

**Queries** are JSON lines, ``{"query": ..., "lang": ..., "relevant": [message links]}``, in a
file kept outside the repo. A link is a ``t.me`` post link (public or ``/c/``) or the
``tg://openmessage`` form a search answers with for a private chat or legacy group. A link to a
message the index does not hold is reported on stderr and left out; a query with none left is
skipped. A channel comment is linked through its discussion group, so the channel's post thread,
which only quotes it, does not count as finding it.

**Relevance.** A hit finds a relevant message when its chat is that message's and ``msg_ids``
holds it, and each relevant message is found once, by the highest hit holding it.

- nDCG@10, binary gain: a hit that newly finds ``n`` relevant messages counts as ``n`` relevant
  results in a row (so it takes ``n`` of the ten positions, and one window holding every relevant
  message scores 1.0); a hit that finds nothing new takes one position and gains nothing. The
  ideal is ``min(relevant, 10)`` relevant results first.
- MRR@10: 1 over the rank of the first hit that finds a relevant message, 0 without one.

Latency is the wall time of one search after a warm-up search per variant (model load and the
parity check are not counted); p50 and p95 are nearest-rank. The report holds metrics, settings
and counts, never a query, a link or message text, so it can be shared.
"""

import argparse
import dataclasses
import datetime as dt
import json
import math
import sqlite3
import sys
import time
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from grepogram import __version__, config, db, embed, index, leads, remote, search
from grepogram import rerank as reranking
from grepogram.embed import Embedder, ModelUnavailable
from grepogram.models import Config, Hit, ModelsCfg, SearchResult
from grepogram.paths import Paths
from grepogram.rerank import Reranker

K = 10
Target = tuple[int, int]
"""A relevant message: ``(chats.id, msg_id)``."""


class EvalError(Exception):
    """The eval cannot run as asked; the message holds no query and no message text."""


@dataclass(frozen=True, slots=True)
class Query:
    line: int
    text: str
    lang: str
    relevant: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Scorable:
    query: Query
    relevant: frozenset[Target]


@dataclass(frozen=True, slots=True)
class _Measure:
    lang: str
    ndcg: float
    mrr: float
    ms: float


@dataclass(frozen=True, slots=True)
class _Side[ModelT]:
    """One embedder or reranker of the matrix, loaded once."""

    name: str
    settings: dict[str, Any]
    model: ModelT | None = None
    status: str = "ok"
    reason: str | None = None
    parity: float | None = None


# --- queries and links -----------------------------------------------------------------------


def read_queries(path: Path) -> list[Query]:
    """The queries of a JSONL file; blank lines are skipped. Errors name the line alone."""
    queries: list[Query] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            raise EvalError(f"line {number}: not a JSON object") from None
        fields = raw if isinstance(raw, dict) else {}
        text, lang, relevant = (fields.get(key) for key in ("query", "lang", "relevant"))
        if not (
            isinstance(text, str)
            and text.strip()
            and isinstance(lang, str)
            and lang not in ("", "all")
            and isinstance(relevant, list)
            and relevant
            and all(isinstance(link, str) for link in relevant)
        ):
            raise EvalError(
                f'line {number}: expected "query" and "lang" strings and a non-empty "relevant" '
                "list of message links"
            )
        queries.append(Query(number, text, lang, tuple(relevant)))
    return queries


def resolve_link(conn: sqlite3.Connection, link: str) -> set[Target]:
    """The stored messages ``link`` names: none when it is not a message link or the message is
    not indexed, several for a private chat two accounts both hold under that number."""
    parts = urlsplit(link.strip())
    if parts.scheme == "tg" and parts.netloc == "openmessage":
        return _stored(conn, _open_message(conn, parse_qs(parts.query)))
    lead = leads.normalize(link)
    if lead is None or lead.msg_id is None:
        return set()
    if lead.kind == "post" and lead.username is not None:
        chats = [chat.id for chat in db.chats_for_username(conn, lead.username)]
    elif lead.kind == "private_post" and lead.peer_id is not None:
        chat = db.get_chat_by_peer(conn, lead.peer_id, "")
        chats = [] if chat is None else [chat.id]
    else:
        chats = []
    return _stored(conn, [(chat_id, lead.msg_id) for chat_id in chats])


def _open_message(conn: sqlite3.Connection, params: dict[str, list[str]]) -> list[Target]:
    msg_id = leads.number(params.get("message_id", [""])[0])
    user = leads.number(params.get("user_id", [""])[0])
    group = leads.number(params.get("chat_id", [""])[0])
    if msg_id is None:
        return []
    peer, types = (user, ("user", "bot")) if user is not None else (None, ("group",))
    if peer is None and group is not None:
        peer = -group
    return [(c.id, msg_id) for c in db.list_chats(conn) if c.peer_id == peer and c.type in types]


def _stored(conn: sqlite3.Connection, targets: Sequence[Target]) -> set[Target]:
    return {
        (chat_id, msg_id)
        for chat_id, msg_id in targets
        if msg_id <= leads.MSG_ID_MAX and db.get_message(conn, chat_id, msg_id) is not None
    }


def _scorable(conn: sqlite3.Connection, queries: Sequence[Query]) -> tuple[list[_Scorable], int]:
    """The queries with their relevant messages, and how many links named nothing stored."""
    found: list[_Scorable] = []
    unknown = 0
    for query in queries:
        relevant: set[Target] = set()
        for link in query.relevant:
            targets = resolve_link(conn, link)
            if not targets:
                unknown += 1
                _say(f"line {query.line}: not an indexed message link: {link}")
            relevant |= targets
        if relevant:
            found.append(_Scorable(query, frozenset(relevant)))
        else:
            _say(f"line {query.line}: no relevant message is indexed, the query is skipped")
    return found, unknown


# --- metrics ---------------------------------------------------------------------------------


def gains(hits: Sequence[Hit], relevant: AbstractSet[Target]) -> list[int]:
    """For each hit, how many relevant messages it is the first to hold."""
    seen: set[Target] = set()
    out: list[int] = []
    for hit in hits:
        new = {(hit.chat.id, msg_id) for msg_id in hit.msg_ids} & relevant - seen
        seen |= new
        out.append(len(new))
    return out


def ndcg(found: Sequence[int], relevant: int, k: int = K) -> float:
    """nDCG@``k`` of :func:`gains` against ``relevant`` messages (module docstring)."""
    flags = [flag for n in found for flag in ([1] * n or [0])][:k]
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(relevant, k) + 1))
    if not ideal:
        return 0.0
    return sum(flag / math.log2(rank + 1) for rank, flag in enumerate(flags, start=1)) / ideal


def mrr(found: Sequence[int], k: int = K) -> float:
    return next((1.0 / rank for rank, n in enumerate(found[:k], start=1) if n), 0.0)


def percentile(values: Sequence[float], percent: int) -> float:
    """The nearest-rank percentile of a non-empty list."""
    ordered = sorted(values)
    return ordered[max(math.ceil(percent * len(ordered) / 100), 1) - 1]


def _summary(measures: Sequence[_Measure]) -> dict[str, dict[str, float]]:
    groups = {"all": list(measures)}
    for lang in sorted({m.lang for m in measures}):
        groups[lang] = [m for m in measures if m.lang == lang]
    return {
        name: {
            "queries": len(group),
            "ndcg@10": round(sum(m.ndcg for m in group) / len(group), 4),
            "mrr@10": round(sum(m.mrr for m in group) / len(group), 4),
            "p50_ms": round(percentile([m.ms for m in group], 50), 1),
            "p95_ms": round(percentile([m.ms for m in group], 95), 1),
        }
        for name, group in groups.items()
    }


# --- the two sides ---------------------------------------------------------------------------


def _shareable(text: str) -> str:
    """``text`` without the home directory, which names the user."""
    return text.replace(str(Path.home()), "~")


def _host(endpoint: str) -> str | None:
    return urlsplit(endpoint).hostname


def _embedders(conn: sqlite3.Connection, cfg: Config) -> list[_Side[Embedder]]:
    models = cfg.models
    bulk_cfg = dataclasses.replace(cfg, models=dataclasses.replace(models, query_provider="same"))
    remote_bulk = models.embed_provider != "local"
    settings: dict[str, Any] = {
        "side": "bulk",
        "provider": models.embed_provider,
        "model": _shareable(models.embed),
        "backend": None if remote_bulk else "torch",
        "endpoint_host": _host(models.embed_endpoint) if remote_bulk else None,
    }
    name = f"bulk:{models.embed_provider}"
    if remote_bulk and not remote.confirmed(bulk_cfg, "embed"):
        reason = (
            "the remote embedding model is not confirmed to receive search queries; set "
            '[models] query_provider = "same", run `grepogram models remote --embed`, then set '
            "it back"
        )
        sides = [_Side[Embedder](name, settings, status="refused", reason=reason)]
    else:
        sides = [_load_embedder(conn, name, settings, bulk_cfg, embed.load_embedder)]
    if not embed.query_is_bulk(models):
        onnx = models.local_backend == "onnx"
        settings = {
            "side": "query",
            "provider": "local",
            "model": _shareable(models.embed),
            "backend": models.local_backend,
            "onnx_file": Path(models.onnx_file or embed.ONNX_DEFAULT_FILE).name if onnx else None,
            "endpoint_host": None,
        }
        name = f"query:{models.local_backend}"
        sides.append(_load_embedder(conn, name, settings, cfg, embed.load_query_embedder))
    return sides


def _load_embedder(
    conn: sqlite3.Connection,
    name: str,
    settings: dict[str, Any],
    cfg: Config,
    load: search.EmbedderLoader,
) -> _Side[Embedder]:
    """The loaded embedder, checked against the stored space before any query is spent on it."""
    parity: float | None = None
    try:
        if not db.has_vectors(conn):
            raise ModelUnavailable(search.NO_VECTORS)
        model = load(cfg)
        if isinstance(model, embed.QueryEmbedder):
            parity = index.query_parity(conn, model)
        index.check_embedding_space(conn, model)
        index.check_query_parity(conn, model)
    except (ModelUnavailable, index.EmbeddingSpaceMismatch) as exc:
        reason = _shareable(str(exc))
        return _Side(name, settings, status="failed", reason=reason, parity=parity)
    return _Side(name, settings, model, parity=parity)


def _rerankers(cfg: Config) -> list[_Side[Reranker]]:
    models = cfg.models
    provider = models.rerank_provider
    local = dataclasses.replace(
        models,
        rerank_provider="local",
        rerank=models.rerank if provider == "local" else ModelsCfg().rerank,
    )
    sides = [
        _load_reranker(
            "local",
            _reranker_settings("local", local.rerank, None),
            dataclasses.replace(cfg, models=local),
        )
    ]
    if provider == "local":
        return sides
    settings = _reranker_settings(provider, models.rerank, _host(models.rerank_endpoint))
    if remote.confirmed(cfg, "rerank"):
        sides.append(_load_reranker(provider, settings, cfg))
    else:
        reason = (
            "the remote reranking model is not confirmed for this provider, endpoint and model; "
            "run `grepogram models remote --rerank`"
        )
        sides.append(_Side(provider, settings, status="refused", reason=reason))
    return sides


def _reranker_settings(provider: str, model: str, host: str | None) -> dict[str, Any]:
    return {"provider": provider, "model": _shareable(model), "endpoint_host": host}


def _load_reranker(name: str, settings: dict[str, Any], cfg: Config) -> _Side[Reranker]:
    try:
        return _Side(name, settings, reranking.load_reranker(cfg))
    except ModelUnavailable as exc:
        return _Side(name, settings, status="failed", reason=_shareable(str(exc)))


# --- run -------------------------------------------------------------------------------------


def evaluate(conn: sqlite3.Connection, cfg: Config, queries: Sequence[Query]) -> dict[str, Any]:
    """The report of every variant over ``queries``."""
    scorable, unknown = _scorable(conn, queries)
    if not scorable:
        raise EvalError("no query has a relevant message in the index")
    embedders = _embedders(conn, cfg)
    rerankers = _rerankers(cfg)
    variants = [
        _variant(conn, cfg, scorable, embedder, reranker)
        for embedder in embedders
        for reranker in rerankers
    ]
    by_lang: dict[str, int] = {}
    for item in scorable:
        by_lang[item.query.lang] = by_lang.get(item.query.lang, 0) + 1
    return {
        "grepogram": __version__,
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "k": K,
        "rerank_top": cfg.search.rerank_top,
        "parity_min": index.QUERY_PARITY_MIN,
        "queries": {
            "total": len(queries),
            "scored": len(scorable),
            "skipped": len(queries) - len(scorable),
            "unknown_links": unknown,
            "by_lang": by_lang,
        },
        "variants": variants,
    }


def _variant(
    conn: sqlite3.Connection,
    cfg: Config,
    scorable: Sequence[_Scorable],
    embedder: _Side[Embedder],
    reranker: _Side[Reranker],
) -> dict[str, Any]:
    name = f"embed={embedder.name} rerank={reranker.name}"
    out: dict[str, Any] = {
        "name": name,
        "embedder": embedder.settings,
        "reranker": reranker.settings,
        "parity": embedder.parity,
        "status": "ok",
        "reason": None,
        "affected": 0,
        "metrics": None,
    }
    broken = [side for side in (embedder, reranker) if side.status != "ok"]
    if broken or embedder.model is None or reranker.model is None:
        refused = any(side.status == "refused" for side in broken)
        out["status"] = "refused" if refused else "failed"
        out["reason"] = "; ".join(side.reason or "" for side in broken)
        out["affected"] = len(scorable)
        _say(f"{name}: {out['status']}: {out['reason']}")
        return out
    _say(f"{name}: running {len(scorable)} queries")

    def run(text: str) -> SearchResult:
        return search.search(conn, cfg, text, k=K, embedder=embedder.model, reranker=reranker.model)

    run(scorable[0].query.text)  # untimed: the first call pays for loading and caches
    measures: list[_Measure] = []
    reasons: dict[str, None] = {}
    affected = 0
    for item in scorable:
        started = time.perf_counter()
        result = run(item.query.text)
        ms = (time.perf_counter() - started) * 1000
        fallbacks = [
            warning
            for warning in result.warnings
            if warning.startswith((search.DENSE_WARNING, search.RERANK_WARNING))
        ]
        if fallbacks:
            affected += 1
            reasons.update(dict.fromkeys(_shareable(warning) for warning in fallbacks))
            continue
        found = gains(result.hits, item.relevant)
        measures.append(_Measure(item.query.lang, ndcg(found, len(item.relevant)), mrr(found), ms))
    if affected:
        out["status"] = "failed" if affected == len(scorable) else "degraded"
        out["reason"] = "; ".join(reasons)
        out["affected"] = affected
        _say(f"{name}: {out['status']} on {affected} of {len(scorable)} queries: {out['reason']}")
    else:
        out["metrics"] = _summary(measures)
    return out


# --- compare ---------------------------------------------------------------------------------

_COLUMNS = ("report", "variant", "lang", "status", "queries", "ndcg@10", "mrr@10")
_LATENCY = ("p50_ms", "p95_ms")


def compare(paths: Sequence[Path]) -> str:
    """The variants of every report, one row per language, then the settings and the reasons."""
    rows = [[*_COLUMNS, *_LATENCY, "parity"]]
    notes: list[str] = []
    for path in paths:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            for variant in report["variants"]:
                rows += _rows(path.name, variant)
                notes.append(_note(path.name, variant))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise EvalError(f"{path}: not a search eval report ({type(exc).__name__})") from None
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    table = [
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    ]
    return "\n".join([*table, "", *notes]) + "\n"


def _rows(report: str, variant: dict[str, Any]) -> list[list[str]]:
    parity = "-" if variant["parity"] is None else f"{variant['parity']:.4f}"
    head = [report, variant["name"]]
    status = variant["status"]
    if variant["metrics"] is None:
        return [[*head, "all", status, str(variant["affected"]), "-", "-", "-", "-", parity]]
    return [
        [
            *head,
            lang,
            status,
            str(values["queries"]),
            f"{values['ndcg@10']:.4f}",
            f"{values['mrr@10']:.4f}",
            *(f"{values[key]:.1f}" for key in _LATENCY),
            parity,
        ]
        for lang, values in variant["metrics"].items()
    ]


def _note(report: str, variant: dict[str, Any]) -> str:
    sides = []
    for side in ("embedder", "reranker"):
        settings = variant[side]
        parts = (settings.get(key) for key in ("model", "onnx_file", "endpoint_host"))
        sides.append(f"{side} {' '.join(part for part in parts if part)}")
    reason = f"; {variant['reason']}" if variant["reason"] else ""
    return f"{report} {variant['name']}: {', '.join(sides)}{reason}"


# --- entry point -----------------------------------------------------------------------------


def _say(text: str) -> None:
    """A note for the person running the eval, on stderr and never into the log."""
    sys.stderr.write(f"{text}\n")


def _open_index(paths: Paths) -> db.Connection:
    """The index as it is: never created and never migrated here."""
    if not paths.db_file.is_file():
        raise EvalError(f"no index at {paths.db_file}; run `grepogram sync`")
    conn = db.connect(paths)
    try:
        version = db.schema_version(conn)
        if version != db.SCHEMA_VERSION:
            raise EvalError(
                f"the index has schema {version}, this build reads {db.SCHEMA_VERSION}; run "
                "`grepogram sync` first"
            )
    except BaseException:
        conn.close()
        raise
    return conn


def _run(queries_file: Path, out: Path) -> None:
    paths = Paths.from_env()
    cfg = config.load(paths)
    queries = read_queries(queries_file)
    conn = _open_index(paths)
    try:
        report = evaluate(conn, cfg, queries)
    finally:
        conn.close()
    config.write_private(out, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    _say(f"wrote {out}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m grepogram.search_eval")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="measure every variant of the current config")
    run.add_argument("--queries", type=Path, required=True, help="private JSONL of queries")
    run.add_argument("--out", type=Path, required=True, help="where to write the report")
    side_by_side = commands.add_parser("compare", help="print reports side by side")
    side_by_side.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            _run(args.queries, args.out)
        else:
            sys.stdout.write(compare(args.reports))
    except (EvalError, config.ConfigError, db.SchemaError, db.ExtensionsUnsupported) as exc:
        _say(str(exc))
        return 1
    except OSError as exc:
        _say(f"{exc.filename}: {exc.strerror}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
