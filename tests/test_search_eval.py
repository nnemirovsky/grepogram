import dataclasses
import json
import logging
import math
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from grepogram import config, db, embed, index, remote, search_eval
from grepogram import rerank as reranking
from grepogram.embed import FakeEmbedder
from grepogram.models import ChatRow, Config, MessageRow, ModelsCfg
from grepogram.paths import Paths
from grepogram.remote import RemoteError
from grepogram.rerank import FakeReranker
from grepogram.search_eval import Query, evaluate, gains, mrr, ndcg, percentile
from tests.conftest import file_mode
from tests.fixtures import chat_ru

ARG = chat_ru.ARG_ID
GEO = chat_ru.GEO_ID

QUERIES = [
    Query(1, "Brubank открыл счёт по паспорту", "ru", ("https://t.me/arg_chat/3",)),
    Query(2, "SIM card Claro Movistar", "en", ("t.me/arg_chat/13", "https://t.me/arg_chat/14")),
]
REMOTE_RERANK = ModelsCfg(
    rerank_provider="cohere",
    rerank="rerank-v3.5",
    rerank_endpoint="https://api.cohere.example.com/v2",
    rerank_api_key_env="EVAL_RERANK_KEY",
)
REMOTE_EMBED = ModelsCfg(
    embed_provider="openai",
    embed_endpoint="https://res.openai.example.com/openai/v1",
    embed_api_key_env="EVAL_EMBED_KEY",
    embed_dim=256,
)
SPLIT = dataclasses.replace(REMOTE_EMBED, query_provider="local")


def with_models(models: ModelsCfg) -> Config:
    return dataclasses.replace(chat_ru.CFG, models=models)


def confirm(models: ModelsCfg, kind: remote.RemoteKind) -> ModelsCfg:
    value = remote.consent_value(with_models(models), kind)
    if kind == "embed":
        return dataclasses.replace(models, embed_consent=value)
    return dataclasses.replace(models, rerank_consent=value)


def fill(conn: sqlite3.Connection) -> None:
    chat_ru.load(conn)
    embedder = FakeEmbedder()
    index.ensure_embedding_space(conn, embedder)
    index.embed_dirty_units(conn, embedder)


@pytest.fixture
def corpus(conn: sqlite3.Connection) -> sqlite3.Connection:
    fill(conn)
    return conn


@pytest.fixture
def home(tmp_home: Path) -> Iterator[Paths]:
    paths = Paths.from_env()
    connection = db.connect(paths)
    db.migrate(connection)
    fill(connection)
    connection.close()
    yield paths


def by_name(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {variant["name"]: variant for variant in report["variants"]}


# --- metrics ----------------------------------------------------------------------------------


def test_ndcg_and_mrr_of_rankings_worked_by_hand() -> None:
    # one relevant message at rank 3: (1 / log2 4) / 1
    assert ndcg([0, 0, 1], 1) == pytest.approx(0.5)
    assert mrr([0, 0, 1]) == pytest.approx(1 / 3)
    # two relevant at ranks 1 and 3: (1 + 1/2) / (1 + 1/log2 3)
    assert ndcg([1, 0, 1], 2) == pytest.approx(1.5 / (1 + 1 / math.log2(3)))
    assert mrr([1, 0, 1]) == 1.0
    # one hit holding all three relevant messages is the ideal ranking
    assert ndcg([3, 0, 0], 3) == pytest.approx(1.0)
    # a hit with two takes positions 2 and 3
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg([0, 2], 2) == pytest.approx(expected)
    assert ndcg([0, 0], 2) == 0.0
    assert mrr([]) == 0.0
    # nothing past the tenth position counts, and the ideal is capped there
    assert ndcg([0] * 10 + [1], 1) == 0.0
    assert mrr([0] * 10 + [1]) == 0.0
    assert ndcg([1] * 10, 12) == pytest.approx(1.0)


def test_percentile_is_nearest_rank() -> None:
    values = [50.0, 10.0, 40.0, 20.0, 30.0]
    assert percentile(values, 50) == 30.0
    assert percentile(values, 95) == 50.0
    assert percentile([7.0], 50) == 7.0


def test_each_relevant_message_is_found_once(corpus: sqlite3.Connection) -> None:
    def hit(chat_id: int, *msg_ids: int) -> Any:
        chat = db.get_chat(corpus, chat_id)
        return type("H", (), {"chat": chat, "msg_ids": list(msg_ids)})()

    hits = [hit(GEO, 3), hit(ARG, 2, 3, 4), hit(ARG, 3, 4, 5)]
    assert gains(hits, {(ARG, 3), (ARG, 4), (ARG, 5)}) == [0, 2, 1]


# --- links ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("link", "expected"),
    [
        ("https://t.me/arg_chat/3", {(ARG, 3)}),
        ("t.me/c/1000000200/1", {(GEO, 1)}),
        ("https://t.me/arg_chat/999999", set()),
        ("https://t.me/nowhere_chat/3", set()),
        ("https://t.me/arg_chat", set()),
        ("https://example.com/3", set()),
    ],
)
def test_resolve_link(
    corpus: sqlite3.Connection, link: str, expected: set[tuple[int, int]]
) -> None:
    assert search_eval.resolve_link(corpus, link) == expected


def test_resolve_link_of_a_private_chat_and_a_group(corpus: sqlite3.Connection) -> None:
    for chat in (ChatRow(id=42, type="user"), ChatRow(id=-77, type="group")):
        db.upsert_chat(corpus, chat)
        db.upsert_messages(corpus, [MessageRow(chat_id=chat.id, msg_id=5, date=1, text="hi")])
    assert search_eval.resolve_link(corpus, "tg://openmessage?user_id=42&message_id=5") == {(42, 5)}
    assert search_eval.resolve_link(corpus, "tg://openmessage?chat_id=77&message_id=5") == {
        (-77, 5)
    }
    assert search_eval.resolve_link(corpus, "tg://openmessage?user_id=42") == set()


def test_queries_file_errors_name_the_line_alone(tmp_path: Path) -> None:
    path = tmp_path / "q.jsonl"
    path.write_text('\n{"query": "secret words", "lang": "en", "relevant": []}\n')
    with pytest.raises(search_eval.EvalError, match="line 2") as raised:
        search_eval.read_queries(path)
    assert "secret" not in str(raised.value)
    path.write_text("secret words\n")
    with pytest.raises(search_eval.EvalError, match="line 1"):
        search_eval.read_queries(path)


# --- variants ---------------------------------------------------------------------------------


def test_the_local_config_is_one_variant_split_by_language(corpus: sqlite3.Connection) -> None:
    report = evaluate(corpus, chat_ru.CFG, QUERIES)
    [variant] = report["variants"]
    assert variant["name"] == "embed=bulk:local rerank=local"
    assert variant["status"] == "ok"
    assert set(variant["metrics"]) == {"all", "ru", "en"}
    assert variant["metrics"]["all"]["queries"] == 2
    assert variant["metrics"]["ru"]["mrr@10"] == 1.0
    assert 0 < variant["metrics"]["all"]["ndcg@10"] <= 1
    assert report["queries"]["by_lang"] == {"ru": 1, "en": 1}


def test_an_unknown_link_is_reported_and_not_fatal(
    corpus: sqlite3.Connection, capsys: pytest.CaptureFixture[str]
) -> None:
    queries = [
        dataclasses.replace(QUERIES[0], relevant=(*QUERIES[0].relevant, "t.me/arg_chat/999")),
        Query(7, "nothing", "en", ("t.me/gone_chat/1",)),
    ]
    report = evaluate(corpus, chat_ru.CFG, queries)
    assert report["queries"] == {
        "total": 2,
        "scored": 1,
        "skipped": 1,
        "unknown_links": 2,
        "by_lang": {"ru": 1},
    }
    assert "line 7" in capsys.readouterr().err
    with pytest.raises(search_eval.EvalError):
        evaluate(corpus, chat_ru.CFG, queries[1:])


def test_local_and_configured_reranker(
    corpus: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[ModelsCfg] = []

    def load(cfg: Config) -> FakeReranker:
        loaded.append(cfg.models)
        return FakeReranker()

    monkeypatch.setattr(reranking, "load_reranker", load)
    report = evaluate(corpus, with_models(confirm(REMOTE_RERANK, "rerank")), QUERIES)
    variants = by_name(report)
    assert set(variants) == {
        "embed=bulk:local rerank=local",
        "embed=bulk:local rerank=cohere",
    }
    assert all(variant["status"] == "ok" for variant in variants.values())
    assert [m.rerank_provider for m in loaded] == ["local", "cohere"]
    assert loaded[0].rerank == ModelsCfg().rerank
    configured = variants["embed=bulk:local rerank=cohere"]["reranker"]
    assert configured["endpoint_host"] == "api.cohere.example.com"
    assert "EVAL_RERANK_KEY" not in json.dumps(report)


def test_an_unconfirmed_reranker_is_refused_before_it_loads(
    corpus: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    loaded: list[str] = []

    def load(cfg: Config) -> FakeReranker:
        loaded.append(cfg.models.rerank_provider)
        return FakeReranker()

    monkeypatch.setattr(reranking, "load_reranker", load)
    variants = by_name(evaluate(corpus, with_models(REMOTE_RERANK), QUERIES))
    refused = variants["embed=bulk:local rerank=cohere"]
    assert (refused["status"], refused["metrics"], refused["affected"]) == ("refused", None, 2)
    assert "models remote --rerank" in refused["reason"]
    assert variants["embed=bulk:local rerank=local"]["status"] == "ok"
    assert loaded == ["local"]
    assert "models remote --rerank" in capsys.readouterr().err


def test_bulk_and_query_embedders(corpus: sqlite3.Connection) -> None:
    models = confirm(dataclasses.replace(REMOTE_EMBED, query_provider="same"), "embed")
    models = dataclasses.replace(models, query_provider="local", local_backend="onnx")
    report = evaluate(corpus, with_models(models), QUERIES)
    variants = by_name(report)
    bulk = variants["embed=bulk:openai rerank=local"]
    query = variants["embed=query:onnx rerank=local"]
    assert (bulk["status"], bulk["parity"]) == ("ok", None)
    assert query["status"] == "ok"
    assert query["parity"] == pytest.approx(1.0, abs=1e-6)
    assert query["embedder"]["onnx_file"] == "model.onnx"
    assert bulk["embedder"]["endpoint_host"] == "res.openai.example.com"


def test_bulk_is_refused_unless_the_confirmation_covers_queries(
    corpus: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(cfg: Config) -> FakeEmbedder:
        raise AssertionError("the unconfirmed bulk embedder was loaded")

    monkeypatch.setattr(embed, "load_embedder", never)
    variants = by_name(evaluate(corpus, with_models(confirm(SPLIT, "embed")), QUERIES))
    bulk = variants["embed=bulk:openai rerank=local"]
    assert (bulk["status"], bulk["metrics"]) == ("refused", None)
    assert "models remote --embed" in bulk["reason"]
    assert variants["embed=query:torch rerank=local"]["status"] == "ok"


class Skewed(FakeEmbedder):
    """A local copy that lands elsewhere."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, *([0.0] * (self.dim - 1))] for _ in texts]


def test_a_failed_parity_check_reports_the_value_and_no_metrics(
    corpus: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        embed,
        "load_query_embedder",
        lambda cfg: embed.QueryEmbedder(Skewed(), embed.parity_settings(cfg), 512),
    )
    variants = by_name(evaluate(corpus, with_models(SPLIT), QUERIES))
    query = variants["embed=query:torch rerank=local"]
    assert (query["status"], query["affected"], query["metrics"]) == ("failed", 2, None)
    assert query["parity"] is not None
    assert query["parity"] < index.QUERY_PARITY_MIN
    assert "does not match" in query["reason"]


class Flaky(FakeReranker):
    """Refuses the query about SIM cards."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        if "SIM" in query:
            raise RemoteError("rerank.example.com", 503)
        return super().score(query, texts)


def test_a_degraded_variant_is_counted_and_not_scored(
    corpus: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reranking, "load_reranker", lambda cfg: Flaky())
    [variant] = evaluate(corpus, chat_ru.CFG, QUERIES)["variants"]
    assert (variant["status"], variant["affected"], variant["metrics"]) == ("degraded", 1, None)
    assert "rerank.example.com" in variant["reason"]


def test_an_index_without_vectors_fails_every_variant(conn: sqlite3.Connection) -> None:
    chat_ru.load(conn)
    [variant] = evaluate(conn, chat_ru.CFG, QUERIES)["variants"]
    assert (variant["status"], variant["affected"]) == ("failed", 2)
    assert "no units are embedded" in variant["reason"]


# --- run and compare --------------------------------------------------------------------------


def write_queries(path: Path) -> Path:
    lines = [
        json.dumps({"query": q.text, "lang": q.lang, "relevant": list(q.relevant)}) for q in QUERIES
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_run_writes_a_shareable_report_and_compare_prints_it(
    home: Paths,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    queries = write_queries(tmp_path / "queries.jsonl")
    reports = [tmp_path / "one.json", tmp_path / "two.json"]
    with caplog.at_level(logging.INFO):
        for report in reports:
            args = ["run", "--queries", str(queries), "--out", str(report)]
            assert search_eval.main(args) == 0
    out = capsys.readouterr()
    assert out.out == ""
    text = reports[0].read_text(encoding="utf-8")
    assert file_mode(reports[0]) == 0o600
    assert not home.config_file.exists()
    for private in ("Brubank", "Claro", "arg_chat"):
        assert private not in text
        assert private not in caplog.text
    assert config.load(home) == Config()

    assert search_eval.main(["compare", *map(str, reports)]) == 0
    table = capsys.readouterr().out.splitlines()
    assert table[0].split()[:4] == ["report", "variant", "lang", "status"]
    assert sum(line.startswith("one.json ") for line in table) >= 3
    assert any(line.startswith("two.json embed=bulk:local rerank=local:") for line in table)


def test_compare_shows_a_variant_without_metrics(
    corpus: sqlite3.Connection, tmp_path: Path
) -> None:
    path = tmp_path / "r.json"
    path.write_text(json.dumps(evaluate(corpus, with_models(REMOTE_RERANK), QUERIES)))
    table = search_eval.compare([path])
    assert "refused" in table
    assert "models remote --rerank" in table


def test_errors_exit_one(
    tmp_home: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    queries = write_queries(tmp_path / "queries.jsonl")
    out = tmp_path / "r.json"
    assert search_eval.main(["run", "--queries", str(queries), "--out", str(out)]) == 1
    assert "no index" in capsys.readouterr().err
    assert not Paths.from_env().db_file.exists()
    out.write_text("[]")
    assert search_eval.main(["compare", str(out)]) == 1
    assert "not a search eval report" in capsys.readouterr().err
