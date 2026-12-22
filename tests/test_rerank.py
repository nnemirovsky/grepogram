import json
import logging
import sys
import threading
import types
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from grepogram import config, embed, remote
from grepogram.embed import DEFAULT_MAX_SEQ_LENGTH, ModelUnavailable
from grepogram.models import Config, ModelsCfg
from grepogram.paths import Paths
from grepogram.remote import RemoteError
from grepogram.rerank import (
    BATCH_SIZE,
    JEV_CHARS_PER_TOKEN,
    JEV_MARGIN_TOKENS,
    JEV_WINDOW_TOKENS,
    TEI_BATCH,
    BgeReranker,
    FakeReranker,
    HttpFlavor,
    HttpReranker,
    JevReranker,
    Reranker,
    as_scores,
    fit_to_budget,
    load_reranker,
)

QUERY_RU = "Как открыть счёт в банке без DNI?"
RU_BANK = "Открыл счёт в банке Galicia без DNI, только с паспортом"
RU_BANK_INFLECTED = "открываю счета в банках без dni по паспорту"
RU_SIM = "Симку Claro купил без DNI в киоске, паспорт не спросили"
WEATHER = "Завтра обещают дождь, возьми зонт"


# --- FakeReranker ----------------------------------------------------------------------------


def test_fake_satisfies_protocol() -> None:
    fake = FakeReranker()
    assert isinstance(fake, Reranker)
    assert fake.name == "fake"


def test_fake_orders_relevant_text_above_distractors() -> None:
    scores = FakeReranker().score(QUERY_RU, [WEATHER, RU_BANK, RU_SIM])
    assert len(scores) == 3
    assert scores[1] > scores[2] > scores[0]
    assert scores[0] == 0.0


def test_fake_scores_are_the_share_of_query_features_found() -> None:
    fake = FakeReranker()
    assert fake.features(QUERY_RU) == ["как", "откр", "account", "bank", "без", "dni"]
    assert fake.score(QUERY_RU, [QUERY_RU]) == [1.0]
    assert fake.score("DNI паспорт", [RU_BANK, "паспорт", WEATHER]) == [1.0, 0.5, 0.0]


def test_fake_scores_stay_within_the_unit_interval() -> None:
    for score in FakeReranker().score(QUERY_RU, [RU_BANK, RU_BANK * 3, WEATHER, ""]):
        assert 0.0 <= score <= 1.0


def test_fake_counts_inflections_through_stems() -> None:
    scores = FakeReranker().score(QUERY_RU, [RU_BANK_INFLECTED, WEATHER])
    assert scores[0] > 0.5
    assert scores[1] == 0.0


def test_fake_lexicon_bridges_the_paraphrase_pair() -> None:
    fake = FakeReranker()
    assert fake.score("ВНЖ", ["нужен residence permit", WEATHER]) == [1.0, 0.0]
    assert fake.score("residence permit", ["получил ВНЖ"]) == [1.0]


def test_fake_custom_lexicon_replaces_the_default() -> None:
    fake = FakeReranker(lexicon={"Кот": "cat"})
    assert fake.score("кот", ["cats"]) == [1.0]
    assert fake.score("ВНЖ", ["residence permit"]) == [0.0]


@pytest.mark.parametrize("query", ["", "   ", "🙂🙂 !!!", "2024 03 15", "a в i"])
def test_fake_query_without_features_scores_zero(query: str) -> None:
    assert FakeReranker().score(query, [RU_BANK, WEATHER]) == [0.0, 0.0]


def test_fake_ignores_stamps_and_repeats() -> None:
    fake = FakeReranker()
    line = "[2024-03-15 10:30] Alice: " + RU_BANK
    assert fake.score(QUERY_RU, [line]) == fake.score(QUERY_RU, [RU_BANK])
    assert fake.score("2024-03-15 10:30", [line]) == [0.0]
    assert fake.score(QUERY_RU, [RU_BANK + " " + RU_BANK]) == fake.score(QUERY_RU, [RU_BANK])


def test_fake_empty_texts() -> None:
    assert FakeReranker().score(QUERY_RU, []) == []


def test_fake_is_deterministic_across_instances() -> None:
    texts = [RU_BANK, RU_SIM, WEATHER, ""]
    assert FakeReranker().score(QUERY_RU, texts) == FakeReranker().score(QUERY_RU, texts)


def test_fake_is_usable_from_a_worker_thread() -> None:
    fake = FakeReranker()
    results: list[list[float]] = []
    worker = threading.Thread(target=lambda: results.append(fake.score(QUERY_RU, [RU_BANK])))
    worker.start()
    worker.join()
    assert results == [fake.score(QUERY_RU, [RU_BANK])]


# --- helpers ---------------------------------------------------------------------------------


class _ArrayLike:
    def __init__(self, values: Any) -> None:
        self.values = values

    def tolist(self) -> Any:
        return self.values


def test_as_scores_accepts_arrays_scalars_and_lists() -> None:
    assert as_scores(_ArrayLike([1, 0.5])) == [1.0, 0.5]
    assert as_scores(_ArrayLike(0.25)) == [0.25]
    assert as_scores([0.5, 1]) == [0.5, 1.0]
    assert as_scores([]) == []
    assert all(isinstance(value, float) for value in as_scores(_ArrayLike([1, 2])))


# --- BgeReranker through stub modules ----------------------------------------------------------


class StubCrossEncoder:
    """Stands in for ``sentence_transformers.CrossEncoder``; scores a pair by its text length."""

    instances: list["StubCrossEncoder"] = []

    def __init__(self, model_name_or_path: str, device: str | None = None, **kwargs: Any) -> None:
        self.model_id = model_name_or_path
        self.device = device
        self.kwargs = kwargs
        self.halved = False
        self.calls: list[tuple[list[tuple[str, str]], dict[str, Any]]] = []
        StubCrossEncoder.instances.append(self)

    def half(self) -> "StubCrossEncoder":
        self.halved = True
        return self

    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> _ArrayLike:
        self.calls.append((pairs, kwargs))
        return _ArrayLike([len(text) for _, text in pairs])


class OfflineCrossEncoder(StubCrossEncoder):
    def __init__(self, model_name_or_path: str, device: str | None = None, **kwargs: Any) -> None:
        raise OSError("offline: cannot reach huggingface.co")


class LocalEntryNotFoundError(FileNotFoundError):
    """huggingface_hub's "not in the cache" error under its own name — see the twin in
    ``tests/test_embed.py``; the name is all :func:`grepogram.embed.not_cached` matches on."""


class UncachedCrossEncoder(StubCrossEncoder):
    """A cross-encoder the cache does not hold: the ``local_files_only`` load fails the way
    transformers reports it and the download that follows succeeds. ``attempts`` records the
    ``local_files_only`` of every construction, failed ones included."""

    attempts: list[bool] = []

    def __init__(self, model_name_or_path: str, device: str | None = None, **kwargs: Any) -> None:
        local = bool(kwargs.get("local_files_only"))
        UncachedCrossEncoder.attempts.append(local)
        if local:
            try:
                raise LocalEntryNotFoundError("cannot find the requested files in the disk cache")
            except LocalEntryNotFoundError as exc:
                raise OSError("We couldn't connect to 'https://huggingface.co'") from exc
        super().__init__(model_name_or_path, device, **kwargs)


class ShortCrossEncoder(StubCrossEncoder):
    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> _ArrayLike:
        return _ArrayLike([1.0])


Install = Callable[..., None]


@pytest.fixture
def stubs(monkeypatch: pytest.MonkeyPatch) -> Install:
    """Inject stub ``torch`` / ``sentence_transformers`` modules; the real ones are never used."""

    def install(
        *,
        mps: bool = True,
        model: type[StubCrossEncoder] | None = StubCrossEncoder,
        torch_missing: bool = False,
    ) -> None:
        torch_mod: Any = types.ModuleType("torch")
        torch_mod.backends = types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: mps)
        )
        monkeypatch.setitem(sys.modules, "torch", None if torch_missing else torch_mod)
        st_mod: Any = types.ModuleType("sentence_transformers")
        st_mod.CrossEncoder = model
        monkeypatch.setitem(sys.modules, "sentence_transformers", None if model is None else st_mod)
        monkeypatch.setattr(embed, "_cpu_warned", False)
        monkeypatch.delenv("GREPOGRAM_FAKE_MODELS", raising=False)
        # CI runs the whole suite with HF_HUB_OFFLINE=1; these tests decide it themselves
        monkeypatch.delenv(embed.HF_OFFLINE_ENV, raising=False)
        StubCrossEncoder.instances.clear()
        UncachedCrossEncoder.attempts.clear()

    return install


def test_bge_loads_on_mps_in_fp16_with_max_length(stubs: Install) -> None:
    stubs(mps=True)
    reranker = BgeReranker("BAAI/bge-reranker-v2-m3", "auto")
    (model,) = StubCrossEncoder.instances
    assert isinstance(reranker, Reranker)
    assert reranker.name == "BAAI/bge-reranker-v2-m3"
    assert reranker.device == "mps"
    assert model.model_id == "BAAI/bge-reranker-v2-m3"
    assert model.device == "mps"
    assert model.kwargs == {"max_length": DEFAULT_MAX_SEQ_LENGTH, "local_files_only": True}
    assert DEFAULT_MAX_SEQ_LENGTH == 512
    assert model.halved is True


def test_bge_on_cpu_keeps_fp32(stubs: Install) -> None:
    stubs(mps=False)
    reranker = BgeReranker("BAAI/bge-reranker-v2-m3", "cpu")
    (model,) = StubCrossEncoder.instances
    assert reranker.device == "cpu"
    assert model.device == "cpu"
    assert model.halved is False


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda:1"])
def test_bge_passes_explicit_devices_through_without_torch(stubs: Install, device: str) -> None:
    stubs(torch_missing=True)
    assert BgeReranker("BAAI/bge-reranker-v2-m3", device).device == device


def test_bge_auto_device_falls_back_to_cpu_with_one_warning(
    stubs: Install, caplog: pytest.LogCaptureFixture
) -> None:
    stubs(mps=False)
    with caplog.at_level(logging.WARNING, logger="grepogram.embed"):
        assert BgeReranker("BAAI/bge-reranker-v2-m3").device == "cpu"
        assert BgeReranker("BAAI/bge-reranker-v2-m3").device == "cpu"
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "MPS" in warnings[0].getMessage()


def test_bge_auto_device_without_torch(stubs: Install) -> None:
    stubs(torch_missing=True)
    with pytest.raises(ModelUnavailable, match="torch"):
        BgeReranker("BAAI/bge-reranker-v2-m3")


def test_bge_scores_pairs_in_batches_without_progress_bar(stubs: Install) -> None:
    stubs()
    reranker = BgeReranker("BAAI/bge-reranker-v2-m3")
    scores = reranker.score("q", ["a", "bbb"])
    assert scores == [1.0, 3.0]
    assert all(isinstance(value, float) for value in scores)
    (model,) = StubCrossEncoder.instances
    assert model.calls == [
        (
            [("q", "a"), ("q", "bbb")],
            {"batch_size": BATCH_SIZE, "show_progress_bar": False, "convert_to_numpy": True},
        )
    ]
    assert BATCH_SIZE == 32


def test_bge_single_text_is_still_a_list(stubs: Install) -> None:
    stubs()
    assert BgeReranker("BAAI/bge-reranker-v2-m3").score("q", ["hello"]) == [5.0]


def test_bge_empty_texts_skip_the_model(stubs: Install) -> None:
    stubs()
    reranker = BgeReranker("BAAI/bge-reranker-v2-m3")
    assert reranker.score("q", []) == []
    assert StubCrossEncoder.instances[0].calls == []


def test_bge_score_from_a_worker_thread(stubs: Install) -> None:
    stubs()
    reranker = BgeReranker("BAAI/bge-reranker-v2-m3")
    results: list[list[float]] = []
    worker = threading.Thread(target=lambda: results.append(reranker.score("q", ["xy"])))
    worker.start()
    worker.join()
    assert results == [[2.0]]


def test_bge_without_sentence_transformers(stubs: Install) -> None:
    stubs(model=None)
    with pytest.raises(ModelUnavailable, match="sentence-transformers is not installed"):
        BgeReranker("BAAI/bge-reranker-v2-m3")


def test_bge_download_failure_becomes_model_unavailable(stubs: Install) -> None:
    stubs(model=OfflineCrossEncoder)
    with pytest.raises(ModelUnavailable, match="'BAAI/bge-reranker-v2-m3'.*offline") as info:
        BgeReranker("BAAI/bge-reranker-v2-m3")
    assert isinstance(info.value.__cause__, OSError)


def test_bge_rejects_a_short_answer(stubs: Install) -> None:
    stubs(model=ShortCrossEncoder)
    reranker = BgeReranker("BAAI/bge-reranker-v2-m3")
    with pytest.raises(RuntimeError, match="1 scores for 2 texts"):
        reranker.score("q", ["a", "b"])


# --- loading from the cache ------------------------------------------------------------------


def test_bge_asks_for_the_cached_files_only(
    stubs: Install, caplog: pytest.LogCaptureFixture
) -> None:
    """The cross-encoder is loaded from the cache without a hub round trip, like the embedder;
    a search that reranks would otherwise pay it twice."""
    stubs()
    with caplog.at_level(logging.INFO, logger="grepogram.embed"):
        BgeReranker("BAAI/bge-reranker-v2-m3", "cpu")
    (model,) = StubCrossEncoder.instances
    assert model.kwargs["local_files_only"] is True
    assert UncachedCrossEncoder.attempts == []
    assert [r for r in caplog.records if "downloading" in r.getMessage()] == []


def test_bge_downloads_once_when_the_cache_holds_nothing(
    stubs: Install, caplog: pytest.LogCaptureFixture
) -> None:
    stubs(model=UncachedCrossEncoder)
    with caplog.at_level(logging.INFO, logger="grepogram.embed"):
        BgeReranker("BAAI/bge-reranker-v2-m3", "cpu")
    assert UncachedCrossEncoder.attempts == [True, False]
    (model,) = StubCrossEncoder.instances
    assert model.kwargs["local_files_only"] is False
    downloads = [r for r in caplog.records if "downloading" in r.getMessage()]
    assert len(downloads) == 1
    assert "reranker model 'BAAI/bge-reranker-v2-m3'" in downloads[0].getMessage()


def test_bge_never_retries_with_the_network_under_hf_hub_offline(
    stubs: Install, monkeypatch: pytest.MonkeyPatch
) -> None:
    stubs(model=UncachedCrossEncoder)
    monkeypatch.setenv(embed.HF_OFFLINE_ENV, "1")
    with pytest.raises(ModelUnavailable, match="cannot load reranker model"):
        BgeReranker("BAAI/bge-reranker-v2-m3", "cpu")
    assert UncachedCrossEncoder.attempts == [True]
    assert StubCrossEncoder.instances == []


# --- load_reranker ---------------------------------------------------------------------------


def test_load_reranker_returns_the_fake_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GREPOGRAM_FAKE_MODELS", "1")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    assert isinstance(load_reranker(Config()), FakeReranker)


def test_load_reranker_uses_the_configured_model_and_device(stubs: Install) -> None:
    stubs(mps=True)
    cfg = Config(models=ModelsCfg(rerank="BAAI/bge-reranker-base", device="cpu"))
    reranker = load_reranker(cfg)
    assert isinstance(reranker, BgeReranker)
    assert reranker.name == "BAAI/bge-reranker-base"
    assert reranker.device == "cpu"
    assert StubCrossEncoder.instances[0].model_id == "BAAI/bge-reranker-base"


def test_max_seq_length_reaches_the_model_from_the_config(stubs: Install) -> None:
    stubs()
    reranker = load_reranker(Config(models=ModelsCfg(max_seq_length=1024)))
    assert isinstance(reranker, BgeReranker)
    assert reranker.max_seq_length == 1024
    assert StubCrossEncoder.instances[0].kwargs["max_length"] == 1024


def test_max_seq_length_defaults_to_the_shipped_cap(stubs: Install) -> None:
    stubs()
    reranker = load_reranker(Config())
    assert isinstance(reranker, BgeReranker)
    assert reranker.max_seq_length == DEFAULT_MAX_SEQ_LENGTH == 512
    assert StubCrossEncoder.instances[0].kwargs["max_length"] == 512


@pytest.mark.parametrize("cap", [0, -1])
def test_bge_rejects_a_non_positive_cap(stubs: Install, cap: int) -> None:
    stubs()
    with pytest.raises(ValueError, match="max_seq_length must be positive"):
        BgeReranker("BAAI/bge-reranker-v2-m3", "cpu", cap)


def test_load_reranker_resolves_auto_device(stubs: Install) -> None:
    stubs(mps=True)
    reranker = load_reranker(Config())
    assert isinstance(reranker, BgeReranker)
    assert reranker.name == "BAAI/bge-reranker-v2-m3"
    assert reranker.device == "mps"


def test_load_reranker_raises_when_the_import_fails(stubs: Install) -> None:
    stubs(model=None)
    with pytest.raises(ModelUnavailable):
        load_reranker(Config())


def test_tmp_home_selects_the_fake(tmp_home: object) -> None:
    assert isinstance(load_reranker(Config()), FakeReranker)


# --- HttpReranker ----------------------------------------------------------------------------

KEY_ENV = "GREPOGRAM_TEST_KEY"
KEY = "test-key-value"
SECRET_TEXT = "встречаемся у банка в пять"
FLAVORS: list[HttpFlavor] = ["cohere", "tei"]


def remote_config(flavor: HttpFlavor, *, confirmed: bool = True) -> Config:
    """A remote reranker, with the consent ``grepogram models remote --rerank`` would write."""
    models = ModelsCfg(
        rerank="rerank-test",
        rerank_provider=flavor,
        rerank_endpoint="https://api.example.com/v2",
        rerank_api_key_env=KEY_ENV,
    )
    if confirmed:
        consent = remote.fingerprint("rerank", flavor, models.rerank_endpoint, models.rerank)
        models = replace(models, rerank_consent=consent)
    return Config(models=models)


@pytest.fixture
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GREPOGRAM_FAKE_MODELS", raising=False)
    monkeypatch.setenv(KEY_ENV, KEY)


class Endpoint:
    """Scores each text by its own number, best first; ``answer`` replaces that."""

    def __init__(self, flavor: HttpFlavor, answer: object = None, raw: bytes | None = None) -> None:
        self.flavor: HttpFlavor = flavor
        self.answer = answer
        self.raw = raw
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.raw is not None:
            return httpx.Response(200, content=self.raw)
        if self.answer is not None:
            return httpx.Response(200, json=self.answer)
        payload = json.loads(request.content)
        cohere = self.flavor == "cohere"
        texts = payload["documents" if cohere else "texts"]
        field = "relevance_score" if cohere else "score"
        rows = [{"index": i, field: int(text) / 100} for i, text in enumerate(texts)]
        rows.sort(key=lambda row: -row[field])
        return httpx.Response(200, json={"results": rows} if cohere else rows)

    def reranker(self) -> HttpReranker:
        return HttpReranker(
            remote_config(self.flavor), self.flavor, transport=httpx.MockTransport(self)
        )


def answered(flavor: HttpFlavor, rows: object) -> object:
    return {"results": rows} if flavor == "cohere" else rows


def row(flavor: HttpFlavor, index: object, score: object = 0.5) -> dict[str, object]:
    return {"index": index, "relevance_score" if flavor == "cohere" else "score": score}


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("flavor", FLAVORS)
def test_http_scores_come_back_in_input_order(flavor: HttpFlavor) -> None:
    endpoint = Endpoint(flavor)
    reranker = endpoint.reranker()
    assert isinstance(reranker, Reranker)
    assert reranker.name == "rerank-test"
    assert reranker.score("q", ["10", "90", "50"]) == [0.1, 0.9, 0.5]
    (request,) = endpoint.requests
    assert str(request.url) == "https://api.example.com/v2/rerank"
    assert request.headers["Authorization"] == f"Bearer {KEY}"


@pytest.mark.usefixtures("key")
def test_cohere_wire_format_is_one_request() -> None:
    endpoint = Endpoint("cohere")
    texts = [str(i) for i in range(40)]
    assert endpoint.reranker().score("q", texts) == [i / 100 for i in range(40)]
    (request,) = endpoint.requests
    assert json.loads(request.content) == {
        "model": "rerank-test",
        "query": "q",
        "documents": texts,
        "top_n": 40,
    }


@pytest.mark.usefixtures("key")
def test_tei_wire_format_is_chunked_to_the_server_limit() -> None:
    endpoint = Endpoint("tei")
    texts = [str(i) for i in range(40)]
    assert endpoint.reranker().score("q", texts) == [i / 100 for i in range(40)]
    assert TEI_BATCH == 32
    assert [json.loads(r.content) for r in endpoint.requests] == [
        {"query": "q", "texts": chunk, "raw_scores": False, "truncate": True}
        for chunk in (texts[:32], texts[32:])
    ]


@pytest.mark.usefixtures("key")
def test_tei_chunks_share_one_query_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [100.0]
    budgets: list[remote.Budget] = []

    def post_json(client: object, path: str, payload: Any, *, budget: remote.Budget) -> object:
        budgets.append(budget)
        clock[0] += 3.0
        return [{"index": i, "score": 0.5} for i in range(len(payload["texts"]))]

    monkeypatch.setattr(remote, "post_json", post_json)
    monkeypatch.setattr("grepogram.rerank.time.monotonic", lambda: clock[0])
    reranker = Endpoint("tei").reranker()
    reranker.score("q", ["1"] * 40)
    assert [(b.tries, b.seconds) for b in budgets] == [(2, 5.0), (2, 2.0)]
    budgets.clear()
    with pytest.raises(RemoteError, match="no time left"):
        reranker.score("q", ["1"] * 70)
    assert len(budgets) == 2


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("flavor", FLAVORS)
def test_http_empty_texts_make_no_request(flavor: HttpFlavor) -> None:
    endpoint = Endpoint(flavor)
    assert endpoint.reranker().score("q", []) == []
    assert endpoint.requests == []


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("flavor", FLAVORS)
@pytest.mark.parametrize(
    ("indexes", "reason"),
    [
        pytest.param([0], "1 scores for 2 texts", id="too-few"),
        pytest.param([0, 1, 2], "3 scores for 2 texts", id="too-many"),
        pytest.param([0, 0], "index", id="duplicate"),
        pytest.param([0, None], "index", id="missing"),
        pytest.param([0, 2], "index", id="out-of-range"),
        pytest.param([0, -1], "index", id="negative"),
        pytest.param([0, True], "index", id="boolean"),
    ],
)
def test_http_refuses_a_wrong_count_or_index(
    flavor: HttpFlavor, indexes: list[object], reason: str
) -> None:
    answer = answered(flavor, [row(flavor, index) for index in indexes])
    with pytest.raises(RemoteError, match=reason) as info:
        Endpoint(flavor, answer=answer).reranker().score("q", ["a", "b"])
    assert info.value.host == "api.example.com"


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("flavor", FLAVORS)
@pytest.mark.parametrize("value", ["NaN", "Infinity", "1" + "0" * 400, "null", "true", '"x"'])
def test_http_refuses_a_score_that_is_not_a_finite_number(flavor: HttpFlavor, value: str) -> None:
    field = "relevance_score" if flavor == "cohere" else "score"
    rows = f'[{{"index": 0, "{field}": {value}}}]'
    raw = (f'{{"results": {rows}}}' if flavor == "cohere" else rows).encode()
    with pytest.raises(RemoteError, match="not a finite number"):
        Endpoint(flavor, raw=raw).reranker().score("q", ["a"])


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("flavor", FLAVORS)
@pytest.mark.parametrize("answer", [{"error": SECRET_TEXT}, SECRET_TEXT, [SECRET_TEXT]])
def test_http_errors_quote_nothing_from_either_side(flavor: HttpFlavor, answer: object) -> None:
    with pytest.raises(RemoteError) as info:
        Endpoint(flavor, answer=answer).reranker().score(SECRET_TEXT, [SECRET_TEXT])
    assert SECRET_TEXT not in str(info.value)


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("flavor", FLAVORS)
def test_load_reranker_builds_the_remote_one(flavor: HttpFlavor) -> None:
    reranker = load_reranker(remote_config(flavor))
    assert isinstance(reranker, HttpReranker)
    assert reranker.name == "rerank-test"


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("flavor", FLAVORS)
def test_load_reranker_refuses_an_unconfirmed_remote(flavor: HttpFlavor) -> None:
    with pytest.raises(ModelUnavailable, match="grepogram models remote --rerank"):
        load_reranker(remote_config(flavor, confirmed=False))


@pytest.mark.usefixtures("key")
def test_load_reranker_without_the_key_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_ENV)
    with pytest.raises(ModelUnavailable, match="models.rerank_api_key_env"):
        load_reranker(remote_config("tei"))


# --- JevReranker -----------------------------------------------------------------------------

FIXTURES = Path(__file__).parent / "fixtures" / "remote"
STYLES = ["jev_typesafe", "jev_cloudflare"]
JEV_URL = "https://api.typesafe.ai/v1/systemone"


def recorded(style: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / f"{style}.json").read_text())
    return data


def jev_config(
    endpoint: str = JEV_URL, model: str = "jev-latest", *, confirmed: bool = True
) -> Config:
    models = ModelsCfg(
        rerank=model,
        rerank_provider="jev",
        rerank_endpoint=endpoint,
        rerank_api_key_env=KEY_ENV,
    )
    if confirmed:
        consent = remote.fingerprint("rerank", "jev", endpoint, model)
        models = replace(models, rerank_consent=consent)
    return Config(models=models)


class Jev:
    """Answers each passage with ``int(passage) / 100``; ``answer`` replaces that."""

    def __init__(self, answer: object = None, raw: bytes | None = None) -> None:
        self.answer = answer
        self.raw = raw
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.raw is not None:
            return httpx.Response(200, content=self.raw)
        if self.answer is not None:
            return httpx.Response(200, json=self.answer)
        passages = json.loads(request.content)["state"]["passages"]
        return httpx.Response(
            200, json={"answers": nouls(*(int(t) / 100 for t in passages.values()))}
        )

    def reranker(self, cfg: Config | None = None) -> JevReranker:
        return JevReranker(cfg or jev_config(), transport=httpx.MockTransport(self))


def nouls(*values: object) -> dict[str, object]:
    return {f"p{index}": {"type": "noul", "noul": value} for index, value in enumerate(values)}


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("style", STYLES)
def test_jev_wire_format_is_the_recorded_one(style: str) -> None:
    data = recorded(style)
    endpoint = Jev(answer=data["response"])
    reranker = endpoint.reranker(jev_config(data["endpoint"], data["model"]))
    sent = data["request"].get("input", data["request"])
    scores = reranker.score(sent["state"]["query"], list(sent["state"]["passages"].values()))
    assert isinstance(reranker, Reranker)
    assert scores == [0.97, 0.02]
    (request,) = endpoint.requests
    assert str(request.url) == data["endpoint"]
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == data["request"]


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("success", [{"success": True}, {}])
def test_jev_accepts_cloudflares_envelope(success: dict[str, object]) -> None:
    data = recorded("jev_cloudflare")
    endpoint = Jev(answer={"result": data["response"], **success})
    reranker = endpoint.reranker(jev_config(data["endpoint"], data["model"]))
    assert reranker.score("q", ["a", "b"]) == [0.97, 0.02]


@pytest.mark.usefixtures("key")
def test_jev_scores_come_back_in_input_order() -> None:
    answers = nouls(0.1, 0.9, 1, 0)
    endpoint = Jev(answer={"answers": dict(reversed(answers.items()))})
    assert endpoint.reranker().score("q", ["a", "b", "c", "d"]) == [0.1, 0.9, 1.0, 0.0]


@pytest.mark.usefixtures("key")
def test_jev_keeps_candidate_text_out_of_the_questions() -> None:
    endpoint = Jev()
    endpoint.reranker().score("q", ["42"])
    payload = json.loads(endpoint.requests[0].content)
    assert payload["state"] == {"query": "q", "passages": {"p0": "42"}}
    assert "42" not in json.dumps(payload["questions"])


@pytest.mark.usefixtures("key")
def test_jev_empty_texts_make_no_request() -> None:
    endpoint = Jev()
    assert endpoint.reranker().score("q", []) == []
    assert endpoint.requests == []


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize(
    "answer",
    [
        {"answers": nouls(0.5)},
        {"answers": nouls(0.5, 0.5, 0.5)},
        {"answers": nouls(0.5, 1.5)},
        {"answers": nouls(0.5, -0.1)},
        {"answers": nouls(0.5, True)},
        {"answers": nouls(0.5, SECRET_TEXT)},
        {"answers": {**nouls(0.5), "p1": SECRET_TEXT}},
        {"answers": {**nouls(0.5), SECRET_TEXT: {"noul": 0.5}}},
        {"detail": SECRET_TEXT},
        [SECRET_TEXT],
    ],
)
def test_jev_refuses_a_wrong_answer_without_quoting_it(answer: object) -> None:
    with pytest.raises(RemoteError) as info:
        Jev(answer=answer).reranker().score(SECRET_TEXT, [SECRET_TEXT, SECRET_TEXT])
    assert SECRET_TEXT not in str(info.value)


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("value", ["NaN", "Infinity", "1e400"])
def test_jev_refuses_a_probability_that_is_not_finite(value: str) -> None:
    raw = f'{{"answers": {{"p0": {{"type": "noul", "noul": {value}}}}}}}'.encode()
    with pytest.raises(RemoteError, match="between 0 and 1"):
        Jev(raw=raw).reranker().score("q", ["a"])


@pytest.mark.usefixtures("key")
def test_jev_refuses_a_failed_cloudflare_envelope() -> None:
    data = recorded("jev_cloudflare")
    endpoint = Jev(answer={"success": False, "result": data["response"]})
    reranker = endpoint.reranker(jev_config(data["endpoint"], data["model"]))
    with pytest.raises(RemoteError, match="no answers"):
        reranker.score("q", ["a", "b"])


@pytest.mark.usefixtures("key")
def test_jev_cuts_long_texts_into_one_call() -> None:
    texts = ["1" + "ж" * 5000] * 40 + ["7", "короткий 8"]
    endpoint = Jev(answer={"answers": nouls(*[0.5] * len(texts))})
    assert len(endpoint.reranker().score("вопрос", texts)) == len(texts)
    (request,) = endpoint.requests
    payload = json.loads(request.content)
    sent = list(payload["state"]["passages"].values())
    assert sent[-2:] == texts[-2:]
    assert len({len(text) for text in sent[:40]}) == 1
    assert 0 < len(sent[0]) < len(texts[0])
    total = sum(map(len, sent)) + len("вопрос") + len(json.dumps(payload["questions"]))
    assert total <= (JEV_WINDOW_TOKENS - JEV_MARGIN_TOKENS) * JEV_CHARS_PER_TOKEN


@pytest.mark.usefixtures("key")
def test_jev_refuses_a_query_that_leaves_no_room() -> None:
    endpoint = Jev()
    with pytest.raises(RemoteError, match="no room"):
        endpoint.reranker().score("q" * 50_000, ["a"])
    assert endpoint.requests == []


@pytest.mark.parametrize(
    ("texts", "budget", "expected"),
    [
        (["abc", "de"], 10, ["abc", "de"]),
        (["abcdefgh", "ij", "klmnop"], 10, ["abcd", "ij", "klmn"]),
        (["abcd", "efgh"], 2, ["a", "e"]),
        (["a", "bcdefghij"], 6, ["a", "bcdef"]),
    ],
)
def test_fit_to_budget_cuts_the_longest_first(
    texts: list[str], budget: int, expected: list[str]
) -> None:
    assert fit_to_budget(texts, budget) == expected


@pytest.mark.usefixtures("key")
def test_load_reranker_builds_jev() -> None:
    reranker = load_reranker(jev_config())
    assert isinstance(reranker, JevReranker)
    assert reranker.name == "jev-latest"


@pytest.mark.usefixtures("key")
def test_load_reranker_refuses_an_unconfirmed_jev() -> None:
    with pytest.raises(ModelUnavailable, match="grepogram models remote --rerank"):
        load_reranker(jev_config(confirmed=False))


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize(
    "endpoint",
    ["https://api.example.com/v1/systemone", "https://gateway.ai.cloudflare.com/v1/a/g"],
)
def test_load_reranker_refuses_an_unknown_jev_host(endpoint: str) -> None:
    with pytest.raises(ModelUnavailable, match=r"api\.typesafe\.ai"):
        load_reranker(jev_config(endpoint))


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("flavor", ["cohere", "tei"])
def test_http_rerankers_cut_each_text_to_four_characters_a_token(flavor: HttpFlavor) -> None:
    sent: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        sent.extend(payload.get("documents") or payload["texts"])
        rows = [{"index": 0, "relevance_score": 1.0, "score": 1.0}]
        return httpx.Response(200, json={"results": rows} if flavor == "cohere" else rows)

    cfg = remote_config(flavor)
    cfg = replace(cfg, models=replace(cfg.models, max_seq_length=10))
    HttpReranker(cfg, flavor, transport=httpx.MockTransport(handle)).score("q", ["x" * 500])
    assert sent == ["x" * 40]


def _saved_remote(provider: str, tmp_path: Path) -> tuple[Paths, Config]:
    cfg = jev_config() if provider == "jev" else remote_config(provider)  # type: ignore[arg-type]
    paths = Paths.under(tmp_path / "home")
    config.save(cfg, paths)
    return paths, config.load(paths)


def _withdraw(paths: Paths) -> None:
    config.update(paths, lambda c: replace(c, models=replace(c.models, rerank_consent="")))


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("provider", ["cohere", "tei", "jev"])
def test_a_loaded_reranker_sends_nothing_once_withdrawn(provider: str, tmp_path: Path) -> None:
    paths, cfg = _saved_remote(provider, tmp_path)
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(503)

    transport = httpx.MockTransport(handle)
    reranker: Reranker = (
        JevReranker(cfg, transport=transport)
        if provider == "jev"
        else HttpReranker(cfg, provider, transport=transport)  # type: ignore[arg-type]
    )
    _withdraw(paths)
    with pytest.raises(remote.ConsentWithdrawn):
        reranker.score("q", ["a"])
    assert sent == []


@pytest.mark.usefixtures("key")
def test_withdrawing_stops_tei_before_its_second_request(tmp_path: Path) -> None:
    paths, cfg = _saved_remote("tei", tmp_path)
    endpoint = Endpoint("tei")

    def handle(request: httpx.Request) -> httpx.Response:
        _withdraw(paths)
        return endpoint(request)

    reranker = HttpReranker(cfg, "tei", transport=httpx.MockTransport(handle))
    with pytest.raises(remote.ConsentWithdrawn):
        reranker.score("q", ["1"] * 40)
    assert len(endpoint.requests) == 1


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("provider", ["cohere", "jev"])
def test_a_rerank_call_uses_the_query_budget(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    budgets: list[remote.Budget] = []

    def post_json(client: object, path: str, payload: Any, *, budget: remote.Budget) -> object:
        budgets.append(budget)
        raise RemoteError("api.example.com", reason="enough")

    monkeypatch.setattr(remote, "post_json", post_json)
    reranker: Reranker = Jev().reranker() if provider == "jev" else Endpoint("cohere").reranker()
    with pytest.raises(RemoteError, match="enough"):
        reranker.score("q", ["1"])
    assert budgets == [remote.QUERY_BUDGET]


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("provider", ["cohere", "tei", "jev"])
def test_the_reranker_sends_the_key_the_way_rerank_auth_says(provider: str) -> None:
    cfg = jev_config() if provider == "jev" else remote_config(provider)  # type: ignore[arg-type]
    cfg = replace(cfg, models=replace(cfg.models, rerank_auth="api-key"))
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(400)

    transport = httpx.MockTransport(handle)
    reranker: Reranker = (
        JevReranker(cfg, transport=transport)
        if provider == "jev"
        else HttpReranker(cfg, provider, transport=transport)  # type: ignore[arg-type]
    )
    with pytest.raises(RemoteError):
        reranker.score("q", ["a"])
    assert sent[0].headers["api-key"] == KEY
    assert "Authorization" not in sent[0].headers
