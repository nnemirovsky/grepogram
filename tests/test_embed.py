import json
import logging
import math
import sys
import threading
import types
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from grepogram import embed, remote
from grepogram.embed import (
    BATCH_SIZE,
    DEFAULT_MAX_SEQ_LENGTH,
    FAKE_DIM,
    BgeM3Embedder,
    Embedder,
    FakeEmbedder,
    ModelUnavailable,
    OpenAIEmbedder,
    as_rows,
    fake_models_enabled,
    load_embedder,
    normalize,
    not_cached,
    resolve_device,
)
from grepogram.models import Config, ModelsCfg, SyncEmbedder
from grepogram.remote import RemoteError

RU_BANK = "Открыл счёт в банке Galicia без DNI, только с паспортом"
RU_BANK_INFLECTED = "открываю счета в банках без dni по паспорту"
EN_BANK = "Opening bank accounts without a DNI, passport only"
WEATHER = "Завтра обещают дождь, возьми зонт"


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def length(vector: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vector))


# --- FakeEmbedder ----------------------------------------------------------------------------


def test_fake_satisfies_protocol() -> None:
    fake = FakeEmbedder()
    assert isinstance(fake, Embedder)
    assert fake.name == "fake"
    assert fake.dim == FAKE_DIM == 256


@pytest.mark.parametrize("dim", [0, -1])
def test_fake_rejects_non_positive_dim(dim: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        FakeEmbedder(dim=dim)


def test_fake_is_deterministic_across_instances() -> None:
    texts = [RU_BANK, EN_BANK, WEATHER, ""]
    first = FakeEmbedder().embed(texts)
    second = FakeEmbedder().embed(texts)
    assert first == second
    assert FakeEmbedder().embed(texts) == first


def test_fake_query_matches_batch_embedding() -> None:
    fake = FakeEmbedder()
    assert fake.embed_query(RU_BANK) == fake.embed([RU_BANK])[0]


def test_fake_vectors_have_the_declared_shape() -> None:
    fake = FakeEmbedder(dim=16)
    vectors = fake.embed([RU_BANK, EN_BANK])
    assert len(vectors) == 2
    assert all(len(vector) == 16 for vector in vectors)
    assert all(isinstance(value, float) for vector in vectors for value in vector)
    assert fake.embed([]) == []


def test_fake_vectors_are_unit_length() -> None:
    for vector in FakeEmbedder().embed([RU_BANK, EN_BANK, WEATHER, "DNI"]):
        assert length(vector) == pytest.approx(1.0)


@pytest.mark.parametrize("text", ["", "   ", "🙂🙂 !!!", "2024 03 15 10 30", "a в i"])
def test_fake_texts_without_features_are_the_zero_vector(text: str) -> None:
    fake = FakeEmbedder(dim=4)
    assert fake.features(text) == []
    assert fake.embed_query(text) == [0.0, 0.0, 0.0, 0.0]


def test_fake_features_are_stems_through_the_lexicon_without_stamps() -> None:
    line = "[2024-03-15 10:30] Alice: Открыл счёт в банке Galicia без DNI"
    assert FakeEmbedder().features(line) == [
        "alic",
        "откр",
        "account",
        "bank",
        "galicia",
        "без",
        "dni",
    ]


def test_fake_inflections_land_close_and_unrelated_text_does_not() -> None:
    fake = FakeEmbedder()
    ru, inflected, weather = fake.embed([RU_BANK, RU_BANK_INFLECTED, WEATHER])
    assert cosine(ru, inflected) > 0.6
    assert cosine(ru, inflected) > cosine(ru, weather) + 0.4
    assert abs(cosine(ru, weather)) < 0.3


def test_fake_shared_terms_across_languages_score_higher_than_unrelated() -> None:
    fake = FakeEmbedder()
    ru, en, weather = fake.embed([RU_BANK, EN_BANK, WEATHER])
    assert cosine(ru, en) > cosine(ru, weather)
    assert cosine(en, ru) > cosine(en, weather)


def test_fake_lexicon_bridges_the_paraphrase_pair() -> None:
    fake = FakeEmbedder()
    assert cosine(fake.embed_query("ВНЖ"), fake.embed_query("residence permit")) == pytest.approx(
        1.0
    )
    assert cosine(fake.embed_query("нужен ВНЖ"), fake.embed_query("a residence permit")) > 0.4
    assert cosine(fake.embed_query("ВНЖ"), fake.embed_query(WEATHER)) < 0.3


def test_fake_custom_lexicon_replaces_the_default() -> None:
    fake = FakeEmbedder(lexicon={"Кот": "cat"})
    assert cosine(fake.embed_query("кот"), fake.embed_query("cats")) == pytest.approx(1.0)
    assert cosine(fake.embed_query("ВНЖ"), fake.embed_query("residence permit")) == pytest.approx(
        0.0
    )


def test_fake_small_dim_still_normalizes() -> None:
    fake = FakeEmbedder(dim=1)
    assert fake.embed_query("DNI") in ([1.0], [-1.0])
    assert fake.embed_query("DNI DNI") == fake.embed_query("DNI")


def test_fake_is_usable_from_a_worker_thread() -> None:
    fake = FakeEmbedder()
    results: list[list[float]] = []
    worker = threading.Thread(target=lambda: results.append(fake.embed_query(RU_BANK)))
    worker.start()
    worker.join()
    assert results == [fake.embed_query(RU_BANK)]


# --- helpers ---------------------------------------------------------------------------------


def test_normalize() -> None:
    assert normalize([3.0, 4.0]) == [0.6, 0.8]
    assert normalize([0.0, 0.0]) == [0.0, 0.0]
    assert normalize([]) == []


class _ArrayLike:
    def __init__(self, rows: list[list[Any]]) -> None:
        self.rows = rows

    def tolist(self) -> list[list[Any]]:
        return self.rows


def test_as_rows_accepts_arrays_and_lists() -> None:
    assert as_rows(_ArrayLike([[1, 2], [3, 4]])) == [[1.0, 2.0], [3.0, 4.0]]
    assert as_rows([[0.5, 1]]) == [[0.5, 1.0]]
    assert as_rows([]) == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", True),
        ("true", True),
        ("YES", True),
        (" on ", True),
        ("0", False),
        ("false", False),
        ("", False),
        ("no", False),
    ],
)
def test_fake_models_enabled(monkeypatch: pytest.MonkeyPatch, value: str, expected: bool) -> None:
    monkeypatch.setenv("GREPOGRAM_FAKE_MODELS", value)
    assert fake_models_enabled() is expected


def test_fake_models_disabled_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GREPOGRAM_FAKE_MODELS", raising=False)
    assert fake_models_enabled() is False


# --- BgeM3Embedder through stub modules --------------------------------------------------------


class StubModel:
    """Stands in for ``sentence_transformers.SentenceTransformer``."""

    instances: list["StubModel"] = []
    dim: int | None = 4

    def __init__(self, model_id: str, device: str | None = None, **kwargs: Any) -> None:
        self.model_id = model_id
        self.device = device
        self.kwargs = kwargs
        self.max_seq_length = 8192
        self.halved = False
        self.calls: list[dict[str, Any]] = []
        StubModel.instances.append(self)

    def half(self) -> "StubModel":
        self.halved = True
        return self

    def get_embedding_dimension(self) -> int | None:
        return self.dim

    def get_sentence_embedding_dimension(self) -> int | None:
        return self.dim

    def encode(self, texts: list[str], **kwargs: Any) -> _ArrayLike:
        self.calls.append(kwargs)
        return _ArrayLike([[len(text), 1, 0, 0] for text in texts])


class OfflineModel(StubModel):
    def __init__(self, model_id: str, device: str | None = None, **kwargs: Any) -> None:
        raise OSError("offline: cannot reach huggingface.co")


class LocalEntryNotFoundError(FileNotFoundError):
    """huggingface_hub's "not in the cache" error under its own name, which is all
    :func:`not_cached` matches on — the real one belongs to the ``dense`` extra."""


class UncachedModel(StubModel):
    """A model the cache does not hold: the ``local_files_only`` load fails the way
    transformers reports it (a plain ``OSError`` about the connection, over huggingface_hub's
    ``LocalEntryNotFoundError``) and the download that follows succeeds. ``attempts`` records
    the ``local_files_only`` of every construction, failed ones included."""

    attempts: list[bool] = []

    def __init__(self, model_id: str, device: str | None = None, **kwargs: Any) -> None:
        local = bool(kwargs.get("local_files_only"))
        UncachedModel.attempts.append(local)
        if local:
            try:
                raise LocalEntryNotFoundError("cannot find the requested files in the disk cache")
            except LocalEntryNotFoundError as exc:
                raise OSError("We couldn't connect to 'https://huggingface.co'") from exc
        super().__init__(model_id, device, **kwargs)


class DimensionlessModel(StubModel):
    dim = None


class LegacyModel(StubModel):
    """A sentence-transformers release before ``get_embedding_dimension`` existed."""

    get_embedding_dimension = None  # type: ignore[assignment]


Install = Callable[..., None]


@pytest.fixture
def stubs(monkeypatch: pytest.MonkeyPatch) -> Install:
    """Inject stub ``torch`` / ``sentence_transformers`` modules; the real ones are never used."""

    def install(
        *,
        mps: bool = True,
        model: type[StubModel] | None = StubModel,
        torch_missing: bool = False,
    ) -> None:
        torch_mod: Any = types.ModuleType("torch")
        torch_mod.backends = types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: mps)
        )
        monkeypatch.setitem(sys.modules, "torch", None if torch_missing else torch_mod)
        st_mod: Any = types.ModuleType("sentence_transformers")
        st_mod.SentenceTransformer = model
        monkeypatch.setitem(sys.modules, "sentence_transformers", None if model is None else st_mod)
        monkeypatch.setattr(embed, "_cpu_warned", False)
        monkeypatch.delenv("GREPOGRAM_FAKE_MODELS", raising=False)
        # CI runs the whole suite with HF_HUB_OFFLINE=1; these tests decide it themselves
        monkeypatch.delenv(embed.HF_OFFLINE_ENV, raising=False)
        StubModel.instances.clear()
        UncachedModel.attempts.clear()

    return install


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda:1"])
def test_resolve_device_passes_explicit_devices_through(stubs: Install, device: str) -> None:
    stubs(torch_missing=True)
    assert resolve_device(device) == device


def test_resolve_device_auto_prefers_mps(stubs: Install, caplog: pytest.LogCaptureFixture) -> None:
    stubs(mps=True)
    with caplog.at_level(logging.WARNING, logger="grepogram.embed"):
        assert resolve_device("auto") == "mps"
    assert caplog.records == []


def test_resolve_device_auto_falls_back_to_cpu_with_one_warning(
    stubs: Install, caplog: pytest.LogCaptureFixture
) -> None:
    stubs(mps=False)
    with caplog.at_level(logging.WARNING, logger="grepogram.embed"):
        assert resolve_device("auto") == "cpu"
        assert resolve_device("auto") == "cpu"
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "MPS" in warnings[0].getMessage()


def test_resolve_device_auto_without_torch(stubs: Install) -> None:
    stubs(torch_missing=True)
    with pytest.raises(ModelUnavailable, match="torch"):
        resolve_device("auto")


def test_bge_loads_on_mps_in_fp16(stubs: Install) -> None:
    stubs(mps=True)
    embedder = BgeM3Embedder("BAAI/bge-m3", "auto")
    (model,) = StubModel.instances
    assert isinstance(embedder, Embedder)
    assert embedder.name == "BAAI/bge-m3"
    assert embedder.dim == 4
    assert embedder.device == "mps"
    assert model.model_id == "BAAI/bge-m3"
    assert model.device == "mps"
    assert model.halved is True
    assert model.max_seq_length == DEFAULT_MAX_SEQ_LENGTH == 512


def test_bge_on_cpu_keeps_fp32(stubs: Install) -> None:
    stubs(mps=False)
    embedder = BgeM3Embedder("BAAI/bge-m3", "cpu")
    (model,) = StubModel.instances
    assert embedder.device == "cpu"
    assert model.device == "cpu"
    assert model.halved is False


def test_bge_embed_normalizes_in_batches_without_progress_bar(stubs: Install) -> None:
    stubs()
    embedder = BgeM3Embedder("BAAI/bge-m3")
    vectors = embedder.embed(["a", "bbb"])
    assert vectors == [[1.0, 1.0, 0.0, 0.0], [3.0, 1.0, 0.0, 0.0]]
    assert all(isinstance(value, float) for vector in vectors for value in vector)
    (model,) = StubModel.instances
    assert model.calls == [
        {
            "batch_size": BATCH_SIZE,
            "normalize_embeddings": True,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }
    ]
    assert BATCH_SIZE == 32


def test_bge_embed_empty_list_skips_the_model(stubs: Install) -> None:
    stubs()
    embedder = BgeM3Embedder("BAAI/bge-m3")
    assert embedder.embed([]) == []
    assert StubModel.instances[0].calls == []


def test_bge_embed_query_is_the_single_row(stubs: Install) -> None:
    stubs()
    embedder = BgeM3Embedder("BAAI/bge-m3")
    assert embedder.embed_query("hello") == [5.0, 1.0, 0.0, 0.0]


def test_bge_embed_from_a_worker_thread(stubs: Install) -> None:
    stubs()
    embedder = BgeM3Embedder("BAAI/bge-m3")
    results: list[list[float]] = []
    worker = threading.Thread(target=lambda: results.append(embedder.embed_query("xy")))
    worker.start()
    worker.join()
    assert results == [[2.0, 1.0, 0.0, 0.0]]


def test_bge_without_sentence_transformers(stubs: Install) -> None:
    stubs(model=None)
    with pytest.raises(ModelUnavailable, match="sentence-transformers is not installed"):
        BgeM3Embedder("BAAI/bge-m3")


def test_bge_download_failure_becomes_model_unavailable(stubs: Install) -> None:
    stubs(model=OfflineModel)
    with pytest.raises(ModelUnavailable, match="'BAAI/bge-m3'.*offline") as info:
        BgeM3Embedder("BAAI/bge-m3")
    assert isinstance(info.value.__cause__, OSError)


def test_bge_reads_the_dimension_from_older_sentence_transformers(stubs: Install) -> None:
    stubs(model=LegacyModel)
    assert BgeM3Embedder("BAAI/bge-m3").dim == 4


def test_bge_without_a_dimension_is_unavailable(stubs: Install) -> None:
    stubs(model=DimensionlessModel)
    with pytest.raises(ModelUnavailable, match="dimension"):
        BgeM3Embedder("BAAI/bge-m3")


# --- loading from the cache ------------------------------------------------------------------


def test_bge_asks_for_the_cached_files_only(
    stubs: Install, caplog: pytest.LogCaptureFixture
) -> None:
    """A cached model is loaded with ``local_files_only``, so nothing asks huggingface.co
    whether files already on disk are current — the round trip every search used to pay."""
    stubs()
    with caplog.at_level(logging.INFO, logger="grepogram.embed"):
        assert BgeM3Embedder("BAAI/bge-m3", "cpu").dim == 4
    (model,) = StubModel.instances
    assert model.kwargs == {"local_files_only": True}
    assert UncachedModel.attempts == []
    assert [r for r in caplog.records if "downloading" in r.getMessage()] == []


def test_bge_downloads_once_when_the_cache_holds_nothing(
    stubs: Install, caplog: pytest.LogCaptureFixture
) -> None:
    """The first run: the local-only load says the files are not cached, and exactly one retry
    with the network follows, logged at INFO so the wait reads as a download."""
    stubs(model=UncachedModel)
    with caplog.at_level(logging.INFO, logger="grepogram.embed"):
        assert BgeM3Embedder("BAAI/bge-m3", "cpu").dim == 4
    assert UncachedModel.attempts == [True, False]
    (model,) = StubModel.instances
    assert model.kwargs == {"local_files_only": False}
    downloads = [r for r in caplog.records if "downloading" in r.getMessage()]
    assert len(downloads) == 1
    assert "embedding model 'BAAI/bge-m3'" in downloads[0].getMessage()


def test_bge_never_retries_with_the_network_under_hf_hub_offline(
    stubs: Install, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``HF_HUB_OFFLINE`` is the user saying no network at all: the first failure is the answer,
    and it still reaches the caller as :class:`ModelUnavailable`."""
    stubs(model=UncachedModel)
    monkeypatch.setenv(embed.HF_OFFLINE_ENV, "1")
    with pytest.raises(ModelUnavailable, match="cannot load embedding model 'BAAI/bge-m3'"):
        BgeM3Embedder("BAAI/bge-m3", "cpu")
    assert UncachedModel.attempts == [True]
    assert StubModel.instances == []


def test_bge_keeps_reporting_a_load_failure_that_is_not_a_cache_miss(stubs: Install) -> None:
    stubs(model=OfflineModel)
    with pytest.raises(ModelUnavailable, match="cannot load embedding model"):
        BgeM3Embedder("BAAI/bge-m3", "cpu")


def test_not_cached_reads_the_chain_transformers_wraps() -> None:
    """transformers re-raises the cache miss as an ``OSError`` about the connection, so the
    cause below it is what identifies one."""
    try:
        try:
            raise LocalEntryNotFoundError("not in the disk cache")
        except LocalEntryNotFoundError as exc:
            raise OSError("We couldn't connect to 'https://huggingface.co'") from exc
    except OSError as exc:
        assert not_cached(exc) is True


def test_not_cached_accepts_the_offline_flag_error_by_name() -> None:
    offline = type("OfflineModeIsEnabled", (RuntimeError,), {})
    assert not_cached(offline("offline mode is enabled")) is True


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(OSError("offline: cannot reach huggingface.co"), id="plain-oserror"),
        pytest.param(ValueError("no such revision"), id="value-error"),
        pytest.param(ImportError("torch"), id="import-error"),
    ],
)
def test_not_cached_says_no_to_everything_else(exc: BaseException) -> None:
    assert not_cached(exc) is False


def test_not_cached_walks_a_cycle_of_causes_once() -> None:
    first, second = RuntimeError("first"), RuntimeError("second")
    first.__cause__ = second
    second.__cause__ = first
    assert not_cached(first) is False


# --- load_embedder ---------------------------------------------------------------------------


def test_load_embedder_returns_the_fake_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GREPOGRAM_FAKE_MODELS", "1")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    embedder = load_embedder(Config())
    assert isinstance(embedder, FakeEmbedder)
    assert embedder.dim == FAKE_DIM


def test_load_embedder_uses_the_configured_model_and_device(stubs: Install) -> None:
    stubs(mps=True)
    cfg = Config(models=ModelsCfg(embed="BAAI/bge-m3-small", device="cpu"))
    embedder = load_embedder(cfg)
    assert isinstance(embedder, BgeM3Embedder)
    assert embedder.name == "BAAI/bge-m3-small"
    assert embedder.device == "cpu"
    assert StubModel.instances[0].model_id == "BAAI/bge-m3-small"


def test_max_seq_length_reaches_the_model_from_the_config(stubs: Install) -> None:
    stubs()
    embedder = load_embedder(Config(models=ModelsCfg(max_seq_length=1024)))
    assert isinstance(embedder, BgeM3Embedder)
    assert embedder.max_seq_length == 1024
    assert StubModel.instances[0].max_seq_length == 1024


def test_max_seq_length_defaults_to_the_shipped_cap(stubs: Install) -> None:
    stubs()
    embedder = load_embedder(Config())
    assert isinstance(embedder, BgeM3Embedder)
    assert embedder.max_seq_length == DEFAULT_MAX_SEQ_LENGTH == 512
    assert StubModel.instances[0].max_seq_length == 512


@pytest.mark.parametrize("cap", [0, -1])
def test_bge_rejects_a_non_positive_cap(stubs: Install, cap: int) -> None:
    stubs()
    with pytest.raises(ValueError, match="max_seq_length must be positive"):
        BgeM3Embedder("BAAI/bge-m3", "cpu", cap)


def test_load_embedder_resolves_auto_device(stubs: Install) -> None:
    stubs(mps=True)
    embedder = load_embedder(Config())
    assert isinstance(embedder, BgeM3Embedder)
    assert embedder.device == "mps"


def test_load_embedder_raises_when_the_import_fails(stubs: Install) -> None:
    stubs(model=None)
    with pytest.raises(ModelUnavailable):
        load_embedder(Config())


def test_tmp_home_selects_the_fake(tmp_home: object) -> None:
    assert isinstance(load_embedder(Config()), FakeEmbedder)


# --- added by the review fixes --------------------------------------------------------------


def test_fake_features_keep_two_letter_tokens_and_drop_single_letters() -> None:
    assert FakeEmbedder().features("go a to") == ["go", "to"]


# --- OpenAIEmbedder --------------------------------------------------------------------------

KEY_ENV = "GREPOGRAM_TEST_KEY"
KEY = "test-key-value"
SECRET_TEXT = "встречаемся у банка в пять"


def confirm(cfg: Config) -> Config:
    """``cfg`` with the consent ``grepogram models remote --embed`` would write."""
    models = cfg.models
    consent = remote.fingerprint(
        "embed", models.embed_provider, models.embed_endpoint, models.embed
    )
    return replace(cfg, models=replace(models, embed_consent=consent))


UNCONFIRMED = Config(
    models=ModelsCfg(
        embed="text-embedding-test",
        embed_provider="openai",
        embed_endpoint="https://api.example.com/openai/v1",
        embed_api_key_env=KEY_ENV,
        embed_dim=2,
    )
)
CONFIRMED = confirm(UNCONFIRMED)


@pytest.fixture
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GREPOGRAM_FAKE_MODELS", raising=False)
    monkeypatch.setenv(KEY_ENV, KEY)


class Endpoint:
    """Records requests; answers ``[i + 1, 0]``-like vectors, or ``answer`` when one is given."""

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
        texts = json.loads(request.content)["input"]
        data = [{"index": i, "embedding": [3, 4 + i]} for i in range(len(texts))]
        return httpx.Response(200, json={"data": data[::-1]})

    def embedder(self, cfg: Config = CONFIRMED) -> OpenAIEmbedder:
        return OpenAIEmbedder(cfg, transport=httpx.MockTransport(self))


def item(index: object, vector: object = None) -> dict[str, object]:
    return {"index": index, "embedding": [1.0, 0.0] if vector is None else vector}


@pytest.mark.usefixtures("key")
def test_openai_embed_orders_by_index_and_normalizes() -> None:
    endpoint = Endpoint()
    embedder = endpoint.embedder()
    assert isinstance(embedder, Embedder)
    assert (embedder.name, embedder.dim) == ("text-embedding-test", 2)
    vectors = embedder.embed(["first", "second"])
    assert vectors == [pytest.approx([0.6, 0.8]), pytest.approx(normalize([3.0, 5.0]))]
    (request,) = endpoint.requests
    assert str(request.url) == "https://api.example.com/openai/v1/embeddings"
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == {
        "model": "text-embedding-test",
        "input": ["first", "second"],
    }


@pytest.mark.usefixtures("key")
def test_openai_embed_query_is_the_single_vector() -> None:
    assert Endpoint().embedder().embed_query("hello") == pytest.approx([0.6, 0.8])


@pytest.mark.usefixtures("key")
def test_openai_sends_dimensions_only_when_asked() -> None:
    endpoint = Endpoint()
    cfg = replace(CONFIRMED, models=replace(CONFIRMED.models, embed_send_dimensions=True))
    endpoint.embedder(cfg).embed_query("hello")
    assert json.loads(endpoint.requests[0].content)["dimensions"] == 2


@pytest.mark.usefixtures("key")
def test_openai_empty_input_makes_no_request() -> None:
    endpoint = Endpoint()
    assert endpoint.embedder().embed([]) == []
    assert endpoint.requests == []


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        pytest.param([], "no list", id="not-an-object"),
        pytest.param({"data": SECRET_TEXT}, "no list", id="data-not-a-list"),
        pytest.param({"data": [item(0)]}, "1 vectors for 2 texts", id="too-few"),
        pytest.param({"data": [item(0), item(1), item(2)]}, "3 vectors", id="too-many"),
        pytest.param({"data": [item(0), item(0)]}, "index", id="duplicate-index"),
        pytest.param({"data": [item(0), {"embedding": [1, 0]}]}, "index", id="missing-index"),
        pytest.param({"data": [item(0), item(2)]}, "index", id="index-out-of-range"),
        pytest.param({"data": [item(0), item(True)]}, "index", id="boolean-index"),
        pytest.param({"data": [item(0), SECRET_TEXT]}, "index", id="item-not-an-object"),
        pytest.param({"data": [item(0), item(1, [1.0])]}, "width 1, expected 2", id="width"),
        pytest.param(
            {"data": [item(0), item(1, "base64")]}, "not a list of numbers", id="a-string"
        ),
        pytest.param(
            {"data": [item(0), item(1, [1.0, SECRET_TEXT])]}, "not a list", id="non-numeric"
        ),
        pytest.param({"data": [item(0), item(1, [1.0, True])]}, "not a list", id="boolean"),
        pytest.param({"data": [item(0), item(1, [1e200, 0])]}, "not finite", id="overflow"),
    ],
)
def test_openai_refuses_a_malformed_answer(answer: object, reason: str) -> None:
    with pytest.raises(RemoteError, match=reason) as info:
        Endpoint(answer=answer).embedder().embed(["one", "two"])
    assert info.value.host == "api.example.com"
    assert SECRET_TEXT not in str(info.value)


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1" + "0" * 400])
def test_openai_refuses_a_non_finite_value(value: str) -> None:
    raw = f'{{"data": [{{"index": 0, "embedding": [1, {value}]}}]}}'.encode()
    with pytest.raises(RemoteError, match="not finite"):
        Endpoint(raw=raw).embedder().embed_query("one")


@pytest.mark.usefixtures("key")
def test_openai_query_and_background_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    budgets: list[remote.Budget] = []

    def post_json(client: object, path: str, payload: object, *, budget: remote.Budget) -> object:
        budgets.append(budget)
        return {"data": [item(0)]}

    monkeypatch.setattr(remote, "post_json", post_json)
    embedder = Endpoint().embedder()
    embedder.embed_query("q")
    embedder.embed(["d"])
    assert budgets == [remote.QUERY_BUDGET, remote.BACKGROUND_BUDGET]


@pytest.mark.usefixtures("key")
def test_openai_is_closed_only_once_nothing_holds_it() -> None:
    embedder = Endpoint().embedder()
    client = embedder._client
    assert not client.is_closed
    del embedder
    assert client.is_closed


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(UNCONFIRMED, id="never-confirmed"),
        pytest.param(
            replace(CONFIRMED, models=replace(CONFIRMED.models, embed="another-model")),
            id="model-changed",
        ),
    ],
)
def test_load_embedder_refuses_an_unconfirmed_remote(cfg: Config) -> None:
    with pytest.raises(ModelUnavailable, match="grepogram models remote --embed"):
        load_embedder(cfg)


@pytest.mark.usefixtures("key")
def test_load_embedder_returns_the_confirmed_remote_without_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    assert isinstance(load_embedder(CONFIRMED), OpenAIEmbedder)


@pytest.mark.usefixtures("key")
def test_load_embedder_without_the_key_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_ENV)
    with pytest.raises(ModelUnavailable, match="models.embed_api_key_env"):
        load_embedder(CONFIRMED)


@pytest.mark.usefixtures("key")
def test_load_embedder_without_a_width() -> None:
    cfg = replace(CONFIRMED, models=replace(CONFIRMED.models, embed_dim=0))
    with pytest.raises(ModelUnavailable, match="embed_dim"):
        load_embedder(cfg)


# --- query and sync embedders -----------------------------------------------------------------

LOCAL_ONNX = Config(models=ModelsCfg(query_provider="local", local_backend="onnx"))


def test_the_query_embedder_is_the_bulk_one_for_same_and_for_the_same_torch_model() -> None:
    for models in (ModelsCfg(), ModelsCfg(query_provider="local")):
        assert embed.query_is_bulk(models)
        assert isinstance(embed.load_query_embedder(Config(models=models)), FakeEmbedder)


def test_a_different_local_copy_is_a_query_embedder() -> None:
    loaded = embed.load_query_embedder(LOCAL_ONNX)
    assert isinstance(loaded, embed.QueryEmbedder)
    assert loaded.sample_chars == LOCAL_ONNX.models.max_seq_length


@pytest.mark.parametrize("sync_embedder, wrapped", [("bulk", False), ("query", True)])
def test_the_sync_embedder_follows_the_setting(sync_embedder: SyncEmbedder, wrapped: bool) -> None:
    models = replace(LOCAL_ONNX.models, sync_embedder=sync_embedder)
    loaded = embed.load_sync_embedder(Config(models=models))
    assert isinstance(loaded, embed.QueryEmbedder) is wrapped


def test_a_local_query_embedder_never_reaches_the_remote_one(
    monkeypatch: pytest.MonkeyPatch, stubs: Install
) -> None:
    stubs()
    monkeypatch.setattr(embed, "OpenAIEmbedder", None)
    models = replace(CONFIRMED.models, query_provider="local")
    loaded = embed.load_query_embedder(Config(models=models))
    assert isinstance(loaded, embed.QueryEmbedder)
    assert isinstance(loaded.inner, BgeM3Embedder)


def test_the_query_settings_follow_both_sides_and_the_onnx_file(tmp_path: Path) -> None:
    file = tmp_path / "model.onnx"
    file.write_bytes(b"one")
    models = replace(LOCAL_ONNX.models, onnx_file=str(file))
    first = embed.parity_settings(Config(models=models))
    file.write_bytes(b"another")
    assert embed.parity_settings(Config(models=models)) != first


@pytest.mark.parametrize(
    "changes",
    [
        {"embed": "another"},
        {"device": "cpu"},
        {"max_seq_length": 64},
        {"local_backend": "torch"},
        {"onnx_file": "other.onnx"},
        {"embed_provider": "openai"},
        {"embed_endpoint": "https://other.example.com/v1"},
        {"embed_dim": 8},
        {"embed_send_dimensions": True},
    ],
    ids=lambda changes: next(iter(changes)),
)
def test_the_query_settings_follow_every_field(changes: dict[str, Any]) -> None:
    changed = Config(models=replace(LOCAL_ONNX.models, **changes))
    assert embed.parity_settings(changed) != embed.parity_settings(LOCAL_ONNX)


class _Node:
    def __init__(self, name: str) -> None:
        self.name = name


class _Tensor:
    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows
        self.ndim = 3

    def __getitem__(self, key: object) -> "_Tensor":
        first = _Tensor([row[0] for row in self.rows])
        first.ndim = 2
        return first

    def tolist(self) -> list[Any]:
        return self.rows


def _onnx_modules(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[Any],
    outputs: tuple[str, ...] = ("token_embeddings",),
) -> None:
    class Session:
        def __init__(self, path: str, providers: list[str]) -> None:
            calls.append(("session", path, providers))

        def get_inputs(self) -> list[_Node]:
            return [_Node("input_ids")]

        def get_outputs(self) -> list[_Node]:
            return [_Node(name) for name in outputs]

        def run(self, names: list[str], feed: dict[str, Any]) -> list[_Tensor]:
            calls.append(("run", names, sorted(feed)))
            return [_Tensor([[[3.0, 4.0], [9.0, 9.0]] for _ in feed["input_ids"]])]

    class Tokenizer:
        @staticmethod
        def from_pretrained(path: str, local_files_only: bool) -> Callable[..., dict[str, Any]]:
            calls.append(("tokenizer", path, local_files_only))

            def encode(texts: list[str], **kwargs: Any) -> dict[str, Any]:
                calls.append(("encode", kwargs))
                return {"input_ids": texts, "token_type_ids": texts}

            return encode

    runtime = types.ModuleType("onnxruntime")
    runtime.InferenceSession = Session  # type: ignore[attr-defined]
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Tokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setitem(sys.modules, "transformers", transformers)


def test_onnx_runs_an_absolute_file_with_cls_pooling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[Any] = []
    _onnx_modules(monkeypatch, calls)
    file = tmp_path / "model_qint8.onnx"
    file.touch()
    loaded = embed.OnnxEmbedder("BAAI/bge-m3", str(file))
    assert (loaded.name, loaded.dim) == ("BAAI/bge-m3", 2)
    assert loaded.embed(["a", "b"]) == [[0.6, 0.8], [0.6, 0.8]]
    assert calls[0] == ("tokenizer", str(tmp_path), True)
    assert calls[1] == ("session", str(file), [embed.ONNX_PROVIDER])
    assert calls[-1] == ("run", ["token_embeddings"], ["input_ids"])


def test_onnx_without_the_extra_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ModelUnavailable, match="install the onnx extra"):
        embed.OnnxEmbedder("BAAI/bge-m3", "")


def test_onnx_never_exports_a_missing_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[Any] = []
    _onnx_modules(monkeypatch, calls)
    with pytest.raises(ModelUnavailable, match="is not a file"):
        embed.OnnxEmbedder("BAAI/bge-m3", str(tmp_path / "absent.onnx"))
    with pytest.raises(ModelUnavailable, match="has no file"):
        embed.OnnxEmbedder(str(tmp_path), "onnx/absent.onnx")
    assert calls == []


@pytest.mark.parametrize("offline", [False, True])
def test_onnx_reads_the_cache_first_and_downloads_only_what_it_needs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, offline: bool
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    if offline:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    asked: list[tuple[bool, list[str]]] = []

    def snapshot_download(model_id: str, local_files_only: bool, allow_patterns: list[str]) -> str:
        asked.append((local_files_only, allow_patterns))
        if not local_files_only:
            (tmp_path / "onnx").mkdir()
            (tmp_path / "onnx" / "model.onnx").touch()
        return str(tmp_path)

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    _onnx_modules(monkeypatch, [])
    if offline:
        with pytest.raises(ModelUnavailable, match="has no file"):
            embed.OnnxEmbedder("org/model", "")
        assert [local for local, _ in asked] == [True]
    else:
        assert embed.OnnxEmbedder("org/model", "").dim == 2
        assert [local for local, _ in asked] == [True, False]
        assert asked[0][1] == ["onnx/*"]


def _batched(batch: int) -> Config:
    return replace(CONFIRMED, models=replace(CONFIRMED.models, embed_batch=batch))


@pytest.mark.usefixtures("key")
def test_openai_splits_a_call_into_requests_of_embed_batch() -> None:
    endpoint = Endpoint()
    vectors = endpoint.embedder(_batched(2)).embed(["a", "b", "c", "d", "e"])
    assert [json.loads(r.content)["input"] for r in endpoint.requests] == [
        ["a", "b"],
        ["c", "d"],
        ["e"],
    ]
    first, second = normalize([3.0, 4.0]), normalize([3.0, 5.0])
    assert vectors == [pytest.approx(v) for v in (first, second, first, second, first)]


@pytest.mark.usefixtures("key")
def test_openai_default_batch_fits_a_default_tei_server() -> None:
    endpoint = Endpoint()
    endpoint.embedder().embed([str(i) for i in range(70)])
    assert [len(json.loads(r.content)["input"]) for r in endpoint.requests] == [32, 32, 6]


@pytest.mark.usefixtures("key")
def test_openai_a_failed_request_fails_the_whole_call() -> None:
    requests: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) > 1:
            return httpx.Response(413)
        return httpx.Response(200, json={"data": [item(0)]})

    embedder = OpenAIEmbedder(_batched(1), transport=httpx.MockTransport(answer))
    with pytest.raises(RemoteError, match="413"):
        embedder.embed(["a", "b", "c"])
    assert len(requests) == 2


@pytest.mark.usefixtures("key")
def test_openai_cuts_each_text_to_four_characters_a_token() -> None:
    endpoint = Endpoint()
    cfg = replace(CONFIRMED, models=replace(CONFIRMED.models, max_seq_length=10))
    embedder = endpoint.embedder(cfg)
    embedder.embed(["я" * 500, "short"])
    embedder.embed_query("q" * 500)
    sent = [json.loads(r.content)["input"] for r in endpoint.requests]
    assert sent == [["я" * 40, "short"], ["q" * 40]]


@pytest.mark.usefixtures("key")
@pytest.mark.parametrize("vector", [[0, 0], [1e-300, 0]])
def test_openai_refuses_an_all_zero_vector(vector: list[float]) -> None:
    with pytest.raises(RemoteError, match="all zeros"):
        Endpoint({"data": [item(0, vector)]}).embedder().embed(["text"])


def test_onnx_asks_for_a_folder_for_a_repository_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.ModuleType("huggingface_hub"))
    with pytest.raises(ModelUnavailable, match="absolute path"):
        embed.onnx_location("org/model", "model.onnx", local=True)


@pytest.mark.usefixtures("key")
def test_openai_sends_the_key_the_way_embed_auth_says() -> None:
    endpoint = Endpoint()
    cfg = replace(CONFIRMED, models=replace(CONFIRMED.models, embed_auth="api-key"))
    endpoint.embedder(cfg).embed_query("hello")
    assert endpoint.requests[0].headers["api-key"] == KEY
    assert "Authorization" not in endpoint.requests[0].headers


def test_onnx_truncates_and_takes_the_sentence_embedding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[Any] = []
    _onnx_modules(monkeypatch, calls, outputs=("token_embeddings", "sentence_embedding"))
    file = tmp_path / "model.onnx"
    file.touch()
    embed.OnnxEmbedder("BAAI/bge-m3", str(file), 77).embed(["a"])
    assert ("encode", {"truncation": True, "max_length": 77}) in [
        (name, {key: rest[0][key] for key in ("truncation", "max_length")})
        for name, *rest in calls
        if name == "encode"
    ]
    assert calls[-1][:2] == ("run", ["sentence_embedding"])


def test_the_loader_hands_onnx_the_configured_file_and_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GREPOGRAM_FAKE_MODELS", raising=False)
    built: list[tuple[Any, ...]] = []

    class Onnx(FakeEmbedder):
        def __init__(self, *args: Any) -> None:
            super().__init__()
            built.append(args)

    monkeypatch.setattr(embed, "OnnxEmbedder", Onnx)
    models = replace(LOCAL_ONNX.models, onnx_file="int8/model.onnx", max_seq_length=77)
    embed.load_query_embedder(Config(models=models))
    assert built == [(models.embed, "int8/model.onnx", 77)]
