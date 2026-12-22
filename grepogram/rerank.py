"""Cross-encoder reranking: the :class:`Reranker` protocol, a deterministic fake and ``bge``.

Hybrid search fuses the lexical and dense rankings and then hands the top ``rerank_top`` units
to a cross-encoder, which reads the query and each unit together and scores how well they
match; the fused list is re-sorted by those scores. Everything downstream needs one call from
the model, ``score(query, texts)``, and that is the whole protocol.

:class:`BgeReranker` runs ``BAAI/bge-reranker-v2-m3`` through sentence-transformers'
``CrossEncoder`` on the Mac GPU with the same device selection as the embedder, and through the
same :func:`~grepogram.embed.load_cached_first` that keeps a cached model off the network. The
import is lazy and every failure to import or load — the ``dense`` extra not installed, no
network for the first download, a broken cache — becomes :class:`ModelUnavailable`, so callers
skip the rerank step with a warning instead of crashing; nothing here touches torch at import
time.

:class:`HttpReranker` asks a ``/rerank`` endpoint instead: a Cohere-style one (Cohere, Jina,
Infinity) or TEI's own, once :mod:`grepogram.remote` says it is confirmed.

:class:`FakeReranker` is what ``GREPOGRAM_FAKE_MODELS=1`` selects for tests and CI: the share
of the query's stems found in each text, through the same lexicon as :class:`FakeEmbedder`, so
the fake stack agrees with itself about ``ВНЖ`` and ``residence permit``.
"""

import logging
import math
import threading
import time
import weakref
from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from grepogram import remote
from grepogram.embed import (
    AUTO_DEVICE,
    DEFAULT_MAX_SEQ_LENGTH,
    FakeEmbedder,
    ModelUnavailable,
    fake_models_enabled,
    load_cached_first,
    resolve_device,
)
from grepogram.models import Config

if TYPE_CHECKING:
    import httpx

log = logging.getLogger(__name__)

FAKE_NAME = "fake"
BATCH_SIZE = 32
TEI_BATCH = 32
"""Most texts in one TEI request, its default ``--max-client-batch-size``."""


@runtime_checkable
class Reranker(Protocol):
    """What hybrid search needs from a cross-encoder: one relevance score per text."""

    name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class FakeReranker:
    """Deterministic query-term overlap for tests and CI.

    Each score is the fraction of the query's features (stems through the fake embedder's
    lexicon, stamps and digits dropped) that occur in the text, so a text carrying every query
    term scores 1.0, one carrying none 0.0, and inflections or a lexicon pair still count. A
    query without features scores every text 0.0.
    """

    name = FAKE_NAME

    def __init__(self, lexicon: Mapping[str, str] | None = None) -> None:
        self._embedder = FakeEmbedder(lexicon=lexicon)

    def features(self, text: str) -> list[str]:
        """The features compared for overlap: the fake embedder's stems for ``text``."""
        return self._embedder.features(text)

    def score(self, query: str, texts: list[str]) -> list[float]:
        wanted = set(self.features(query))
        if not wanted:
            return [0.0 for _ in texts]
        return [len(wanted & set(self.features(text))) / len(wanted) for text in texts]


class BgeReranker:
    """``BAAI/bge-reranker-v2-m3`` (or any sentence-transformers cross-encoder) on ``mps`` or CPU.

    The model is loaded eagerly so that a missing extra, a failed download or a broken cache
    surfaces as :class:`ModelUnavailable` right here, where the caller can degrade. On ``mps``
    the weights are halved to fp16; the query and the unit are truncated together at
    ``max_seq_length`` tokens — the same ``models.max_seq_length`` the embedder reads, because
    both read the *same* unit text and a cap that let one of them see more of a unit than the
    other would have the two stages rank different documents. The query shares that budget, so
    the reranker sees marginally less of a long unit than the embedder does. Scoring is
    serialized with a lock because the MCP server may call it from several threads.
    """

    def __init__(
        self,
        model_id: str,
        device: str = AUTO_DEVICE,
        max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
    ) -> None:
        if max_seq_length < 1:
            raise ValueError(f"max_seq_length must be positive, got {max_seq_length}")
        self.name = model_id
        self.max_seq_length = max_seq_length
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ModelUnavailable(
                f"sentence-transformers is not installed ({exc}); install the dense extra"
            ) from exc
        self.device = resolve_device(device)
        try:
            model = load_cached_first(
                lambda local: CrossEncoder(
                    model_id,
                    device=self.device,
                    max_length=max_seq_length,
                    local_files_only=local,
                ),
                f"reranker model {model_id!r}",
            )
            if self.device == "mps":
                model.half()
        except Exception as exc:
            raise ModelUnavailable(f"cannot load reranker model {model_id!r}: {exc}") from exc
        self._model = model
        self._lock = threading.Lock()
        log.info(
            "reranker model %s loaded on %s (%d tokens)", model_id, self.device, max_seq_length
        )

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(query, text) for text in texts]
        with self._lock:
            raw: Any = self._model.predict(
                pairs,
                batch_size=BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        scores = as_scores(raw)
        if len(scores) != len(texts):
            raise RuntimeError(
                f"reranker model {self.name!r} returned {len(scores)} scores for {len(texts)} texts"
            )
        return scores


type HttpFlavor = Literal["cohere", "tei"]


class HttpReranker:
    """A remote ``/rerank`` endpoint, Cohere-style or TEI's.

    Raises :class:`ModelUnavailable` for an endpoint that is not confirmed as configured now or
    an API key variable that is not set; :meth:`score` raises
    :class:`~grepogram.remote.RemoteError`. A Cohere-style endpoint gets one request. TEI caps the
    texts of a request, so it gets one per :data:`TEI_BATCH`: its cross-encoder scores each pair
    on its own, so the scores of different requests share one scale. All of them together get the
    time of one query-time budget, since a search is waiting.
    """

    def __init__(
        self, cfg: Config, flavor: HttpFlavor, transport: "httpx.BaseTransport | None" = None
    ) -> None:
        models = cfg.models
        if not remote.confirmed(cfg, "rerank"):
            raise ModelUnavailable(
                "the remote reranker is not confirmed for this provider, endpoint and model; "
                "run `grepogram models remote --rerank`"
            )
        self.name = models.rerank
        self._flavor: HttpFlavor = flavor
        self._client = remote.client(
            models.rerank_endpoint, models.rerank_api_key_env, models.rerank_auth, transport
        )
        # closed once nothing holds the reranker, so never under a call still using it
        weakref.finalize(self, self._client.close)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        if self._flavor == "cohere":
            payload = {
                "model": self.name,
                "query": query,
                "documents": texts,
                "top_n": len(texts),
            }
            answer = remote.post_json(self._client, "rerank", payload, budget=remote.QUERY_BUDGET)
            results = answer.get("results") if isinstance(answer, dict) else None
            return self._scores(results, "relevance_score", len(texts))
        deadline = time.monotonic() + remote.QUERY_BUDGET.seconds
        scores: list[float] = []
        for start in range(0, len(texts), TEI_BATCH):
            chunk = texts[start : start + TEI_BATCH]
            left = deadline - time.monotonic()
            if left <= 0:
                raise self._failed("no time left in the query budget")
            answer = remote.post_json(
                self._client,
                "rerank",
                {"query": query, "texts": chunk, "raw_scores": False, "truncate": True},
                budget=remote.Budget(tries=remote.QUERY_BUDGET.tries, seconds=left),
            )
            scores += self._scores(answer, "score", len(chunk))
        return scores

    def _scores(self, results: object, field: str, count: int) -> list[float]:
        """The scores of ``results`` in the order of the texts, by their ``index``."""
        if not isinstance(results, list):
            raise self._failed("the answer holds no list of scores")
        if len(results) != count:
            raise self._failed(f"{len(results)} scores for {count} texts")
        scores: dict[int, float] = {}
        for item in results:
            index = item.get("index") if isinstance(item, dict) else None
            if type(index) is not int or not 0 <= index < count or index in scores:
                raise self._failed("a score's index is missing, repeated or out of range")
            value = item.get(field)
            try:
                score = float(value) if type(value) in (int, float) else math.nan
            except OverflowError:
                score = math.inf
            if not math.isfinite(score):
                raise self._failed("a score is missing or not a finite number")
            scores[index] = score
        return [scores[index] for index in range(count)]

    def _failed(self, reason: str) -> remote.RemoteError:
        """``reason`` is written here and holds counts only, never anything the server sent."""
        return remote.RemoteError(self._client.base_url.host, reason=reason)


def load_reranker(cfg: Config) -> Reranker:
    """The configured reranker, or the fake when ``GREPOGRAM_FAKE_MODELS`` is set.

    ``models.rerank_provider`` picks the local model or the remote endpoint. Raises
    :class:`ModelUnavailable` when the model cannot be imported, loaded or used as configured.
    """
    if fake_models_enabled():
        return FakeReranker()
    provider = cfg.models.rerank_provider
    if provider == "cohere" or provider == "tei":
        return HttpReranker(cfg, provider)
    if provider == "jev":
        raise ModelUnavailable(
            'the "jev" reranker is not available in this version; set models.rerank_provider to '
            '"local", "cohere" or "tei"'
        )
    return BgeReranker(cfg.models.rerank, cfg.models.device, cfg.models.max_seq_length)


def reranker_key(cfg: Config) -> Hashable:
    """Every setting :func:`load_reranker` reads: a model or a failure cached under one value
    is stale under another."""
    models = cfg.models
    return (
        models.rerank,
        models.device,
        models.max_seq_length,
        models.rerank_provider,
        models.rerank_endpoint,
        models.rerank_api_key_env,
        models.rerank_auth,
        models.rerank_consent,
    )


def as_scores(raw: Any) -> list[float]:
    """Plain Python floats from whatever ``predict`` returned (an ndarray, a tensor or a list)."""
    values = raw.tolist() if hasattr(raw, "tolist") else raw
    if isinstance(values, int | float):
        return [float(values)]
    return [float(value) for value in values]
