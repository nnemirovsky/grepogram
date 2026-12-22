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
Infinity) or TEI's own, and :class:`JevReranker` asks TypeSafe's Jev decision model one yes/no
relevance question per text; both only once :mod:`grepogram.remote` says it is confirmed.

:class:`FakeReranker` is what ``GREPOGRAM_FAKE_MODELS=1`` selects for tests and CI: the share
of the query's stems found in each text, through the same lexicon as :class:`FakeEmbedder`, so
the fake stack agrees with itself about ``ВНЖ`` and ``residence permit``.
"""

import json
import logging
import math
import threading
import time
import weakref
from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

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

JEV_HOSTS: Mapping[str, Literal["typesafe", "cloudflare"]] = {
    "api.typesafe.ai": "typesafe",
    "api.us.typesafe.ai": "typesafe",
    "api.cloudflare.com": "cloudflare",
}
"""The request style of a Jev endpoint, by its host."""
JEV_WINDOW_TOKENS = 32_000
"""The context of one call. Workers AI states 32k; TypeSafe allows 32k for the state with one
question and 64k with all of them, so the whole call is kept under the smaller figure."""
JEV_MARGIN_TOKENS = 2_000
"""Left free for what the estimate misses: JSON syntax, escapes, the model's own framing."""
JEV_CHARS_PER_TOKEN = 1.5
"""Characters counted as one token. Deliberately low: Russian costs more tokens per character than
English, and Jev's tokenizer is not published."""
_JEV_QUESTION = (
    "Is the passage at `passages.{key}` relevant to `query`, meaning it contains information "
    "that answers, supports or contradicts it?"
)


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


def _require_confirmed(cfg: Config) -> None:
    if not remote.confirmed(cfg, "rerank"):
        raise ModelUnavailable(
            "the remote reranker is not confirmed for this provider, endpoint and model; "
            "run `grepogram models remote --rerank`"
        )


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
        _require_confirmed(cfg)
        self.name = models.rerank
        self._flavor: HttpFlavor = flavor
        self._client = remote.client(
            models.rerank_endpoint,
            models.rerank_api_key_env,
            models.rerank_auth,
            transport,
            guard=remote.consent_guard(cfg, "rerank"),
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


class JevReranker:
    """TypeSafe's Jev decision model, through TypeSafe's API or Cloudflare Workers AI.

    ``models.rerank_endpoint`` is the full URL the call is posted to, and its host picks the
    request style (:data:`JEV_HOSTS`). One :meth:`score` is one call with one ``noul`` (yes/no)
    question per text, and a text's score is the probability of yes. It is never split: scores of
    separate calls do not share a scale. The query and the texts go into ``state`` as data, the
    questions only point at them, and the texts share the characters that keep the call inside the
    context window (:func:`fit_to_budget`).

    Raises :class:`ModelUnavailable` for an endpoint that is not confirmed as configured now, whose
    host is not one of :data:`JEV_HOSTS`, or whose API key variable is not set; :meth:`score`
    raises :class:`~grepogram.remote.RemoteError`.
    """

    def __init__(self, cfg: Config, transport: "httpx.BaseTransport | None" = None) -> None:
        models = cfg.models
        _require_confirmed(cfg)
        style = JEV_HOSTS.get(urlsplit(models.rerank_endpoint).hostname or "")
        if style is None:
            raise ModelUnavailable(
                'the "jev" reranker takes a models.rerank_endpoint on one of these hosts: '
                + ", ".join(JEV_HOSTS)
            )
        self.name = models.rerank
        self._style = style
        self._client = remote.client(
            models.rerank_endpoint,
            models.rerank_api_key_env,
            models.rerank_auth,
            transport,
            guard=remote.consent_guard(cfg, "rerank"),
        )
        weakref.finalize(self, self._client.close)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        keys = [f"p{index}" for index in range(len(texts))]
        questions = {
            key: {"type": "noul", "instructions": _JEV_QUESTION.format(key=key)} for key in keys
        }
        passages = dict(zip(keys, self._fit(query, texts, questions), strict=True))
        inputs = {"state": {"query": query, "passages": passages}, "questions": questions}
        payload = (
            {"model": self.name, "input": inputs}
            if self._style == "cloudflare"
            else {"model": self.name, **inputs}
        )
        answer = remote.post_json(self._client, "", payload, budget=remote.QUERY_BUDGET)
        answers = self._answers(answer)
        if answers.keys() != questions.keys():
            raise self._failed(f"the answers do not match the {len(keys)} questions")
        return [self._probability(answers[key]) for key in keys]

    def _fit(self, query: str, texts: list[str], questions: object) -> list[str]:
        """``texts`` cut to the characters the window leaves beside the query and the questions."""
        fixed = len(query) + len(json.dumps(questions))
        room = int((JEV_WINDOW_TOKENS - JEV_MARGIN_TOKENS) * JEV_CHARS_PER_TOKEN) - fixed
        if room < len(texts):
            raise self._failed(f"the query and {len(texts)} questions leave no room for the texts")
        return fit_to_budget(texts, room)

    def _answers(self, answer: object) -> dict[str, object]:
        """The ``answers`` object, bare or inside Cloudflare's ``result`` envelope."""
        if self._style == "cloudflare" and isinstance(answer, dict) and "answers" not in answer:
            answer = answer.get("result") if answer.get("success") is not False else None
        answers = answer.get("answers") if isinstance(answer, dict) else None
        if not isinstance(answers, dict):
            raise self._failed("the answer holds no answers")
        return answers

    def _probability(self, answer: object) -> float:
        value = answer.get("noul") if isinstance(answer, dict) else None
        # NaN fails the range check too
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
            raise self._failed("a probability is missing or not between 0 and 1")
        return float(value)

    def _failed(self, reason: str) -> remote.RemoteError:
        """``reason`` is written here and holds counts only, never anything the server sent."""
        return remote.RemoteError(self._client.base_url.host, reason=reason)


def fit_to_budget(texts: list[str], budget: int) -> list[str]:
    """``texts`` cut to ``budget`` characters in all, the longest first and none dropped.

    Every text longer than one shared cap is cut to it, and the cap is the largest that fits: a
    short text stays whole and leaves its share to the long ones. ``budget`` must be at least one
    character per text.
    """
    left = budget
    for position, length in enumerate(sorted(map(len, texts))):
        cap = left // (len(texts) - position)
        if length > cap:
            return [text[:cap] for text in texts]
        left -= length
    return texts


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
        return JevReranker(cfg)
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
