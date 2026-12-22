"""Dense embeddings: the :class:`Embedder` protocol, a deterministic fake and ``bge-m3``.

The dense side of search turns every unit and every query into one vector, and everything that
consumes those vectors (the ``unit_vec`` table, KNN, the hybrid ranking) only needs the three
things the protocol names: a ``name`` that identifies the embedding space (a vector from one
model is meaningless next to a vector from another, so ``meta.embed_model`` is compared against
it before anything is embedded), a ``dim`` the vector table is created for, and the two
``embed`` calls.

:class:`BgeM3Embedder` runs ``BAAI/bge-m3`` through sentence-transformers on the Mac GPU. The
import is lazy and every failure to import or load — the ``dense`` extra not installed, no
network for the first download, a broken cache — becomes :class:`ModelUnavailable`, so callers
degrade to lexical search with a warning instead of crashing; nothing in this module touches
torch at import time, which is what keeps the MCP server and the CLI usable without the extra.
The load itself goes through :func:`load_cached_first`, which keeps a cached model off the
network entirely and downloads only when the cache has nothing — see its docstring for why.

:class:`OpenAIEmbedder` is ``embed_provider = "openai"``: any OpenAI-compatible ``/embeddings``
endpoint, through :mod:`grepogram.remote`. It loads only once ``grepogram models remote`` has
confirmed it, and loading it touches no network.

The embedder above is the **bulk** one (:func:`load_embedder`). ``query_provider = "local"`` adds a
**query** embedder, the same model on this machine (:func:`load_query_embedder`, optionally ONNX on
the CPU), and ``sync_embedder`` says which of the two embeds what a sync adds
(:func:`load_sync_embedder`). A query embedder that is not the bulk one is a :class:`QueryEmbedder`,
which the dense index trusts only after :func:`grepogram.index.check_query_parity`.

:class:`FakeEmbedder` is what ``GREPOGRAM_FAKE_MODELS=1`` selects for tests and CI: a hashed
bag of stems with a tiny built-in Russian/English lexicon, so texts that share words (or a
lexicon pair such as ``ВНЖ`` / ``residence permit``) land close and everything else does not,
deterministically and without a model download.
"""

import hashlib
import importlib
import logging
import math
import threading
import weakref
from collections.abc import Callable, Hashable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from grepogram import remote
from grepogram.models import Config, ModelsCfg
from grepogram.paths import env_flag
from grepogram.remote import ModelUnavailable as ModelUnavailable
from grepogram.stem import stem_token, tokenize

if TYPE_CHECKING:
    import httpx

log = logging.getLogger(__name__)

FAKE_MODELS_ENV = "GREPOGRAM_FAKE_MODELS"
HF_OFFLINE_ENV = "HF_HUB_OFFLINE"
NOT_CACHED_ERRORS = frozenset(
    {"LocalEntryNotFoundError", "IncompleteSnapshotError", "OfflineModeIsEnabled"}
)
ONNX_DEFAULT_FILE = "onnx/model.onnx"
ONNX_PROVIDER = "CPUExecutionProvider"
ONNX_ROOT_PATTERNS = ("*.json", "*.txt", "*.model")
"""The configs and the tokenizer beside an ONNX file at the repository root."""
FAKE_NAME = "fake"
FAKE_DIM = 256
DEFAULT_MAX_SEQ_LENGTH = ModelsCfg().max_seq_length
"""The shipped ``models.max_seq_length``; the one literal lives on :class:`ModelsCfg`."""
BATCH_SIZE = 32
AUTO_DEVICE = "auto"
FAKE_LEXICON: Mapping[str, str] = {
    "внж": "residence",
    "residence": "residence",
    "permit": "residence",
    "residencia": "residence",
    "банк": "bank",
    "bank": "bank",
    "счёт": "account",
    "account": "account",
    "виза": "visa",
    "visa": "visa",
    "симка": "sim",
    "сим": "sim",
    "sim": "sim",
}

_cpu_warned = False


@runtime_checkable
class Embedder(Protocol):
    """What the dense index and hybrid search need from an embedding model."""

    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FakeEmbedder:
    """Deterministic hashed bag-of-stems vectors for tests and CI.

    Every token of a text is stemmed like the lexical index stems it, mapped through the
    lexicon (so ``ВНЖ`` and ``residence permit`` become one feature), and hashed to a bucket
    and a sign; the vector is the signed feature counts, L2-normalized. Pure digits and
    one-letter tokens are skipped because every unit line starts with a ``[YYYY-MM-DD HH:MM]``
    stamp that would otherwise dominate the vector. An empty text is the zero vector.
    """

    name = FAKE_NAME

    def __init__(self, dim: int = FAKE_DIM, lexicon: Mapping[str, str] | None = None) -> None:
        if dim < 1:
            raise ValueError(f"embedding dimension must be positive, got {dim}")
        self.dim = dim
        source = FAKE_LEXICON if lexicon is None else lexicon
        self.lexicon = {stem_token(key.lower()): value for key, value in source.items()}

    def features(self, text: str) -> list[str]:
        """The hashed features of ``text``: stems mapped through the lexicon, stamps dropped."""
        out: list[str] = []
        for token in tokenize(text):
            if token.isdigit() or len(token) < 2:
                continue
            stem = stem_token(token)
            out.append(self.lexicon.get(stem, stem))
        return out

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for feature in self.features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dim] += 1.0 if digest[4] & 1 else -1.0
        return normalize(vector)


class BgeM3Embedder:
    """``BAAI/bge-m3`` (or any sentence-transformers model) on ``mps`` or the CPU.

    The model is loaded eagerly so that a missing extra, a failed download or a broken cache
    surfaces as :class:`ModelUnavailable` right here, where the caller can degrade. On ``mps``
    the weights are halved to fp16; the text is truncated at ``max_seq_length`` tokens
    (``models.max_seq_length``, 512 by default), so a unit longer than that is embedded only up
    to it while the FTS tables still hold it whole. ``units.window_max_chars`` is a ceiling on a
    window's text, so the shipped 1500 characters fit inside the shipped 512 tokens; raise one
    and the other needs raising with it (see the README). Encoding is serialized with a lock
    because the MCP server may call it from several threads.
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
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ModelUnavailable(
                f"sentence-transformers is not installed ({exc}); install the dense extra"
            ) from exc
        self.device = resolve_device(device)
        try:
            model = load_cached_first(
                lambda local: SentenceTransformer(
                    model_id, device=self.device, local_files_only=local
                ),
                f"embedding model {model_id!r}",
            )
            if self.device == "mps":
                model.half()
        except Exception as exc:
            raise ModelUnavailable(f"cannot load embedding model {model_id!r}: {exc}") from exc
        model.max_seq_length = max_seq_length
        dim = embedding_dimension(model)
        if not dim:
            raise ModelUnavailable(f"embedding model {model_id!r} reports no embedding dimension")
        self.dim = dim
        self._model = model
        self._lock = threading.Lock()
        log.info(
            "embedding model %s loaded on %s (dim %d, %d tokens)",
            model_id,
            self.device,
            dim,
            max_seq_length,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            raw: Any = self._model.encode(
                texts,
                batch_size=BATCH_SIZE,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return as_rows(raw)

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


class OpenAIEmbedder:
    """An OpenAI-compatible ``/embeddings`` endpoint serving the configured model.

    ``name`` is ``models.embed``, the identity of the vector space, and ``dim`` is
    ``models.embed_dim``, so nothing is asked of the endpoint before there is text to embed.
    Raises :class:`ModelUnavailable` for an endpoint that is not confirmed as configured now,
    a missing width or an API key variable that is not set. :meth:`embed` and
    :meth:`embed_query` raise :class:`~grepogram.remote.RemoteError`. A call is split into requests
    of at most ``models.embed_batch`` texts (:attr:`batch`), which servers cap, each with its own
    retry budget; one that fails fails the whole call.
    """

    def __init__(self, cfg: Config, transport: "httpx.BaseTransport | None" = None) -> None:
        models = cfg.models
        if not remote.confirmed(cfg, "embed"):
            raise ModelUnavailable(
                "the remote embedding model is not confirmed for this provider, endpoint and "
                "model; run `grepogram models remote --embed`"
            )
        if models.embed_dim < 1:
            raise ModelUnavailable("a remote embedding model needs models.embed_dim above 0")
        self.name = models.embed
        self.dim = models.embed_dim
        self.batch = models.embed_batch
        self._send_dimensions = models.embed_send_dimensions
        self._client = remote.client(
            models.embed_endpoint,
            models.embed_api_key_env,
            models.embed_auth,
            transport,
            guard=remote.consent_guard(cfg, "embed"),
        )
        # closed once nothing holds the embedder, so never under a call still using it
        weakref.finalize(self, self._client.close)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch):
            chunk = texts[start : start + self.batch]
            vectors += self._request(chunk, remote.BACKGROUND_BUDGET)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._request([text], remote.QUERY_BUDGET)[0]

    def _request(self, texts: list[str], budget: remote.Budget) -> list[list[float]]:
        payload: dict[str, object] = {"model": self.name, "input": texts}
        if self._send_dimensions:
            payload["dimensions"] = self.dim
        answer = remote.post_json(self._client, "embeddings", payload, budget=budget)
        return self._vectors(answer, len(texts))

    def _vectors(self, answer: object, count: int) -> list[list[float]]:
        """The normalised vectors of ``answer`` in the order of the texts, by their ``index``."""
        data = answer.get("data") if isinstance(answer, dict) else None
        if not isinstance(data, list):
            raise self._malformed("the answer holds no list of vectors")
        if len(data) != count:
            raise self._malformed(f"{len(data)} vectors for {count} texts")
        rows: dict[int, list[float]] = {}
        for item in data:
            index = item.get("index") if isinstance(item, dict) else None
            if type(index) is not int or not 0 <= index < count or index in rows:
                raise self._malformed("a vector's index is missing, repeated or out of range")
            rows[index] = self._vector(item.get("embedding"))
        return [rows[index] for index in range(count)]

    def _vector(self, raw: object) -> list[float]:
        if not isinstance(raw, list) or any(type(value) not in (int, float) for value in raw):
            raise self._malformed("a vector is not a list of numbers")
        if len(raw) != self.dim:
            raise self._malformed(f"a vector of width {len(raw)}, expected {self.dim}")
        try:
            vector = [float(value) for value in raw]
        except OverflowError:
            vector = [math.inf]
        # the sum of squares is what normalising divides by, so it has to be finite too
        if not math.isfinite(sum(value * value for value in vector)):
            raise self._malformed("a vector holds a value that is not finite")
        return normalize(vector)

    def _malformed(self, reason: str) -> remote.RemoteError:
        """``reason`` is written here and holds counts only, never anything the server sent."""
        return remote.RemoteError(self._client.base_url.host, reason=reason)


class OnnxEmbedder:
    """The ``model_id`` model as an ONNX file, on the CPU through ONNX Runtime.

    Run directly rather than through sentence-transformers' ``onnx`` backend, whose Optimum
    dependency holds ``transformers`` below 5. The tokenizer is read from the directory of the
    ONNX file. A ``sentence_embedding`` output is the vector; otherwise the first token of the
    first output is, which is CLS pooling, what ``bge-m3`` uses. A model that pools another way
    fails the parity check.
    """

    def __init__(
        self, model_id: str, onnx_file: str, max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH
    ) -> None:
        self.name = model_id
        self.max_seq_length = max_seq_length
        try:
            runtime = importlib.import_module("onnxruntime")
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise ModelUnavailable(
                f"the ONNX backend is not installed ({exc}); install the onnx extra"
            ) from exc

        def load(local: bool) -> tuple[Any, Any]:
            path = onnx_location(model_id, onnx_file, local)
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                str(path.parent), local_files_only=True
            )
            session = runtime.InferenceSession(str(path), providers=[ONNX_PROVIDER])
            return tokenizer, session

        try:
            self._tokenizer, self._session = load_cached_first(load, f"ONNX model {model_id!r}")
            self._inputs = {node.name for node in self._session.get_inputs()}
            outputs = [node.name for node in self._session.get_outputs()]
            self._output = "sentence_embedding" if "sentence_embedding" in outputs else outputs[0]
            self._lock = threading.Lock()
            self.dim = len(self._encode(["."])[0])
        except ModelUnavailable:
            raise
        except Exception as exc:
            raise ModelUnavailable(f"cannot load ONNX model {model_id!r}: {exc}") from exc
        log.info("ONNX model %s loaded on the CPU (dim %d)", model_id, self.dim)

    def embed(self, texts: list[str]) -> list[list[float]]:
        rows: list[list[float]] = []
        with self._lock:
            for start in range(0, len(texts), BATCH_SIZE):
                rows += self._encode(texts[start : start + BATCH_SIZE])
        return rows

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="np",
        )
        feed = {name: value for name, value in encoded.items() if name in self._inputs}
        output = self._session.run([self._output], feed)[0]
        if output.ndim == 3:
            output = output[:, 0]
        return [normalize(row) for row in as_rows(output)]


class QueryEmbedder:
    """A local copy of the bulk embedder's model, answering queries (and, with
    ``sync_embedder = "query"``, embedding what a sync adds).

    Its type is what tells :mod:`grepogram.index` to run the parity check before trusting it.
    ``settings`` is everything the outcome of that check depends on (:func:`parity_settings`), and
    ``sample_chars`` the longest stored unit neither side truncates.
    """

    def __init__(self, inner: Embedder, settings: tuple[object, ...], sample_chars: int) -> None:
        self.inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self.settings = settings
        self.sample_chars = sample_chars

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(text)


def query_is_bulk(models: ModelsCfg) -> bool:
    """Whether the query embedder is the bulk one: asked for, or configured to be the very same
    local torch model."""
    return models.query_provider == "same" or (
        models.embed_provider == "local" and models.local_backend == "torch"
    )


def load_query_embedder(cfg: Config) -> Embedder:
    """What embeds a search query: the bulk embedder, or a :class:`QueryEmbedder` on this machine.

    Never a remote model when ``query_provider = "local"``. Raises :class:`ModelUnavailable`.
    """
    models = cfg.models
    if query_is_bulk(models):
        return load_embedder(cfg)
    inner: Embedder
    if fake_models_enabled():
        inner = FakeEmbedder()
    elif models.local_backend == "onnx":
        inner = OnnxEmbedder(models.embed, models.onnx_file, models.max_seq_length)
    else:
        inner = BgeM3Embedder(models.embed, models.device, models.max_seq_length)
    # a token holds at least a character, so this many characters fit on either side
    return QueryEmbedder(inner, parity_settings(cfg), models.max_seq_length)


def load_sync_embedder(cfg: Config) -> Embedder:
    """What embeds the units a sync or an import adds, as ``sync_embedder`` says."""
    if cfg.models.sync_embedder == "query":
        return load_query_embedder(cfg)
    return load_embedder(cfg)


def parity_settings(cfg: Config) -> tuple[object, ...]:
    """The query-side and bulk-side settings a parity result holds for. An ONNX file named by an
    absolute path counts with its size and time, so re-quantizing it in place checks again."""
    models = cfg.models
    stamp: tuple[int, int] | None = None
    path = Path(models.onnx_file).expanduser()
    if models.local_backend == "onnx" and path.is_absolute():
        try:
            stat = path.stat()
        except OSError:
            pass
        else:
            stamp = (stat.st_size, stat.st_mtime_ns)
    return (
        models.embed,
        models.device,
        models.max_seq_length,
        models.local_backend,
        models.onnx_file,
        stamp,
        models.embed_provider,
        models.embed_endpoint,
        models.embed_dim,
        models.embed_send_dimensions,
    )


def query_embedder_key(cfg: Config) -> Hashable:
    """:func:`embedder_key` for :func:`load_query_embedder` when it is not the bulk embedder."""
    return parity_settings(cfg)


def onnx_location(model_id: str, onnx_file: str, local: bool) -> Path:
    """The ONNX file to load, its tokenizer beside it.

    An absolute ``onnx_file`` is the user's own copy, a quantized one made outside the Hugging
    Face cache that still counts as ``model_id``. A relative one, :data:`ONNX_DEFAULT_FILE` when
    empty, is a file of the ``model_id`` repository (or directory), fetched like any model.
    """
    path = Path(onnx_file or ONNX_DEFAULT_FILE).expanduser()
    if path.is_absolute():
        if not path.is_file():
            raise ModelUnavailable(f"models.onnx_file {onnx_file!r} is not a file")
        return path
    name = path.as_posix()
    root = Path(model_id).expanduser()
    downloadable = not root.is_dir()
    if downloadable:
        try:
            hub = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise ModelUnavailable(
                f"the ONNX backend is not installed ({exc}); install the onnx extra"
            ) from exc
        folder = path.parent.as_posix()
        patterns = [*ONNX_ROOT_PATTERNS, name, f"{name}_data"] if folder == "." else [f"{folder}/*"]
        root = Path(
            hub.snapshot_download(model_id, local_files_only=local, allow_patterns=patterns)
        )
    if not (root / name).is_file():
        # a partial snapshot, say the torch weights alone, is worth one try with the network
        error = LocalEntryNotFoundError if downloadable and local else ModelUnavailable
        raise error(f"{model_id!r} has no file {name!r}")
    return root / name


class LocalEntryNotFoundError(Exception):
    """Named like huggingface_hub's, so :func:`not_cached` retries the load with the network."""


def load_embedder(cfg: Config) -> Embedder:
    """The configured bulk embedder, or the fake when ``GREPOGRAM_FAKE_MODELS`` is set.

    ``models.embed_provider`` picks the local model or the remote endpoint. Raises
    :class:`ModelUnavailable` when the model cannot be imported, loaded or used as configured.
    """
    if fake_models_enabled():
        return FakeEmbedder()
    if cfg.models.embed_provider == "openai":
        return OpenAIEmbedder(cfg)
    return BgeM3Embedder(cfg.models.embed, cfg.models.device, cfg.models.max_seq_length)


def embedder_key(cfg: Config) -> Hashable:
    """Every setting :func:`load_embedder` reads: a model or a failure cached under one value
    is stale under another."""
    models = cfg.models
    return (
        models.embed,
        models.device,
        models.max_seq_length,
        models.embed_provider,
        models.embed_endpoint,
        models.embed_api_key_env,
        models.embed_auth,
        models.embed_dim,
        models.embed_send_dimensions,
        models.embed_batch,
        models.embed_consent,
        models.query_provider,
        models.sync_embedder,
    )


def fake_models_enabled() -> bool:
    """True when ``GREPOGRAM_FAKE_MODELS`` is ``1``, ``true``, ``yes`` or ``on``."""
    return env_flag(FAKE_MODELS_ENV)


def resolve_device(device: str) -> str:
    """Turn the configured device into a torch device name.

    ``auto`` picks ``mps`` when Metal is available and falls back to the CPU with a warning
    logged once per process; any other value is passed through for torch to validate.
    """
    global _cpu_warned
    if device != AUTO_DEVICE:
        return device
    try:
        import torch
    except ImportError as exc:
        raise ModelUnavailable(f"torch is not installed ({exc}); install the dense extra") from exc
    if torch.backends.mps.is_available():
        return "mps"
    if not _cpu_warned:
        _cpu_warned = True
        log.warning("MPS is not available; models run on the CPU, which is much slower")
    return "cpu"


def load_cached_first[T](load: Callable[[bool], T], what: str) -> T:
    """``load(local_files_only)``, from the local cache first and from the hub only if it must.

    sentence-transformers asks huggingface.co whether each file of the model is still current
    even when the cache already holds every one of them, and that round trip is paid by every
    process that loads a model — every ``search``, every ``sync``. It costs seconds on a good
    connection and minutes where outbound connections are held open rather than refused (a
    firewall prompt nobody answers, a captive portal). So the load runs with
    ``local_files_only=True`` first, and only a failure that says the files are *not cached*
    (:func:`not_cached`) is retried with the network — the first run and nothing else. That
    retry is logged at INFO, so a first download reads as a download rather than a hang.

    ``HF_HUB_OFFLINE`` set is the user saying no network at all: the first failure is then the
    answer, and the caller turns it into :class:`ModelUnavailable` as before.
    """
    try:
        return load(True)
    except Exception as exc:
        if env_flag(HF_OFFLINE_ENV) or not not_cached(exc):
            raise
    log.info("%s is not in the Hugging Face cache yet; downloading it", what)
    return load(False)


def not_cached(exc: BaseException) -> bool:
    """Whether a ``local_files_only`` load failed only because the model is not in the cache.

    huggingface_hub raises ``LocalEntryNotFoundError`` for that, but transformers re-raises it
    as a plain ``OSError`` whose message talks about the connection, so what identifies the
    cause is the chain of ``__cause__`` / ``__context__`` below it — walked defensively, since
    a chain may loop. The match is on the class name because huggingface_hub belongs to the
    ``dense`` extra alone, and this module imports nothing that the extra brings.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ in NOT_CACHED_ERRORS:
            return True
        current = current.__cause__ or current.__context__
    return False


def normalize(vector: list[float]) -> list[float]:
    """L2-normalize ``vector``; the zero vector stays zero."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return vector
    return [x / norm for x in vector]


def embedding_dimension(model: Any) -> int | None:
    """The model's output width; sentence-transformers 6 renamed the getter, older ones lack it."""
    getter = getattr(model, "get_embedding_dimension", None)
    if getter is None:
        getter = model.get_sentence_embedding_dimension
    dim = getter()
    return int(dim) if dim else None


def as_rows(raw: Any) -> list[list[float]]:
    """Plain Python rows from whatever ``encode`` returned (an ndarray, a tensor or lists)."""
    rows = raw.tolist() if hasattr(raw, "tolist") else raw
    return [[float(value) for value in row] for row in rows]
