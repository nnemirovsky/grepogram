"""What every model that runs somewhere else shares.

:mod:`grepogram.config` asks whether an endpoint's host is on this machine or on a network of the
user's own (:func:`is_private_host`). The remote models share the rest: an HTTP client that
carries the API key (:func:`client`), one call with retries inside a time budget
(:func:`request`, :func:`post_json`), errors that name the host and the status and nothing else,
and the fingerprint a confirmation is bound to (:func:`fingerprint`, :func:`confirmed`).

A confirmation can be withdrawn while a long pass runs, so the client of a model asks again before
every request that carries content (:func:`consent_guard`): the config is read from disk, and a
request it no longer covers is not sent (:class:`ConsentWithdrawn`).

A request body is message text and a response body may quote it, so neither ever reaches an
exception or the log, at any level. Redirects are not followed: one would send that text to a
host the user did not confirm.

This module imports nothing of grepogram's at module level, so the config can import it, and
imports ``httpx`` only when a client is built, so reading the config does not pay for it.
"""

from __future__ import annotations

import hashlib
import ipaddress
import itertools
import json
import logging
import os
import re
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

if TYPE_CHECKING:
    import httpx

    from grepogram.models import Config, RemoteAuth

log = logging.getLogger(__name__)

_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(network)
    for network in (
        "127.0.0.0/8",
        "::1/128",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "100.64.0.0/10",
    )
)
"""Loopback, RFC 1918 and the range Tailscale hands out."""
_SINGLE_LABEL = re.compile(r"[a-z0-9]([a-z0-9_-]*[a-z0-9])?")
_NUMERIC_HOST = re.compile(r"[0-9]+|0x[0-9a-f]*")
"""An IPv4 address written as one number: ``134744072`` is 8.8.8.8 to a resolver."""
_TAILNET_SUFFIX = ".ts.net"


def is_private_host(url: str) -> bool:
    """Whether ``url`` names a host that needs neither TLS nor a key to be trusted with text.

    That is a loopback, RFC 1918 or Tailscale (``100.64.0.0/10``) address, a ``*.ts.net`` name,
    or a single-label name such as ``localhost`` or a compose service. The name is judged as
    written and never resolved; anything else, an unparseable URL included, is public.
    """
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    if not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if host.endswith(_TAILNET_SUFFIX):
            return True
        return bool(_SINGLE_LABEL.fullmatch(host)) and not _NUMERIC_HOST.fullmatch(host)
    return any(address in network for network in _PRIVATE_NETWORKS)


type RemoteKind = Literal["embed", "rerank", "ocr"]
type AuthStyle = RemoteAuth | Literal["subscription-key"]
"""``subscription-key`` is Azure Document Intelligence's header, which no config key selects."""

CHARS_PER_TOKEN = 4
"""What a token is taken to hold when a text is cut for a remote model (:func:`text_limit`)."""
REFUSED_INPUT = frozenset({400, 413, 422})
"""What an endpoint answers when what was sent is the problem: invalid or too long."""
OCR_MODEL = "prebuilt-read"
"""The Document Intelligence model remote OCR runs; part of what its confirmation is bound to."""
FINGERPRINT_CHARS = 16
CONNECT_TIMEOUT_S = 5.0
TIMEOUT_S = 30.0
BACKOFF_S = 0.5
"""The wait before the first retry when the server names none; it doubles after that."""


class ModelUnavailable(Exception):
    """A model cannot be imported, loaded or used as configured; callers degrade without it."""


class RemoteError(Exception):
    """A call to a remote model failed. It carries the endpoint's host, the HTTP status when
    there was one, and a reason written here: never anything from a request or a response."""

    hint = "check the endpoint (`grepogram models status`) and try again"
    """What the user can do about it."""

    def __init__(
        self,
        host: str,
        status: int | None = None,
        reason: str = "",
        *,
        retry_after: float | None = None,
    ) -> None:
        self.host = host
        self.status = status
        self.retry_after = retry_after
        """The seconds a 429's ``Retry-After`` asked for, when it named any."""
        detail = [] if status is None else [f"HTTP {status}"]
        if reason:
            detail.append(reason)
        super().__init__(f"{host}: {', '.join(detail) or 'request failed'}")


class RemoteTimeout(RemoteError):
    """The endpoint took longer than the call allows; what was sent may be why."""


class RemoteBroken(RemoteError):
    """The endpoint took the request and broke off the connection; what was sent may be why."""


class RemoteMalformed(RemoteError):
    """A successful answer that cannot be used; what was sent may be why."""


class RemoteAuthError(RemoteError):
    """The endpoint refused the key (401 or 403); every further call would fail the same way."""

    hint = "check the key in the environment variable the model's api_key_env setting names"


class RemoteQuotaError(RemoteError):
    """The endpoint kept answering 429 for as long as the budget allowed."""

    hint = "wait for the endpoint's rate limit to reset or raise its quota"


class ConsentWithdrawn(RemoteError):
    """A request was not sent: the config on disk no longer confirms what would have gone."""

    def __init__(self, host: str, kind: RemoteKind, reason: str) -> None:
        super().__init__(host, reason=reason)
        self.hint = f"confirm it again with `grepogram models remote --{kind}`"


type Guard = Callable[[], None]
"""Raises :class:`ConsentWithdrawn` when the next request must not be sent."""


def may_be_input(exc: RemoteError) -> bool:
    """Whether a failure may be about what was sent, so that another text could still be taken.

    A refused key, a rate limit, a withdrawn confirmation, a redirect and a connection that was
    never made are not."""
    if isinstance(exc, RemoteAuthError | RemoteQuotaError | ConsentWithdrawn):
        return False
    if isinstance(exc, RemoteTimeout | RemoteBroken | RemoteMalformed):
        return True
    return exc.status is not None and exc.status >= 400


def explain(exc: RemoteError) -> str:
    """The failure and what to do about it, for a warning."""
    return f"{exc}; {exc.hint}"


@dataclass(frozen=True, slots=True)
class RequestBudget:
    """How hard :func:`request` tries: at most ``tries`` calls, ``seconds`` for all of them."""

    tries: int
    seconds: float
    input_tries: int | None = None
    """The tries of a failure :func:`may_be_input` accepts, when that is not ``tries``."""


QUERY_BUDGET = RequestBudget(tries=2, seconds=5.0)
"""Someone is waiting on a search, which has a fallback: give up fast."""
BACKGROUND_BUDGET = RequestBudget(tries=3, seconds=30.0)
"""The embedding pass and OCR."""


def text_limit(max_seq_length: int) -> int:
    """How many characters of one text a remote embedder or reranker gets: enough for what a
    local model would read of it (``models.max_seq_length`` tokens)."""
    return max_seq_length * CHARS_PER_TOKEN


_NOT_CONFIRMED: dict[RemoteKind, str] = {
    "embed": "the remote embedding model is not confirmed for this provider, endpoint and model, "
    "or for what it would be sent (search queries, each sync's messages)",
    "rerank": "the remote reranker is not confirmed for this provider, endpoint and model",
    "ocr": "remote OCR is not confirmed for this provider and endpoint",
}


def open_client(
    cfg: Config,
    kind: RemoteKind,
    owner: object,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
    """The one way a model gets its HTTP client: consent checked now, asked again before every
    request (:func:`consent_guard`), and the client closed once nothing holds ``owner``.

    Raises :class:`ModelUnavailable` for a model that is not confirmed as configured now, or
    whose key variable cannot be used.
    """
    if not confirmed(cfg, kind):
        raise ModelUnavailable(f"{_NOT_CONFIRMED[kind]}; run `grepogram models remote --{kind}`")
    current = settings(cfg, kind)
    built = client(
        current.endpoint,
        current.api_key_env,
        current.auth,
        transport,
        guard=consent_guard(cfg, kind),
        setting=current.key_setting,
    )
    # closed once nothing holds the model, so never under a call still using it
    weakref.finalize(owner, built.close)
    return built


def client(
    endpoint: str,
    api_key_env: str,
    auth: AuthStyle,
    transport: httpx.BaseTransport | None = None,
    *,
    guard: Guard,
    setting: str,
) -> httpx.Client:
    """An HTTP client for ``endpoint``, with the key of the environment variable ``api_key_env``.

    The variable is read here, when the model loads; an empty name means an endpoint that takes
    no key. Raises :class:`ModelUnavailable`, which names ``setting``, the config key holding the
    variable's name, and never what either holds: a key pasted into the setting by mistake would
    otherwise reach the log and the agent. A private host is called directly: a proxy from the
    environment is for the public internet, and would be handed the text of a plain ``http://``
    request.

    ``guard`` runs before every ``POST``, retries included: all content goes by ``POST``, while
    a ``GET`` only asks for the answer to what was already sent.
    """
    import httpx

    headers: dict[str, str] = {}
    if api_key_env:
        key = os.environ.get(api_key_env, "").strip()
        if not key:
            raise ModelUnavailable(f"the environment variable named by {setting} is not set")
        if not (key.isascii() and key.isprintable()):
            # httpx would refuse it too, in an error that quotes the whole header
            raise ModelUnavailable(
                f"the environment variable named by {setting} holds characters "
                "a header cannot carry"
            )
        if auth == "bearer":
            headers["Authorization"] = f"Bearer {key}"
        elif auth == "api-key":
            headers["api-key"] = key
        else:
            headers["Ocp-Apim-Subscription-Key"] = key

    def before_send(request: httpx.Request) -> None:
        if request.method == "POST":
            guard()

    try:
        return httpx.Client(
            base_url=endpoint,
            headers=headers,
            timeout=httpx.Timeout(TIMEOUT_S, connect=CONNECT_TIMEOUT_S),
            follow_redirects=False,
            trust_env=not is_private_host(endpoint),
            transport=transport,
            event_hooks={"request": [before_send]},
        )
    except Exception as exc:
        # the message of a bad proxy setting may quote the proxy's credentials
        raise ModelUnavailable(
            f"cannot set up an HTTP client for the endpoint ({type(exc).__name__})"
        ) from None


def request(
    client: httpx.Client,
    method: str,
    path: str,
    *,
    budget: RequestBudget,
    json: object = None,
) -> httpx.Response:
    """One call to ``path`` under the client's endpoint (``""`` is the endpoint itself). A full
    URL, as an answer may name one to call next, is taken only on the endpoint's own origin: the
    client sends its key with every request.

    A 429, a 5xx and a failure to reach the host are retried within ``budget``, after the
    ``Retry-After`` the server names; when that wait does not fit what is left, the failure is
    raised at once. Returns a 2xx response, else raises :class:`RemoteAuthError`,
    :class:`RemoteQuotaError` or :class:`RemoteError`, which is :class:`RemoteBroken` when an
    attempt was broken off and a retry then could not connect. The response's ``took`` extension
    is how long the answered attempt took, the waits and tries before it left out.
    """
    import httpx

    host = client.base_url.host
    if "://" in path:
        url = _same_origin(client.base_url, path)
    else:
        url = str(client.base_url).rstrip("/")
        if path:
            url = f"{url}/{path.lstrip('/')}"
    deadline = time.monotonic() + budget.seconds
    remaining = budget.seconds
    attempt = 0
    broke_off = False
    while True:
        attempt += 1
        wait: float | None = None
        retryable = True
        sent = time.monotonic()
        try:
            with client.stream(
                method,
                url,
                json=json,
                timeout=httpx.Timeout(remaining, connect=min(remaining, CONNECT_TIMEOUT_S)),
            ) as response:
                if response.is_success:
                    whole = _whole(response, host, deadline)
                    whole.extensions["took"] = time.monotonic() - sent
                    return whole
        except httpx.RequestError as exc:
            slow = isinstance(exc, httpx.ReadTimeout | httpx.WriteTimeout)
            broken = isinstance(exc, httpx.ReadError | httpx.WriteError | httpx.RemoteProtocolError)
            # no connection after a broken one: the server may have died on the request
            broke_off = broke_off or broken
            unreachable = isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout)
            kind = RemoteError
            if slow:
                kind = RemoteTimeout
            elif broken or (broke_off and unreachable):
                kind = RemoteBroken
            error = kind(host, reason=type(exc).__name__)
            retryable = isinstance(exc, httpx.TransportError)
        else:
            status = response.status_code
            if status in (401, 403):
                raise RemoteAuthError(host, status, "the key was refused")
            wait = retry_after(response.headers.get("Retry-After"))
            if status == 429:
                error = RemoteQuotaError(host, status, "rate or quota limit", retry_after=wait)
            elif response.is_redirect:
                raise RemoteError(host, status, "redirect not followed")
            else:
                error = RemoteError(host, status)
                retryable = status >= 500
        tries = budget.tries
        if budget.input_tries is not None and may_be_input(error):
            tries = budget.input_tries
        if not retryable or attempt >= tries:
            raise error
        if wait is None:
            wait = BACKOFF_S * 2 ** (attempt - 1)
        if wait >= deadline - time.monotonic():
            raise error
        log.debug("retrying after %s (attempt %d, waiting %.1f s)", error, attempt, wait)
        time.sleep(wait)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise error


def _whole(response: httpx.Response, host: str, deadline: float) -> httpx.Response:
    """``response`` with its body read, or :class:`RemoteError` when it still comes at ``deadline``.

    httpx's timeout is for each read, so a body that trickles in would never run into it.
    """
    import httpx

    body = bytearray()
    for chunk in response.iter_bytes():
        if body and time.monotonic() >= deadline:
            raise RemoteTimeout(host, response.status_code, "the answer took too long")
        body += chunk
    # what iter_bytes decoded must not be decoded again
    headers = [(k, v) for k, v in response.headers.multi_items() if k != "content-encoding"]
    return httpx.Response(response.status_code, headers=headers, content=bytes(body))


def post_json(client: httpx.Client, path: str, payload: object, *, budget: RequestBudget) -> Any:
    """:func:`request` as a ``POST`` of ``payload``, returning the decoded JSON answer."""
    return decode(client, request(client, "POST", path, budget=budget, json=payload))


def decode(client: httpx.Client, response: httpx.Response) -> Any:
    """The JSON of ``response``; :class:`RemoteError` when it is not JSON."""
    try:
        return response.json()
    except (ValueError, RecursionError):
        # not chained: a decoding error keeps the whole body
        raise RemoteMalformed(
            client.base_url.host, response.status_code, "the answer is not JSON"
        ) from None


def malformed(client: httpx.Client, reason: str, status: int | None = None) -> RemoteMalformed:
    """The error for an answer of the wrong shape. ``reason`` is written here and holds counts
    only, never anything the server sent."""
    return RemoteMalformed(client.base_url.host, status, reason)


def by_index(client: httpx.Client, items: object, count: int, noun: str) -> list[dict[str, Any]]:
    """The answers of ``items``, one per input, in the order of the inputs by their ``index``."""
    if not isinstance(items, list):
        raise malformed(client, f"the answer holds no list of {noun}s")
    if len(items) != count:
        raise malformed(client, f"{len(items)} {noun}s for {count} texts")
    found: dict[int, dict[str, Any]] = {}
    for item in items:
        index = item.get("index") if isinstance(item, dict) else None
        if type(index) is not int or not 0 <= index < count or index in found:
            raise malformed(client, f"a {noun}'s index is missing, repeated or out of range")
        found[index] = item
    return [found[index] for index in range(count)]


def _same_origin(base: httpx.URL, url: str) -> str:
    """``url`` when its scheme, host and port are ``base``'s, else :class:`RemoteError`."""
    import httpx

    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        raise RemoteError(base.host, reason="the answer names an unreadable URL") from None
    origin = (parsed.scheme, parsed.host, parsed.port)
    if origin != (base.scheme, base.host, base.port) or parsed.userinfo:
        raise RemoteError(base.host, reason="the answer points at another origin")
    return str(parsed)


def retry_after(value: str | None) -> float | None:
    """Seconds a ``Retry-After`` header asks for, written as a number or a date."""
    if value is None:
        return None
    value = value.strip()
    if value.isascii() and value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value).timestamp()
    except (ValueError, OverflowError):
        return None
    return max(0.0, when - time.time())


@dataclass(frozen=True, slots=True)
class RemoteSettings:
    """What the config says about one kind of model, the remote one or not."""

    provider: str
    endpoint: str
    model: str
    consent: str
    api_key_env: str
    auth: AuthStyle
    key_setting: str
    """The config key that names the key's variable."""


def settings(cfg: Config, kind: RemoteKind) -> RemoteSettings:
    models, media = cfg.models, cfg.media
    if kind == "embed":
        return RemoteSettings(
            models.embed_provider,
            models.embed_endpoint,
            models.embed,
            models.embed_consent,
            models.embed_api_key_env,
            models.embed_auth,
            "models.embed_api_key_env",
        )
    if kind == "rerank":
        return RemoteSettings(
            models.rerank_provider,
            models.rerank_endpoint,
            models.rerank,
            models.rerank_consent,
            models.rerank_api_key_env,
            models.rerank_auth,
            "models.rerank_api_key_env",
        )
    return RemoteSettings(
        media.ocr_provider,
        media.ocr_endpoint,
        OCR_MODEL,
        media.ocr_consent,
        media.ocr_api_key_env,
        "subscription-key",
        "media.ocr_api_key_env",
    )


def fingerprint(
    kind: RemoteKind, provider: str, endpoint: str, model: str, withheld: tuple[str, ...] = ()
) -> str:
    """What a confirmation is bound to: the kind, the provider, the endpoint URL and the model,
    and for an embedder what the config keeps from it (:func:`withheld_from`)."""
    text = json.dumps([kind, provider, _normalized_url(endpoint), model, *withheld])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:FINGERPRINT_CHARS]


def confirmed(cfg: Config, kind: RemoteKind) -> bool:
    """Whether the ``kind`` model is remote and confirmed exactly as it is configured now."""
    current = settings(cfg, kind)
    if current.provider == "local":
        return False
    identity = (kind, current.provider, current.endpoint, current.model)
    return _covers(current.consent, identity, withheld_from(cfg, kind))


def _covers(
    consent: str, identity: tuple[RemoteKind, str, str, str], withheld: tuple[str, ...]
) -> bool:
    """Whether ``consent`` confirms sending what a config that keeps ``withheld`` back sends: a
    confirmation of more holds for less, never the other way round."""
    return any(
        consent == fingerprint(*identity, confirmed_without)
        for size in range(len(withheld) + 1)
        for confirmed_without in itertools.combinations(withheld, size)
    )


def withheld_from(cfg: Config, kind: RemoteKind) -> tuple[str, ...]:
    """What of the full send a ``kind`` model does not get as configured: search queries with a
    local query embedder, and each sync's units when the query embedder embeds them."""
    if kind != "embed":
        return ()
    models = cfg.models
    return (
        *(("queries",) if models.query_provider == "local" else ()),
        *(("sync",) if models.sync_embedder == "query" else ()),
    )


def consent_value(cfg: Config, kind: RemoteKind) -> str:
    """The fingerprint a confirmation of ``kind`` as configured records."""
    current = settings(cfg, kind)
    return fingerprint(
        kind, current.provider, current.endpoint, current.model, withheld_from(cfg, kind)
    )


def consent_guard(cfg: Config, kind: RemoteKind) -> Guard:
    """What the client of a ``kind`` model loaded from ``cfg`` asks before it sends content.

    The config is read again from :attr:`~grepogram.models.Config.path`, without
    :class:`~grepogram.config.ConfigLock` (a save replaces the file in one step). The provider,
    endpoint and model there must still be the loaded ones, and the confirmation there must
    cover what ``cfg`` sends. A file that cannot be read or parsed stops too, because consent
    cannot be shown. A config built in memory has no file and nothing to withdraw.
    """
    path = cfg.path
    loaded = settings(cfg, kind)
    withheld = withheld_from(cfg, kind)
    identity = (kind, loaded.provider, loaded.endpoint, loaded.model)

    def check() -> None:
        if path is None:
            return
        # not at module level: the config imports this module
        from grepogram import config

        host = urlsplit(loaded.endpoint).hostname or ""
        try:
            current = config.load_file(path)
            now = settings(current, kind)
            unchanged = fingerprint(kind, now.provider, now.endpoint, now.model) == fingerprint(
                *identity
            )
        except Exception:
            # not chained: the error may quote the file
            raise ConsentWithdrawn(
                host, kind, "the config cannot be read, so the confirmation cannot be shown"
            ) from None
        if not (unchanged and _covers(now.consent, identity, withheld)):
            raise ConsentWithdrawn(
                host, kind, "the confirmation was withdrawn or the model's settings changed"
            )

    return check


def _normalized_url(url: str) -> str:
    """Scheme, host, port and path: lower-cased where case means nothing, without a default port,
    a trailing slash, a query string or a fragment."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    port = parts.port
    if port is not None and port != {"http": 80, "https": 443}.get(parts.scheme):
        host = f"{host}:{port}"
    return f"{parts.scheme}://{host}{parts.path.rstrip('/')}"
