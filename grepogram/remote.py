"""What every model that runs somewhere else shares.

:mod:`grepogram.config` asks whether an endpoint's host is on this machine or on a network of the
user's own (:func:`is_private_host`). The remote models share the rest: an HTTP client that
carries the API key (:func:`client`), one call with retries inside a time budget
(:func:`request`, :func:`post_json`), errors that name the host and the status and nothing else,
and the fingerprint a confirmation is bound to (:func:`fingerprint`, :func:`confirmed`).

A request body is message text and a response body may quote it, so neither ever reaches an
exception or the log, at any level. Redirects are not followed: one would send that text to a
host the user did not confirm.

This module imports nothing of grepogram's at run time, so the config can import it, and imports
``httpx`` only when a client is built, so reading the config does not pay for it.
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

    def __init__(self, host: str, status: int | None = None, reason: str = "") -> None:
        self.host = host
        self.status = status
        detail = [] if status is None else [f"HTTP {status}"]
        if reason:
            detail.append(reason)
        super().__init__(f"{host}: {', '.join(detail) or 'request failed'}")


class RemoteAuthError(RemoteError):
    """The endpoint refused the key (401 or 403); every further call would fail the same way."""

    hint = "check the key in the environment variable the model's api_key_env setting names"


class RemoteQuotaError(RemoteError):
    """The endpoint kept answering 429 for as long as the budget allowed."""

    hint = "wait for the endpoint's rate limit to reset or raise its quota"


def explain(exc: RemoteError) -> str:
    """The failure and what to do about it, for a warning."""
    return f"{exc}; {exc.hint}"


@dataclass(frozen=True, slots=True)
class Budget:
    """How hard :func:`request` tries: at most ``tries`` calls, ``seconds`` for all of them."""

    tries: int
    seconds: float


QUERY_BUDGET = Budget(tries=2, seconds=5.0)
"""Someone is waiting on a search, which has a fallback: give up fast."""
BACKGROUND_BUDGET = Budget(tries=3, seconds=30.0)
"""The embedding pass and OCR."""


def client(
    endpoint: str,
    api_key_env: str,
    auth: AuthStyle,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
    """An HTTP client for ``endpoint``, with the key of the environment variable ``api_key_env``.

    The variable is read here, when the model loads; an empty name means an endpoint that takes
    no key. Raises :class:`ModelUnavailable`, which names the variable and never its value. A
    private host is called directly: a proxy from the environment is for the public internet,
    and would be handed the text of a plain ``http://`` request.
    """
    import httpx

    headers: dict[str, str] = {}
    if api_key_env:
        key = os.environ.get(api_key_env, "").strip()
        if not key:
            raise ModelUnavailable(f"the environment variable {api_key_env} is not set")
        if not (key.isascii() and key.isprintable()):
            # httpx would refuse it too, in an error that quotes the whole header
            raise ModelUnavailable(
                f"the environment variable {api_key_env} holds characters a header cannot carry"
            )
        if auth == "bearer":
            headers["Authorization"] = f"Bearer {key}"
        elif auth == "api-key":
            headers["api-key"] = key
        else:
            headers["Ocp-Apim-Subscription-Key"] = key
    try:
        return httpx.Client(
            base_url=endpoint,
            headers=headers,
            timeout=httpx.Timeout(TIMEOUT_S, connect=CONNECT_TIMEOUT_S),
            follow_redirects=False,
            trust_env=not is_private_host(endpoint),
            transport=transport,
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
    budget: Budget,
    json: object = None,
    content: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    """One call to ``path`` under the client's endpoint (``""`` is the endpoint itself). A full
    URL, as an answer may name one to call next, is taken only on the endpoint's own origin: the
    client sends its key with every request.

    A 429, a 5xx and a failure to reach the host are retried within ``budget``, after the
    ``Retry-After`` the server names; when that wait does not fit what is left, the failure is
    raised at once. Returns a 2xx response, else raises :class:`RemoteAuthError`,
    :class:`RemoteQuotaError` or :class:`RemoteError`.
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
    while True:
        attempt += 1
        wait: float | None = None
        retryable = True
        try:
            with client.stream(
                method,
                url,
                json=json,
                content=content,
                headers=headers,
                timeout=httpx.Timeout(remaining, connect=min(remaining, CONNECT_TIMEOUT_S)),
            ) as response:
                if response.is_success:
                    return _whole(response, host, deadline)
        except httpx.RequestError as exc:
            error = RemoteError(host, reason=type(exc).__name__)
            retryable = isinstance(exc, httpx.TransportError)
        else:
            status = response.status_code
            if status in (401, 403):
                raise RemoteAuthError(host, status, "the key was refused")
            if status == 429:
                error = RemoteQuotaError(host, status, "rate or quota limit")
            elif response.is_redirect:
                raise RemoteError(host, status, "redirect not followed")
            else:
                error = RemoteError(host, status)
                retryable = status >= 500
            wait = retry_after(response.headers.get("Retry-After"))
        if not retryable or attempt >= budget.tries:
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
            raise RemoteError(host, response.status_code, "the answer took too long")
        body += chunk
    # what iter_bytes decoded must not be decoded again
    headers = [(k, v) for k, v in response.headers.multi_items() if k != "content-encoding"]
    return httpx.Response(response.status_code, headers=headers, content=bytes(body))


def post_json(client: httpx.Client, path: str, payload: object, *, budget: Budget) -> Any:
    """:func:`request` as a ``POST`` of ``payload``, returning the decoded JSON answer."""
    return decode(client, request(client, "POST", path, budget=budget, json=payload))


def decode(client: httpx.Client, response: httpx.Response) -> Any:
    """The JSON of ``response``; :class:`RemoteError` when it is not JSON."""
    try:
        return response.json()
    except ValueError:
        # not chained: a decoding error keeps the whole body
        raise RemoteError(
            client.base_url.host, response.status_code, "the answer is not JSON"
        ) from None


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
        when = parsedate_to_datetime(value)
    except ValueError:
        return None
    return max(0.0, when.timestamp() - time.time())


@dataclass(frozen=True, slots=True)
class RemoteSettings:
    """What the config says about one kind of model, the remote one or not."""

    provider: str
    endpoint: str
    model: str
    consent: str


def settings(cfg: Config, kind: RemoteKind) -> RemoteSettings:
    models, media = cfg.models, cfg.media
    if kind == "embed":
        return RemoteSettings(
            models.embed_provider, models.embed_endpoint, models.embed, models.embed_consent
        )
    if kind == "rerank":
        return RemoteSettings(
            models.rerank_provider, models.rerank_endpoint, models.rerank, models.rerank_consent
        )
    return RemoteSettings(media.ocr_provider, media.ocr_endpoint, OCR_MODEL, media.ocr_consent)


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
    # a confirmation of more holds for less, never the other way round
    withheld = withheld_from(cfg, kind)
    return any(
        current.consent
        == fingerprint(kind, current.provider, current.endpoint, current.model, confirmed_without)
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
