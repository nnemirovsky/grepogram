"""The HTTP layer of the remote models, over ``httpx.MockTransport``: nothing touches a network."""

import email.utils
import gzip
import logging
import subprocess
import sys
import traceback
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from grepogram import config, embed, remote
from grepogram.models import Config, MediaCfg, ModelsCfg
from grepogram.paths import Paths
from grepogram.remote import (
    BACKGROUND_BUDGET,
    QUERY_BUDGET,
    ModelUnavailable,
    RemoteAuthError,
    RemoteError,
    RemoteQuotaError,
)

ENDPOINT = "https://api.example.com/openai/v1"
KEY_ENV = "GREPOGRAM_TEST_KEY"
KEY = "test-key-value"
SECRET_TEXT = "встречаемся у банка в пять"

type Answer = httpx.Response | Exception


class Clock:
    """Stands in for ``time``: sleeping moves it, and so does a call that takes a while."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class Server:
    """Answers in order, the last answer for ever."""

    def __init__(self, *answers: Answer, clock: Clock | None = None, takes: float = 0.0) -> None:
        self.answers = list(answers)
        self.requests: list[httpx.Request] = []
        self.clock = clock
        self.takes = takes

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.clock:
            self.clock.now += self.takes
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(remote, "time", clock)
    monkeypatch.setenv(KEY_ENV, KEY)
    return clock


def _client(
    handler: Callable[[httpx.Request], httpx.Response],
    endpoint: str = ENDPOINT,
    key_env: str = KEY_ENV,
    auth: remote.AuthStyle = "bearer",
) -> httpx.Client:
    return remote.client(
        endpoint, key_env, auth, transport=httpx.MockTransport(handler), guard=None
    )


def _status(status: int, **headers: str) -> httpx.Response:
    return httpx.Response(status, headers=headers, text=SECRET_TEXT)


OK = httpx.Response(200, json={"ok": True})


@pytest.mark.parametrize(
    ("auth", "header", "value"),
    [
        ("bearer", "Authorization", f"Bearer {KEY}"),
        ("api-key", "api-key", KEY),
        ("subscription-key", "Ocp-Apim-Subscription-Key", KEY),
    ],
)
def test_each_auth_style_has_its_header(auth: remote.AuthStyle, header: str, value: str) -> None:
    server = Server(OK)
    with _client(server, auth=auth) as client:
        remote.post_json(client, "embeddings", {}, budget=QUERY_BUDGET)
    sent = server.requests[0].headers
    assert sent[header] == value
    others = {"Authorization", "api-key", "Ocp-Apim-Subscription-Key"} - {header}
    assert not any(other in sent for other in others)


def test_no_key_name_means_no_auth_header() -> None:
    server = Server(OK)
    with _client(server, endpoint="http://tei:8080", key_env="") as client:
        remote.post_json(client, "rerank", {}, budget=QUERY_BUDGET)
    assert "Authorization" not in server.requests[0].headers


@pytest.mark.parametrize("value", [None, "", "  "])
def test_a_missing_key_variable_is_named(
    value: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is None:
        monkeypatch.delenv(KEY_ENV)
    else:
        monkeypatch.setenv(KEY_ENV, value)
    with pytest.raises(ModelUnavailable, match="named by api_key_env is not set"):
        _client(Server(OK))


def test_a_key_a_header_cannot_carry_is_refused_without_quoting_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(KEY_ENV, "first-half\nsecond-half")
    with pytest.raises(ModelUnavailable, match="named by api_key_env holds") as caught:
        _client(Server(OK))
    assert "half" not in str(caught.value)


def test_the_embedder_module_still_exports_model_unavailable() -> None:
    assert embed.ModelUnavailable is ModelUnavailable


@pytest.mark.parametrize(
    ("path", "url"),
    [
        ("embeddings", f"{ENDPOINT}/embeddings"),
        ("/embeddings", f"{ENDPOINT}/embeddings"),
        ("", ENDPOINT),
    ],
)
def test_a_path_is_appended_to_the_endpoint(path: str, url: str) -> None:
    server = Server(OK)
    with _client(server, endpoint=f"{ENDPOINT}/") as client:
        assert remote.post_json(client, path, {"input": []}, budget=QUERY_BUDGET) == {"ok": True}
    assert str(server.requests[0].url) == url
    assert server.requests[0].method == "POST"


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_retryable_status_is_retried(status: int, clock: Clock) -> None:
    server = Server(_status(status), OK)
    with _client(server) as client:
        assert remote.post_json(client, "x", {}, budget=BACKGROUND_BUDGET) == {"ok": True}
    assert len(server.requests) == 2
    assert clock.slept == [remote.BACKOFF_S]


def test_a_failure_to_connect_is_retried() -> None:
    server = Server(httpx.ConnectError(SECRET_TEXT), OK)
    with _client(server) as client:
        remote.post_json(client, "x", {}, budget=QUERY_BUDGET)
    assert len(server.requests) == 2


def test_retries_run_out(clock: Clock) -> None:
    server = Server(_status(502))
    with _client(server) as client, pytest.raises(RemoteError) as caught:
        remote.post_json(client, "x", {}, budget=BACKGROUND_BUDGET)
    assert type(caught.value) is RemoteError
    assert (caught.value.host, caught.value.status) == ("api.example.com", 502)
    assert len(server.requests) == BACKGROUND_BUDGET.tries
    assert clock.slept == [0.5, 1.0]


@pytest.mark.parametrize("status", [400, 404, 422])
def test_other_client_errors_are_not_retried(status: int) -> None:
    server = Server(_status(status), OK)
    with _client(server) as client, pytest.raises(RemoteError, match=f"HTTP {status}"):
        remote.post_json(client, "x", {}, budget=BACKGROUND_BUDGET)
    assert len(server.requests) == 1


@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_key_is_an_auth_error(status: int) -> None:
    server = Server(_status(status), OK)
    with _client(server) as client, pytest.raises(RemoteAuthError):
        remote.post_json(client, "x", {}, budget=BACKGROUND_BUDGET)
    assert len(server.requests) == 1


def test_a_429_that_outlasts_the_retries_is_a_quota_error() -> None:
    server = Server(_status(429))
    with _client(server) as client, pytest.raises(RemoteQuotaError):
        remote.post_json(client, "x", {}, budget=BACKGROUND_BUDGET)
    assert len(server.requests) == BACKGROUND_BUDGET.tries


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_a_redirect_is_not_followed(status: int) -> None:
    server = Server(_status(status, Location="https://elsewhere.example.net/v1"), OK)
    with _client(server) as client, pytest.raises(RemoteError, match="redirect not followed"):
        remote.post_json(client, "x", {"input": [SECRET_TEXT]}, budget=BACKGROUND_BUDGET)
    assert [request.url.host for request in server.requests] == ["api.example.com"]


@pytest.mark.parametrize("seconds", [7, 12])
def test_retry_after_is_honoured(seconds: int, clock: Clock) -> None:
    server = Server(_status(429, **{"Retry-After": str(seconds)}), OK)
    with _client(server) as client:
        remote.post_json(client, "x", {}, budget=BACKGROUND_BUDGET)
    assert clock.slept == [seconds]


def test_retry_after_may_be_a_date(clock: Clock) -> None:
    date = email.utils.formatdate(clock.now + 9, usegmt=True)
    server = Server(_status(503, **{"Retry-After": date}), OK)
    with _client(server) as client:
        remote.post_json(client, "x", {}, budget=BACKGROUND_BUDGET)
    assert clock.slept == [9]


def test_an_unreadable_retry_after_falls_back_to_the_backoff(clock: Clock) -> None:
    server = Server(_status(503, **{"Retry-After": "soon"}), OK)
    with _client(server) as client:
        remote.post_json(client, "x", {}, budget=BACKGROUND_BUDGET)
    assert clock.slept == [remote.BACKOFF_S]


def test_a_wait_longer_than_the_budget_gives_up_at_once(clock: Clock) -> None:
    server = Server(_status(429, **{"Retry-After": "3600"}), OK)
    with _client(server) as client, pytest.raises(RemoteQuotaError):
        remote.post_json(client, "x", {}, budget=BACKGROUND_BUDGET)
    assert (len(server.requests), clock.slept) == (1, [])


def test_the_query_budget_is_shorter_than_the_background_one(clock: Clock) -> None:
    for budget, tries in ((QUERY_BUDGET, 1), (BACKGROUND_BUDGET, 2)):
        server = Server(_status(503, **{"Retry-After": "6"}), OK, clock=clock)
        with _client(server) as client:
            if tries == 1:
                with pytest.raises(RemoteError):
                    remote.post_json(client, "x", {}, budget=budget)
            else:
                remote.post_json(client, "x", {}, budget=budget)
        assert len(server.requests) == tries


def test_each_try_gets_only_what_is_left_of_the_budget(clock: Clock) -> None:
    server = Server(httpx.ReadTimeout("slow"), OK, clock=clock, takes=3.0)
    with _client(server) as client:
        remote.post_json(client, "x", {}, budget=QUERY_BUDGET)
    assert [request.extensions["timeout"]["read"] for request in server.requests] == [5.0, 1.5]


class Trickle(httpx.SyncByteStream):
    """A body that keeps coming, a chunk a second, so no single read ever times out."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.sent = 0

    def __iter__(self) -> Iterator[bytes]:
        for _ in range(60):
            self.clock.now += 1.0
            self.sent += 1
            yield b" "


def test_an_answer_that_trickles_in_is_cut_off_at_the_budget(clock: Clock) -> None:
    body = Trickle(clock)
    server = Server(httpx.Response(200, stream=body))
    with pytest.raises(RemoteError, match="HTTP 200, the answer took too long"):
        remote.post_json(_client(server), "embeddings", {}, budget=QUERY_BUDGET)
    assert (len(server.requests), body.sent) == (1, QUERY_BUDGET.seconds)


def test_a_compressed_answer_is_decoded_once() -> None:
    packed = gzip.compress(b'{"data": []}')
    server = Server(httpx.Response(200, content=packed, headers={"Content-Encoding": "gzip"}))
    answer = remote.post_json(_client(server), "embeddings", {}, budget=QUERY_BUDGET)
    assert answer == {"data": []}


def test_a_call_that_spent_the_budget_is_not_retried(clock: Clock) -> None:
    server = Server(httpx.ReadTimeout("slow"), OK, clock=clock, takes=5.0)
    with _client(server) as client, pytest.raises(RemoteError, match="ReadTimeout"):
        remote.post_json(client, "x", {}, budget=QUERY_BUDGET)
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "answer",
    [
        _status(400),
        _status(401),
        _status(429),
        _status(500),
        httpx.Response(200, text=SECRET_TEXT),
        httpx.ConnectError(SECRET_TEXT),
        httpx.DecodingError(SECRET_TEXT),
    ],
)
def test_no_body_reaches_the_exception_or_the_log(
    answer: Answer, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    with _client(Server(answer)) as client, pytest.raises(RemoteError) as caught:
        remote.post_json(client, "x", {"input": [SECRET_TEXT]}, budget=BACKGROUND_BUDGET)
    error = caught.value
    assert error.__cause__ is None
    printed = "".join(traceback.format_exception(error))
    for text in (str(error), repr(error), printed, caplog.text):
        assert SECRET_TEXT not in text
        assert KEY not in text


@pytest.mark.parametrize(
    ("endpoint", "trusted"),
    [(ENDPOINT, True), ("http://tei:8080", False), ("http://100.101.102.103/v1", False)],
)
def test_a_private_host_is_not_reached_through_a_proxy(endpoint: str, trusted: bool) -> None:
    with _client(Server(OK), endpoint=endpoint) as client:
        assert client.trust_env is trusted


def test_importing_the_config_does_not_import_httpx() -> None:
    code = "import sys, grepogram.config; sys.exit('httpx' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


def _print(
    endpoint: str = ENDPOINT,
    kind: remote.RemoteKind = "embed",
    provider: str = "openai",
    model: str = "m",
) -> str:
    return remote.fingerprint(kind, provider, endpoint, model)


@pytest.mark.parametrize(
    "changed",
    [
        _print(endpoint="https://api.example.com/openai/v2"),
        _print(endpoint="https://api.example.org/openai/v1"),
        _print(endpoint="http://api.example.com/openai/v1"),
        _print(endpoint="https://api.example.com:8443/openai/v1"),
        _print(endpoint="https://api.example.com/OpenAI/v1"),
        _print(model="other"),
        _print(provider="cohere"),
        _print(kind="rerank"),
    ],
)
def test_the_fingerprint_changes_with_what_is_confirmed(changed: str) -> None:
    assert changed != _print()


@pytest.mark.parametrize(
    "endpoint",
    [f"{ENDPOINT}/", "HTTPS://API.Example.com/openai/v1", "https://api.example.com:443/openai/v1"],
)
def test_the_fingerprint_ignores_how_the_url_is_written(endpoint: str) -> None:
    assert _print(endpoint=endpoint) == _print()
    assert len(_print()) == remote.FINGERPRINT_CHARS


def _config(kind: remote.RemoteKind, consent: str = "") -> Config:
    if kind == "embed":
        return Config(
            models=ModelsCfg(
                embed_provider="openai", embed_endpoint=ENDPOINT, embed_consent=consent
            )
        )
    if kind == "rerank":
        return Config(
            models=ModelsCfg(
                rerank_provider="tei", rerank_endpoint=ENDPOINT, rerank_consent=consent
            )
        )
    return Config(media=MediaCfg(ocr_provider="azure", ocr_endpoint=ENDPOINT, ocr_consent=consent))


@pytest.mark.parametrize("kind", ["embed", "rerank", "ocr"])
def test_confirmed_needs_the_fingerprint_of_the_current_settings(
    kind: remote.RemoteKind,
) -> None:
    current = remote.settings(_config(kind), kind)
    consent = remote.fingerprint(kind, current.provider, current.endpoint, current.model)
    cfg = _config(kind, consent)
    assert remote.confirmed(cfg, kind)
    assert not remote.confirmed(_config(kind), kind)
    moved = replace(
        cfg,
        models=replace(
            cfg.models,
            embed_endpoint=f"{ENDPOINT}/x",
            rerank_endpoint=f"{ENDPOINT}/x",
        ),
        media=replace(cfg.media, ocr_endpoint=f"{ENDPOINT}/x"),
    )
    assert not remote.confirmed(moved, kind)
    # the key and how it is sent are not part of what was confirmed
    rekeyed = replace(
        cfg,
        models=replace(cfg.models, embed_api_key_env="OTHER", embed_auth="api-key"),
        media=replace(cfg.media, ocr_api_key_env="OTHER"),
    )
    assert remote.confirmed(rekeyed, kind)


@pytest.mark.parametrize("kind", ["embed", "rerank", "ocr"])
def test_a_local_model_is_never_a_confirmed_remote_one(kind: remote.RemoteKind) -> None:
    current = remote.settings(Config(), kind)
    consent = remote.fingerprint(kind, "local", current.endpoint, current.model)
    cfg = Config(
        models=ModelsCfg(embed_consent=consent, rerank_consent=consent),
        media=MediaCfg(ocr_consent=consent),
    )
    assert not remote.confirmed(cfg, kind)


@pytest.mark.parametrize(
    "confirmed_as, now, holds",
    [
        (("same", "bulk"), ("local", "bulk"), True),
        (("same", "bulk"), ("local", "query"), True),
        (("local", "bulk"), ("local", "query"), True),
        (("local", "bulk"), ("same", "bulk"), False),
        (("local", "query"), ("local", "bulk"), False),
        (("local", "query"), ("same", "bulk"), False),
    ],
)
def test_an_embed_confirmation_holds_for_less_and_never_for_more(
    confirmed_as: tuple[str, str], now: tuple[str, str], holds: bool
) -> None:
    def cfg(query: str, sync_embedder: str, consent: str = "") -> Config:
        return Config(
            models=ModelsCfg(
                embed_provider="openai",
                embed_endpoint="https://api.example.com/v1",
                query_provider=query,  # type: ignore[arg-type]
                sync_embedder=sync_embedder,  # type: ignore[arg-type]
                embed_consent=consent,
            )
        )

    consent = remote.consent_value(cfg(*confirmed_as), "embed")
    assert remote.confirmed(cfg(*now, consent), "embed") is holds


# --- a withdrawn confirmation ----------------------------------------------------------------


def _on_disk(tmp_path: Path) -> tuple[Paths, Config]:
    """A confirmed remote embedder saved to disk, and the config as loaded from there."""
    cfg = Config(
        models=ModelsCfg(
            embed_provider="openai",
            embed_endpoint=ENDPOINT,
            embed_api_key_env=KEY_ENV,
            embed_dim=2,
        )
    )
    consent = remote.consent_value(cfg, "embed")
    paths = Paths.under(tmp_path / "home")
    config.save(replace(cfg, models=replace(cfg.models, embed_consent=consent)), paths)
    return paths, config.load(paths)


def _edit_models(paths: Paths, **changes: Any) -> None:
    config.update(paths, lambda cfg: replace(cfg, models=replace(cfg.models, **changes)))


@pytest.mark.parametrize(
    "changes",
    [
        {"embed_consent": ""},
        {"embed_endpoint": "https://other.example.com/v1"},
        {"embed": "another-model"},
        {"embed_provider": "local"},
    ],
    ids=["withdrawn", "endpoint", "model", "provider"],
)
def test_the_guard_stops_once_the_confirmation_no_longer_holds(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    paths, cfg = _on_disk(tmp_path)
    guard = remote.consent_guard(cfg, "embed")
    guard()
    _edit_models(paths, **changes)
    with pytest.raises(remote.ConsentWithdrawn) as caught:
        guard()
    assert "models remote --embed" in caught.value.hint


@pytest.mark.parametrize(
    "changes",
    [{"embed_batch": 7}, {"rerank": "another"}, {"query_provider": "local"}],
    ids=["batch", "other kind", "sends less"],
)
def test_the_guard_lets_an_unrelated_change_pass(tmp_path: Path, changes: dict[str, Any]) -> None:
    paths, cfg = _on_disk(tmp_path)
    _edit_models(paths, **changes)
    remote.consent_guard(cfg, "embed")()


@pytest.mark.parametrize("kind", ["embed", "rerank", "ocr"])
def test_the_guard_stops_a_withdrawn_model_of_every_kind(
    tmp_path: Path, kind: remote.RemoteKind
) -> None:
    built = Config(
        models=ModelsCfg(
            embed_provider="openai",
            embed_endpoint=ENDPOINT,
            embed_api_key_env=KEY_ENV,
            embed_dim=2,
            rerank_provider="cohere",
            rerank_endpoint=ENDPOINT,
            rerank_api_key_env=KEY_ENV,
        ),
        media=MediaCfg(ocr_provider="azure", ocr_endpoint=ENDPOINT, ocr_api_key_env=KEY_ENV),
    )
    value = remote.consent_value(built, kind)
    if kind == "ocr":
        confirmed = replace(built, media=replace(built.media, ocr_consent=value))
    elif kind == "embed":
        confirmed = replace(built, models=replace(built.models, embed_consent=value))
    else:
        confirmed = replace(built, models=replace(built.models, rerank_consent=value))
    paths = Paths.under(tmp_path / "home")
    config.save(confirmed, paths)
    guard = remote.consent_guard(config.load(paths), kind)
    guard()

    config.save(built, paths)

    with pytest.raises(remote.ConsentWithdrawn, match="confirm"):
        guard()


def test_a_confirmation_of_less_does_not_cover_a_model_loaded_to_send_more(
    tmp_path: Path,
) -> None:
    paths, cfg = _on_disk(tmp_path)
    narrowed = replace(cfg, models=replace(cfg.models, query_provider="local"))
    _edit_models(
        paths,
        query_provider="local",
        embed_consent=remote.consent_value(narrowed, "embed"),
    )
    remote.consent_guard(narrowed, "embed")()
    with pytest.raises(remote.ConsentWithdrawn):
        remote.consent_guard(cfg, "embed")()


@pytest.mark.parametrize("content", ["[models\n", "nonsense = 1\n", None])
def test_the_guard_stops_when_the_config_cannot_show_consent(
    tmp_path: Path, content: str | None
) -> None:
    paths, cfg = _on_disk(tmp_path)
    if content is None:
        paths.config_file.unlink()
    else:
        paths.config_file.write_text(content, encoding="utf-8")
    with pytest.raises(remote.ConsentWithdrawn):
        remote.consent_guard(cfg, "embed")()


def test_a_retry_is_not_sent_after_the_confirmation_is_withdrawn(tmp_path: Path) -> None:
    paths, cfg = _on_disk(tmp_path)
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        _edit_models(paths, embed_consent="")
        return httpx.Response(503)

    client = remote.client(
        ENDPOINT,
        KEY_ENV,
        "bearer",
        transport=httpx.MockTransport(handle),
        guard=remote.consent_guard(cfg, "embed"),
    )
    with client, pytest.raises(remote.ConsentWithdrawn):
        remote.post_json(client, "embeddings", {}, budget=BACKGROUND_BUDGET)
    assert len(sent) == 1


@pytest.mark.parametrize(
    "value",
    [
        "Mon, 01 Jan 99999999999999999999 00:00:00 GMT",
        "Mon, 01 Jan 2030 00:00:00 +999999999999999999999999",
    ],
)
def test_an_oversized_retry_after_date_is_no_date(value: str) -> None:
    assert remote.retry_after(value) is None


def test_an_answer_nested_too_deep_is_a_remote_error() -> None:
    server = Server(httpx.Response(200, content=b"[" * 200_000))
    with _client(server) as client, pytest.raises(RemoteError, match="not JSON"):
        remote.post_json(client, "x", {}, budget=BACKGROUND_BUDGET)


@pytest.mark.parametrize("key_env", ["sk-SECRET123", "SECRET123abc"])
def test_a_key_pasted_as_the_variable_name_is_never_echoed(
    monkeypatch: pytest.MonkeyPatch, key_env: str
) -> None:
    monkeypatch.delenv(key_env, raising=False)
    with pytest.raises(ModelUnavailable) as caught:
        _client(Server(OK), key_env=key_env)
    assert key_env not in str(caught.value)


def test_a_client_that_cannot_be_built_quotes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise ValueError("proxy http://user:MARKER@proxy")

    monkeypatch.setattr(httpx, "Client", refuse)
    with pytest.raises(remote.ModelUnavailable) as caught:
        remote.client(ENDPOINT, "", "bearer", guard=None)
    assert "MARKER" not in "".join(traceback.format_exception(caught.value))
