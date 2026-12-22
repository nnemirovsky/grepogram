"""Reading and writing ``config.toml``.

``load`` parses the file with :mod:`tomllib` and validates every key against the dataclasses in
:mod:`grepogram.models`; ``save`` serialises a :class:`Config` with :mod:`tomli_w` and writes it
with mode 0600. Saving is comment-lossy by design: TOML libraries do not round-trip comments, so
``TEMPLATE`` (the annotated file written by ``grepogram config init``) is where comments live.

The file is edited by more than one process — the CLI in a terminal, the MCP server under Claude
Code — and every edit is a read-modify-write, so :class:`ConfigLock` (an ``flock`` on
``config.lock`` next to the file) serialises them across processes and :func:`update` is the
one way to apply a change: it re-reads the file under the lock and saves the result of a pure
function of what is stored, never of a snapshot taken earlier.
"""

import dataclasses
import datetime as dt
import os
import re
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints
from urllib.parse import urlsplit

import tomli_w

from grepogram.models import (
    ACCOUNT_NAME,
    DEFAULT_ACCOUNT,
    RESEARCH_LIMIT_MAX,
    AccountCfg,
    Config,
    MediaCfg,
    ModelsCfg,
    ResearchCfg,
    SearchCfg,
    Source,
    SyncCfg,
    TelegramCfg,
    UnitsCfg,
    check_research_limit,
    is_account_name,
)
from grepogram.paths import PRIVATE_FILE_MODE, FileLock, Paths
from grepogram.remote import is_private_host
from grepogram.tg import auth_command

TEMPLATE = """\
[telegram]
api_id = 0                             # create an app at https://my.telegram.org/apps
api_hash = ""

[models]
embed = "BAAI/bge-m3"                  # model id or remote deployment; change → full re-embed
rerank = "BAAI/bge-reranker-v2-m3"
device = "auto"                        # auto → mps if available else cpu
max_seq_length = 512                   # token cap; remote: 4 chars a token; → `embed --reembed`
embed_provider = "local"               # local | openai (any OpenAI-compatible /embeddings)
embed_endpoint = ""                    # e.g. https://res.openai.azure.com/openai/v1
embed_api_key_env = ""                 # name of the env var holding the key, never the key
embed_auth = "bearer"                  # bearer | api-key
embed_dim = 0                          # vector width; required for a remote embedder
embed_send_dimensions = false          # send `dimensions` (text-embedding-3-*); others reject it
embed_batch = 32                       # texts per remote request; TEI takes 32 by default
embed_consent = ""                     # written by `grepogram models remote`, never by hand
query_provider = "same"                # same (the bulk embedder) | local (same model, here)
local_backend = "torch"                # torch | onnx (CPU; needs the `onnx` extra)
onnx_file = ""                         # ONNX file in the `embed` repo, or an absolute path
sync_embedder = "bulk"                 # bulk | query (needs query_provider = "local")
rerank_provider = "local"              # local | cohere | tei | jev
# rerank_endpoint: a base URL for cohere and tei ("/rerank" is appended); for jev the full URL,
#   https://api.typesafe.ai/v1/systemone (with rerank = "jev-latest") or
#   https://api.cloudflare.com/client/v4/accounts/<account id>/ai/run (rerank = "typesafe/jev")
rerank_endpoint = ""
rerank_api_key_env = ""
rerank_auth = "bearer"
rerank_consent = ""                    # written by `grepogram models remote`, never by hand

[search]
k = 10
rrf_k = 60
rerank_top = 40
dedup_overlap = 0.5
reaction_weight = 0.05                 # most a unit's reactions add to its reranked score
vec_fanout_max = 8                     # above this many chats → one KNN with k*4, post-filtered
auto_sync_after_min = 60
auto_sync_budget_s = 20

[units]
window_gap_min = 30
window_max_msgs = 30
window_max_chars = 1500
thread_max_msgs = 40

[sync]
edit_refetch = 200
flood_sleep_threshold = 120

[media]
enabled = true                         # master switch for the extraction pass
ocr = true                             # photos through macOS Vision (the `media` extra)
documents = true                       # pdf and docx
max_download_mb = 20                   # anything larger is skipped, never downloaded
ocr_provider = "local"                 # local (macOS Vision) | azure (Document Intelligence)
ocr_endpoint = ""
ocr_api_key_env = ""
ocr_consent = ""                       # written by `grepogram models remote`, never by hand

[research]
enabled = false                        # research tools refuse until this is true
chat_search = false                    # contacts.search for public chats by name
post_search = false                    # channels.searchPosts (public posts)
paid_stars_max = 0                     # 0 = never pay for post search
max_depth = 2                          # hops from a seed chat a candidate may be
max_candidates = 50                    # per discover call
max_session_candidates = 500           # per session, over every discover call and run
probe_limit = 20                       # username / invite / addlist probes per discover call
since_days = 365                       # horizon given to sources a research run adds
max_messages_per_run = 5000
run_budget_s = 300
admission_timeout_days = 30            # an unanswered admission request is given up after this

# The account `grepogram auth` signs in is "default" and needs no entry. Every other account
# signed in at the same time is listed here; all of them share the [telegram] app:
#
# [[accounts]]
# name = "work"                        # a-z, 0-9, _ and -; session in sessions/work.session
# label = "work phone"                 # optional, for your own reference

# Sources are opt-in. Add them with `grepogram sources add <target>` or by hand:
#
# [[sources]]
# folder = "Argentina"
#
# [[sources]]
# chat = "@ru_georgia"                 # or "https://t.me/…" or 123456789
# account = "work"                     # optional: the account that fetches it (default: "default")
# since = "2024-01-01"                 # optional: skip older history on first sync
# comments = false                     # channels only: also index linked discussion threads
"""

_SECTIONS = ("telegram", "models", "search", "units", "sync", "media", "research")
_SOURCE_KEYS = ("folder", "chat", "account", "since", "comments")
_ACCOUNT_KEYS = ("name", "label")
_POSITIVE_KEYS = frozenset({"models.max_seq_length", "models.embed_batch", "media.max_download_mb"})
"""Integer settings a zero or a negative value is meaningless for, checked after the type."""
_NON_NEGATIVE_KEYS = frozenset({"research.paid_stars_max"})
"""Integer settings where zero means "never" and only a negative value is meaningless."""


UNKNOWN_SECTION_HINT = (
    f"known sections: {', '.join(f'[{name}]' for name in _SECTIONS)}, [[accounts]] and [[sources]]"
)
PRIVATE_HOST_HINT = (
    "only a private host may do without https:// and a key: loopback, a single-label name, "
    "*.ts.net, 100.64.0.0/10 or an RFC 1918 address"
)
RESERVED_ACCOUNT_HINT = (
    f"{DEFAULT_ACCOUNT!r} is the implicit account `grepogram auth` signs in; a source without "
    "`account` uses it, so it needs no [[accounts]] entry"
)


def _stale_build_hint(section: str) -> str:
    """For a key this build does not know inside a section it does. Either the key is misspelled
    or a newer grepogram wrote it, which is what a long-running MCP server sees after an upgrade."""
    return (
        f"[{section}] is a section this build knows, so check the key for a typo; if a newer "
        "grepogram wrote it, upgrade and restart any running MCP server"
    )


class ConfigError(Exception):
    """The config file is malformed or contains keys grepogram does not know.

    ``hint`` says what to do about it when the raise site knows something the message does not;
    it survives the re-wrap in :func:`load` and reaches both the CLI and the MCP result.
    """

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint


class UnknownAccount(ConfigError):
    """An account was named that the config does not list; ``hint`` is how to sign it in."""

    def __init__(self, name: str, known: Sequence[str]) -> None:
        self.name = name
        super().__init__(
            f"unknown account {name!r}; known: {', '.join(known)}",
            f"sign it in first: {auth_command(name)}",
        )


def require_account(cfg: Config, name: str) -> str:
    """``name`` when ``cfg`` lists it (:meth:`~grepogram.models.Config.account_names`), else
    :class:`UnknownAccount` naming the ones it knows. The one check every command and tool that
    is told which account to act as puts first."""
    known = cfg.account_names()
    if name not in known:
        raise UnknownAccount(name, known)
    return name


def load(paths: Paths) -> Config:
    """Read ``paths.config_file``; a missing file means all defaults."""
    return load_file(paths.config_file)


def load_file(path: Path) -> Config:
    """:func:`load` for a file named outright; the result remembers it (:attr:`Config.path`)."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return Config(path=path)
    try:
        cfg = loads(text)
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}", exc.hint) from exc
    return dataclasses.replace(cfg, path=path)


def loads(text: str) -> Config:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML: {exc}") from exc
    return from_dict(raw)


def from_dict(raw: dict[str, Any]) -> Config:
    for key in raw:
        if key not in _SECTIONS and key not in ("accounts", "sources"):
            raise ConfigError(f"unknown key: {key}", UNKNOWN_SECTION_HINT)
    accounts = _accounts(raw.get("accounts", []))
    known = frozenset((DEFAULT_ACCOUNT, *(account.name for account in accounts)))
    models = _section(ModelsCfg, raw, "models")
    media = _section(MediaCfg, raw, "media")
    _check_remote(models, media)
    if models.sync_embedder == "query" and models.query_provider != "local":
        raise ConfigError(
            'invalid value for models.sync_embedder: "query" needs query_provider = "local"',
            "set both, or leave sync_embedder at its default",
        )
    return Config(
        telegram=_section(TelegramCfg, raw, "telegram"),
        models=models,
        search=_section(SearchCfg, raw, "search"),
        units=_section(UnitsCfg, raw, "units"),
        sync=_section(SyncCfg, raw, "sync"),
        media=media,
        research=_section(ResearchCfg, raw, "research"),
        accounts=accounts,
        sources=_sources(raw.get("sources", []), known),
    )


def check_account_name(name: str) -> str:
    """``name`` if it can name an ``[[accounts]]`` entry, else :class:`ConfigError`.

    The name becomes a file name and a source-id prefix, so it must match
    :data:`~grepogram.models.ACCOUNT_NAME`; :data:`~grepogram.models.DEFAULT_ACCOUNT` is
    reserved, being the implicit account that exists without an entry.
    """
    if name == DEFAULT_ACCOUNT:
        raise ConfigError(f"the account name {name!r} is reserved", RESERVED_ACCOUNT_HINT)
    if not is_account_name(name):
        raise ConfigError(
            f"invalid account name {name!r}: expected {ACCOUNT_NAME.pattern}",
            "use 1 to 32 lowercase letters, digits, '_' or '-'",
        )
    return name


def save(cfg: Config, paths: Paths) -> None:
    """Write ``cfg`` to ``paths.config_file`` with mode 0600 (comments are not preserved).

    Callers that derived ``cfg`` from an earlier :func:`load` go through :func:`update` instead,
    which holds :class:`ConfigLock` from the read to the write.

    The text is parsed back before it is written, so no writer can save a config :func:`load`
    refuses — a source of an account that is not listed, say — and lock every later command and
    the MCP server out until the file is edited by hand: :class:`ConfigError`, and the file on
    disk is left as it was.
    """
    text = dumps(cfg)
    try:
        loads(text)
    except ConfigError as exc:
        raise ConfigError(
            f"refusing to save a config that would not load: {exc}", exc.hint
        ) from exc
    paths.ensure_dirs()
    write_private(paths.config_file, text)


class ConfigLock(FileLock):
    """Exclusive ``flock`` on ``paths.config_lock_file`` around a read-modify-write of the config.

    Blocking, unlike the sync lock: a holder keeps it for the milliseconds a load and a save
    take, and a process that dies releases it. Callers nest it inside the sync lock when they
    need both.
    """

    def __init__(self, paths: Paths) -> None:
        super().__init__(paths.config_lock_file)


def update(paths: Paths, change: Callable[[Config], Config]) -> Config:
    """Apply ``change`` to the config as stored and save the result; returns what was saved.

    The file is read inside :class:`ConfigLock`, so a change another process saved since the
    caller last looked — a source the MCP server removed while ``sources add`` was resolving its
    target — is carried over instead of being overwritten. ``change`` is a pure function of the
    stored config (:func:`grepogram.sources.with_source`, say) and must not touch the network:
    the lock is held while it runs. Raises what ``change`` or :func:`load` raise.
    """
    with ConfigLock(paths):
        updated = change(load(paths))
        save(updated, paths)
    return updated


def dumps(cfg: Config) -> str:
    return tomli_w.dumps(to_dict(cfg))


def to_dict(cfg: Config) -> dict[str, Any]:
    out: dict[str, Any] = {name: dataclasses.asdict(getattr(cfg, name)) for name in _SECTIONS}
    if cfg.accounts:
        out["accounts"] = [_account_dict(account) for account in cfg.accounts]
    if cfg.sources:
        out["sources"] = [_source_dict(source) for source in cfg.sources]
    return out


def write_private(path: Path, text: str) -> None:
    """Atomically replace ``path`` with ``text``, owner-readable only."""
    tmp = path.with_name(f".{path.name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PRIVATE_FILE_MODE)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp, PRIVATE_FILE_MODE)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)


def _section[
    SectionT: (TelegramCfg, ModelsCfg, SearchCfg, UnitsCfg, SyncCfg, MediaCfg, ResearchCfg)
](cls: type[SectionT], raw: dict[str, Any], name: str) -> SectionT:
    data = raw.get(name, {})
    if not isinstance(data, dict):
        raise ConfigError(f"invalid value for {name}: expected a table")
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key not in hints:
            raise ConfigError(f"unknown key: {name}.{key}", _stale_build_hint(name))
        where = f"{name}.{key}"
        checked = _checked(value, hints[key], where)
        if where in _POSITIVE_KEYS and isinstance(checked, int) and checked < 1:
            raise ConfigError(f"invalid value for {where}: expected a positive int, got {checked}")
        if cls is ResearchCfg and key in RESEARCH_LIMIT_MAX:
            try:
                check_research_limit(key, checked)
            except ValueError as exc:
                raise ConfigError(f"invalid value for {where}: {exc}") from None
        if where in _NON_NEGATIVE_KEYS and isinstance(checked, int) and checked < 0:
            raise ConfigError(
                f"invalid value for {where}: expected a non-negative int, got {checked}"
            )
        kwargs[key] = checked
    return cls(**kwargs)


def _check_remote(models: ModelsCfg, media: MediaCfg) -> None:
    """Refuse a remote model that could not be called, or not safely; a ``local`` provider
    leaves its remote settings unread, so they are not checked either."""
    if models.embed_provider != "local":
        _check_endpoint("models.embed", models.embed_endpoint, models.embed_api_key_env)
        if models.embed_dim < 1:
            raise ConfigError(
                f"invalid value for models.embed_dim: expected a positive int, "
                f"got {models.embed_dim}",
                "a remote embedder needs the vector width of its model",
            )
    if models.rerank_provider != "local":
        _check_endpoint("models.rerank", models.rerank_endpoint, models.rerank_api_key_env)
    if media.ocr_provider != "local":
        _check_endpoint("media.ocr", media.ocr_endpoint, media.ocr_api_key_env)


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _check_endpoint(prefix: str, endpoint: str, api_key_env: str) -> None:
    """The endpoint of the remote model whose keys start with ``prefix``: an http(s) URL, and
    for a host that is not private (:func:`grepogram.remote.is_private_host`) https and a key."""
    where = f"{prefix}_endpoint"
    if not endpoint:
        raise ConfigError(f"{where} is missing", f"{prefix}_provider is remote and needs a URL")
    try:
        url = urlsplit(endpoint)
        valid = url.scheme in ("http", "https") and bool(url.hostname) and url.port != 0
    except ValueError:
        valid = False
    if not valid:
        raise ConfigError(f"invalid value for {where}: expected an http:// or https:// URL")
    # neither message quotes the URL, which may hold a secret
    if "@" in url.netloc:
        raise ConfigError(
            f"invalid value for {where}: credentials in the URL are not allowed",
            f"name the environment variable holding the key in {prefix}_api_key_env",
        )
    if "?" in endpoint or "#" in endpoint:
        raise ConfigError(
            f"invalid value for {where}: a query string or a fragment is not allowed",
            "give the base URL only; request paths are appended to it",
        )
    # neither message quotes the value: a key pasted here would reach the log
    if api_key_env and not _ENV_NAME.fullmatch(api_key_env):
        raise ConfigError(
            f"invalid value for {prefix}_api_key_env: expected the name of an environment variable",
            "set the variable to the key and give the setting the variable's name",
        )
    if is_private_host(endpoint):
        return
    if url.scheme != "https":
        raise ConfigError(
            f"invalid value for {where}: {url.hostname} needs https://", PRIVATE_HOST_HINT
        )
    if not api_key_env:
        raise ConfigError(
            f"{prefix}_api_key_env is missing: {url.hostname} needs a key", PRIVATE_HOST_HINT
        )


def _checked(value: object, expected: Any, key: str) -> object:
    if get_origin(expected) is Literal:
        allowed = get_args(expected)
        if not isinstance(value, str) or value not in allowed:
            raise ConfigError(
                f"invalid value for {key}: expected one of {', '.join(allowed)}, got {value!r}"
            )
        return value
    if expected is bool:
        ok = isinstance(value, bool)
    elif expected is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif expected is float:
        ok = isinstance(value, int | float) and not isinstance(value, bool)
        if ok:
            value = float(value)  # type: ignore[arg-type]
    elif expected is str:
        ok = isinstance(value, str)
    else:
        raise TypeError(f"unsupported config field type {expected!r} for {key}")
    if not ok:
        raise ConfigError(
            f"invalid value for {key}: expected {expected.__name__}, got {type(value).__name__}"
        )
    return value


def _string(value: object, key: str) -> str:
    """``value`` if it is a string, else the error :func:`_checked` raises for ``key``."""
    if not isinstance(value, str):
        raise ConfigError(f"invalid value for {key}: expected str, got {type(value).__name__}")
    return value


def _accounts(raw: object) -> list[AccountCfg]:
    if not isinstance(raw, list):
        raise ConfigError("invalid value for accounts: expected an array of tables")
    accounts: list[AccountCfg] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        where = f"accounts[{index}]"
        if not isinstance(entry, dict):
            raise ConfigError(f"invalid value for {where}: expected a table")
        for key in entry:
            if key not in _ACCOUNT_KEYS:
                raise ConfigError(
                    f"unknown key: {where}.{key}",
                    f"an account takes only {', '.join(_ACCOUNT_KEYS)}",
                )
        if "name" not in entry:
            raise ConfigError(f"{where}: an account needs a 'name'")
        name = _string(entry["name"], f"{where}.name")
        try:
            check_account_name(name)
        except ConfigError as exc:
            raise ConfigError(f"{where}: {exc}", exc.hint) from exc
        if name in seen:
            raise ConfigError(f"{where}: duplicate account {name!r}")
        seen.add(name)
        label = entry.get("label")
        accounts.append(
            AccountCfg(name=name, label=None if label is None else _string(label, f"{where}.label"))
        )
    return accounts


def _sources(raw: object, accounts: frozenset[str]) -> list[Source]:
    if not isinstance(raw, list):
        raise ConfigError("invalid value for sources: expected an array of tables")
    sources: list[Source] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        where = f"sources[{index}]"
        if not isinstance(entry, dict):
            raise ConfigError(f"invalid value for {where}: expected a table")
        source = _source(entry, where)
        if source.account not in accounts:
            raise ConfigError(
                f"{where}.account: unknown account {source.account!r}",
                "list it under [[accounts]], or drop `account` to use the default account",
            )
        if source.id in seen:
            raise ConfigError(f"{where}: duplicate source {source.id!r}")
        seen.add(source.id)
        sources.append(source)
    return sources


def _source(entry: dict[str, Any], where: str) -> Source:
    kwargs: dict[str, Any] = {}
    for key, value in entry.items():
        if key not in _SOURCE_KEYS:
            raise ConfigError(
                f"unknown key: {where}.{key}",
                f"a source takes only {', '.join(_SOURCE_KEYS)}",
            )
        if key == "chat":
            if isinstance(value, bool) or not isinstance(value, str | int):
                raise ConfigError(
                    f"invalid value for {where}.chat: expected str or int, "
                    f"got {type(value).__name__}"
                )
            kwargs[key] = value
        elif key == "since":
            if isinstance(value, dt.date):
                value = value.isoformat()
            kwargs[key] = _checked(value, str, f"{where}.since")
        elif key == "comments":
            kwargs[key] = _checked(value, bool, f"{where}.comments")
        else:
            kwargs[key] = _checked(value, str, f"{where}.{key}")
    try:
        return Source(**kwargs)
    except ValueError as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def _source_dict(source: Source) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if source.folder is not None:
        out["folder"] = source.folder
    else:
        out["chat"] = source.chat
    if source.account != DEFAULT_ACCOUNT:
        out["account"] = source.account
    if source.since is not None:
        out["since"] = source.since
    if source.comments:
        out["comments"] = True
    return out


def _account_dict(account: AccountCfg) -> dict[str, Any]:
    out: dict[str, Any] = {"name": account.name}
    if account.label is not None:
        out["label"] = account.label
    return out
