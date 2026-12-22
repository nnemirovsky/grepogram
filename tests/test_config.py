import dataclasses
import fcntl
import logging
import os
import re
import stat
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import get_args

import pytest

from grepogram import config
from grepogram.config import TEMPLATE, ConfigError
from grepogram.log import redact, setup_logging, shutdown_logging
from grepogram.models import (
    DEFAULT_ACCOUNT,
    RESEARCH_LIMIT_MAX,
    AccountCfg,
    Config,
    EmbedProvider,
    MediaCfg,
    ModelsCfg,
    OcrProvider,
    RemoteAuth,
    RerankProvider,
    ResearchCfg,
    ResearchLimits,
    SearchCfg,
    Source,
    TelegramCfg,
)
from grepogram.paths import Paths, env_flag
from grepogram.remote import is_private_host
from tests.conftest import file_mode


@pytest.fixture
def paths(tmp_home: Path) -> Paths:
    return Paths.from_env()


# --- paths -----------------------------------------------------------------------------------


def test_paths_follow_grepogram_home(tmp_home: Path, paths: Paths) -> None:
    assert paths.config_file == tmp_home / "config.toml"
    assert paths.session_file == tmp_home / "session.session"
    assert paths.sessions_dir == tmp_home / "sessions"
    assert paths.db_file == tmp_home / "index.db"
    assert paths.research_db_file == tmp_home / "research.db"
    assert paths.lock_file == tmp_home / "sync.lock"
    assert paths.config_lock_file == tmp_home / "config.lock"
    assert paths.log_dir == tmp_home / "logs"
    assert paths.log_file == tmp_home / "logs" / "grepogram.log"


def test_paths_from_explicit_mapping_expands_user(tmp_path: Path) -> None:
    paths = Paths.from_env({"GREPOGRAM_HOME": str(tmp_path / "h")})
    assert paths.db_file == tmp_path / "h" / "index.db"
    assert Paths.from_env({"GREPOGRAM_HOME": "~/x"}).config_file == Path.home() / "x/config.toml"


def test_paths_macos_defaults_without_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GREPOGRAM_HOME", raising=False)
    paths = Paths.from_env()
    home = Path.home()
    assert paths.config_file == home / ".config" / "grepogram" / "config.toml"
    assert paths.session_file == home / ".config" / "grepogram" / "session.session"
    assert paths.sessions_dir == home / ".config" / "grepogram" / "sessions"
    assert paths.db_file == home / "Library" / "Application Support" / "grepogram" / "index.db"
    assert paths.lock_file == home / "Library" / "Application Support" / "grepogram" / "sync.lock"
    assert paths.research_db_file == paths.db_file.with_name("research.db")
    assert paths.config_lock_file == home / ".config" / "grepogram" / "config.lock"
    assert paths.log_dir == home / "Library" / "Logs" / "grepogram"
    assert Paths.from_env({"GREPOGRAM_HOME": "  "}) == paths


def test_session_file_always_ends_with_session_suffix(tmp_path: Path) -> None:
    assert Paths.under(tmp_path).session_file.suffix == ".session"
    assert Paths.macos_default(tmp_path).session_file.suffix == ".session"
    with pytest.raises(ValueError, match=r"\.session"):
        Paths(
            config_file=tmp_path / "config.toml",
            session_file=tmp_path / "session",
            db_file=tmp_path / "index.db",
            lock_file=tmp_path / "sync.lock",
            log_dir=tmp_path / "logs",
        )


def test_env_flag_is_true_for_true_values_only(monkeypatch: pytest.MonkeyPatch) -> None:
    for value in ("1", "true", " Yes ", "ON"):
        assert env_flag("X", {"X": value})
    for value in ("", "0", "no", "off", "2"):
        assert not env_flag("X", {"X": value})
    assert not env_flag("X", {})
    monkeypatch.setenv("GREPOGRAM_PROBE_FLAG", "yes")
    assert env_flag("GREPOGRAM_PROBE_FLAG")
    monkeypatch.delenv("GREPOGRAM_PROBE_FLAG")
    assert not env_flag("GREPOGRAM_PROBE_FLAG")


def test_ensure_dirs_creates_private_directories(tmp_path: Path) -> None:
    paths = Paths.macos_default(tmp_path / "home")
    paths.ensure_dirs()
    paths.ensure_dirs()
    for directory in paths.directories:
        assert directory.is_dir()
        assert file_mode(directory) == 0o700
    assert len(paths.directories) == 4
    assert paths.sessions_dir in paths.directories


def test_the_default_account_keeps_the_existing_session_file(tmp_home: Path, paths: Paths) -> None:
    assert paths.session_file_for(DEFAULT_ACCOUNT) == paths.session_file
    assert paths.session_file_for("work") == tmp_home / "sessions" / "work.session"


def test_named_account_sessions_live_next_to_the_macos_config(tmp_path: Path) -> None:
    paths = Paths.macos_default(tmp_path)
    config_dir = tmp_path / ".config" / "grepogram"
    assert paths.session_file_for(DEFAULT_ACCOUNT) == config_dir / "session.session"
    assert paths.session_file_for("work") == config_dir / "sessions" / "work.session"
    assert paths.session_file_for("work").suffix == ".session"


@pytest.mark.parametrize("name", ["", "../evil", "a/b", "Work", "x" * 33, "wörk"])
def test_session_file_for_refuses_a_name_that_is_not_an_account_name(
    paths: Paths, name: str
) -> None:
    with pytest.raises(ValueError, match="invalid account name"):
        paths.session_file_for(name)


# --- config ----------------------------------------------------------------------------------


def test_load_without_file_returns_defaults(paths: Paths) -> None:
    assert config.load(paths) == Config()
    assert not paths.config_file.exists()


def test_partial_file_keeps_other_defaults(paths: Paths) -> None:
    paths.config_file.write_text('[telegram]\napi_id = 42\napi_hash = "h"\n')
    cfg = config.load(paths)
    assert cfg.telegram == TelegramCfg(api_id=42, api_hash="h")
    assert cfg.search == SearchCfg()
    assert cfg.sources == []


def test_save_load_round_trip(paths: Paths) -> None:
    cfg = Config(
        telegram=TelegramCfg(api_id=12345, api_hash="abc"),
        search=SearchCfg(k=5, dedup_overlap=0.75),
        sources=[
            Source(folder="Argentina"),
            Source(chat="@ru_georgia", since="2024-01-01", comments=True),
            Source(chat=123456789),
        ],
    )
    config.save(cfg, paths)
    assert config.load(paths) == cfg


def test_accounts_round_trip_and_a_default_account_is_not_written(paths: Paths) -> None:
    cfg = Config(
        accounts=[AccountCfg(name="work", label="work phone"), AccountCfg(name="spare")],
        sources=[
            Source(chat=12345),
            Source(chat=12345, account="work", since="2025-01-01"),
            Source(folder="News", account="spare", comments=True),
            Source(chat="@explicit", account=DEFAULT_ACCOUNT),
        ],
    )
    config.save(cfg, paths)
    assert config.load(paths) == cfg
    stored = paths.config_file.read_text()
    assert stored.count("account = ") == 2
    assert '{ name = "spare" }' in stored
    assert config.to_dict(cfg)["sources"][3] == {"chat": "@explicit"}


def test_a_config_without_accounts_is_the_default_account_alone() -> None:
    cfg = config.loads("[[sources]]\nchat = 1\n")
    assert cfg.accounts == []
    assert cfg.account_names() == (DEFAULT_ACCOUNT,)
    assert cfg.sources[0].account == DEFAULT_ACCOUNT
    assert "accounts" not in config.to_dict(cfg)


def test_account_names_list_the_default_account_first() -> None:
    cfg = config.loads("[[accounts]]\nname = 'work'\n[[accounts]]\nname = 'alt'\n")
    assert cfg.account_names() == (DEFAULT_ACCOUNT, "work", "alt")
    assert cfg.accounts[0] == AccountCfg(name="work", label=None)


def test_a_source_must_name_a_known_account() -> None:
    with pytest.raises(ConfigError, match=r"sources\[0\]\.account: unknown account 'work'") as info:
        config.loads("[[sources]]\nchat = 1\naccount = 'work'\n")
    assert info.value.hint is not None and "[[accounts]]" in info.value.hint
    cfg = config.loads("[[accounts]]\nname = 'work'\n[[sources]]\nchat = 1\naccount = 'work'\n")
    assert cfg.sources[0].account == "work"


@pytest.mark.parametrize("name", ["", "Work", "x" * 33, "a/b", "../x", "wörk", "a b"])
def test_an_invalid_account_name_is_refused(name: str) -> None:
    with pytest.raises(ConfigError, match=r"accounts\[0\]: invalid account name") as info:
        config.loads(f"[[accounts]]\nname = {name!r}\n")
    assert info.value.hint is not None


@pytest.mark.parametrize("name", ["a", "work_2", "x" * 32, "my-phone", "0"])
def test_a_valid_account_name_is_accepted(name: str) -> None:
    assert config.check_account_name(name) == name
    assert config.loads(f"[[accounts]]\nname = {name!r}\n").accounts[0].name == name


def test_the_default_account_name_is_reserved() -> None:
    with pytest.raises(ConfigError, match=r"accounts\[0\]: .*'default' is reserved") as info:
        config.loads("[[accounts]]\nname = 'default'\n")
    assert info.value.hint == config.RESERVED_ACCOUNT_HINT


def test_duplicate_accounts_rejected() -> None:
    with pytest.raises(ConfigError, match=r"accounts\[1\]: duplicate account 'work'"):
        config.loads("[[accounts]]\nname = 'work'\n[[accounts]]\nname = 'work'\n")


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("accounts = 1\n", r"invalid value for accounts: expected an array"),
        ("accounts = [1]\n", r"invalid value for accounts\[0\]: expected a table"),
        ("[[accounts]]\nlabel = 'x'\n", r"accounts\[0\]: an account needs a 'name'"),
        ("[[accounts]]\nname = 1\n", r"invalid value for accounts\[0\]\.name: expected str"),
        ("[[accounts]]\nname = 'a'\nlabel = 2\n", r"accounts\[0\]\.label: expected str"),
        ("[[sources]]\nchat = 1\naccount = 2\n", r"sources\[0\]\.account: expected str"),
    ],
)
def test_malformed_accounts_name_the_key(text: str, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        config.loads(text)


def test_an_unknown_account_key_names_the_keys_an_account_takes() -> None:
    with pytest.raises(ConfigError, match=r"unknown key: accounts\[0\]\.session") as info:
        config.loads("[[accounts]]\nname = 'a'\nsession = 'x'\n")
    assert info.value.hint is not None and "name" in info.value.hint and "label" in info.value.hint
    assert "[[accounts]]" in config.UNKNOWN_SECTION_HINT


def test_one_chat_value_may_be_a_source_of_two_accounts_but_not_twice_of_one() -> None:
    both = "[[accounts]]\nname = 'work'\n[[sources]]\nchat = 1\n[[sources]]\nchat = 1\n"
    with pytest.raises(ConfigError, match=r"sources\[1\]: duplicate source 'chat:1'"):
        config.loads(both)
    cfg = config.loads(both + "account = 'work'\n")
    assert [source.id for source in cfg.sources] == ["chat:1", "work/chat:1"]
    with pytest.raises(ConfigError, match=r"duplicate source 'work/chat:1'"):
        config.loads(both.replace("chat = 1\n", "chat = 1\naccount = 'work'\n"))


def test_save_writes_mode_0600_even_over_a_permissive_file(paths: Paths) -> None:
    paths.config_file.write_text("")
    paths.config_file.chmod(0o644)
    config.save(Config(), paths)
    assert file_mode(paths.config_file) == 0o600
    assert not paths.config_file.with_name(".config.toml.tmp").exists()


def test_save_refuses_a_config_load_would_refuse_and_keeps_the_file(paths: Paths) -> None:
    """No writer can leave a ``config.toml`` every later command fails on: a source of an
    account the config does not list is refused before anything is written."""
    kept = Config(sources=[Source(chat="@news")])
    config.save(kept, paths)
    orphan = dataclasses.replace(kept, sources=[*kept.sources, Source(chat=1, account="gone")])
    with pytest.raises(ConfigError, match="refusing to save a config that would not load") as err:
        config.save(orphan, paths)
    assert "unknown account 'gone'" in str(err.value)
    assert err.value.hint is not None and "[[accounts]]" in err.value.hint
    assert config.load(paths) == kept
    with pytest.raises(ConfigError, match="unknown account 'gone'"):
        config.update(paths, lambda current: orphan)
    assert config.load(paths) == kept


def test_save_is_comment_lossy(paths: Paths) -> None:
    paths.config_file.write_text(TEMPLATE)
    config.save(config.load(paths), paths)
    text = paths.config_file.read_text()
    assert "#" not in text
    assert "sources" not in text


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("foo = 1\n", "foo"),
        ("[search]\nfoo = 1\n", "search.foo"),
        ("[[sources]]\nfolder = 'x'\nbar = 2\n", "sources[0].bar"),
    ],
)
def test_unknown_key_names_the_key(text: str, key: str) -> None:
    with pytest.raises(ConfigError, match=rf"unknown key: {re.escape(key)}"):
        config.loads(text)


def test_an_unknown_top_level_key_lists_the_sections() -> None:
    with pytest.raises(ConfigError) as caught:
        config.loads("foo = 1\n")
    assert caught.value.hint == config.UNKNOWN_SECTION_HINT
    assert "[telegram]" in config.UNKNOWN_SECTION_HINT
    assert "[[sources]]" in config.UNKNOWN_SECTION_HINT


def test_an_unknown_key_in_a_known_section_points_at_a_newer_build() -> None:
    """What a long-running MCP server sees after the CLI writes a key its build predates."""
    with pytest.raises(ConfigError) as caught:
        config.loads("[models]\nmax_seq_length_v2 = 1\n")
    hint = caught.value.hint
    assert hint is not None and "[models]" in hint and "restart" in hint


def test_an_unknown_source_key_names_the_keys_a_source_takes() -> None:
    with pytest.raises(ConfigError) as caught:
        config.loads("[[sources]]\nfolder = 'x'\nbar = 2\n")
    hint = caught.value.hint
    assert hint is not None and "folder" in hint and "comments" in hint


def test_a_wrong_type_leaves_the_hint_to_the_caller() -> None:
    """The message already names the key and the expected type; MCP fills the generic hint in."""
    with pytest.raises(ConfigError) as caught:
        config.loads("[search]\nk = '10'\n")
    assert caught.value.hint is None


def test_the_hint_survives_the_file_name_prefix(paths: Paths) -> None:
    paths.config_file.write_text("[models]\nnope = 1\n")
    with pytest.raises(ConfigError) as caught:
        config.load(paths)
    assert str(paths.config_file) in str(caught.value)
    assert caught.value.hint is not None and "[models]" in caught.value.hint


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("[search]\nk = '10'\n", "search.k"),
        ("[telegram]\napi_id = true\n", "telegram.api_id"),
        ("[units]\nwindow_gap_min = 1.5\n", "units.window_gap_min"),
        ("[models]\ndevice = 1\n", "models.device"),
        ("[[sources]]\nchat = true\n", r"sources\[0\].chat"),
        ("[[sources]]\nfolder = 'x'\ncomments = 'yes'\n", r"sources\[0\].comments"),
        ("search = 1\n", "search"),
        ("sources = 1\n", "sources"),
        ("sources = [1]\n", r"sources\[0\]"),
    ],
)
def test_wrong_type_names_the_key(text: str, key: str) -> None:
    with pytest.raises(ConfigError, match=rf"invalid value for {key}"):
        config.loads(text)


def test_float_field_accepts_integer_literal() -> None:
    value = config.loads("[search]\ndedup_overlap = 1\n").search.dedup_overlap
    assert value == 1.0 and isinstance(value, float)


@pytest.mark.parametrize(
    "text", ["[[sources]]\nsince = '2024'\n", "[[sources]]\nfolder = 'a'\nchat = 1\n"]
)
def test_source_needs_exactly_one_target(text: str) -> None:
    with pytest.raises(ConfigError, match=r"sources\[0\]: .*exactly one"):
        config.loads(text)


def test_source_since_accepts_bare_toml_date() -> None:
    cfg = config.loads("[[sources]]\nchat = 1\nsince = 2024-01-01\n")
    assert cfg.sources[0].since == "2024-01-01"


def test_duplicate_sources_rejected() -> None:
    with pytest.raises(ConfigError, match=r"sources\[1\]: duplicate source 'folder:A'"):
        config.loads("[[sources]]\nfolder = 'A'\n[[sources]]\nfolder = 'A'\n")


def test_invalid_toml_reports_file(paths: Paths) -> None:
    paths.config_file.write_text("[search\n")
    with pytest.raises(ConfigError, match=r"invalid TOML") as info:
        config.load(paths)
    assert str(paths.config_file) in str(info.value)


def test_source_ids_are_stable() -> None:
    assert Source(folder="Argentina").id == "folder:Argentina"
    assert Source(chat="@ru_georgia").id == "chat:@ru_georgia"
    assert Source(chat=123456789).id == "chat:123456789"
    assert Source(chat=123456789, account=DEFAULT_ACCOUNT).id == "chat:123456789"
    assert Source(chat=123456789, account="work").id == "work/chat:123456789"
    assert Source(chat="https://t.me/x", account="work").id == "work/chat:https://t.me/x"
    assert Source(folder="Argentina", account="work").id == "work/folder:Argentina"
    with pytest.raises(ValueError):
        Source()


def test_template_parses_to_defaults() -> None:
    assert config.loads(TEMPLATE) == Config()
    assert "[[sources]]" in TEMPLATE


def test_template_documents_accounts_and_the_account_of_a_source() -> None:
    """The commented examples are valid config once uncommented, accounts and all."""
    examples = [
        line.removeprefix("# ")
        for line in TEMPLATE.splitlines()
        if re.match(r"# (\[\[\w+\]\]$|\w+ = )", line)
    ]
    cfg = config.loads("\n".join(examples))
    assert cfg.accounts == [AccountCfg(name="work", label="work phone")]
    assert cfg.sources[1] == Source(
        chat="@ru_georgia", account="work", since="2024-01-01", comments=False
    )


# --- models.max_seq_length -------------------------------------------------------------------


def test_max_seq_length_defaults_to_512() -> None:
    assert ModelsCfg().max_seq_length == 512
    assert config.loads("").models.max_seq_length == 512
    assert config.loads(TEMPLATE).models.max_seq_length == 512


def test_max_seq_length_round_trips_through_save_and_load(paths: Paths) -> None:
    config.save(Config(models=ModelsCfg(max_seq_length=1024)), paths)
    assert "max_seq_length = 1024" in paths.config_file.read_text()
    assert config.load(paths).models.max_seq_length == 1024


@pytest.mark.parametrize("value", ["'512'", "512.0", "true"])
def test_max_seq_length_rejects_non_integers(value: str) -> None:
    with pytest.raises(ConfigError, match=r"invalid value for models\.max_seq_length"):
        config.loads(f"[models]\nmax_seq_length = {value}\n")


@pytest.mark.parametrize("value", [0, -1, -512])
def test_max_seq_length_rejects_non_positive(value: int) -> None:
    with pytest.raises(ConfigError, match=r"invalid value for models\.max_seq_length: .*positive"):
        config.loads(f"[models]\nmax_seq_length = {value}\n")


def test_positive_rule_leaves_other_numeric_keys_alone() -> None:
    """The rule is keyed by name, so a setting zero is meaningful for keeps accepting it."""
    assert config.loads("[search]\nrerank_top = 0\n").search.rerank_top == 0


def test_reaction_weight_defaults_and_round_trips(paths: Paths) -> None:
    assert SearchCfg().reaction_weight == 0.05
    assert config.loads("").search.reaction_weight == 0.05
    assert config.loads(TEMPLATE).search.reaction_weight == 0.05
    config.save(Config(search=SearchCfg(reaction_weight=0.2)), paths)
    assert "reaction_weight = 0.2" in paths.config_file.read_text()
    assert config.load(paths).search.reaction_weight == 0.2


def test_reaction_weight_takes_an_int_as_a_float() -> None:
    """A user writing ``0`` to switch the bonus off must not meet a type error."""
    off = config.loads("[search]\nreaction_weight = 0\n").search.reaction_weight
    assert off == 0.0 and isinstance(off, float)


@pytest.mark.parametrize("value", ["'0.05'", "true"])
def test_reaction_weight_rejects_non_numbers(value: str) -> None:
    with pytest.raises(ConfigError, match=r"invalid value for search\.reaction_weight: .*float"):
        config.loads(f"[search]\nreaction_weight = {value}\n")


def test_a_negative_reaction_weight_is_accepted_and_reads_as_off() -> None:
    """Documented as inert rather than refused: ``_with_reaction_bonus`` treats ``<= 0`` as off
    and hands back the reranker's own scores, so there is nothing to reject."""
    cfg = config.loads("[search]\nreaction_weight = -1.0\n")
    assert cfg.search.reaction_weight == -1.0


# --- [media] ---------------------------------------------------------------------------------


def test_media_defaults() -> None:
    assert MediaCfg() == MediaCfg(enabled=True, ocr=True, documents=True, max_download_mb=20)
    assert config.loads("").media == MediaCfg()
    assert config.loads(TEMPLATE).media == MediaCfg()
    assert Config().media == MediaCfg()


def test_media_round_trips_through_save_and_load(paths: Paths) -> None:
    cfg = Config(media=MediaCfg(enabled=False, ocr=False, documents=True, max_download_mb=5))
    config.save(cfg, paths)
    assert "max_download_mb = 5" in paths.config_file.read_text()
    assert config.load(paths) == cfg


@pytest.mark.parametrize(
    ("text", "key", "expected"),
    [
        ("[media]\nenabled = 1\n", "media.enabled", "bool"),
        ("[media]\nocr = 'yes'\n", "media.ocr", "bool"),
        ("[media]\ndocuments = 0\n", "media.documents", "bool"),
        ("[media]\nmax_download_mb = '20'\n", "media.max_download_mb", "int"),
        ("[media]\nmax_download_mb = 20.0\n", "media.max_download_mb", "int"),
        ("[media]\nmax_download_mb = true\n", "media.max_download_mb", "int"),
    ],
)
def test_media_rejects_wrong_types(text: str, key: str, expected: str) -> None:
    pattern = rf"invalid value for {re.escape(key)}: expected {expected}"
    with pytest.raises(ConfigError, match=pattern):
        config.loads(text)


@pytest.mark.parametrize("value", [0, -1])
def test_embed_batch_rejects_non_positive(value: int) -> None:
    with pytest.raises(ConfigError, match=r"invalid value for models\.embed_batch: .*positive"):
        config.loads(f"[models]\nembed_batch = {value}\n")


def test_embed_batch_defaults_to_what_tei_takes() -> None:
    assert config.loads("").models.embed_batch == 32
    assert config.loads("[models]\nembed_batch = 8\n").models.embed_batch == 8


@pytest.mark.parametrize("value", [0, -1])
def test_media_max_download_mb_rejects_non_positive(value: int) -> None:
    """Downloading nothing is what `enabled = false` says; a zero cap would say it by accident."""
    with pytest.raises(ConfigError, match=r"invalid value for media\.max_download_mb: .*positive"):
        config.loads(f"[media]\nmax_download_mb = {value}\n")


def test_media_is_a_known_section_with_its_own_unknown_key_hint() -> None:
    assert "[media]" in config.UNKNOWN_SECTION_HINT
    with pytest.raises(ConfigError, match=r"unknown key: media\.nope") as caught:
        config.loads("[media]\nnope = 1\n")
    assert caught.value.hint is not None and "[media]" in caught.value.hint


# --- remote models ---------------------------------------------------------------------------

PUBLIC = "https://api.example.com/v1"
REMOTE_KINDS = [
    pytest.param("models", "embed", "openai", "embed_dim = 1024\n", id="embed"),
    pytest.param("models", "rerank", "cohere", "", id="rerank"),
    pytest.param("media", "ocr", "azure", "", id="ocr"),
]


def _remote(
    section: str, kind: str, provider: str, extra: str, endpoint: str = PUBLIC, key: str = "KEY"
) -> str:
    """The config text of one remote model."""
    return (
        f"[{section}]\n"
        f'{kind}_provider = "{provider}"\n'
        f'{kind}_endpoint = "{endpoint}"\n'
        f'{kind}_api_key_env = "{key}"\n'
        f"{extra}"
    )


def test_every_model_is_local_and_unconfirmed_by_default(paths: Paths) -> None:
    old = "[models]\nembed = 'BAAI/bge-m3'\n[media]\nocr = true\n"
    for cfg in (Config(), config.loads(""), config.loads(TEMPLATE), config.loads(old)):
        assert cfg == Config()
        assert cfg.models.embed_provider == cfg.models.rerank_provider == "local"
        assert cfg.media.ocr_provider == "local"
        assert cfg.models.embed_consent == cfg.models.rerank_consent == cfg.media.ocr_consent == ""
    config.save(Config(), paths)
    assert config.load(paths) == Config()


def test_every_provider_and_auth_style_parses() -> None:
    for provider in get_args(EmbedProvider):
        cfg = config.loads(_remote("models", "embed", provider, "embed_dim = 1024\n"))
        assert cfg.models.embed_provider == provider
    for provider in get_args(RerankProvider):
        cfg = config.loads(_remote("models", "rerank", provider, ""))
        assert cfg.models.rerank_provider == provider
    for provider in get_args(OcrProvider):
        assert config.loads(_remote("media", "ocr", provider, "")).media.ocr_provider == provider
    for auth in get_args(RemoteAuth):
        cfg = config.loads(f"[models]\nembed_auth = '{auth}'\nrerank_auth = '{auth}'\n")
        assert cfg.models.embed_auth == cfg.models.rerank_auth == auth


def test_remote_settings_round_trip_through_save_and_load(paths: Paths) -> None:
    cfg = Config(
        models=ModelsCfg(
            embed="text-embedding-3-large",
            embed_provider="openai",
            embed_endpoint="https://res.openai.azure.com/openai/v1",
            embed_api_key_env="AZURE_KEY",
            embed_auth="api-key",
            embed_dim=1024,
            embed_send_dimensions=True,
            embed_consent="abc",
            rerank_provider="tei",
            rerank_endpoint="http://tei:8080",
            rerank_api_key_env="TEI_KEY",
            rerank_auth="api-key",
            rerank_consent="def",
        ),
        media=MediaCfg(
            ocr_provider="azure",
            ocr_endpoint="https://res.cognitiveservices.azure.com",
            ocr_api_key_env="OCR_KEY",
            ocr_consent="ghi",
        ),
    )
    config.save(cfg, paths)
    assert config.load(paths) == cfg


@pytest.mark.parametrize(
    ("section", "key", "allowed"),
    [
        ("models", "embed_provider", "local, openai"),
        ("models", "embed_auth", "bearer, api-key"),
        ("models", "rerank_provider", "local, cohere, tei, jev"),
        ("models", "rerank_auth", "bearer, api-key"),
        ("media", "ocr_provider", "local, azure"),
    ],
)
@pytest.mark.parametrize("value", ["'nope'", "''", "'LOCAL'", "1", "true", "['local']"])
def test_a_value_outside_the_choices_lists_them(
    section: str, key: str, allowed: str, value: str
) -> None:
    pattern = rf"invalid value for {section}\.{key}: expected one of {allowed}, got "
    with pytest.raises(ConfigError, match=pattern):
        config.loads(f"[{section}]\n{key} = {value}\n")


@pytest.mark.parametrize(("section", "kind", "provider", "extra"), REMOTE_KINDS)
def test_a_remote_provider_needs_an_endpoint(
    section: str, kind: str, provider: str, extra: str
) -> None:
    with pytest.raises(ConfigError, match=rf"{section}\.{kind}_endpoint is missing"):
        config.loads(_remote(section, kind, provider, extra, endpoint=""))


@pytest.mark.parametrize(
    "endpoint",
    ["api.example.com/v1", "ftp://api.example.com", "https://", "https://[bad/", "https://h:99999"],
)
def test_an_endpoint_must_be_an_http_url(endpoint: str) -> None:
    with pytest.raises(ConfigError, match=r"models\.rerank_endpoint: expected an http:// or"):
        config.loads(_remote("models", "rerank", "tei", "", endpoint=endpoint))


@pytest.mark.parametrize(
    ("endpoint", "why"),
    [
        ("https://someuser:hunter2@api.example.com/v1", "credentials"),
        ("https://hunter2@api.example.com/v1", "credentials"),
        ("http://someuser:hunter2@tei:8080", "credentials"),
        ("https://api.example.com/v1?key=hunter2", "query string"),
        ("https://api.example.com/v1?", "query string"),
        ("https://api.example.com/v1#hunter2", "fragment"),
    ],
)
def test_an_endpoint_holds_nothing_but_the_base_url(endpoint: str, why: str) -> None:
    with pytest.raises(ConfigError, match=rf"models\.rerank_endpoint: .*{why}") as caught:
        config.loads(_remote("models", "rerank", "tei", "", endpoint=endpoint))
    said = f"{caught.value} {caught.value.hint}"
    assert "hunter2" not in said and "someuser" not in said


@pytest.mark.parametrize(("section", "kind", "provider", "extra"), REMOTE_KINDS)
def test_a_public_host_needs_https_and_a_key(
    section: str, kind: str, provider: str, extra: str
) -> None:
    config.loads(_remote(section, kind, provider, extra))
    with pytest.raises(ConfigError, match=rf"{section}\.{kind}_endpoint: .* https://") as caught:
        config.loads(_remote(section, kind, provider, extra, endpoint="http://api.example.com/v1"))
    assert caught.value.hint == config.PRIVATE_HOST_HINT
    with pytest.raises(ConfigError, match=rf"{section}\.{kind}_api_key_env is missing") as caught:
        config.loads(_remote(section, kind, provider, extra, key=""))
    assert caught.value.hint == config.PRIVATE_HOST_HINT


PRIVATE_URLS = [
    "http://localhost:8080/v1",
    "http://127.0.0.1:8080",
    "http://127.8.8.8",
    "http://[::1]:8080",
    "http://tei",
    "http://tei-embed_1:80/v1",
    "http://TEI",
    "http://homeserver.tail1234.ts.net:8080",
    "http://100.64.0.1",
    "http://100.127.255.254",
    "http://10.1.2.3",
    "http://172.16.0.1",
    "http://172.31.255.254",
    "http://192.168.1.1",
]


@pytest.mark.parametrize("url", PRIVATE_URLS)
def test_a_private_host_needs_neither_https_nor_a_key(url: str) -> None:
    assert is_private_host(url)
    cfg = config.loads(_remote("models", "rerank", "tei", "", endpoint=url, key=""))
    assert cfg.models.rerank_endpoint == url


@pytest.mark.parametrize(
    "url",
    [
        "https://api.example.com",
        "http://8.8.8.8",
        "http://134744072",  # 8.8.8.8 as one number, not a single-label name
        "http://0x08080808",
        "http://100.63.255.255",
        "http://100.128.0.1",
        "http://172.32.0.1",
        "http://192.169.0.1",
        "http://[2001:db8::1]",
        "http://ts.net",
        "http://evil-ts.net",
        "http://box.ts.net.evil.com",
        "http://localhost.evil.com",
        "http://localhost@evil.com",
        "http://evil\u3002com",  # an ideographic full stop, which IDNA reads as a dot
        "http://evil%2ecom",
        "http://[bad",
        "http://",
        "",
        "tei",
    ],
)
def test_any_other_host_is_public(url: str) -> None:
    assert not is_private_host(url)


@pytest.mark.parametrize("value", [0, -1])
def test_a_remote_embedder_needs_its_vector_width(value: int) -> None:
    text = _remote("models", "embed", "openai", f"embed_dim = {value}\n")
    with pytest.raises(ConfigError, match=r"invalid value for models\.embed_dim: .*positive"):
        config.loads(text)


def test_a_local_provider_leaves_the_remote_settings_unchecked() -> None:
    """Switching back to ``local`` must not require clearing what the remote one was given."""
    text = _remote("models", "embed", "local", "", endpoint="http://api.example.com", key="")
    assert config.loads(text).models.embed_provider == "local"


# --- [research] ------------------------------------------------------------------------------


def test_research_defaults_keep_research_off() -> None:
    assert ResearchCfg() == ResearchCfg(
        enabled=False,
        chat_search=False,
        post_search=False,
        paid_stars_max=0,
        max_depth=2,
        max_candidates=50,
        probe_limit=20,
        since_days=365,
        max_messages_per_run=5000,
        run_budget_s=300,
    )
    assert config.loads("").research == ResearchCfg()
    assert config.loads(TEMPLATE).research == ResearchCfg()
    assert Config().research == ResearchCfg()


def test_research_round_trips_through_save_and_load(paths: Paths) -> None:
    cfg = Config(research=ResearchCfg(enabled=True, post_search=True, paid_stars_max=10))
    config.save(cfg, paths)
    text = paths.config_file.read_text()
    assert "[research]" in text and "paid_stars_max = 10" in text
    assert config.load(paths) == cfg


def test_research_limits_copy_the_configured_bounds() -> None:
    cfg = ResearchCfg(
        max_depth=3,
        max_candidates=7,
        probe_limit=4,
        since_days=30,
        max_messages_per_run=100,
        run_budget_s=60,
    )
    assert cfg.limits() == ResearchLimits(
        max_depth=3,
        max_candidates=7,
        probe_limit=4,
        since_days=30,
        max_messages_per_run=100,
        run_budget_s=60,
    )
    assert ResearchCfg().limits() == ResearchLimits()


@pytest.mark.parametrize("key", sorted(RESEARCH_LIMIT_MAX))
def test_research_bounds_reject_a_value_outside_one_to_the_ceiling(key: str) -> None:
    """A huge ``since_days`` once reached date arithmetic and crashed every later call of the
    session it started; every limit is a whole number from 1 to its ceiling."""
    high = RESEARCH_LIMIT_MAX[key]
    for value in (0, -1, high + 1, 10**30):
        with pytest.raises(
            ConfigError,
            match=rf"invalid value for research\.{key}: must be a whole number from 1 to",
        ):
            config.loads(f"[research]\n{key} = {value}\n")
    assert getattr(config.loads(f"[research]\n{key} = {high}\n").research, key) == high


def test_paid_stars_max_takes_zero_and_refuses_a_negative() -> None:
    assert config.loads("[research]\npaid_stars_max = 0\n").research.paid_stars_max == 0
    with pytest.raises(ConfigError, match=r"research\.paid_stars_max: expected a non-negative"):
        config.loads("[research]\npaid_stars_max = -5\n")


@pytest.mark.parametrize(
    ("text", "key", "expected"),
    [
        ("[research]\nenabled = 1\n", "research.enabled", "bool"),
        ("[research]\npost_search = 'no'\n", "research.post_search", "bool"),
        ("[research]\nmax_depth = 2.0\n", "research.max_depth", "int"),
    ],
)
def test_research_rejects_wrong_types(text: str, key: str, expected: str) -> None:
    with pytest.raises(
        ConfigError, match=rf"invalid value for {re.escape(key)}: expected {expected}"
    ):
        config.loads(text)


def test_research_is_a_known_section() -> None:
    assert "[research]" in config.UNKNOWN_SECTION_HINT
    with pytest.raises(ConfigError, match=r"unknown key: research\.nope"):
        config.loads("[research]\nnope = 1\n")


# --- README ----------------------------------------------------------------------------------


def _readme_config_block() -> str:
    """The single ```toml fence of README's Configuration section."""
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```toml\n(.*?)^```\n", text, re.DOTALL | re.MULTILINE)
    assert len(blocks) == 1, f"expected one toml block in README, found {len(blocks)}"
    return str(blocks[0])


def test_readme_config_block_is_the_template_verbatim() -> None:
    """README documents the file `config init` writes, so drift between the two is a bug."""
    assert _readme_config_block() == TEMPLATE


def test_readme_documents_every_config_key() -> None:
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    for section in config._SECTIONS:
        for field in dataclasses.fields(getattr(Config(), section)):
            assert f"`{section}.{field.name}`" in text, f"{section}.{field.name} is undocumented"


# --- config lock -----------------------------------------------------------------------------


def _free(path: Path) -> bool:
    """Whether a fresh descriptor — another process, as far as ``flock`` is concerned — can take
    the lock right now."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
    return True


def test_config_lock_is_exclusive_and_blocks_until_released(paths: Paths) -> None:
    entered = threading.Event()

    def other_process() -> None:
        with config.ConfigLock(paths):
            entered.set()

    waiter = threading.Thread(target=other_process)
    with config.ConfigLock(paths) as lock:
        assert lock.path == paths.config_lock_file and lock.path.is_file()
        assert stat.S_IMODE(lock.path.stat().st_mode) == 0o600
        assert not _free(lock.path)
        waiter.start()
        assert not entered.wait(0.2)
    waiter.join(5)
    assert entered.is_set()
    assert _free(paths.config_lock_file) and paths.config_lock_file.is_file()


def test_update_applies_the_change_to_the_stored_config_under_the_lock(paths: Paths) -> None:
    stored = Config(telegram=TelegramCfg(api_id=1, api_hash="h"), sources=[Source(chat="@a")])
    config.save(stored, paths)
    seen: list[Config] = []

    def add_b(current: Config) -> Config:
        seen.append(current)
        assert not _free(paths.config_lock_file)
        return dataclasses.replace(current, sources=[*current.sources, Source(chat="@b")])

    updated = config.update(paths, add_b)
    assert seen == [stored]
    assert updated.sources == [Source(chat="@a"), Source(chat="@b")]
    assert config.load(paths) == updated
    assert _free(paths.config_lock_file)
    assert stat.S_IMODE(paths.config_file.stat().st_mode) == 0o600


def test_update_starts_from_the_defaults_without_a_file(paths: Paths) -> None:
    assert not paths.config_file.exists()
    updated = config.update(paths, lambda current: dataclasses.replace(current, sources=[]))
    assert updated == Config() and config.load(paths) == Config()


def test_update_leaves_the_file_alone_and_frees_the_lock_when_the_change_fails(
    paths: Paths,
) -> None:
    config.save(Config(sources=[Source(chat="@a")]), paths)
    before = paths.config_file.read_text()

    def broken(current: Config) -> Config:
        raise ValueError("no")

    with pytest.raises(ValueError, match="no"):
        config.update(paths, broken)
    assert paths.config_file.read_text() == before
    assert _free(paths.config_lock_file)
    paths.config_file.write_text("[search\n")
    with pytest.raises(ConfigError, match="invalid TOML"):
        config.update(paths, lambda current: current)
    assert _free(paths.config_lock_file)


# --- logging ---------------------------------------------------------------------------------


def _stream_handlers() -> list[logging.StreamHandler]:  # type: ignore[type-arg]
    return [h for h in logging.getLogger().handlers if isinstance(h, logging.StreamHandler)]


def test_setup_logging_uses_stderr_and_file_never_stdout(paths: Paths, clean_logging: None) -> None:
    setup_logging(paths, "DEBUG")
    handlers = _stream_handlers()
    assert all(h.stream is not sys.stdout for h in handlers)
    assert any(h.stream is sys.stderr for h in handlers)
    files = [h for h in handlers if isinstance(h, RotatingFileHandler)]
    assert len(files) == 1
    assert files[0].baseFilename == str(paths.log_file)
    assert (files[0].maxBytes, files[0].backupCount) == (5 * 1024 * 1024, 3)
    assert logging.getLogger().level == logging.DEBUG
    assert logging.getLogger("telethon").level == logging.INFO


def test_setup_logging_without_stderr_writes_file_only(paths: Paths, clean_logging: None) -> None:
    before = _stream_handlers()
    setup_logging(paths, logging.INFO, stderr=False)
    added = [h for h in _stream_handlers() if h not in before]
    assert [type(h) for h in added] == [RotatingFileHandler]
    logging.getLogger("grepogram.test").info("hello file %s", redact("секрет"))
    for handler in added:
        handler.flush()
    text = paths.log_file.read_text()
    assert "hello file" in text
    assert "секрет" not in text


def test_setup_logging_twice_replaces_handlers(paths: Paths, clean_logging: None) -> None:
    root = logging.getLogger()
    previous = root.level
    setup_logging(paths)
    count = len(root.handlers)
    setup_logging(paths, "WARNING")
    assert len(root.handlers) == count
    shutdown_logging()
    assert len(root.handlers) == count - 2
    assert root.level == previous


def test_setup_logging_rejects_unknown_level(paths: Paths) -> None:
    with pytest.raises(ValueError, match="unknown log level"):
        setup_logging(paths, "LOUD")


def test_redact_hides_content_but_stays_stable() -> None:
    text = "открыть счёт без DNI в Galicia"
    out = redact(text)
    assert "Galicia" not in out and "счёт" not in out
    assert out == redact(text)
    assert out != redact(text + "!")
    assert out.startswith(f"<{len(text)} chars #")
    assert redact("") == redact(None) == "<empty>"


# --- added by the review fixes --------------------------------------------------------------


def test_ensure_dirs_leaves_an_existing_directory_alone(tmp_path: Path) -> None:
    paths = Paths.macos_default(tmp_path / "home")
    paths.log_dir.mkdir(parents=True)
    paths.log_dir.chmod(0o755)
    paths.ensure_dirs()
    assert file_mode(paths.log_dir) == 0o755
    assert file_mode(paths.config_file.parent) == 0o700
    assert file_mode(paths.db_file.parent) == 0o700


def test_save_creates_the_directories_on_a_fresh_machine(tmp_path: Path) -> None:
    paths = Paths.under(tmp_path / "new" / "home")
    config.save(Config(telegram=TelegramCfg(api_id=1, api_hash="h")), paths)
    assert config.load(paths).telegram.api_id == 1
    assert file_mode(paths.config_file) == 0o600
    assert file_mode(paths.config_file.parent) == 0o700


def test_write_private_cleans_up_when_writing_fails(
    paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths.config_file.write_text("original")

    def broken(fd: int, *args: object, **kwargs: object) -> object:
        os.close(fd)
        raise OSError("disk full")

    monkeypatch.setattr(os, "fdopen", broken)
    with pytest.raises(OSError, match="disk full"):
        config.write_private(paths.config_file, "new")
    assert paths.config_file.read_text() == "original"
    assert list(paths.config_file.parent.iterdir()) == [paths.config_file]


# --- query and sync embedders -----------------------------------------------------------------


def test_the_query_and_sync_embedders_default_to_the_bulk_one() -> None:
    models = Config().models
    assert (models.query_provider, models.local_backend, models.onnx_file) == ("same", "torch", "")
    assert models.sync_embedder == "bulk"


def test_a_local_query_embedder_with_onnx_and_query_sync_loads() -> None:
    cfg = config.loads(
        '[models]\nquery_provider = "local"\nlocal_backend = "onnx"\n'
        'onnx_file = "/models/bge/model_qint8.onnx"\nsync_embedder = "query"\n'
    )
    assert cfg.models.local_backend == "onnx"
    assert config.loads(config.dumps(cfg)) == cfg


def test_the_query_sync_embedder_needs_a_local_query_provider() -> None:
    with pytest.raises(config.ConfigError, match="query_provider"):
        config.loads('[models]\nsync_embedder = "query"\n')


@pytest.mark.parametrize("key", ["query_provider", "local_backend", "sync_embedder"])
def test_unknown_embedder_choices_are_refused(key: str) -> None:
    with pytest.raises(config.ConfigError, match=f"models.{key}: expected one of"):
        config.loads(f'[models]\n{key} = "gpu"\n')


@pytest.mark.parametrize(("section", "kind"), [("models", "embed"), ("media", "ocr")])
@pytest.mark.parametrize("endpoint", [PUBLIC, "http://localhost:8080/v1"])
def test_a_key_in_place_of_the_variable_name_is_refused_without_echoing_it(
    section: str, kind: str, endpoint: str
) -> None:
    provider = "openai" if kind == "embed" else "azure"
    extra = "embed_dim = 8\n" if kind == "embed" else ""
    text = _remote(section, kind, provider, extra, endpoint, key="sk-SECRET123")
    with pytest.raises(ConfigError, match=rf"{section}\.{kind}_api_key_env") as caught:
        config.loads(text)
    assert "SECRET123" not in f"{caught.value} {caught.value.hint}"


def test_httpx_never_logs_a_request_url(tmp_path: Path) -> None:
    setup_logging(Paths.under(tmp_path), "DEBUG")
    assert logging.getLogger("httpx").level >= logging.WARNING
