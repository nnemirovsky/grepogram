# Remote models

## Overview

grepogram runs `bge-m3`, `bge-reranker-v2-m3` and macOS Vision OCR on the machine that hosts it,
so it needs a Mac or a strong CPU/GPU box. This plan makes each of the three models optionally
remote:

1. **Remote embedder**: any OpenAI-compatible `/embeddings` endpoint (Azure OpenAI, OpenAI,
   text-embeddings-inference, Infinity, Ollama, vLLM).
2. **Remote rerankers**: a Cohere-style `/rerank` endpoint (Cohere on Azure AI Foundry, Jina,
   Infinity), TEI's own `/rerank`, and a native client for TypeSafe's Jev decision model through
   both TypeSafe's API and Cloudflare Workers AI (`typesafe/jev`). A small RU/EN eval picks the
   default.
3. **Remote OCR**: Azure AI Document Intelligence `prebuilt-read`, so a Linux host gets photo OCR.
4. **Separate bulk and query embedders**: the long backfill and re-embeds run on a cloud
   endpoint, while queries (and, optionally, the small incremental embedding after each sync)
   run on a local CPU-optimised copy of the **same model** (ONNX, int8). Vectors from different
   models are not comparable, so both sides always use the one configured model id, and a parity
   check measures that the local copy really lands in the stored vector space before dense
   search trusts it. Queries then never leave the machine and search works offline.

Everything remote is **opt-in**. A config edit alone sends nothing anywhere: each remote model
needs a confirmation through `grepogram models remote`, which follows the consent rule in
CLAUDE.md (typed code at a terminal, `--confirm <token>` for an agent) and records a fingerprint
bound to the provider, the full endpoint URL and the model. Change any of them and the model
stops until it is confirmed again. Once confirmed, **all indexed chats are sent, private chats
included** (the user chose this over excluding them), and the confirmation summary says so in
plain words.

The companion plan `20261218-http-mcp.md` (stateless HTTP MCP and a deploy recipe for homeserver)
shares no code with this one and ships separately. Cloud-native hosting is out of scope for both.

## Context (from discovery)

- `grepogram/embed.py`: `Embedder` protocol (`name`, `dim`, `embed`, `embed_query`),
  `BgeM3Embedder`, `FakeEmbedder`, `load_embedder(cfg)`, `ModelUnavailable`.
- `grepogram/rerank.py`: `Reranker` protocol (`name`, `score(query, texts)`), `BgeReranker`,
  `FakeReranker`, `load_reranker(cfg)`.
- `grepogram/search.py`: `dense_units` (`:254-265`) turns `ModelUnavailable` at load and
  `EmbeddingSpaceMismatch` into `DenseUnavailable`, but nothing raised by `embed_query`;
  `_rerank` (`:689-694`) catches only `ModelUnavailable`. `_with_reaction_bonus` normalises the
  reranker's scores.
- `grepogram/index.py`: `embed_dirty_units` (`:291-327`, slices of `EMBED_BATCH = 256`),
  `check_embedding_space`; `db.META_EMBED_MODEL` + the `unit_vec` width identify the vector space.
  Its callers: `sync._embed_after_sync` (`sync.py:1901-1928`, shared by CLI `sync`, MCP `sync`,
  `mcp._auto_sync` and `research.running.run`), `cli._embed_imported` (`cli.py:853-866`),
  `cli.embed_cmd` (`cli.py:913-921`).
- `grepogram/extract.py`: `registry()` re-derived on every call; `media.py:181` is its one caller;
  `media._extract_one` (`media.py:367-386`) downloads before extracting; previously unsupported
  media comes back only with `extract --retry-failed` (`media.py:124-126`).
- `grepogram/models.py`: `ModelsCfg`, `MediaCfg`, `SearchCfg.rerank_top = 40`.
  `grepogram/config.py`: flat `_section` parsing; `_checked` (`:335-352`) supports only
  bool/int/float/str; `to_dict` writes every field on `save`.
- `grepogram/cli.py`: the confirmation pattern of `accounts_rm` (`:1446`), `_needs_confirmation`
  (`:2318`), `_with_confirm` (`:2346`), `NoTerminal` (`:160`), `CONFIRM_EXIT`.
- Embedder call sites split cleanly already: the embedding passes take `AppState.embedder`
  (`mcp.py` `_auto_sync`, `sync`, `research_run`) and `cli._optional_embedder` (`cli.py:471`,
  for `sync` and `import`); search takes `AppState.load_embedder` (`mcp.py:804`) or
  `embed.load_embedder` through `search.dense_units`.
- `grepogram/mcp.py`: `AppState.load_embedder` / `load_reranker` (`:489-520`) cache the model
  **and a failed load for the life of the process**; `MODEL_HINT` (`:162`) and the `AppState`
  docstring say so; `TOOL_ERRORS` (`:201`) and `AUTO_SYNC_ERRORS` (`:223`).
- `grepogram/log.py`: `httpx` is in `NOISY_LOGGERS` at INFO.
- `plugin/scripts/consent-gate.sh`, `tests/test_plugin.py`, `PRIVACY.md`.
- Dependencies: `httpx` is locked through `mcp`, not declared.

## Development Approach

- **testing approach**: Regular (code first, then tests in the same task)
- complete each task fully before moving to the next
- make small, focused changes
- **CRITICAL: every task MUST include new/updated tests** for code changes in that task
  - tests are not optional - they are a required part of the checklist
  - write unit tests for new functions/methods
  - write unit tests for modified functions/methods
  - add new test cases for new code paths
  - update existing test cases if behavior changes
  - tests cover both success and error scenarios
- **CRITICAL: all tests must pass before starting next task** - no exceptions
- **CRITICAL: update this plan file when scope changes during implementation**
- run after each change: `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`,
  `uv run mypy`
- maintain backward compatibility: a config without the new keys behaves exactly as today

## Testing Strategy

- **unit tests**: required for every task. No test touches the network: HTTP clients are tested
  through `httpx.MockTransport`; recorded response shapes live in `tests/fixtures/remote/`.
- **no e2e/UI suite** in this project. Real endpoints are exercised by hand and by the eval
  (Post-Completion), never by CI.
- CI installs no extras and sets `GREPOGRAM_FAKE_MODELS=1`; the remote loaders are tested by
  unsetting it inside the test, as `tests/test_embed.py` does for the real loader.

## Progress Tracking

- mark completed items with `[x]` immediately when done
- add newly discovered tasks with ➕ prefix
- document issues/blockers with ⚠️ prefix
- update plan if implementation deviates from original scope
- keep plan in sync with actual work done

## Solution Overview

- **One small HTTP layer** (`grepogram/remote.py`) shared by every remote model: an `httpx`
  client with timeouts, the API key read from an environment variable the config names, three
  auth styles, retries on 429/5xx honouring `Retry-After`, and errors whose text carries the
  status and endpoint host only, never a request or response body. Message text never reaches
  the log from this layer, at any level.
- **Remote models are more implementations of the existing protocols.** The loaders dispatch on
  a provider key; search, indexing and extraction keep their shape. An unconfirmed remote model
  raises `ModelUnavailable` at load (or stays out of the extractor registry), so the existing
  degrade paths apply.
- **A failure at use time degrades too.** `RemoteError` raised by `embed_query`, `score` or an
  embedding slice is caught where the code already degrades: dense search → lexical, rerank →
  fused order, the embedding pass → stops after the last committed slice and leaves the rest
  for the next run. `TOOL_ERRORS` and `AUTO_SYNC_ERRORS` list it as a backstop.
- **Loading never touches the network.** A remote embedder takes its width from `embed_dim`, so
  a cached load failure in `AppState` is always a configuration problem. `AppState` keys its
  cache by a fingerprint of the model settings and reloads when the config changes, so a
  long-running server picks up a confirmation without a restart.
- **Vector-space identity stays `Embedder.name` = the configured model id.** TEI serving
  `BAAI/bge-m3` produces the same space as the local model, so switching between them needs no
  re-embed; switching to `text-embedding-3-large` does, and `meta.embed_model` enforces it.
- **Bulk and query embedders are one model in two places.** `[models] embed` stays the single
  model id and the vector-space identity. `embed_provider` chooses where the bulk work runs
  (`grepogram embed`, `--reembed`); `query_provider = "local"` answers queries with a local copy
  of that model, optionally through ONNX int8 on the CPU; `sync_embedder` chooses which of the
  two embeds the units a sync adds. Because both sides share the id, a config that pairs two
  different models cannot be written. What the id cannot catch (another quantization, a model
  revision, a provider that does not normalise) the **parity check** catches: on first use the
  query embedder re-embeds a few stored units and compares them with their stored vectors;
  below `QUERY_PARITY_MIN` dense search turns off with the measured value in the warning, the
  same way a space mismatch does today. With `sync_embedder = "query"` the same check gates the
  writes: until it passes, a sync leaves its units unembedded for `grepogram embed`, since
  query-side vectors in an unverified space would poison the index and later pass their own
  check. The result is kept in `meta` per settings fingerprint,
  so a one-shot CLI search does not pay for it every time. For a remote bulk embedder this was
  replaced in Task 14: only searches reuse the result, and a failure is not final.
- **Consent is a fingerprint in `config.toml`**: `sha256(kind | provider | normalized endpoint
  URL | model)`, and for the embedder also what the config keeps from it, truncated, written by `grepogram models remote` under `ConfigLock` and
  recomputed by the loader. The key and auth style are not part of it. Like every token in this
  project it proves only that what was confirmed is what runs: an agent with file-edit access
  could write it by hand, and the human gate for an agent is the harness permission prompt that
  the plugin hook raises for the command. PRIVACY.md and CLAUDE.md say this plainly.

## Technical Details

### Config

`[models]` gains flat keys (the parser handles flat sections only):

```toml
[models]
embed = "BAAI/bge-m3"                  # model id; for a remote provider, the model or deployment
rerank = "BAAI/bge-reranker-v2-m3"
device = "auto"
max_seq_length = 512
embed_provider = "local"               # local | openai
embed_endpoint = ""                    # e.g. https://res.openai.azure.com/openai/v1
embed_api_key_env = ""                 # name of the env var holding the key
embed_auth = "bearer"                  # bearer | api-key
embed_dim = 0                          # vector width; required for a remote embedder
embed_send_dimensions = false          # send `dimensions` (text-embedding-3-*); others reject it
embed_batch = 32                       # texts per remote request; TEI takes 32 by default
embed_consent = ""                     # written by `grepogram models remote`, never by hand
query_provider = "same"                # same (the bulk embedder) | local (same model, on this machine)
local_backend = "torch"                # torch | onnx  (onnx: CPU-optimised, int8 when the file is)
onnx_file = ""                         # ONNX file of the `embed` model, e.g. onnx/model_qint8.onnx
sync_embedder = "bulk"                 # bulk | query: who embeds the units a sync adds
rerank_provider = "local"              # local | cohere | tei | jev
rerank_endpoint = ""
rerank_api_key_env = ""
rerank_auth = "bearer"
rerank_consent = ""
```

`[media]` gains `ocr_provider = "local"` (`local | azure`), `ocr_endpoint`, `ocr_api_key_env`,
`ocr_consent`; Azure OCR always authenticates with `Ocp-Apim-Subscription-Key`.

Validation, in `config.from_dict`:
- a provider value outside its `Literal` is a `ConfigError` listing the allowed values;
- a remote provider needs an endpoint. `http://` and an empty `api_key_env` are allowed only
  for a **private host**: loopback, a single-label name (a compose service such as `tei`), a
  `*.ts.net` name, `100.64.0.0/10` (Tailscale), or an RFC 1918 address. Every other host needs
  `https://` and an `api_key_env`;
- `embed_dim > 0` for a remote embedder;
- `embed_batch > 0` (not part of the consent fingerprint);
- `sync_embedder = "query"` needs `query_provider = "local"`. A missing `onnx` extra is
  not a config error: the model is `ModelUnavailable` naming it.

### Wire formats

- **OpenAI embeddings**: `POST {endpoint}/embeddings` `{"model", "input": [..], "dimensions"?}`
  → `data[i].embedding`, ordered by `data[i].index`. An `embed` call is split into requests of
  at most `embed_batch` inputs (default 32, TEI's `--max-client-batch-size`), each with its own
  retry budget; one that fails fails the call, so the slice of `EMBED_BATCH` (256) it belongs to
  is not written and earlier slices stay. The `--reembed` probe is one request of that size.
  Vectors are normalised locally like `BgeM3Embedder`'s; a width other than `embed_dim` is a
  `RemoteError`.
- **Cohere rerank**: `POST {endpoint}/rerank` `{"model", "query", "documents", "top_n":
  len(documents)}` → `results[{index, relevance_score}]`.
- **TEI rerank**: `POST {endpoint}/rerank` `{"query", "texts", "raw_scores": false, "truncate":
  true}` → `[{index, score}]`, in requests of at most 32 texts (TEI's limit; each pair is scored
  on its own, so the scores share one scale), all within one query-time budget. A Cohere-style
  endpoint gets one request.
- **Jev**: one call per search with one `noul` (yes/no) question per candidate; the
  yes-probability (`answers.<id>.noul`, 0..1) is the score. `rerank_endpoint` is the full URL the
  call is posted to and `rerank` is the model sent. The style follows the endpoint host:
  `api.typesafe.ai` / `api.us.typesafe.ai` → `{"model", "state", "questions"}`;
  `api.cloudflare.com` (`.../accounts/{account}/ai/run`) → `{"model", "input": {"state",
  "questions"}}`; any other host is `ModelUnavailable`. `state` is `{"query", "passages": {"p0":
  text, ...}}` and each question only points at `passages.pN`, so candidate text is never part of
  the instructions; the wording follows LiteLLM's JevRank. Checked against `docs.typesafe.ai`
  (api, models) and the Workers AI model page and JSON schemas: no limit on the number of
  questions; TypeSafe allows 32k tokens for state + one question and 64k for state + all, Workers
  AI states 32k, so the whole call is kept under 32k (1.5 characters per token, 2k margin), the
  longest candidates cut first. Unverified against the live APIs: whether `/ai/run` wraps the
  answer in `result`/`success` (both accepted), Workers AI's way of counting its 32k, the real
  token cost of Russian text.
- **Azure Document Intelligence Read**: `POST {endpoint}/documentintelligence/documentModels/
  prebuilt-read:analyze?api-version=2024-11-30` with the image bytes → `202` +
  `Operation-Location`; poll until `succeeded`; `analyzeResult.content`, capped by
  `EXTRACT_MAX_CHARS`.

### Retry budgets

- Query time (`embed_query`, `score`): one retry, 5 s in all, so a search falls back quickly.
- Background (embedding pass, OCR): three tries, `Retry-After` honoured, 30 s in all.
- 401/403, and 429 after its retries, raise `RemoteAuthError` / `RemoteQuotaError`
  (subclasses of `RemoteError`): the embedding pass and the OCR pass stop on them instead of
  failing item after item.

### The consent command

- `grepogram models status [--json]`: per kind (embed, rerank, ocr) the provider, endpoint,
  model and whether it is confirmed. Read-only.
- `grepogram models remote [--embed] [--rerank] [--ocr] [--json] [--confirm TOKEN]`. With no
  kind flag it covers every kind whose provider is remote and unconfirmed; none such is an
  error. Built like `accounts_rm`: the summary is rebuilt under `ConfigLock`, then
  `_needs_confirmation` / `_with_confirm` / `NoTerminal` decide. The **token-bound summary**
  names, per kind, the provider, endpoint, model and what is sent:
  - every indexed message's text, private chats and other people's messages included;
  - every search query, unless `query_provider = "local"`;
  - with `sync_embedder = "query"`, only what `grepogram embed` sends, not each sync's units;
  - the messages of chats a research run adds, which are indexed like any other;
  - photos, for OCR.

  Live counts (units and characters a full re-embed would send) are printed **outside** the
  token-bound text, so a sync between asking and confirming does not stale the token. For
  `--ocr` the output also says that photos already parked as unsupported come back only with
  `grepogram extract --retry-failed`. Confirmed: fingerprints written through `config.update`.
- `grepogram models local [--embed] [--rerank] [--ocr]`: clears the fingerprint only; the
  provider keys stay, so the model degrades until confirmed again. No confirmation needed.

## What Goes Where

- **Implementation Steps** (`[ ]` checkboxes): code, tests and docs in this repository.
- **Post-Completion** (no checkboxes): provisioning, Keychain items, running the eval on the
  real index, choosing the default reranker, releasing.

## Implementation Steps

### Task 1: Remote model settings in the config

**Files:**
- Modify: `grepogram/models.py`
- Modify: `grepogram/config.py`
- Create: `grepogram/remote.py` (only `is_private_host` here)
- Modify: `tests/test_config.py`, `README.md` (the config block and key table, which tests pin to `TEMPLATE`)

- [x] add the keys above to `ModelsCfg` and `MediaCfg`, providers typed as `Literal`s in
  `models.py` (`EmbedProvider`, `RerankProvider`, `RemoteAuth`, `OcrProvider`)
- [x] teach `config._checked` `Literal` fields (`typing.get_origin` / `get_args`): a `str`
  among the allowed values, else `ConfigError` listing them
- [x] `remote.is_private_host(url)` (loopback, single-label, `*.ts.net`, `100.64.0.0/10`,
  RFC 1918) and the validation rules above in `from_dict`
- [x] add the keys, commented, to `TEMPLATE`; a config without them loads as today
- [x] write tests: defaults round-trip, every provider parses, `save` → `load` keeps the keys
- [x] write tests: unknown provider, missing endpoint, public `http://`, public host without a
  key, private hosts of every kind accepted without a key, `embed_dim <= 0`
- [x] run tests - must pass before next task

### Task 2: Shared HTTP layer

**Files:**
- Modify: `grepogram/remote.py`
- Modify: `grepogram/log.py`
- Modify: `grepogram/embed.py` (`ModelUnavailable` moved to `remote.py`, re-exported),
  `grepogram/config.py` and `tests/test_config.py` (refused endpoint URLs)
- Modify: `pyproject.toml`, `uv.lock`
- Create: `tests/test_remote.py`

- [x] declare `httpx` as a direct dependency; `uv lock`
- [x] `remote.client(endpoint, api_key_env, auth, transport=None)`: timeouts, the auth header
  (`Authorization: Bearer`, `api-key`, or `Ocp-Apim-Subscription-Key`), the key read from the
  env var at load; a missing variable raises `ModelUnavailable` naming the variable, never a
  value
- [x] `remote.post_json(...)` with the two retry budgets above; `RemoteError(host, status)`,
  `RemoteAuthError`, `RemoteQuotaError`; nothing from a body in the exception or the log
- [x] `remote.fingerprint(kind, provider, endpoint, model)` over the normalized URL (scheme,
  host, port, path; no query string, no trailing slash) and `remote.confirmed(cfg, kind)`
- [x] move `httpx` to WARNING in `log.NOISY_LOGGERS`
- [x] write tests: headers per auth style, retry then success, retries exhausted, 4xx not
  retried, 401/403 → `RemoteAuthError`, 429 exhausted → `RemoteQuotaError`, query-time budget
  shorter than background
- [x] write tests: fingerprint changes with path, host, model and provider, not with the key
  or a trailing slash; a body with message-like text stays out of the exception and the log
- [x] ➕ `config.from_dict` refuses a remote endpoint with credentials, a query string or a
  fragment, without echoing it
- [x] ➕ redirects are never followed; `remote.request` is the retrying call under `post_json`,
  for the OCR submit and poll
- [x] run tests - must pass before next task

### Task 3: `grepogram models` and its consent gate

**Files:**
- Modify: `grepogram/cli.py`, `grepogram/db.py` (`unit_totals`)
- Modify: `plugin/scripts/consent-gate.sh`
- Modify: `tests/test_cli.py`, `tests/test_plugin.py`, `PRIVACY.md` and `README.md` (the hook's command list)

- [x] `models status [--json]`
- [x] `models remote [--embed] [--rerank] [--ocr] [--json] [--confirm]` as specified, on the
  `accounts_rm` pattern; refuse a kind whose provider is `local`
- [x] `models local [--embed] [--rerank] [--ocr]` through `config.update`
- [x] the hook asks on every `grepogram models remote` call, the summary-printing one too, in
  the same commit as the command; update its `permissionDecisionReason`
- [x] write tests: no terminal → summary + token + exit 3; `--confirm` with the token writes
  the fingerprint; a token taken before the endpoint changed is refused with a fresh one; a
  token survives a change in unit counts; typed-code path on the test terminal; `--json`
  never prompts; bare `models remote` picks the unconfirmed remote kinds; nothing to confirm
  → error
- [x] write tests: `models local` clears; `status` reflects both; a local provider refused;
  hook decision for `models remote` with and without `--confirm`; drift check passes
- [x] ➕ `models local` with no kind flag withdraws every confirmation, and also clears one of a
  kind whose provider is back to `local`
- [x] ➕ Task 5 changes what `cli._embed_sends` returns for `query_provider` and `sync_embedder`
- [x] run tests - must pass before next task

### Task 4: OpenAI-compatible remote embedder

**Files:**
- Modify: `grepogram/embed.py`, `grepogram/rerank.py` (`reranker_key` for the `AppState` cache)
- Modify: `grepogram/mcp.py`
- Modify: `tests/test_embed.py`, `tests/test_mcp.py`

- [x] `OpenAIEmbedder(cfg, transport=None)`: `name` = `cfg.models.embed`, `dim` =
  `embed_dim`, `dimensions` sent only with `embed_send_dimensions`, vectors reordered by
  `index` and normalised, wrong width → `RemoteError`
- [x] `load_embedder` dispatches on `embed_provider`; unconfirmed → `ModelUnavailable` naming
  `grepogram models remote --embed`
- [x] `AppState.load_embedder` / `load_reranker`: cache the model and the failure per
  fingerprint of the model settings, reload when it changes; update `MODEL_HINT` and the
  `AppState` docstring, which say a failure lasts until restart
- [x] write tests: order, `dimensions` sent or not, width mismatch, unconfirmed → load fails
  with the hint, confirmed → works over the fake transport
- [x] write tests: `AppState` reloads after the fingerprint is written and keeps the cached
  model while the config is unchanged
- [x] run tests - must pass before next task

### Task 5: Separate bulk and query embedders with a parity check

**Files:**
- Modify: `grepogram/models.py`, `grepogram/config.py`
- Modify: `grepogram/embed.py`
- Modify: `grepogram/index.py`, `grepogram/db.py`
- Modify: `grepogram/search.py`, `grepogram/cli.py`, `grepogram/mcp.py`, `grepogram/sync.py`
- Modify: `pyproject.toml`, `uv.lock`
- Modify: `tests/test_config.py`, `tests/test_embed.py`, `tests/test_index_dense.py`,
  `tests/test_search_hybrid.py`, `tests/test_mcp.py`, `tests/test_cli.py`

- [x] config keys `query_provider`, `local_backend`, `onnx_file`, `sync_embedder`;
  `sync_embedder = "query"` needs `query_provider = "local"`. An `onnx` extra of `onnxruntime`,
  `onnx` and `transformers`. A missing extra is `ModelUnavailable` naming it, not a config error
- [x] `BAAI/bge-m3` ships only the fp32 `onnx/model.onnx`, no int8 file. README documents a
  one-time `onnxruntime.quantization.quantize_dynamic` into a directory of the user's own;
  `onnx_file` takes that absolute path (its tokenizer beside it), so the model id and the
  vector-space name stay `BAAI/bge-m3`. The recipe was checked on a tiny random model only
- [x] `embed.OnnxEmbedder` runs the file on ONNX Runtime directly, not through
  sentence-transformers' `onnx` backend: `optimum-onnx` pins `transformers<4.58`, which would
  downgrade the whole lock. It never exports a missing file, and loads cache-first.
  `embed.load_query_embedder(cfg)` returns the bulk embedder for `same` (and for the same local
  torch model), else a `QueryEmbedder`; `load_sync_embedder(cfg)` follows `sync_embedder`
- [x] call sites: search (`dense_units`, `AppState.load_query_embedder` with its own cache) uses
  the query embedder; `cli.embed_cmd` always the bulk one; `_optional_embedder` and
  `AppState.embedder` (sync, auto-sync, research run, import) the sync embedder
- [x] `index.check_query_parity(conn, embedder)`: about 8 stored units, spread from oldest to
  newest and short enough that no side truncates them, re-embedded through the document path;
  mean cosine below `QUERY_PARITY_MIN` (0.95, set by Task 12's measurement) raises a subclass of
  `EmbeddingSpaceMismatch` naming the measured value. The value is kept in `meta` under
  `query_parity:<hash>` of the query settings, the bulk settings and `meta.embed_model`, and
  dropped by `--reembed`. A no-op for the bulk embedder
- [x] the check gates writes too: a pass that uses the query embedder runs only after it passed
  for the current settings. When it failed, or the index holds no vectors to compare with, the
  pass embeds nothing, leaves the units for later and warns to run `grepogram embed`; it never
  falls back to the bulk embedder, which the consent summary says does not get a sync's units
- [x] consent: the summary omits queries with a local query embedder and says a sync's units are
  not sent with `sync_embedder = "query"`; the fingerprint covers both, and a confirmation holds
  for a config that sends less, never more
- [x] write tests: config validation; loader dispatch per setting; each call site gets the
  embedder it should; `--reembed` uses the bulk embedder while sync uses the query one
- [x] write tests (fakes in both roles): parity passes for the same fake, fails for one in
  another space → dense off with a warning and lexical hits; the cached result is reused and
  recomputed after the settings or `embed_model` change
- [x] run tests - must pass before next task

### Task 6: Degrade on remote failures at use time

**Files:**
- Modify: `grepogram/search.py`
- Modify: `grepogram/sync.py`
- Modify: `grepogram/cli.py`
- Modify: `grepogram/mcp.py`, `grepogram/index.py`, `grepogram/remote.py`
- Modify: `tests/test_search_hybrid.py`, `tests/test_sync.py`, `tests/test_cli.py`,
  `tests/test_mcp.py`, `tests/fakes.py`

- [x] `search.dense_units`: `RemoteError` from `embed_query` → `DenseUnavailable`;
  `search._rerank`: `RemoteError` → fused order plus a warning
- [x] `sync._embed_after_sync` (covers CLI `sync`, MCP `sync`, `_auto_sync`, research runs),
  `cli._embed_imported` and `cli.embed_cmd`: a `RemoteError` ends the pass with a warning;
  committed slices stay, the rest is embedded on the next run
- [x] add `RemoteError` to `TOOL_ERRORS` (with a hint) and `AUTO_SYNC_ERRORS`
- [x] write tests: a 5xx/timeout during `search` gives lexical hits plus a warning, in the CLI
  and the MCP tool; a rerank failure gives fused order plus a warning
- [x] write tests: each pass caller stops cleanly, keeps committed slices, and the next run
  picks up the rest; an auto-sync inside `search` whose embedding fails still answers
- [x] ➕ `embed --reembed` asks the endpoint before it drops the stored vectors (one request of as
  many short fixed texts as a slice holds), so a refused key or a dead endpoint costs nothing
- [x] ➕ `grepogram embed` exits 1 on a remote failure with the units embedded and remaining;
  `RemoteError.hint` says what to fix, and warnings carry it
- [x] run tests - must pass before next task

### Task 7: Cohere-style and TEI remote rerankers

**Files:**
- Modify: `grepogram/rerank.py`
- Modify: `tests/test_rerank.py`, `tests/test_search_hybrid.py`

- [x] `HttpReranker(cfg, flavor, transport=None)` for `cohere` (`top_n = len(texts)`, one
  request) and `tei` (`truncate: true`, one request per `TEI_BATCH` = 32 texts, one query-time
  budget over all of them): scores back in input order, a count, index or score mismatch →
  `RemoteError`, no texts → no request
- [x] `load_reranker` dispatches on `rerank_provider`; unconfirmed → `ModelUnavailable`; `jev`
  is `ModelUnavailable` until Task 8
- [x] write tests for both wire formats: reordering, mismatch, unconfirmed
- [x] write a search test: a remote reranker's scores feed `_with_reaction_bonus` like the local
  one's, and probabilities closer than `SCORE_SPAN_EPSILON` are left as they are
- [x] ➕ per-request batch limit of the remote embedder: `[models] embed_batch` (default 32,
  positive), `OpenAIEmbedder.embed` splits a call by it, the `--reembed` probe uses it
  (`grepogram/models.py`, `config.py`, `embed.py`, `index.py`, `README.md`)
- [x] run tests - must pass before next task

### Task 8: Jev reranker (TypeSafe and Cloudflare)

**Files:**
- Modify: `grepogram/rerank.py`
- Create: `tests/fixtures/remote/jev_typesafe.json`, `tests/fixtures/remote/jev_cloudflare.json`
- Modify: `tests/test_rerank.py`
- Modify: `grepogram/config.py`, `README.md` (`rerank_endpoint` example per host)

- [x] confirm both request/response schemas and the relevance-question wording against
  `docs.typesafe.ai` and the Workers AI model page; record the shapes as fixtures; update this
  plan if they differ from Technical Details
- [x] `JevReranker`: one call per `score`, one question per text, yes-probability as the score,
  texts cut to the character budget; the style follows the endpoint host
- [x] write tests over both fixtures: order, probabilities in [0, 1], a missing answer →
  `RemoteError`, the budget truncates and never splits into two calls, unknown host style →
  `ModelUnavailable`
  (not `ConfigError`, which would lock every command out of the config)
- [x] run tests - must pass before next task

### Task 9: Remote OCR through Azure Document Intelligence

**Files:**
- Modify: `grepogram/extract.py`
- Modify: `grepogram/media.py`
- Modify: `grepogram/remote.py` (same-origin full URLs, `retry_after`, `decode`), `grepogram/db.py`
  (`without` kinds on the pending-media queries)
- Modify: `tests/test_extract.py`, `tests/test_media.py`, `README.md`,
  `.claude/rules/units-and-indexing.md`
- Create: `tests/fixtures/remote/azure_read_succeeded.json`

- [x] `registry(cfg)`: `photo` → the Azure extractor when `ocr_provider = "azure"` and
  confirmed, else Vision when available, else unmapped; `media.py:181` passes its config
- [x] `azure_read(path)`: submit, poll with a capped wait, return the content capped at
  `EXTRACT_MAX_CHARS`; a per-file failure is `ExtractError`
- [x] the media pass stops with a warning on `RemoteAuthError` / `RemoteQuotaError` before
  downloading anything more
- [x] write tests: success after polling, poll timeout, per-file failure, cap, registry choice
  on darwin and elsewhere, unconfirmed falls back
- [x] write tests: an auth failure on the first photo stops the pass and downloads no second
  photo
- [x] run tests - must pass before next task

As built: without Vision, an Azure provider that cannot be used leaves photos pending with a
warning instead of unmapped (parked media would need `--retry-failed`). Any endpoint failure
(auth, quota, connection, 5xx, 404, unexpected answer) stops the pass; 400/413/415/422 on submit,
a failed operation and a poll timeout are per file.

### Task 10: Search eval (rerankers and query embedders)

**Files:**
- Create: `grepogram/search_eval.py`
- Create: `tests/test_search_eval.py`
- Modify: `grepogram/index.py` (`query_parity`), `grepogram/search.py` (warning prefixes),
  `CLAUDE.md` (Layout)

- [x] `python -m grepogram.search_eval run --queries FILE --out REPORT`: reads a private JSONL
  (`{"query", "lang", "relevant": [message links]}`) kept outside the repo, runs the real search
  over the user's index once per variant and writes nDCG@10, MRR@10 and p50/p95 latency per
  variant and per language. Variants: local vs configured reranker; bulk vs query embedder for
  queries (e.g. fp32 torch vs ONNX int8), with the parity score of each query embedder in the
  report, which is what tunes `QUERY_PARITY_MIN`
- [x] it uses only the configured reranker and refuses it when unconfirmed, with the
  `models remote --rerank` hint; to compare providers the user confirms each in turn and runs
  again; `... compare REPORT...` prints the reports side by side
- [x] no query or message text logged above DEBUG; no CLI command, no plugin surface
- [x] write tests on the fake corpus with `FakeReranker` and `FakeEmbedder`: metrics on a
  hand-checked ranking, both variant kinds,
  per-language split, an unknown link reported and not fatal, an unconfirmed reranker refused,
  `compare` output
- [x] run tests - must pass before next task

As built: the variants are every pairing of the embedders and rerankers. An unconfirmed side
refuses its variants (the others still run). A side that fell back on any query gets no metrics.
Relevance and the metrics are defined in the module docstring.

### Task 11: Verify acceptance criteria

**Files:**
- Modify: `grepogram/remote.py`, `tests/test_remote.py` (the fix below)

Checked by driving the CLI and the MCP server against loopback stubs in a throwaway home.

- [x] a config without the new keys behaves exactly as before
- [x] each remote model stays off until `models remote` confirms it, and stops again when its
  endpoint URL or model changes
- [x] remote failures degrade search, rerank, the embedding pass and OCR; nothing crashes
- [x] with a local query embedder no query reaches a remote endpoint, and a query embedder that
  fails the parity check never answers a dense search
- [x] no message text or API key appears in a log line or exception from the remote layer
- [x] run the full suite: `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`,
  `uv run mypy`
- [x] `claude plugin validate .` and `claude plugin validate plugin/.claude-plugin/plugin.json`
- [x] ➕ the suite, lint and typing pass in an environment synced as CI does it (`--locked
  --group dev`, no extras)
- [x] ➕ an answer whose body trickles in is cut off at the retry budget; httpx's timeout is per
  read, so such an endpoint held a search open for as long as it kept sending

⚠️ Found and left open:
- a pass already running (`embed`, `sync`, `extract`) keeps the confirmation it started with:
  `models local` or a changed endpoint stops the next command or tool call, not that pass, which
  goes on sending until it ends (closed by Task 12)
- a third-party int8 ONNX `bge-m3` measured a parity of 0.9796 on short synthetic texts, just
  under `QUERY_PARITY_MIN` = 0.98 (closed by Task 12)

### ➕ Task 12: Stop a running pass on withdrawal and set the parity threshold

**Files:**
- Modify: `grepogram/remote.py`, `grepogram/models.py` (`Config.path`), `grepogram/config.py`
  (`load_file`), `grepogram/embed.py`, `grepogram/rerank.py`, `grepogram/extract.py`,
  `grepogram/media.py`, `grepogram/cli.py`
- Modify: `tests/test_remote.py`, `tests/test_index_dense.py`, `tests/test_media.py`

- [x] a remote pass reads the config from disk before every request that carries content and
  stops when the kind is no longer confirmed for the settings the model was loaded with, or when
  the file cannot be read or parsed: `remote.consent_guard`, an `httpx` request hook on every
  `POST` (retries included), raising `ConsentWithdrawn`, a `RemoteError`, so committed slices
  stay and the rest waits. No `ConfigLock` is held; `config.write_private` replaces the file in
  one step, so a save is never read half-written
- [x] query embedding and reranking in a long-running MCP server: every tool call reads the
  config again (`AppState.config`) and the model caches are keyed by the consent, and the same
  hook guards their requests
- [x] tests: withdrawal between two requests of one slice, between slices and between photos; an
  unrelated config change does not stop the pass
- [x] `QUERY_PARITY_MIN` measured on the README recipe's int8 file and set to 0.95; the recipe
  now quantizes per channel

Measured on an Apple M1 Pro over 45 synthetic RU/EN texts (27-480 characters) against
`BAAI/bge-m3` through the project's `BgeM3Embedder` (`mps` fp16; CPU fp32 gives the same numbers).
Mean cosine / lowest text / `index.query_parity` over an index of those texts:

| copy | mean | lowest | parity check | query p50 / p95 |
|---|---|---|---|---|
| ONNX fp32 | 1.0000 | 1.0000 | 1.0000 | 22 / 26 ms |
| int8, per tensor (old recipe) | 0.9804 | 0.9723 | 0.9817 | 9 / 11 ms |
| int8, per channel (recipe now) | 0.9862 | 0.9817 | 0.9867 | 9 / 11 ms |
| third-party int8 (`gpahal/bge-m3-onnx-int8`) | 0.9796 | 0.9732 | 0.9808 | 10 / 11 ms |
| torch CPU fp32 | 1.0000 | 1.0000 | | 96 / 111 ms |

To be refused: mean pooling 0.763 (highest text 0.826), the `bge-reranker-v2-m3` encoder 0.19
(CLS, highest 0.33) and 0.21 (mean pooling). Truncation at 64 tokens averaged 0.988 (lowest
0.896): it touches only long texts, both sides read one `max_seq_length`, and the check does not
claim to catch it. Unmeasured: an x86 CPU, a fine-tune of `bge-m3`, the real index.

### Task 13: [Final] Update documentation

**Files:**
- Modify: `README.md`, `PRIVACY.md`, `CONTRIBUTING.md`, `CLAUDE.md`, `.claude/rules/models.md`,
  `.claude/rules/tests.md`, `.github/ISSUE_TEMPLATE/bug_report.md`

- [x] README.md: remote models (providers, `models remote`, what is sent, `extract
  --retry-failed` after enabling OCR), and the bulk-in-the-cloud / queries-local setup with the
  ONNX extra and the parity check
- [x] PRIVACY.md: what each remote model receives, that it is off until confirmed, that the
  confirmation is bound to the endpoint URL and model, that the fingerprint is not proof of a
  human, and that the provider's retention terms apply
- [x] CLAUDE.md: `remote.py` in Layout, `models remote` in the consent rule's command list, the
  fingerprint rule, `models` among the CLI-only commands; `.claude/rules/models.md` (remote
  loaders, no network at load, use-time degrade sites, bulk vs query embedder, the parity
  check)
- [x] README.md and PRIVACY.md say that `models local` or a changed endpoint or model also stops
  a running pass before its next request
- [x] ➕ CONTRIBUTING.md: the `onnx` extra, `httpx.MockTransport`, the consent rule for remote
  models, and where the search eval is described (README, under Rerankers)
- [ ] move this plan to `docs/plans/completed/` (done at the end of the run)

### ➕ Task 13: Code review fixes

These replace what earlier tasks say where they differ: a remote slice is one request and is
committed on its own, a failed photo no longer stops documents, and waiting photos are
`MEDIA_DISABLED` rather than pending.

- [x] remote embedder and rerankers get each text cut to 4 characters per `max_seq_length` token
- [x] a refused input is isolated after a probe; the refused unit stays dirty (extended in Task 14)
- [x] a budgeted pass caps each request by the time left; `embed` waits out per-minute limits
- [x] a remote bulk embedder passes the parity check before touching stored vectors
- [x] a pasted key in `*_api_key_env` is never echoed
- [x] OCR endpoint failures stop photos only

### ➕ Task 14: Second review fixes

- [x] a 5xx, a timeout, a broken connection and an unusable vector are isolated like a refusal
- [x] a failed unit is remembered on its row (schema step 10: `units.embed_failed`,
  `units.embed_slow`). Syncs skip it and `embed` retries it last
- [x] a rate limit is waited out inside the pass, and the 15 minutes count only time without progress
- [x] the parity of a remote embedder is measured again by every writing pass, a failure is not
  final, and a sampled text the endpoint will not take is skipped

### ➕ Task 15: Third review fixes

These replace Task 14 where they differ.

- [x] a request starts at one unit and doubles as far as the endpoint's speed allows, so a slow
  server makes progress on every sync
- [x] a unit is marked failed for lack of time only when it had half of the budget the run was given
- [x] an answered probe after failures in a row lets the pass go on, and timeouts are bounded by
  the time they cost
- [x] without a budget, a timed out request and probe are followed once by much smaller requests

### ➕ Task 16: Fourth review fixes

These replace Tasks 14 and 15 where they differ.

- [x] without a limit a unit sent alone gets one try, every failure but a refusal counts towards the
  time bound, an import skips remembered failures, and a long pass logs its progress
- [x] the request size follows the answered attempt only, and a cut size grows back
- [x] a budgeted pass samples `PARITY_MIN_SAMPLE` parity texts
- [x] a dropped connection or an unusable OCR answer may be about the one photo

### ➕ Task 17: A request that kills the server

- [x] a broken-off attempt followed by no connection is `RemoteBroken`, and its units are marked
  `embed_slow`, so the next pass sends them last
- [x] while two or more units wait with that mark every request holds one unit, and a marked unit
  that breaks the server alone is marked failed
- [x] after a broken-off parity request the sample goes one text per request

## Post-Completion

*Items requiring manual intervention or external systems - no checkboxes, informational only*

**Provisioning**
- Azure: an Azure OpenAI embedding deployment, Cohere Rerank in AI Foundry if chosen, a
  Document Intelligence resource. Keys go into the Keychain (`secret-set
  grepogram-azure-openai-key` etc.) and reach a local run through `secret-run`.
- Jev: a TypeSafe key and a Cloudflare token scoped to Workers AI only (not
  `cloudflare-admin-token`).
- A cloud host for `BAAI/bge-m3` as the bulk embedder, for the cloud-bulk / local-query split:
  Cloudflare Workers AI (`@cf/baai/bge-m3`, check its OpenAI-compatible embeddings route and
  that its vectors pass the parity check), DeepInfra or Together. Azure OpenAI does not serve
  bge-m3.
- Optional: TEI with `BAAI/bge-m3` on homeserver, a no-third-party embedder in the same vector
  space as the Mac's index.

**Evaluation and defaults**
- write ~50 RU/EN queries with the expected messages from the real index, run the eval for
  local, Cohere and Jev, and set the template's recommendation from the result; Jev's Russian
  quality is undocumented.

**Release**
- `config.save` writes every new key, so after any config change an older build cannot load
  the config: say so in the release notes.
- bump `__version__` and `plugin.json`, tag, release. The plugin's CLI floor rises only if a
  skill starts using `grepogram models`.
