---
description: Loading local models, calling remote ones, the bulk and query embedders.
paths:
  - "grepogram/embed.py"
  - "grepogram/rerank.py"
  - "grepogram/remote.py"
  - "grepogram/index.py"
  - "grepogram/search_eval.py"
  - "tests/test_embed*.py"
  - "tests/test_rerank*.py"
  - "tests/test_remote.py"
  - "tests/test_index_dense.py"
---

# Local models

- A local model loads from the Hugging Face cache and nothing else. `BgeM3Embedder`, `BgeReranker`
  and `OnnxEmbedder` go through `embed.load_cached_first(load, what)`, which loads with
  `local_files_only=True` and retries with the network only when `embed.not_cached` recognises
  the failure — transformers re-raises huggingface_hub's
  `LocalEntryNotFoundError` as a plain `OSError` about the connection, so the match walks
  `__cause__` / `__context__` and compares class *names*: huggingface_hub belongs to the `dense`
  and `onnx` extras and may not be imported at module level here. That retry is the first download
  and is logged at INFO; `HF_HUB_OFFLINE` set skips it, and every failure still reaches the caller
  as `ModelUnavailable`. Never call `SentenceTransformer` / `CrossEncoder` directly: the round trip
  they make for an already-cached model costs about 8.7 s per `grepogram search` on a reachable
  network and minutes behind a firewall that holds connections open.
- `OnnxEmbedder` runs ONNX Runtime directly. Do not replace it with sentence-transformers' `onnx`
  backend: that needs optimum, which holds `transformers` below 5 and would downgrade the lock. It
  never exports or quantizes a file.

# Remote models

- **Loading touches no network.** An unconfirmed endpoint, a missing key variable or a Jev endpoint
  on an unknown host is `ModelUnavailable` at load, and the width comes from `models.embed_dim`.
  `mcp._ModelCache` keeps a failed load until the settings change, so a load that could fail for a
  passing reason would switch the model off for good. The bulk embedder and the reranker are keyed
  by the whole `cfg.models`; a setting the query embedder reads goes into `parity_settings`, or a
  running server keeps the old model.
- A remote model gets its client from `remote.open_client` alone, which checks the confirmation,
  installs the guard and closes the client with the model. Texts are cut to `remote.text_limit`.
- A bad provider setting is a `ConfigError` only when `config` can judge it alone. A missing extra
  or an unsupported Jev host is `ModelUnavailable`: a `ConfigError` locks every command out.
- **A failed call degrades where the code already degrades**, never by calling the local model
  instead. `RemoteError` is caught in `search.dense_units` (lexical), `search._rerank` (fused
  order), `sync._embed_after_sync`, `cli._embed_imported` and `cli.embed_cmd` (the pass stops,
  committed slices stay; `embed_cmd` first waits out a per-minute rate limit) and `media.run` (no
  more photos). A new caller of `embed`, `embed_query` or
  `score` handles it too; `mcp.TOOL_ERRORS` and `AUTO_SYNC_ERRORS` are the backstop.
- Each remote stage of a search has its own `remote.QUERY_BUDGET`, and a stalled body can take it to
  about twice that; the passes use `BACKGROUND_BUDGET` per request.
  Several requests of one `score` share one query budget (`HttpReranker`, TEI). Jev gets one call
  per `score`, because probabilities of separate calls do not share a scale: cut the texts, do not
  split.
- A remote slice of `index.embed_dirty_units` is one request, so each answer is committed and a
  budgeted pass overruns by one request at most. A refused request (`remote.REFUSED_INPUT`) is
  probed with grepogram's own word, then taken one by one; a refused unit stays dirty. Never let one
  unit block the queue.
- `index.ensure_embedding_space(reembed=True)` asks the embedder before it drops any vector. Keep
  that order: a refused key must not cost the dense index.
- A `RemoteError` reason is a string written here, with counts at most. Do not chain a decoding or
  parsing error to it: `JSONDecodeError` keeps the whole body.

# Bulk and query embedders

- `models.embed` is the one model id and names the vector space, whoever serves it. The bulk
  embedder (`load_embedder`) does `grepogram embed`; searches take `load_query_embedder`; what a
  sync, an import or a research run adds takes `load_sync_embedder`. A new call site picks by that,
  never by the provider.
- A local copy that is not the bulk embedder is a `QueryEmbedder`, and that type is what makes
  `index.check_query_parity` run, before a dense search and before a write. A remote bulk embedder
  runs the same check once the index holds vectors, except on `--reembed`. When the check fails, or
  there is no vector to compare with, a pass leaves the units unembedded. It must not write them
  anyway (the index would later pass its own check) and must not fall back to the bulk embedder (the
  user was told it does not get them).
- `index.QUERY_PARITY_MIN` is measured; the figures are in its docstring. Change it only with new
  measurements beside them.
