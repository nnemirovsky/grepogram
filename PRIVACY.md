# Privacy

grepogram is a local tool. It indexes the Telegram chats you choose on your own machine (or on a
server you run, see [Running it on a server](#running-it-on-a-server)) and answers searches over
them for an agent such as Claude Code, through its CLI or its MCP server. There is no hosted
grepogram service, account or telemetry: the project operates nothing that receives your data. The models it uses run on your machine unless you configure a remote one and
confirm it; [Remote models](#remote-models) says what each of those receives.

This document covers the `grepogram` CLI, the `grepogram-mcp` server and the Claude Code plugin
in `plugin/`.

## What it reads

- **Your opt-in sources only.** grepogram reads the chats, folders and channels you add with
  `grepogram sources add` (or import from a Telegram Desktop export with `grepogram import`),
  through your own Telegram session, using the Telegram app credentials (`api_id`, `api_hash`)
  you created at my.telegram.org. It does not read the message history of other chats.
- **Your chat list, to find a source.** `grepogram dialogs` reads the account's dialog list and
  folders from Telegram (chat names, usernames and types, not history) to match what you ask
  for, and `grepogram sources add` resolves the target you name.
- **Attachments, when media extraction is on.** `grepogram extract` downloads PDF, DOCX and
  photo attachments of stored messages to a scratch file, extracts the text (OCR runs locally on
  macOS Vision, unless you confirmed [remote OCR](#remote-models)), stores the text and deletes the
  scratch file. It is a separate command, never part of a sync, and `[media]` in the config can
  switch it off or cap the download size.
- **Research mode is off by default** (`[research] enabled = false`). When you turn it on it can:
  - read links found in messages you already hold, with no network access;
  - probe a candidate chat's metadata (title, type, member count and similar) by username,
    invite link or shared-folder link, without reading its history;
  - join a chat, send an admission request, fetch its history or add it as a source, only for the
    candidate and the action you approved. An approval is a summary you are shown and confirm;
    a run takes exactly the route that summary named;
  - send a search phrase to Telegram's global search (public chats by name, public posts), only
    when `chat_search` / `post_search` is enabled in the config and you approved the search for
    that session. The phrase is the research session's question. A paid post search needs its own
    approval and a star ceiling in the config, and the default ceiling is zero.
- Nothing is sent to Telegram on your behalf as a message. Apart from the joins and admission
  requests a research run makes for what you approved, and the login session `grepogram auth`
  creates, the one command that changes your account on Telegram is `grepogram leave`, and it
  needs an explicit confirmation.

## What it writes

Everything lives in grepogram's own directories: three by default, one with `GREPOGRAM_HOME`.
By default the config and sessions are in `~/.config/grepogram`, the index and the sync lock in
`~/Library/Application Support/grepogram` and the logs in `~/Library/Logs/grepogram`. With
`GREPOGRAM_HOME=<dir>` all of it goes under `<dir>`. `grepogram config path` prints the actual
locations.

| File | Contents |
| --- | --- |
| `config.toml` | settings, your Telegram `api_id` / `api_hash`, the source list; for a remote model its endpoint, the name of the environment variable holding its key (never the key) and the fingerprint of your confirmation; mode 0600 |
| `session.session`, `sessions/<name>.session` | Telegram login sessions; mode 0600 |
| `index.db` | stored messages (text, sender names, chat titles and usernames, links, extracted attachment text), the full-text index and the embedding vectors |
| `research.db` | research sessions, candidate chats, evidence and your approvals and exclusions; mode 0600 |
| `config.lock`, `sync.lock` | lock files, empty; mode 0600 |
| `grepogram.log` (in `~/Library/Logs/grepogram`, or `logs/` under `GREPOGRAM_HOME`) | operational log, rotated at 5 MB with three backups |

Directories grepogram creates get mode 0700. A directory that already exists, such as your own
`GREPOGRAM_HOME`, keeps its mode. `index.db` holds your chat content in plain text on disk, so
protect the account and disk it lives on accordingly.

Message text does not appear in the log above DEBUG level, and a research invite link found in a
message is never logged above DEBUG. At DEBUG the log can hold more, so share a debug log with
care.

With the `dense` or `onnx` extra, the embedding and rerank models (`BAAI/bge-m3` and
`BAAI/bge-reranker-v2-m3` by default) are cached by Hugging Face in its own cache directory,
outside grepogram's tree. An ONNX copy you made yourself stays in the directory you put it in until
you delete it.

The plugin itself stores nothing. Its only active component is a hook that asks for a permission
prompt before every `research approve`, `accounts rm`, `leave` or `models remote` call runs; it
makes no network request and writes no file.

`/grepogram:setup` runs other tools' commands only after you agree to each at its permission
prompt: `uv tool install` writes the tool into uv's tool directory, `uv tool update-shell` edits
your shell profile, and `claude mcp add` (offered once, default no) edits Claude Code's user
configuration.

## Network destinations

1. **Telegram**, over MTProto through the Telethon library, with your own session and app
   credentials: syncing your sources, resolving the targets you add, research probes, joins and
   searches you approved, attachment downloads, and `grepogram leave`.
2. **huggingface.co**, only to download the embedding and rerank models the first time they are
   needed and are not in the local cache. `huggingface_hub` sends its own request headers, such
   as a user agent, which grepogram does not control; set `HF_HUB_OFFLINE=1` to forbid the
   network entirely, and search then degrades instead of downloading. A model already in the cache
   is loaded from it without a request.
3. **PyPI and uv's Python downloads**, only when you install or upgrade the tool: that is uv's
   own traffic (`uv tool install --managed-python` may also download a Python build), and
   `/grepogram:setup` runs it only under a permission prompt.
4. **The remote models you confirmed**, at the endpoints you configured. There are none by default.

grepogram itself sends no telemetry, analytics or crash reports. Embedding, ranking and OCR run
on your machine unless you confirmed a remote model for them.

## Remote models

The embedder, the reranker and photo OCR can each run on a remote endpoint: a cloud provider's or a
server of your own. Each is off until you both set it in `config.toml` and confirm it with
`grepogram models remote`, which shows the endpoint and what it will be sent. Then it receives:

- **Embedder** (`[models] embed_provider`): the text of every indexed message, in conversation-sized
  pieces. Each line of a piece holds the message's date and time, the sender's name (or Telegram id
  when there is no name), the text, the names of attached documents, and any text grepogram read
  out of a photo, PDF or DOCX. Private chats and other people's messages are included; there is no
  way to leave a chat out except not indexing it. It is sent after each sync (including the one the
  MCP server runs before a search when the index is stale), after an import, during a research run,
  and on `grepogram embed`. Every search query is sent too, and a search may send a few stored
  pieces again, to check that the endpoint matches the stored vectors. Every run that is about to
  store new vectors does this, and a request that fails may be sent again piece by piece.
  - With `query_provider = "local"`, queries are embedded on your machine and the embedder does not
    receive them.
  - With `sync_embedder = "query"`, what a sync or an import adds is embedded on your machine.
    `grepogram embed` still sends whatever has no vector yet, and `grepogram embed --reembed` sends
    the whole index again.
- **Reranker** (`[models] rerank_provider`): every search query, and with it the text of the pieces
  that search ranks, up to `search.rerank_top` (40 by default), or the number of results asked for
  when that is larger, in the form described above. They
  can come from any chat the search covers, private ones included. `query_provider` and
  `sync_embedder` change nothing here: with a remote reranker, your queries leave the machine even
  if they are embedded locally. This holds in every search mode, `--mode lexical` included. Only
  `--no-rerank` (`rerank=false` over MCP) keeps a single search from using it.
- **OCR** (`[media] ocr_provider`): the image itself of each photo `grepogram extract` reads, in any
  indexed chat, private ones and other people's photos included. No message text, chat name or
  sender goes with it. PDF and DOCX files are always read on your machine.

Chats a research run adds are indexed like any other, so all of this applies to them. A search an
agent makes counts like one you type. The endpoint also sees the name of the model, your API key and
your IP address. `python -m grepogram.search_eval`, a tool for comparing models, sends the queries
in the file you give it to the remote models you confirmed, and the pieces each query ranks to the
reranker.

With `query_provider = "local"`, `sync_embedder = "query"`, a local reranker and local OCR, message
text leaves your machine for a model only when you run `grepogram embed`, and queries never do.

**What the confirmation covers.** It is stored in `config.toml` as a fingerprint of the provider,
the endpoint URL and the model, and for the embedder of whether it receives queries and each sync's
messages. Change the provider, the endpoint or the model, or let the embedder receive queries or
each sync's messages when your confirmation did not cover that, and the model stops until you
confirm again. A confirmation that covered them stays valid while you switch them off and on;
`grepogram models local` ends it. Other settings, such as `search.rerank_top`,
`models.max_seq_length`, `media.max_download_mb` or a new source, change how much is sent without a
new confirmation. The fingerprint is not a signature and not proof that a person
agreed: any program that can edit `config.toml` can compute and write it. For an agent the human
gate is its own permission prompt, which the plugin's hook, where installed, raises for
`models remote`.

**Withdrawing it.** `grepogram models local`, or a change to the provider, endpoint or model, stops
the model, including a sync, embed or extract already running, before its next request. A request
already on its way is not recalled, and an answer to a photo already submitted is still collected.
Nothing that was sent is deleted: how long the provider keeps it, and what for, is set by your
agreement with that provider, and grepogram has no control over it. The same goes for a message you
later delete here or on Telegram.

**In transit and in the log.** A public endpoint must use `https://`. Plain `http://` is accepted
only for a private host (loopback, a name without dots, a Tailscale or a private network address),
where the text is as private as that network. Redirects are not followed, so an endpoint cannot pass
your text on to another host this way. The log and error messages name the endpoint's host and the
HTTP status, never the text sent, the answer or the key.

## What reaches Claude

When Claude Code calls a grepogram tool or runs a grepogram command, the result enters your
Claude conversation. A search or reader returns content from your index: message text and
snippets, sender names, chat titles and usernames, message links and dates. Other commands return
more than the index holds:

- `grepogram dialogs` lists matching chats and folders from the account's whole chat list
  (names, usernames and types), indexed or not;
- `grepogram accounts ls` prints each signed-in account's display name and Telegram user id;
- `grepogram research candidates` and `status` return the titles and member counts of chats you
  do not index, and evidence snippets, including global-search results from chats you know
  nothing about;
- `grepogram config path` prints local file paths.

This is personal data of the people in your chats, not only yours. It leaves your machine only as
part of that conversation, under your agreement with Anthropic, and only for what a command
returned; the other ways out are [a remote model you confirmed](#remote-models) and, if you serve
MCP over HTTP, the network path to the client ([Running it on a server](#running-it-on-a-server)). The tools search
and read; they do not send messages.

The plugin's skills and its setup command pre-allow only the commands that change nothing on your account or in your
config: `search`, `thread`, `context`, `sync`, `dialogs`, `sources ls`, `accounts ls`,
`config path` and the research steps that find, list or set aside candidates (`start`, `discover`,
`candidates`, `status`, `skip`, `stop`). `sync`, `dialogs` and an online `discover` reach
Telegram. Anything that changes the config, the install, an account or an approval keeps the
normal permission prompt, and `research approve`, `run` and `exclude` are never pre-allowed. The
hook adds a prompt on every `research approve`, `accounts rm`, `leave` and `models remote` call,
the first one that prints the summary as well as the `--confirm` one; it reads the command text,
so it is defence in depth, not a sandbox.

Your Telegram `api_id`, `api_hash`, login code and 2FA password never go to Claude:

- `/grepogram:setup` does not read `config.toml` into the conversation. It only counts matching
  key lines with `grep -c`, which prints a number, and it never prints a key value.
- `grepogram auth` is run by you in your own terminal, so the code and password are typed there
  and never into the chat.

If you do not want chat content in a conversation, do not run searches from it.

## Running it on a server

By default the MCP server talks to its client over stdio and opens no port. `grepogram-mcp --http`
makes it listen, so that a client on another machine can call the same tools. The recipe in
[deploy/](deploy/README.md) runs it that way. Then:

- **The server holds everything.** The Telegram sessions, `config.toml`, the index and the research
  store live there. Whoever administers that machine, or gets a copy of its data volume or a backup
  of it, can read your indexed chats and use your accounts.
- **Queries and results cross the network.** Each tool call carries its arguments (search queries,
  chat names, research questions) to the server and its results (message text, sender names, chat
  titles, links) back to the client.
- **A proxy that terminates TLS can read them.** grepogram serves plain HTTP. Behind Cloudflare
  Tunnel and Access, as in the recipe, TLS from the client ends at Cloudflare's edge, so Cloudflare
  can see every query and result, and the bearer token and Access service token sent with them.
  Traffic goes on to your server inside the encrypted tunnel, and from the connector to grepogram
  as plain HTTP on the private container network. The same holds for any other reverse proxy:
  whoever runs the machine where TLS ends can read the traffic. Cloudflare's own handling and
  retention are set by your agreement with it.
- **Without TLS anyone on the path can read them.** Do not expose the plain HTTP port beyond a
  network you trust.
- **Access.** With `GREPOGRAM_MCP_TOKEN` set, a request needs that bearer token, and its `Host`
  header must be on the allow list. Anyone who holds the token and can reach the server can call
  every tool, the ones that change sources included. The HTTP access log is off.

The sync service of the recipe talks to Telegram from the server, so Telegram sees the server's
address. What reaches a remote model and Claude is the same as for a local install.

## Retention and deletion

grepogram keeps what it has indexed until you delete it; there is no automatic expiry.

- `grepogram sources rm <source>` removes a source and deletes the messages and index data of
  the chats no other source covers.
- `grepogram sources prune` and `grepogram prune-deleted` delete indexed chats a folder no longer
  lists and messages deleted on Telegram.
- `grepogram accounts rm <name>` removes an account, its sources, the chats only they cover, its
  session file and stops its research sessions. Nothing changes on Telegram. To revoke the login
  itself, end that session in Telegram under Settings, Devices.
- `grepogram models local` stops sending data to remote models. It does not delete what a provider
  already received; ask the provider for that.
- To remove everything, delete the directories holding the files `grepogram config path` prints,
  or your `GREPOGRAM_HOME` directory. Uninstall the tool with `uv tool uninstall grepogram`. The
  Hugging Face model cache is separate; delete it from that cache's directory if you want the
  space back.

## Contact

Questions and reports: https://github.com/nnemirovsky/grepogram/issues
