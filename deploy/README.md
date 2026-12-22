# Running grepogram on a server

One grepogram on a Linux server with Docker, served to MCP clients anywhere over streamable HTTP behind a Cloudflare Tunnel and Cloudflare Access. The examples use `mcp.example.com`; use a hostname in a zone of your own Cloudflare account.

`compose.yml` runs three services:

- `mcp`: `grepogram-mcp --http`, reachable only from the other containers. No port is published.
- `sync`: `grepogram sync` in a loop.
- `cloudflared`: the tunnel. It starts only with `--profile tunnel`.

`mcp` and `sync` share the `data` volume, which holds `GREPOGRAM_HOME`: the config, the Telegram sessions, the index, the research store, the locks, the logs and any downloaded model. Keep it on the server's local disk, not on a network filesystem (SQLite WAL and `flock` need one), and treat it and every backup of it as a secret: a session file is a signed-in Telegram account.

A request has to pass three checks: Access at Cloudflare's edge, then the app's bearer token, then its `Host` allow list.

All commands below run in bash, in this directory.

## 1. Settings and secrets

```bash
umask 077
printf 'PUBLIC_HOST=mcp.example.com\nGREPOGRAM_MCP_TOKEN=%s\n' "$(openssl rand -hex 32)" > .env
chmod 600 .env
```

`.env` is git-ignored and stays out of the image. Other settings it may hold:

| Name | Default | Meaning |
|---|---|---|
| `EXTRAS` | `media` | extras built into the image (see [Models](#4-models)); rebuild after changing it |
| `SYNC_INTERVAL_S` | `900` | pause between syncs |
| `SYNC_BUDGET_S` | `600` | longest one sync runs; the rest resumes next time |
| `GREPOGRAM_EMBED_API_KEY`, `GREPOGRAM_RERANK_API_KEY`, `GREPOGRAM_OCR_API_KEY` | empty | keys of remote models |
| `CLOUDFLARE_TUNNEL_TOKEN` | empty | the tunnel connector token (step 5) |

Add a secret without it showing up in the shell history:

```bash
read -rs -p 'value: ' value; echo
printf "GREPOGRAM_EMBED_API_KEY='%s'\n" "$value" >> .env; unset value
```

The single quotes matter: Compose expands `$name` in an unquoted value, and a key holding a `$` would arrive damaged. A value that itself holds a `'` has to write it as `\'`.

## 2. Build and write the config

```bash
docker compose build
docker compose run --rm sync grepogram config init
docker compose run --rm sync nano /data/config.toml
```

In the editor, set `api_id` and `api_hash` under `[telegram]` (create an app at https://my.telegram.org/apps). They are secrets; they live only in this file on the volume, not in `.env`.

## 3. Sign in and choose sources

Sign in on the server, in a real terminal. Do not copy session files from another machine: one session used from two places can get it revoked.

```bash
docker compose run --rm sync grepogram auth
# a second account: docker compose run --rm sync grepogram auth --account work
docker compose run --rm sync grepogram dialogs -- "part of a chat name"
docker compose run --rm sync grepogram sources add -- @some_chat
```

Telegram may ask you to confirm a login from a new address.

## 4. Models

The default image has no local model. There is no macOS Vision on Linux either. Pick one of these:

- **Nothing more.** Search is lexical only (stemmed full text), and results carry a warning that the models are unavailable.
- **A remote embedder** (and optionally a remote reranker). Set `embed_provider`, `embed_endpoint`, `embed`, `embed_dim` and `embed_api_key_env = "GREPOGRAM_EMBED_API_KEY"` in `config.toml`, put the key in `.env`, then confirm what will be sent with `docker compose run --rm sync grepogram models remote`. Nothing is sent before that. The main README's "Where the Models Run" section describes every setting.
- **A remote embedder with queries embedded on the server** (`EXTRAS=media onnx`). Set `query_provider = "local"` and `local_backend = "onnx"` as well. The endpoint must serve the same model as `embed`. ONNX only embeds queries over vectors the remote model has already stored (and, with `sync_embedder = "query"`, what later syncs add); it cannot build a new index by itself. The model is downloaded to the volume on first use.
- **Local torch models** (`EXTRAS=media dense`). The image grows by several GB, and embedding and reranking on a CPU are slow.

Keys reach `mcp` and `sync` only under the three names in the table above.

`media` reads PDF and DOCX attachments. Photos need the remote OCR (`ocr_provider = "azure"`). Extraction is not part of a sync; run it when you want it:

```bash
docker compose run --rm sync grepogram extract
```

Run the first sync by hand to see that it works:

```bash
docker compose run --rm sync grepogram sync
```

## 5. Cloudflare, in this order

The order matters: the Access application exists before anything routes the hostname, so it never resolves unprotected. In the Cloudflare dashboard:

1. **Zero Trust > Access controls > Service credentials > Service Tokens:** create a service token. The client ID and secret are shown once; they go to the client machine (step 6), not to the server. A token lasts one year unless you choose another duration. After that Access refuses every client until you refresh the token there (same ID and secret, new expiry).
2. **Zero Trust > Access controls > Applications:** create a self-hosted application for `mcp.example.com` with one policy: action **Service Auth**, including that service token. Do not add a bypass policy.
3. **Networking > Tunnels:** create a tunnel. Copy the token out of the install command it shows, but do not run the command. The screen then waits for a connector: leave it, the connector starts in step 5.
4. Open the tunnel, and on its **Routes** tab choose **Add route > Published application**: hostname `mcp.example.com`, service URL `http://mcp:8765`. The dashboard creates the proxied DNS record and the catch-all 404 rule. If you use the API instead, set the ingress (ending with `http_status:404`) first, then add a proxied CNAME to `<tunnel id>.cfargotunnel.com`.
5. Put the connector token into `.env` and start everything:

```bash
read -rs -p 'tunnel token: ' value; echo
printf "CLOUDFLARE_TUNNEL_TOKEN='%s'\nCOMPOSE_PROFILES=tunnel\n" "$value" >> .env; unset value
docker compose up -d
```

Check both ends:

```bash
docker compose ps                     # mcp is "healthy"
docker compose logs cloudflared       # "Registered tunnel connection"
curl -si https://mcp.example.com/mcp  # refused by Access: a redirect to *.cloudflareaccess.com or a 403
```

If the answer is a bare 401 with `WWW-Authenticate: Bearer`, the request reached grepogram and Access is not in front of it. Stop `cloudflared` and fix the application.

## 6. Claude Code on your own machine

Put the three values into files only you can read, and a helper beside them that prints the headers:

```bash
umask 077
mkdir -p ~/.config/grepogram-remote && cd ~/.config/grepogram-remote
# write each value into its file: access-id, access-secret, token (GREPOGRAM_MCP_TOKEN)
cat > headers.sh <<'SH'
#!/bin/sh
cd "$(dirname "$0")" || exit 1
printf '{"CF-Access-Client-Id":"%s","CF-Access-Client-Secret":"%s","Authorization":"Bearer %s"}\n' \
  "$(cat access-id)" "$(cat access-secret)" "$(cat token)"
SH
chmod 700 headers.sh
claude mcp add-json --scope user grepogram-remote \
  "{\"type\":\"http\",\"url\":\"https://mcp.example.com/mcp\",\"headersHelper\":\"$HOME/.config/grepogram-remote/headers.sh\",\"timeout\":1800000}"
```

`headersHelper` is a command Claude Code runs when it connects; it prints a JSON object of headers. A password manager's command line in place of `cat` works too. None of the values ends up in Claude Code's own config.

`timeout` (milliseconds) matters: without it Claude Code gives a request 60 seconds to start answering and gives up on a call that reports no progress for five minutes. grepogram reports progress on long calls; the setting also caps one call at half an hour.

### Cancelling

Cancelling a call does not necessarily stop it over HTTP: an MCP cancel notification reaches a server instance that knows nothing of the call, and only a closed connection or a stopped server cancels it. To stop a research run from joining more chats, `research_stop` voids the approvals it has not used yet, or restart the server with `docker compose restart mcp` (it waits for a write in progress, up to the 90 s stop grace period, and the next run repairs a write that was cut off).

### Permissions

Over HTTP `research_approve` has no dialog: the agent gets the confirmation token in the first result and can pass it straight back. Your client's permission prompt is the only human check, so never auto-allow `research_approve`, `research_run`, `sync` or the other tools that change something, and do not allow the whole server. A `grepogram` command that a tool's hint or `command` field names is for the server: run it there with `docker compose run --rm sync grepogram ...`, never on your own machine. Ask rules in `~/.claude/settings.json` keep the prompt:

```json
{
  "permissions": {
    "ask": [
      "mcp__grepogram-remote__research_approve",
      "mcp__grepogram-remote__research_run",
      "mcp__grepogram-remote__research_exclude",
      "mcp__grepogram-remote__sync",
      "mcp__grepogram-remote__sources_add",
      "mcp__grepogram-remote__sources_remove"
    ]
  }
}
```

## Day to day

- **Logs:** `docker compose logs -f mcp sync`.
- **CLI:** `docker compose run --rm sync grepogram <command>`. It works while `mcp` cannot start, so a broken `config.toml` can be fixed the same way (`docker compose run --rm sync nano /data/config.toml`).
- **One sync at a time.** While the `sync` service is syncing, the `sync` tool and `sources_remove` answer that another sync is running, and `search` answers without refreshing the index. `research_run` is not refused: it still makes the approved joins and admission requests on Telegram, reports `stopped_by: sync_busy`, and fetches on the next run. Try again, or lower `SYNC_BUDGET_S`.
- **A failing sync** (no session yet, no sources, a lock held) is logged and retried after the interval; the container stays up. A `SYNC_INTERVAL_S` that is not a positive whole number of seconds stops it with a message instead.
- **Backup:** stop both writers, then archive the volume into a file only you can read. It holds the sessions, so keep it like a password. Copying `index.db` alone from a running system misses what is still in `index.db-wal`.
- **Upgrade:** back up first, then `git pull` and `docker compose build && docker compose up -d`. A new version may migrate the index, and that is one-way: an older version refuses to open it, so going back means restoring the archive.
- **Stop:** `docker compose down` keeps the volume. `docker compose down -v` deletes it, sessions and index included; end the sessions first with `grepogram accounts rm` or in Telegram under Settings, Devices.

### Backup and restore

```bash
docker compose stop mcp sync
(umask 077; docker compose run --rm -T sync tar -C /data --exclude=./huggingface -cf - . > ~/grepogram-backup.tar)
docker compose start mcp sync
```

To restore it (with the old version checked out and built, after an upgrade you are undoing):

```bash
docker compose stop mcp sync
docker compose run --rm -T sync sh -c 'find /data -mindepth 1 -delete && tar -C /data -xf -' < ~/grepogram-backup.tar
docker compose up -d
```
