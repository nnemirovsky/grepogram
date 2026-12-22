# grepogram-mcp over HTTP, and `grepogram` for the sync service and for signing in.
# Build from the repository root (deploy/compose.yml does).
FROM ghcr.io/astral-sh/uv:0.13.6 AS uv

FROM debian:trixie-20261218-slim

# nano: config.toml holds the Telegram api keys and is edited inside the container
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates nano \
    && rm -rf /var/lib/apt/lists/*

# Extras to install, space separated. "media" reads PDF and DOCX; add "onnx" for a local query
# embedder, or "dense" for local torch models (several GB).
ARG EXTRAS="media"

# sqlite-vec is a loadable extension, so the interpreter is uv's own build, which can load it
ENV UV_MANAGED_PYTHON=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app
COPY --from=uv /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock .python-version ./
RUN set -f; flags=""; for extra in $EXTRAS; do flags="$flags --extra $extra"; done; \
    uv sync --locked --no-dev --no-install-project --no-cache $flags

COPY README.md LICENSE ./
COPY grepogram ./grepogram
RUN set -f; flags=""; for extra in $EXTRAS; do flags="$flags --extra $extra"; done; \
    uv sync --locked --no-dev --no-editable --no-cache $flags

COPY --chmod=0755 deploy/sync-loop.sh /usr/local/bin/sync-loop

RUN useradd --uid 10001 --user-group --create-home grepogram \
    && install -d -m 0700 -o grepogram -g grepogram /data

# config, sessions, index, research store, locks, logs and the model cache: one volume
ENV PATH="/app/.venv/bin:$PATH" \
    GREPOGRAM_HOME=/data \
    HF_HOME=/data/huggingface

USER grepogram
CMD ["grepogram-mcp", "--http", "--host", "0.0.0.0"]
