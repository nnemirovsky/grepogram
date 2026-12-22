#!/bin/sh
# Run `grepogram sync` forever. A failed run, another process holding the sync lock included
# (exit 1), is retried after the interval. SIGTERM ends a running sync: the index is SQLite, and
# the next run resumes where this one stopped.
interval=${SYNC_INTERVAL_S:-900}
budget=${SYNC_BUDGET_S:-600}
child=

stop() {
    [ -n "$child" ] && kill "$child" 2>/dev/null
    wait
    exit 0
}
trap stop TERM INT

while :; do
    grepogram sync --budget "$budget" &
    child=$!
    wait "$child" || echo "sync failed (exit $?); retrying in ${interval}s" >&2
    sleep "$interval" &
    child=$!
    wait "$child"
done
