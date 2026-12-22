#!/bin/sh
# Run `grepogram sync` forever. A failed run, another process holding the sync lock included
# (exit 1), is retried after the interval. SIGTERM ends a running sync: the index is SQLite, and
# the next run resumes where this one stopped.
interval=${SYNC_INTERVAL_S:-900}
budget=${SYNC_BUDGET_S:-600}
child=

# `sleep` fails at once on anything else, and the loop would sync back to back
case $interval in
'' | 0* | *[!0-9]*)
    echo "SYNC_INTERVAL_S must be a positive whole number of seconds, got '$interval'" >&2
    exit 2
    ;;
esac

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
