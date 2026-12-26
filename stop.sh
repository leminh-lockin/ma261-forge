#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")" || exit 1
F="state/server-${FORGE_PORT:-8261}.pid"; P=$(cat "$F" 2>/dev/null)
[ -n "$P" ] && kill -0 "$P" 2>/dev/null || P=$(pgrep -f -- "backend.app:app .*--port ${FORGE_PORT:-8261}\$" | head -1)  # the pid file can be missing
if [ -n "$P" ] && tr '\0' ' ' < "/proc/$P/cmdline" 2>/dev/null | grep -q "backend.app:app"; then
  kill "$P"; for i in $(seq 30); do kill -0 "$P" 2>/dev/null || break; sleep .1; done  # an open video can hold the server
  kill -9 "$P" 2>/dev/null
  echo "Stopped. Your progress is saved.";
else echo "The app is not running."; fi
rm -f "$F"
