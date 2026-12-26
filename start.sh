#!/bin/bash
# Starts MA261 Forge and opens it in the browser. Options: --no-browser
cd "$(dirname "$(readlink -f "$0")")" || exit 1
[ -x .venv/bin/python ] && [ -f frontend/dist/index.html ] && [ -f content/bank.db ] || { echo "Not installed yet. Run ./install.sh first."; exit 1; }
PORT=${FORGE_PORT:-8261}; URL="http://127.0.0.1:$PORT"; mkdir -p state
if ! curl -sf -m 3 "$URL/api/health" >/dev/null; then
  setsid nohup .venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port "$PORT" > state/server.log 2>&1 < /dev/null &
  echo $! > "state/server-$PORT.pid"
  for i in $(seq 40); do curl -sf -m 2 "$URL/api/health" >/dev/null && break; sleep .5; done
  curl -sf -m 3 "$URL/api/health" >/dev/null || { echo "The app did not start. Details: $PWD/state/server.log"; tail -5 state/server.log; exit 1; }
fi
echo "MA261 Forge is running at $URL"; [ "$1" = "--no-browser" ] || xdg-open "$URL" >/dev/null 2>&1 &
