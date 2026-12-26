#!/bin/bash
# Erases all learning progress and starts fresh. A copy of the old progress is kept. Option: --yes skips the question
cd "$(dirname "$(readlink -f "$0")")" || exit 1
D="${FORGE_DATA:-data/learner}"; [ -f "$D/learner.db" ] || { echo "There is no progress to erase."; exit 0; }
if [ "$1" != "--yes" ]; then read -rp "Erase all answers, exams, mistakes and settings? Type yes: " A; [ "$A" = yes ] || { echo "Nothing changed."; exit 0; }; fi
PORT=${FORGE_PORT:-8261}; ON=0; curl -sf -m 3 "http://127.0.0.1:$PORT/api/health" >/dev/null && ON=1; ./stop.sh >/dev/null
curl -sf -m 2 "http://127.0.0.1:$PORT/api/health" >/dev/null && { echo "The app is still running, so nothing was erased. Stop it first."; exit 1; }
mkdir -p "$D/backups"; B="$D/backups/before-reset-$(date +%Y%m%d-%H%M%S).db"
.venv/bin/python -c "import sqlite3,sys; a=sqlite3.connect(sys.argv[1]); b=sqlite3.connect(sys.argv[2]); a.backup(b); assert b.execute('pragma integrity_check').fetchone()[0]=='ok'" "$D/learner.db" "$B" || { echo "The safety copy failed, so nothing was erased."; exit 1; }
rm -f "$D/learner.db" "$D/learner.db-wal" "$D/learner.db-shm"
[ $ON = 1 ] && ./start.sh --no-browser; echo "Progress erased. Old copy: $B"
