#!/bin/bash
# Independent of any chat session. Runs the queue, continues open tasks if the lead goes quiet, suspends when the gate passes.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; n=0; END=$(( $(date +%s) + 13*3600 )); say(){ echo "$(date '+%F %T') $*" >> state/night.log; }
quiet(){ [ $(( $(date +%s) - $(stat -c %Y state/lead_heartbeat 2>/dev/null || echo 0) )) -gt ${QUIET:-2400} ]; }
idle(){ ms=$(gdbus call --session --dest org.gnome.Mutter.IdleMonitor --object-path /org/gnome/Mutter/IdleMonitor/Core --method org.gnome.Mutter.IdleMonitor.GetIdletime | grep -oE '[0-9]+' | tail -1); [ "${ms:-0}" -gt 900000 ]; }
while [ $(date +%s) -lt $END ]; do
  $PY ops/runner.py run --workers 7 >> state/night.log 2>&1
  $PY ops/finalize.py >> state/night.log 2>&1
  if { [ -f state/LEAD_DONE ] || quiet; } && ./ops/gate.sh > state/gate.log 2>&1; then
    git add -A; git commit -qm "Delivery gate passed"
    until idle; do sleep 60; done
    say "gate passed; suspending"; tmux kill-session -t forge-awake; sleep 5
    [ -n "$DRY" ] && { say "dry run"; exit; }; systemctl suspend; exit
  fi
  if quiet && [ $n -lt 40 ] && ! $PY ops/runner.py status | grep -q '| pending |'; then
    n=$((n+1)); say "lead quiet; steward $n"
    $PY ops/runner.py add "steward-$(date +%s)" "Read ops/BRIEF.md, TASKS.md, git log and state/gate.log if present. Complete the first unticked item in TASKS.md that you can finish properly, verify it with its check, tick it, and describe what you did in AGENT_REPORTS/. Do not start other items." --agents codex,claude,gemini --timeout 2700 --check ".venv/bin/python -m pytest -q tests"
  fi
  sleep 20
done
say "deadline reached without passing the gate; laptop left awake"
