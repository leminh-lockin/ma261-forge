#!/bin/bash
# Delivery gate: everything must be ticked, built, tested and actually serving.
cd "$(dirname "$0")/.." || exit 1
[ -f TASKS.md ] && ! grep '^- \[ \]' TASKS.md | grep -vq 'ops/gate.sh' || { echo "open tasks remain"; exit 1; }
for f in README.md START_HERE.md SOURCE_MANIFEST.json COVERAGE_REPORT.md MATHEMATICAL_AUDIT.md QA_REPORT.md KNOWN_LIMITATIONS.md PROJECT_STATUS.md install.sh start.sh stop.sh; do [ -s $f ] || { echo "missing $f"; exit 1; }; done
timeout 900 .venv/bin/python -m pytest -q tests || exit 1
./start.sh --no-browser && sleep 2 && curl -sf -m 10 http://127.0.0.1:8261/api/health; rc=$?; ./stop.sh; exit $rc
