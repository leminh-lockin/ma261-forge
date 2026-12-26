#!/bin/bash
# Sets everything up inside this folder. No sudo. Safe to run again.
set -e; cd "$(dirname "$(readlink -f "$0")")"
command -v node >/dev/null || { echo "Node.js 20 or newer is required."; exit 1; }
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then uv venv --python 3.12 .venv; uv pip install --python .venv/bin/python -r requirements.txt
  else python3 -m venv .venv; .venv/bin/pip install -r requirements.txt; fi
fi
(cd frontend && npm ci --no-audit --no-fund && npm run build)
[ -f content/bank.db ] || .venv/bin/python -m tools.build_bank
echo "Ready. Start with ./start.sh"
printf '[Desktop Entry]\nType=Application\nName=MA261 Forge\nComment=Calculus III trainer\nExec="%s/start.sh"\nTerminal=false\nCategories=Education;\n' "$PWD" > MA261-Forge.desktop; chmod +x MA261-Forge.desktop
