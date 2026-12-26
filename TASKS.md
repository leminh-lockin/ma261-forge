# TASKS
Shared list. Work top to bottom. Tick a box only after its check passes. The brief is summarised in ops/BRIEF.md.
Rules: stay inside this directory; never edit data/raw or data/exams; no sudo; never publish an item that fails `tools.audit`.

- [x] Official sources, exam archive index (content/exams.json), question contract (gen/core.py), auditor (tools/audit.py)
- [x] content/skills.json: skill graph mapped to the 37 official lessons (check: every lesson 1-37 has a skill)
- [x] gen/*.py: question families for every skill (check: `python -m tools.audit gen.X --seeds 12` for each module)
- [x] tools/build_bank.py: audited bank in content/bank.db
- [x] backend/: FastAPI + SQLite, diagnostic, mastery, scheduler, mistakes, exams, video streaming (check: pytest)
- [x] frontend/: React + TypeScript + Vite; Today, Learn, Practice, Exams, Progress (check: npm run build)
- [x] Video index from data/transcripts, linked to skills
- [x] Historical exams with keys, recent finals held out
- [x] tests/test_e2e.py: first-time student journey in a browser
- [x] install.sh, start.sh, stop.sh, START_HERE.md, README.md and the reports in section 22 of the brief
- [x] ops/gate.sh passes
