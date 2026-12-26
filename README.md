# MA261 Forge

A calculus III trainer that runs on this computer and prepares you for Purdue's MA 26100 credit exam. It works offline and keeps all progress locally.

New here? Read [START_HERE.md](START_HERE.md).

```
./install.sh    # once
./start.sh      # opens http://127.0.0.1:8261
./stop.sh
./reset.sh      # erase progress, keeps a copy
```

## What it contains

- The 37 lessons of Purdue's official MA 26100 schedule, split into skills with prerequisites.
- Original multiple-choice questions, written as code that varies the numbers. Each answer is recomputed a second way before it enters the app.
- Past Purdue exams graded with Purdue's official answer keys. Three recent finals stay out of practice.
- Briggs exercises with the solutions manual, cut from your own PDFs, with a recommended set for each lesson.
- The Chenflix lectures on this computer, with searchable transcripts and clips for each skill.
- A daily plan, spaced review, a mistake notebook, timed mock exams and a readiness report.

Current counts are in [PROJECT_STATUS.md](PROJECT_STATUS.md). Known gaps are in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

## Where things are

| Path | Purpose |
|---|---|
| `backend/` | FastAPI server, learner model, SQLite storage |
| `frontend/` | React interface |
| `gen/` | Question families |
| `tools/`, `pipeline/` | Question checks, exam import, transcripts, lecture clips |
| `content/` | Skills, papers, clips, question bank |
| `data/learner/` | Your progress and daily backups |
| `data/exams/`, `data/transcripts/` | Downloaded exams and lecture transcripts |
| `ops/` | Overnight task queue and delivery check |

Lecture videos are read from `~/Downloads/Chenflix_MA261`. Set `FORGE_VIDEO` if you move them.

## Common tasks

- Run the tests: `.venv/bin/python -m pytest tests`
- Rebuild questions and reports: `.venv/bin/python ops/finalize.py`
- Check one question module: `.venv/bin/python -m tools.audit gen.geom_vectors --seeds 12`
- Use another port: `FORGE_PORT=8300 ./start.sh`

## After cloning from GitHub

The textbook, lectures, transcripts, exam files and personal progress are not in this repository. The original questions work right after `./install.sh`. To restore the rest from your own copies:

- Past exams: `.venv/bin/python pipeline/exams.py data/raw`, then `.venv/bin/python pipeline/papers.py`. This downloads them from Purdue's public archive.
- Briggs exercises: `.venv/bin/python pipeline/briggs.py`, then `.venv/bin/python pipeline/briggs_pick.py`. This needs the textbook and solutions PDFs in `~/Downloads/Book-2026*/Book`.

To update the public repository: `ops/publish.sh`.
