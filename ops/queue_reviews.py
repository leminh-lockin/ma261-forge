"""Queue a second-agent review for every finished question module that has none yet."""
import pathlib, sqlite3, subprocess, sys
R = pathlib.Path(__file__).resolve().parent.parent; (R / "AGENT_REPORTS").mkdir(exist_ok=True)
c = sqlite3.connect(f"file:{R}/state/queue.db?mode=ro", uri=True); T = {i: (s, a) for i, s, a in c.execute("select id,status,agent from tasks")}
for f in (R / "gen").glob("muse_*.py"): T.setdefault("gen-" + f.stem, ("done", "muse"))
for i, (s, who) in list(T.items()):
    m = i[4:]
    if not i.startswith("gen-") or s != "done" or f"review-{m}" in T or not (R / f"gen/{m}.py").exists(): continue
    order = [a for a in ("claude", "gemini", "codex") if a != who]
    p = (f"You are the second pair of eyes on gen/{m}.py, written by another agent. Read gen/core.py and content/skills.json first. For every family in it, read the statement, the answer, each distractor with its reason, the solution steps and the check, as a careful calculus III professor would. "
         "Look for: wrong or ambiguous mathematics, missing domain, orientation or units, a distractor that is also correct, a reason that does not produce the distractor's value, a solution that skips the key step or contradicts the answer, a check that only repeats the same formula, poor English, trivial or unfair wording, badly printed signs such as $x--3$, a wrong skill id or level. "
         f"Work at least one variant of each family by hand. Fix real problems directly in gen/{m}.py, keep family ids stable, and do not rewrite what is correct. Then write AGENT_REPORTS/review_{m}.md: one line per family with its verdict (ok, or what was wrong and what you changed). Create or edit no other files.")
    chk = f".venv/bin/python -m tools.audit gen.{m} --seeds 16 --workers 3 && test -s AGENT_REPORTS/review_{m}.md"
    subprocess.run([sys.executable, "ops/runner.py", "add", f"review-{m}", p, "--agents", ",".join(order), "--timeout", "1800", "--check", chk], cwd=R, check=True)
    print("queued review", m, order)
