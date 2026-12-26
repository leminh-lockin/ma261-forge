"""Merge everything the agents produced and regenerate the factual reports. Safe to run at any time."""
import collections, datetime as dt, hashlib, json, pathlib, subprocess, sys
R = pathlib.Path(__file__).resolve().parent.parent; PY = R / ".venv/bin/python"; J = lambda p, d=None: json.loads((R / p).read_text()) if (R / p).exists() else d
def run(*a, t=1500):
    r = subprocess.run([PY, *a], cwd=R, capture_output=True, text=True, timeout=t); print("$", *a, "\n ", (r.stdout + r.stderr)[-500:].strip()); return r.returncode == 0

seeds = sys.argv[1] if len(sys.argv) > 1 else "24"
run("-m", "tools.build_bank", "--seeds", seeds, "--exam-seeds", "8", "--workers", "6"); run("pipeline/publish_papers.py")
if any((R / "content/segments").glob("*.json")): run("pipeline/video_index.py")
B, S, X, P, V, A = J("content/bank_report.json"), J("content/skills.json"), J("content/exams.json"), J("content/papers.json", []), J("content/video_index.json", {}), J("content/papers_report.json", {})
now = dt.datetime.now().strftime("%Y-%m-%d %H:%M"); D = pathlib.Path.home() / "Downloads"

# ---- sources ----
FP = R / "state/fingerprints.json"; seen = J("state/fingerprints.json", {})
def fp(p):
    s = p.stat(); k = f"{p}|{s.st_size}|{int(s.st_mtime)}"
    if k not in seen: seen[k] = fingerprint(p, s)
    return seen[k]
def fingerprint(p, s):
    if s.st_size < 5e7: return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()
    with open(p, "rb") as f: h = hashlib.sha256(f.read(1 << 20)); f.seek(-(1 << 20), 2); h.update(f.read())
    return f"sha256-first-last-MiB:{h.hexdigest()}"
src = []; add = lambda p, k, t, o, st: src.append(dict(path=str(p), type=k, title=t, bytes=p.stat().st_size, fingerprint=fp(p), source=o, available=True, status=st)) if p.exists() else src.append(dict(path=str(p), type=k, title=t, available=False))
for l in S["lessons"]:
    done = (R / f"data/transcripts/{l['video']}.json").exists(); add(D / f"Chenflix_MA261/raw/{l['video']}.mp4", "lecture", l["title"], "Chen, MA 261 Spring 2023, Purdue MediaSpace", "transcribed" if done else "not transcribed")
add(D / "Chenflix_MA261/MA261_Complete_42_Videos.mp4", "merged video", "All 42 lectures", "made from the individual lectures", "chapter offsets recorded")
for f in sorted(D.glob("Book-2026*/Book/**/*.pdf")): add(f, "textbook" if "Briggs" in f.name else "solutions manual", f.stem[:80], "local copy supplied by the student", "exercises and solutions cut into local pictures, never uploaded")
for x in X:
    for k in ("paper", "key", "solution"):
        if x[k] and "file" in x[k]: src.append(dict(path=str(R / "data/exams" / x[k]["file"]), type=f"exam {k}", title=f"{x['term']} {x['year']} {x['exam']}", bytes=(R / "data/exams" / x[k]["file"]).stat().st_size, fingerprint="sha256:" + x[k]["sha256"], source=x[k]["url"], available=True, status=A.get(x["id"], {}).get("status", "archived only") if k == "paper" else "archived"))
add(R / "data/raw/official/261StudyGuide.pdf", "official study guide", "Credit exam study guide, June 2011", "Purdue Department of Mathematics", "52 practice problems imported")
FP.write_text(json.dumps(seen)); (R / "SOURCE_MANIFEST.json").write_text(json.dumps(src, indent=1, ensure_ascii=False))
(R / "resources_manifest.json").write_text(json.dumps(src, indent=1, ensure_ascii=False))

# ---- coverage ----
off = [s for s in S["skills"] if s["official"]]; fam = B["families_per_skill"]; pq = collections.Counter(q["skills"][0] for p in P if not p["heldout"] for q in p["questions"] if q["skills"]); held = sum(p["heldout"] for p in P)
rec = collections.Counter(q["skills"][0] for p in P if p["year"] >= 2022 and not p["heldout"] for q in p["questions"] if q["skills"]); gaps = [s["id"] for s in S["skills"] if not fam.get(s["id"])]; rare = [s["name"] for s in off if P and not pq[s["id"]]]
rows = "\n".join(f"| {s['lesson'] or '-'} | {s['section'] or '-'} | {s['name']} | {fam.get(s['id'], 0)} | {pq[s['id']]} | {rec[s['id']]} | {len(V.get(s['id'], [])) or '-'} |" for s in S["skills"])
(R / "COVERAGE_REPORT.md").write_text(f"""# Coverage report

Generated {now}. Baseline: Purdue's Fall 2026 MA 26100 calendar (37 lessons, Briggs 3rd ed. 13.1 to 17.8, plus 12.1) and the five learning objectives in the Spring 2026 syllabus.

- Skills: {len(S['skills'])} ({len(off)} official, {len(S['skills']) - len(off)} prerequisites). Every official lesson has at least one skill.
- Skills without any verified question: {', '.join(gaps) or 'none'}
- Skills with a lecture clip: {sum(s['id'] in V for s in S['skills'])}
- Official skills never the main topic of a published past question: {', '.join(rare) if P else 'not analysed yet'}
- Change of variables (16.7) is not on the official calendar, so it is not taught here.

Past counts leave out the held-out finals. Past frequency is not a forecast. Skill labels on past questions were assigned by AI.

| Lesson | Section | Skill | Question families | Past questions | Since 2022 | Lecture clips |
|---|---|---|---|---|---|---|
{rows}
""")
# ---- mathematics ----
q = B["quarantined"]; pub = [k for k, v in A.items() if v["status"] == "published"]; wh = {k: v for k, v in A.items() if v["status"] == "withheld"}; dif = [d for k in pub for d in A[k]["differences"]]
run("tools/blind_bank.py", "compare"); BR = J("content/blind/result.json", {}); BD = J("content/blind/disagreements.json", []); BN = J("content/blind/resolved.json", {})
nl = chr(10)
blind = f"""## Blind check of generated questions
- One variant of each family went to an agent told to use only the statement and the choices. Nothing technically stopped it from opening the answer files; its written reasons read like real derivations. Checked: {BR.get('checked', 0)}. Same answer as the bank: {BR.get('agree', 0)}.
- Questions whose text or choices changed after the check are not counted. Each disagreement or reported defect was examined:
{nl.join(f"  - {d['id']}: {BN.get(d['id'], 'not examined yet')}" for d in BD) or '  - none'}"""
rv = sorted((R / "AGENT_REPORTS").glob("review_*.md"))
(R / "MATHEMATICAL_AUDIT.md").write_text(f"""# Mathematical audit

Generated {now}.

## Generated questions
- Families in the app: {B['families']}. Items: {B['items']} ({B['practice_items']} for practice, {B['exam_items']} only for mock exams). Items of one family are variants, not new ideas.
- Every item passed: answer equals an independent recomputation; five distinct options; exactly one correct; finite real values; same seed gives same item; balanced formulas.
- For conceptual items the check evaluates every option. The strength of that check depends on code written by an AI agent.
- One failing variant removes the whole family. Held back now: {len(q)}
{chr(10).join(f'  - {k}: {v[0][:160]}' for k, v in q.items())}
- Modules reviewed by a second agent: {len(rv)} (AGENT_REPORTS/review_*.md)

{blind}

## Past Purdue exams
- An AI solved each paper without the key. A paper is published only if at least 80% of those answers match Purdue's key.
- Published: {len(pub)} papers, {sum(len(p['questions']) for p in P)} questions, {held} held-out finals. Withheld: {len(wh)}. Not checked: {sum(v['status'] == 'not checked yet' for v in A.values())}.
- The app grades with Purdue's official key. Four questions had lost part of their formula in the picture; the pictures were repaired and these four were then solved with the key known (f2025-final-4, s2023-final-10, s2017-final-8 and 9).
- Fall 2023 final 16 and 20 have no correct choice as printed. Purdue's key accepts every answer, and so does the app.
- Disagreements, checked by hand. Both answers score, the review explains why, and these questions stay out of topic practice:
{chr(10).join('  - ' + d for d in dif) or '  - none'}
{chr(10).join(f"- Withheld {k}: {v['agree']} of {v['answered']} answers matched" for k, v in wh.items())}
""")
tasks = subprocess.run([PY, "ops/runner.py", "status"], cwd=R, capture_output=True, text=True).stdout.splitlines(); st = collections.Counter(t.split(" | ")[1] for t in tasks); T = (R / "TASKS.md").read_text()
(R / "PROJECT_STATUS.md").write_text(f"""# Project status

Generated {now}.

Start: `./start.sh`, then http://127.0.0.1:8261

| | |
|---|---|
| Question families / items | {B['families']} / {B['items']} |
| Skills with verified questions | {len(S['skills']) - len(gaps)} of {len(S['skills'])} |
| Past papers published | {len(P)} ({sum(len(p['questions']) for p in P)} questions), {held} held-out finals |
| Briggs exercises | {len(J("content/briggs.json", []))} with solutions, {sum(r["core"] for r in J("content/briggs.json", []))} recommended |
| Lectures transcribed | {len(list((R / 'data/transcripts').glob('*.json')))} of 42 |
| Skills with lecture clips | {len(V)} |
| Agent tasks | {dict(st)} |

## Open work
{chr(10).join(l for l in T.splitlines() if l.startswith('- [ ]')) or 'None.'}

## Resume development
`tmux new -d -s forge-night ops/night.sh` continues the queue. `.venv/bin/python ops/finalize.py` merges results. `ops/gate.sh` is the delivery check.
""")
print("families", B["families"], "items", B["items"], "papers", len(P), "clips", len(V), "gaps", gaps, "tasks", dict(st))
