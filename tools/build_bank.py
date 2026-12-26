"""Audit every module and write passing items to content/bank.db. python -m tools.build_bank [--seeds 24]
Seeds from EXAM_SEED up are reserved for mock exams and never appear in practice."""
import argparse, concurrent.futures as cf, importlib, json, os, pathlib, random, re, signal, sqlite3
from gen import core
from tools import audit
EXAM_SEED = 1000


def option(v):
    return v if isinstance(v, str) else f"${core.tex(v)}$" if not isinstance(v, (tuple, list)) else f"${core.vec(v)}$"


def tidy(x):
    """Print `x--3` as `x+3` and `a+-b` as `a-b` inside formulas. Text and values stay the same."""
    if isinstance(x, (list, tuple)): return [tidy(y) for y in x]
    lead = lambda t: re.sub(r"(\\langle|\\left|[,(\[=]|\\cdot|\\times)(\s*)-\s*-\s*(?=[\w\\(])", r"\1\2 ", t)  # a double minus at the start of an entry
    fix = lambda m: re.sub(r"(?<=[\w)}\]])\s*-\s*-\s*(?=[\w\\(])", " + ", re.sub(r"\+\s*-\s*(?=[\w\\(])", "- ", lead(re.sub(r"\\varphi(?=[a-zA-Z])", r"\\varphi ", m[0]))))
    return re.sub(r"\$\$[^$]+\$\$|\$[^$]+\$", fix, x) if isinstance(x, str) else x


def item(a):
    mod, fid, seed = a
    importlib.import_module(mod); f = core.FAMILIES[fid]
    def boom(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, boom); signal.alarm(30)
    try:
        bad = audit.problems(fid, seed)
        if bad: return fid, seed, bad, None
        q = core.make(fid, seed)
        opts = [dict(t=tidy(option(q.answer)), ok=True)] + [dict(t=tidy(option(v)), ok=False, err=e, why=tidy(w)) for v, e, w in q.distractors]
        if len({o["t"] for o in opts}) != 5: return fid, seed, ["options look identical"], None
        random.Random(f"o{fid}{seed}").shuffle(opts)
        return fid, seed, [], (f"{fid}#{seed}", fid, seed, f.level, f.kind, json.dumps(f.skills), f.seconds, f.title, tidy(q.stem), json.dumps(opts), json.dumps(tidy(q.solution)), tidy(q.idea),
                               json.dumps(tidy(q.hints)), json.dumps(q.viz) if q.viz else None, int(seed >= EXAM_SEED))
    except Exception as e: return fid, seed, [repr(e)], None
    finally: signal.alarm(0)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--seeds", type=int, default=24); p.add_argument("--exam-seeds", type=int, default=8); p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(); jobs = []; known = {s["id"] for s in json.load(open("content/skills.json"))["skills"]}; quarantine = {}
    for f in sorted(pathlib.Path("gen").glob("*.py")):
        if f.stem in ("__init__", "core"): continue
        try: importlib.import_module(f"gen.{f.stem}")
        except Exception as e: quarantine[f.stem] = [f"import failed: {e!r}"]
    for k, f in core.FAMILIES.items():
        if set(f.skills) - known: quarantine[k] = ["unknown skill"]; continue
        jobs += [(f.build.__module__, k, s) for s in [*range(a.seeds), *range(EXAM_SEED, EXAM_SEED + a.exam_seeds)]]
    rows = []; bad = {}
    with cf.ProcessPoolExecutor(a.workers) as ex:
        for fid, seed, out, row in ex.map(item, jobs, chunksize=8):
            if out: bad.setdefault(fid, []).append(f"seed {seed}: {out[0]}")
            else: rows.append(row)
    # One failing seed means the family's logic is suspect: hold back the whole family.
    quarantine.update({k: v[:4] for k, v in bad.items()}); seen = set(); keep = []
    for r in rows:
        if r[1] in quarantine: continue
        key = (r[1], r[8], r[9] and json.dumps(sorted(o["t"] for o in json.loads(r[9]))))
        if key not in seen: seen.add(key); keep.append(r)
    tmp = pathlib.Path("content/bank.tmp"); tmp.unlink(missing_ok=True); c = sqlite3.connect(tmp)
    c.execute("create table items(id text primary key, family text, seed int, level int, kind text, skills text, seconds int, title text, stem text, options text, solution text, idea text, hints text, viz text, exam int)")
    c.executemany(f"insert into items values({','.join('?' * 15)})", keep); c.execute("create index f on items(family, exam)"); c.commit(); c.close(); os.replace(tmp, "content/bank.db")
    fams = {r[1] for r in keep}; cover = {s: sum(s in core.FAMILIES[f].skills for f in fams) for s in known}
    rep = dict(families=len(fams), items=len(keep), practice_items=sum(not r[14] for r in keep), exam_items=sum(r[14] for r in keep), quarantined=quarantine, families_per_skill=cover)
    pathlib.Path("content/bank_report.json").write_text(json.dumps(rep, indent=1)); print({k: v for k, v in rep.items() if k not in ("families_per_skill", "quarantined")}, "quarantined:", list(quarantine), "uncovered:", [s for s, n in cover.items() if not n])


if __name__ == "__main__":
    main()
