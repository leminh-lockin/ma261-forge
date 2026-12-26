"""Content (read only) and learner state (SQLite with migrations and daily backups)."""
import json, os, pathlib, sqlite3, threading, time
ROOT = pathlib.Path(__file__).resolve().parent.parent
CONTENT = ROOT / "content"
DATA = pathlib.Path(os.environ.get("FORGE_DATA", ROOT / "data/learner"))
MIGRATIONS = ["""
create table settings(k text primary key, v text);
create table sessions(id integer primary key, mode text, skill text, started real, finished real, target int, meta text default '{}');
create table attempts(id integer primary key, ts real, session int, item text, family text, level int, correct int, chosen int, err text,
  seconds real, hints int, confidence int, scratch text default '', note text default '');
create index at_item on attempts(item); create index at_ts on attempts(ts);
create table exams(id integer primary key, kind text, ref text, title text, started real, seconds int, finished real, items text, answers text default '{}', flags text default '[]', times text default '{}', score real);
create table steps(day text, step text, ts real, primary key(day, step));
create table video(id text primary key, pos real, ts real);
""", """
create table briggs(id integer primary key, ts real, ex text, skill text, grade int, seconds real);
create index bg_ex on briggs(ex);
"""]
_l = threading.local()
LOCK = threading.RLock()  # one change at a time, so a double click or a second tab cannot record twice


def db():
    if getattr(_l, "path", None) != DATA:
        DATA.mkdir(parents=True, exist_ok=True)
        _l.c = sqlite3.connect(DATA / "learner.db", timeout=20, isolation_level=None); _l.c.row_factory = sqlite3.Row; _l.path = DATA
        _l.c.execute("pragma journal_mode=wal")
    return _l.c


def rescue():
    """If a crash or full disk damaged the progress file, set it aside and return to the newest good copy."""
    f = DATA / "learner.db"
    try:
        if not f.exists() or db().execute("pragma quick_check").fetchone()[0] == "ok": return None
    except sqlite3.DatabaseError as e:
        if "locked" in str(e): raise
    try: _l.c.close()
    except (AttributeError, sqlite3.Error): pass
    _l.path = None; t = time.strftime("%Y%m%d-%H%M%S")
    for x in ("", "-wal", "-shm"):
        if (g := DATA / f"learner.db{x}").exists(): g.rename(DATA / f"damaged-{t}.db{x}")
    for b in sorted((DATA / "backups").glob("learner-*.db"), reverse=True):
        try:
            s = sqlite3.connect(b); ok = s.execute("pragma quick_check").fetchone()[0] == "ok"
            if ok: d = sqlite3.connect(f); s.backup(d); d.close(); s.close(); print("Progress restored from", b.name); return b.name
        except sqlite3.DatabaseError: continue
    return "empty"


def migrate():
    c = db(); v = c.execute("pragma user_version").fetchone()[0]
    for n in range(v, len(MIGRATIONS)):
        c.executescript(f"begin; {MIGRATIONS[n]}; pragma user_version={n + 1}; commit;")


def backup(keep=14):
    d = DATA / "backups"; d.mkdir(exist_ok=True); dst = d / f"learner-{time.strftime('%Y%m%d')}.db"
    if not dst.exists():
        dst.with_suffix(".tmp").unlink(missing_ok=True)  # left by an interrupted copy
        t = sqlite3.connect(dst.with_suffix(".tmp")); db().backup(t); t.close(); os.replace(dst.with_suffix(".tmp"), dst)
        for old in sorted(d.glob("learner-*.db"))[:-keep]: old.unlink()
    return dst


def setting(k, default=None):
    r = db().execute("select v from settings where k=?", (k,)).fetchone(); return json.loads(r[0]) if r else default


def set_setting(k, v): db().execute("insert or replace into settings values(?,?)", (k, json.dumps(v)))


class Bank:
    def __init__(self):
        g = json.loads((CONTENT / "skills.json").read_text()); self.areas = g["areas"]; self.lessons = g["lessons"]
        self.skills = {s["id"]: s for s in g["skills"]}
        self.items = {}
        if (CONTENT / "bank.db").exists():
            c = sqlite3.connect(f"file:{CONTENT / 'bank.db'}?mode=ro", uri=True); c.row_factory = sqlite3.Row
            for r in c.execute("select * from items"):
                d = dict(r)
                for k in ("skills", "options", "solution", "hints", "viz"): d[k] = json.loads(d[k]) if d[k] else None
                self.items[d["id"]] = d
        # Real Purdue questions join practice when an independent solution agreed with the official key. Held-out finals never do.
        f = CONTENT / "papers.json"
        for p in json.loads(f.read_text()) if f.exists() else []:
            for q in p["questions"]:
                if not (ROOT / "data/papers" / q["image"]).exists() or p["heldout"] or not q["agrees"] or len(q["accept"]) != 1 or not q["skills"] or q["skills"][0] not in self.skills: continue
                self.items[q["id"]] = dict(id=q["id"], family="purdue:" + q["id"], seed=0, level=3, kind="purdue", skills=[s for s in q["skills"][:2] if s in self.skills], seconds={"Final": 360, "Guide": 280}.get(p["exam"], 300), title=f"{p['title']}, question {q['n']}",
                    stem="", image=q["image"], options=[dict(t=c, ok=n == q["answer"]) for n, c in enumerate(q["letters"])], solution=q["steps"], idea=self.skills[q["skills"][0]]["explain"], hints=[], viz=None, exam=0)
        self.fams = {}
        for i in self.items.values(): self.fams.setdefault(i["family"], []).append(i)
        self.by_skill = {s: [] for s in self.skills}
        for f, its in self.fams.items():
            for n, s in enumerate(its[0]["skills"]): self.by_skill[s].append((f, n == 0))
        # Unlocks: how many skills depend on this one, directly or not.
        self.unlocks = {s: 0 for s in self.skills}
        for s in self.skills:
            seen, todo = set(), list(self.skills[s]["prereqs"])
            while todo:
                p = todo.pop()
                if p not in seen: seen.add(p); todo += self.skills[p]["prereqs"]
            for p in seen: self.unlocks[p] += 1
