import datetime as dt, functools, json, os, pathlib, random, re, sqlite3, time
from contextlib import asynccontextmanager
from typing import Annotated
from fastapi import FastAPI, HTTPException, Path
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .engine import EXAM, SESSIONS, Engine
from .store import CONTENT, LOCK, ROOT, Bank, backup, db, migrate, rescue, set_setting, setting

E: Engine = None
VIDEO = pathlib.Path(os.environ.get("FORGE_VIDEO", pathlib.Path.home() / "Downloads/Chenflix_MA261"))


def safe_backup():
    try: backup()
    except (OSError, sqlite3.Error) as e: print("Backup failed:", e)  # never a reason to stop studying

def alone(f):
    @functools.wraps(f)
    def g(*a, **k):
        with LOCK: return f(*a, **k)
    return g

ID = Annotated[int, Path(ge=1, le=2**53)]


@asynccontextmanager
async def life(_):
    global E
    rescue(); migrate(); safe_backup(); E = Engine(Bank()); yield

app = FastAPI(title="MA261 Forge", lifespan=life)


def load(name, default):
    p = CONTENT / name; return json.loads(p.read_text()) if p.exists() else default


def public(i, why=""):
    return dict(id=i["id"], family=i["family"], title=i["title"], level=i["level"], kind=i["kind"], seconds=i["seconds"], stem=i["stem"], options=[o["t"] for o in i["options"]], nhints=len(i["hints"]), viz=i["viz"], image=i.get("image"),
                skills=[dict(id=s, name=E.b.skills[s]["name"]) for s in i["skills"]], why=why)


def solved(i):
    seg = segment(i["skills"][0]); return dict(answer=next(n for n, o in enumerate(i["options"]) if o["ok"]), notes=[dict(why=o.get("why"), err=o.get("err")) for o in i["options"]], solution=i["solution"], idea=i["idea"], video=seg)


def segment(skill):
    s = E.b.skills[skill]; segs = load("video_index.json", {}).get(skill)
    if segs: return segs[0]
    l = next((l for l in E.b.lessons if l["lesson"] == s["lesson"]), None)
    return dict(video=l["video"], start=0, end=None, title=l["title"], confidence="lesson") if l else None


@app.get("/api/health")
def health(): return dict(ok=True, items=len(E.b.items), families=len(E.b.fams), skills=len(E.b.skills))


@app.get("/api/today")
def today():
    safe_backup()  # one copy a day, also when the app stays open for weeks
    r = E.readiness(); st = E.state(); weak = sorted([s for s in st.values() if s["evidence"] > 0 and s["status"] in ("weak", "learning", "fading")], key=lambda s: s["mastery"])[:4]
    week = db().execute("select date(ts,'unixepoch','localtime') d, count(*) n, sum(correct) c, sum(seconds) s from attempts where ts>? group by d order by d", (time.time() - 7 * 86400,)).fetchall()
    return dict(plan=E.plan(), tier=r["tier"], counts=r["counts"], weak=[dict(id=s["id"], name=E.b.skills[s["id"]]["name"], mastery=s["mastery"], status=s["status"]) for s in weak], week=[dict(x) for x in week], sessions=SESSIONS, format=EXAM)


class Settings(BaseModel):
    exam: str | None = None
    hours: float | None = Field(None, ge=.5, le=14)
    days: int | None = Field(None, ge=0, le=120)  # length of the lesson plan; 0 means use the time until the exam

@app.post("/api/settings")
def settings(s: Settings):
    if s.exam:
        try: dt.datetime.fromisoformat(s.exam)
        except ValueError: raise HTTPException(422, "Use a date such as 2027-01-16T10:00")
        set_setting("exam", s.exam)
    if s.hours: set_setting("hours", s.hours)
    if s.days is not None: set_setting("plan_days", s.days); set_setting("plan_start", dt.date.today().isoformat()); set_setting("lessons_today", {})
    return dict(exam=setting("exam", SESSIONS[0]), hours=setting("hours", 5))


def book(s):
    b = load("book.json", {}); k = (s["section"] or "").split("-"); return dict(section=k[0], **b[k[0]]) if k[0] in b and len(k) < 3 else None


@app.get("/api/course")
def course():
    st = E.state(); vi = load("video_index.json", {})
    return dict(areas=E.b.areas, lessons=E.b.lessons, skills=[{**s, **st[s["id"]], "families_available": len(E.b.by_skill[s["id"]]), "purdue": sum(f.startswith("purdue:") for f, _ in E.b.by_skill[s["id"]]), "videos": vi.get(s["id"], []), "book": book(s)} for s in E.b.skills.values()])


@app.get("/api/lesson/{n}")
def lesson(n: int):
    l = next((l for l in E.b.lessons if l["lesson"] == n), None)
    if not l: raise HTTPException(404, "No such lesson")
    st = E.state(); vi = load("video_index.json", {}); out = []
    for s in E.b.skills.values():
        if s["lesson"] != n: continue
        fams = sorted(((E.b.fams[f][0]["level"], f) for f, main in E.b.by_skill[s["id"]] if main and any(not i["exam"] and not i.get("image") for i in E.b.fams[f])), key=lambda x: (E.b.fams[x[1]][0]["kind"] != "compute", abs(x[0] - 2), x[1])); ex = None
        if fams:  # the worked example is the family's first variant; practice then uses other variants
            i = next(i for i in E.b.fams[fams[0][1]] if not i["exam"]); ex = {**public(i), **solved(i)}
        out.append({**s, **st[s["id"]], "example": ex, "videos": vi.get(s["id"], []), "book": book(s)})
    return dict(lesson=l, skills=out, next=n + 1 if n < 37 else None)


class Start(BaseModel):
    mode: str
    skill: str | None = None
    lesson: int | None = None
    target: int = Field(10, ge=1, le=60)
    step: str | None = None

@app.post("/api/session")
@alone
def start(s: Start):
    if s.mode not in ("diagnostic", "review", "mixed", "skill", "lesson", "transfer", "purdue"): raise HTTPException(422, "Unknown mode")
    if s.skill and s.skill not in E.b.skills: raise HTTPException(404, "Unknown skill")
    if s.mode == "diagnostic":
        r = db().execute("select id from sessions where mode='diagnostic' and finished is null order by id desc").fetchone()
        if r: return dict(id=r["id"], resumed=True)
        s.target = 24
    if s.mode == "lesson":
        p = E.plan()
        ids = [x["lesson"] for x in p["steps"] if x["kind"] == "lesson"]
        if s.lesson in ids: set_setting("lessons_today", dict(day=p["day"], ids=ids))
    c = db().execute("insert into sessions(mode,skill,started,target,meta) values(?,?,?,?,?)", (s.mode, s.skill, time.time(), s.target, json.dumps(dict(lesson=s.lesson, step=s.step))))
    return dict(id=c.lastrowid, resumed=False)


def sess(i):
    r = db().execute("select * from sessions where id=?", (i,)).fetchone()
    if not r: raise HTTPException(404, "No such session")
    return dict(r), [dict(a) for a in db().execute("select * from attempts where session=? order by id", (i,))]


@app.get("/api/session/{i}/next")
@alone
def nxt(i: ID):
    s, done = sess(i); meta = json.loads(s["meta"]); item = None; why = ""; skill = s["skill"]
    if not s["finished"] and len(done) < s["target"]:
        if s["mode"] == "lesson":
            ids = [k["id"] for k in E.b.skills.values() if k["lesson"] == meta["lesson"]]
            cnt = {k: sum(k == E.b.items[a["item"]]["skills"][0] for a in done if a["item"] in E.b.items) for k in ids}; skill = min(ids, key=lambda k: cnt[k])
        pend = meta.get("pending")  # reload keeps the same question
        if pend and pend in E.b.items and pend not in {a["item"] for a in done}: item, why = E.b.items[pend], meta.get("why", "")
        else:
            item, why = E.pick(s["mode"], skill, done)
            if item: meta.update(pending=item["id"], why=why); db().execute("update sessions set meta=? where id=?", (json.dumps(meta), i))
    if not item: return finish(i, complete=True)
    return dict(done=False, n=len(done) + 1, target=s["target"], mode=s["mode"], correct=sum(a["correct"] for a in done), item=public(item, why))


def finish(i, complete=False):
    s, done = sess(i); meta = json.loads(s["meta"])
    if not s["finished"]:
        db().execute("update sessions set finished=? where id=?", (time.time(), i))
        if s["mode"] == "diagnostic" and (len(done) >= 10 or complete and done): set_setting("diagnostic_done", True)
        enough = len(done) >= min(s["target"], 3) and len(done) >= .6 * s["target"] or s["mode"] == "review" and not [m for m in E.mistakes() if m["due"]]
        if meta.get("step") and enough: db().execute("insert or ignore into steps values(?,?,?)", (dt.date.today().isoformat(), meta["step"], time.time()))
    by = {}
    for a in done:
        it = E.b.items.get(a["item"])
        if it: x = by.setdefault(it["skills"][0], [0, 0]); x[0] += a["correct"]; x[1] += 1
    return dict(done=True, mode=s["mode"], total=len(done), correct=sum(a["correct"] for a in done), minutes=round(sum(a["seconds"] for a in done) / 60), skills=[dict(id=k, name=E.b.skills[k]["name"], correct=v[0], total=v[1]) for k, v in by.items()])

@app.post("/api/session/{i}/finish")
@alone
def fin(i: ID): return finish(i)

@app.post("/api/session/{i}/discard")
@alone
def session_discard(i: ID):
    """Just looking around: forget the session and every answer in it."""
    s, _ = sess(i)
    if s["finished"]: raise HTTPException(409, "This session is already finished")
    db().executescript(f"begin; delete from attempts where session={i}; delete from sessions where id={i}; commit;"); return dict(ok=True)


@app.get("/api/hint/{item}/{n}")
def hint(item: str, n: int):
    i = E.b.items.get(item)
    if not i or i["exam"] or not 0 <= n < len(i["hints"]): raise HTTPException(404, "No hint")
    return dict(hint=i["hints"][n])


class Answer(BaseModel):
    item: str
    chosen: int = Field(ge=-1, le=9)
    seconds: float = Field(ge=0)
    hints: int = Field(0, ge=0, le=9)
    confidence: int = Field(0, ge=0, le=3)
    scratch: str = Field("", max_length=20000)

@app.post("/api/session/{i}/answer")
@alone
def answer(i: ID, a: Answer):
    s, done = sess(i); it = E.b.items.get(a.item)
    if not it or a.item != json.loads(s["meta"]).get("pending"): raise HTTPException(409, "This question is no longer active")
    old = next((d for d in done if d["item"] == a.item), None)
    if old: raise HTTPException(409, "Already answered")
    aid, good = record(it, a.chosen, a.seconds, a.hints, a.confidence, a.scratch, i)
    st = E.state()[it["skills"][0]]
    return dict(attempt=aid, correct=good, **solved(it), skill=dict(id=st["id"], name=E.b.skills[st["id"]]["name"], mastery=st["mastery"], status=st["status"]))


def record(it, chosen, seconds, hints=0, confidence=0, scratch="", session=None):
    o = it["options"][chosen] if 0 <= chosen < len(it["options"]) else None; good = bool(o and o["ok"]); err = None if good else o.get("err") if o else "guess"
    if not good and confidence == 3: err = err or "overconfidence"
    c = db().execute("insert into attempts(ts,session,item,family,level,correct,chosen,err,seconds,hints,confidence,scratch) values(?,?,?,?,?,?,?,?,?,?,?,?)",
                     (time.time(), session, it["id"], it["family"], it["level"], good, chosen, err, min(seconds, 3600), hints, confidence, scratch))
    return c.lastrowid, good


class Note(BaseModel):
    err: str | None = None
    note: str | None = Field(None, max_length=4000)

@app.post("/api/attempt/{i}")
def annotate(i: ID, n: Note):
    db().execute("update attempts set err=coalesce(?,err), note=coalesce(?,note) where id=?", (n.err, n.note, i)); return dict(ok=True)


@app.get("/api/mistakes")
def mistakes():
    ms = E.mistakes(); errs = {}
    for r in E.attempts():
        if not r["correct"] and r["err"]: e = errs.setdefault(r["err"], dict(err=r["err"], count=0, areas=set())); e["count"] += 1; e["areas"].add(E.b.skills[E.b.items[r["item"]]["skills"][0]]["area"])
    for m in ms: i = E.b.items[m["item"]]; m["names"] = [E.b.skills[s]["name"] for s in m["skills"]]; m["q"] = {**public(i), **solved(i)}
    return dict(mistakes=ms, patterns=sorted([{**e, "areas": sorted(e["areas"])} for e in errs.values()], key=lambda e: -e["count"]))


@app.get("/api/progress")
def progress(): return E.readiness()


# ---- exams ------------------------------------------------------------------------------
def papers(): return load("papers.json", [])

def sweep():
    """Close exams whose time ran out. One without any answer was only looked at, so it is forgotten instead of scored 0."""
    for r in db().execute("select id,answers from exams where finished is null and started+seconds<?", (time.time(),)).fetchall(): discard(r["id"]) if r["answers"] == "{}" else grade(r["id"])

def discard(i):
    r = exam_row(i); day = lambda t: dt.date.fromtimestamp(t).isoformat()
    # Questions that were on screen are no longer unseen, so a later mock avoids them and a held-out final becomes a normal paper.
    if r["kind"] == "heldout": set_setting("seen_finals", sorted({*setting("seen_finals", []), r["ref"]}))
    if r["kind"] in ("mock", "boss"): set_setting("seen_items", sorted({*setting("seen_items", []), *r["items"]}))
    db().executescript(f"begin; delete from attempts where session={-i}; delete from exams where id={i}; commit;")
    if r["kind"] == "mock" and r["finished"] and not any(day(x["finished"]) == day(r["finished"]) for x in db().execute("select finished from exams where kind='mock' and finished is not null")):
        db().execute("delete from steps where day=? and step='mock'", (day(r["finished"]),))

@app.post("/api/exam/{i}/discard")
@alone
def exam_discard(i: ID):
    if db().execute("select 1 from exams where id=?", (i,)).fetchone(): discard(i)  # a second click finds nothing left to remove
    return dict(ok=True)

@app.get("/api/exams")
@alone
def exams():
    sweep()
    hist = [dict(r) for r in db().execute("select id,kind,ref,title,started,seconds,finished,score from exams order by id desc")]; taken = {h["ref"] for h in hist if h["finished"]}; seen = set(setting("seen_finals", []))
    n, new = {}, {}  # held-out finals are left out so that this table reveals nothing about them
    for p in papers():
        for q in [] if p["heldout"] else p["questions"]:
            k = q["skills"][0] if q["skills"] else None
            if k in E.b.skills: n[k] = n.get(k, 0) + 1; new[k] = new.get(k, 0) + (p["year"] >= 2022)
    topics = [dict(id=k, name=E.b.skills[k]["name"], n=v, recent=new[k]) for k, v in sorted(n.items(), key=lambda x: -x[1])]
    return dict(format=EXAM, history=hist, topics=topics, topic_total=sum(n.values()), papers=[dict(id=p["id"], title=p["title"], exam=p["exam"], year=p["year"], n=len(p["questions"]), minutes=p["minutes"], heldout=p["heldout"], seen=p["id"] in seen, taken=p["id"] in taken, source=p["source"]) for p in papers()])


class ExamStart(BaseModel):
    kind: str
    ref: str | None = None

@app.post("/api/exam")
@alone
def exam_start(x: ExamStart):
    sweep()
    live = db().execute("select id from exams where finished is null order by id desc").fetchone()
    if live: return dict(id=live["id"], resumed=True)
    if x.kind in ("mock", "boss"):
        ids = E.mock(random.Random(), boss=x.kind == "boss"); title = "Mock exam" if x.kind == "mock" else "Final boss"; secs = EXAM["minutes"] * 60; ref = None; kind = x.kind
        if len(ids) < 15: raise HTTPException(409, "Not enough unused exam questions are left for a full mock.")
    else:
        p = next((p for p in papers() if p["id"] == x.ref), None)
        if not p: raise HTTPException(404, "No such exam")
        ids = [q["id"] for q in p["questions"]]; title = p["title"]; secs = p["minutes"] * 60; ref = p["id"]; kind = "heldout" if p["heldout"] else "paper"
        if kind == "heldout" and (ref in setting("seen_finals", []) or db().execute("select 1 from exams where ref=? and finished is not null", (ref,)).fetchone()): kind = "paper"  # a second sitting is no longer held out
    c = db().execute("insert into exams(kind,ref,title,started,seconds,items) values(?,?,?,?,?,?)", (kind, ref, title, time.time(), secs, json.dumps(ids))); return dict(id=c.lastrowid, resumed=False)


def exam_row(i):
    r = db().execute("select * from exams where id=?", (i,)).fetchone()
    if not r: raise HTTPException(404, "This exam is not here any more. It was removed, or its time ran out before any question was answered.")
    r = dict(r)
    for k in ("items", "answers", "flags", "times"): r[k] = json.loads(r[k])
    return r

def question(r, q):
    """None when the question bank was rebuilt and no longer has it."""
    if r["ref"]: return next((x for p in papers() if p["id"] == r["ref"] for x in p["questions"] if x["id"] == q), None)
    return E.b.items.get(q)

@app.get("/api/exam/{i}")
@alone
def exam_get(i: ID):
    r = exam_row(i); left = r["started"] + r["seconds"] - time.time()
    if not r["finished"] and left <= 0: sweep(); r = exam_row(i)
    qs = []; r["items"] = [q for q in r["items"] if question(r, q)]
    if not r["items"]: raise HTTPException(410, "The questions of this exam are no longer in the app.")
    for q in r["items"]:
        x = question(r, q); d = dict(id=q, image=x["image"], options=x["letters"], n=x["n"]) if r["ref"] else {k: v for k, v in public(x).items() if k in ("id", "stem", "options", "viz")}
        if r["finished"]:
            d.update(dict(answer=x["answer"], accept=x["accept"], steps=x["steps"] if x["agrees"] else [], agrees=x["agrees"], note=x.get("note", ""), skills=[dict(id=s, name=E.b.skills[s]["name"]) for s in x.get("skills", []) if s in E.b.skills]) if r["ref"] else {**public(x), **solved(x)})
        qs.append(d)
    out = dict(id=i, kind=r["kind"], title=r["title"], left=max(0, left), seconds=r["seconds"], finished=r["finished"], score=r["score"], answers=r["answers"], flags=r["flags"], times=r["times"], questions=qs, pass_pct=EXAM["pass_pct"])
    if r["finished"]:
        by = {}
        for q in r["items"]:
            for s in question(r, q).get("skills", [])[:1]:
                if s in E.b.skills: x = by.setdefault(s, [0, 0]); x[1] += 1; x[0] += right(r, q)
        out["skills"] = [dict(id=s, name=E.b.skills[s]["name"], area=E.b.skills[s]["area"], correct=v[0], total=v[1]) for s, v in by.items()]
    return out

def right(r, q):
    x = question(r, q); a = r["answers"].get(q); return a is not None and (a in x["accept"] if r["ref"] else x["options"][a]["ok"])


class Save(BaseModel):
    answers: dict[str, int]
    flags: list[str] = []
    times: dict[str, float] = {}

@app.post("/api/exam/{i}/save")
@alone
def exam_save(i: ID, s: Save):
    r = exam_row(i)
    if r["finished"]: raise HTTPException(409, "This exam is finished")
    if time.time() > r["started"] + r["seconds"] + 15: grade(i); raise HTTPException(409, "Time is up")
    ok = {q for q in r["items"] if question(r, q)}; n = {q: len(question(r, q)["letters"] if r["ref"] else question(r, q)["options"]) for q in ok}
    if any(q not in ok or not 0 <= v < n[q] for q, v in s.answers.items()): raise HTTPException(422, "Bad answer")
    db().execute("update exams set answers=?,flags=?,times=? where id=?", (json.dumps(s.answers), json.dumps(s.flags), json.dumps(s.times), i)); return dict(left=r["started"] + r["seconds"] - time.time())

def grade(i):
    r = exam_row(i)
    if r["finished"]: return
    r["items"] = [q for q in r["items"] if question(r, q)]
    score = 100 * sum(right(r, q) for q in r["items"]) / max(1, len(r["items"]))
    if db().execute("update exams set finished=?,score=? where id=? and finished is null", (min(time.time(), r["started"] + r["seconds"]), score, i)).rowcount:
        for q in r["items"]:
            if q in E.b.items: record(E.b.items[q], r["answers"].get(q, -1), r["times"].get(q, 0), session=-i)
    if r["kind"] == "mock": db().execute("insert or ignore into steps values(?,?,?)", (dt.date.today().isoformat(), "mock", time.time()))

@app.post("/api/exam/{i}/submit")
@alone
def exam_submit(i: ID): grade(i); return exam_get(i)


@app.get("/api/paperimg/{name}")
def paperimg(name: str):
    if not re.fullmatch(r"[\w.-]+\.png", name) or not (f := ROOT / "data/papers" / name).exists(): raise HTTPException(404)
    return FileResponse(f)


# ---- textbook exercises (pictures cut from the student's own PDF, kept on this computer) ----
def briggs_rows():
    return [r for r in load("briggs.json", []) if (ROOT / "data/briggs" / r["image"]).exists()]

def briggs_state():
    h = {}
    for r in db().execute("select ex,ts,grade from briggs order by ts"): h.setdefault(r["ex"], []).append((r["ts"], r["grade"]))
    return {k: dict(grade=v[-1][1], tries=len(v), last=v[-1][0], due=v[-1][1] < 2 and time.time() - v[-1][0] > .6 * 86400) for k, v in h.items()}

@app.get("/api/briggs")
def briggs(lesson: int | None = None, skill: str | None = None):
    st = briggs_state(); rows = briggs_rows()
    if lesson is None and skill is None:
        by = {}
        for r in rows:
            n = E.b.skills[r["skill"]]["lesson"]; x = by.setdefault(n, dict(lesson=n, core=0, done=0, total=0, tried=0, redo=0)); s = st.get(r["id"])
            x["total"] += 1; x["core"] += r["core"]; x["done"] += bool(r["core"] and s and s["grade"] == 2); x["tried"] += bool(s); x["redo"] += bool(s and s["grade"] < 2)
        for x in by.values(): x["title"] = next((l["title"] for l in E.b.lessons if l["lesson"] == x["lesson"]), "")
        redo = [dict(id=r["id"], section=r["section"], n=r["n"], skill=r["skill"], name=E.b.skills[r["skill"]]["name"], lesson=E.b.skills[r["skill"]]["lesson"], **st[r["id"]]) for r in rows if r["id"] in st and st[r["id"]]["grade"] < 2]
        return dict(lessons=sorted(by.values(), key=lambda x: x["lesson"]), redo=sorted(redo, key=lambda r: r["last"]))
    out = [{**r, "name": E.b.skills[r["skill"]]["name"], **{k: v for k, v in st.get(r["id"], {}).items()}} for r in rows if r["skill"] == skill or lesson is not None and E.b.skills[r["skill"]]["lesson"] == lesson]
    return dict(title=E.b.skills[skill]["name"] if skill in E.b.skills else next((l["title"] for l in E.b.lessons if l["lesson"] == lesson), ""), exercises=out)

class BriggsGrade(BaseModel):
    ex: str
    grade: int = Field(ge=0, le=2)  # 0 wrong, 1 partly, 2 right
    seconds: float = Field(0, ge=0)

@app.post("/api/briggs")
@alone
def briggs_grade(g: BriggsGrade):
    r = next((r for r in load("briggs.json", []) if r["id"] == g.ex), None)
    if not r: raise HTTPException(404, "No such exercise")
    db().execute("insert into briggs(ts,ex,skill,grade,seconds) values(?,?,?,?,?)", (time.time(), g.ex, r["skill"], g.grade, min(g.seconds, 7200))); return briggs_state()[g.ex]

@app.get("/api/briggsimg/{name}")
def briggsimg(name: str):
    if not re.fullmatch(r"[\w.-]+\.png", name) or not (f := ROOT / "data/briggs" / name).exists(): raise HTTPException(404)
    return FileResponse(f)


# ---- video ---------------------------------------------------------------------------------
@app.get("/api/video/{v}")
def video(v: str):
    if not re.fullmatch(r"\d\d", v): raise HTTPException(404)
    for d in ("normalized-720p", "raw"):
        if (f := VIDEO / d / f"{v}.mp4").exists(): return FileResponse(f, media_type="video/mp4")
    raise HTTPException(404, "Lecture file not found. Set FORGE_VIDEO to the Chenflix folder.")

@app.get("/api/video/{v}/info")
def video_info(v: str):
    l = next((l for l in E.b.lessons if l["video"] == v), None)
    if not l: raise HTTPException(404)
    f = ROOT / f"data/transcripts/{v}.json"; r = db().execute("select pos from video where id=?", (v,)).fetchone(); vi = load("video_index.json", {})
    ch = sorted([dict(skill=s, name=E.b.skills[s]["name"], start=x["start"], end=x["end"], confidence=x["confidence"]) for s, xs in vi.items() for x in xs if x["video"] == v], key=lambda c: c["start"])
    return dict(lesson=l, available=any((VIDEO / d / f"{v}.mp4").exists() for d in ("normalized-720p", "raw")), position=r["pos"] if r else 0, chapters=ch, transcript=[dict(t=s["start"], text=s["text"]) for s in json.loads(f.read_text())] if f.exists() else [])

class Pos(BaseModel): pos: float

@app.post("/api/video/{v}/position")
def video_pos(v: str, p: Pos): db().execute("insert or replace into video values(?,?,?)", (v, p.pos, time.time())); return dict(ok=True)

@app.get("/api/search")
def search(q: str):
    q = q.strip().lower(); out = []
    if len(q) < 3: return []
    for l in E.b.lessons:
        f = ROOT / f"data/transcripts/{l['video']}.json"
        if f.exists():
            hits = [dict(video=l["video"], title=l["title"], t=s["start"], text=s["text"]) for s in json.loads(f.read_text()) if q in s["text"].lower()]; out += hits[:5]
    return out[:60]


DIST = ROOT / "frontend/dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        if path.startswith("api/"): raise HTTPException(404)
        f = (DIST / path).resolve(); return FileResponse(f if path and f.is_file() and DIST in f.parents else DIST / "index.html", headers={"Cache-Control": "no-cache"})  # an update shows on the next load
