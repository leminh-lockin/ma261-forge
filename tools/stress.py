"""Hunt for bugs without a browser, on throwaway data. python tools/stress.py items|papers|sim|fuzz|all"""
import collections, datetime as dt, json, os, random, sys, tempfile, time, traceback
os.environ["FORGE_DATA"] = tempfile.mkdtemp(prefix="forge-stress-"); sys.path.insert(0, ".")
from fastapi.testclient import TestClient
from backend import app as A, store
real = time.time; shift = [0.0]; time.time = lambda: real() + shift[0]
class Date(dt.date):
    @classmethod
    def today(cls): return cls.fromtimestamp(time.time())
dt.date = Date
bad = collections.Counter(); ex = {}
def flag(k, d=""): bad[k] += 1; ex.setdefault(k, str(d)[:400])

def items(c):
    """Every question: solution payload, and each option graded right or wrong as it should be."""
    db = store.db(); db.execute("begin")
    for i in A.E.b.items.values():
        try:
            s = A.solved(i); p = A.public(i); json.dumps([s, p]); n = len(i["options"])
            if sum(bool(o["ok"]) for o in i["options"]) != 1: flag("not exactly one right option", i["id"])
            if len({o["t"].strip() for o in i["options"]}) != n: flag("repeated option", i["id"])
            if not s["solution"] or not s["idea"]: flag("no solution text", i["id"])
            if any(not t for t in s["solution"]) or not (p["stem"] or p["image"]): flag("empty text", i["id"])
            for k in range(-1, n):
                _, good = A.record(i, k, 1.0)
                if good != (k == s["answer"]): flag("graded wrongly", i["id"])
        except Exception as e: flag("item " + repr(e)[:80], i["id"])
    db.execute("rollback"); return len(A.E.b.items)

def papers(c):
    """Every past exam: all right, all wrong, empty; then the result page and the pages that use the answers."""
    n = 0
    for p in A.papers():
        for how in ("right", "wrong", "empty"):
            i = c.post("/api/exam", json=dict(kind="paper", ref=p["id"])).json()["id"]; ans = {}
            for q in p["questions"]:
                no = [k for k in range(len(q["letters"])) if k not in q["accept"]]
                if how == "right": ans[q["id"]] = q["accept"][0]
                elif how == "wrong" and no: ans[q["id"]] = no[0]
                if c.get("/api/paperimg/" + q["image"]).status_code != 200: flag("missing picture", q["id"])
            r = c.post(f"/api/exam/{i}/save", json=dict(answers=ans)); r2 = c.post(f"/api/exam/{i}/submit")
            if r.status_code != 200 or r2.status_code != 200: flag("exam failed", (p["id"], how, r.text, r2.text)); continue
            e = r2.json(); free = sum(len(q["accept"]) == len(q["letters"]) for q in p["questions"])
            if how == "right" and e["score"] != 100: flag("perfect paper below 100", p["id"])
            if how == "wrong" and e["score"] > 0 and not free: flag("wrong paper above 0", p["id"])
            for u in ("mistakes", "progress", "today", "exams"):
                if c.get("/api/" + u).status_code != 200: flag("page fails after exam", (p["id"], u))
            c.post(f"/api/exam/{i}/discard"); n += 1
    if store.db().execute("select count(*) from attempts").fetchone()[0]: flag("answers left after removal")
    return n

def student(c, rng, skill, days, start):
    """Lives through the plan day by day. Every step must be doable and must turn done."""
    log = []
    def run(body):
        r = c.post("/api/session", json=body); s = r.json()["id"]; k = 0
        while True:
            r = c.get(f"/api/session/{s}/next")
            if r.status_code != 200: flag("next fails", r.text); return k
            q = r.json()
            if q["done"]: return k
            it = A.E.b.items[q["item"]["id"]]; k += 1; shift[0] += rng.uniform(20, 200)
            if it["exam"]: flag("exam question in practice", it["id"])
            good = rng.random() < skill(it["level"]); ch = next(n for n, o in enumerate(it["options"]) if bool(o["ok"]) == good)
            if c.post(f"/api/session/{s}/answer", json=dict(item=it["id"], chosen=ch, seconds=60, hints=0, confidence=rng.randint(0, 3))).status_code != 200: flag("answer fails", it["id"])
            if k > 80: flag("endless session", body); return k
    for d in range(days):
        shift[0] = start - real() + d * 86400 + rng.uniform(0, 3600)
        for _ in range(16):
            r = c.get("/api/today")
            if r.status_code != 200: flag("today fails", r.text); break
            p = r.json()["plan"]; s = next((s for s in p["steps"] if not s["done"]), None)
            if not s: break
            if s["kind"] == "mock":
                r = c.post("/api/exam", json=dict(kind="mock"))
                if r.status_code != 200: flag("mock refused", r.text); break
                e = c.get(f"/api/exam/{r.json()['id']}").json(); a = {}
                if len(e["questions"]) != 20: flag("mock size", len(e["questions"]))
                for q in e["questions"]: it = A.E.b.items[q["id"]]; g = rng.random() < skill(it["level"]); a[q["id"]] = next(n for n, o in enumerate(it["options"]) if bool(o["ok"]) == g)
                c.post(f"/api/exam/{e['id']}/save", json=dict(answers=a)); shift[0] += 3000; c.post(f"/api/exam/{e['id']}/submit"); n = 20
            elif s["kind"] == "lesson":
                L = c.get(f"/api/lesson/{s['lesson']}").json(); n = run(dict(mode="lesson", lesson=s["lesson"], target=max(6, 3 * len(L["skills"])), step=s["id"]))
            else: n = run(dict(mode=s["kind"], skill=s.get("skill"), target=s.get("target") or 24, step=s["id"]))
            again = next((x for x in c.get("/api/today").json()["plan"]["steps"] if x["id"] == s["id"]), None)
            if again and not again["done"]: flag(f"step stays open: {s['kind']}", dict(day=d, step=s, answered=n)); break
            if not n: flag(f"step gave no question: {s['kind']}", dict(day=d, step=s))
        else: flag("day never ends", d)
        for u in ("mistakes", "progress", "course", "exams", "briggs"):
            if (r := c.get("/api/" + u)).status_code != 200: flag(f"{u} fails", r.text)
    r = c.get("/api/progress").json(); return dict(tier=r["tier"], counts=r["counts"], checks=[(k["name"], k["ok"], k["value"]) for k in r["checks"]], plan=c.get("/api/today").json()["plan"]["phase"])

def sim(c, which):
    name, seed = which; rng = random.Random(seed); sk = dict(perfect=lambda l: 1, good=lambda l: .93 - .04 * l, weak=lambda l: .6 - .06 * l, none=lambda l: 0)[name]
    if seed % 2: c.post("/api/settings", json=dict(exam="2027-01-16T10:00", hours=8, days=14))
    return student(c, rng, sk, 21, dt.datetime(2026, 12, 26, 9).timestamp())

def fuzz(c):
    """Nonsense requests must be refused politely, never crash."""
    rng = random.Random(3); vals = [None, -1, 0, 1, 10**12, "", "x", "é" * 50, "../../etc/passwd", "' or 1=1 --", [], {}, True, 1.5]; n = 0
    s = c.post("/api/session", json=dict(mode="mixed")).json()["id"]; e = c.post("/api/exam", json=dict(kind="mock")).json()["id"]
    P = [("/api/session", ["mode", "skill", "lesson", "target", "step"]), (f"/api/session/{s}/answer", ["item", "chosen", "seconds", "hints", "confidence", "scratch"]), ("/api/exam", ["kind", "ref"]), (f"/api/exam/{e}/save", ["answers", "flags", "times"]), ("/api/settings", ["exam", "hours", "days"]),
         ("/api/briggs", ["ex", "grade", "seconds"]), ("/api/attempt/1", ["err", "note"]), ("/api/video/01/position", ["pos"])]
    good = dict(mode=["mixed", "lesson", "skill", "review", "purdue"], kind=["mock", "paper"], exam=["2027-01-16T10:00", "2027-01-16T10:00Z", "1900-01-01", "9999-12-31"], days=[7, 14], hours=[5], lesson=[1, 37, 99])
    for _ in range(1500):
        u, ks = rng.choice(P); b = {k: rng.choice(vals + 3 * good.get(k, [])) for k in ks if rng.random() < .8}; r = c.post(u, json=b); n += 1
        if r.status_code >= 500: flag("500 " + u.replace(str(s), "N"), (b, r.text))
        for g in ("today", "progress"):
            if _ % 25 == 0 and c.get("/api/" + g).status_code >= 500: flag("500 after settings", (b, g)); store.db().execute("delete from settings")
    for sess in [r[0] for r in store.db().execute("select id from sessions order by random() limit 60")]:
        if (r := c.get(f"/api/session/{sess}/next")).status_code >= 500: flag("500 next", r.text)
    for u in ["lesson/0", "lesson/99", "lesson/-1", "session/999/next", "exam/999", "video/99/info", "video/99", "video/ab", "hint/x/0", "search?q=%25", "search?q=" + "a" * 500, "briggs?lesson=99", "briggs?skill=zzz", "nothing", "exam/99999999999999999999", "session/99999999999999999999/next"]:
        if (r := c.get("/api/" + u)).status_code >= 500: flag("500 GET", u)
    return n

def main(part):
    with TestClient(A.app, raise_server_exceptions=False) as c:
        t = real(); out = sim(c, part.split(":")[1:2] and (part.split(":")[1], int(part.split(":")[2]))) if part.startswith("sim") else dict(items=items, papers=papers, fuzz=fuzz)[part](c)
        print(f"\n== {part}: {out}  [{real() - t:.0f}s]"); [print("   BUG", n, "x", k, "|", ex[k]) for k, n in bad.most_common()]; return bool(bad)
if __name__ == "__main__": sys.exit(main(sys.argv[1]))
