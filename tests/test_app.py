import importlib, json, time
import pytest
from fastapi.testclient import TestClient

@pytest.fixture
def c(tmp_path, monkeypatch):
    from backend import store
    monkeypatch.setattr(store, "DATA", tmp_path)
    from backend import app as a
    with TestClient(a.app) as t: t.mod = a; yield t

def solve(c, item, right=True):
    o = c.mod.E.b.items[item]["options"]; return next(n for n, x in enumerate(o) if x["ok"] == right)

def play(c, body, n=100, right=lambda k: True, hints=0):
    s = c.post("/api/session", json=body).json()["id"]; seen = []
    for k in range(n):
        q = c.get(f"/api/session/{s}/next").json()
        if q["done"]: break
        assert "answer" not in q["item"] and "solution" not in q["item"]
        assert c.get(f"/api/session/{s}/next").json()["item"]["id"] == q["item"]["id"]  # stable on reload
        r = c.post(f"/api/session/{s}/answer", json=dict(item=q["item"]["id"], chosen=solve(c, q["item"]["id"], right(k)), seconds=30, hints=hints, confidence=2)).json()
        assert r["correct"] == right(k); seen.append(q["item"]["id"])
    return s, seen

def test_no_exam_items_in_practice(c):
    for m in ("diagnostic", "mixed", "transfer"):
        _, seen = play(c, dict(mode=m, target=10)); assert not any(c.mod.E.b.items[i]["exam"] for i in seen)

def test_double_answer_rejected(c):
    s, seen = play(c, dict(mode="mixed", target=2), n=1)
    assert c.post(f"/api/session/{s}/answer", json=dict(item=seen[0], chosen=0, seconds=1)).status_code == 409

def test_mastery_needs_independence_and_days(c, monkeypatch):
    E = c.mod.E; sk = next(s for s, f in E.b.by_skill.items() if sum(m for _, m in f) >= 3)
    play(c, dict(mode="skill", skill=sk, target=6), hints=2); a = E.state()[sk]; assert a["status"] != "mastered" and a["families"] == 0
    play(c, dict(mode="skill", skill=sk, target=8)); b = E.state()[sk]; assert b["mastery"] > a["mastery"] and b["status"] != "mastered"  # one day is not enough
    t = time.time(); monkeypatch.setattr(time, "time", lambda: t + 2 * 86400)
    play(c, dict(mode="skill", skill=sk, target=8)); d = E.state()[sk]; assert d["days"] == 2 and d["delayed"] >= 1

def test_wrong_answer_returns_as_new_variant(c):
    _, seen = play(c, dict(mode="mixed", target=1), right=lambda k: False); m = c.get("/api/mistakes").json()["mistakes"]; assert len(m) == 1 and not m[0]["resolved"]
    _, again = play(c, dict(mode="review", target=1)); f = c.mod.E.b.items; assert f[again[0]]["family"] == f[seen[0]]["family"] and again[0] != seen[0]

def test_plan_and_readiness_are_honest(c):
    t = c.get("/api/today").json(); assert t["tier"] == "Incomplete" and t["plan"]["steps"][0]["id"] == "diagnostic"
    play(c, dict(mode="diagnostic")); p = c.get("/api/progress").json(); assert p["tier"] != "Near-perfect practice performance" and not all(x["ok"] for x in p["checks"])

def test_settings_validation(c):
    assert c.post("/api/settings", json=dict(exam="soon")).status_code == 422 and c.post("/api/settings", json=dict(hours=40)).status_code == 422
    assert c.post("/api/settings", json=dict(exam="2027-01-19T18:30", hours=4)).json()["hours"] == 4

def test_exam_timer_score_and_secrecy(c, monkeypatch):
    if len(c.mod.E.mock(__import__("random").Random(1))) < 15: pytest.skip("bank too small for a mock")
    i = c.post("/api/exam", json=dict(kind="mock")).json()["id"]; e = c.get(f"/api/exam/{i}").json(); assert not any(k in q for q in e["questions"] for k in ("solution", "answer", "steps", "accept", "notes")) and all(set(o) <= {"t"} for q in e["questions"] for o in q["options"] if isinstance(o, dict))
    ids = [q["id"] for q in e["questions"]]; ans = {q: solve(c, q) for q in ids[:-1]}; assert c.post(f"/api/exam/{i}/save", json=dict(answers=ans)).status_code == 200
    t = time.time(); monkeypatch.setattr(time, "time", lambda: t + 7300); assert c.post(f"/api/exam/{i}/save", json=dict(answers={})).status_code == 409
    e = c.get(f"/api/exam/{i}").json(); assert e["finished"] and abs(e["score"] - 100 * (len(ids) - 1) / len(ids)) < 1e-6

def test_progress_survives_restart_and_backup(c, tmp_path):
    play(c, dict(mode="mixed", target=2)); from backend import store
    n = store.db().execute("select count(*) from attempts").fetchone()[0]; store._l.path = None
    with TestClient(c.mod.app): assert store.db().execute("select count(*) from attempts").fetchone()[0] == n == 2
    assert list((tmp_path / "backups").glob("*.db"))

def test_video_range(c):
    r = c.get("/api/video/01", headers={"Range": "bytes=0-99"})
    if r.status_code == 404: pytest.skip("lectures not on this machine")
    assert r.status_code == 206 and len(r.content) == 100
    assert c.get("/api/video/..%2f..").status_code == 404 and c.get("/api/paperimg/..%2fx.png").status_code == 404

def test_plan_length_and_book_pages(c):
    c.mod.set_setting("diagnostic_done", True); n = {}
    for d in (7, 21):
        assert c.post("/api/settings", json=dict(days=d, hours=10)).status_code == 200
        c.mod.set_setting("lessons_today", {}); n[d] = sum(s["kind"] == "lesson" for s in c.mod.E.plan()["steps"])
    assert n[7] > n[21] >= 1
    assert c.post("/api/settings", json=dict(days=500)).status_code == 422
    b = c.get("/api/lesson/1").json()["skills"][0]["book"]; assert b["pdf"] - b["page"] == 26

def test_topic_counts_leave_out_heldout_finals(c):
    d = c.get("/api/exams").json(); P = c.mod.papers()
    assert d["topic_total"] <= sum(len(p["questions"]) for p in P if not p["heldout"])

def test_every_formula_renders():
    import pathlib, subprocess
    r = subprocess.run(["node", "tools/render_check.mjs"], cwd=pathlib.Path(__file__).resolve().parent.parent, capture_output=True, text=True, timeout=120); assert r.returncode == 0, r.stdout[-1500:]

def test_paper_pictures_are_not_cut():
    import pathlib, subprocess, sys
    R = pathlib.Path(__file__).resolve().parent.parent
    if not (R / "content/papers_all.json").exists() or not (R / "data/papers").exists(): pytest.skip("no papers")
    r = subprocess.run([sys.executable, "tools/check_crops.py"], cwd=R, capture_output=True, text=True, timeout=120); assert r.returncode == 0, r.stdout

def test_briggs_exercises(c):
    rows = c.mod.briggs_rows()
    if not rows: pytest.skip("no textbook pictures")
    import pathlib; R = pathlib.Path(__file__).resolve().parent.parent / "data/briggs"
    assert all((R / r["solution"]).exists() and r["skill"] in c.mod.E.b.skills for r in rows) and sum(r["core"] for r in rows) > 500
    ex = next(r for r in rows if r["core"]); before = c.mod.E.state()[ex["skill"]]
    assert c.post("/api/briggs", json=dict(ex=ex["id"], grade=0)).status_code == 200
    assert [r["id"] for r in c.get("/api/briggs").json()["redo"]] == [ex["id"]] and c.mod.E.state()[ex["skill"]]["mastery"] < before["mastery"]
    for _ in range(60): c.post("/api/briggs", json=dict(ex=ex["id"], grade=2))
    s = c.mod.E.state()[ex["skill"]]; assert s["status"] == "untested" and not c.get("/api/briggs").json()["redo"]  # self-grading alone never proves a skill
    assert c.post("/api/briggs", json=dict(ex="briggs-1", grade=2)).status_code == 404 and c.get("/api/briggsimg/..%2Findex.json").status_code == 404

def test_looking_around_changes_nothing(c, monkeypatch):
    E = c.mod.E; snap = lambda: ({k: (v["mastery"], v["status"]) for k, v in E.state().items()}, c.get("/api/progress").json()["checks"], c.get("/api/exams").json()["history"], c.get("/api/mistakes").json()["mistakes"]); before = snap(); P = [p for p in c.mod.papers()]
    def opened(b): i = c.post("/api/exam", json=b).json()["id"]; return i, [q["id"] for q in c.get(f"/api/exam/{i}").json()["questions"]]
    for b in [dict(kind="mock"), dict(kind="paper", ref=next(p["id"] for p in P if not p["heldout"]))]:
        for submit in (False, True):  # skipped while running, or removed after submitting
            i, ids = opened(b); c.post(f"/api/exam/{i}/save", json=dict(answers={ids[0]: 0}))
            if submit: c.post(f"/api/exam/{i}/submit"); assert snap() != before
            assert c.post(f"/api/exam/{i}/discard").status_code == 200 and snap() == before and c.get(f"/api/exam/{i}").status_code == 404
    first = set(opened(dict(kind="mock"))[1]); i = c.get("/api/exams").json()["history"][0]["id"]; c.post(f"/api/exam/{i}/discard"); i, ids = opened(dict(kind="mock")); assert not first & set(ids); c.post(f"/api/exam/{i}/discard")
    ref = next(p["id"] for p in P if p["heldout"]); i, _ = opened(dict(kind="paper", ref=ref)); assert c.get(f"/api/exam/{i}").json()["kind"] == "heldout"; c.post(f"/api/exam/{i}/discard"); i, _ = opened(dict(kind="paper", ref=ref)); assert c.get(f"/api/exam/{i}").json()["kind"] == "paper"
    t = time.time()
    with monkeypatch.context() as m: m.setattr(time, "time", lambda: t + 90000); assert not c.get("/api/exams").json()["history"]  # left open without an answer: forgotten, not 0%
    s = c.post("/api/session", json=dict(mode="diagnostic")).json()["id"]
    for _ in range(3): q = c.get(f"/api/session/{s}/next").json()["item"]["id"]; c.post(f"/api/session/{s}/answer", json=dict(item=q, chosen=-1, seconds=5))
    assert snap() != before and c.post(f"/api/session/{s}/discard").status_code == 200 and snap() == before and c.get(f"/api/session/{s}/next").status_code == 404

def test_wrong_answer_on_a_purdue_question(c):
    s = c.post("/api/session", json=dict(mode="purdue", target=3)).json()["id"]; q = c.get(f"/api/session/{s}/next").json()
    if q["done"]: pytest.skip("no past papers")
    it = c.mod.E.b.items[q["item"]["id"]]; bad = next(n for n, o in enumerate(it["options"]) if not o["ok"])
    r = c.post(f"/api/session/{s}/answer", json=dict(item=it["id"], chosen=bad, seconds=30)); assert r.status_code == 200 and not r.json()["correct"]
    assert c.get("/api/mistakes").status_code == 200 and c.get("/api/progress").status_code == 200

def test_every_skill_can_be_mastered(c, monkeypatch):
    """No skill may ask for something its questions cannot give, or the top readiness level is out of reach."""
    E = c.mod.E; t = time.time()
    for d in range(5):
        monkeypatch.setattr(time, "time", lambda: t + d * 86400)
        for s in E.b.skills:
            fams = [f for f, main in E.b.by_skill[s] if main]
            for f in (fams * 5)[d * 3:d * 3 + 3] + sorted(fams, key=lambda f: -E.b.fams[f][0]["level"])[:1]:
                i = E.fresh(f, {r["item"]: r["ts"] for r in E.attempts()} if len(fams) < 8 else {}, __import__("random").Random(d)); c.mod.record(i, solve(c, i["id"]), 60)
    assert not [s for s, x in E.state().items() if E.b.by_skill[s] and x["status"] != "mastered"]

def test_simultaneous_clicks_count_once(c):
    from concurrent.futures import ThreadPoolExecutor as T
    n = lambda q: c.mod.db().execute(q).fetchone()[0]
    s = c.post("/api/session", json=dict(mode="mixed", target=5)).json()["id"]; q = c.get(f"/api/session/{s}/next").json()["item"]["id"]
    with T(8) as p: r = list(p.map(lambda _: c.post(f"/api/session/{s}/answer", json=dict(item=q, chosen=0, seconds=1)).status_code, range(8)))
    assert sorted(r) == [200] + [409] * 7 and n("select count(*) from attempts") == 1
    with T(8) as p: ids = {x.json()["id"] for x in p.map(lambda _: c.post("/api/exam", json=dict(kind="mock")), range(8))}
    assert len(ids) == 1; i = ids.pop()
    with T(8) as p: assert {x.status_code for x in p.map(lambda _: c.post(f"/api/exam/{i}/submit"), range(8))} == {200}
    assert n("select count(*) from attempts") == 21

def test_damaged_progress_is_rescued(tmp_path, monkeypatch):
    from backend import app as a, store
    monkeypatch.setattr(store, "DATA", tmp_path)
    with TestClient(a.app) as t: t.post("/api/settings", json=dict(hours=9)); (tmp_path / "backups").glob; [p.unlink() for p in (tmp_path / "backups").glob("*")]; store.backup()
    store._l.path = None
    (tmp_path / "backups/learner-20990101.db").write_bytes(b"broken copy"); (tmp_path / f"backups/learner-{time.strftime('%Y%m%d')}.tmp").write_bytes(b"half a copy")
    for x in ("-wal", "-shm"): (tmp_path / f"learner.db{x}").unlink(missing_ok=True)
    (tmp_path / "learner.db").write_bytes(b"not a database" * 500)
    with TestClient(a.app) as t: assert t.get("/api/today").json()["plan"]["hours"] == 9 and list(tmp_path.glob("damaged-*.db"))

def test_exam_survives_a_rebuilt_bank(c):
    i = c.post("/api/exam", json=dict(kind="mock")).json()["id"]; ids = json.loads(c.mod.db().execute("select items from exams").fetchone()[0])
    c.mod.db().execute("update exams set items=?", (json.dumps(ids[:-2] + ["gone-1", "gone-2"]),)); e = c.get(f"/api/exam/{i}").json(); assert len(e["questions"]) == 18
    assert c.post(f"/api/exam/{i}/save", json=dict(answers={q["id"]: solve(c, q["id"]) for q in e["questions"]})).status_code == 200 and c.post(f"/api/exam/{i}/submit").json()["score"] == 100
    assert c.get("/api/progress").status_code == 200 and c.get("/api/exam/99999999999999999999").status_code == 422

def test_daily_plan_does_not_grow(c):
    E = c.mod.E; c.mod.set_setting("diagnostic_done", True)
    for s in list(E.b.skills)[:12]:
        for f in [f for f, m in E.b.by_skill[s] if m][:3]: i = E.fresh(f, {}, __import__("random").Random(1)); c.mod.record(i, solve(c, i["id"], False), 60)
    rep = lambda: [s for s in E.plan()["steps"] if s["id"].startswith("repair-")]; assert len(rep()) == 2
    for s in rep(): c.mod.db().execute("insert into steps values(?,?,0)", (E.plan()["day"], s["id"]))
    assert len(rep()) == 2 and all(s["done"] for s in rep())
    i = c.post("/api/exam", json=dict(kind="mock")).json()["id"]; assert [c.post(f"/api/exam/{i}/discard").status_code for _ in range(2)] == [200, 200]
