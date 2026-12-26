"""Transparent mastery model, item choice, daily plan and readiness.

Mastery of a skill is a Beta estimate. Each attempt adds weight to success or failure:
  weight = level x independence (hints) x novelty (new item or repeat) x role (main or secondary skill) x fading (30-day half-life)
It describes demonstrated practice performance. It is not a probability of passing the real exam.
"""
import datetime as dt, math, random, time
from collections import defaultdict
from .store import Bank, db, setting

DAY = 86400
LEVEL_W = {0: .5, 1: .7, 2: 1, 3: 1.3, 4: 1.5, 5: 1.6}
EXAM = dict(questions=20, minutes=120, pass_pct=85)
SESSIONS = ["2027-01-16T10:00", "2027-01-16T13:30", "2027-01-19T18:30"]


def day(ts): return dt.date.fromtimestamp(ts).isoformat()


class Engine:
    def __init__(self, bank=None):
        self.b = bank or Bank()  # a basic skill without exam-level questions must still be masterable
        self.has_hard = {s for s, fs in self.b.by_skill.items() for f, main in fs if main and self.b.fams[f][0]["level"] >= 3 and any(not i["exam"] for i in self.b.fams[f])}

    # ---- evidence -------------------------------------------------------------
    def attempts(self):
        return [r for r in map(dict, db().execute("select * from attempts order by ts, id")) if r["item"] in self.b.items]

    def state(self, now=None, rows=None):
        now = now or time.time(); rows = self.attempts() if rows is None else rows
        S = {s: dict(a=.8, b=1.2, n=0, fams=set(), days=set(), high=0, last=None, stab=1.0, wrong=0, recent=[], delayed=0) for s in self.b.skills}
        seen = set()
        for r in rows:
            it = self.b.items[r["item"]]; new = r["item"] not in seen; seen.add(r["item"])
            solo = {0: 1, 1: .6}.get(r["hints"], .3); good = bool(r["correct"])
            for k, s in enumerate(it["skills"]):
                x = S[s]; w = LEVEL_W[it["level"]] * (1 if k == 0 else .4) * (1 if new else .15) * .5 ** ((now - r["ts"]) / (30 * DAY))
                if good: x["a"] += w * solo; x["b"] += w * (1 - solo) * .5
                else: x["b"] += w
                x["n"] += w
                if k: continue
                gap = (r["ts"] - x["last"]) / DAY if x["last"] else 0
                if good and r["hints"] == 0 and new:
                    x["fams"].add(it["family"]); x["days"].add(day(r["ts"])); x["high"] += it["level"] >= 3
                    if gap >= .6: x["stab"] = min(60, max(x["stab"], gap) * 2.1); x["delayed"] += 1
                elif not good: x["stab"] = max(.7, x["stab"] * .35)
                x["wrong"] += not good; x["last"] = r["ts"]; x["recent"] = (x["recent"] + [int(good)])[-6:]
        # Textbook exercises are graded by the student, so they move the estimate a little and never count as proof of mastery.
        for r in db().execute("select ts,skill,grade from briggs"):
            if r["skill"] in S: w = .35 * .5 ** ((now - r["ts"]) / (30 * DAY)); S[r["skill"]]["a"] += w * r["grade"] / 2; S[r["skill"]]["b"] += w * (1 - r["grade"] / 2)
        out = {}
        for s, x in S.items():
            m = x["a"] / (x["a"] + x["b"]); sd = math.sqrt(m * (1 - m) / (x["a"] + x["b"] + 1)); have = len([1 for f, main in self.b.by_skill[s] if main])
            keep = .9 ** ((now - x["last"]) / DAY / x["stab"]) if x["last"] else None
            # Independent success on different question families, on two days, including a hard one.
            mastered = m - sd >= .72 and len(x["fams"]) >= min(3, max(1, have)) and len(x["days"]) >= 2 and (x["high"] >= 1 or s not in self.has_hard or not self.b.skills[s]["official"])
            status = "untested" if not x["n"] else "mastered" if mastered and keep >= .75 else "fading" if mastered else "weak" if m < .5 and x["n"] >= 1.2 else "learning"
            out[s] = dict(id=s, mastery=round(m, 3), low=round(max(0, m - sd), 3), evidence=round(x["n"], 2), status=status, retention=keep and round(keep, 3), due=bool(x["last"] and keep < .9 and x["n"] >= 1),
                          last=x["last"], families=len(x["fams"]), days=len(x["days"]), high=x["high"], wrong=x["wrong"], recent=x["recent"], delayed=x["delayed"])
        return out

    # ---- mistakes ---------------------------------------------------------------
    def mistakes(self, rows=None):
        """One entry per question family. Resolved after two later independent successes on fresh variants, on different days."""
        rows = self.attempts() if rows is None else rows; M = {}
        for r in rows:
            f = r["family"]
            if not r["correct"]:
                e = M.setdefault(f, dict(family=f, count=0, errors=[], fixes=[])); e.update(item=r["item"], last=r["ts"], attempt=r["id"], fixes=[], chosen=r["chosen"], note=r["note"]); e["count"] += 1
                if r["err"]: e["errors"].append(r["err"])
            elif f in M and r["hints"] == 0 and (r["item"] != M[f]["item"] or len(self.b.fams[f]) == 1): M[f]["fixes"].append(r["ts"])
        for e in M.values():
            it = self.b.items[e["item"]]; days = {day(t) for t in e["fixes"]}; e.update(title=it["title"], skills=it["skills"], resolved=len(days) >= 2, fixed_days=len(days))
            e["due"] = not e["resolved"] and (not e["fixes"] or time.time() - e["fixes"][-1] > .6 * DAY)
            del e["fixes"]
        return sorted(M.values(), key=lambda e: (e["resolved"], -e["count"], -e["last"]))

    # ---- choosing questions ---------------------------------------------------------
    def fresh(self, fam, seen, rng, exam=False):
        pool = [i for i in self.b.fams[fam] if bool(i["exam"]) == exam]
        new = [i for i in pool if i["id"] not in seen]
        if new: return rng.choice(new)
        return min(pool, key=lambda i: seen[i["id"]]) if pool else None

    def pick(self, mode, skill=None, done=(), now=None):
        """Next question for a session. `done` holds this session's attempts, oldest first."""
        now = now or time.time(); rows = self.attempts(); st = self.state(now, rows); rng = random.Random(f"{len(rows)}{mode}{skill}")
        seen = {r["item"]: r["ts"] for r in rows}; used = [self.b.items[r["item"]] for r in done if r["item"] in self.b.items]; used_f = {i["family"] for i in used}
        if mode == "review":
            for e in self.mistakes(rows):
                if e["due"] and e["family"] not in used_f and (i := self.fresh(e["family"], seen, rng)):
                    return i, "You missed this type before. This is a new version." if i["id"] not in seen else "You missed this question before."
        fam_last = {}
        for r in rows: fam_last[r["family"]] = (r["ts"], r["correct"])
        best = []
        for f, items in self.b.fams.items():
            it = items[0]; main = it["skills"][0]
            if f in used_f and not (skill and len(used_f) >= len(self.b.by_skill.get(skill, []))): continue
            if skill and skill not in it["skills"]: continue
            real = it["kind"] == "purdue"
            if mode == "purdue" and not real or real and mode in ("diagnostic", "transfer"): continue
            x = st[main]; lv = it["level"]; why = ""
            if mode == "diagnostic":
                tested = {s for i in used for s in i["skills"]}; area = self.b.skills[main]["area"]; cnt = sum(self.b.skills[i["skills"][0]]["area"] == area for i in used)
                if main in tested or not 1 <= lv <= 3: continue
                prev = [r["correct"] for r, i in zip(done, used) if self.b.skills[i["skills"][0]]["area"] == area]; want = 2 if not prev else 3 if prev[-1] else 1
                score = 6 - 3 * cnt - abs(lv - want) + .1 * self.b.unlocks[main]; why = "Checks a new part of the course."
            elif mode == "transfer":
                if lv < 4: continue
                ready = x["evidence"] > 0; score = lv + 2 * ready + (1 - x["mastery"]) - (3 if f in fam_last else 0); why = "An unfamiliar form of ideas you have met."
            else:
                want = 1 if x["evidence"] < .8 else 2 if x["mastery"] < .55 else 3 if x["mastery"] < .72 else 4
                if done and used and skill and not done[-1]["correct"]: want = max(1, used[-1]["level"] - 1)
                score = 3 - abs(lv - want) * 1.2
                if not skill:
                    if x["status"] == "untested" and mode != "purdue": continue
                    weakpre = [p for p in self.b.skills[main]["prereqs"] if st[p]["status"] == "weak"]
                    score += 3 * (1 - x["mastery"]) + 2 * x["due"] + 1.5 * (x["status"] == "weak") + .05 * self.b.unlocks[main] - 1.5 * len(weakpre)
                    recent = [i["skills"][0] for i in used[-4:]]; score -= 2.5 * recent.count(main)  # interleave
                    why = "Due for review." if x["due"] else "One of your weaker skills." if x["mastery"] < .6 else "Keeps this skill active."
                else: why = f"Level {lv} question on {self.b.skills[skill]['name'].lower()}."
                if skill and it["skills"][0] != skill: score -= 2.2  # a new variant of this skill beats a question that only touches it
                if mode == "purdue": score += rng.random() - 4 * (f in fam_last); why = "A real Purdue exam question."
                elif real: score -= .4 if x["evidence"] >= 1.5 else 3
                if f in fam_last: score -= 1.5 * .5 ** ((now - fam_last[f][0]) / (3 * DAY)) * (1 if fam_last[f][1] else .3)
            best.append((score + rng.random() * .5, f, why))
        if not best and mode in ("mixed", "review") and not skill:  # nothing learned yet
            f = [f for f, i in self.b.fams.items() if f not in used_f and i[0]["level"] in (1, 2)]
            if f: return self.fresh(rng.choice(f), seen, rng), "A starting point."
        if not best: return None, ""
        for _, f, why in sorted(best, reverse=True):
            if i := self.fresh(f, seen, rng): return i, why
        return None, ""

    def mock(self, rng, n=20, boss=False):
        """Exam-only variants spread over the course in proportion to its official lessons."""
        quota = {"Space geometry": 2, "Curves and motion": 2, "Partial derivatives": 3, "Optimization": 2, "Multiple integrals": 4, "Vector fields and line integrals": 3, "Surfaces and big theorems": 4}
        seen = {i for r in db().execute("select items from exams where kind in ('mock','boss')") for i in __import__("json").loads(r[0])} | set(setting("seen_items", [])); out = []; skills = set()
        lv = (4, 5) if boss else (3, 4, 2, 5)
        for area, q in quota.items():
            fams = [f for f, i in self.b.fams.items() if self.b.skills[i[0]["skills"][0]]["area"] == area and any(k["exam"] for k in i)]; rng.shuffle(fams)
            fams.sort(key=lambda f: (self.b.fams[f][0]["skills"][0] in skills, 0 if self.b.fams[f][0]["level"] in lv[:2] else 1)); take = 0
            for f in fams:
                pool = [i for i in self.b.fams[f] if i["exam"] and i["id"] not in seen]; main = self.b.fams[f][0]["skills"][0]
                if take < q and pool and main not in skills: out.append(rng.choice(pool)["id"]); skills.add(main); take += 1
        rng.shuffle(out); return out[:n]

    # ---- plan and readiness -------------------------------------------------------------
    def exam_day(self): return dt.datetime.fromisoformat(setting("exam", SESSIONS[0]))

    def plan(self, now=None):
        now = now or time.time(); today = dt.date.fromtimestamp(now); left = max(0, (self.exam_day().date() - today).days); hours = setting("hours", 5)
        rows = self.attempts(); st = self.state(now, rows); done = {r["step"] for r in db().execute("select step from steps where day=?", (today.isoformat(),))}
        diag = setting("diagnostic_done", False); lessons = [l for l in self.b.lessons if l["lesson"]]; steps = []
        def need(l): return [s for s in self.b.skills.values() if s["lesson"] == l and st[s["id"]]["status"] in ("untested", "weak", "learning")]
        covered = {l["lesson"] for l in lessons if all(st[s["id"]]["families"] >= 1 or st[s["id"]]["status"] == "mastered" for s in self.b.skills.values() if s["lesson"] == l["lesson"])}
        todo = [l for l in lessons if l["lesson"] not in covered]
        started = setting("lessons_today", {}); 
        if not diag:
            steps.append(dict(id="diagnostic", kind="diagnostic", title="Find your starting point", detail="24 questions across the course. The plan is built from your answers.", minutes=50))
        else:
            due = [m for m in self.mistakes(rows) if m["due"]]; fading = [s for s in st.values() if s["due"]]
            if due or fading or "review" in done: steps.append(dict(id="review", kind="review", title="Review", detail=f"{len(due)} past mistakes and {len(fading)} skills due", minutes=25, target=12))
            coverage_days = max(1, round(left * .6)); per_plan = setting("plan_days", 0)
            if per_plan: coverage_days = max(1, min(max(1, left), round(per_plan * .7) - (today - dt.date.fromisoformat(setting("plan_start", today.isoformat()))).days))
            per = min(6, max(1, math.ceil(len(todo) / coverage_days))) if todo else 0; per = min(per, max(1, int(hours * 60 * .65 // 40)))
            fixed = started.get("ids") if started.get("day") == today.isoformat() else None
            pick = [l for l in lessons if l["lesson"] in fixed] if fixed else todo[:per]
            for l in pick: steps.append(dict(id=f"lesson-{l['lesson']}", kind="lesson", lesson=l["lesson"], title=l["title"], detail=f"Lesson {l['lesson']}", minutes=40, done=l["lesson"] in covered))
            # Two repairs a day at most. Finished ones stay on the list, so the plan never grows while you work through it.
            fixed_now = [s for s in self.b.skills.values() if f"repair-{s['id']}" in done]
            weak = [s for s in self.b.skills.values() if st[s["id"]]["status"] == "weak" and s not in fixed_now][:max(0, 2 - len(fixed_now))]
            for s in fixed_now + weak: steps.append(dict(id=f"repair-{s['id']}", kind="skill", skill=s["id"], title=f"Repair: {s['name']}", detail="Recent answers show a gap here", minutes=20, target=6))
            steps.append(dict(id="mixed", kind="mixed", title="Mixed practice", detail="Skills you have met, in random order", minutes=30, target=12))
            if len(covered) >= 12: steps.append(dict(id="transfer", kind="transfer", title="Unfamiliar problems", detail="Known ideas in a new form", minutes=25, target=6))
            if len(covered) >= 30 and (left % 2 == 0 or left <= 4) and left > 1: steps.append(dict(id="mock", kind="mock", title="Timed mock exam", detail="20 questions, 120 minutes", minutes=150))
        for s in steps: s["done"] = s.get("done") or s["id"] in done
        phase = "Foundations" if not diag or len(covered) < 14 else "Full coverage" if todo else "Exam transfer" if left > 4 else "Final readiness"
        return dict(day=today.isoformat(), days_left=left, exam=self.exam_day().isoformat(), hours=hours, plan_days=setting("plan_days", 0), phase=phase, steps=steps, covered=len(covered), lessons=len(lessons), diagnostic=diag,
                    minutes=sum(s["minutes"] for s in steps if not s["done"]), behind=bool(todo) and left > 0 and math.ceil(len(todo) / max(1, left)) > max(1, int(hours * 60 * .65 // 40)))

    def readiness(self, now=None):
        rows = self.attempts(); st = self.state(now, rows); off = [s for s in self.b.skills.values() if s["official"]]; n = len(off)
        ex = [dict(r) for r in db().execute("select kind,score,finished,items,started,seconds from exams where finished is not null and score is not null order by finished")]
        full = [e for e in ex if len(__import__("json").loads(e["items"])) >= 18]; last = [e["score"] for e in full[-3:]]; held = [e["score"] for e in full if e["kind"] == "heldout"]
        hard = [r["correct"] for r in rows if self.b.items[r["item"]]["level"] >= 4 and r["hints"] == 0][-30:]; open_m = [m for m in self.mistakes(rows) if not m["resolved"]]
        c = dict(tested=sum(st[s["id"]]["status"] != "untested" for s in off), mastered=sum(st[s["id"]]["status"] == "mastered" for s in off), delayed=sum(st[s["id"]]["delayed"] > 0 for s in off), total=n)
        avg = sum(last) / len(last) if last else None; trans = sum(hard) / len(hard) if len(hard) >= 10 else None
        checks = [dict(name="Every official skill tested", ok=c["tested"] == n, value=f"{c['tested']} of {n}"), dict(name="Every official skill mastered", ok=c["mastered"] == n, value=f"{c['mastered']} of {n}"),
                  dict(name="Remembered after a delay", ok=c["delayed"] >= .9 * n, value=f"{c['delayed']} of {n}"),
                  dict(name="Unfamiliar problems without hints", ok=bool(trans and trans >= .9), value=f"{round(100 * trans)}% of the last {len(hard)}" if trans is not None else f"{len(hard)} of 10 needed"),
                  dict(name="Last three full timed exams at 95% or more", ok=len(last) == 3 and min(last) >= 95, value=", ".join(f"{x:.0f}%" for x in last) or "none yet"),
                  dict(name="Held-out Purdue final at 95% or more", ok=bool(held) and held[-1] >= 95, value=f"{held[-1]:.0f}%" if held else "not taken"),
                  dict(name="No open repeated mistakes", ok=bool(rows) and not [m for m in open_m if m["count"] > 1], value=f"{len([m for m in open_m if m['count'] > 1])} open")]
        t = c["tested"] / n; m = c["mastered"] / n
        tier = ("Near-perfect practice performance" if all(k["ok"] for k in checks) else "Strong" if m >= .85 and len(last) >= 2 and min(last) >= 90 else "Exam-capable" if m >= .6 and last and avg >= 85 else
                "Foundational" if t >= .7 and m >= .25 else "Learning" if t >= .15 else "Incomplete")
        areas = []
        for a in self.b.areas:
            ss = [st[s["id"]] for s in self.b.skills.values() if s["area"] == a]; areas.append(dict(area=a, mastery=round(sum(x["mastery"] if x["evidence"] else 0 for x in ss) / len(ss), 3), tested=sum(x["evidence"] > 0 for x in ss), mastered=sum(x["status"] == "mastered" for x in ss), total=len(ss)))
        conf = [(r["confidence"], r["correct"]) for r in rows if r["confidence"]]; cal = {k: [round(100 * sum(c for x, c in conf if x == k) / max(1, sum(x == k for x, _ in conf))), sum(x == k for x, _ in conf)] for k in (1, 2, 3)}
        return dict(tier=tier, checks=checks, areas=areas, counts=c, exams=[dict(kind=e["kind"], score=e["score"], at=e["finished"]) for e in ex], calibration=cal, spread=round(max(last) - min(last)) if len(last) > 1 else None)
