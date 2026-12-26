"""Blind check of the generated bank. `make`: write one question per family without its answer. `compare`: match solver answers with the bank."""
import json, pathlib, random, sqlite3, sys
D = pathlib.Path("content/blind"); D.mkdir(exist_ok=True); L = "ABCDE"
c = sqlite3.connect("content/bank.db"); rows = {f: (i, s, json.loads(o)) for i, f, s, o in c.execute("select id,family,stem,options from items where exam=0 order by seed desc")}
if sys.argv[1] == "make":
    size = 25; done = {q["family"] for f in D.glob("in_*.json") for q in json.loads(f.read_text())}; todo = [f for f in sorted(rows) if f not in done]; random.Random(1).shuffle(todo); k = len(list(D.glob("in_*.json")))
    for a in range(0, len(todo), size):
        k += 1; (D / f"in_{k:02}.json").write_text(json.dumps([dict(id=rows[f][0], family=f, question=rows[f][1], choices={L[n]: o["t"] for n, o in enumerate(rows[f][2])}) for f in todo[a:a + size]], indent=1)); print(f"in_{k:02}")
elif sys.argv[1] == "check":
    q = json.loads((D / f"in_{sys.argv[2]}.json").read_text()); a = json.loads((D / f"out_{sys.argv[2]}.json").read_text()); miss = [x["id"] for x in q if x["id"] not in a or a[x["id"]].get("answer") not in (*L, None) or not a[x["id"]].get("why")]
    print("missing or malformed:", miss[:10]) if miss else print("ok"); sys.exit(bool(miss))
else:
    n = ok = 0; bad = []
    for f in sorted(D.glob("out_*.json")):
        qs = {q["id"]: q for q in json.loads((D / f.name.replace("out", "in")).read_text())}
        for i, a in json.loads(f.read_text()).items():
            if i not in qs: continue
            r = c.execute("select options, stem from items where id=?", (i,)).fetchone()
            if not r or r[1] != qs[i]["question"] or {o["t"] for o in json.loads(r[0])} != set(qs[i]["choices"].values()): continue  # the question changed since the check
            t = next(o["t"] for o in json.loads(r[0]) if o["ok"]); n += 1; good = qs[i]["choices"].get(a.get("answer")) == t; ok += good
            if not good or a.get("issue"): bad.append(dict(id=i, bank=t, solver=qs[i]["choices"].get(a.get("answer")), agrees=good, why=a.get("why"), issue=a.get("issue"), question=r[1]))
    (D / "disagreements.json").write_text(json.dumps(bad, indent=1)); json.dump(dict(checked=n, agree=ok), open(D / "result.json", "w")); print(f"{ok} of {n} agree; {len(bad)} to look at")
