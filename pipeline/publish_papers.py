"""Compare blind solutions with the official keys, then publish papers.
A paper is published when at least 80% of blind answers match its key, which confirms the key fits this version. Without that evidence it stays out."""
import json, pathlib
# Checked by hand: the key's letter does not fit the printed question. Both letters score, and the review explains why.
DISPUTED = {"s2023-final-19": "Purdue's key says E, but E gives flux 1, equal to the volume. C is undefined on the face y = 0. Both E and C are accepted here.",
            "f2001-final-10": "Purdue's key says A (4), but the area is the integral of 4u over the square, which is 2 (C). Both are accepted here."}
P = json.load(open("content/papers_all.json")); out, rep = [], {}
for p in P:
    f = pathlib.Path(f"content/solve/{p['id']}.json")
    if not f.exists(): rep[p["id"]] = dict(status="not checked yet"); continue
    g = json.load(open(f)); n = ok = 0; diff = []
    for q in p["questions"]:
        a = g.get(q["id"], {}); q["skills"] = a.get("skills", []); q["agrees"] = a.get("answer") in [ "ABCDEFGH"[i] for i in q["accept"]]; q["steps"] = a.get("steps", []) if q["agrees"] else []
        if a.get("answer"): n += 1; ok += q["agrees"]; diff += [] if q["agrees"] else [f"{q['id']}: solver {a['answer']}, key {'/'.join('ABCDEFGH'[i] for i in q['accept'])}"]
        q["note"] = DISPUTED.get(q["id"], "") or ("Purdue's key accepts every answer here, because the printed question has no correct choice." if len(q["accept"]) >= 5 else "")
        if q["id"] in DISPUTED: q["accept"] = sorted({*q["accept"], "ABCDEFGH".index(a["answer"])})
        q.pop("text")
    good = n >= .7 * len(p["questions"]) and ok / n >= .8
    rep[p["id"]] = dict(status="published" if good else "withheld", answered=n, agree=ok, total=len(p["questions"]), key_match=p["key_match"], differences=diff)
    if good: out.append(p)
json.dump(out, open("content/papers.json", "w"), indent=1); json.dump(rep, open("content/papers_report.json", "w"), indent=1)
S = [r["status"] for r in rep.values()]; print({s: S.count(s) for s in set(S)}, "questions", sum(len(p["questions"]) for p in out), "agree", sum(q["agrees"] for p in out for q in p["questions"]))
for k, r in rep.items():
    if r["status"] == "withheld" or r.get("differences"): print(k, r["status"], f"{r['agree']}/{r['answered']}", r["differences"][:6])
