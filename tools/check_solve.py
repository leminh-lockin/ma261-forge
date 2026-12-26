"""Shape check for an independent solve. It deliberately does not reveal whether answers match the key."""
import json, sys
p = sys.argv[1]; want = {q["id"]: q for q in json.load(open(f"content/solve_in/{p}.json"))["questions"]}; got = json.load(open(f"content/solve/{p}.json")); ids = {l.split(":")[0] for l in open("content/skill_ids.txt")}; bad = []
if set(got) != set(want): bad.append(f"question ids differ: {sorted(set(got) ^ set(want))}")
for k, v in got.items():
    if v.get("answer") not in (*"ABCDEFGH", None): bad.append(f"{k}: answer must be a letter or null")
    if not v.get("skills") or set(v["skills"]) - ids: bad.append(f"{k}: bad skills {v.get('skills')}")
    s = v.get("steps") or []
    if v.get("answer") and not 1 <= len(s) <= 7: bad.append(f"{k}: needs 1 to 7 steps")
    if any(x.count("$") % 2 for x in s): bad.append(f"{k}: unbalanced $")
print("\n".join(bad) or "ok"); sys.exit(bool(bad))
