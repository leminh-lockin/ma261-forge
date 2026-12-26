import json, sys
bad = []; S = {s["id"]: s for s in json.load(open("content/skills.json"))["skills"]}
for v in sys.argv[1:]:
    T = json.load(open(f"data/transcripts/{v}.json")); end = T[-1]["end"]; n = int(v)
    try: g = json.load(open(f"content/segments/{v}.json"))
    except Exception as e: bad.append(f"{v}: {e}"); continue
    need = {s for s, x in S.items() if x["lesson"] == n and s != "differentiability"}; have = {x.get("skill") for x in g}
    if n <= 37 and need - have: bad.append(f"{v}: missing skills {need - have}")
    for x in g:
        if x.get("skill") not in S: bad.append(f"{v}: unknown skill {x.get('skill')}"); continue
        if not (0 <= x["start"] < x["end"] <= end + 5) or not 45 <= x["end"] - x["start"] <= 1200: bad.append(f"{v}: segment must last 45 s to 20 min inside the video: {x}")
        if x.get("type") not in ("explain", "example") or len(x.get("what", "")) < 10: bad.append(f"{v}: needs type explain|example and a description: {x}")
        elif not any(abs(t["start"] - x["start"]) < 2 for t in T): bad.append(f"{v}: start {x['start']} is not a transcript line start")
print("\n".join(bad[:30]) or "ok"); sys.exit(bool(bad))
