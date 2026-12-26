"""Merge segments into content/video_index.json: explanations first, the skill's own lesson before review lectures, full explanations before short remarks, then in lecture order."""
import json, pathlib
S = {s["id"]: s for s in json.load(open("content/skills.json"))["skills"]}; L = {l["video"]: l for l in json.load(open("content/lessons.json"))}; out = {}
for f in sorted(pathlib.Path("content/segments").glob("*.json")):
    T = json.load(open(f"data/transcripts/{f.stem}.json"))
    for x in json.load(open(f)):
        lp = [t["logprob"] for t in T if x["start"] <= t["start"] < x["end"]]; c = sum(lp) / max(1, len(lp))
        out.setdefault(x["skill"], []).append(dict(video=f.stem, start=x["start"], end=x["end"], merged_start=L[f.stem]["merged_start"] + x["start"], title=x["what"], type=x["type"], lecture=L[f.stem]["title"], confidence="high" if c > -.25 else "medium" if c > -.5 else "low"))
for s, v in out.items(): v.sort(key=lambda x: (x["type"] != "explain", int(x["video"]) != S[s]["lesson"], x["end"] - x["start"] < 90, x["start"]))
json.dump(out, open("content/video_index.json", "w"), indent=1); print(len(out), "skills,", sum(map(len, out.values())), "segments; without video:", sorted(set(S) - set(out)))
