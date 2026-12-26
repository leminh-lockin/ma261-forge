"""Attach a skill to each Briggs exercise and mark the recommended ones: close to the exam format, one idea each, no proofs, no graphing software.
Writes content/briggs.json (numbers and labels only, no book text)."""
import json
# section -> (skill, exercises that train it, recommended ones). Later rows win where ranges overlap.
T = {
"12.1": [("parametric-2d", "1-112", "9 12 17 21 29 32 37 41 47 53")],
"13.1": [("vector-ops", "1-83", "20 24 28 32 35 38 42 50 53")],
"13.2": [("vector-ops", "39-57 67-78", "40 46 51 54 68 70 74"), ("spheres-space", "1-38 58-66", "9 16 23 26 27 29 34 37 60 62")],
"13.3": [("dot-product", "1-30 47-61 66-88", "13 19 23 27 29 49 52 54"), ("projection", "31-46 62-65", "31 35 38 40 42 45 62")],
"13.4": [("cross-product", "1-75", "13 19 23 26 30 34 37 41 43 46 58 63")],
"13.5": [("lines-space", "1-30 38 85-86", "13 17 20 23 26 28 38"), ("planes", "43-60 61-72 88-90", "44 47 50 52 55 57 62 69"), ("line-plane-relations", "31-42 73-84 91-92 65-68", "31 33 35 39 65 68 73 75 77 79 82")],
"13.6": [("cylinders-traces", "1-14", "7 9 11 14"), ("quadrics", "15-67", "15 17 19 21 23 26 28 30 35 41 47 54 57 60")],
"14.1": [("vector-functions", "1-66", "9 12 16 20 31 33 35 38 41 43 47 49 57")],
"14.2": [("vector-derivatives", "1-95", "10 14 18 24 29 33 37 44 53 60 65 68 72 75 81")],
"14.3": [("motion", "1-46 51-61 65 74-83", "9 13 18 29 36 39 42 51 59"), ("projectiles", "41-50 62-64 66-73", "43 45 47 49 62 63 66")],
"14.4": [("arc-length", "1-32 43-50 53-54", "9 11 14 17 20 23 26"), ("arc-parameter", "33-42 51-52", "33 35 37 39 41")],
"14.5": [("curvature", "1-85", "11 13 16 19 21 24 27 30 35 38 51 53 70")],
"15.1": [("domains-levels", "1-49 57-73 78-84", "15 18 20 22 25 27 30 34 36 39 42"), ("level-surfaces", "50-56 74-77", "50 52 55 74 76")],
"15.2": [("limits-2d", "1-34 55-88", "14 17 20 23 25 29 31 33 56 63 67 80"), ("continuity-2d", "35-54 77-78", "36 40 43 46 50 53")],
"15.3": [("partials", "1-37 54-76 81-93", "12 16 20 24 28 33 36 55 59 63 69"), ("higher-partials", "38-53 73-76 80 86-93", "38 41 45 48 52 74 90"), ("differentiability", "77-79 94-97", "77 94 96")],
"15.4": [("chain-rule", "1-34 41-55 65-77", "9 11 14 17 19 21 24 27 32 50 55"), ("implicit-diff", "35-40 56-64", "35 37 39 40 57 59")],
"15.5": [("gradient", "1-10 13-20 31-36 43-74 81-91", "13 16 19 31 33 36 47 51 59 62 69 71"), ("directional", "11-12 21-30 37-46", "11 21 24 26 29 37 40 43")],
"15.6": [("tangent-planes", "1-32 54-60 70", "9 11 13 15 18 21 24 27 30 54 56"), ("linear-approx", "33-53 61-69", "33 35 38 40 43 45 47 50")],
"15.7": [("critical-points", "1-8 13-22", "13 15 17 20 21 22"), ("second-derivative-test", "9-12 23-42 78", "9 11 24 27 29 33 35 37 39 41"), ("absolute-extrema", "47-56 58-66", "47 49 51 53 55 58 60"), ("applied-optimization", "43-46 57 67 70-77 79-81", "43 45 62 64 70 71 79")],
"15.8": [("lagrange", "1-65", "5 7 9 12 15 18 21 24 27 30 33 42 48 50 62")],
"16.1": [("double-rect", "1-45 51-63", "7 10 13 16 19 25 28 31 34 36 38 40 43 52"), ("average-value", "46-50 58-59", "46 47 48 49 58")],
"16.2": [("double-general", "1-56 85-102", "11 14 17 20 23 28 35 38 43 46 50 54 85 88"), ("order-reversal", "57-70 92", "57 59 61 63 65 67 69"), ("volume-between", "71-84", "71 73 75 77 79 80")],
"16.3": [("polar-integrals", "1-75", "8 11 14 15 21 23 25 28 31 34 37 47 49 53 63 65")],
"16.4": [("triple-integrals", "1-29 38-46 51-73", "7 9 12 15 17 20 23 26 38 40 44 51"), ("triple-order", "30-37 47-50 55-56", "30 31 36 37 47 48 49 50")],
"16.5": [("cylindrical", "1-34", "11 13 15 17 19 21 23 25 29 31 34"), ("spherical", "35-81", "35 37 41 43 45 47 48 50 52 54 58 66 69")],
"16.6": [("mass-center", "1-65", "9 12 15 17 19 21 24 27 30 33 36 43 46")],
"17.1": [("vector-fields", "1-67", "8 10 13 16 21 24 26 35 37 40 43 47 49")],
"17.2": [("scalar-line", "1-3 17-40", "17 19 21 24 26 29 31 35 37 39"), ("work-integrals", "4-14 41-56 62-68", "41 43 45 47 49 51 53 55"), ("circulation-flux", "15-16 57-61 69-82", "57 58 59 60 73")],
"17.3": [("conservative-test", "1-16", "9 11 12 13 14 15 16"), ("potentials", "17-30 71-75", "17 19 21 23 26 29"), ("ftli", "31-70", "31 33 35 37 39 41 43 45 47 49 53 55 59 61")],
"17.4": [("greens-circulation", "1-13 15-26 31-40 49-54 64-66", "9 11 17 19 21 23 31 33 35 37 39"), ("greens-flux", "14 27-30 41-48 67-72 55-63", "27 29 41 43 45 47")],
"17.5": [("divergence", "1-22 42 46-47", "9 11 13 15 17 19 21"), ("curl", "23-34 40-41 43-45 48-55", "23 25 27 29 31 33 41 52 53"), ("curl-div-identities", "35-39 56-73", "39 41 59 67")],
"17.6": [("surface-param", "1-18", "9 11 13 14 15 17"), ("surface-area", "19-24 29-34 58-59 74-75", "19 21 23 29 31 33"), ("surface-scalar", "25-28 35-42 50-51", "25 27 35 37 39 41"), ("surface-flux", "43-49 52-57 60-73", "43 44 45 46 47 48 56 57")],
"17.7": [("stokes", "1-24 30-43 48-51", "5 7 9 11 13 15 17 19 21 23 34"), ("stokes-surface-choice", "25-29 44-47", "41 45 46 47")],
"17.8": [("divergence-theorem", "1-24 31-55", "9 11 13 17 18 20 21 23 24 33 35"), ("theorem-selection", "32 39-45", "32 43 45"), ("divergence-open", "25-30", "25 27 28 29 30")],
}
MIXED = {"briggs-16.2-4", "briggs-16.2-5", "briggs-16.2-7", "briggs-16.2-8"}  # one line belongs to the neighbour
def nums(s): return [n for p in s.split() for a, _, b in [p.partition("-")] for n in range(int(a), int(b or a) + 1)]
known = {s["id"] for s in json.load(open("content/skills.json"))["skills"]}; rows = json.load(open("data/briggs/index.json")); by = {(r["section"], r["n"]): r for r in rows}; out = []; skipped = []
for r in rows:
    if not r["image"] or not r["solution"]: skipped.append(r["id"]); continue
    # When the next number was not found, this picture may also contain that exercise.
    joined = (r["section"], r["n"] + 1) not in by and any((r["section"], m) in by for m in range(r["n"] + 2, r["n"] + 12))
    if joined or r["id"] in MIXED: skipped.append(r["id"]); continue
    sk = [s for s, a, c in T[r["section"]] if r["n"] in nums(c)] or [s for s, a, c in T[r["section"]] if r["n"] in nums(a)][-1:] or [T[r["section"]][0][0]]
    out.append(dict(id=r["id"], section=r["section"], n=r["n"], page=r["page"], image=r["image"], solution=r["solution"], skill=sk[0], core=any(r["n"] in nums(c) for _, _, c in T[r["section"]])))
bad = [s for v in T.values() for s, _, _ in v if s not in known]; have = {(r["section"], r["n"]) for r in out}; lost = [f"{k}-{n}" for k, v in T.items() for _, _, c in v for n in nums(c) if (k, n) not in have]
json.dump(out, open("content/briggs.json", "w"), indent=0); print(len(out), "exercises,", sum(r["core"] for r in out), "recommended; unknown skills", bad, "recommended but unavailable", lost, "left out", len(skipped))
print("official skills without a recommended exercise:", sorted(s["id"] for s in json.load(open("content/skills.json"))["skills"] if s["official"] and s["id"] not in {r["skill"] for r in out if r["core"]}))
