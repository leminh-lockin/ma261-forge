"""Turn archived papers into exams: a picture of each original question plus the answer from Purdue's key.
A paper is used only if every question is found and the key belongs to the same test version."""
import json, os, pathlib, re, sys
import pymupdf
HELD = {"f2025-final", "s2025-final", "f2024-final"}
OUT = pathlib.Path("data/papers"); OUT.mkdir(parents=True, exist_ok=True)
rows = json.load(open("content/exams.json"))
if os.path.exists("data/raw/official/261StudyGuide.pdf"):  # Purdue's own practice problems for this credit exam; answers are on its last page
    g = dict(file="../raw/official/261StudyGuide.pdf", url="https://www.math.purdue.edu/academic/undergrad/credit/index.html", text_layer=True); rows.append(dict(id="guide", term="Credit exam study guide", year=2011, exam="Guide", paper=g, key=g))
papers, skipped = [], {}


# Two papers state a formula once for two questions, found by its first words.
SHARED = {("s2017-final", 8): "For problems 8 and 9", ("s2017-final", 9): "For problems 8 and 9", ("s2017-2", 5): "For problems 5 and 6", ("s2017-2", 6): "For problems 5 and 6"}


def stack(d, words, pix):
    if not words: pix.save(OUT / "t.png"); return
    from PIL import Image
    pg, r = next((g, x) for g in d for x in g.search_for(words)); h = pg.get_pixmap(clip=pymupdf.Rect(36, r.y0 - 8, pg.rect.width - 6, r.y1 + 8), dpi=170)
    a, b = (Image.frombytes("RGB", (x.width, x.height), x.samples) for x in (h, pix)); o = Image.new("RGB", (max(a.width, b.width), a.height + b.height), "white"); o.paste(a, (0, 0)); o.paste(b, (0, a.height)); o.save(OUT / "t.png")


def versions(t): return {int(v) for v in re.findall(r"(?i)(?:number|version|form|exam\s*\d?\s*\n)\W{0,40}?(\d{2,4})\b", t)}


def key(text, vs, n):
    """Returns ({question: accepted letters}, how the version was matched)."""
    tab = {int(m[1]): m[2].split() for m in re.finditer(r"(?m)^\s*(\d{2,4})((?:\s+[A-H]{1,8}){%d})\s*$" % n, re.sub(r"\n(?=\s*[A-H]{1,8}\s*(?:\n|$))", " ", text))}
    hit = vs & set(tab)
    if hit: return {i + 1: x for i, x in enumerate(tab[hit.pop()])}, "version"
    if tab and len(tab) > 1: return {}, "version not in key"
    pairs = re.findall(r"(?m)(?:^|\s)(\d{1,2})[\s.):]*\s+([A-H])(?=\s|$)", text); k = {}
    for a, b in pairs:
        if 1 <= int(a) <= n:
            if int(a) in k and k[int(a)] != b: return {}, "conflicting key"
            k[int(a)] = b
    kv = versions(text) | {int(x) for x in re.findall(r"(?m)^\s*(\d{4})\s*$", text)}; kv -= set(range(1990, 2030))
    return k, "version" if vs & kv else "unstated" if not kv or not vs else "version mismatch"


for r in rows:
    p = r["paper"]; i = r["id"]
    if not p or not r["key"]: skipped[i] = "no paper or no official key"; continue
    if not p["text_layer"]: skipped[i] = "scanned paper"; continue
    d = pymupdf.open(f"data/exams/{p['file']}"); marks = []
    for n, pg in enumerate(d):
        if n == 0 and len(d) > 5: continue
        for b in sorted(pg.get_text("dict")["blocks"], key=lambda b: b["bbox"][1]):
            for l in b.get("lines", []):
                s = "".join(x["text"] for x in l["spans"]).strip(); m = re.match(r"(\d{1,2})\s*\.(?!\d)", s)
                if m and l["bbox"][0] < 110: marks.append((int(m[1]), n, l["bbox"][1]))
    # Exam rules are numbered too. Try every "1." and keep the longest run in which each question has answer choices.
    def region(a, b):
        return "".join(d[x].get_text(clip=pymupdf.Rect(0, a[1] if x == a[0] else 0, 700, b[1] if b and x == b[0] else 2000)) for x in range(a[0], (b[0] if b else a[0]) + 1))
    starts = []
    for at, m0 in enumerate(marks):
        if m0[0] != 1: continue
        run = []
        for num, n, y in marks[at:]:
            if num == len(run) + 1: run.append((n, y))
        while run and not all(re.search(r"(?m)(^|\s)\(?%s[.)]" % c, region(run[-1], None)) for c in "ABC"): run.pop()
        good = run and sum(all(re.search(r"(?m)(^|\s)\(?%s[.)]" % c, region(a, b)) for c in "AB") for a, b in zip(run, run[1:] + [None])) >= .8 * len(run)
        if good and len(run) >= len(starts): starts = run
    n = len(starts); exp = 20 if r["exam"] == "Final" else None
    if n < 8 or (exp and n not in (20, 22, 25)): skipped[i] = f"found {n} questions"; continue
    vs = versions("\n".join(d[x].get_text() for x in range(starts[0][0] + 1))) - set(range(1990, 2030))
    kt = "\n".join(q.get_text() for q in pymupdf.open(f"data/exams/{r['key']['file']}")); k, how = key(kt, vs, n) if i != "guide" else ({int(a): b for a, b in re.findall(r"(\d+)–([A-E])", kt[kt.rindex("ANSWERS"):])}, "same document")
    if set(k) != set(range(1, n + 1)) or how in ("version mismatch", "version not in key", "conflicting key"): skipped[i] = f"{n} questions, key has {len(k)} ({how})"; continue
    ink = {}
    def rows(pn):
        """Which rows of the page (3 per point) contain ink, page margins excluded."""
        if pn not in ink:
            x = d[pn].get_pixmap(dpi=216, colorspace=pymupdf.csGRAY, clip=pymupdf.Rect(36, 0, d[pn].rect.width - 6, d[pn].rect.height)); w, v = x.stride, x.samples
            ink[pn] = [min(v[k * w:k * w + x.width]) < 150 for k in range(x.height)]
        return ink[pn]
    def upper(pn, y):
        """Top of a question. Walk up from its first line to the first blank gap, so tall integrals and limits stay complete."""
        r = rows(pn); k = int(3 * (y + 4)); need = 5 if i == "guide" else 8; blank = 0
        while k > 0 and blank < need: blank = 0 if r[k] else blank + 1; k -= 1
        line = min(y, (k + blank) / 3)
        q = starts.index((pn, y)); text = region(starts[q], starts[q + 1] if q + 1 < n else None)
        if re.search(r"(?i)(figure|picture|shown|sketch)[^.?]{0,20}above", text.replace("\ufb01", "fi")):
            above = [l["bbox"][3] for b in d[pn].get_text("dict")["blocks"] for l in b.get("lines", []) if l["bbox"][3] < y and re.match(r"\s*\(?[A-H][.)]", "".join(z["text"] for z in l["spans"]))]
            line = max(above, default=40) + 10
        return line - 4
    qs = []
    for q, (pn, y) in enumerate(starts, 1):
        pg = d[pn]; end = upper(*starts[q]) if q < n and starts[q][0] == pn else pg.rect.height - 54
        clip = pymupdf.Rect(36, upper(pn, y), pg.rect.width - 6, end); text = pg.get_text(clip=clip)
        rr = rows(pn); low = int(3 * end) - 1  # trim empty space under the question
        while low > 3 * y and not rr[min(low, len(rr) - 1)]: low -= 1
        clip.y1 = min(end, low / 3 + 6); name = f"{i}-{q:02}.png"
        if not (OUT / name).exists(): stack(d, SHARED.get((i, q)), pg.get_pixmap(clip=clip, dpi=170)); os.replace(OUT / "t.png", OUT / name)
        top = max([5] + ["ABCDEFGH".index(c) + 1 for c in re.findall(r"(?m)^\s*\(?([A-H])[.)]", text)] + ["ABCDEFGH".index(max(k[q])) + 1 if len(k[q]) == 1 else 5])
        qs.append(dict(id=f"{i}-{q}", n=q, image=name, page=pn + 1, letters=list("ABCDEFGH"[:top]), answer="ABCDEFGH".index(k[q][0]), accept=["ABCDEFGH".index(c) for c in k[q]], text=text.strip(), skills=[]))
    papers.append(dict(id=i, title=f"{r['term']} {r['year']} {'Final' if r['exam'] == 'Final' else 'Exam ' + r['exam']}", exam=r["exam"], year=r["year"], minutes=120 if r["exam"] == "Final" else 60, heldout=i in HELD, source=p["url"], key_source=r["key"]["url"], key_match=how, questions=qs))
for p in [p for p in papers if p["id"] == "guide"]:  # 52 problems, split into two sittings
    papers.remove(p)
    for h, (a, b) in enumerate(((0, 26), (26, 52)), 1): papers.append({**p, "id": f"guide-{h}", "title": f"Credit exam study guide, problems {a + 1} to {b}", "minutes": 120, "questions": p["questions"][a:b]})
tags = json.load(open("content/paper_tags.json")) if os.path.exists("content/paper_tags.json") else {}
for p in papers:
    for q in p["questions"]: q["skills"] = tags.get(q["id"], {}).get("skills", [])
if any(p["id"] == "guide-2" for p in papers):  # problem 35 says "do problem 34 in spherical coordinates"
    from PIL import Image
    a, b = Image.open(OUT / "guide-34.png").convert("RGB"), Image.open(OUT / "guide-35.png").convert("RGB")
    if b.height < 1.3 * a.height: o = Image.new("RGB", (max(a.width, b.width), a.height + b.height), "white"); o.paste(a, (0, 0)); o.paste(b, (0, a.height)); o.save(OUT / "guide-35.png")
papers.sort(key=lambda p: (-p["year"], p["title"])); json.dump(papers, open("content/papers_all.json", "w"), indent=1); json.dump(skipped, open("content/papers_skipped.json", "w"), indent=1)
print(len(papers), "papers", sum(len(p["questions"]) for p in papers), "questions; key without version:", [p["id"] for p in papers if p["key_match"] not in ("version", "same document")]); print(skipped)
