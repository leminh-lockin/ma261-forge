"""Cut the exercises and their solutions out of the student's own Briggs PDFs. Everything stays in data/briggs on this computer.
python pipeline/briggs.py [section ...]"""
import concurrent.futures as cf, glob, json, os, pathlib, re, sys
import pymupdf
from PIL import Image
OUT = pathlib.Path("data/briggs"); D = 200; K = D / 72
BOOK = json.load(open("content/book.json")); SECS = list(BOOK)
B = glob.glob(os.path.expanduser("~/Downloads/Book-2026*/Book"))[0]
TEXT = glob.glob(B + "/*Briggs*.pdf")[0]; SOL = {"12": "11 - 15.pdf", "13": "11 - 15.pdf", "14": "11 - 15.pdf", "15": "11 - 15.pdf", "16": "16.pdf", "17": "16.pdf"}


class Page:
    """A rendered page with helpers that work on ink."""
    def __init__(self, pg):
        p = pg.get_pixmap(dpi=D); self.im = Image.frombytes("RGB", (p.width, p.height), p.samples); self.g = self.im.convert("L").point(lambda v: 255 if v < 170 else 0); self.w, self.h = pg.rect.width, pg.rect.height

    def ink(self, x0, x1, y): return self.g.crop((int(x0 * K), int(y), int(x1 * K), int(y) + 1)).getbbox() is not None

    def top(self, x0, x1, y, gap=2.2):
        """Walk up from a line of text to the first blank gap, so tall formulas stay complete."""
        k = int((y + 4) * K); blank = 0
        while k > 0 and blank < gap * K: blank = 0 if self.ink(x0, x1, k) else blank + 1; k -= 1
        return (k + blank) / K

    def cut(self, x0, y0, x1, y1, clean=False):
        c = self.im.crop((int(x0 * K), int(max(0, y0) * K), int(x1 * K), int(y1 * K)))
        if clean and self.g.crop((int(x0 * K), int(max(0, y0) * K), int(x0 * K) + 1, int(y1 * K))).getbbox(): c.paste("white", (0, 0, int(3.4 * K), c.height))  # half of the small technology icon in the margin
        b = self.g.crop((int(x0 * K), int(max(0, y0) * K), int(x1 * K), int(y1 * K))).getbbox()
        return c.crop((0, max(0, b[1] - 6), c.width, min(c.height, b[3] + 8))) if b and b[3] - b[1] > 6 else None


def stack(parts, path):
    parts = [p for p in parts if p]
    if not parts: return False
    o = Image.new("RGB", (max(p.width for p in parts), sum(p.height for p in parts) + 8 * (len(parts) - 1)), "white"); y = 0
    for p in parts: o.paste(p, (0, y)); y += p.height + 8
    o.quantize(32).save(path, optimize=True); return True


def exercises(sec, d):
    first = BOOK[sec]["pdf"] - 1; later = [BOOK[s]["pdf"] - 1 for s in SECS if BOOK[s]["pdf"] - 1 > first]; last = min(later) if later else first + 16; if_end = {"16.6": 1097, "12.1": 792, "13.6": 893, "14.5": 944, "15.8": 1033, "17.8": 1212}
    last = min(last, if_end.get(sec, 9999)); live = False; ex, heads, order = {}, [], []; cur = None; want = 1
    for n in range(first, last + 1):
        pg = d[n]; spans = [(s, l) for b in pg.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"] if s["text"].strip()]
        y_start, y_stop, y_quick = 44, 776, (0, 776); mark = [s["bbox"][1] for s, l in spans if re.search(rf"SECTION\s+{re.escape(sec)}\s+EXERCISES", "".join(z["text"] for z in l["spans"]))]
        for s, l in spans:  # the next section, a review or answers end the list
            t = "".join(x["text"] for x in l["spans"])
            if live or mark:
                if ("DIN" in s["font"] and s["size"] > 13 and s["bbox"][1] > 40 or re.match(r"\s*(CHAPTER\s+\d+\s*($|REVIEW)|REVIEW\s+EXERCISES)", t)) and s["bbox"][1] > (mark[0] + 5 if mark else 0): y_stop = min(y_stop, s["bbox"][1] - 3)
                if t.strip().startswith("QUICK CHECK ANSWERS"): y_quick = (s["bbox"][0], s["bbox"][1] - 3)  # sits under one column only
        if mark: live = True; y_start = mark[0] + 14
        if not live: continue
        P = Page(pg)
        for x0, x1 in ((50, 313), (320, 586)) if n % 2 == 0 else ((26, 289), (296, 562)):
            M = []; page_stop = y_stop; y_stop = min(y_stop, y_quick[1]) if x0 <= y_quick[0] < x1 else y_stop
            for s, l in spans:
                x, y = s["bbox"][0], s["origin"][1] - 8
                if not (x0 <= x < x1 and y_start <= y < y_stop): continue
                t = s["text"].strip(); b = "Bold" in s["font"]
                if b and re.match(r"\d{1,3}\s*[–-]\s*\d{1,3}\.", t): M.append((y, x, "head", tuple(map(int, re.findall(r"\d+", t)[:2]))))
                elif b and re.match(r"\d{1,3}\.$|\d{1,3}\.\s", t) and abs(s["size"] - 9) < .6: M.append((y, x, "ex", int(re.match(r"\d+", t)[0])))
                elif "DINNext" in s["font"] and s["size"] > 9.9 and b: M.append((y, x, "title", t))
            M.sort(key=lambda m: (round(m[0] / 4), m[1])); rowsM = []
            for m in M:
                if rowsM and abs(rowsM[-1][0][0] - m[0]) < 5: rowsM[-1].append(m)
                else: rowsM.append([m])
            tops = [P.top(x0, x1, r[0][0]) for r in rowsM] + [y_stop]
            start = max(y_start, 44)
            if cur and tops[0] - start > 8:  # text that continues from the previous column
                c = P.cut(x0, start, x1, tops[0] - 1)
                if c: cur["parts"].append(c)
            for k, r in enumerate(rowsM):
                r.sort(key=lambda m: m[1])
                for j, (y, x, kind, v) in enumerate(r):
                    if kind == "title": cur = None; continue
                    xa = x0 if j == 0 else x - 5; xb = r[j + 1][1] - 6 if j + 1 < len(r) else x1; e = dict(parts=[P.cut(xa, tops[k] - 1, xb, tops[k + 1] - 1, j == 0)], page=n + 1)
                    if kind == "head": e["range"] = v; heads.append(e); e["text"] = pg.get_text(clip=pymupdf.Rect(xa, tops[k] - 1, xb, tops[k + 1] - 1)); cur = e
                    elif v not in ex: e["heads"] = len(heads); ex[v] = e; order.append(v); e["text"] = pg.get_text(clip=pymupdf.Rect(xa, tops[k] - 1, xb, tops[k + 1] - 1)); cur = e
            if y_stop == y_quick[1] and y_quick[1] < page_stop: cur = None; y_stop = page_stop; break  # answers to the quick checks follow the last exercise
            y_stop = page_stop
        if y_stop < 770 or y_quick[1] < 770: break
    return ex, heads


def solutions(sec, d):
    pat = re.compile(rf"^{re.escape(sec)}\.(\d+)\b"); out, cur = {}, None; started = False
    for n in range(len(d)):
        if n < 6 and "Contents" in d[n].get_text()[:3000]: continue
        L = [(l["bbox"], "".join(s["text"] for s in l["spans"]).strip(), l["spans"][0]) for b in d[n].get_text("dict")["blocks"] for l in b.get("lines", []) if l["spans"]]
        M = sorted((s["origin"][1] - 8, int(pat.match(t)[1])) for b, t, s in L if pat.match(t) and "." not in t[len(pat.match(t)[0]):][:1])
        other = sorted(s["origin"][1] - 8 for b, t, s in L if re.match(r"^\d{1,2}\.\d+(\.\d+)?$|^\d{1,2}\.\d+\.\d+\s|^Chapter \w+ Review$", t) and not pat.match(t) and b[1] > 75 and s["size"] > 9 and ("." in t or "Review" in t))
        if not M and not started: continue
        if not M and not cur: continue
        if not M and any("Review" in t and b[1] < 75 for b, t, s in L): break
        P = Page(d[n]); foot = min([b[1] for b, t, s in L if t.startswith("Copyright")] + [P.h - 60]) - 4; head = 62; stop = foot
        o = [y for y in other if not M and y > head or M and y > M[-1][0]]
        if o: stop = P.top(40, P.w - 40, o[0]) - 1
        tops = [P.top(40, P.w - 40, y) for y, _ in M] + [stop]
        if cur is not None and tops[0] - head > 8: c = P.cut(60, head, P.w - 60, tops[0] - 1); out[cur].append(c) if c else None
        for k, (y, v) in enumerate(M):
            z = next((j for j in range(k + 1, len(M)) if M[j][0] - y > 5), len(M))  # two solutions side by side share one picture
            if v not in out: out[v] = [P.cut(60, tops[k] - 1, P.w - 60, tops[z] - 1)]
            cur = v
        started = True
        if o: break
    return out


def section(sec):
    ex, heads = exercises(sec, pymupdf.open(TEXT)); so = solutions(sec, pymupdf.open(f"{B}/Solution/{SOL[sec.split('.')[0]]}")); rows = []
    for v in sorted(ex):
        h = [x for x in heads[:ex[v]["heads"]] if x["range"][0] <= v <= x["range"][1]][-1:]
        a, b = f"{sec}-{v}.png", f"{sec}-{v}s.png"
        ok = stack([p for x in h for p in x["parts"]] + ex[v]["parts"], OUT / a); has = bool(so.get(v)) and stack(so[v], OUT / b)
        rows.append(dict(id=f"briggs-{sec}-{v}", section=sec, n=v, page=ex[v]["page"], image=a if ok else None, solution=b if has else None, head=re.sub(r"\s+", " ", h[0]["text"])[:220] if h else "", text=re.sub(r"\s+", " ", ex[v]["text"])[:200]))
    return sec, rows, sorted(set(range(1, max(ex, default=0) + 1)) - set(ex)), sorted(set(ex) - set(so))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); todo = sys.argv[1:] or SECS; old = json.load(open(OUT / "index.json")) if (OUT / "index.json").exists() else []
    with cf.ProcessPoolExecutor(6) as p:
        for sec, rows, miss, nosol in p.map(section, todo): old = [r for r in old if r["section"] != sec] + rows; print(sec, len(rows), "missing", miss, "no solution", nosol)
    old.sort(key=lambda r: (SECS.index(r["section"]), r["n"])); json.dump(old, open(OUT / "index.json", "w"), indent=1, ensure_ascii=False)
