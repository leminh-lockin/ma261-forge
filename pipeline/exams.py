"""Index the official archive: reuse cached PDFs (named by URL hash), download the rest, record source metadata."""
import hashlib, json, os, pathlib, re, sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin
import httpx, pymupdf
from bs4 import BeautifulSoup
URL = "https://www.math.purdue.edu/academic/courses/oldexams?course=MA26100"
CACHE = pathlib.Path(sys.argv[1]); OUT = pathlib.Path("data/exams"); OUT.mkdir(parents=True, exist_ok=True)

def get(url):
    name = url.rsplit("/", 1)[-1]; dst = OUT / name; old = CACHE / (hashlib.sha256(url.encode()).hexdigest() + ".pdf")
    if not dst.exists():
        data = old.read_bytes() if old.exists() else httpx.get(url, timeout=60, follow_redirects=True).raise_for_status().content
        pymupdf.open(stream=data, filetype="pdf").close(); t = dst.with_suffix(".tmp"); t.write_bytes(data); os.replace(t, dst)
    d = pymupdf.open(dst); chars = [len(p.get_text().strip()) for p in d]
    return dict(file=name, url=url, pages=len(d), text_layer=sum(c > 150 for c in chars) >= len(chars) / 2, sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), from_cache=old.exists())

soup = BeautifulSoup(open("data/raw/official/archive.html", errors="replace").read(), "html.parser"); rows = []
for tr in soup.select("tr"):
    td = tr.find_all("td", recursive=False)
    m = len(td) >= 3 and re.search(r"(Fall|Spring|Summer)\s+(\d{4})\s*,\s*(Final|[123])\b", td[0].get_text(" ", strip=True), re.I)
    if m:
        links = [urljoin(URL, a["href"]) if (a := c.find("a", href=True)) else None for c in td[:3]]
        rows.append(dict(term=m[1].title(), year=int(m[2]), exam=m[3].title(), **dict(zip(("paper", "key", "solution"), links))))
urls = sorted({r[k] for r in rows for k in ("paper", "key", "solution") if r[k]}); info = {}
with ThreadPoolExecutor(5) as ex:
    def safe(u):
        try: return u, get(u)
        except Exception as e: return u, dict(url=u, error=repr(e))
    info = dict(ex.map(safe, urls))
for r in rows:
    r["id"] = f"{r['term'][0].lower()}{r['year']}-{r['exam'].lower()}"
    for k in ("paper", "key", "solution"): r[k] = info[r[k]] if r[k] else None
pathlib.Path("content").mkdir(exist_ok=True); pathlib.Path("content/exams.json").write_text(json.dumps(rows, indent=1))
print(len(rows), "entries", len(urls), "files; errors:", [u for u, i in info.items() if "error" in i], "; downloaded new:", sum(not i.get("from_cache", 1) for i in info.values()))
rec = [r for r in rows if r["year"] >= 2022]
for r in rec: print(r["id"], "text" if r["paper"] and r["paper"]["text_layer"] else "SCAN/none", r["paper"] and r["paper"]["pages"], "key" if r["key"] else "-", "keytext" if r["key"] and r["key"]["text_layer"] else "")
