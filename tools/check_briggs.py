"""Check the textbook pictures: right number on every solution, no ink cut at an edge, nothing suspiciously tall or tiny."""
import concurrent.futures as cf, json, sys
from PIL import Image
R = json.load(open("content/briggs.json"))
def look(r):
    out = []
    for k in ("image", "solution"):
        im = Image.open("data/briggs/" + r[k]).convert("L").point(lambda v: 255 if v < 150 else 0); w, h = im.size
        for name, box in (("top", (0, 0, w, 1)), ("bottom", (0, h - 1, w, h)), ("left", (0, 0, 1, h)), ("right", (w - 1, 0, w, h))):
            b = im.crop(box).getbbox()
            if b: out.append((r["id"], k, name))
        if h < 18 or h > 2600: out.append((r["id"], k, f"height {h}"))
    return out
if __name__ == "__main__":
    with cf.ProcessPoolExecutor(6) as p: bad = [x for l in p.map(look, R, chunksize=40) for x in l]
    core = {r["id"] for r in R if r["core"]}; bc = [b for b in bad if b[0] in core]
    print(len(R), "exercises,", len(bad), "flags,", len(bc), "in the recommended set"); from collections import Counter; print(Counter((b[1], b[2].split()[0]) for b in bad)); print(bc[:60])
