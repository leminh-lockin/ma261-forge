"""Ink touching the top or bottom edge of a question picture means something is cut off."""
import json, sys
from PIL import Image
bad = []
for p in json.load(open("content/papers_all.json")):
    for q in p["questions"]:
        i = Image.open("data/papers/" + q["image"]).convert("L").point(lambda v: 255 if v < 140 else 0)
        for side, box in (("top", (0, 0, i.width, 2)), ("bottom", (0, i.height - 2, i.width, i.height))):
            if i.crop(box).getbbox(): bad.append(f"{q['id']} {side}")
print(len(bad), "cut pictures", bad); sys.exit(bool(bad))
