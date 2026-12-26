"""A first-time student in a real browser: diagnostic, plan, lesson, video, practice, mistake, mock exam, restart."""
import json, os, pathlib, random, sqlite3, subprocess
import pytest
from playwright.sync_api import sync_playwright
ROOT = pathlib.Path(__file__).resolve().parent.parent; U = "http://127.0.0.1:8263"

@pytest.fixture
def server(tmp_path):
    if not (ROOT / "content/bank.db").exists(): pytest.skip("no bank")
    env = {**os.environ, "FORGE_DATA": str(tmp_path), "FORGE_PORT": "8263"}; run = lambda *a: subprocess.run([ROOT / a[0], *a[1:]], env=env, check=True, capture_output=True, timeout=40)
    run("stop.sh"); run("start.sh", "--no-browser"); yield lambda: (run("stop.sh"), run("start.sh", "--no-browser")); run("stop.sh")

def key():
    c = sqlite3.connect(ROOT / "content/bank.db"); k = {i: next(n for n, o in enumerate(json.loads(o)) if o["ok"]) for i, o in c.execute("select id, options from items")}
    f = ROOT / "content/papers.json"
    if f.exists(): k |= {q["id"]: q["answer"] for p in json.loads(f.read_text()) for q in p["questions"]}
    return k

def test_first_student(server):
    covered = len({s for r in sqlite3.connect(ROOT / "content/bank.db").execute("select skills from items") for s in json.loads(r[0])}) >= 60
    K = key(); rng = random.Random(4); errors = []; item = {}; skipped = False
    with sync_playwright() as p:
        b = p.chromium.launch(); g = b.new_page(viewport=dict(width=1280, height=900)); g.set_default_timeout(15000)
        g.on("pageerror", lambda e: errors.append(str(e))); g.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        def seen(r):
            if r.url.endswith("/next") and r.ok: d = r.json(); item["id"] = None if d["done"] else d["item"]["id"]
        g.on("response", seen); g.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
        def answer(right):
            g.wait_for_selector(".opt:not([disabled])"); i = item["id"]; n = g.locator(".opt").count(); a = K[i] if right else (K[i] + 1) % n
            g.locator(".opt").nth(a).click(); g.click("text=Check answer"); g.wait_for_selector("text=Correct >> nth=0" if right else "text=Not quite")
            with g.expect_response("**/next"): g.click("text=Next question")
        g.goto(U)
        with g.expect_response("**/next"): g.click("text=START TODAY'S TRAINING")
        while True:  # diagnostic
            g.wait_for_selector("article .opt, h1")
            if item["id"] is None: break
            if not skipped:
                g.wait_for_selector(".opt:not([disabled])"); g.click("text=I don't know"); g.wait_for_selector("text=Here is how it works"); skipped = True
                with g.expect_response("**/next"): g.click("text=Next question")
                continue
            answer(rng.random() < .7)
        g.wait_for_selector("text=Your starting point is set"); g.click("text=Continue today's plan"); g.wait_for_selector("text=Mixed practice")
        assert g.locator("text=Find your starting point").count() == 0
        g.goto(U + "/#/lesson/1"); g.wait_for_selector("text=Common trap"); assert g.locator(".katex-error").count() == 0
        g.goto(U + "/#/video/01/600"); g.wait_for_selector("video, .notice.bad")
        if g.locator("video").count(): g.wait_for_function("document.querySelector('video').readyState>=1 && Math.abs(document.querySelector('video').currentTime-600)<3")
        g.goto(U + "/#/lesson/1"); g.click("text=Practice this lesson"); answer(False); answer(True); g.click("text=End session"); g.wait_for_selector("text=Session complete")
        g.goto(U + "/#/mistakes"); g.wait_for_selector("details summary"); g.locator("details summary").first.click(); g.wait_for_selector("text=Remember.")
        g.goto(U + "/#/exams"); g.locator("text=Full mock exam").wait_for(); g.locator("button:has-text('Start')").first.click()
        g.wait_for_selector("[role=timer], [role=alert]")
        if g.locator("[role=timer]").count():
            r = g.evaluate("fetch('/api/exam/'+location.hash.split('/').pop()).then(r=>r.json())"); assert not any(k in q for q in r["questions"] for k in ("solution", "answer", "steps", "accept", "notes")) and len(r["questions"]) >= 15
            for n, q in enumerate(r["questions"]): g.locator(".cell").nth(n).click(); g.locator(".opt").nth(K[q["id"]] if n else (K[q["id"]] + 1) % 5).click()
            g.reload(); g.wait_for_selector(".cell.a"); assert g.locator(".cell.a").count() == len(r["questions"])  # answers survive a reload
            g.click("text=Finish"); g.click("text=Submit exam"); g.wait_for_selector("text=/correct\\./"); assert f"{len(r['questions']) - 1} of {len(r['questions'])} correct" in g.inner_text("main")
        else:  # a small bank refuses a full mock on purpose; a complete bank must not
            assert not covered, "the bank covers the course but no mock exam could be built"; errors[:] = [e for e in errors if "409" not in e]
        g.goto(U + "/#/progress"); g.wait_for_selector("text=By area"); before = g.inner_text("main"); server(); g.reload(); g.wait_for_selector("text=By area"); assert g.inner_text("main") == before
        for h in ("", "learn", "practice", "exams", "progress", "mistakes", "skill/curl"):  # narrow screen and dark theme
            g.set_viewport_size(dict(width=390, height=800)); g.goto(f"{U}/#/{h}"); g.wait_for_selector("h1, h2"); g.wait_for_timeout(150); assert g.evaluate("document.documentElement.scrollWidth") <= 392, h
        b.close()
    assert not errors, errors[:5]

def test_briggs(server):
    if not (ROOT / "data/briggs/index.json").exists(): pytest.skip("no textbook pictures")
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch(); g = b.new_page(viewport=dict(width=390, height=800)); g.set_default_timeout(15000)
        g.on("pageerror", lambda e: errors.append(str(e))); g.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        shown = lambda: g.wait_for_function("[...document.querySelectorAll('img.page')].every(i => i.complete && i.naturalWidth > 100)")
        g.goto(U + "/#/lesson/14"); g.click("text=Briggs exercises"); g.wait_for_selector("img.page"); shown(); assert g.locator("img.page").count() == 1
        g.click("text=Show the solution"); assert g.locator("img.page").count() == 2; shown(); name = g.locator("img.page").first.get_attribute("alt")
        g.click("button:text-is('Wrong')"); g.wait_for_selector(".bcells .no"); g.goto(U + "/#/mistakes"); g.click("text=/15.6, exercise/"); g.wait_for_selector(f"img[alt='{name}']")
        g.click("text=Show the solution"); g.click("button:text-is('Right')"); g.wait_for_selector(".bcells .ok"); g.goto(U + "/#/briggs"); g.wait_for_selector("text=1 of 19 recommended"); assert not g.locator("text=to redo").count()
        assert g.evaluate("document.documentElement.scrollWidth") <= 392; b.close()
    assert not errors, errors[:5]

def test_skip_exam_and_reset(server, tmp_path):
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch(); g = b.new_page(viewport=dict(width=390, height=800)); g.set_default_timeout(15000); g.on("dialog", lambda d: d.accept())
        g.on("pageerror", lambda e: errors.append(str(e))); g.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
        def clean(): g.goto(U + "/#/progress"); g.wait_for_selector("text=By area"); return g.inner_text("main")
        before = clean(); openmock = lambda: (g.goto(U + "/#/exams"), g.locator("text=Full mock exam").wait_for(), g.locator("button:text-is('Start')").first.click(), g.wait_for_selector("[role=timer]"))
        openmock(); g.locator(".opt").first.click(); g.click("text=Skip, just looking"); assert g.evaluate("document.documentElement.scrollWidth") <= 392; g.click("text=Yes, skip it"); g.wait_for_selector("text=Full mock exam"); g.wait_for_timeout(300)
        assert not g.locator("text=is still running").count() and not g.locator("text=Your results").count() and clean() == before
        openmock(); g.goto(U + "/#/exams"); g.click("text=Skip, do not count it"); g.wait_for_selector("text=is still running", state="detached")
        openmock(); g.locator(".opt").first.click(); g.click("button:text-is('Finish')"); g.click("text=Submit exam"); g.click("text=I was only looking"); g.click("text=Yes, remove it"); g.wait_for_selector("text=Full mock exam"); assert not g.locator("text=Your results").count() and clean() == before
        if g.goto(U + "/#/exams") or True: g.wait_for_selector("text=Held-out Purdue finals"); g.locator("section", has_text="Held-out Purdue finals").locator("button").first.click(); g.wait_for_selector("text=held out only once"); g.click("text=Not now")
        g.goto(U + "/#/practice"); g.locator("button:has-text('Start 8')").first.click(); g.wait_for_selector(".opt"); g.click("text=I don't know"); g.click("text=Leave without counting"); g.click("text=Yes, leave"); g.wait_for_selector("text=Not sure what to choose?"); assert clean() == before
        assert not errors, errors[:5]
        openmock(); g.click("button:text-is('Finish')"); g.click("text=Submit exam"); g.wait_for_selector("text=Repair these next")
        subprocess.run([ROOT / "reset.sh", "--yes"], env={**os.environ, "FORGE_DATA": str(tmp_path), "FORGE_PORT": "8263"}, check=True, timeout=40, capture_output=True)
        g.reload(); assert clean() == before and list((tmp_path / "backups").glob("before-reset-*.db")); b.close()
