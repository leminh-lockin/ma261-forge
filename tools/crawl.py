"""Browser bug hunt on throwaway data. python tools/crawl.py PORT pages|phone|monkey|outage|families [seed]"""
import collections, json, os, random, re, signal, subprocess, sys, tempfile, time, urllib.request
from playwright.sync_api import sync_playwright
port, part = sys.argv[1:3]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0; U = f"http://127.0.0.1:{port}"; env = {**os.environ, "FORGE_DATA": tempfile.mkdtemp(prefix="forge-crawl-")}
def up():
    p = subprocess.Popen([".venv/bin/python", "-m", "uvicorn", "backend.app:app", "--port", port], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try: urllib.request.urlopen(U + "/api/health", timeout=1); return p
        except OSError: time.sleep(.25)
    raise SystemExit("server did not start")
bad = collections.Counter(); ex = {}; srv = up(); G = lambda u: json.load(urllib.request.urlopen(f"{U}/api/{u}"))
def P(u, b): return json.load(urllib.request.urlopen(urllib.request.Request(f"{U}/api/{u}", json.dumps(b).encode(), {"Content-Type": "application/json"})))
def flag(k, d): bad[k] += 1; ex.setdefault(k, str(d)[:260])
CHECK = """() => { const o = []; const t = document.querySelector('main')?.innerText || ''
 if (!t.trim()) o.push('blank page'); if (/(?<!is |are )undefined(?! (at|on|when|along))|NaN|\\[object Object\\]|Invalid Date|Infinity/.test(t)) o.push('raw value: ' + t.match(/.{0,40}(undefined|NaN|\\[object Object\\]|Invalid Date|Infinity).{0,20}/)[0])
 if (/could not be shown/.test(t)) o.push('page crashed: ' + t.slice(0, 120)); if (document.querySelector('.katex-error')) o.push('formula error'); if (document.documentElement.scrollWidth > innerWidth + 2) o.push('sideways scroll')
 for (const i of document.images) if (i.complete && !i.naturalWidth) o.push('broken picture ' + i.src); if (document.querySelector('.wait')) o.push('still loading'); return o }"""
with sync_playwright() as pw:
    b = pw.chromium.launch(args=["--use-gl=swiftshader"]); g = b.new_page(viewport=dict(width=390 if part == "phone" else 1200, height=850)); g.set_default_timeout(6000); quiet = [False]; at = [""]
    g.on("pageerror", lambda e: flag("script error", (at[0], e))); g.on("dialog", lambda d: d.accept())
    g.on("console", lambda m: m.type == "error" and not quiet[0] and "GL" not in m.text and flag("console error", (at[0], m.text, m.location.get("url"))))
    g.on("response", lambda r: r.status >= 500 and flag("server error", (at[0], r.url)))
    def look(where):
        at[0] = where
        for x in g.evaluate(CHECK): flag(x.split(":")[0].split(" http")[0], (where, x))
    def visit(h):
        at[0] = h; g.goto(f"{U}/#/{h}")
        try: g.wait_for_function("!document.querySelector('.wait') && document.querySelector('main')?.innerText.trim() && [...document.images].every(i => i.complete)", timeout=9000)
        except Exception: pass
        look(h)
    n = 0
    if part in ("pages", "phone"):
        C = G("course"); ids = []
        for p in G("exams")["papers"][seed % 3::3] + [None]:
            i = P("exam", dict(kind="paper", ref=p["id"]) if p else dict(kind="mock"))["id"]; e = G(f"exam/{i}"); P(f"exam/{i}/save", dict(answers={q["id"]: 0 for q in e["questions"]})); P(f"exam/{i}/submit", {}); ids.append(f"exam/{i}")
        R = ["", "learn", "practice", "exams", "progress", "mistakes", "briggs", "nonsense", "lesson/99", "skill/none", "exam/999", "session/999", "video/99/0", "briggs/lesson/99"] + [f"lesson/{k}" for k in range(1, 38)] + [f"skill/{s['id']}" for s in C["skills"]] + [f"briggs/lesson/{k}" for k in range(1, 38)] + [f"video/{l['video']}/60" for l in C["lessons"]] + ids
        for h in R:
            quiet[0] = bool(re.search("99|none|nonsense", h)); visit(h); n += 1
            if h.startswith("lesson") or h.startswith("skill"):
                for k in range(g.locator("text=Try it, then show the solution").count()): g.locator("text=Try it, then show the solution").first.click()
                for k in range(g.locator(".card svg, .card canvas").count()): pass
                for s in g.locator("input[type=range]").all(): s.focus(); [g.keyboard.press(k) for k in ("Home", "End", "ArrowLeft")]
                look(h + " opened")
            if h.startswith("exam/") and not quiet[0]:
                for k in range(g.locator(".cells .cell").count()): g.locator(".cells .cell").nth(k).click(); g.wait_for_timeout(15 if k % 4 else 60); look(f"{h} question {k + 1}")
    elif part == "families":  # one question of every generated family on a phone, before and after answering (seed: which quarter)
        sys.path.insert(0, "."); os.environ.update(env); from backend import app as A; from backend.engine import Engine; A.E = Engine(); now = {}; g.set_viewport_size(dict(width=390, height=850))
        g.route("**/api/session/1/next", lambda r: r.fulfill(json=dict(done=False, n=1, target=9, mode="mixed", correct=0, item=A.public(now["i"], "x"))))
        g.route("**/api/session/1/answer", lambda r: r.fulfill(json=dict(attempt=1, correct=False, **A.solved(now["i"]), skill=dict(id="curl", name="x", mastery=.5, status="weak"))))
        for f in [f for f in A.E.b.fams if not f.startswith("purdue")][seed % 4::4]:
            now["i"] = random.Random(f).choice(A.E.b.fams[f]); at[0] = now["i"]["id"]; g.goto(U + "/#/"); g.goto(U + "/#/session/1"); g.wait_for_selector(".opt"); look(at[0]); g.click("text=I don't know"); g.wait_for_selector("text=Here is how it works"); look(at[0] + " solved"); n += 1
    elif part == "monkey":
        rng = random.Random(seed); end = time.time() + 55; visit("")
        while time.time() < end:
            try:
                el = [e for e in g.locator("main button:not([disabled]), main a:not([target]), nav a, main summary, main select, main input, main textarea").all() if e.is_visible()]
                if not el or rng.random() < .03: visit(rng.choice(["", "practice", "exams", "learn", "mistakes", "briggs"])); continue
                e = rng.choice(el[-18:] if rng.random() < .5 else el); at[0] = g.url.split("#")[-1] + " | " + (e.inner_text()[:40] if e.evaluate("e=>e.tagName") not in ("INPUT", "SELECT") else "input"); tag = e.evaluate("e => e.tagName + (e.type || '')")
                if tag.startswith("SELECT"): e.select_option(index=rng.randrange(e.locator("option").count()))
                elif tag.startswith(("INPUTsearch", "TEXTAREA")): e.fill(rng.choice(["curl", "$x", "<b>", "%", "é"]))
                elif tag.startswith("INPUT"): e.press(rng.choice(["ArrowUp", "ArrowDown", "Enter"]))
                else: e.click(timeout=1500, click_count=rng.choice([1, 1, 1, 2]), no_wait_after=True)
                if rng.random() < .15: g.keyboard.press(rng.choice(["Enter", "a", "b", "h", "1", "ArrowRight", "m"]))
                if rng.random() < .03: g.reload()
                if rng.random() < .04: g.go_back()
                g.wait_for_timeout(rng.choice([10, 60, 150])); n += 1
                for x in g.evaluate(CHECK):
                    if x != "still loading" and "blank" not in x: flag(x.split(":")[0].split(" http")[0], (at[0], x))
                if n % 40 == 0: g.wait_for_timeout(700); look(at[0])
            except Exception as e:
                if not re.search("Timeout|detached|not attached|navigation|destroyed|intercept|not visible|Not an HTML|did not find", str(e)): flag("harness " + str(e)[:60], at[0])
    else:
      try:  # the server dies in the middle of an exam and of a session
          quiet[0] = True; visit("exams"); g.locator("button:text-is('Start')").first.click(); g.wait_for_selector("[role=timer]"); g.locator(".opt").nth(1).click(); g.wait_for_timeout(300)
          srv.send_signal(signal.SIGKILL); srv.wait(); g.click("button:text-is('Next')"); g.locator(".opt").nth(2).click(); g.wait_for_selector("[role=alert]"); print("message:", g.inner_text("[role=alert]"))
          srv = up(); g.click("button:text-is('Next')"); g.locator(".opt").nth(3).click(); g.wait_for_selector("[role=alert]", state="detached"); g.wait_for_timeout(300); g.reload(); g.wait_for_selector("[role=timer]"); g.wait_for_timeout(300)
          k = g.locator(".cells .cell.a").count(); k == 3 or flag("answers lost in outage", k); g.click("text=Skip, just looking"); g.click("text=Yes, skip it"); g.wait_for_selector("text=Full mock exam")
          g.goto(U + "/#/practice"); g.locator("button:has-text('Start 12')").first.click(); g.wait_for_selector(".opt"); srv.send_signal(signal.SIGKILL); srv.wait(); g.locator(".opt").first.click(); g.click("text=Check answer"); g.wait_for_selector("[role=alert]")
          srv = up(); g.click("text=Check answer"); g.wait_for_selector("text=Next question"); g.wait_for_selector("[role=alert]", state="detached") if g.locator("[role=alert]").count() else None
          h = g.url; t2 = b.new_page(); t2.goto(h); t2.wait_for_selector(".opt:not([disabled])"); g.click("text=Next question"); g.wait_for_selector(".opt:not([disabled])"); [(x.locator(".opt").first.click(), x.click("text=Check answer")) for x in (g, t2)]; t2.wait_for_timeout(1200)
          t2.locator(".opt").count() and not t2.locator("[role=alert]").count() or flag("second tab stuck", t2.inner_text("main")[:200]); n = 1
      except Exception as e: flag("outage step failed", (e.__traceback__.tb_lineno, str(e)[:90], g.url, g.inner_text("main")[-200:]))
    b.close()
srv.kill(); print(f"\n== {part} {seed}: {n} steps"); [print("   BUG", c, "x", k, "|", ex[k]) for k, c in bad.most_common()]
