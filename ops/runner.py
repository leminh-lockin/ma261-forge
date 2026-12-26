#!/usr/bin/env python3
"""Persistent overnight task queue with timeouts, backoff, agent fallback and recovery.

add:    runner.py add ID "prompt" --agents codex,claude [--check "shell command"] [--timeout 1800]
run:    runner.py run [--workers 3]      status: runner.py status
"""
import argparse, json, os, pathlib, re, signal, sqlite3, subprocess, tempfile, threading, time

ROOT = pathlib.Path(os.environ.get("FORGE_ROOT", pathlib.Path(__file__).resolve().parent.parent))
STATE = ROOT / "state"
HOME = pathlib.Path.home()
BACKOFF = float(os.environ.get("FORGE_BACKOFF", 30))
COOLDOWN = float(os.environ.get("FORGE_COOLDOWN", 1800))
MAX_ATTEMPTS = 6
LIMIT = re.compile(r"hit your .{0,20}limit|limit reached|rate.?limit|usage limit|session limit|quota|too many requests|\b429\b|credit|not logged in|unauthori[sz]ed|sign in|authentication", re.I)

AGENTS = {
    "claude": ["claude", "-p", "{prompt}", "--permission-mode", "acceptEdits",
               "--allowedTools", "Bash(.venv/bin/python *),Bash(npm run *),Bash(npm test *)"],
    "codex": ["codex", "exec", "-s", "workspace-write", "-c", 'model_reasoning_effort="medium"', "{prompt}"],
    "gemini": [str(HOME / ".gemini/bin/agy"), "--mode", "accept-edits", "-p",
               "{prompt}\n\nShell commands are unavailable to you: only read, create and edit files. The project's check runs "
               "automatically after you finish, and any failure is sent back to you."],
}
# The same Google account has a separate allowance for a second model group.
AGENTS["gemini2"] = [AGENTS["gemini"][0], "--model", "claude-opus-5-5-medium", *AGENTS["gemini"][1:]]
if os.environ.get("FORGE_AGENTS"):  # tests replace the real agents
    AGENTS = json.loads(os.environ["FORGE_AGENTS"])

git_lock = threading.Lock()
CREDIT_MAX = float(os.environ.get("FORGE_CREDIT_MAX", 80))  # stop giving an agent work at this % used


def claude_used(text):
    v = [float(x) for x in re.findall(r"^Current .*?: *([\d.]+)% used", text, re.M)]
    return max(v) if v else None


def codex_used(text, now):
    hits = re.findall(r'"(?:primary|secondary)":\{"used_percent":([\d.]+),"window_minutes":\d+,"resets_at":(\d+)', text)[-2:]
    v = [float(u) for u, reset in hits if float(reset) > now]
    return max(v) if v else None


def used(agent):
    """Percent of quota used, or None when unknown (the limit-error cooldown still applies)."""
    try:
        if agent == "claude":
            return claude_used(subprocess.run(["claude", "-p", "/usage"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60).stdout)
        if agent in ("gemini", "gemini2"):
            g = json.loads(subprocess.run([AGENTS["gemini"][0], "usage", "--json"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60).stdout)["command"]["data"]["groups"]
            return round(100 * (1 - min(b["remaining_fraction"] for x in g if x["name"].startswith("Gemini" if agent == "gemini" else "Claude") for b in x["buckets"])), 1)
        if agent == "codex":
            login = (HOME / ".codex/auth.json").stat().st_mtime  # older sessions may belong to another account
            files = [f for f in (HOME / ".codex/sessions").glob("*/*/*/*.jsonl") if f.stat().st_mtime > login]
            for f in sorted(files, key=lambda f: f.stat().st_mtime, reverse=True)[:5]:
                v = codex_used(f.read_text(errors="replace"), time.time())
                if v is not None: return v
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        pass
    return None


def monitor(stop):
    c = db()
    while not stop.is_set():
        for agent in ("claude", "codex", "gemini", "gemini2"):
            v = used(agent)
            log(agent=agent, event="credit", used_percent=v)
            if v is not None and v >= CREDIT_MAX:
                c.execute("insert or replace into cooldown values(?,?)", (agent, time.time() + 900))
        stop.wait(600)


def db():
    STATE.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(STATE / "queue.db", timeout=30, isolation_level=None)
    c.row_factory = sqlite3.Row
    c.execute("pragma journal_mode=wal")
    c.execute("""create table if not exists tasks(id text primary key, prompt text, agents text, chk text,
        timeout real, status text default 'pending', attempts int default 0, not_before real default 0,
        pid int, agent text, note text)""")
    if "feedback" not in [x["name"] for x in c.execute("pragma table_info(tasks)")]:
        c.execute("alter table tasks add column feedback text")
    c.execute("create table if not exists cooldown(agent text primary key, until real)")
    return c


def atomic_write(path, text):
    path = pathlib.Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    with os.fdopen(fd, "w") as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def log(**kw):
    with open(STATE / "events.jsonl", "a") as f:
        f.write(json.dumps({"t": time.strftime("%F %T"), **kw}) + "\n")


def manifest(c):
    rows = [dict(r) for r in c.execute("select id,status,attempts,agent,note from tasks order by rowid")]
    atomic_write(STATE / "manifest.json", json.dumps(rows, indent=1))


def execute(cmd, timeout, out, shell=False, on_start=None):
    """Run in its own process group so a stalled agent and its children are all killed."""
    with open(out, "ab") as f:
        start = f.tell()
        try:
            p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=f, shell=shell, start_new_session=True)
        except OSError as e:
            return 127, str(e)
        if on_start:
            on_start(p.pid)
        try:
            rc = p.wait(timeout)
        except subprocess.TimeoutExpired:
            rc = 124
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
    with open(out, "rb") as f:
        f.seek(start)
        return rc, f.read().decode(errors="replace")[-4000:]


def checkpoint(task):
    with git_lock:
        subprocess.run(["git", "add", "-A"], cwd=ROOT, capture_output=True)
        subprocess.run(["git", "commit", "-qm", f"checkpoint: {task}"], cwd=ROOT, capture_output=True)


def recover(c):
    for r in c.execute("select id,pid from tasks where status='running'").fetchall():
        # Only kill a leftover process that is verifiably one of our agent processes.
        try:
            env = pathlib.Path(f"/proc/{r['pid']}/environ").read_bytes()
            if f"FORGE_RUN={ROOT}".encode() in env.split(b"\0"):
                os.killpg(r["pid"], signal.SIGKILL)
        except (OSError, TypeError):
            pass
        c.execute("update tasks set status='pending',pid=null,note='recovered after restart' where id=?", (r["id"],))
        log(task=r["id"], event="recovered")


def claim(c):
    now = time.time()
    c.execute("begin immediate")
    try:
        cold = {r["agent"] for r in c.execute("select agent from cooldown where until>?", (now,))}
        for r in c.execute("select * from tasks where status='pending' and not_before<=? order by attempts,rowid", (now,)).fetchall():
            names = r["agents"].split(",")
            k = r["attempts"] % len(names)
            free = [a for a in names[k:] + names[:k] if a not in cold]
            if free:
                c.execute("update tasks set status='running',agent=?,pid=null where id=?", (free[0], r["id"]))
                return dict(r), free[0]
        return None
    finally:
        c.execute("commit")


def work(c, r, agent):
    out = STATE / "logs" / f"{r['id']}.log"
    out.parent.mkdir(exist_ok=True)
    log(task=r["id"], agent=agent, event="start", attempt=r["attempts"] + 1)
    prompt = r["prompt"] + (f"\n\nA previous attempt failed. Inspect the existing files and fix this:\n{r['feedback']}" if r["feedback"] else "")
    cmd = [a.replace("{prompt}", prompt) for a in AGENTS[agent]]
    rc, text = execute(cmd, r["timeout"], out, on_start=lambda pid: c.execute("update tasks set pid=? where id=?", (pid, r["id"])))
    if rc and LIMIT.search(text):  # not the task's fault: rest the agent, keep the attempt
        c.execute("insert or replace into cooldown values(?,?)", (agent, time.time() + COOLDOWN))
        c.execute("update tasks set status='pending',pid=null,note=? where id=?", (f"{agent} limited/auth", r["id"]))
        log(task=r["id"], agent=agent, event="agent_cooldown", seconds=COOLDOWN)
        return manifest(c)
    why = "timeout" if rc == 124 else f"exit {rc}" if rc else ""
    if not rc and r["chk"]:
        crc, ctext = execute(r["chk"], 600, out, shell=True)
        c.execute("update tasks set feedback=? where id=?", (ctext[-3000:] if crc else None, r["id"]))
        why = f"check failed ({crc})" if crc else ""
    n = r["attempts"] + 1
    if not why:
        c.execute("update tasks set status='done',attempts=?,pid=null,note='' where id=?", (n, r["id"]))
    else:
        c.execute("update tasks set status=?,attempts=?,pid=null,note=?,not_before=? where id=?",
                  ("failed" if n >= MAX_ATTEMPTS else "pending", n, why, time.time() + BACKOFF * 2 ** (n - 1), r["id"]))
    log(task=r["id"], agent=agent, event="done" if not why else "retry" if n < MAX_ATTEMPTS else "failed", why=why)
    manifest(c)
    if not why:
        checkpoint(r["id"])


def loop():
    c = db()
    while c.execute("select 1 from tasks where status in ('pending','running')").fetchone():
        job = claim(c)
        if not job:
            time.sleep(min(2, BACKOFF)); continue
        try:
            work(c, *job)
        except Exception as e:  # one broken task must never stop the worker
            c.execute("update tasks set status='failed',note=? where id=?", (repr(e), job[0]["id"]))
            log(task=job[0]["id"], event="internal_error", why=repr(e))


def main():
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="cmd", required=True)
    a = s.add_parser("add"); a.add_argument("id"); a.add_argument("prompt")
    a.add_argument("--agents", default="gemini,codex,claude"); a.add_argument("--check"); a.add_argument("--timeout", type=float, default=1800)
    r = s.add_parser("run"); r.add_argument("--workers", type=int, default=3)
    s.add_parser("status"); s.add_parser("credit"); s.add_parser("clear-cooldowns")
    o = p.parse_args(); c = db()
    if o.cmd == "add":
        if not re.fullmatch(r"[\w.-]+", o.id): p.error("ID may use only letters, digits, _ . -")
        if bad := set(o.agents.split(",")) - set(AGENTS): p.error(f"unknown agents {bad}")
        c.execute("insert or ignore into tasks(id,prompt,agents,chk,timeout) values(?,?,?,?,?)", (o.id, o.prompt, o.agents, o.check, o.timeout))
    elif o.cmd == "credit":
        for x in ("claude", "codex", "gemini", "gemini2"): print(x, used(x), "% used")
        for x in c.execute("select * from cooldown where until>?", (time.time(),)): print(x["agent"], "resting until", time.ctime(x["until"]))
    elif o.cmd == "clear-cooldowns": c.execute("delete from cooldown")
    elif o.cmd == "status":
        for x in c.execute("select id,status,attempts,agent,note from tasks"): print(*x, sep=" | ")
    else:
        import fcntl
        lock = open(STATE / "runner.lock", "w")
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit("another runner is active")
        os.environ["FORGE_RUN"] = str(ROOT)
        recover(c); manifest(c)
        stop = threading.Event()
        if "FORGE_AGENTS" not in os.environ: threading.Thread(target=monitor, args=(stop,), daemon=True).start()
        ts = [threading.Thread(target=loop) for _ in range(o.workers)]
        [t.start() for t in ts]; [t.join() for t in ts]; manifest(c)


if __name__ == "__main__":
    main()
