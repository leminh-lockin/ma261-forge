import json, os, pathlib, signal, subprocess, sys, time
R = pathlib.Path(__file__).resolve().parent.parent / "ops/runner.py"
sh = lambda s: ["sh", "-c", s, "x", "{prompt}"]
FAKE = {"good": sh('echo ok > "$1"'), "hang": sh("sleep 300 & sleep 300"), "crash": sh("kill -9 $$"),
        "limited": sh("echo 'usage limit reached'; exit 1"), "liar": sh("true"), "slow": sh('sleep 3; echo ok > "$1"')}

def setup(tmp_path):
    subprocess.run("git init -q; echo state/ > .gitignore", shell=True, cwd=tmp_path)
    env = {**os.environ, "FORGE_ROOT": str(tmp_path), "FORGE_AGENTS": json.dumps(FAKE), "FORGE_BACKOFF": "0.1", "FORGE_COOLDOWN": "60"}
    return env, lambda *a: subprocess.run([sys.executable, R, *a], env=env, check=True, capture_output=True, text=True, timeout=50)

def rows(p): return {r["id"]: r for r in json.loads((p / "state/manifest.json").read_text())}

def test_fallback_and_isolation(tmp_path):
    env, run = setup(tmp_path)
    for bad in ("hang", "crash", "limited", "liar"):
        run("add", bad, f"{bad}.txt", "--agents", f"{bad},good", "--check", f"test -s {bad}.txt", "--timeout", "1")
    run("add", "never", "n.txt", "--agents", "crash")
    run("run", "--workers", "3"); m = rows(tmp_path)
    assert all(m[b]["status"] == "done" and m[b]["agent"] == "good" for b in ("hang", "crash", "limited", "liar")), m
    assert m["never"]["status"] == "failed" and m["never"]["attempts"] == 6
    assert m["limited"]["attempts"] == 1  # quota did not consume an attempt
    log = subprocess.run(["git", "log", "--oneline"], cwd=tmp_path, capture_output=True, text=True).stdout
    assert log.count("checkpoint") >= 1

def test_resume_after_kill(tmp_path):
    env, run = setup(tmp_path)
    run("add", "a", "a.txt", "--agents", "slow", "--check", "test -s a.txt")
    p = subprocess.Popen([sys.executable, R, "run"], env=env); time.sleep(1.2); p.send_signal(signal.SIGKILL); p.wait()
    assert "running" in run("status").stdout
    run("run"); assert rows(tmp_path)["a"]["status"] == "done"
    assert "recovered" in (tmp_path / "state/events.jsonl").read_text()

def test_credit_parsers():
    sys.path.insert(0, str(R.parent)); import runner
    assert runner.claude_used("Current session: 21% used · x\nCurrent week (all models): 86% used · y\n  26%  Turn off") == 86
    t = '"rate_limits":{"primary":{"used_percent":92.0,"window_minutes":300,"resets_at":100},"secondary":{"used_percent":14.0,"window_minutes":10080,"resets_at":900}'
    assert runner.codex_used(t, 50) == 92 and runner.codex_used(t, 200) == 14 and runner.codex_used("", 1) is None

def test_check_output_is_fed_back(tmp_path):
    env, run = setup(tmp_path)
    env["FORGE_AGENTS"] = json.dumps({"echo": ["sh", "-c", 'printf "%s" "$1" > seen.txt', "x", "{prompt}"]})
    run("add", "f", "write it", "--agents", "echo", "--check", "grep -q BOOM seen.txt || { echo BOOM; false; }")
    run("run"); r = rows(tmp_path)["f"]; assert r["status"] == "done" and r["attempts"] == 2
