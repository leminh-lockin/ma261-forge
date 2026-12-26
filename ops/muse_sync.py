"""Pull Muse's files from the public exchange repo, check them in a sandbox, accept or send feedback."""
import ast, hashlib, os, pathlib, shutil, subprocess, sys, time
ROOT = pathlib.Path(__file__).resolve().parent.parent; EX = ROOT / "state/exchange"; STAGE = ROOT / "state/stage"
OK = {"sympy", "math", "numpy", "scipy", "mpmath", "itertools", "fractions", "functools", "random", "gen", "__future__"}
BAD = {"eval", "exec", "open", "compile", "__import__", "input", "globals", "locals", "vars", "getattr", "setattr", "breakpoint", "lambdastr", "load", "save", "loadtxt", "savetxt", "fromfile", "tofile", "memmap", "genfromtxt"}
git = lambda *a: subprocess.run(["git", *a], cwd=EX, capture_output=True, text=True, timeout=120)


def static(src):
    for n in ast.walk(ast.parse(src)):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
        if any(m.split(".")[0] not in OK for m in mods): return f"import not allowed: {mods}"
        name = n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else ""
        if name in BAD or (name.startswith("__") and name.endswith("__")): return f"name not allowed: {name}"
    return ""


def audit(name, src):
    """Runs without network, home directory or write access."""
    shutil.rmtree(STAGE, ignore_errors=True); (STAGE / "content").mkdir(parents=True)
    for d in ("gen", "tools"): (STAGE / d).mkdir()
    for f in ("gen/__init__.py", "gen/core.py", "tools/__init__.py", "tools/audit.py", "content/skills.json"): shutil.copy(ROOT / f, STAGE / f)
    (STAGE / f"gen/{name}.py").write_text(src)
    base = pathlib.Path(os.path.realpath(ROOT / ".venv/bin/python")).parent.parent.parent  # uv keeps version aliases here
    ro = [x for p in ("/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache", str(base), str(ROOT / ".venv")) if os.path.exists(p) for x in ("--ro-bind", p, p)]
    cmd = ["bwrap", *ro, "--ro-bind", STAGE, "/work", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--chdir", "/work", "--unshare-all", "--die-with-parent", "--clearenv",
           "--setenv", "PYTHONDONTWRITEBYTECODE", "1", ROOT / ".venv/bin/python", "-m", "tools.audit", f"gen.{name}", "--seeds", "12", "--min-families", "10", "--workers", "2"]
    try: r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired: return 1, "audit exceeded 15 minutes"
    return r.returncode, (r.stdout + r.stderr)[-6000:]


def once():
    git("pull", "--rebase", "-q")
    for t in sorted((EX / "tasks").glob("*.md")):
        name = t.stem.split("_", 1)[1]; f = EX / f"gen/{name}.py"; fb = EX / f"feedback/{name}.md"
        if not f.exists() or f.is_symlink() or f.stat().st_size > 400_000: continue
        src = f.read_text(errors="replace"); h = hashlib.sha256(src.encode()).hexdigest()[:12]
        if fb.exists() and h in fb.read_text(): continue
        try: why = static(src)
        except SyntaxError as e: why = f"syntax error: {e}"
        rc, text = (1, why) if why else audit(name, src)
        text = text.replace(str(ROOT), "").replace(str(pathlib.Path.home()), "")
        if not rc: (ROOT / f"gen/{name}.py").write_text(src)
        fb.write_text(f"{'NEEDS FIXES' if rc else 'ACCEPTED'} (file {h})\n\n```\n{text}\n```\n"); print(time.strftime("%T"), name, "fixes" if rc else "accepted", flush=True)
        git("add", "feedback"); git("commit", "-qm", f"feedback: {name}"); git("pull", "--rebase", "-q"); git("push", "-q")


if __name__ == "__main__":
    if "--test" in sys.argv:
        src = (ROOT / "gen/ex_vectors.py").read_text(); print("static:", repr(static(src)), "| blocked:", static("import os"), "|", static("().__class__"))
        rc, t = audit("ex_vectors", src); print(rc, t); sys.exit()
    while True:
        try: once()
        except Exception as e: print("sync error", repr(e), flush=True)
        time.sleep(300)
