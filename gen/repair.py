"""Prerequisite repair: completing the square, trigonometry and single-variable integration (levels 0 and 1)."""
import math

import mpmath as mp
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq

from gen.core import Q, family, nz, tex

X, Y, Z = sp.symbols("x y z", real=True)
T = sp.symbols("t", real=True)
PI = sp.pi
PROBES = [sp.Rational(n, 7) for n in (-19, -8, -3, 2, 5, 11, 23)]


def sg(n):
    """Signed integer for use after another term; empty for zero."""
    return f"{n:+d}" if n else ""


def term(c, v):
    """Signed term c*v, for example +3x, -x or nothing."""
    return "" if c == 0 else ("+" if c > 0 else "-") + ("" if abs(c) == 1 else str(abs(c))) + v


def lead(c):
    """Leading coefficient: 1 and -1 are not written out."""
    return {1: "", -1: "-"}.get(c, str(c))


def distinct(values):
    """True when all numbers (or tuples of numbers) differ numerically."""
    def key(v):
        parts = v if isinstance(v, (tuple, sp.Tuple)) else (v,)
        return tuple(round(float(p), 6) for p in parts)
    return len({key(v) for v in values}) == len(values)


# ---------------------------------------------------------------- pre-algebra

@family("repair.sphere_center_radius", ["pre-algebra"], 1, "compute", 90, "Centre and radius by completing the square")
def sphere_center_radius(rng):
    while True:
        h, k, l = (rng.randint(-4, 4) for _ in range(3))
        r = rng.randint(3, 7)
        s = h * h + k * k + l * l
        d = s - r * r
        if [h, k, l].count(0) > 1 or d >= 0:
            continue
        opts = [sp.Tuple(h, k, l, r), sp.Tuple(-h, -k, -l, r), sp.Tuple(h, k, l, r * r),
                sp.Tuple(h, k, l, sp.sqrt(-d)), sp.Tuple(2 * h, 2 * k, 2 * l, sp.sqrt(4 * s - d))]
        if distinct(opts):
            break
    eq = f"x^2+y^2+z^2{term(-2 * h, 'x')}{term(-2 * k, 'y')}{term(-2 * l, 'z')}{sg(d)}=0"

    def check():  # the centre is the minimum point of the left side; the minimum value is -R^2
        g = X**2 + Y**2 + Z**2 - 2 * h * X - 2 * k * Y - 2 * l * Z + d
        c = sp.solve([sp.diff(g, v) for v in (X, Y, Z)], [X, Y, Z])
        return sp.Tuple(c[X], c[Y], c[Z], sp.sqrt(-g.subs(c)))
    squares = "+".join(f"({v}{sg(-m)})^2" if m else f"{v}^2" for v, m in (("x", h), ("y", k), ("z", l)))
    return Q(
        stem=f"The equation ${eq}$ describes a sphere with centre $(a,b,c)$ and radius $R>0$. Find $(a,b,c,R)$.",
        answer=opts[0],
        distractors=[(opts[1], "sign", "The signs are reversed: $(x-a)^2$ has centre coordinate $+a$."),
                     (opts[2], "formula", "The right side of the standard equation is $R^2$, so a square root is still needed."),
                     (opts[3], "algebra", "The squares added while completing the square were not added to the other side."),
                     (opts[4], "algebra", "The coefficients of $x$, $y$, $z$ were not halved before forming the squares.")],
        solution=[f"Group each variable and complete the square: ${squares}={s}{sg(-d)}$.",
                  f"The right side is ${r * r}=R^2$, so $R={r}$.",
                  f"Reading off the centre gives $(a,b,c,R)={tex(opts[0])}$."],
        idea="Halve each linear coefficient to get the square. Every constant you add on one side must also be added on the other side.",
        hints=["Group the terms in $x$, in $y$ and in $z$ separately.",
               "What constant turns each group into a perfect square, and where must it also appear?"],
        check=check)


@family("repair.square_equivalent", ["pre-algebra"], 1, "equivalent", 75, "Completing the square with a leading coefficient")
def square_equivalent(rng):
    while True:
        a, h, c = rng.choice([-3, -2, 2, 3, 4]), nz(rng, -4, 4), nz(rng, -9, 9)
        forms = [(h, c - a * h * h), (h, c), (h, c - h * h), (-h, c - a * h * h), (2 * h, c - 4 * a * h * h)]
        if len(set(forms)) == 5:
            break
    opts = [f"${a}(x{sg(m)})^2{sg(n)}$" for m, n in forms]
    p = a * X**2 + 2 * a * h * X + c

    def check():
        return [all(p.subs(X, v) == a * (v + m) ** 2 + n for v in PROBES) for m, n in forms]
    return Q(
        stem=f"Which expression equals ${a}x^2{term(2 * a * h, 'x')}{sg(c)}$ for every real $x$?",
        answer=opts[0],
        distractors=[(opts[1], "algebra", "The constant created inside the square was never subtracted."),
                     (opts[2], "algebra", f"The subtracted square must be multiplied by the factor ${a}$ when it leaves the bracket."),
                     (opts[3], "sign", "The sign inside the square is reversed, so the $x$-term has the wrong sign."),
                     (opts[4], "algebra", "The coefficient of $x$ inside the bracket was not halved.")],
        solution=[f"Factor ${a}$ out of the $x$-terms: ${a}(x^2{term(2 * h, 'x')}){sg(c)}$.",
                  f"Half of ${2 * h}$ is ${h}$, so $x^2{term(2 * h, 'x')}=(x{sg(h)})^2-{h * h}$.",
                  f"Multiply out the constant: ${a}\\cdot(-{h * h}){sg(c)}={forms[0][1]}$. The result is {opts[0]}."],
        idea="Factor out the leading coefficient first. The subtracted square is multiplied by that coefficient.",
        hints=["Factor the leading coefficient out of the $x$-terms only.",
               "You can test a candidate by comparing both expressions at $x=0$ and $x=1$."],
        check=check)


@family("repair.square_find_error", ["pre-algebra"], 1, "find-error", 90, "Find the wrong step in completing the square")
def square_find_error(rng):
    a, h, c = rng.choice([2, 3, 4]), rng.choice([-4, -3, -2, 2, 3, 4]), nz(rng, -9, 9)
    bad = rng.randint(0, 4)  # 0 means that all steps are correct
    b = 2 * a * h if bad == 1 else 2 * h
    m = b // 2
    sub = abs(m) if bad == 2 else m * m  # the mistake subtracts the half without squaring it
    out = sub if bad == 3 else a * sub
    last = c + out if bad == 4 else c - out
    lines = [(f"{a}x^2{term(2 * a * h, 'x')}{sg(c)}", a * X**2 + 2 * a * h * X + c),
             (f"{a}(x^2{term(b, 'x')}){sg(c)}", a * (X**2 + b * X) + c),
             (f"{a}(x^2{term(b, 'x')}+{m * m}{sg(-sub)}){sg(c)}", a * (X**2 + b * X + m * m - sub) + c),
             (f"{a}(x{sg(m)})^2{sg(-out)}{sg(c)}", a * (X + m) ** 2 - out + c),
             (f"{a}(x{sg(m)})^2{sg(last)}", a * (X + m) ** 2 + last)]
    names = ["Every step is correct."] + [f"The step from line {i} to line {i + 1} is wrong." for i in range(1, 5)]
    fine = ["The first and last lines are not equal: compare their values at $x=1$.",
            f"This step is correct: ${a}$ was factored out of both $x$-terms.",
            "This step is correct: the square of half the coefficient is added and then subtracted.",
            f"This step is correct: the subtracted number is multiplied by ${a}$ when it leaves the bracket.",
            "This step is correct: it only combines the two constants."]
    why = ["Each line equals the previous one for every $x$.",
           f"Factoring ${a}$ out of ${2 * a * h}x$ leaves ${2 * h}x$, not ${b}x$.",
           f"The number added is ${m * m}$, so ${m * m}$ must be subtracted. The line does not do this.",
           f"The subtracted ${m * m}$ is inside a bracket multiplied by ${a}$, so it becomes ${a * m * m}$ outside.",
           f"The constants combine to ${-out}{sg(c)}={c - out}$, not ${last}$."]
    order = [bad] + [i for i in range(5) if i != bad]

    def check():
        broken = [i for i in range(1, 5) if any(lines[i - 1][1].subs(X, v) != lines[i][1].subs(X, v) for v in PROBES)]
        return [broken == ([i] if i else []) for i in order]
    shown = "\n\n".join(f"Line {i}: ${s}$" for i, (s, _) in enumerate(lines, 1))
    return Q(
        stem="A student completes the square. Each line is meant to equal the line before it for every real $x$. "
             f"At most one step is wrong. Which statement is true?\n\n{shown}",
        answer=names[bad],
        distractors=[(names[i], "algebra" if i else "misread", fine[i]) for i in order[1:]],
        solution=["Compare each line with the one before it, for example by expanding both.", why[bad], names[bad]],
        idea="Completing the square only rewrites an expression, so every line must have the same value at every $x$.",
        hints=["Expand each line, or test a simple value such as $x=1$ in neighbouring lines.",
               "Watch the leading coefficient: what does it multiply?"],
        check=check)


@family("repair.root_of_square", ["pre-algebra"], 0, "counterexample", 45, "The square root of a square")
def root_of_square(rng):
    a = nz(rng, -5, 5)
    bad = a - rng.randint(1, 4)
    good = [a] + sorted(rng.sample(range(a + 1, a + 9), 3))
    vals = [bad, *good]

    def check():
        return [math.isqrt(v * v - 2 * a * v + a * a) != v - a for v in vals]
    return Q(
        stem=f"A student claims that $\\sqrt{{x^2{term(-2 * a, 'x')}+{a * a}}}=x{sg(-a)}$ for every real $x$. "
             "Which value of $x$ shows that the claim is false?",
        answer=f"$x={bad}$",
        distractors=[(f"$x={a}$", "concept", "Both sides are $0$ here, so this value does not contradict the claim.")]
        + [(f"$x={v}$", "sign", f"Both sides equal ${v - a}$ here, so this value agrees with the claim.") for v in good[1:]],
        solution=[f"The expression under the root is $(x{sg(-a)})^2$, so the left side is $|x{sg(-a)}|$.",
                  f"The claim fails exactly when $x{sg(-a)}<0$, that is $x<{a}$.",
                  f"At $x={bad}$ the left side is ${a - bad}$ and the right side is ${bad - a}$. The answer is $x={bad}$."],
        idea=r"$\sqrt{A^2}=|A|$, not $A$. The two agree only when $A\ge0$.",
        hints=["Write the expression under the root as a perfect square.", "A square root is never negative. Can the right side be negative?"],
        check=check)


@family("repair.circle_condition", ["pre-algebra"], 1, "reverse", 75, "When does the equation give a real circle?")
def circle_condition(rng):
    h, k = nz(rng, -4, 4), nz(rng, -4, 4)
    s = h * h + k * k
    opts = [f"$d<{s}$", f"$d>{s}$", f"$d\\le {s}$", f"$d<-{s}$", f"$d<{4 * s}$"]
    rules = [lambda d: d < s, lambda d: d > s, lambda d: d <= s, lambda d: d < -s, lambda d: d < 4 * s]

    def check():
        # The left side is positive far away, so its zero set is a circle of positive radius
        # exactly when the left side is negative somewhere. Search a grid for such a point.
        low = min(x * x + y * y - 2 * h * x - 2 * k * y for x in range(-9, 10) for y in range(-9, 10))
        ds = [sp.Rational(n, 2) for n in range(-10 * s, 10 * s + 1)]
        return [all(rule(d) == (low + d < 0) for d in ds) for rule in rules]
    return Q(
        stem=f"For which real numbers $d$ is $x^2+y^2{term(-2 * h, 'x')}{term(-2 * k, 'y')}+d=0$ the equation of a circle with positive radius?",
        answer=opts[0],
        distractors=[(opts[1], "sign", "The inequality is reversed: a large $d$ makes the squared radius negative."),
                     (opts[2], "concept", "At the boundary value the squared radius is $0$, which gives one point, not a circle."),
                     (opts[3], "sign", "A sign was lost when the constants were moved to the right side."),
                     (opts[4], "algebra", "The linear coefficients were squared without halving them first.")],
        solution=[f"Complete both squares: $(x{sg(-h)})^2+(y{sg(-k)})^2={s}-d$.",
                  f"The right side is the squared radius, so it must be positive: ${s}-d>0$.", f"Therefore {opts[0]}."],
        idea="After completing the square, the constant on the right is the squared radius. It must be positive.",
        hints=["Complete the square in $x$ and in $y$, and keep $d$ as a letter.", "What must be true about the squared radius?"],
        check=check)


# ---------------------------------------------------------------- pre-trig

@family("repair.exact_point", ["pre-trig"], 0, "compute", 60, "Exact sine and cosine from the unit circle")
def exact_point(rng):
    n = rng.choice([4, 5, 7, 8, 10, 11, -1, -2, -4, -5])  # angle n*pi/6 in quadrant 2, 3 or 4, never on an axis
    r = rng.choice([2, 4, 6, 8, 10])
    th = n * PI / 6
    x, y = r * sp.cos(th), r * sp.sin(th)
    sx, sy = sp.sign(x), sp.sign(y)
    quadrant = {(1, 1): 1, (-1, 1): 2, (-1, -1): 3, (1, -1): 4}[(int(sx), int(sy))]
    ax, ay = abs(x), abs(y)
    wrong = []
    for px, py in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        if (px, py) != (sx, sy):
            q = {(1, 1): 1, (-1, 1): 2, (-1, -1): 3, (1, -1): 4}[(px, py)]
            wrong.append((sp.Tuple(px * ax, py * ay), "sign",
                          f"The signs place the point in quadrant {q}, but the angle points into quadrant {quadrant}."))
    wrong.append((sp.Tuple(sx * ay, sy * ax), "formula", "The sine and cosine values of the reference angle were exchanged."))
    ref = sp.acos(ax / r)

    def check():  # repeated rotation by pi/6 as exact complex multiplication, no trig functions
        w = sp.expand(r * (sp.sqrt(3) / 2 + sp.I / 2) ** (n % 12))
        return sp.Tuple(*w.as_real_imag())
    return Q(
        stem=f"A point has polar coordinates $r={r}$ and $\\theta={tex(th)}$. Find its Cartesian coordinates $(x,y)$ in exact form.",
        answer=sp.Tuple(x, y),
        distractors=wrong,
        solution=[f"Use $x=r\\cos\\theta$ and $y=r\\sin\\theta$. The angle lies in quadrant {quadrant} with reference angle ${tex(ref)}$.",
                  f"$\\cos\\theta={tex(sp.cos(th))}$ and $\\sin\\theta={tex(sp.sin(th))}$.",
                  f"Multiply by ${r}$: $(x,y)={tex(sp.Tuple(x, y))}$."],
        idea="The reference angle gives the size of sine and cosine. The quadrant gives their signs.",
        hints=["In which quadrant does the angle end?", "Find the reference angle, then attach the correct signs."],
        check=check)


@family("repair.trig_solve", ["pre-trig"], 1, "compute", 75, "All angles with a given sine or cosine")
def trig_solve(rng):
    fn, sign = rng.choice(["sin", "cos"]), rng.choice([1, -1])
    size = rng.choice([sp.Rational(1, 2), sp.sqrt(3) / 2])
    f = {"sin": sp.sin, "cos": sp.cos}[fn]
    word = {"sin": "sine", "cos": "cosine"}[fn]
    ref = sp.asin(size) if fn == "sin" else sp.acos(size)
    pairs = {("sin", 1): (1, 2), ("sin", -1): (3, 4), ("cos", 1): (1, 4), ("cos", -1): (2, 3)}
    true = pairs[(fn, sign)]

    def angles(pair, al):
        at = {1: al, 2: PI - al, 3: PI + al, 4: 2 * PI - al}
        return sp.Tuple(*(at[q] for q in pair))
    wrong = []
    for pair in pairs.values():
        if pair != true:
            out = [q for q in pair if q not in true]
            place = f"quadrant {out[0]}" if len(out) == 1 else f"quadrants {out[0]} and {out[1]}"
            wrong.append((angles(pair, ref), "sign", f"In {place} the {word} has the opposite sign."))
    wrong.append((angles(true, PI / 2 - ref), "formula", "This uses the reference angle that belongs to the other function (sine and cosine exchanged)."))
    answer = angles(true, ref)
    rhs = sign * 2 * size

    def check():  # scan [0, 2 pi) for sign changes and refine each root numerically
        g = lambda v: 2 * getattr(math, fn)(v) - float(rhs)
        grid = [0.01 + i * 2 * math.pi / 200 for i in range(200)]
        return sp.Tuple(*(brentq(g, p, q, xtol=1e-13) for p, q in zip(grid, grid[1:]) if g(p) * g(q) < 0))
    return Q(
        stem=f"Find all solutions of $2\\{fn}\\theta={tex(rhs)}$ with $0\\le\\theta<2\\pi$. Give them as $(\\theta_1,\\theta_2)$ with $\\theta_1<\\theta_2$.",
        answer=answer,
        distractors=wrong,
        solution=[f"$\\{fn}\\theta={tex(sign * size)}$, so the reference angle is ${tex(ref)}$.",
                  f"The {word} is {'positive' if sign > 0 else 'negative'} in quadrants {true[0]} and {true[1]}.",
                  f"The solutions are $(\\theta_1,\\theta_2)={tex(answer)}$."],
        idea="Find the reference angle from the size of the value, then use the sign to choose the two quadrants.",
        hints=["First ignore the sign and find the reference angle.", f"In which two quadrants does the {word} have the required sign?"],
        check=check)


@family("repair.power_identity", ["pre-trig"], 0, "equivalent", 45, "Power-reduction identities")
def power_identity(rng):
    fn, k, c = rng.choice(["sin", "cos"]), rng.randint(1, 4), rng.choice([1, 2, 3, 4, 5])
    s = -1 if fn == "sin" else 1
    A = 2 * c
    op, no = ("-", "+") if s < 0 else ("+", "-")
    ang, dbl = f"{lead(k)}t", f"{2 * k}t"
    co = lead(c)
    opts = [f"${c}{op}{co}\\cos {dbl}$", f"${c}{no}{co}\\cos {dbl}$", f"${c}{op}{co}\\cos {ang}$",
            f"${A}{op}{A}\\cos {dbl}$", f"${c}{op}{co}\\sin {dbl}$"]
    fs = [lambda t: c + s * c * math.cos(2 * k * t), lambda t: c - s * c * math.cos(2 * k * t),
          lambda t: c + s * c * math.cos(k * t), lambda t: A + s * A * math.cos(2 * k * t),
          lambda t: c + s * c * math.sin(2 * k * t)]

    def check():
        target = lambda t: A * getattr(math, fn)(k * t) ** 2
        return [all(abs(f(t) - target(t)) < 1e-9 for t in (0.0, 0.31, 0.77, 1.3, 2.9)) for f in fs]
    at0 = 0 if fn == "sin" else A
    return Q(
        stem=f"Which expression equals ${A}\\{fn}^2({ang})$ for every real $t$?",
        answer=opts[0],
        distractors=[(opts[1], "sign", "This is the identity for the other function: the sign in front of the cosine is reversed."),
                     (opts[2], "formula", "The angle was not doubled."),
                     (opts[3], "formula", r"The factor $\tfrac12$ in the power-reduction identity is missing."),
                     (opts[4], "formula", "The identity contains the cosine of the double angle, not the sine.")],
        solution=[f"The identity is $\\{fn}^2 a=\\tfrac12(1{op}\\cos 2a)$, with $a={ang}$.",
                  f"Multiply by ${A}$: ${A}\\{fn}^2({ang})={co}(1{op}\\cos {dbl})$.",
                  f"At $t=0$ both sides are ${at0}$, as expected. The answer is {opts[0]}."],
        idea=r"$\sin^2a=\tfrac12(1-\cos2a)$ and $\cos^2a=\tfrac12(1+\cos2a)$. Test $a=0$ to recall the sign.",
        hints=[r"Start from $\cos 2a=\cos^2a-\sin^2a$ and $\sin^2a+\cos^2a=1$.", "Test your choice at $t=0$ and at one other angle."],
        check=check)


@family("repair.root_sign", ["pre-trig", "pre-algebra"], 1, "sign-orientation", 60, "Sign of a trigonometric square root")
def root_sign(rng):
    a = rng.randint(2, 7)
    inside, result = rng.choice([("sin", "cos"), ("cos", "sin")])
    q = rng.randint(1, 4)
    lo, hi = (q - 1) * PI / 2, q * PI / 2
    pos = q in ((1, 4) if result == "cos" else (1, 2))
    sign = 1 if pos else -1

    def text(s, f):
        return f"${'' if s > 0 else '-'}{a}\\{f} t$"
    opts = [text(sign, result), text(-sign, result), text(1, inside), text(-1, inside), f"${a}-{a}\\{inside} t$"]
    F = {"sin": math.sin, "cos": math.cos}
    fs = [lambda t: sign * a * F[result](t), lambda t: -sign * a * F[result](t), lambda t: a * F[inside](t),
          lambda t: -a * F[inside](t), lambda t: a - a * F[inside](t)]

    def check():
        pts = [float(lo) + j * math.pi / 16 for j in range(1, 8)]
        return [all(abs(math.sqrt(a * a - a * a * F[inside](t) ** 2) - f(t)) < 1e-9 for t in pts) for f in fs]
    word = {"sin": "sine", "cos": "cosine"}[result]
    return Q(
        stem=f"Simplify $\\sqrt{{{a * a}-{a * a}\\{inside}^2 t}}$ for ${tex(lo)}<t<{tex(hi)}$.",
        answer=opts[0],
        distractors=[(opts[1], "sign", f"On this interval this expression is negative, because the {word} is {'positive' if pos else 'negative'} there."),
                     (opts[2], "formula", f"The identity turns $1-\\{inside}^2t$ into $\\{result}^2t$, not into $\\{inside}^2t$."),
                     (opts[3], "formula", f"The function under the root must change from $\\{inside}$ to $\\{result}$."),
                     (opts[4], "algebra", "The square root was taken term by term, which is not allowed for a difference.")],
        solution=[f"${a * a}-{a * a}\\{inside}^2t={a * a}\\{result}^2t$, so the root is ${a}|\\{result} t|$.",
                  f"For ${tex(lo)}<t<{tex(hi)}$ the {word} is {'positive' if pos else 'negative'}.",
                  f"Therefore the expression equals {opts[0]}."],
        idea="A square root of a square is an absolute value. The interval decides which sign to use.",
        hints=[r"Factor out the constant and use $\sin^2t+\cos^2t=1$.", "The result of a square root cannot be negative. What does the interval tell you?"],
        check=check)


# ---------------------------------------------------------------- pre-integration

@family("repair.power_reduction_integral", ["pre-integration", "pre-trig"], 1, "compute", 120, "Integral of a squared sine or cosine")
def power_reduction_integral(rng):
    while True:
        fn, k = rng.choice(["sin", "cos"]), rng.randint(1, 4)
        A, m = k * rng.choice([2, 4, 8]), rng.choice([1, 3])
        s = -1 if fn == "sin" else 1
        b = m * PI / (4 * k)
        end = s * sp.sin(2 * k * b)
        f = {"sin": sp.sin, "cos": sp.cos}[fn]
        opts = [A * (b / 2 + end / (4 * k)), A * (b / 2 - end / (4 * k)), A * (b / 2 + end / 2),
                A * (b + end / (2 * k)), A * (f(k * b) ** 3 - f(0) ** 3) / 3]
        opts = [sp.expand(o) for o in opts]
        if distinct(opts):
            break
    ang, op = f"{lead(k)}t", "-" if s < 0 else "+"
    return Q(
        stem=f"Evaluate $\\displaystyle\\int_0^{{{tex(b)}}}{A}\\{fn}^2({ang})\\,dt$.",
        answer=opts[0],
        distractors=[(opts[1], "sign", "The sign in the power-reduction identity is the one for the other function."),
                     (opts[2], "calculation", f"The factor $\\tfrac1{{{2 * k}}}$ from integrating $\\cos {2 * k}t$ is missing."),
                     (opts[3], "formula", r"The factor $\tfrac12$ in the power-reduction identity is missing."),
                     (opts[4], "concept", "The power rule was applied to a trigonometric function as if it were the variable.")],
        solution=[f"${A}\\{fn}^2({ang})={lead(A // 2)}(1{op}\\cos {2 * k}t)$.",
                  f"An antiderivative is ${lead(A // 2)}\\left(t{op}\\tfrac1{{{2 * k}}}\\sin {2 * k}t\\right)$.",
                  f"At the upper limit $\\sin({tex(2 * k * b)})={tex(sp.sin(2 * k * b))}$, and at $0$ the antiderivative is $0$.",
                  f"The value is ${tex(opts[0])}$."],
        idea="Reduce the even power first with the double-angle identity. Then each term is easy to integrate.",
        hints=["Rewrite the square with a double angle before integrating.", "What factor appears when you integrate a cosine whose angle has a coefficient?"],
        check=lambda: sp.Float(str(mp.quad(lambda t: A * getattr(mp, fn)(k * t) ** 2, [0, mp.mpf(m) * mp.pi / (4 * k)]))))


@family("repair.sub_limits", ["pre-integration"], 1, "substitution", 60, "Change the limits with the variable")
def sub_limits(rng):
    half = r"\frac12"
    while True:  # some constants make two integrals equal by accident, for example 1/u with c = ab
        c, a = rng.randint(1, 6), rng.randint(1, 2)
        b = a + rng.randint(1, 2)
        shape, inner, F = rng.choice([
            (r"x\sqrt{@}", r"\sqrt u", math.sqrt), (r"x(@)^3", "u^3", lambda u: u**3),
            (r"\frac{x}{@}", r"\frac1u", lambda u: 1 / u), (r"\frac{x}{(@)^2}", r"\frac1{u^2}", lambda u: 1 / u**2)])
        lo, hi = a * a + c, b * b + c
        data = [(half, 0.5, lo, hi), (half, 0.5, a, b), ("", 1, lo, hi), ("2", 2, lo, hi), (half, 0.5, a * a, b * b)]
        if distinct([w * quad(F, p, q)[0] for _, w, p, q in data]):
            break
    opts = [f"$\\displaystyle {co}\\int_{{{p}}}^{{{q}}}{inner}\\,du$" for co, _, p, q in data]

    def check():
        target = quad(lambda x: x * F(x * x + c), a, b)[0]
        return [abs(w * quad(F, p, q)[0] - target) < 1e-8 * max(1, abs(target)) for _, w, p, q in data]
    return Q(
        stem=f"The substitution $u=x^2+{c}$ is used in $\\displaystyle\\int_{{{a}}}^{{{b}}}{shape.replace('@', f'x^2+{c}')}\\,dx$. Which integral is the result?",
        answer=opts[0],
        distractors=[(opts[1], "concept", "The limits are still the values of $x$; they must be changed to values of $u$."),
                     (opts[2], "calculation", r"Since $du=2x\,dx$, the factor $\tfrac12$ is missing."),
                     (opts[3], "algebra", r"From $du=2x\,dx$ we get $x\,dx=\tfrac12du$, not $2\,du$."),
                     (opts[4], "calculation", f"The limits were squared, but the constant ${c}$ was not added.")],
        solution=[r"$du=2x\,dx$, so $x\,dx=\tfrac12\,du$.",
                  f"When $x={a}$, $u={lo}$. When $x={b}$, $u={hi}$.", f"The result is {opts[0]}."],
        idea="A substitution changes three things: the integrand, the differential and the limits.",
        hints=["Compute $du$ and solve for the part that appears in the integral.", "What is $u$ at each end of the $x$-interval?"],
        check=check)


@family("repair.sub_radial", ["pre-integration"], 1, "compute", 100, "Radial integral by substitution")
def sub_radial(rng):
    a, c, h = rng.choice([(3, 4, 5), (4, 3, 5), (6, 8, 10), (8, 6, 10), (5, 12, 13), (12, 5, 13)])  # a^2+c^2=h^2
    plus = rng.random() < 0.5
    base = sp.Integer(h**3 - c**3)
    const, op = (c * c, "+") if plus else (h * h, "-")
    root = f"r^2+{const}" if plus else f"{const}-r^2"
    last = (sp.Rational(h**3, 3), "calculation", "The lower limit was ignored: the antiderivative is not zero at $r=0$.") if plus else \
        (-base / 3, "sign", r"The minus sign in $du=-2r\,dr$ was lost.")
    wrong = [(2 * base / 3, "calculation", r"The factor $\tfrac12$ from $du$ was forgotten."),
             (base / 2, "calculation", r"The result was not divided by the new exponent $\tfrac32$."),
             (base, "algebra", r"The factor $\tfrac12\cdot\tfrac23=\tfrac13$ was left out."), last]
    first, second = (c * c, h * h) if plus else (h * h, c * c)
    sgn = "" if plus else "-"
    return Q(
        stem=f"Evaluate $\\displaystyle\\int_0^{{{a}}} r\\sqrt{{{root}}}\\,dr$.",
        answer=base / 3,
        distractors=wrong,
        solution=[f"Let $u={root}$. Then $du={sgn}2r\\,dr$, so $r\\,dr={sgn}\\tfrac12\\,du$.",
                  f"The limits become $u={first}$ and $u={second}$: $\\displaystyle {sgn}\\tfrac12\\int_{{{first}}}^{{{second}}}\\sqrt u\\,du={sgn}\\tfrac13\\left[u^{{3/2}}\\right]_{{{first}}}^{{{second}}}$.",
                  f"This equals $\\tfrac13({h}^3-{c}^3)={tex(base / 3)}$."],
        idea="The factor $r$ is what makes this substitution work. The same integral appears in polar and cylindrical coordinates.",
        hints=["Let $u$ be the expression under the root.", "Keep track of the constant in $du$ and change both limits."],
        check=lambda: sp.Float(quad(lambda r: r * math.sqrt(max(0.0, const + (r * r if plus else -r * r))), 0, a, epsabs=1e-11, epsrel=1e-12)[0]))


@family("repair.parts_exponential", ["pre-integration"], 1, "compute", 120, "Integration by parts with limits")
def parts_exponential(rng):
    while True:
        k, L, p = rng.choice([-3, -2, -1, 2, 3]), rng.randint(1, 2), rng.choice([1, 2, 3, 4, 6, 9])
        E = sp.exp(k * L)
        A, B = L * E / k, (E - 1) / sp.Integer(k * k)
        opts = [p * (A - B), p * (A + B), p * (A - E / sp.Integer(k * k)), p * (L * E - (E - 1)), p * sp.Rational(L * L, 2) * (E - 1) / k]
        opts = [sp.expand(o) for o in opts]
        if distinct(opts):
            break
    ex = f"e^{{{lead(k)}x}}"
    frac = f"\\tfrac1{{{k}}}" if k > 0 else ("-" if k == -1 else f"-\\tfrac1{{{-k}}}")
    du = "dx" if p == 1 else f"{p}\\,dx"
    return Q(
        stem=f"Evaluate $\\displaystyle\\int_0^{{{L}}}{lead(p)}x{ex}\\,dx$.",
        answer=opts[0],
        distractors=[(opts[1], "sign", r"The formula is $uv-\int v\,du$; here the second part was added."),
                     (opts[2], "calculation", "The remaining exponential integral was not evaluated at the lower limit $0$."),
                     (opts[3], "calculation", f"Each integration of ${ex}$ must divide by ${k}$, and this was forgotten."),
                     (opts[4], "concept", "The two factors were integrated separately, but the integral of a product is not a product of integrals.")],
        solution=[f"Let $u={lead(p)}x$ and $dv={ex}\\,dx$. Then $du={du}$ and $v={frac}{ex}$.",
                  f"The boundary term is $\\left[uv\\right]_0^{{{L}}}={tex(sp.expand(p * A))}$.",
                  f"The remaining integral is $\\displaystyle\\int_0^{{{L}}}v\\,du={tex(sp.expand(p * B))}$.",
                  f"Subtracting gives ${tex(opts[0])}$."],
        idea=r"Choose $u$ so that it becomes simpler when differentiated. Then use $\int u\,dv=uv-\int v\,du$ with limits on both parts.",
        hints=["Which factor becomes simpler when you differentiate it?", "Evaluate both parts at both limits, including $0$."],
        check=lambda: sp.Float(str(mp.quad(lambda x: p * x * mp.exp(k * x), [0, L]))))


@family("repair.symmetry_zero", ["pre-integration", "pre-trig"], 1, "concept", 60, "Which integral vanishes by symmetry?")
def symmetry_zero(rng):
    a = rng.choice([sp.Integer(1), sp.Integer(2), PI / 2, PI])
    odd = rng.choice([(r"x^2\sin x", X**2 * sp.sin(X)), (r"x\cos x", X * sp.cos(X)), (r"x^3\cos x", X**3 * sp.cos(X)), (r"\sin^3 x", sp.sin(X) ** 3)])
    even = rng.choice([(r"x\sin x", X * sp.sin(X)), (r"x^3\sin x", X**3 * sp.sin(X))])
    square = rng.choice([(r"\sin^2 x", sp.sin(X) ** 2), (r"x^2\cos^2 x", X**2 * sp.cos(X) ** 2)])
    mixed = rng.choice([("(x^3+x^2)", X**3 + X**2), ("(x^3+1)", X**3 + 1), ("(x+x^4)", X + X**4)])
    half = rng.choice([("x^3", X**3), (r"\sin x", sp.sin(X)), ("x^5", X**5)])
    data = [(odd, -a), (even, -a), (square, -a), (mixed, -a), (half, sp.Integer(0))]
    opts = [f"$\\displaystyle\\int_{{{tex(lo)}}}^{{{tex(a)}}}{s}\\,dx$" for (s, _), lo in data]

    names = [f"${s}$" for (s, _), _ in data]
    rng.shuffle(names)

    def check():
        return [abs(quad(sp.lambdify(X, e, "math"), float(lo), float(a))[0]) < 1e-9 for (_, e), lo in data]
    return Q(
        stem=f"The functions {', '.join(names[:4])} and {names[4]} are integrated over the intervals shown in the options, "
             f"each ending at $x={tex(a)}$. Exactly one of the integrals is equal to $0$. Which one?",
        answer=opts[0],
        distractors=[(opts[1], "concept", "A product of two odd functions is even, so the two halves add instead of cancelling."),
                     (opts[2], "sign", "The integrand is a square, so it is never negative and nothing can cancel."),
                     (opts[3], "concept", "Only the odd term cancels; the even term still contributes."),
                     (opts[4], "region", "The integrand is odd, but the interval is not symmetric about $0$.")],
        solution=[f"Replace $x$ by $-x$ in ${odd[0]}$: the sign changes, so the function is odd.",
                  f"The interval $[{tex(-a)},{tex(a)}]$ is symmetric about $0$, so the two halves cancel.",
                  f"The integral equal to $0$ is {opts[0]}."],
        idea="An odd function integrated over an interval symmetric about $0$ gives $0$. Both conditions are needed.",
        hints=["Decide whether each integrand is odd, even or neither.", "Then check the interval as well."],
        check=check)


# Each entry: latex of u, u, constant multiple of du/dx, allowed outer functions.
INNER = [("x^2", X**2, X, "ecr"), ("x^3", X**3, X**2, "ecr"), (r"\sin x", sp.sin(X), sp.cos(X), "ecr"), (r"\ln x", sp.log(X), 1 / X, "cr")]
OUTER = {"e": ("e^u", sp.exp), "c": (r"\cos u", sp.cos), "r": (r"\frac{1}{1+u^2}", lambda u: 1 / (1 + u**2))}


@family("repair.ready_substitution", ["pre-integration"], 1, "concept", 75, "Recognise the derivative of the inside function")
def ready_substitution(rng):
    name, g, dg, allowed = rng.choice(INNER)
    outer, F = OUTER[rng.choice(allowed)]
    fs = [dg * F(g), F(g), g * F(g), F(g) / dg, dg * F(X)]
    opts = [f"$\\displaystyle\\int {sp.latex(f, ln_notation=True)}\\,dx$" for f in fs]

    def check():
        # The integral becomes c * int F(u) du exactly when integrand / (F(u) u') is a constant.
        base = sp.lambdify(X, F(g) * sp.diff(g, X), "math")
        res = []
        for f in fs:
            fn = sp.lambdify(X, f, "math")
            ratios = [fn(v) / base(v) for v in (0.2, 0.45, 0.7, 0.95)]
            res.append(max(ratios) - min(ratios) < 1e-9)
        return res
    dtex = sp.latex(sp.diff(g, X), ln_notation=True)
    return Q(
        stem=f"Take $0<x<1$ and let $u={name}$. Which integral becomes $\\displaystyle c\\int {outer}\\,du$ for some nonzero constant $c$?",
        answer=opts[0],
        distractors=[(opts[1], "concept", "The derivative of the inside function is missing, so $du$ cannot be formed with a constant factor."),
                     (opts[2], "concept", "The extra factor is $u$ itself, not the derivative of $u$."),
                     (opts[3], "algebra", "The derivative of $u$ must multiply the outer function, not divide it."),
                     (opts[4], "misread", "The derivative is present, but the outer function contains $x$ instead of $u$.")],
        solution=[f"$du={dtex}\\,dx$.",
                  f"The integrand must be a constant times ${outer}$, written with $u={name}$, times this derivative.",
                  f"Only this integral has that form: {opts[0]}."],
        idea="A substitution is ready when the integrand is a function of $u$ times a constant multiple of $du/dx$.",
        hints=["Compute $du/dx$ first.", "Look for the outer function of $u$ multiplied by that derivative, up to a constant."],
        check=check)


@family("repair.ftc_singularity", ["pre-integration"], 1, "invalid-use", 75, "Fundamental Theorem across a singularity")
def ftc_singularity(rng):
    c = rng.randint(-2, 3)
    m, n = rng.choice([(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 2)])
    a, b = c - m, c + n
    V = -sp.Rational(1, n) - sp.Rational(1, m)
    den = f"(x{sg(-c)})" if c else "x"
    anti = f"-\\frac{{1}}{{{den.strip('()')}}}"
    opts = [f"The integrand is unbounded at $x={c}$, so the Fundamental Theorem cannot be used on $[{a},{b}]$.",
            f"The function ${anti}$ is not an antiderivative of the integrand for $x\\ne {c}$.",
            f"The limits were used in the wrong order. The integral equals ${tex(-V)}$.",
            f"The limits were inserted with an arithmetic mistake, so the difference is not ${tex(V)}$.",
            f"Nothing is wrong. The integral equals ${tex(V)}$."]

    def check():
        f, F = 1 / (X - c) ** 2, -1 / (X - c)
        blow = any(a <= s <= b for s in sp.solveset(1 / f, X, sp.S.Reals))
        bad_anti = any(abs(mp.diff(sp.lambdify(X, F), v) - 1 / (v - c) ** 2) > 1e-6 for v in (a + 0.25, b - 0.25, b + 1.5))
        # True value: remove a gap of width e around x = c, then let e shrink to 0.
        e = sp.symbols("e", positive=True)
        value = sp.limit(sp.integrate(f, (X, b - n + e, b)) + sp.integrate(f, (X, a, a + m - e)), e, 0, "+")
        return [blow and value == sp.oo, bad_anti, value == -V, F.subs(X, b) - F.subs(X, a) != V, value == V]
    return Q(
        stem=f"A student writes $\\displaystyle\\int_{{{a}}}^{{{b}}}\\frac{{1}}{{{den}^2}}\\,dx=\\left[{anti}\\right]_{{{a}}}^{{{b}}}={tex(V)}$. Which statement about this work is correct?",
        answer=opts[0],
        distractors=[(opts[1], "calculation", f"Differentiating ${anti}$ gives the integrand wherever $x\\ne {c}$."),
                     (opts[2], "sign", "Changing the sign gives a positive number, but the integral still diverges."),
                     (opts[3], "calculation", "The subtraction is correct; the problem is that the theorem does not apply."),
                     (opts[4], "theorem", "The integrand is positive, so a negative value is impossible.")],
        solution=[f"The integrand is positive, so the negative value ${tex(V)}$ cannot be right.",
                  f"The integrand is not defined at $x={c}$, which lies inside $[{a},{b}]$, and it grows without bound there.",
                  "The Fundamental Theorem needs a continuous integrand on the whole interval. Here the improper integral diverges.", opts[0]],
        idea="Before using an antiderivative, check that the integrand is continuous on the whole interval.",
        hints=["Can the integral of a positive function be negative?", "Check the conditions of the theorem on the whole interval."],
        check=check)


@family("repair.parts_missing_info", ["pre-integration"], 1, "missing-info", 90, "What integration by parts still needs")
def parts_missing_info(rng):
    a, p, n = rng.randint(1, 5), nz(rng, -6, 9), rng.choice([1, 2])
    xn = "x" if n == 1 else "x^2"
    I = f"\\int_0^{{{a}}}"
    plain, moment = f"The value of $\\displaystyle {I} f(x)\\,dx$", f"The value of $\\displaystyle {I} xf(x)\\,dx$"
    need, other = (plain, moment) if n == 1 else (moment, plain)
    opts = [need, other, "The value of $f(0)$", f"The value of $f'({a})$", f"The value of $\\displaystyle {I} f'(x)\\,dx$"]

    def check():
        # On polynomials of degree at most 6 each quantity is a row vector. The target is determined
        # exactly when it is a combination of the known row f(a) and the row of the option.
        A, basis = sp.Integer(a), [X**j for j in range(7)]
        row = lambda fun: [fun(q) for q in basis]
        integral = lambda e: sp.integrate(e, (X, 0, A))
        known, target = row(lambda q: q.subs(X, A)), row(lambda q: integral(X**n * sp.diff(q, X)))
        rows = [row(lambda q: integral(X ** (n - 1) * q)), row(lambda q: integral(X ** (2 - n) * q)), row(lambda q: q.subs(X, 0)),
                row(lambda q: sp.diff(q, X).subs(X, A)), row(lambda q: integral(sp.diff(q, X)))]
        return [sp.Matrix([known, r]).rank() == sp.Matrix([known, r, target]).rank() for r in rows]
    rest = f"{I} f(x)\\,dx" if n == 1 else f"2{I} xf(x)\\,dx"
    return Q(
        stem=f"The function $f$ has a continuous derivative on $[0,{a}]$ and $f({a})={p}$. Which one extra piece of information is enough to find $\\displaystyle {I} {xn}f'(x)\\,dx$?",
        answer=need,
        distractors=[(other, "calculation", f"Differentiating ${xn}$ gives a different power of $x$ in the remaining integral."),
                     (opts[2], "concept", f"The boundary term at $x=0$ is already zero because of the factor ${xn}$, so $f(0)$ does not help."),
                     (opts[3], "concept", "Integration by parts removes the derivative of $f$, so a single value of $f'$ is not useful."),
                     (opts[4], "concept", f"This only gives $f({a})-f(0)$; the factor ${xn}$ cannot be taken out of the integral.")],
        solution=[f"Integrate by parts with $u={xn}$ and $dv=f'(x)\\,dx$: $\\displaystyle {I} {xn}f'(x)\\,dx=\\left[{xn}f(x)\\right]_0^{{{a}}}-{rest}$.",
                  f"The boundary term is ${a**n}\\cdot({p})={a**n * p}$, which is known.", f"The missing piece is: {need[0].lower() + need[1:]}."],
        idea=r"Integration by parts moves the derivative from one factor to the other. The boundary term uses only the values of $f$ at the ends.",
        hints=["Move the derivative away from $f$.", "After integrating by parts, which quantity is still unknown?"],
        check=check)
