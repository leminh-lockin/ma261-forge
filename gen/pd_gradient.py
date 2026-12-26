"""Question families for gradients, directional derivatives, tangent planes, and linear approximation (MA 26100, Briggs 3e)."""
import math
import re
import mpmath as mp
import sympy as sp
from gen.core import Q, family, nz, tex, vec

x, y, z, t = sp.symbols("x y z t", real=True)

PYTH2 = [
    (3, 4, 5), (4, 3, 5),
    (5, 12, 13), (12, 5, 13),
    (8, 15, 17), (15, 8, 17),
]

PYTH2_ALL = PYTH2 + [(6, 8, 10), (8, 6, 10)]

PYTH3 = [
    (1, 2, 2, 3), (2, 1, 2, 3), (2, 2, 1, 3),
    (2, 3, 6, 7), (2, 6, 3, 7), (3, 2, 6, 7), (3, 6, 2, 7), (6, 2, 3, 7), (6, 3, 2, 7),
    (1, 4, 8, 9), (4, 1, 8, 9), (4, 8, 1, 9),
    (2, 4, 4, 6), (4, 2, 4, 6), (4, 4, 2, 6),
]


def _tex(e):
    """LaTeX formatting using Briggs notation (\\ln instead of \\log)."""
    return tex(e).replace(r"\log", r"\ln")


def _dec(r):
    """Exact terminating decimal string for a hand-friendly Rational."""
    r = sp.Rational(r)
    if r.q == 1:
        return str(r.p)
    return f"{r.p / r.q:.4f}".rstrip("0").rstrip(".")


def _all_distinct(vals):
    """Check that all computational options (numbers or sympy.Tuple) are pairwise distinct."""
    pts = []
    for v in vals:
        if isinstance(v, sp.Tuple):
            pts.append(tuple(float(sp.N(c, 20)) for c in v))
        else:
            pts.append((float(sp.N(v, 20)),))
    for i in range(len(pts)):
        for j in range(i):
            if len(pts[i]) == len(pts[j]) and all(
                abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))
                for a, b in zip(pts[i], pts[j])
            ):
                return False
    return True


def _all_distinct_str(opts):
    """Check that all string options are distinct ignoring whitespace."""
    return len({re.sub(r"\s+", "", o) for o in opts}) == len(opts)


def _fmt_plane(a, b, c, d):
    """Format Ax + By + Cz = D in reduced standard form with positive leading coefficient."""
    vals = [sp.Rational(v) for v in (a, b, c, d)]
    den = 1
    for v in vals:
        den = math.lcm(den, int(v.q))
    ints = [int(v * den) for v in vals]
    g = math.gcd(*(abs(v) for v in ints))
    if g > 1:
        ints = [v // g for v in ints]
    for v in ints[:3]:
        if v != 0:
            if v < 0:
                ints = [-u for u in ints]
            break
    lhs = sp.Integer(ints[0]) * x + sp.Integer(ints[1]) * y + sp.Integer(ints[2]) * z
    return rf"${_tex(lhs)} = {ints[3]}$"


def _mp_float(val):
    """Convert an mpmath mpf to a high-precision SymPy Float."""
    return sp.Float(mp.nstr(val, 25), 25)


def _mp_rat(val):
    """Convert an int or SymPy Rational to a high-precision mpmath mpf."""
    r = sp.Rational(val)
    return mp.mpf(int(r.p)) / mp.mpf(int(r.q))


# ---------------------------------------------------------------------------
# 1. Gradient (computational, Level 1, compute) - Steepest descent
# ---------------------------------------------------------------------------
@family("pd_gradient.steepest_descent_unit", ["gradient", "vector-ops"], 1, "compute", 75, "Unit direction of steepest descent")
def steepest_descent_unit(rng):
    while True:
        ax, ay, L = rng.choice(PYTH2)
        sx, sy = rng.choice((-1, 1)), rng.choice((-1, 1))
        gx, gy = sx * ax, sy * ay
        tmpl = rng.choice((0, 1, 2))
        domain_note = ""
        if tmpl == 0:
            x0, y0 = nz(rng, -2, 2), nz(rng, -2, 2)
            a, b = nz(rng, -2, 2), nz(rng, -2, 2)
            c, d = gx - 2 * a * x0, gy - 2 * b * y0
            expr = a * x**2 + b * y**2 + c * x + d * y
            f_mp = lambda u, v, a=a, b=b, c=c, d=d: a * u**2 + b * v**2 + c * u + d * v
        elif tmpl == 1:
            x0, y0 = nz(rng, -2, 2), nz(rng, -2, 2)
            p, q = nz(rng, -2, 2), nz(rng, -2, 2)
            r = gx - p * y0
            s = gy - p * x0 - 2 * q * y0
            expr = p * x * y + q * y**2 + r * x + s * y
            f_mp = lambda u, v, p=p, q=q, r=r, s=s: p * u * v + q * v**2 + r * u + s * v
        else:
            x0, y0 = 1, nz(rng, -2, 2)
            b = nz(rng, -2, 2)
            d = gy - 2 * b * y0
            expr = gx * sp.log(x) + b * y**2 + d * y
            domain_note = r" (for $x>0$)"
            f_mp = lambda u, v, gx=gx, b=b, d=d: gx * mp.log(u) + b * v**2 + d * v

        ans = sp.Tuple(sp.Rational(-gx, L), sp.Rational(-gy, L))
        w1 = sp.Tuple(sp.Rational(gx, L), sp.Rational(gy, L))
        w2 = sp.Tuple(sp.Integer(-gx), sp.Integer(-gy))
        w3 = sp.Tuple(sp.Rational(-gy, L), sp.Rational(gx, L))
        w4 = sp.Tuple(sp.Rational(-gx, L**2), sp.Rational(-gy, L**2))
        if _all_distinct([ans, w1, w2, w3, w4]):
            break

    def check():
        with mp.workdps(30):
            x0m, y0m = _mp_rat(x0), _mp_rat(y0)
            dfx = mp.diff(lambda u: f_mp(u, y0m), x0m)
            dfy = mp.diff(lambda v: f_mp(x0m, v), y0m)
            nrm = mp.hypot(dfx, dfy)
            return sp.Tuple(_mp_float(-dfx / nrm), _mp_float(-dfy / nrm))

    fx_expr = sp.diff(expr, x)
    fy_expr = sp.diff(expr, y)
    return Q(
        stem=rf"Find the unit vector in the direction of steepest decrease (steepest descent) of $f(x,y)={_tex(expr)}${domain_note} at the point $({x0},{y0})$.",
        answer=ans,
        distractors=[
            (w1, "sign", "This is the unit vector of steepest increase, not steepest decrease."),
            (w2, "formula", "The negative gradient was not divided by its length to make a unit vector."),
            (w3, "concept", "This unit vector is perpendicular to the gradient, so the rate of change is zero."),
            (w4, "calculation", "This divides by the squared length of the gradient instead of its length."),
        ],
        solution=[
            rf"Compute the gradient: $\nabla f(x,y)=\langle {_tex(fx_expr)},\, {_tex(fy_expr)}\rangle$.",
            rf"At $({x0},{y0})$, $\nabla f({x0},{y0})={vec((gx, gy))}$ with length $\lVert\nabla f({x0},{y0})\rVert=\sqrt{{({gx})^2+({gy})^2}}={L}$.",
            rf"The unit direction of steepest decrease is $-\nabla f({x0},{y0})/\lVert\nabla f({x0},{y0})\rVert={vec(ans)}$.",
        ],
        idea=r"The gradient $\nabla f$ points toward steepest increase, so $-\nabla f/\lVert\nabla f\rVert$ is the unit direction of steepest decrease.",
        hints=[
            r"Compute $\nabla f(x,y)=\langle f_x,f_y\rangle$ and evaluate it at the given point.",
            "Steepest decrease is opposite to steepest increase, and a unit vector must have length 1.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 2. Gradient (computational, Level 3, reverse) - Recover gradient from 2 directional derivatives
# ---------------------------------------------------------------------------
@family("pd_gradient.recover_from_directional", ["gradient", "directional"], 3, "reverse", 120, "Recover the gradient from two directional derivatives")
def recover_from_directional(rng):
    while True:
        mode = rng.choice((0, 1))
        if mode == 0:
            ax, ay, L1 = rng.choice([(3, 4, 5), (4, 3, 5)])
            v1 = (rng.choice((-1, 1)) * ax, rng.choice((-1, 1)) * ay)
            k = rng.choice((2, 3, 4))
            if rng.choice((0, 1)) == 0:
                v2, L2 = (rng.choice((-1, 1)) * k, 0), k
            else:
                v2, L2 = (0, rng.choice((-1, 1)) * k), k
            gx, gy = nz(rng, -8, 8), nz(rng, -8, 8)
        else:
            ax, ay, L1 = rng.choice([(3, 4, 5), (4, 3, 5)])
            s1, s2 = rng.choice((-1, 1)), rng.choice((-1, 1))
            v1 = (s1 * ax, s2 * ay)
            v2, L2 = (s1 * ax, -s2 * ay), 5
            gx, gy = 5 * nz(rng, -2, 2), 5 * nz(rng, -2, 2)

        det = v1[0] * v2[1] - v1[1] * v2[0]
        dot12 = v1[0] * v2[0] + v1[1] * v2[1]
        if det == 0 or dot12 == 0 or abs(gx) == abs(gy):
            continue

        d1_rat = sp.Rational(gx * v1[0] + gy * v1[1], L1)
        d2_rat = sp.Rational(gx * v2[0] + gy * v2[1], L2)
        if d1_rat.q != 1 or d2_rat.q != 1 or d1_rat == 0 or d2_rat == 0 or d1_rat == d2_rat:
            continue
        d1, d2 = int(d1_rat), int(d2_rat)

        u1 = (sp.Rational(v1[0], L1), sp.Rational(v1[1], L1))
        u2 = (sp.Rational(v2[0], L2), sp.Rational(v2[1], L2))

        ans = sp.Tuple(sp.Integer(gx), sp.Integer(gy))

        # Mistake 1: forgot to normalize v1, v2
        M_raw = sp.Matrix([[v1[0], v1[1]], [v2[0], v2[1]]])
        raw_sol = M_raw.LUsolve(sp.Matrix([d1, d2]))
        w1 = sp.Tuple(raw_sol[0], raw_sol[1])

        # Mistake 2: treated u1, u2 as orthonormal basis: d1*u1 + d2*u2
        w2 = sp.Tuple(d1 * u1[0] + d2 * u2[0], d1 * u1[1] + d2 * u2[1])

        # Mistake 3: swapped components of gradient
        w3 = sp.Tuple(sp.Integer(gy), sp.Integer(gx))

        # Mistake 4: paired d1 and d2 with the wrong directions
        M_unit = sp.Matrix([[u1[0], u1[1]], [u2[0], u2[1]]])
        swap_sol = M_unit.LUsolve(sp.Matrix([d2, d1]))
        w4 = sp.Tuple(swap_sol[0], swap_sol[1])

        if _all_distinct([ans, w1, w2, w3, w4]):
            break

    def check():
        with mp.workdps(30):
            n1 = mp.hypot(v1[0], v1[1])
            n2 = mp.hypot(v2[0], v2[1])
            U = mp.matrix([[v1[0] / n1, v1[1] / n1], [v2[0] / n2, v2[1] / n2]])
            rhs = mp.matrix([d1, d2])
            # Solve via normal equations (U^T U) g = U^T d, independent of direct elimination
            sol = mp.lu_solve(U.T * U, U.T * rhs)
            return sp.Tuple(_mp_float(sol[0]), _mp_float(sol[1]))

    x0, y0 = rng.randint(-3, 3), rng.randint(-3, 3)
    eq1 = _tex(u1[0] * sp.Symbol("f_x") + u1[1] * sp.Symbol("f_y"))
    eq2 = _tex(u2[0] * sp.Symbol("f_x") + u2[1] * sp.Symbol("f_y"))
    if mode == 1:
        solve_step = (
            rf"Add the two equations: ${_tex(2 * u1[0] * sp.Symbol('f_x'))}={d1 + d2}$, so $f_x={gx}$. "
            rf"Subtract the second from the first: ${_tex(2 * u1[1] * sp.Symbol('f_y'))}={d1 - d2}$, so $f_y={gy}$."
        )
    elif v2[1] == 0:
        solve_step = rf"The second equation gives $f_x={gx}$. Substitute it into the first equation to get $f_y={gy}$."
    else:
        solve_step = rf"The second equation gives $f_y={gy}$. Substitute it into the first equation to get $f_x={gx}$."
    return Q(
        stem=(
            rf"A differentiable function $f(x,y)$ at $P({x0},{y0})$ has directional derivative ${d1}$ "
            rf"in the direction of $\mathbf v_1={vec(v1)}$ and directional derivative ${d2}$ "
            rf"in the direction of $\mathbf v_2={vec(v2)}$. Find $\nabla f(P)$."
        ),
        answer=ans,
        distractors=[
            (w1, "formula", "The given direction vectors were used without normalizing them to unit vectors."),
            (w2, "concept", r"Using $D_{\mathbf u_1}f\,\mathbf u_1+D_{\mathbf u_2}f\,\mathbf u_2$ only works when the two unit vectors are perpendicular."),
            (w3, "algebra", "The $x$- and $y$-components of the gradient were swapped while solving the system."),
            (w4, "misread", "The two directional derivative values were paired with the wrong direction vectors."),
        ],
        solution=[
            rf"Normalize each direction vector: $\mathbf u_1=\mathbf v_1/{L1}={vec(u1)}$ and $\mathbf u_2=\mathbf v_2/{L2}={vec(u2)}$.",
            rf"Write $\nabla f(P)=\langle f_x,f_y\rangle$. From $D_{{\mathbf u}}f(P)=\nabla f(P)\cdot\mathbf u$, we get ${eq1}={d1}$ and ${eq2}={d2}$.",
            solve_step,
            rf"Therefore $\nabla f(P)={vec(ans)}$.",
        ],
        idea=r"Each directional derivative gives one linear equation $\nabla f(P)\cdot\mathbf u=D_{\mathbf u}f(P)$ using a unit vector $\mathbf u$. Two non-parallel directions determine $\nabla f(P)$ uniquely.",
        hints=[
            "Convert both direction vectors into unit vectors first.",
            r"Set $\nabla f(P)=\langle a,b\rangle$ and write two linear equations using $D_{\mathbf u}f(P)=\nabla f(P)\cdot\mathbf u$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 3. Gradient (conceptual, Level 2, sign-orientation) - Gradient vs level curves
# ---------------------------------------------------------------------------
@family("pd_gradient.level_curve_normal_concept", ["gradient", "domains-levels"], 2, "sign-orientation", 75, "Gradient direction relative to level curves")
def level_curve_normal_concept(rng):
    while True:
        tmpl = rng.choice((0, 1, 2, 3))
        if tmpl == 0:
            a, b = nz(rng, -3, 3), nz(rng, -3, 3)
            x0, y0 = nz(rng, -2, 2), nz(rng, -2, 2)
            expr = a * x**2 + b * y**2
            f_mp = lambda u, v, a=a, b=b: a * u**2 + b * v**2
        elif tmpl == 1:
            a = nz(rng, -2, 2)
            b, c = rng.randint(-3, 3), rng.randint(-3, 3)
            x0, y0 = nz(rng, -2, 2), nz(rng, -2, 2)
            expr = a * x * y + b * x + c * y
            f_mp = lambda u, v, a=a, b=b, c=c: a * u * v + b * u + c * v
        elif tmpl == 2:
            a, b, c = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
            x0, y0 = nz(rng, -2, 2), nz(rng, -2, 2)
            expr = a * x**2 + b * x * y + c * y**2
            f_mp = lambda u, v, a=a, b=b, c=c: a * u**2 + b * u * v + c * v**2
        else:
            a, b = nz(rng, -2, 2), nz(rng, -2, 2)
            k = nz(rng, -1, 1)
            x0, y0 = k * b, -k * a
            expr = sp.exp(a * x + b * y)
            f_mp = lambda u, v, a=a, b=b: mp.exp(a * u + b * v)

        c_val = sp.simplify(expr.subs({x: x0, y: y0}))
        gx = sp.simplify(sp.diff(expr, x).subs({x: x0, y: y0}))
        gy = sp.simplify(sp.diff(expr, y).subs({x: x0, y: y0}))
        if gx != 0 and gy != 0:
            break

    opts = [
        rf"$\nabla f(P)$ is perpendicular to the level curve $f(x,y)={_tex(c_val)}$ at $P$ and points toward level curves with values greater than ${_tex(c_val)}$.",
        rf"$\nabla f(P)$ is tangent to the level curve $f(x,y)={_tex(c_val)}$ at $P$ and points in the direction of increasing $x$.",
        rf"$\nabla f(P)$ is perpendicular to the level curve $f(x,y)={_tex(c_val)}$ at $P$ and points toward level curves with values less than ${_tex(c_val)}$.",
        rf"$\nabla f(P)$ is a three-dimensional vector perpendicular to the graph $z={_tex(expr)}$ at $({x0},{y0},{_tex(c_val)})$.",
        rf"$\nabla f(P)=\langle 0,0\rangle$ because $f(x,y)$ stays constant along the level curve through $P$.",
    ]

    def check():
        with mp.workdps(30):
            x0m, y0m = _mp_rat(x0), _mp_rat(y0)
            gxn = mp.diff(lambda u: f_mp(u, y0m), x0m)
            gyn = mp.diff(lambda v: f_mp(x0m, v), y0m)
            slope = sp.idiff(expr - c_val, y, x).subs({x: x0, y: y0})
            sm = _mp_rat(slope)
            eps = mp.mpf("1e-6")
            f0 = f_mp(x0m, y0m)
            f_step = f_mp(x0m + eps * gxn, y0m + eps * gyn)
            is_perp = abs(gxn * 1 + gyn * sm) < mp.mpf("1e-12") and mp.hypot(gxn, gyn) > mp.mpf("1e-12")
            is_tang = abs(gxn * sm - gyn * 1) < mp.mpf("1e-12") and mp.hypot(gxn, gyn) > mp.mpf("1e-12")
            return [
                bool(is_perp and f_step > f0),
                bool(is_tang and gxn > 0),
                bool(is_perp and f_step < f0),
                len(expr.free_symbols) == 3,
                bool(mp.hypot(gxn, gyn) < mp.mpf("1e-12")),
            ]

    return Q(
        stem=rf"Consider the function $f(x,y)={_tex(expr)}$ and its level curve $f(x,y)={_tex(c_val)}$ passing through $P({x0},{y0})$. Which statement about $\nabla f(P)$ is true?",
        answer=opts[0],
        distractors=[
            (opts[1], "concept", "The gradient is orthogonal to the level curve, not tangent to it."),
            (opts[2], "orientation", "The gradient points toward larger function values; the negative gradient points toward smaller values."),
            (opts[3], "concept", r"Because $f$ is a function of two variables, $\nabla f(P)$ is a two-dimensional vector in $\mathbb R^2$."),
            (opts[4], "concept", "Zero change along one curve does not force the gradient to vanish when $f$ changes across neighboring curves."),
        ],
        solution=[
            rf"At $P({x0},{y0})$, $\nabla f(P)={vec((gx, gy))}\neq\langle 0,0\rangle$, which lies in $\mathbb R^2$.",
            r"For any smooth curve $\mathbf r(t)$ on $f(x,y)=c$ through $P$, the chain rule gives $\nabla f(P)\cdot\mathbf r'(t_0)=0$, so $\nabla f(P)$ is perpendicular to the level curve.",
            rf"For $\mathbf u=\nabla f(P)/\lVert\nabla f(P)\rVert$ we get $D_{{\mathbf u}}f(P)=\lVert\nabla f(P)\rVert>0$, so $\nabla f(P)$ points toward values greater than ${_tex(c_val)}$.",
        ],
        idea=r"Whenever $\nabla f(P)\neq\mathbf 0$, the gradient of a two-variable function lies in $\mathbb R^2$, is perpendicular to the level curve through $P$, and points toward higher values of $f$.",
        hints=[
            r"How many components does $\nabla f(x,y)$ have?",
            r"Differentiate $f(\mathbf r(t))=c$ along the level curve using the chain rule.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 4. Gradient (conceptual, Level 5, counterexample) - Local vs finite step
# ---------------------------------------------------------------------------
@family("pd_gradient.local_vs_finite_step", ["gradient", "directional"], 5, "counterexample", 90, "Local steepest increase versus a finite step")
def local_vs_finite_step(rng):
    scenarios = [
        ("temperature $T(x,y)$ on a metal plate", "T"),
        ("elevation $h(x,y)$ on a terrain map", "h"),
        ("air pressure $p(x,y)$ over a flat region", "p"),
        ("chemical concentration $f(x,y)$ on a membrane", "f"),
    ]
    desc, fn = rng.choice(scenarios)
    ax, ay, L = rng.choice([(3, 4, 5), (4, 3, 5), (5, 12, 13), (12, 5, 13)])
    gx, gy = rng.choice((-1, 1)) * ax, rng.choice((-1, 1)) * ay
    x0, y0 = rng.randint(-3, 3), rng.randint(-3, 3)
    s = rng.choice((1, 2, 3))
    sc = "" if s == 1 else str(s)  # step length as a coefficient
    curv = _tex(sp.Rational(2 * L, s))

    opts = [
        rf"There is some $\delta>0$ such that ${fn}(P+t\mathbf u)>{fn}(P)$ for all $0<t<\delta$, but the given information does not determine whether ${fn}(Q)>{fn}(P)$.",
        rf"${fn}(Q)>{fn}(P)$ because $\mathbf u$ is the direction of steepest increase at $P$.",
        rf"${fn}(Q)={fn}(P)+{sc}\lVert\nabla {fn}(P)\rVert$ because $D_{{\mathbf u}}{fn}(P)=\lVert\nabla {fn}(P)\rVert$.",
        rf"${fn}(Q)\ge {fn}(P+{sc}\mathbf v)$ for every unit vector $\mathbf v$.",
        rf"$\nabla {fn}(Q)$ is a positive scalar multiple of $\nabla {fn}(P)$ because $Q$ lies on the ray in direction $\mathbf u$.",
    ]

    def check():
        u1, u2 = sp.Rational(gx, L), sp.Rational(gy, L)
        w1, w2 = -u2, u1
        dx, dy = x - x0, y - y0
        f1 = gx * dx + gy * dy
        f2 = gx * dx + gy * dy - sp.Rational(2 * L, s) * (dx**2 + dy**2)
        f3 = gx * dx + gy * dy + sp.Rational(2 * L, s) * (dx * w1 + dy * w2) ** 2
        funcs = [f1, f2, f3]

        qx, qy = x0 + s * u1, y0 + s * u2
        wx, wy = x0 + s * w1, y0 + s * w2
        h_small = sp.Rational(1, 10000)
        sx_pt, sy_pt = x0 + h_small * u1, y0 + h_small * u2

        # Confirm all test functions actually match the hypothesis grad f(P) = (gx, gy)
        for fi in funcs:
            assert sp.diff(fi, x).subs({x: x0, y: y0}) == gx
            assert sp.diff(fi, y).subs({x: x0, y: y0}) == gy

        local_inc = all(fi.subs({x: sx_pt, y: sy_pt}) > fi.subs({x: x0, y: y0}) for fi in funcs)
        can_drop = any(fi.subs({x: qx, y: qy}) < fi.subs({x: x0, y: y0}) for fi in funcs)
        can_rise = any(fi.subs({x: qx, y: qy}) > fi.subs({x: x0, y: y0}) for fi in funcs)
        always_inc = all(fi.subs({x: qx, y: qy}) > fi.subs({x: x0, y: y0}) for fi in funcs)
        always_lin = all(fi.subs({x: qx, y: qy}) == fi.subs({x: x0, y: y0}) + s * L for fi in funcs)
        always_max = all(fi.subs({x: qx, y: qy}) >= fi.subs({x: wx, y: wy}) for fi in funcs)

        def pos_mult(fi):
            gqx = sp.diff(fi, x).subs({x: qx, y: qy})
            gqy = sp.diff(fi, y).subs({x: qx, y: qy})
            return gqx * gy - gqy * gx == 0 and gqx * gx + gqy * gy > 0

        always_pos_mult = all(pos_mult(fi) for fi in funcs)
        return [local_inc and can_drop and can_rise, always_inc, always_lin, always_max, always_pos_mult]

    return Q(
        stem=(
            rf"A smooth function models the {desc}. Its domain contains every point within distance ${s}$ of $P({x0},{y0})$, and $\nabla {fn}(P)={vec((gx, gy))}$. "
            rf"Let $\mathbf u=\nabla {fn}(P)/\lVert\nabla {fn}(P)\rVert$ and let $Q=P+{sc}\mathbf u$. Which statement must be true?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "concept", "Steepest increase is a local property; over a fixed finite step the function can peak and fall below its starting value."),
            (opts[2], "formula", "Multiplying the derivative by the step length gives the exact change only for linear functions."),
            (opts[3], "concept", rf"Curvature in another direction can make a different ray reach a higher value at distance ${s}$."),
            (opts[4], "concept", "The gradient can turn or reverse along the ray once you move a finite distance from $P$."),
        ],
        solution=[
            rf"Since $D_{{\mathbf u}}{fn}(P)=\lVert\nabla {fn}(P)\rVert={L}>0$, the one-variable slice $g(t)={fn}(P+t\mathbf u)$ has $g'(0)={L}>0$.",
            r"Therefore $g(t)>g(0)$ for all sufficiently small $t>0$, giving some $\delta>0$ with the stated property.",
            rf"Over the finite step, let $a$ and $b$ be the signed distances from $P$ along $\mathbf u$ and along a unit vector $\mathbf w\perp\mathbf u$. A linear function ${L}a$ has the given gradient and is larger at $Q$ than at $P$. The function ${L}a-{curv}a^2$ has the same gradient at $P$, but its value is $0$ at $P$ and $-{s*L}$ at $Q$. So the sign of ${fn}(Q)-{fn}(P)$ is not determined, and the exact-change formula fails.",
            rf"For ${L}a-{curv}a^2$, the derivative along $\mathbf u$ at $Q$ is ${L}-4({L})=-{3*L}$, so the gradient has reversed. For ${L}a+{curv}b^2$, the value at $Q$ is ${s*L}$ but the value at $P+{sc}\mathbf w$ is ${2*s*L}$, so $Q$ need not be the highest point at that distance. Only the statement with $\delta$ must be true.",
        ],
        idea="The gradient describes instantaneous local rate of change at a point, not guaranteed behavior over a fixed finite step.",
        hints=[
            rf"Consider the one-variable function $g(t)={fn}(P+t\mathbf u)$ and its derivative at $t=0$.",
            rf"Can a smooth function satisfy $g'(0)={L}>0$ while having $g({s})<g(0)$?",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 5. Directional (computational, Level 2, compute) - 3D directional derivative
# ---------------------------------------------------------------------------
@family("pd_gradient.directional_3d_compute", ["directional", "gradient"], 2, "compute", 90, "Directional derivative in space")
def directional_3d_compute(rng):
    while True:
        a1, a2, a3, L = rng.choice(PYTH3)
        v1 = rng.choice((-1, 1)) * a1
        v2 = rng.choice((-1, 1)) * a2
        v3 = rng.choice((-1, 1)) * a3
        tmpl = rng.choice((0, 1, 2))
        if tmpl == 0:
            a, b, c = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
            x0, y0, z0 = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
            expr = a * x**2 * y + b * y * z**2 + c * x * z
        elif tmpl == 1:
            a, b, c = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
            x0, y0, z0 = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
            expr = a * x * y * z + b * x**2 + c * z**2
        else:
            a, b, c, d = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
            x0, y0, z0 = nz(rng, -2, 2), nz(rng, -2, 2), 0
            expr = (a * x + b * y) * sp.exp(c * z) + d * x * y

        pt = {x: x0, y: y0, z: z0}
        gx = sp.simplify(sp.diff(expr, x).subs(pt))
        gy = sp.simplify(sp.diff(expr, y).subs(pt))
        gz = sp.simplify(sp.diff(expr, z).subs(pt))
        if gx == 0 or gy == 0 or gz == 0:
            continue
        dot = gx * v1 + gy * v2 + gz * v3
        if dot == 0:
            continue

        ans = sp.Rational(dot, L)
        w1 = sp.Integer(dot)
        w2 = -ans
        w3 = sp.Rational(dot, L**2)
        w4 = sp.Rational(dot, abs(v1) + abs(v2) + abs(v3))
        if _all_distinct([ans, w1, w2, w3, w4]):
            break

    # Independent check: limit definition along the ray P + t*u
    u1, u2, u3 = sp.Rational(v1, L), sp.Rational(v2, L), sp.Rational(v3, L)
    g_t = expr.subs({x: x0 + t * u1, y: y0 + t * u2, z: z0 + t * u3})
    lim_check = sp.limit((g_t - g_t.subs(t, 0)) / t, t, 0)

    return Q(
        stem=(
            rf"Find the directional derivative of $f(x,y,z)={_tex(expr)}$ at the point "
            rf"$P({x0},{y0},{z0})$ in the direction of $\mathbf v={vec((v1, v2, v3))}$."
        ),
        answer=ans,
        distractors=[
            (w1, "formula", "The direction vector was not divided by its length before taking the dot product."),
            (w2, "sign", "The sign is reversed, giving the directional derivative in the opposite direction."),
            (w3, "formula", r"The dot product was divided by the squared length of $\mathbf v$ instead of its length."),
            (w4, "calculation", r"The Euclidean norm of $\mathbf v$ was replaced by the sum of the absolute values of its components."),
        ],
        solution=[
            rf"The gradient is $\nabla f=\langle {_tex(sp.diff(expr, x))},\,{_tex(sp.diff(expr, y))},\,{_tex(sp.diff(expr, z))}\rangle$, so at $P({x0},{y0},{z0})$, $\nabla f(P)={vec((gx, gy, gz))}$.",
            rf"Normalize $\mathbf v$: $\lVert\mathbf v\rVert=\sqrt{{({v1})^2+({v2})^2+({v3})^2}}={L}$, so $\mathbf u=\frac{{1}}{{{L}}}{vec((v1, v2, v3))}$.",
            rf"Compute $D_{{\mathbf u}}f(P)=\nabla f(P)\cdot\mathbf u=\frac{{1}}{{{L}}}\left[({gx})({v1})+({gy})({v2})+({gz})({v3})\right]={_tex(ans)}$.",
        ],
        idea=r"For a differentiable function, $D_{\mathbf u}f(P)=\nabla f(P)\cdot\mathbf u$ where $\mathbf u=\mathbf v/\lVert\mathbf v\rVert$ must be a unit vector.",
        hints=[
            r"First compute $\nabla f(x,y,z)=\langle f_x,f_y,f_z\rangle$ and evaluate it at $P$.",
            r"Is $\mathbf v$ already a unit vector? Divide $\mathbf v$ by $\lVert\mathbf v\rVert$ before taking the dot product.",
        ],
        check=lim_check,
    )


# ---------------------------------------------------------------------------
# 6. Directional (computational, Level 2, compute) - Direction of no change
# ---------------------------------------------------------------------------
@family("pd_gradient.direction_no_change", ["directional", "gradient"], 2, "compute", 85, "Unit direction of zero rate of change")
def direction_no_change(rng):
    while True:
        ax, ay, L = rng.choice(PYTH2)
        sx, sy = rng.choice((-1, 1)), rng.choice((-1, 1))
        gx, gy = sx * ax, sy * ay
        tmpl = rng.choice((0, 1, 2, 3))
        domain_note = ""
        if tmpl == 0:
            x0, y0 = nz(rng, -2, 2), nz(rng, -2, 2)
            a, b = nz(rng, -2, 2), nz(rng, -2, 2)
            c, d = gx - 2 * a * x0, gy - 2 * b * y0
            expr = a * x**2 + b * y**2 + c * x + d * y
        elif tmpl == 1:
            x0, y0 = nz(rng, -2, 2), nz(rng, -2, 2)
            a = nz(rng, -2, 2)
            c, d = gx - 2 * a * x0 * y0, gy - a * x0**2
            expr = a * x**2 * y + c * x + d * y
        elif tmpl == 2:
            x0, y0 = 1, nz(rng, -2, 2)
            b = nz(rng, -2, 2)
            d = gy - 2 * b * y0
            expr = gx * sp.log(x) + b * y**2 + d * y
            domain_note = r" (for $x>0$)"
        else:
            x0, y0 = 0, 0
            b = nz(rng, -3, 3)
            expr = gx * sp.sin(x) + gy * sp.exp(y) + b * x**2

        u1 = sp.Rational(abs(gy), L)
        u2 = sp.Rational(-sy * gx, L)
        ans = sp.Tuple(u1, u2)
        w1 = sp.Tuple(-u1, -u2)
        w2 = sp.Tuple(sp.Rational(abs(gx), L), sp.Rational(sx * gy, L))
        w3 = sp.Tuple(u1, -u2)
        w4 = sp.Tuple(sp.Integer(abs(gy)), sp.Integer(-sy * gx))
        if _all_distinct([ans, w1, w2, w3, w4]):
            break

    def check():
        u1s, u2s = sp.symbols("u1s u2s", real=True)
        rate = sp.diff(expr.subs({x: x0 + t * u1s, y: y0 + t * u2s}), t).subs(t, 0)
        sols = sp.solve([rate, u1s**2 + u2s**2 - 1], (u1s, u2s))
        pos = []
        for s in sols:
            c0, c1 = complex(sp.N(s[0], 20)), complex(sp.N(s[1], 20))
            if abs(c0.imag) < 1e-10 and abs(c1.imag) < 1e-10 and c0.real > 0:
                pos.append(sp.Tuple(s[0], s[1]))
        assert len(pos) == 1
        return pos[0]

    return Q(
        stem=(
            rf"Find the unit vector $\mathbf u=\langle u_1,u_2\rangle$ with $u_1>0$ in whose direction the "
            rf"directional derivative of $f(x,y)={_tex(expr)}${domain_note} at $({x0},{y0})$ is zero."
        ),
        answer=ans,
        distractors=[
            (w1, "orientation", "This direction also gives zero rate of change, but its first component is negative instead of positive."),
            (w2, "concept", "This vector is parallel to the gradient (steepest increase or decrease) rather than perpendicular to it."),
            (w3, "sign", "Swapping the gradient components without negating one does not produce a perpendicular vector."),
            (w4, "formula", "This vector is perpendicular to the gradient, but it was not divided by its length to form a unit vector."),
        ],
        solution=[
            rf"The gradient is $\nabla f(x,y)=\langle {_tex(sp.diff(expr, x))},\,{_tex(sp.diff(expr, y))}\rangle$, so $\nabla f({x0},{y0})={vec((gx, gy))}$ with length ${L}$.",
            rf"Zero directional derivative means $\nabla f({x0},{y0})\cdot\mathbf u=0$, so $\mathbf u$ is perpendicular to ${vec((gx, gy))}$.",
            rf"The perpendicular vector with positive first component is ${vec((abs(gy), -sy * gx))}$; dividing by ${L}$ gives $\mathbf u={vec(ans)}$.",
        ],
        idea=r"The rate of change is zero in directions perpendicular to $\nabla f(P)$, which are tangent to the level curve through $P$.",
        hints=[
            r"Set $D_{\mathbf u}f(P)=\nabla f(P)\cdot\mathbf u=0$.",
            r"To build a vector perpendicular to $\langle a,b\rangle$, swap the components and negate one, then normalize and choose $u_1>0$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 7. Directional (conceptual, Level 4, missing-info) - Differentiability requirement
# ---------------------------------------------------------------------------
@family("pd_gradient.directional_missing_info", ["directional", "differentiability"], 4, "missing-info", 90, "Hypothesis needed for the gradient dot-product formula")
def directional_missing_info(rng):
    x0, y0 = rng.randint(-3, 3), rng.randint(-3, 3)
    a, b = nz(rng, -5, 5), nz(rng, -5, 5)
    p, q, L = rng.choice([(3, 4, 5), (4, 3, 5), (5, 12, 13), (12, 5, 13)])
    u1 = sp.Rational(rng.choice((-1, 1)) * p, L)
    u2 = sp.Rational(rng.choice((-1, 1)) * q, L)
    val = a * u1 + b * u2

    opts = [
        rf"$f$ is differentiable at $({x0},{y0})$.",
        rf"No additional condition is needed because $f_x({x0},{y0})$ and $f_y({x0},{y0})$ both exist.",
        rf"$f$ is continuous at $({x0},{y0})$.",
        rf"The pure second partial derivatives $f_{{xx}}({x0},{y0})$ and $f_{{yy}}({x0},{y0})$ exist.",
        rf"$f({x0},{y0})=0$.",
    ]

    def check():
        h, k = x - x0, y - y0
        # Counterexample: continuous at P, f(P)=0, fx=a, fy=b, fxx=fyy=0, yet Du f(P) != a*u1 + b*u2
        f_bad = a * h + b * k + (h**2 * k) / (h**2 + k**2)
        f_good = a * h + b * k + h**2 + k**2

        du_good = sp.limit((f_good.subs({x: x0 + t * u1, y: y0 + t * u2}) - 0) / t, t, 0)
        fx_bad = sp.limit((f_bad.subs({x: x0 + t, y: y0}) - 0) / t, t, 0)
        fy_bad = sp.limit((f_bad.subs({x: x0, y: y0 + t}) - 0) / t, t, 0)
        # Along y=y0, f_bad(x, y0) = a*(x-x0) so f_xx(x0, y0) = 0; along x=x0, f_bad(x0, y) = b*(y-y0) so f_yy(x0, y0) = 0
        fxx_ok = sp.diff(f_bad.subs(y, y0), x, 2) == 0
        fyy_ok = sp.diff(f_bad.subs(x, x0), y, 2) == 0
        # Continuity bound: |h^2 k / (h^2 + k^2)| <= |k| -> 0 along every polar ray
        r_sym, th_sym = sp.symbols("r_sym th_sym", positive=True)
        rad_expr = sp.trigsimp(f_bad.subs({x: x0 + r_sym * sp.cos(th_sym), y: y0 + r_sym * sp.sin(th_sym)}))
        rad_lim = sp.limit(rad_expr, r_sym, 0)
        cont_ok = rad_lim == 0
        du_bad = sp.limit((f_bad.subs({x: x0 + t * u1, y: y0 + t * u2}) - 0) / t, t, 0)
        bad_fails_formula = du_bad != val
        # Non-differentiability: linear approximation error / t along u does not vanish
        rem_lim = sp.limit((f_bad.subs({x: x0 + t * u1, y: y0 + t * u2}) - (a * t * u1 + b * t * u2)) / t, t, 0)
        bad_is_diff = rem_lim == 0

        return [
            bool(du_good == val and not bad_is_diff),
            not (fx_bad == a and fy_bad == b and bad_fails_formula),
            not (cont_ok and bad_fails_formula),
            not (fxx_ok and fyy_ok and bad_fails_formula),
            not (rad_lim == 0 and bad_fails_formula),
        ]

    lin_part = _tex(a * (x - x0) + b * (y - y0))
    dx_tex = f"({_tex(x - x0)})" if x0 != 0 else "x"
    dy_tex = f"({_tex(y - y0)})" if y0 != 0 else "y"
    return Q(
        stem=(
            rf"A function $f(x,y)$ defined on $\mathbb R^2$ satisfies $f_x({x0},{y0})={a}$ and "
            rf"$f_y({x0},{y0})={b}$. Let $\mathbf u={vec((u1, u2))}$. Which additional condition "
            rf"guarantees that $D_{{\mathbf u}}f({x0},{y0})={_tex(val)}$?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "concept", r"Existence of $f_x$ and $f_y$ alone does not guarantee $D_{\mathbf u}f=\nabla f\cdot\mathbf u$."),
            (opts[2], "theorem", "Continuity together with existing partial derivatives still does not imply differentiability."),
            (opts[3], "theorem", r"Existence of $f_{xx}$ and $f_{yy}$ at a single point only constrains $f$ along the horizontal and vertical lines through that point."),
            (opts[4], "concept", "Adding a constant shifts $f(x_0,y_0)$ without affecting any directional derivative."),
        ],
        solution=[
            r"The formula $D_{\mathbf u}f(x_0,y_0)=\nabla f(x_0,y_0)\cdot\mathbf u$ is guaranteed when $f$ is differentiable at $(x_0,y_0)$. "
            rf"Here it gives $({a})({_tex(u1)})+({b})({_tex(u2)})={_tex(val)}$.",
            rf"The other conditions are not enough: $f(x,y)={lin_part}+\frac{{{dx_tex}^2{dy_tex}}}{{{dx_tex}^2+{dy_tex}^2}}$ (with the fraction replaced by $0$ at $({x0},{y0})$) is continuous, has $f({x0},{y0})=0$, matches $f_x={a}, f_y={b}$, and even has $f_{{xx}}=f_{{yy}}=0$ at $({x0},{y0})$, yet $D_{{\mathbf u}}f({x0},{y0})={_tex(val + u1**2 * u2)}\neq {_tex(val)}$.",
            rf"The condition that guarantees the value is: {opts[0]}",
        ],
        idea=r"Differentiability at the point guarantees $D_{\mathbf u}f=\nabla f\cdot\mathbf u$. Continuity together with the existence of the partial derivatives does not.",
        hints=[
            r"Recall the exact theorem in Briggs Section 15.5 that justifies $D_{\mathbf u}f=\nabla f\cdot\mathbf u$.",
            r"Think of a function like $\frac{h^2 k}{h^2+k^2}$ that behaves nicely along both coordinate axes yet has a different slope along diagonal rays.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 8. Directional (conceptual, Level 3, concept) - Range of directional derivatives
# ---------------------------------------------------------------------------
@family("pd_gradient.directional_angle_range", ["directional", "dot-product"], 3, "concept", 80, "Possible and impossible directional derivatives")
def directional_angle_range(rng):
    ax, ay, L = rng.choice(PYTH2_ALL)
    gx, gy = rng.choice((-1, 1)) * ax, rng.choice((-1, 1)) * ay
    x0, y0 = rng.randint(-3, 3), rng.randint(-3, 3)
    if rng.choice((0, 1)) == 0:
        bad_val = rng.choice((-1, 1)) * (abs(gx) + abs(gy))
    else:
        bad_val = rng.choice((-1, 1)) * (L + rng.randint(1, 3))
    mid_val = rng.choice((-1, 1)) * rng.choice([k for k in range(1, L) if k != abs(bad_val)])
    m = rng.choice((2, 3))

    opts = [
        rf"There is a unit vector $\mathbf u$ such that $D_{{\mathbf u}}f(P)={bad_val}$.",
        r"There is a unit vector $\mathbf u$ such that $D_{\mathbf u}f(P)=0$.",
        rf"There is a unit vector $\mathbf u$ such that $D_{{\mathbf u}}f(P)={-L}$.",
        rf"There are two distinct unit vectors $\mathbf u_1,\mathbf u_2$ with $D_{{\mathbf u_1}}f(P)=D_{{\mathbf u_2}}f(P)={mid_val}$.",
        rf"The directional derivative of $f$ at $P$ in the direction of $\mathbf v={vec((m * gx, m * gy))}$ equals ${L}$.",
    ]

    def check():
        u1s, u2s = sp.symbols("u1s u2s")

        def count_real_unit_sols(target):
            sols = sp.solve([gx * u1s + gy * u2s - target, u1s**2 + u2s**2 - 1], (u1s, u2s))
            uniq = set()
            for s in sols:
                c0, c1 = complex(sp.N(s[0], 20)), complex(sp.N(s[1], 20))
                if abs(c0.imag) < 1e-10 and abs(c1.imag) < 1e-10:
                    uniq.add((round(c0.real, 7), round(c1.real, 7)))
            return len(uniq)

        v_vec = sp.Matrix([m * gx, m * gy])
        u_v = v_vec / v_vec.norm()
        rate_v = sp.Matrix([gx, gy]).dot(u_v)
        # Each boolean tests whether the corresponding statement is IMPOSSIBLE
        return [
            count_real_unit_sols(bad_val) == 0,
            count_real_unit_sols(0) == 0,
            count_real_unit_sols(-L) == 0,
            count_real_unit_sols(mid_val) < 2,
            rate_v != L,
        ]

    return Q(
        stem=(
            rf"A differentiable function $f(x,y)$ satisfies $\nabla f({x0},{y0})={vec((gx, gy))}$ at "
            rf"$P({x0},{y0})$. Which statement about directional derivatives of $f$ at $P$ is false?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "concept", r"Choosing $\mathbf u$ perpendicular to $\nabla f(P)$ always yields $D_{\mathbf u}f(P)=0$."),
            (opts[2], "sign", r"The minimum directional derivative is $-\lVert\nabla f(P)\rVert$, attained opposite to $\nabla f(P)$."),
            (opts[3], "concept", r"Every value strictly between $-\lVert\nabla f(P)\rVert$ and $\lVert\nabla f(P)\rVert$ occurs at two angles $\pm\theta$ from the gradient."),
            (opts[4], "formula", r"In the direction of $\mathbf v$, we normalize $\mathbf v/\lVert\mathbf v\rVert=\nabla f(P)/\lVert\nabla f(P)\rVert$, giving $\lVert\nabla f(P)\rVert$."),
        ],
        solution=[
            rf"The magnitude of the gradient is $\lVert\nabla f(P)\rVert=\sqrt{{({gx})^2+({gy})^2}}={L}$.",
            rf"Since $D_{{\mathbf u}}f(P)=\lVert\nabla f(P)\rVert\cos\theta={L}\cos\theta$, all directional derivatives at $P$ lie in $[-{L},{L}]$.",
            rf"Because $|{bad_val}|>{L}$, no unit vector can give $D_{{\mathbf u}}f(P)={bad_val}$.",
        ],
        idea=r"At a point of differentiability, $D_{\mathbf u}f(P)$ ranges over $[-\lVert\nabla f(P)\rVert,\lVert\nabla f(P)\rVert]$, with every interior value attained in two directions.",
        hints=[
            r"Compute $\lVert\nabla f(P)\rVert$ and use $D_{\mathbf u}f(P)=\lVert\nabla f(P)\rVert\cos\theta$.",
            "Remember that scaling a direction vector by a positive constant does not change its direction.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 9. Tangent planes (computational, Level 3, reverse) - Parallel tangent plane
# ---------------------------------------------------------------------------
@family("pd_gradient.tangent_plane_parallel", ["tangent-planes", "planes", "gradient"], 3, "reverse", 120, "Point where a tangent plane is parallel to a given plane")
def tangent_plane_parallel(rng):
    while True:
        a, b = nz(rng, -3, 3), nz(rng, -3, 3)
        c, d, e = rng.randint(-4, 4), rng.randint(-4, 4), rng.randint(-4, 4)
        x0, y0 = nz(rng, -3, 3), nz(rng, -3, 3)
        if x0 == y0:
            continue
        expr = a * x**2 + b * y**2 + c * x + d * y + e
        z0 = int(expr.subs({x: x0, y: y0}))
        p = 2 * a * x0 + c
        q = 2 * b * y0 + d
        if p == 0 or q == 0 or abs(p) == abs(q):
            continue

        k = rng.choice((-3, -2, 2, 3))
        A, B, C = k * p, k * q, -k
        if A < 0:
            A, B, C = -A, -B, -C
        m = rng.randint(-9, 9)
        if math.gcd(abs(k), abs(m)) != 1 or m == A * x0 + B * y0 + C * z0:
            continue

        ans = sp.Tuple(sp.Integer(x0), sp.Integer(y0), sp.Integer(z0))

        # Mistake 1: did not scale for C (set fx = A, fy = B)
        x1 = sp.Rational(A - c, 2 * a)
        y1 = sp.Rational(B - d, 2 * b)
        z1 = expr.subs({x: x1, y: y1})
        w1 = sp.Tuple(x1, y1, z1)

        # Mistake 2: used normal <fx, fy, +1> instead of <fx, fy, -1>
        x2 = sp.Rational(-p - c, 2 * a)
        y2 = sp.Rational(-q - d, 2 * b)
        z2 = expr.subs({x: x2, y: y2})
        w2 = sp.Tuple(x2, y2, z2)

        # Mistake 3: plugged (x0, y0) into the given plane instead of the surface
        z3 = sp.Rational(m - A * x0 - B * y0, C)
        w3 = sp.Tuple(sp.Integer(x0), sp.Integer(y0), z3)

        # Mistake 4: dropped factor of 2 in power rule (set a*x + c = p, b*y + d = q)
        x4 = sp.Rational(p - c, a)
        y4 = sp.Rational(q - d, b)
        z4 = expr.subs({x: x4, y: y4})
        w4 = sp.Tuple(x4, y4, z4)

        if _all_distinct([ans, w1, w2, w3, w4]):
            break

    # Independent check: solve grad(f(x,y) - z) x <A, B, C> = 0 with f(x,y) - z = 0
    F = expr - z
    nF = sp.Matrix([sp.diff(F, x), sp.diff(F, y), sp.diff(F, z)])
    cr = nF.cross(sp.Matrix([A, B, C]))
    sols = sp.solve([cr[0], cr[1], cr[2], F], (x, y, z), dict=True)
    assert len(sols) == 1
    chk = sp.Tuple(sols[0][x], sols[0][y], sols[0][z])

    plane_lhs = _tex(sp.Integer(A) * x + sp.Integer(B) * y + sp.Integer(C) * z)
    return Q(
        stem=(
            rf"Find the point $(x,y,z)$ on the surface $z={_tex(expr)}$ where the tangent plane "
            rf"is parallel to the plane ${plane_lhs}={m}$."
        ),
        answer=ans,
        distractors=[
            (w1, "formula", "The partial derivatives were set equal to the plane coefficients without dividing by the $z$-coefficient."),
            (w2, "sign", r"The normal to $z=f(x,y)$ is $\langle f_x,f_y,-1\rangle$, not $\langle f_x,f_y,1\rangle$."),
            (w3, "concept", "The $z$-coordinate was found from the given parallel plane instead of the surface equation."),
            (w4, "calculation", "The factor of $2$ from differentiating $x^2$ and $y^2$ was dropped."),
        ],
        solution=[
            rf"A normal to $z={_tex(expr)}$ is $\mathbf n_1=\langle f_x,f_y,-1\rangle=\langle {_tex(sp.diff(expr, x))},\,{_tex(sp.diff(expr, y))},-1\rangle$, and a normal to the given plane is $\mathbf n_2={vec((A, B, C))}$.",
            rf"Parallel planes have proportional normals. Matching the $z$-component gives $f_x=-\frac{{{A}}}{{{C}}}={p}$ and $f_y=-\frac{{{B}}}{{{C}}}={q}$. Solving ${_tex(sp.diff(expr, x))}={p}$ and ${_tex(sp.diff(expr, y))}={q}$ yields $x={x0}$ and $y={y0}$.",
            rf"Substitute into the surface to get $z={z0}$, so the point is $({x0},{y0},{z0})$.",
        ],
        idea=r"Two planes are parallel when their normal vectors are nonzero scalar multiples. For $z=f(x,y)$, match $\langle f_x,f_y,-1\rangle$ to a multiple of the given plane's normal, then evaluate $z$ on the surface.",
        hints=[
            r"Write the surface as $f(x,y)-z=0$ to read off its normal $\langle f_x,f_y,-1\rangle$.",
            "Scale the given plane's normal so its $z$-component is $-1$, then solve for $x$ and $y$.",
            "Compute $z$ using the surface equation, not the parallel plane.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 10. Tangent planes (computational eq, Level 2, compute) - Implicit level surface
# ---------------------------------------------------------------------------
@family("pd_gradient.tangent_plane_implicit_eq", ["tangent-planes", "level-surfaces", "gradient"], 2, "compute", 90, "Tangent plane to a level surface")
def tangent_plane_implicit_eq(rng):
    while True:
        tmpl = rng.choice((0, 1, 2))
        x0, y0, z0 = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
        if tmpl == 0:
            a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
            if a == b == c:
                continue
            F = a * x**2 + b * y**2 + c * z**2
        elif tmpl == 1:
            a, b, c = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
            F = a * x * y + b * y * z + c * x * z
        else:
            a, b = nz(rng, -2, 2), nz(rng, -2, 2)
            F = x**2 * y + a * y * z + b * z**2

        pt = {x: x0, y: y0, z: z0}
        k_val = int(F.subs(pt))
        n1 = int(sp.diff(F, x).subs(pt))
        n2 = int(sp.diff(F, y).subs(pt))
        n3 = int(sp.diff(F, z).subs(pt))
        if n1 == 0 or n2 == 0 or n3 == 0:
            continue
        D = n1 * x0 + n2 * y0 + n3 * z0
        if D == 0 or D == k_val:
            continue
        if sp.Matrix([n1, n2, n3]).cross(sp.Matrix([x0, y0, z0])).is_zero_matrix:
            continue

        planes = [
            (n1, n2, n3, D),
            (n1, n2, n3, k_val),
            (n1, n2, n3, -D),
            (x0, y0, z0, x0**2 + y0**2 + z0**2),
            (n1, n2, -n3, n1 * x0 + n2 * y0 - n3 * z0),
        ]
        opts = [_fmt_plane(*pl) for pl in planes]
        if _all_distinct_str(opts):
            break

    def check():
        # Independent check via implicit differentiation of coordinate slices on F(x,y,z) = k
        dzdx = sp.idiff(F.subs(y, y0) - k_val, z, x).subs({x: x0, z: z0})
        dzdy = sp.idiff(F.subs(x, x0) - k_val, z, y).subs({y: y0, z: z0})
        t1 = sp.Matrix([1, 0, dzdx])
        t2 = sp.Matrix([0, 1, dzdy])
        res = []
        for A_i, B_i, C_i, D_i in planes:
            n_i = sp.Matrix([A_i, B_i, C_i])
            on_pt = (A_i * x0 + B_i * y0 + C_i * z0 == D_i)
            orth = (n_i.dot(t1) == 0 and n_i.dot(t2) == 0 and not n_i.is_zero_matrix)
            res.append(bool(on_pt and orth))
        return res

    return Q(
        stem=rf"Find an equation of the tangent plane to the level surface ${_tex(F)}={k_val}$ at the point $P({x0},{y0},{z0})$.",
        answer=opts[0],
        distractors=[
            (opts[1], "formula", r"The constant from the surface equation was reused instead of computing $\nabla F(P)\cdot P$."),
            (opts[2], "sign", r"The coordinates of $P$ were added instead of subtracted in $\nabla F(P)\cdot(\mathbf r-P)=0$."),
            (opts[3], "concept", r"The position vector of $P$ was used as the normal vector instead of $\nabla F(P)$."),
            (opts[4], "formula", r"The $z$-component of $\nabla F(P)$ was negated as if the surface were written explicitly as $z=f(x,y)$."),
        ],
        solution=[
            rf"Set $F(x,y,z)={_tex(F)}$. Its gradient is $\nabla F(x,y,z)=\langle {_tex(sp.diff(F, x))},\,{_tex(sp.diff(F, y))},\,{_tex(sp.diff(F, z))}\rangle$.",
            rf"At $P({x0},{y0},{z0})$, the normal vector is $\nabla F(P)={vec((n1, n2, n3))}$.",
            rf"The tangent plane $\nabla F(P)\cdot\langle {_tex(x - x0)},\,{_tex(y - y0)},\,{_tex(z - z0)}\rangle=0$ simplifies to {opts[0]}.",
        ],
        idea=r"For a level surface $F(x,y,z)=k$, the gradient $\nabla F(P)$ is directly a normal vector to the tangent plane at $P$.",
        hints=[
            r"Define $F(x,y,z)$ from the left-hand side and compute $\nabla F(P)$.",
            r"Use $F_x(P)(x-x_0)+F_y(P)(y-y_0)+F_z(P)(z-z_0)=0$ and simplify.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 11. Tangent planes (computational, Level 4, multi-topic) - Normal line intersection
# ---------------------------------------------------------------------------
@family("pd_gradient.normal_line_intersect", ["tangent-planes", "lines-space", "gradient"], 4, "multi-topic", 135, "Where a normal line meets a coordinate plane")
def normal_line_intersect(rng):
    plane_names = [
        (0, r"the $yz$-plane ($x=0$)"),
        (1, r"the $xz$-plane ($y=0$)"),
        (2, r"the $xy$-plane ($z=0$)"),
    ]
    while True:
        tmpl = rng.choice((0, 1))
        if tmpl == 0:
            a, b = nz(rng, -2, 2), nz(rng, -2, 2)
            c = rng.choice((-1, 0, 1))
            x0, y0 = nz(rng, -2, 2), nz(rng, -2, 2)
            z0 = a * x0**2 + b * y0**2 + c * x0 * y0
            if z0 == 0:
                continue
            F_expr = a * x**2 + b * y**2 + c * x * y - z
            surf_tex = rf"z={_tex(a * x**2 + b * y**2 + c * x * y)}"
            n = [2 * a * x0 + c * y0, 2 * b * y0 + c * x0, -1]
            n_half = [a * x0 + c * y0, b * y0 + c * x0, -1]
            F_mp = lambda u, v, w, a=a, b=b, c=c: a * u**2 + b * v**2 + c * u * v - w
            axis, axis_desc = rng.choice(plane_names[:2])
        else:
            a, b, c = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
            x0, y0, z0 = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
            k_val = a * x0**2 + b * y0**2 + c * z0**2
            F_expr = a * x**2 + b * y**2 + c * z**2
            surf_tex = rf"{_tex(F_expr)}={k_val}"
            n = [2 * a * x0, 2 * b * y0, 2 * c * z0]
            n_half = [a * x0, b * y0, c * z0]
            F_mp = lambda u, v, w, a=a, b=b, c=c, k_val=k_val: a * u**2 + b * v**2 + c * w**2 - k_val
            axis, axis_desc = rng.choice(plane_names)

        P = [x0, y0, z0]
        if any(v == 0 for v in n) or any(v == 0 for v in n_half) or abs(n[axis]) < 2:
            continue

        def hit_plane(base, direction):
            t_val = sp.Rational(-base[axis], direction[axis])
            return sp.Tuple(*(sp.Rational(base[i]) + t_val * sp.Rational(direction[i]) for i in range(3)))

        ans = hit_plane(P, n)

        # Mistake 1: flipped sign of the normal component along the eliminated axis
        n_flip = list(n)
        n_flip[axis] = -n_flip[axis]
        w1 = hit_plane(P, n_flip)

        # Mistake 2: swapped point P and direction n in r(t) = n + t*P
        w2 = hit_plane(n, P)

        # Mistake 3: dropped factor of 2 in partial derivatives
        w3 = hit_plane(P, n_half)

        # Mistake 4: took t = -P[axis] without dividing by n[axis]
        t_nodiv = -P[axis]
        w4 = sp.Tuple(*(sp.Integer(0) if i == axis else sp.Integer(P[i] + t_nodiv * n[i]) for i in range(3)))

        if _all_distinct([ans, w1, w2, w3, w4]):
            break

    def check():
        with mp.workdps(30):
            p_m = [_mp_rat(v) for v in P]
            gn = [
                mp.diff(lambda u: F_mp(u, p_m[1], p_m[2]), p_m[0]),
                mp.diff(lambda v: F_mp(p_m[0], v, p_m[2]), p_m[1]),
                mp.diff(lambda w: F_mp(p_m[0], p_m[1], w), p_m[2]),
            ]
            # Solve symmetric equations of normal line together with coord[axis] = 0
            # (X - x0)*gn[1] - (Y - y0)*gn[0] = 0
            # (X - x0)*gn[2] - (Z - z0)*gn[0] = 0
            row_axis = [mp.mpf(1) if i == axis else mp.mpf(0) for i in range(3)]
            M = mp.matrix([
                [gn[1], -gn[0], mp.mpf(0)],
                [gn[2], mp.mpf(0), -gn[0]],
                row_axis,
            ])
            rhs = mp.matrix([
                p_m[0] * gn[1] - p_m[1] * gn[0],
                p_m[0] * gn[2] - p_m[2] * gn[0],
                mp.mpf(0),
            ])
            sol = mp.lu_solve(M, rhs)
            return sp.Tuple(_mp_float(sol[0]), _mp_float(sol[1]), _mp_float(sol[2]))

    t_hit = sp.Rational(-P[axis], n[axis])
    coord_sym = ("x", "y", "z")[axis]
    return Q(
        stem=rf"Find the point $(x,y,z)$ where the normal line to the surface ${surf_tex}$ at $P({x0},{y0},{z0})$ intersects {axis_desc}.",
        answer=ans,
        distractors=[
            (w1, "sign", "Flipping the sign of one normal component reverses the parameter $t$ and shifts the point the wrong way."),
            (w2, "formula", r"The base point $P$ and direction vector $\mathbf n$ were swapped in $\mathbf r(t)=P+t\mathbf n$."),
            (w3, "calculation", "The factor of $2$ from differentiating the squared terms was dropped from the normal vector."),
            (w4, "algebra", "The parameter $t$ was taken as the negative coordinate without dividing by the corresponding normal component."),
        ],
        solution=[
            rf"The surface is a level surface of $F(x,y,z)={_tex(F_expr)}$, with $\nabla F=\langle {_tex(sp.diff(F_expr, x))},\,{_tex(sp.diff(F_expr, y))},\,{_tex(sp.diff(F_expr, z))}\rangle$. A normal vector at $P({x0},{y0},{z0})$ is $\mathbf n=\nabla F(P)={vec(n)}$.",
            rf"The normal line is $\mathbf r(t)=\langle {x0},{y0},{z0}\rangle+t{vec(n)}$.",
            rf"Setting ${coord_sym}=0$ gives ${P[axis]}+({n[axis]})t=0$, so $t={_tex(t_hit)}$. Substituting $t$ gives the intersection point $({_tex(ans[0])},{_tex(ans[1])},{_tex(ans[2])})$.",
        ],
        idea=r"The normal line passes through $P$ in the direction of the surface gradient $\nabla F(P)$; solve for $t$ where the required coordinate vanishes.",
        hints=[
            r"Find the normal vector $\mathbf n=\nabla F(P)$ (remembering to write $z=f(x,y)$ as $f(x,y)-z=0$).",
            r"Write the parametric line $\mathbf r(t)=P+t\mathbf n$ and set the target coordinate equal to $0$ to solve for $t$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 12. Tangent planes (conceptual, Level 3, equivalent) - Equivalent descriptions
# ---------------------------------------------------------------------------
@family("pd_gradient.tangent_plane_equivalent", ["tangent-planes", "planes", "gradient"], 3, "equivalent", 80, "Equivalent descriptions of a tangent plane")
def tangent_plane_equivalent(rng):
    while True:
        tmpl = rng.choice((0, 1, 2))
        x0, y0 = nz(rng, -2, 2), nz(rng, -2, 2)
        if tmpl == 0:
            a, b = nz(rng, -2, 2), nz(rng, -2, 2)
            c = rng.randint(-3, 3)
            expr = a * x**2 + b * y**2 + c
        elif tmpl == 1:
            a = nz(rng, -2, 2)
            b, c = rng.randint(-3, 3), rng.randint(-3, 3)
            expr = a * x * y + b * x + c * y
        else:
            a, b, c = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
            expr = a * x**2 + b * x * y + c * y**2

        z0 = int(expr.subs({x: x0, y: y0}))
        p = int(sp.diff(expr, x).subs({x: x0, y: y0}))
        q = int(sp.diff(expr, y).subs({x: x0, y: y0}))
        if p == 0 or q == 0 or abs(p) == abs(q):
            continue
        if p * x0 + q * y0 - z0 == 0:
            continue
        if sp.Matrix([p, q, -1]).cross(sp.Matrix([x0, y0, z0])).is_zero_matrix:
            continue

        mode = rng.choice((0, 1))
        m = rng.choice((-3, -2, 2, 3))
        P_vec = sp.Matrix([x0, y0, z0])
        O_vec = sp.Matrix([0, 0, 0])

        if mode == 0:
            opts = [
                rf"The plane through $P$ perpendicular to $\mathbf n={vec((m * p, m * q, -m))}$.",
                rf"The plane through $P$ perpendicular to $\mathbf n={vec((p, q, 1))}$.",
                rf"The plane through $P$ spanned by $\mathbf v_1={vec((p, 0, -1))}$ and $\mathbf v_2={vec((0, q, -1))}$.",
                rf"The plane through the origin perpendicular to $\mathbf n={vec((p, q, -1))}$.",
                rf"The plane through $P$ perpendicular to $\mathbf n={vec((x0, y0, z0))}$.",
            ]
            distractors = [
                (opts[1], "sign", r"The normal to $z=f(x,y)$ is $\langle f_x,f_y,-1\rangle$, not $\langle f_x,f_y,1\rangle$."),
                (opts[2], "concept", r"The coordinate tangent vectors are $\langle 1,0,f_x\rangle$ and $\langle 0,1,f_y\rangle$, not $\langle f_x,0,-1\rangle$ and $\langle 0,f_y,-1\rangle$."),
                (opts[3], "formula", "This plane has the right normal direction, but it passes through the origin instead of $P$."),
                (opts[4], "concept", "The position vector of $P$ is not in general perpendicular to the tangent plane."),
            ]
            specs = [
                (P_vec, sp.Matrix([m * p, m * q, -m])),
                (P_vec, sp.Matrix([p, q, 1])),
                (P_vec, sp.Matrix([p, 0, -1]).cross(sp.Matrix([0, q, -1]))),
                (O_vec, sp.Matrix([p, q, -1])),
                (P_vec, sp.Matrix([x0, y0, z0])),
            ]
            sol_final = rf"Scaling the normal $\langle {p},{q},-1\rangle$ by ${m}$ gives ${vec((m * p, m * q, -m))}$, which defines the same plane through $P$."
        else:
            opts = [
                rf"The plane through $P$ spanned by $\mathbf v_1={vec((1, 0, p))}$ and $\mathbf v_2={vec((0, 1, q))}$.",
                rf"The plane through $P$ perpendicular to $\mathbf n={vec((p, q, 1))}$.",
                rf"The plane through $P$ spanned by $\mathbf v_1={vec((p, 0, 1))}$ and $\mathbf v_2={vec((0, q, 1))}$.",
                rf"The plane through the origin spanned by $\mathbf v_1={vec((1, 0, p))}$ and $\mathbf v_2={vec((0, 1, q))}$.",
                rf"The plane through $P$ perpendicular to $\mathbf n={vec((p, -q, -1))}$.",
            ]
            distractors = [
                (opts[1], "sign", r"The normal to $z=f(x,y)$ is $\langle f_x,f_y,-1\rangle$, not $\langle f_x,f_y,1\rangle$."),
                (opts[2], "concept", r"Run and rise were swapped: a slope $f_x$ means a rise of $f_x$ for a run of $1$, so the tangent vectors are $\langle 1,0,f_x\rangle$ and $\langle 0,1,f_y\rangle$."),
                (opts[3], "formula", "These vectors span the right direction, but the tangent plane must pass through $P$, not the origin."),
                (opts[4], "sign", "Reversing the sign of $f_y$ tilts the plane in the wrong direction along $y$."),
            ]
            specs = [
                (P_vec, sp.Matrix([1, 0, p]).cross(sp.Matrix([0, 1, q]))),
                (P_vec, sp.Matrix([p, q, 1])),
                (P_vec, sp.Matrix([p, 0, 1]).cross(sp.Matrix([0, q, 1]))),
                (O_vec, sp.Matrix([1, 0, p]).cross(sp.Matrix([0, 1, q]))),
                (P_vec, sp.Matrix([p, -q, -1])),
            ]
            sol_final = rf"The coordinate tangent vectors $\langle 1,0,{p}\rangle$ and $\langle 0,1,{q}\rangle$ have cross product ${vec((-p, -q, 1))}$, which is parallel to $\langle {p},{q},-1\rangle$, so they span the tangent plane through $P$."

        # No two options may describe the same plane, even when they are worded differently
        same_plane = any(
            specs[i][1].cross(specs[j][1]).is_zero_matrix and specs[i][1].dot(specs[i][0] - specs[j][0]) == 0
            for i in range(5) for j in range(i)
        )
        if _all_distinct_str(opts) and not same_plane:
            break

    def check():
        # Verify each geometric specification against the linearization z = z0 + fx*(x-x0) + fy*(y-y0)
        fx_val = sp.diff(expr, x).subs({x: x0, y: y0})
        fy_val = sp.diff(expr, y).subs({x: x0, y: y0})
        true_n = sp.Matrix([fx_val, fy_val, -1])
        out = []
        for base, n_cand in specs:
            parallel = (not n_cand.is_zero_matrix) and n_cand.cross(true_n).is_zero_matrix
            passes_P = n_cand.dot(P_vec - base) == 0
            base_on_true = (base[2] == z0 + fx_val * (base[0] - x0) + fy_val * (base[1] - y0))
            out.append(bool(parallel and passes_P and base_on_true))
        return out

    return Q(
        stem=(
            rf"For the surface $z={_tex(expr)}$ at the point $P({x0},{y0},{z0})$, which description "
            rf"gives the same plane as the tangent plane at $P$?"
        ),
        answer=opts[0],
        distractors=distractors,
        solution=[
            rf"Compute $f_x({x0},{y0})={p}$ and $f_y({x0},{y0})={q}$, so the tangent plane passes through $P({x0},{y0},{z0})$ with normal $\langle {p},{q},-1\rangle$.",
            sol_final,
        ],
        idea=r"The tangent plane to $z=f(x,y)$ at $P$ passes through $P$, is spanned by $\langle 1,0,f_x\rangle$ and $\langle 0,1,f_y\rangle$, and is normal to any nonzero multiple of $\langle f_x,f_y,-1\rangle$.",
        hints=[
            rf"Find $f_x({x0},{y0})$ and $f_y({x0},{y0})$ first.",
            "Two descriptions define the same plane only when both pass through $P$ and have parallel normal vectors.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 13. Linear approx (computational, Level 1, compute) - Estimate a number
# ---------------------------------------------------------------------------
@family("pd_gradient.linear_approx_estimate", ["linear-approx", "tangent-planes", "partials"], 1, "compute", 90, "Estimate a value using linear approximation")
def linear_approx_estimate(rng):
    while True:
        tmpl = rng.choice((0, 1, 2))
        if tmpl == 0:
            a, b = rng.choice([(3, 4), (4, 3), (6, 8), (8, 6), (5, 12), (12, 5)])
            dx = rng.choice([sp.Rational(k, 10) for k in (-2, -1, 1, 2)])
            dy = rng.choice([sp.Rational(k, 10) for k in (-2, -1, 1, 2)])
            expr = sp.sqrt(x**2 + y**2)
            domain_note = ""
        elif tmpl == 1:
            a, b = rng.choice([(1, 2), (2, 1)])
            p_exp, q_exp = rng.choice([(2, 3), (3, 2)])
            dx = rng.choice([sp.Rational(k, 100) for k in (-5, -4, -2, 2, 4, 5)])
            dy = rng.choice([sp.Rational(k, 100) for k in (-5, -4, -2, 2, 4, 5)])
            expr = x**p_exp * y**q_exp
            domain_note = ""
        else:
            a, b = rng.choice((2, 3, 4, 5)), 0
            dx = rng.choice([sp.Rational(k, 100) for k in (-5, -4, -2, 2, 4, 5)])
            dy = rng.choice([sp.Rational(k, 100) for k in (-5, -4, -2, 2, 4, 5)])
            expr = x * sp.exp(y)
            domain_note = ""

        if dx == dy:
            continue
        x1, y1 = sp.Rational(a) + dx, sp.Rational(b) + dy
        pt = {x: a, y: b}
        f0 = sp.simplify(expr.subs(pt))
        fx0 = sp.simplify(sp.diff(expr, x).subs(pt))
        fy0 = sp.simplify(sp.diff(expr, y).subs(pt))
        df = fx0 * dx + fy0 * dy
        if fx0 == 0 or fy0 == 0 or df == 0:
            continue

        ans = sp.Rational(f0 + df)
        w1 = sp.Rational(df)
        w2 = sp.Rational(f0 + fx0 * dx - fy0 * dy)
        w3 = sp.Rational(f0 + fx0 * dy + fy0 * dx)
        w4 = sp.Rational(f0 + fx0 * x1 + fy0 * y1)
        if _all_distinct([ans, w1, w2, w3, w4]):
            break

    # Independent check: 1D limit linearization along segment (a + t*dx, b + t*dy)
    g_t = expr.subs({x: a + t * dx, y: b + t * dy})
    g0 = g_t.subs(t, 0)
    chk = sp.simplify(g0 + sp.limit((g_t - g0) / t, t, 0))

    return Q(
        stem=(
            rf"Use the linear approximation of $f(x,y)={_tex(expr)}${domain_note} at $({a},{b})$ "
            rf"to estimate $f({_dec(x1)},{_dec(y1)})$."
        ),
        answer=ans,
        distractors=[
            (w1, "formula", "This is only the approximate change $df$, without adding the base value $f(a,b)$."),
            (w2, "sign", r"The sign of the increment $\Delta y=y-b$ was reversed."),
            (w3, "misread", "The partial derivatives $f_x$ and $f_y$ were multiplied by the wrong increments."),
            (w4, "formula", "The target coordinates $(x,y)$ were substituted instead of the displacements $(x-a,y-b)$."),
        ],
        solution=[
            rf"Evaluate at $({a},{b})$: $f({a},{b})={_tex(f0)}$, $f_x({a},{b})={_tex(fx0)}$, and $f_y({a},{b})={_tex(fy0)}$.",
            rf"The displacements are $\Delta x={_dec(x1)}-{a}={_tex(dx)}$ and $\Delta y={_dec(y1)}-{b}={_tex(dy)}$.",
            rf"Then $L({_dec(x1)},{_dec(y1)})={_tex(f0)}+({_tex(fx0)})({_tex(dx)})+({_tex(fy0)})({_tex(dy)})={_tex(ans)}$.",
        ],
        idea=r"Near $(a,b)$, replace the surface by its tangent plane: $f(x,y)\approx f(a,b)+f_x(a,b)(x-a)+f_y(a,b)(y-b)$.",
        hints=[
            rf"Compute $f({a},{b})$, $f_x({a},{b})$, and $f_y({a},{b})$ at the base point.",
            rf"Multiply each partial derivative by the displacement $\Delta x={_dec(x1)}-{a}$ or $\Delta y={_dec(y1)}-{b}$, and add $f({a},{b})$.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 14. Linear approx (computational, Level 3, compute) - Maximum percentage error
# ---------------------------------------------------------------------------
@family("pd_gradient.differential_max_error", ["linear-approx", "partials"], 3, "compute", 105, "Maximum percentage error via differentials")
def differential_max_error(rng):
    scenarios = [
        ("The centripetal acceleration of an object moving with speed $v$ on a circle of radius $r$ is", "a", "v", "r", 2, 1, r"a=\frac{v^2}{r}"),
        ("The electrical power dissipated by a resistor with voltage $V$ and resistance $R$ is", "P", "V", "R", 2, 1, r"P=\frac{V^2}{R}"),
        ("The density of a uniform cube with mass $M$ and side length $s$ is", r"\rho", "M", "s", 1, 3, r"\rho=\frac{M}{s^3}"),
        ("Let $G>0$ be an exact constant. The gravitational field strength at distance $r$ from the center of a planet of mass $M$ is", "g", "M", "r", 1, 2, r"g=\frac{GM}{r^2}"),
        ("The height of a right circular cylinder with volume $V$ and radius $r$ is", "h", "V", "r", 1, 2, r"h=\frac{V}{\pi r^2}"),
        ("For positive measured quantities $x$ and $y$, let", "Q", "x", "y", 3, 2, r"Q=\frac{x^3}{y^2}"),
    ]
    pct_choices = [sp.Rational(1, 2), sp.Integer(1), sp.Rational(3, 2), sp.Integer(2), sp.Integer(3), sp.Integer(4)]
    while True:
        name, qsym, u_sym, v_sym, m_exp, n_exp, eq_tex = rng.choice(scenarios)
        p = rng.choice(pct_choices)
        q = rng.choice(pct_choices)
        if p == q:
            continue
        ans = sp.Rational(m_exp * p + n_exp * q)
        w1 = sp.Rational(abs(m_exp * p - n_exp * q))
        w2 = sp.Rational(p + q)
        w3 = sp.Rational(n_exp * p + m_exp * q)
        if n_exp >= 2:
            w4 = sp.Rational(m_exp * p) + sp.Rational(q, n_exp)
        else:
            w4 = sp.Rational(p, m_exp) + sp.Rational(n_exp * q)
        if w1 > 0 and _all_distinct([ans, w1, w2, w3, w4]):
            break

    def check():
        with mp.workdps(30):
            u0, v0 = mp.mpf(10), mp.mpf(10)
            pm, qm = _mp_rat(p), _mp_rat(q)
            Q_mp = lambda u, v: (u**m_exp) / (v**n_exp)
            qu = mp.diff(lambda s: Q_mp(s, v0), u0)
            qv = mp.diff(lambda s: Q_mp(u0, s), v0)
            q0 = Q_mp(u0, v0)
            best = mp.mpf(0)
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    du = s1 * (pm / 100) * u0
                    dv = s2 * (qm / 100) * v0
                    pct = abs(qu * du + qv * dv) / q0 * 100
                    if pct > best:
                        best = pct
            return _mp_float(best)

    cu = "" if m_exp == 1 else str(m_exp)  # coefficients and powers without a printed 1
    cv = "" if n_exp == 1 else str(n_exp)
    u_pow = u_sym if m_exp == 1 else f"{u_sym}^{{{m_exp}}}"
    p_term = _dec(p) if m_exp == 1 else f"{m_exp}({_dec(p)})"
    q_term = _dec(q) if n_exp == 1 else f"{n_exp}({_dec(q)})"
    return Q(
        stem=(
            rf"{name} ${eq_tex}$. "
            rf"Measurements of ${u_sym}$ and ${v_sym}$ have maximum errors of ${_dec(p)}\%$ and ${_dec(q)}\%$, respectively. "
            rf"Use differentials to estimate the maximum possible percentage error in ${qsym}$. Give only the number of percent."
        ),
        answer=ans,
        distractors=[
            (w1, "sign", "The two contributions were subtracted, as if the errors had to partly cancel, instead of adding their absolute values for the worst case."),
            (w2, "formula", "The exponents in the formula were omitted instead of scaling each relative error."),
            (w3, "misread", "The exponents of the two variables were swapped."),
            (w4, "algebra", "One relative error was divided by its exponent instead of multiplied by it."),
        ],
        solution=[
            rf"Compute the total differential of ${qsym}=c\,{u_pow}{v_sym}^{{-{n_exp}}}$ (where $c>0$ is a constant factor) and divide by ${qsym}$: $\frac{{d{qsym}}}{{{qsym}}}={cu}\frac{{d{u_sym}}}{{{u_sym}}}-{cv}\frac{{d{v_sym}}}{{{v_sym}}}$.",
            rf"By the triangle inequality, $\left|\frac{{d{qsym}}}{{{qsym}}}\right|\le {cu}\left|\frac{{d{u_sym}}}{{{u_sym}}}\right|+{cv}\left|\frac{{d{v_sym}}}{{{v_sym}}}\right|$, with equality when the two errors have opposite signs.",
            rf"Substituting the maximum errors, in percent, gives ${p_term}+{q_term}={_dec(ans)}$, so the maximum error in ${qsym}$ is about ${_dec(ans)}\%$.",
        ],
        idea=r"Differentials approximate relative error linearly, and worst-case error requires adding the absolute values of all terms even when a partial derivative is negative.",
        hints=[
            rf"Write $d{qsym}$ in terms of $d{u_sym}$ and $d{v_sym}$, then divide both sides by ${qsym}$.",
            "Remember that errors in the numerator and denominator can combine in opposite signs to maximize the total error.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 15. Linear approx (conceptual, Level 4, concept) - Over/underestimate
# ---------------------------------------------------------------------------
@family("pd_gradient.linear_approx_concavity", ["linear-approx", "tangent-planes"], 4, "concept", 85, "Overestimate or underestimate from a tangent plane")
def linear_approx_concavity(rng):
    kind_q = rng.choice(("convex", "concave", "saddle"))
    if kind_q == "convex":
        a, b = rng.randint(1, 3), rng.randint(1, 3)
    elif kind_q == "concave":
        a, b = -rng.randint(1, 3), -rng.randint(1, 3)
    else:
        s = rng.choice((-1, 1))
        a, b = s * rng.randint(1, 3), -s * rng.randint(1, 3)

    c, d, e = rng.randint(-4, 4), rng.randint(-4, 4), rng.randint(-4, 4)
    x0, y0 = rng.randint(-2, 2), rng.randint(-2, 2)
    expr = a * x**2 + b * y**2 + c * x + d * y + e

    s_under = rf"$L(x,y)<f(x,y)$ for all $(x,y)\neq({x0},{y0})$ (always an underestimate)."
    s_over = rf"$L(x,y)>f(x,y)$ for all $(x,y)\neq({x0},{y0})$ (always an overestimate)."
    s_mixed = rf"$L(x,y)$ underestimates $f(x,y)$ in some directions from $({x0},{y0})$ and overestimates it in others."
    s_exact = r"$L(x,y)=f(x,y)$ for all $(x,y)$ because $f$ is a polynomial."
    s_quad = rf"$L(x,y)<f(x,y)$ whenever $x>{x0},y>{y0}$ and $L(x,y)>f(x,y)$ whenever $x<{x0},y<{y0}$."

    if kind_q == "convex":
        order = ["under", "over", "mixed", "exact", "quad"]
        ans = s_under
        distractors = [
            (s_over, "sign", "Because both quadratic coefficients are positive, the surface bends upward above its tangent plane."),
            (s_mixed, "concept", "Both squared terms in $f(x,y)-L(x,y)$ have the same positive sign, so the remainder never changes sign."),
            (s_exact, "concept", "A linearization is exact only for degree-1 (linear) functions, not quadratics."),
            (s_quad, "concept", r"The remainder $a(x-x_0)^2+b(y-y_0)^2$ depends on squares, so flipping the signs of $\Delta x$ and $\Delta y$ does not flip its sign."),
        ]
        sol_last = rf"Since both coefficients, ${a}$ and ${b}$, are positive, $f(x,y)-L(x,y)>0$ for every $(x,y)\neq({x0},{y0})$, so $L(x,y)<f(x,y)$ always."
    elif kind_q == "concave":
        order = ["over", "under", "mixed", "exact", "quad"]
        ans = s_over
        distractors = [
            (s_under, "sign", "Because both quadratic coefficients are negative, the surface bends downward below its tangent plane."),
            (s_mixed, "concept", "Both squared terms in $f(x,y)-L(x,y)$ are negative, so the remainder never becomes positive."),
            (s_exact, "concept", "A linearization is exact only for linear functions, not quadratics."),
            (s_quad, "concept", r"The remainder $a(x-x_0)^2+b(y-y_0)^2$ is even in $(\Delta x,\Delta y)$, so its sign is the same in opposite quadrants."),
        ]
        sol_last = rf"Since both coefficients, ${a}$ and ${b}$, are negative, $f(x,y)-L(x,y)<0$ for every $(x,y)\neq({x0},{y0})$, so $L(x,y)>f(x,y)$ always."
    else:
        order = ["mixed", "under", "over", "exact", "quad"]
        ans = s_mixed
        distractors = [
            (s_under, "concept", "The quadratic terms have opposite signs, so moving along the negatively curved axis makes $f<L$."),
            (s_over, "concept", "The quadratic terms have opposite signs, so moving along the positively curved axis makes $f>L$."),
            (s_exact, "concept", "A linearization is exact only for linear functions, not quadratics."),
            (s_quad, "sign", r"Replacing $(\Delta x,\Delta y)$ by $(-\Delta x,-\Delta y)$ leaves $f-L$ unchanged, so opposite quadrants have the same sign."),
        ]
        up, down = ("x", "y") if a > 0 else ("y", "x")
        sol_last = (
            rf"The coefficients ${a}$ (of the squared $x$-displacement) and ${b}$ (of the squared $y$-displacement) have opposite signs. "
            rf"Moving from $({x0},{y0})$ parallel to the ${up}$-axis gives $f-L>0$, so $L$ underestimates; moving parallel to the ${down}$-axis gives $f-L<0$, so $L$ overestimates."
        )

    def check():
        f0 = expr.subs({x: x0, y: y0})
        fx0 = sp.diff(expr, x).subs({x: x0, y: y0})
        fy0 = sp.diff(expr, y).subs({x: x0, y: y0})
        L_expr = f0 + fx0 * (x - x0) + fy0 * (y - y0)
        rem = sp.expand(expr - L_expr)

        h_step = 0.1
        angles = [2 * math.pi * k / 16 for k in range(16)] + [0.2, 1.35, math.pi + 0.2, math.pi + 1.35]
        samples = []
        q1, q3 = [], []
        for th in angles:
            dx_v, dy_v = h_step * math.cos(th), h_step * math.sin(th)
            val = float(rem.subs({x: x0 + dx_v, y: y0 + dy_v}))
            samples.append(val)
            if dx_v > 1e-9 and dy_v > 1e-9:
                q1.append(val)
            if dx_v < -1e-9 and dy_v < -1e-9:
                q3.append(val)

        truth = {
            "under": all(v > 1e-12 for v in samples),
            "over": all(v < -1e-12 for v in samples),
            "mixed": any(v > 1e-12 for v in samples) and any(v < -1e-12 for v in samples),
            "exact": all(abs(v) < 1e-12 for v in samples),
            "quad": (bool(q1) and all(v > 1e-12 for v in q1)) and (bool(q3) and all(v < -1e-12 for v in q3)),
        }
        return [truth[k] for k in order]

    return Q(
        stem=(
            rf"Let $L(x,y)$ be the linear approximation of $f(x,y)={_tex(expr)}$ at $({x0},{y0})$. "
            rf"For points $(x,y)\neq({x0},{y0})$, how does $L(x,y)$ compare with $f(x,y)$?"
        ),
        answer=ans,
        distractors=distractors,
        solution=[
            rf"Write $f(x,y)-L(x,y)$ by expanding around $({x0},{y0})$: the constant and linear terms cancel, leaving $f(x,y)-L(x,y)={_tex(a * (x - x0)**2 + b * (y - y0)**2)}$.",
            sol_last,
        ],
        idea=r"For a quadratic function with no $xy$-term, the sign of $f(x,y)-L(x,y)$ is determined by the coefficients of $x^2$ and $y^2$: both positive means $L$ underestimates, both negative means $L$ overestimates, and opposite signs mean a saddle.",
        hints=[
            r"Compute $f(x,y)-L(x,y)$ and simplify it in terms of $(x-x_0)$ and $(y-y_0)$.",
            "Check whether the remaining quadratic expression always has the same sign or changes sign in different directions.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 16. Tangent planes (computational, Level 5, unfamiliar) - Curve of intersection
# ---------------------------------------------------------------------------
@family("pd_gradient.intersection_curve_tangent", ["tangent-planes", "gradient", "lines-space"], 5, "unfamiliar", 135, "Tangent vector to the intersection of two surfaces")
def intersection_curve_tangent(rng):
    while True:
        x0, y0, z0 = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
        a, b = nz(rng, -2, 2), nz(rng, -2, 2)
        c = z0 - a * x0**2 - b * y0**2
        F1 = a * x**2 + b * y**2 + c - z
        surf1_tex = rf"z={_tex(a * x**2 + b * y**2 + c)}"
        n1 = sp.Matrix([2 * a * x0, 2 * b * y0, -1])
        n1_bad = sp.Matrix([2 * a * x0, 2 * b * y0, 1])
        F1_mp = lambda u, v, w, a=a, b=b, c=c: a * u**2 + b * v**2 + c - w

        mode = rng.choice((0, 1))
        if mode == 0:
            p, q, r = rng.choice((1, 2)), rng.choice((1, 2)), rng.choice((1, 2))
            k_val = p * x0**2 + q * y0**2 + r * z0**2
            F2 = p * x**2 + q * y**2 + r * z**2
            surf2_tex = rf"{_tex(F2)}={k_val}"
            n2 = sp.Matrix([2 * p * x0, 2 * q * y0, 2 * r * z0])
            F2_mp = lambda u, v, w, p=p, q=q, r=r, k_val=k_val: p * u**2 + q * v**2 + r * w**2 - k_val
        else:
            p, q, r = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
            k_val = p * x0 + q * y0 + r * z0
            F2 = p * x + q * y + r * z
            surf2_tex = rf"{_tex(F2)}={k_val}"
            n2 = sp.Matrix([p, q, r])
            F2_mp = lambda u, v, w, p=p, q=q, r=r, k_val=k_val: p * u + q * v + r * w - k_val

        w = n1.cross(n2)
        w_bad1 = n1_bad.cross(n2)
        s_vec = n1 + n2
        d_vec = n1 - n2
        if w[2] == 0 or w[0] == 0 or w[1] == 0 or w_bad1[2] == 0 or s_vec[2] == 0 or d_vec[2] == 0:
            continue

        ans = sp.Tuple(sp.Rational(w[0], w[2]), sp.Rational(w[1], w[2]), sp.Integer(1))
        w1 = sp.Tuple(sp.Rational(w[0], w[2]), sp.Rational(-w[1], w[2]), sp.Integer(1))
        w2 = sp.Tuple(sp.Rational(w_bad1[0], w_bad1[2]), sp.Rational(w_bad1[1], w_bad1[2]), sp.Integer(1))
        w3 = sp.Tuple(sp.Rational(s_vec[0], s_vec[2]), sp.Rational(s_vec[1], s_vec[2]), sp.Integer(1))
        w4 = sp.Tuple(sp.Rational(d_vec[0], d_vec[2]), sp.Rational(d_vec[1], d_vec[2]), sp.Integer(1))
        if _all_distinct([ans, w1, w2, w3, w4]):
            break

    def check():
        # Independent check: solve grad F1(P) . <v1, v2, 1> = 0 and grad F2(P) . <v1, v2, 1> = 0 via mpmath
        with mp.workdps(30):
            x0m, y0m, z0m = _mp_rat(x0), _mp_rat(y0), _mp_rat(z0)
            g1 = [
                mp.diff(lambda u: F1_mp(u, y0m, z0m), x0m),
                mp.diff(lambda v: F1_mp(x0m, v, z0m), y0m),
                mp.diff(lambda s: F1_mp(x0m, y0m, s), z0m),
            ]
            g2 = [
                mp.diff(lambda u: F2_mp(u, y0m, z0m), x0m),
                mp.diff(lambda v: F2_mp(x0m, v, z0m), y0m),
                mp.diff(lambda s: F2_mp(x0m, y0m, s), z0m),
            ]
            M = mp.matrix([[g1[0], g1[1]], [g2[0], g2[1]]])
            rhs = mp.matrix([-g1[2], -g2[2]])
            sol = mp.lu_solve(M, rhs)
            return sp.Tuple(_mp_float(sol[0]), _mp_float(sol[1]), sp.Integer(1))

    return Q(
        stem=(
            rf"Near the point $P({x0},{y0},{z0})$, the surfaces ${surf1_tex}$ and ${surf2_tex}$ intersect in a smooth curve $C$ "
            rf"through $P$. Find the unique tangent vector to $C$ at $P$ "
            rf"of the form $\langle v_1,v_2,1\rangle$."
        ),
        answer=ans,
        distractors=[
            (w1, "sign", r"The minus sign on the middle component of the cross product $\nabla F_1(P)\times\nabla F_2(P)$ was missed."),
            (w2, "formula", r"For $z=f(x,y)$, the surface normal is $\langle f_x,f_y,-1\rangle$, not $\langle f_x,f_y,1\rangle$."),
            (w3, "concept", "This is the sum of the two normals, rescaled. A tangent vector must be perpendicular to both normals."),
            (w4, "concept", "This is the difference of the two normals, rescaled. It is not tangent to both surfaces."),
        ],
        solution=[
            rf"Write the surfaces as level surfaces of $F_1={_tex(F1)}$ and $F_2={_tex(F2)}$. Then $\nabla F_1=\langle {_tex(sp.diff(F1, x))},\,{_tex(sp.diff(F1, y))},\,{_tex(sp.diff(F1, z))}\rangle$ and $\nabla F_2=\langle {_tex(sp.diff(F2, x))},\,{_tex(sp.diff(F2, y))},\,{_tex(sp.diff(F2, z))}\rangle$.",
            rf"The normal vectors at $P({x0},{y0},{z0})$ are $\mathbf n_1={vec(n1)}$ for the first surface and $\mathbf n_2={vec(n2)}$ for the second.",
            rf"Because $C$ lies on both surfaces, its tangent vector at $P$ is perpendicular to both normals, so it is parallel to $\mathbf n_1\times\mathbf n_2={vec(w)}$.",
            rf"Dividing by the third component ${w[2]}$ gives the unique vector with third component $1$: ${vec(ans)}$.",
        ],
        idea=r"The curve of intersection of two level surfaces lies in both tangent planes, so its tangent direction at $P$ is parallel to the cross product $\nabla F_1(P)\times\nabla F_2(P)$.",
        hints=[
            "Find a normal vector to each surface at $P$ using gradients.",
            "A vector tangent to both surfaces must be orthogonal to both normal vectors.",
            "Once you have a tangent direction vector, scale it so its third component equals $1$.",
        ],
        check=check,
    )
