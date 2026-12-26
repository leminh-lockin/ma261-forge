"""Question families for reversing and changing the order of integration (MA 26100, Briggs 3e)."""
import itertools
import math
import sympy as sp
from gen.core import Q, family, nz, tex

X, Y, Z = sp.symbols("x y z", real=True)
SYM = {"x": X, "y": Y, "z": Z}
AXES = ("x", "y", "z")


def ltex(e):
    """Format a sympy expression with Briggs-style natural log notation."""
    if isinstance(e, str):
        return e
    return sp.latex(sp.sympify(e), ln_notation=True)


def _coef(e):
    """Format a number as a leading coefficient, printing nothing for 1 and a bare sign for -1."""
    return {1: "", -1: "-"}.get(e, ltex(e))


def _gl01(n):
    """Nodes and weights for n-point Gauss-Legendre quadrature on [0, 1]."""
    nodes, weights = [], []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(8):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            x -= p1 / dp
        w = 2.0 / ((1.0 - x * x) * dp * dp)
        nodes.append(0.5 * (x + 1.0))
        weights.append(0.5 * w)
    return tuple(nodes), tuple(weights)


def _sgl01(n):
    """Smooth endpoint-clustered Gauss-Legendre on [0, 1] via t = sin^2(pi*u/2)."""
    us, ws = _gl01(n)
    ts = tuple(math.sin(0.5 * math.pi * u) ** 2 for u in us)
    wts = tuple(w * 0.5 * math.pi * math.sin(math.pi * u) for u, w in zip(us, ws))
    return ts, wts


def _cgl01(panels, n):
    """Composite Gauss-Legendre on [0, 1] with `panels` uniform subintervals of `n` points."""
    ts, ws = _gl01(n)
    nodes, weights = [], []
    h = 1.0 / panels
    for p in range(panels):
        base = p * h
        for t, w in zip(ts, ws):
            nodes.append(base + h * t)
            weights.append(h * w)
    return tuple(nodes), tuple(weights)


_CGL20 = _cgl01(2, 10)
_SGL12 = _sgl01(12)
_SGL16 = _sgl01(16)
_SGL24 = _sgl01(24)


def _quad2d(f_xy, order, out_lo, out_hi, in_lo, in_hi, rule=_SGL16):
    """Numerically evaluate a 2D iterated integral with order=(v_in, v_out)."""
    v_in, v_out = order
    s_out = SYM[v_out]
    if out_lo.free_symbols or out_hi.free_symbols:
        return None
    if not (in_lo.free_symbols | in_hi.free_symbols).issubset({s_out}):
        return None
    try:
        a, b = float(sp.N(out_lo)), float(sp.N(out_hi))
        g1 = sp.lambdify(s_out, in_lo, "math")
        g2 = sp.lambdify(s_out, in_hi, "math")
        ts, ws = rule
        total = 0.0
        for tu, wu in zip(ts, ws):
            u = a + (b - a) * tu
            c, d = float(g1(u)), float(g2(u))
            inner = 0.0
            for tv, wv in zip(ts, ws):
                v = c + (d - c) * tv
                val = f_xy(u, v) if v_out == "x" else f_xy(v, u)
                inner += wv * val
            total += wu * (d - c) * inner
        return (b - a) * total
    except (ValueError, ZeroDivisionError, TypeError, OverflowError):
        return None


def _eval_2d_terms(terms, f_xy, rule=_SGL16):
    total = 0.0
    for order, (o1, o2), (i1, i2) in terms:
        v = _quad2d(f_xy, order, sp.sympify(o1), sp.sympify(o2), sp.sympify(i1), sp.sympify(i2), rule=rule)
        if v is None or not math.isfinite(v):
            return None
        total += v
    return total


def _quad3d(f_xyz, order, out_b, mid_b, in_b, rule=_SGL12):
    """Numerically evaluate a 3D iterated integral with order=(v_in, v_mid, v_out)."""
    v_in, v_mid, v_out = order
    s_mid, s_out = SYM[v_mid], SYM[v_out]
    o1, o2 = sp.sympify(out_b[0]), sp.sympify(out_b[1])
    m1, m2 = sp.sympify(mid_b[0]), sp.sympify(mid_b[1])
    i1, i2 = sp.sympify(in_b[0]), sp.sympify(in_b[1])
    if o1.free_symbols or o2.free_symbols:
        return None
    if not (m1.free_symbols | m2.free_symbols).issubset({s_out}):
        return None
    if not (i1.free_symbols | i2.free_symbols).issubset({s_out, s_mid}):
        return None
    try:
        a, b = float(sp.N(o1)), float(sp.N(o2))
        mg1 = sp.lambdify(s_out, m1, "math")
        mg2 = sp.lambdify(s_out, m2, "math")
        ig1 = sp.lambdify((s_out, s_mid), i1, "math")
        ig2 = sp.lambdify((s_out, s_mid), i2, "math")
        ts, ws = rule
        idx = {v_out: 0, v_mid: 1, v_in: 2}
        ix, iy, iz = idx["x"], idx["y"], idx["z"]
        total = 0.0
        for tu, wu in zip(ts, ws):
            u = a + (b - a) * tu
            c, d = float(mg1(u)), float(mg2(u))
            mid_sum = 0.0
            for tv, wv in zip(ts, ws):
                v = c + (d - c) * tv
                p, q = float(ig1(u, v)), float(ig2(u, v))
                in_sum = 0.0
                for tw, ww in zip(ts, ws):
                    w = p + (q - p) * tw
                    pt = (u, v, w)
                    in_sum += ww * f_xyz(pt[ix], pt[iy], pt[iz])
                mid_sum += wv * (q - p) * in_sum
            total += wu * (d - c) * mid_sum
        return (b - a) * total
    except (ValueError, ZeroDivisionError, TypeError, OverflowError):
        return None


def _eval_3d_terms(terms, f_xyz, rule=_SGL12):
    total = 0.0
    for order, ob, mb, ib in terms:
        v = _quad3d(f_xyz, order, ob, mb, ib, rule=rule)
        if v is None or not math.isfinite(v):
            return None
        total += v
    return total


def _int2_tex(terms, integrand=r"f(x,y)"):
    parts = []
    for (v_in, v_out), (o1, o2), (i1, i2) in terms:
        parts.append(
            rf"\int_{{{ltex(o1)}}}^{{{ltex(o2)}}} \int_{{{ltex(i1)}}}^{{{ltex(i2)}}} {integrand}\,d{v_in}\,d{v_out}"
        )
    return "$" + " + ".join(parts) + "$"


def _int3_tex(terms, integrand=r"f(x,y,z)"):
    parts = []
    for (v_in, v_mid, v_out), (o1, o2), (m1, m2), (i1, i2) in terms:
        parts.append(
            rf"\int_{{{ltex(o1)}}}^{{{ltex(o2)}}} \int_{{{ltex(m1)}}}^{{{ltex(m2)}}} \int_{{{ltex(i1)}}}^{{{ltex(i2)}}} {integrand}\,d{v_in}\,d{v_mid}\,d{v_out}"
        )
    return "$" + " + ".join(parts) + "$"


_F2_TESTS = (
    lambda x, y: 1.0 + 2.3 * x + 3.1 * y * y,
    lambda x, y: 0.7 * x * x + 4.1 * x * y + 1.9 * y * y * y,
)
_F3_TESTS = (
    lambda x, y, z: 1.0 + 2.1 * x + 3.3 * y + 4.7 * z * z,
    lambda x, y, z: 0.9 * x * x + 2.7 * x * y + 5.1 * y * z + 1.3 * z,
)


def _close(a, b, tol=1e-6):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _check_2d_equiv(orig_terms, cand_terms_list):
    def check():
        targets = [_eval_2d_terms(orig_terms, f) for f in _F2_TESTS]
        res = []
        for cand in cand_terms_list:
            vals = [_eval_2d_terms(cand, f) for f in _F2_TESTS]
            res.append(all(_close(v, t) for v, t in zip(vals, targets)))
        return res
    return check


def _check_3d_equiv(orig_terms, cand_terms_list):
    def check():
        targets = [_eval_3d_terms(orig_terms, f) for f in _F3_TESTS]
        res = []
        for cand in cand_terms_list:
            vals = [_eval_3d_terms(cand, f) for f in _F3_TESTS]
            res.append(all(_close(v, t) for v, t in zip(vals, targets)))
        return res
    return check


# ---------------------------------------------------------------------------
# 1. Level 1 | order-reversal | order-change | Right triangle order reversal
# ---------------------------------------------------------------------------
@family("int_order.triangle_reverse_limits", ["order-reversal", "double-general"], 1, "order-change", 75,
        "Reversing the order over a triangle")
def triangle_reverse_limits(rng):
    while True:
        cfg = rng.randint(0, 3)
        if cfg == 0:
            a = rng.randint(1, 4)
            k = rng.randint(2, 4)
            orig = [(("y", "x"), (0, a), (0, k * X))]
            ans = [(("x", "y"), (0, k * a), (Y / k, a))]
            wrongs = [
                ([(("x", "y"), (0, k * X), (0, a))], "region",
                 "This swaps the two integral signs without rewriting the limits, leaving a variable in the outer integral."),
                ([(("x", "y"), (0, k * a), (0, Y / k))], "region",
                 "This describes the complementary triangle above the slanted line instead of the triangle below it."),
                ([(("x", "y"), (0, k * a), (k * Y, a))], "algebra",
                 rf"Solving $y={k}x$ for $x$ gives $x=y/{k}$, not $x={k}y$."),
                ([(("x", "y"), (0, k * a), (a, Y / k))], "sign",
                 "The inner limits are reversed from right to left, which negates the integral."),
            ]
            target_order = r"$dx\,dy$"
            sol = [
                rf"The region $R$ is given by $0\le x\le {a}$ and $0\le y\le {k}x$, a right triangle below the line $y={k}x$.",
                rf"Across $R$, $y$ runs from $0$ to ${k*a}$. For a fixed $y$, horizontal slices run from $x=y/{k}$ to $x={a}$.",
                rf"Thus the reversed integral is {_int2_tex(ans)}.",
            ]
        elif cfg == 1:
            a = rng.randint(1, 4)
            k = rng.randint(2, 4)
            orig = [(("y", "x"), (0, a), (k * X, k * a))]
            ans = [(("x", "y"), (0, k * a), (0, Y / k))]
            wrongs = [
                ([(("x", "y"), (k * X, k * a), (0, a))], "region",
                 "This swaps the integral signs without redrawing the region, leaving a variable in the outer limits."),
                ([(("x", "y"), (0, k * a), (Y / k, a))], "region",
                 "This integrates over the lower-right triangle instead of the upper-left triangle."),
                ([(("x", "y"), (0, k * a), (0, k * Y))], "algebra",
                 rf"Solving $y={k}x$ for $x$ yields $x=y/{k}$, not $x={k}y$."),
                ([(("x", "y"), (0, k * a), (Y / k, 0))], "sign",
                 "The inner limits are swapped, which reverses the sign of the integral."),
            ]
            target_order = r"$dx\,dy$"
            sol = [
                rf"The region $R$ is given by $0\le x\le {a}$ and ${k}x\le y\le {k*a}$, a right triangle above $y={k}x$.",
                rf"Across $R$, $y$ runs from $0$ to ${k*a}$. For a fixed $y$, horizontal slices run from $x=0$ to $x=y/{k}$.",
                rf"Thus the reversed integral is {_int2_tex(ans)}.",
            ]
        elif cfg == 2:
            a, b = rng.choice([(2, 4), (2, 6), (3, 6), (4, 2), (6, 2), (6, 3), (2, 3), (3, 2), (3, 4), (4, 3)])
            slope_yx = sp.Rational(b, a)
            slope_xy = sp.Rational(a, b)
            orig = [(("y", "x"), (0, a), (0, b - slope_yx * X))]
            ans = [(("x", "y"), (0, b), (0, a - slope_xy * Y))]
            wrongs = [
                ([(("x", "y"), (0, b - slope_yx * X), (0, a))], "region",
                 "This swaps the order of the integral signs without changing the bounds, leaving a variable outside."),
                ([(("x", "y"), (0, b), (a - slope_xy * Y, a))], "region",
                 "This integrates over the upper-right triangle outside the line instead of the triangle below it."),
                ([(("x", "y"), (0, b), (0, a - slope_yx * Y))], "algebra",
                 "The slope ratio was not inverted when solving the line equation for $x$ in terms of $y$."),
                ([(("x", "y"), (0, a), (0, a - slope_xy * Y))], "region",
                 rf"The outer $y$-limit should reach the $y$-intercept ${b}$, not the $x$-intercept ${a}$."),
            ]
            target_order = r"$dx\,dy$"
            sol = [
                rf"The region $R$ lies in the first quadrant below the line $y={ltex(b - slope_yx * X)}$, with intercepts $({a},0)$ and $(0,{b})$.",
                rf"Solving for $x$ gives $x={ltex(a - slope_xy * Y)}$, with $0\le y\le {b}$ and $0\le x\le {ltex(a - slope_xy * Y)}$.",
                rf"Thus the reversed integral is {_int2_tex(ans)}.",
            ]
        else:
            a = rng.randint(1, 4)
            k = rng.randint(2, 4)
            b = k * a
            orig = [(("x", "y"), (0, b), (Y / k, a))]
            ans = [(("y", "x"), (0, a), (0, k * X))]
            wrongs = [
                ([(("y", "x"), (Y / k, a), (0, b))], "region",
                 "This swaps the integral signs directly and leaves the variable $y$ in the outer limit."),
                ([(("y", "x"), (0, a), (k * X, b))], "region",
                 "This integrates over the upper-left triangle instead of the lower-right triangle."),
                ([(("y", "x"), (0, a), (0, X / k))], "algebra",
                 rf"Solving $x=y/{k}$ for $y$ gives $y={k}x$, not $y=x/{k}$."),
                ([(("y", "x"), (0, b), (0, k * X))], "region",
                 rf"The outer $x$-limit must stop at $x={a}$, not at the $y$-maximum ${b}$."),
            ]
            target_order = r"$dy\,dx$"
            sol = [
                rf"The region $R$ satisfies $0\le y\le {b}$ and $y/{k}\le x\le {a}$, which is bounded above by $y={k}x$.",
                rf"Across $R$, $x$ runs from $0$ to ${a}$, and for a fixed $x$, $y$ runs from $0$ to ${k}x$.",
                rf"Thus the reversed integral is {_int2_tex(ans)}.",
            ]

        cands = [ans, *[w[0] for w in wrongs]]
        opts = [_int2_tex(c) for c in cands]
        chk = _check_2d_equiv(orig, cands)
        if len(set(opts)) == 5 and chk() == [True, False, False, False, False]:
            break

    return Q(
        stem=rf"Let $f(x,y)$ be continuous on the region of integration. Rewrite {_int2_tex(orig)} in the reverse order {target_order}.",
        answer=opts[0],
        distractors=[(opts[i + 1], wrongs[i][1], wrongs[i][2]) for i in range(4)],
        solution=sol,
        idea="To reverse a double integral, sketch the region from the given inequalities, then slice it in the opposite direction.",
        hints=[
            "Write out the inequalities for $x$ and $y$ and find the vertices of the triangle.",
            "Remember that the outer limits must be constants and the inner limits are functions of the outer variable.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 2. Level 2 | order-reversal | compute | Evaluate 2D integral non-elementary in given order
# ---------------------------------------------------------------------------
@family("int_order.impossible_2d_eval", ["order-reversal", "pre-integration"], 2, "compute", 120,
        "Evaluating an integral by reversing the order")
def impossible_2d_eval(rng):
    while True:
        tpl = rng.randint(0, 3)
        if tpl == 0:
            k, a, c = rng.choice([(1, 1, 1), (1, 1, 2), (1, 1, 3), (1, 2, 1), (1, 2, 2),
                                  (2, 1, 1), (2, 1, 2), (1, 1, -1), (1, 2, -1), (2, 1, -1)])
            m = rng.randint(1, 3)
            H = k * a
            integrand = m * sp.exp(c * Y ** 2)
            ans = sp.simplify(sp.Rational(m, 2 * c * k) * (sp.exp(c * H ** 2) - 1))
            orig = [(("y", "x"), (0, a), (k * X, H))]
            f_num = lambda x, y, _m=m, _c=c: _m * math.exp(_c * y * y)
            w_list = [
                (sp.simplify(sp.Rational(m, c * k) * (sp.exp(c * H ** 2) - 1)), "calculation",
                 rf"This omits the factor $\frac{{1}}{{2}}$ from the substitution $u={ltex(c*Y**2)}$, $du={ltex(2*c*Y)}\,dy$."),
                (sp.simplify(sp.Rational(m, 2 * c * k) * sp.exp(c * H ** 2)), "algebra",
                 r"This drops the lower-limit term at $y=0$, where $e^0=1$."),
                (sp.simplify(-ans), "sign",
                 "Reversing the inner limits flips the sign of the integral."),
                (sp.simplify(sp.Rational(m, 4 * c * k) * (sp.exp(c * H ** 2) - 1)), "calculation",
                 "This divides by an extra factor of $2$ when evaluating the inner integral."),
            ]
            sol = [
                rf"The integrand ${ltex(integrand)}$ has no elementary antiderivative in $y$, so reverse the order over $0\le x\le {a}$, ${ltex(k*X)}\le y\le {H}$.",
                rf"In $dx\,dy$ order: $\int_0^{{{H}}}\int_0^{{{ltex(Y/k)}}} {ltex(integrand)}\,dx\,dy = \int_0^{{{H}}} {ltex(integrand * Y / k)}\,dy$.",
                rf"Substitute $u={ltex(c*Y**2)}$, $du={ltex(2*c*Y)}\,dy$ to obtain ${_coef(sp.Rational(m, 2*c*k))}\int_0^{{{c*H**2}}} e^u\,du={ltex(ans)}$.",
            ]
            hints = [
                rf"You cannot integrate ${ltex(integrand)}$ directly with respect to $y$; sketch the triangle and switch to $dx\,dy$.",
                r"After integrating with respect to $x$, a factor of $y$ appears so $u$-substitution works.",
            ]
        elif tpl == 1:
            use_sin = rng.choice([True, False])
            c = rng.randint(2, 5)
            m = rng.randint(1, 5)
            if use_sin:
                L = sp.sqrt(sp.pi / c)
                integrand = m * sp.sin(c * Y ** 2)
                ans = sp.Rational(m, c)
                f_num = lambda x, y, _m=m, _c=c: _m * math.sin(_c * y * y)
                w_list = [
                    (sp.Rational(m, 2 * c), "calculation",
                     r"Evaluating $-\cos(\pi)+\cos(0)$ gives $2$, not $1$."),
                    (-sp.Rational(m, c), "sign",
                     r"The antiderivative of $\sin u$ is $-\cos u$, so a missing minus sign flips the answer."),
                    (sp.Rational(2 * m, c), "calculation",
                     rf"This omits the factor $\frac{{1}}{{2}}$ from $du={2*c}y\,dy$."),
                    (sp.Integer(m), "calculation",
                     rf"This omits the factor $\frac{{1}}{{{c}}}$ from $du={2*c}y\,dy$."),
                ]
                last = rf"\frac{{{m}}}{{{2*c}}}\int_0^{{\pi}}\sin u\,du=\frac{{{m}}}{{{2*c}}}\left(-\cos\pi+\cos 0\right)"
            else:
                L = sp.sqrt(sp.pi / (2 * c))
                integrand = m * sp.cos(c * Y ** 2)
                ans = sp.Rational(m, 2 * c)
                f_num = lambda x, y, _m=m, _c=c: _m * math.cos(_c * y * y)
                w_list = [
                    (sp.Rational(m, c), "calculation",
                     rf"This omits the factor $\frac{{1}}{{2}}$ from the substitution $u={c}y^2$, $du={2*c}y\,dy$."),
                    (-sp.Rational(m, 2 * c), "sign",
                     r"The antiderivative of $\cos u$ is $+\sin u$, not $-\sin u$."),
                    (sp.Rational(m, 2), "calculation",
                     rf"This omits the factor $\frac{{1}}{{{c}}}$ from $du={2*c}y\,dy$."),
                    (sp.Rational(m, 4 * c), "calculation",
                     "This divides by an extra factor of $2$ during the $u$-substitution."),
                ]
                last = rf"\frac{{{m}}}{{{2*c}}}\int_0^{{\pi/2}}\cos u\,du=\frac{{{m}}}{{{2*c}}}\left(\sin\frac{{\pi}}{{2}}-\sin 0\right)"
            orig = [(("y", "x"), (0, L), (X, L))]
            sol = [
                rf"The region is the triangle $0\le x\le {ltex(L)}$, $x\le y\le {ltex(L)}$, which rewrites as $0\le y\le {ltex(L)}$, $0\le x\le y$.",
                rf"Integrating in $x$ first gives $\int_0^{{{ltex(L)}}} {ltex(Y * integrand)}\,dy$.",
                rf"With $u={c}y^2$, $du={2*c}y\,dy$, this becomes ${last}={ltex(ans)}$.",
            ]
            hints = [
                rf"Sketch the region $0\le x\le y\le {ltex(L)}$ and rewrite the integral in $dx\,dy$ order.",
                rf"Use the substitution $u={c}y^2$ after performing the inner $x$-integral.",
            ]
        elif tpl == 2:
            k = rng.randint(2, 5)
            m = rng.randint(1, 5)
            L = sp.pi / k
            integrand = m * sp.sin(k * Y) / Y
            ans = sp.Rational(2 * m, k)
            orig = [(("y", "x"), (0, L), (X, L))]
            f_num = lambda x, y, _m=m, _k=k: _m * math.sin(_k * y) / y
            w_list = [
                (sp.Rational(m, k), "calculation",
                 rf"Evaluating $[-\cos({k}y)]_0^{{\pi/{k}}}$ gives $1-(-1)=2$, not $1$."),
                (-sp.Rational(2 * m, k), "sign",
                 rf"The antiderivative of $\sin({k}y)$ is $-\frac{{1}}{{{k}}}\cos({k}y)$, so dropping the sign negates the result."),
                (sp.Integer(2 * m), "calculation",
                 rf"This omits the factor $\frac{{1}}{{{k}}}$ when integrating $\sin({k}y)$."),
                (sp.Rational(m, 2 * k), "calculation",
                 "This divides by $2$ instead of multiplying by $2$ at the limits $0$ and $\\pi$."),
            ]
            sol = [
                rf"The region $0\le x\le {ltex(L)}$, $x\le y\le {ltex(L)}$ becomes $0\le y\le {ltex(L)}$, $0\le x\le y$ in $dx\,dy$ order.",
                rf"The inner integral $\int_0^y {ltex(integrand)}\,dx = {ltex(m * sp.sin(k * Y))}$ cancels the factor of $y$ in the denominator.",
                rf"Integrating ${ltex(m * sp.sin(k * Y))}$ from $0$ to ${ltex(L)}$ gives $\frac{{{m}}}{{{k}}}\left(-\cos\pi+\cos 0\right)={ltex(ans)}$.",
            ]
            hints = [
                r"Reverse the order to $dx\,dy$ so the inner integral produces a factor of $y$ that cancels the denominator.",
                r"Watch the signs when evaluating $-\cos(\pi) - (-\cos(0))$.",
            ]
        else:
            a, b = rng.choice([(2, 1), (3, 9), (4, 36)])
            m = rng.choice([1, 2, 3, 6])
            integrand = m * sp.sqrt(X ** 3 + b)
            hi_val = sp.Integer(a ** 3 + b)
            lo_val = sp.Integer(b)
            ans = sp.Rational(2 * m, 9) * (sp.sqrt(hi_val) ** 3 - sp.sqrt(lo_val) ** 3)
            orig = [(("x", "y"), (0, a ** 2), (sp.sqrt(Y), a))]
            f_num = lambda x, y, _m=m, _b=b: _m * math.sqrt(x * x * x + _b)
            w_list = [
                (sp.Rational(2 * m, 3) * (sp.sqrt(hi_val) ** 3 - sp.sqrt(lo_val) ** 3), "calculation",
                 rf"This omits the factor $\frac{{1}}{{3}}$ from $u=x^3+{b}$, $du=3x^2\,dx$."),
                (sp.Rational(2 * m, 9) * sp.sqrt(hi_val) ** 3, "algebra",
                 rf"This drops the lower-limit value at $x=0$, where $u={b}$ is nonzero."),
                (sp.Rational(m, 3) * (sp.sqrt(hi_val) ** 3 - sp.sqrt(lo_val) ** 3), "calculation",
                 r"The power rule on $u^{1/2}$ multiplies by $\frac{2}{3}$, not $1$."),
                (-ans, "sign",
                 "Reversing the inner limits negates the value of the integral."),
            ]
            sol = [
                rf"The region $0\le y\le {a**2}$, $\sqrt{{y}}\le x\le {a}$ is bounded below by $y=0$ and above by $y=x^2$ for $0\le x\le {a}$.",
                rf"Reversing to $dy\,dx$ gives $\int_0^{{{a}}}\int_0^{{x^2}} {ltex(integrand)}\,dy\,dx = \int_0^{{{a}}} {ltex(X**2 * integrand)}\,dx$.",
                rf"Substitute $u=x^3+{b}$, $du=3x^2\,dx$ to get $\frac{{{2*m}}}{{9}}\left(({a**3+b})^{{3/2}}-({b})^{{3/2}}\right)={ltex(ans)}$.",
            ]
            hints = [
                rf"Sketch $0\le y\le {a**2}$ and $\sqrt{{y}}\le x\le {a}$, then rewrite in $dy\,dx$ order.",
                rf"After integrating in $y$, substitute $u=x^3+{b}$.",
            ]

        vals = [ans, *[w[0] for w in w_list]]
        if len({sp.simplify(v) for v in vals}) == 5:
            chk_val = _eval_2d_terms(orig, f_num, rule=_SGL24)
            if chk_val is not None and _close(float(sp.N(ans)), chk_val, tol=1e-9):
                break

    return Q(
        stem=rf"Evaluate the double integral {_int2_tex(orig, ltex(integrand))}.",
        answer=ans,
        distractors=w_list,
        solution=sol,
        idea="When an inner integral has no elementary antiderivative, reversing the order of integration often introduces the missing factor for substitution.",
        hints=hints,
        check=chk_val,
    )


# ---------------------------------------------------------------------------
# 3. Level 2 | order-reversal | equivalent | Curvilinear region order reversal
# ---------------------------------------------------------------------------
@family("int_order.curvilinear_reverse", ["order-reversal", "double-general"], 2, "equivalent", 90,
        "Reversing the order over a curved region")
def curvilinear_reverse(rng):
    while True:
        cfg = rng.randint(0, 4)
        if cfg == 0:
            a = rng.randint(2, 4)
            c = rng.randint(1, 3)
            H = c * a * a
            orig = [(("y", "x"), (0, a), (c * X ** 2, H))]
            ans = [(("x", "y"), (0, H), (0, sp.sqrt(Y / c)))]
            wrongs = [
                ([(("x", "y"), (0, H), (sp.sqrt(Y / c), a))], "region",
                 "This describes the region below the parabola rather than above it."),
                ([(("x", "y"), (0, a), (0, sp.sqrt(Y / c)))], "region",
                 rf"The outer $y$-limit should go up to $y={H}$, not the $x$-limit ${a}$."),
                ([(("x", "y"), (c * X ** 2, H), (0, a))], "region",
                 "This swaps the integral signs without inverting the boundary curve, leaving $x$ in the outer limits."),
                ([(("x", "y"), (0, H), (0, c * Y ** 2))], "algebra",
                 rf"Solving $y={ltex(c*X**2)}$ for $x\ge 0$ gives $x={ltex(sp.sqrt(Y/c))}$, not ${ltex(c*Y**2)}$."),
            ]
            target_order = r"$dx\,dy$"
            sol = [
                rf"The region $R$ lies above $y={ltex(c*X**2)}$ and below $y={H}$ for $0\le x\le {a}$.",
                rf"Across $R$, $y$ runs from $0$ to ${H}$. Solving $y={ltex(c*X**2)}$ for $x\ge 0$ gives $0\le x\le {ltex(sp.sqrt(Y/c))}$.",
                rf"Hence the equivalent integral is {_int2_tex(ans)}.",
            ]
        elif cfg == 1:
            a = rng.randint(2, 4)
            c = rng.randint(1, 3)
            H = c * a * a
            orig = [(("y", "x"), (0, a), (0, c * X ** 2))]
            ans = [(("x", "y"), (0, H), (sp.sqrt(Y / c), a))]
            wrongs = [
                ([(("x", "y"), (0, H), (0, sp.sqrt(Y / c)))], "region",
                 "This integrates over the region above the parabola instead of the region below it."),
                ([(("x", "y"), (0, a), (sp.sqrt(Y / c), a))], "region",
                 rf"The outer $y$-limit should be ${H}$, not the $x$-bound ${a}$."),
                ([(("x", "y"), (0, H), (a, sp.sqrt(Y / c)))], "sign",
                 "The inner limits run from right to left, which negates the integral."),
                ([(("x", "y"), (0, H), (c * Y ** 2, a))], "algebra",
                 rf"Inverting $y={ltex(c*X**2)}$ requires a square root, giving $x={ltex(sp.sqrt(Y/c))}$."),
            ]
            target_order = r"$dx\,dy$"
            sol = [
                rf"The region $R$ lies between $y=0$ and $y={ltex(c*X**2)}$ for $0\le x\le {a}$.",
                rf"Thus $0\le y\le {H}$, and horizontal slices enter at $x={ltex(sp.sqrt(Y/c))}$ and exit at $x={a}$.",
                rf"Hence the equivalent integral is {_int2_tex(ans)}.",
            ]
        elif cfg == 2:
            a = rng.randint(2, 3)  # a = 1 would print a distractor with limits from 1 to 1
            c = rng.randint(1, 2)
            H = sp.exp(c * a)
            orig = [(("y", "x"), (0, a), (sp.exp(c * X), H))]
            ans = [(("x", "y"), (1, H), (0, sp.log(Y) / c))]
            wrongs = [
                ([(("x", "y"), (0, H), (0, sp.log(Y) / c))], "region",
                 r"At $x=0$, $y=e^0=1$, so the lower outer limit is $1$, not $0$ (and $\ln y<0$ on $(0,1)$)."),
                ([(("x", "y"), (1, H), (sp.log(Y) / c, a))], "region",
                 "This describes the region below the exponential curve instead of above it."),
                ([(("x", "y"), (1, a), (0, sp.log(Y) / c))], "region",
                 rf"The upper outer limit for $y$ is ${ltex(H)}$, not ${a}$."),
                ([(("x", "y"), (1, H), (0, sp.exp(c * Y)))], "algebra",
                 rf"Solving $y={ltex(sp.exp(c*X))}$ for $x$ requires a logarithm, not another exponential."),
            ]
            target_order = r"$dx\,dy$"
            sol = [
                rf"The region $R$ satisfies $0\le x\le {a}$ and ${ltex(sp.exp(c*X))}\le y\le {ltex(H)}$.",
                rf"At $x=0$, $y=1$, so $1\le y\le {ltex(H)}$. Solving $y={ltex(sp.exp(c*X))}$ gives $0\le x\le {ltex(sp.log(Y)/c)}$.",
                rf"Hence the equivalent integral is {_int2_tex(ans)}.",
            ]
        elif cfg == 3:
            a = rng.randint(2, 3)  # a = 1 would print a distractor with limits from 1 to 1
            E = sp.exp(a)
            orig = [(("y", "x"), (1, E), (0, sp.log(X)))]
            ans = [(("x", "y"), (0, a), (sp.exp(Y), E))]
            wrongs = [
                ([(("x", "y"), (0, a), (1, sp.exp(Y)))], "region",
                 "This integrates over the region above $y=\\ln x$ instead of below it."),
                ([(("x", "y"), (0, E), (sp.exp(Y), E))], "region",
                 rf"When $x={ltex(E)}$, $y=\ln({ltex(E)})={a}$, so the outer upper limit is ${a}$, not ${ltex(E)}$."),
                ([(("x", "y"), (0, a), (sp.log(Y), E))], "algebra",
                 r"Inverting $y=\ln x$ gives $x=e^y$, not $x=\ln y$."),
                ([(("x", "y"), (1, a), (sp.exp(Y), E))], "region",
                 r"At $x=1$, $y=\ln 1=0$, so $y$ starts at $0$, not $1$."),
            ]
            target_order = r"$dx\,dy$"
            sol = [
                rf"The region $R$ satisfies $1\le x\le {ltex(E)}$ and $0\le y\le \ln x$.",
                rf"Since $\ln 1=0$ and $\ln({ltex(E)})={a}$, we have $0\le y\le {a}$ and $e^y\le x\le {ltex(E)}$.",
                rf"Hence the equivalent integral is {_int2_tex(ans)}.",
            ]
        else:
            m = rng.randint(2, 5)
            orig = [(("y", "x"), (0, m), (X ** 2, m * X))]
            ans = [(("x", "y"), (0, m * m), (Y / m, sp.sqrt(Y)))]
            wrongs = [
                ([(("x", "y"), (0, m * m), (sp.sqrt(Y), Y / m))], "sign",
                 rf"On $0\le y\le {m*m}$, $y/{m}\le \sqrt{{y}}$, so swapping them flips the sign."),
                ([(("x", "y"), (0, m), (Y / m, sp.sqrt(Y)))], "region",
                 rf"The curves meet at $({m},{m*m})$, so $y$ goes up to ${m*m}$, not ${m}$."),
                ([(("x", "y"), (0, m * m), (0, sp.sqrt(Y)))], "region",
                 rf"The left boundary is the line $x=y/{m}$, not the $y$-axis $x=0$."),
                ([(("x", "y"), (0, m * m), (Y ** 2, m * Y))], "algebra",
                 rf"The boundary equations $y=x^2$ and $y={m}x$ were not solved for $x$."),
            ]
            target_order = r"$dx\,dy$"
            sol = [
                rf"The curves $y=x^2$ and $y={m}x$ intersect at $(0,0)$ and $({m},{m*m})$, with $x^2\le y\le {m}x$ between them.",
                rf"For fixed $y\in[0,{m*m}]$, horizontal slices enter at the line $x=y/{m}$ and exit at the parabola $x=\sqrt{{y}}$.",
                rf"Hence the equivalent integral is {_int2_tex(ans)}.",
            ]

        cands = [ans, *[w[0] for w in wrongs]]
        opts = [_int2_tex(c) for c in cands]
        chk = _check_2d_equiv(orig, cands)
        if len(set(opts)) == 5 and chk() == [True, False, False, False, False]:
            break

    return Q(
        stem=rf"Assume $f(x,y)$ is continuous on the region of integration. Which iterated integral in the order {target_order} is equal to {_int2_tex(orig)}?",
        answer=opts[0],
        distractors=[(opts[i + 1], wrongs[i][1], wrongs[i][2]) for i in range(4)],
        solution=sol,
        idea="Invert each boundary curve cleanly on the domain of the region, and check the outer limits at the intersection points.",
        hints=[
            "Sketch the bounding curves and find where they intersect.",
            "Solve each boundary equation for the new inner variable and check which curve is on the left versus the right.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 4. Level 3 | order-reversal | equivalent | Combine sum of two integrals into one
# ---------------------------------------------------------------------------
@family("int_order.combine_two_to_one", ["order-reversal", "double-general"], 3, "equivalent", 120,
        "Combining two iterated integrals into one")
def combine_two_to_one(rng):
    while True:
        cfg = rng.randint(0, 2)
        if cfg == 0:
            m1, m2, h = rng.choice([(1, 2, 2), (2, 1, 2), (1, 3, 3), (3, 1, 3), (2, 3, 6), (3, 2, 6),
                                    (1, 2, 4), (2, 1, 4), (2, 4, 4), (4, 2, 4)])
            a, b = h // m1, h // m2
            w = a + b
            if w == h:
                continue
            orig = [
                (("y", "x"), (0, a), (0, m1 * X)),
                (("y", "x"), (a, w), (0, sp.expand(h - m2 * (X - a)))),
            ]
            ans = [(("x", "y"), (0, h), (Y / m1, w - Y / m2))]
            wrongs = [
                ([(("x", "y"), (0, h), (w - Y / m2, Y / m1))], "sign",
                 "The left and right boundary curves are swapped, which reverses the sign."),
                ([(("x", "y"), (0, h), (0, w - Y / m2))], "region",
                 rf"The left boundary is the slanted line $x={ltex(Y/m1)}$, not the $y$-axis $x=0$."),
                ([(("x", "y"), (0, w), (Y / m1, w - Y / m2))], "region",
                 rf"The outer $y$-limit reaches the peak height ${h}$, not the base width ${w}$."),
                ([(("x", "y"), (0, h), (Y / m1, a - Y / m2))], "algebra",
                 rf"The right edge hits the $x$-axis at $x={w}$, so solving $y={ltex(sp.expand(h-m2*(X-a)))}$ gives $x={ltex(w-Y/m2)}$, not $x={ltex(a-Y/m2)}$."),
            ]
            sol = [
                rf"The first integral covers the triangle under $y={ltex(m1*X)}$ on $[0,{a}]$ and the second covers the triangle under $y={ltex(sp.expand(h-m2*(X-a)))}$ on $[{a},{w}]$.",
                rf"Together they form a single triangle with vertices $(0,0)$, $({w},0)$, and $({a},{h})$.",
                rf"Slicing horizontally gives $0\le y\le {h}$ and ${ltex(Y/m1)}\le x\le {ltex(w-Y/m2)}$, so the combined integral is {_int2_tex(ans)}.",
            ]
        elif cfg == 1:
            a, m = rng.choice([(2, 1), (2, 2), (2, 4), (3, 1), (3, 3), (1, 1)])
            h = a * a
            w = a + h // m
            orig = [
                (("y", "x"), (0, a), (0, X ** 2)),
                (("y", "x"), (a, w), (0, sp.expand(h - m * (X - a)))),
            ]
            ans = [(("x", "y"), (0, h), (sp.sqrt(Y), w - Y / m))]
            wrongs = [
                ([(("x", "y"), (0, h), (0, w - Y / m))], "region",
                 r"The left edge of the combined region is the parabola $x=\sqrt{y}$, not $x=0$."),
                ([(("x", "y"), (0, h), (Y ** 2, w - Y / m))], "algebra",
                 r"Solving $y=x^2$ for $x\ge 0$ gives $x=\sqrt{y}$, not $x=y^2$."),
                ([(("x", "y"), (0, h), (w - Y / m, sp.sqrt(Y)))], "sign",
                 "The inner limits are swapped from right to left, negating the integral."),
                ([(("x", "y"), (0, h), (sp.sqrt(Y), a + Y / m))], "algebra",
                 rf"The right edge slopes downward from $({a},{h})$ to $({w},0)$, giving $x={ltex(w-Y/m)}$, not $x={ltex(a+Y/m)}$."),
            ]
            sol = [
                rf"The first piece lies under $y=x^2$ on $[0,{a}]$ and the second lies under $y={ltex(sp.expand(h-m*(X-a)))}$ on $[{a},{w}]$, meeting at $({a},{h})$.",
                rf"For each $y\in[0,{h}]$, a horizontal slice runs from $x=\sqrt{{y}}$ on the left to $x={ltex(w-Y/m)}$ on the right.",
                rf"Thus the combined integral is {_int2_tex(ans)}.",
            ]
        else:
            m1, m2, w = rng.choice([(1, 2, 2), (2, 1, 2), (1, 3, 3), (3, 1, 3), (2, 3, 6), (3, 2, 6), (1, 2, 4), (2, 1, 4)])
            b, c = w // m1, w // m2
            H = b + c
            if H == w:
                continue
            orig = [
                (("x", "y"), (0, b), (0, m1 * Y)),
                (("x", "y"), (b, H), (0, sp.expand(w - m2 * (Y - b)))),
            ]
            ans = [(("y", "x"), (0, w), (X / m1, H - X / m2))]
            wrongs = [
                ([(("y", "x"), (0, w), (H - X / m2, X / m1))], "sign",
                 "The lower and upper $y$-limits are reversed, negating the integral."),
                ([(("y", "x"), (0, w), (0, H - X / m2))], "region",
                 rf"The bottom edge of the triangle is $y={ltex(X/m1)}$, not $y=0$."),
                ([(("y", "x"), (0, H), (X / m1, H - X / m2))], "region",
                 rf"The outer $x$-limit stops at the rightmost vertex $x={w}$, not at $y={H}$."),
                ([(("y", "x"), (0, w), (X / m1, b - X / m2))], "algebra",
                 rf"The upper edge meets the $y$-axis at $y={H}$, so $y={ltex(H-X/m2)}$, not $y={ltex(b-X/m2)}$."),
            ]
            sol = [
                rf"The two $dx\,dy$ integrals glue along $y={b}$ to form a triangle with vertices $(0,0)$, $(0,{H})$, and $({w},{b})$.",
                rf"Slicing vertically gives $0\le x\le {w}$, from $y={ltex(X/m1)}$ at the bottom to $y={ltex(H-X/m2)}$ at the top.",
                rf"Thus the combined integral is {_int2_tex(ans)}.",
            ]

        cands = [ans, *[w[0] for w in wrongs]]
        opts = [_int2_tex(c) for c in cands]
        chk = _check_2d_equiv(orig, cands)
        if len(set(opts)) == 5 and chk() == [True, False, False, False, False]:
            break

    return Q(
        stem=rf"Let $f(x,y)$ be continuous on the plane. Combine {_int2_tex(orig)} into a single iterated integral by reversing the order of integration.",
        answer=opts[0],
        distractors=[(opts[i + 1], wrongs[i][1], wrongs[i][2]) for i in range(4)],
        solution=sol,
        idea="When two adjacent integrals share an edge, sketching their union often reveals a single region that needs only one integral in the opposite order.",
        hints=[
            "Sketch each integral's region on the same axes and find where their boundaries meet.",
            "Slice the combined region in the opposite direction so each slice has a single entrance curve and a single exit curve.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 5. Level 4 | order-reversal | order-change | Reverse a single integral that splits into two
# ---------------------------------------------------------------------------
@family("int_order.split_one_to_two", ["order-reversal", "double-general"], 4, "order-change", 150,
        "Reversing an integral that splits into two")
def split_one_to_two(rng):
    while True:
        cfg = rng.randint(0, 1)
        if cfg == 0:
            m1, m2, h = rng.choice([(1, 2, 2), (2, 1, 2), (1, 3, 3), (3, 1, 3), (2, 3, 6), (3, 2, 6),
                                    (1, 2, 4), (2, 1, 4), (1, 4, 4), (4, 1, 4)])
            a, b = h // m1, h // m2
            w = a + b
            mid = sp.Rational(w, 2)
            orig = [(("x", "y"), (0, h), (Y / m1, w - Y / m2))]
            ans = [
                (("y", "x"), (0, a), (0, m1 * X)),
                (("y", "x"), (a, w), (0, sp.expand(m2 * (w - X)))),
            ]
            wrongs = [
                ([(("y", "x"), (0, mid), (0, m1 * X)),
                  (("y", "x"), (mid, w), (0, sp.expand(m2 * (w - X))))], "region",
                 rf"The two top edges meet at $x={a}$, not at the midpoint $x={ltex(mid)}$."),
                ([(("y", "x"), (0, a), (0, m1 * X)),
                  (("y", "x"), (a, w), (0, h))], "region",
                 rf"On $[{a},{w}]$, the top boundary slopes down along $y={ltex(sp.expand(m2*(w-X)))}$, not the horizontal line $y={h}$."),
                ([(("y", "x"), (0, a), (0, m1 * X)),
                  (("y", "x"), (a, w), (0, m2 * X))], "algebra",
                 rf"Solving $x={ltex(w - Y/m2)}$ for $y$ gives $y={ltex(sp.expand(m2*(w-X)))}$, not $y={ltex(m2*X)}$."),
                ([(("y", "x"), (0, a), (m1 * X, h)),
                  (("y", "x"), (a, w), (sp.expand(m2 * (w - X)), h))], "region",
                 "This integrates over the upper complementary triangles inside the bounding rectangle instead of the triangle below the lines."),
            ]
            sol = [
                rf"The region $R$ is bounded by $y=0$, $x={ltex(Y/m1)}$ (i.e., $y={ltex(m1*X)}$), and $x={ltex(w-Y/m2)}$ (i.e., $y={ltex(sp.expand(m2*(w-X)))}$).",
                rf"The two slanted lines meet at the apex $({a},{h})$, where the top boundary switches formulas.",
                rf"Splitting at $x={a}$ gives {_int2_tex(ans)}.",
            ]
        else:
            a, m = rng.choice([(2, 1), (2, 4), (3, 1), (4, 2), (4, 8)])
            h = a * a
            w = a + h // m
            mid = sp.Rational(w, 2)
            orig = [(("x", "y"), (0, h), (sp.sqrt(Y), w - Y / m))]
            ans = [
                (("y", "x"), (0, a), (0, X ** 2)),
                (("y", "x"), (a, w), (0, sp.expand(m * (w - X)))),
            ]
            wrongs = [
                ([(("y", "x"), (0, mid), (0, X ** 2)),
                  (("y", "x"), (mid, w), (0, sp.expand(m * (w - X))))], "region",
                 rf"The parabola and line meet at $x={a}$, not at the midpoint $x={ltex(mid)}$."),
                ([(("y", "x"), (0, a), (0, sp.sqrt(X))),
                  (("y", "x"), (a, w), (0, sp.expand(m * (w - X))))], "algebra",
                 r"Solving $x=\sqrt{y}$ for $y$ gives $y=x^2$, not $y=\sqrt{x}$."),
                ([(("y", "x"), (0, a), (0, X ** 2)),
                  (("y", "x"), (a, w), (0, h))], "region",
                 rf"On $[{a},{w}]$, the upper boundary is the slanted line $y={ltex(sp.expand(m*(w-X)))}$, not the constant $y={h}$."),
                ([(("y", "x"), (0, a), (X ** 2, h)),
                  (("y", "x"), (a, w), (sp.expand(m * (w - X)), h))], "region",
                 "This integrates over the upper complement inside the bounding rectangle instead of the region below the two curves."),
            ]
            sol = [
                rf"At $y={h}$, the left curve $x=\sqrt{{y}}$ and the right line $x={ltex(w-Y/m)}$ meet at $({a},{h})$.",
                rf"For $0\le x\le {a}$, vertical slices run from $y=0$ to $y=x^2$; for ${a}\le x\le {w}$, they run from $y=0$ to $y={ltex(sp.expand(m*(w-X)))}$.",
                rf"Splitting at $x={a}$ gives {_int2_tex(ans)}.",
            ]

        cands = [ans, *[w[0] for w in wrongs]]
        opts = [_int2_tex(c) for c in cands]
        chk = _check_2d_equiv(orig, cands)
        if len(set(opts)) == 5 and chk() == [True, False, False, False, False]:
            break

    return Q(
        stem=rf"Let $f(x,y)$ be continuous on the plane. Rewrite {_int2_tex(orig)} in the reverse order $dy\,dx$ as a sum of two iterated integrals.",
        answer=opts[0],
        distractors=[(opts[i + 1], wrongs[i][1], wrongs[i][2]) for i in range(4)],
        solution=sol,
        idea="Whenever the top or bottom boundary changes formula at a corner, reversing the order requires splitting the outer interval at that corner.",
        hints=[
            "Sketch the region by setting the left and right boundary curves equal to find where they meet.",
            "Split the $x$-interval at the $x$-coordinate of the top vertex.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 6. Level 3 | order-reversal | reverse | Recover unknown bounds from reversed integral
# ---------------------------------------------------------------------------
@family("int_order.recover_reversed_params", ["order-reversal", "double-general"], 3, "reverse", 120,
        "Recovering unknown bounds from a reversed integral")
def recover_reversed_params(rng):
    while True:
        m1, m2 = rng.choice([(2, 3), (2, 5), (3, 4), (3, 5), (4, 5), (4, 6), (4, 7), (5, 6)])
        a = rng.randint(1, 4)
        H = m2 * a
        b = sp.Rational(H, m1)
        p = sp.Rational(1, m2)
        q = sp.Rational(1, m1)
        ans = sp.Tuple(b, p, q)
        wrongs = [
            (sp.Tuple(b, q, p), "region",
             rf"Since ${m1}<{m2}$, the line $x=y/{m2}$ lies to the left of $x=y/{m1}$, so $p<q$."),
            (sp.Tuple(b, sp.Integer(m1), sp.Integer(m2)), "algebra",
             rf"This uses the slopes directly instead of solving $y={m1}x$ and $y={m2}x$ for $x$ in terms of $y$."),
            (sp.Tuple(sp.Integer(H), p, q), "region",
             rf"The rightmost corner satisfies ${m1}b={H}$, not $b={H}$."),
            (sp.Tuple(sp.Integer(2 * a), p, q), "misread",
             rf"This assumes the two $x$-subintervals have equal width instead of intersecting $y={H}$ with $y={m1}x$."),
        ]
        if len({ans, *[w[0] for w in wrongs]}) == 5:
            break

    # Independent check: recover (b, p, q) symbolically from moment identities for f = 1, y, x.
    bs = sp.Symbol("b_sym", positive=True)
    area_lhs = sp.integrate(m2 * X - m1 * X, (X, 0, a)) + sp.integrate(H - m1 * X, (X, a, bs))
    my_lhs = sp.integrate(sp.Rational(1, 2) * ((m2 * X) ** 2 - (m1 * X) ** 2), (X, 0, a)) + \
        sp.integrate(sp.Rational(1, 2) * (H ** 2 - (m1 * X) ** 2), (X, a, bs))
    mx_lhs = sp.integrate(X * (m2 * X - m1 * X), (X, 0, a)) + sp.integrate(X * (H - m1 * X), (X, a, bs))
    b_sol = [r for r in sp.solve(sp.Eq(3 * my_lhs, 2 * H * area_lhs), bs) if r > a][0]
    diff_qp = sp.simplify(2 * area_lhs.subs(bs, b_sol) / H ** 2)
    sum_qp = sp.simplify((6 * mx_lhs.subs(bs, b_sol) / H ** 3) / diff_qp)
    p_sol = sp.simplify((sum_qp - diff_qp) / 2)
    q_sol = sp.simplify((sum_qp + diff_qp) / 2)
    chk = sp.Tuple(b_sol, p_sol, q_sol)

    lhs_tex = _int2_tex([(("y", "x"), (0, a), (m1 * X, m2 * X)), (("y", "x"), (a, sp.Symbol("b")), (m1 * X, H))])
    rhs_tex = r"$\int_0^{" + str(H) + r"} \int_{py}^{qy} f(x,y)\,dx\,dy$"
    return Q(
        stem=(
            rf"Let $b>{a}$, $p>0$ and $q>0$ be constants such that for every continuous function $f(x,y)$, "
            rf"{lhs_tex} equals {rhs_tex}. Find the ordered triple $(b, p, q)$."
        ),
        answer=ans,
        distractors=wrongs,
        solution=[
            rf"The left-hand side integrates over the region bounded below by $y={m1}x$, above by $y={m2}x$ on $[0,{a}]$, and above by $y={H}$ on $[{a},b]$.",
            rf"For this union to match the single triangle $0\le y\le {H}$, $py\le x\le qy$ with no vertical right wall, the lower line $y={m1}x$ must meet $y={H}$ at $x=b$, so $b={ltex(b)}$.",
            rf"Solving $y={m2}x$ and $y={m1}x$ for $x$ gives $x={ltex(p)}y$ on the left and $x={ltex(q)}y$ on the right, so $(b,p,q)={ltex(ans)}$.",
        ],
        idea="When two $dy\\,dx$ integrals combine into a single triangular $dx\\,dy$ integral, the outer corner must lie on the intersection of the top and bottom boundary lines.",
        hints=[
            rf"Sketch the region bounded by $y={m1}x$, $y={m2}x$, and $y={H}$; where do $y={m1}x$ and $y={H}$ intersect?",
            r"Solve both slanted line equations for $x$ in terms of $y$ to identify $p$ and $q$.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 7. Level 4 | order-reversal | find-error | Identify the error in a reversed 2D integral
# ---------------------------------------------------------------------------
@family("int_order.find_error_2d", ["order-reversal", "double-general"], 4, "find-error", 105,
        "Finding the error in a reversed double integral")
def find_error_2d(rng):
    scen = rng.randint(0, 3)
    a = rng.randint(1, 3)
    c = rng.randint(1, 3)
    if scen == 0:
        H = c * a * a
        orig = [(("y", "x"), (-a, a), (c * X ** 2, H))]
        stud = [(("x", "y"), (0, H), (0, sp.sqrt(Y / c)))]
        box = [(("y", "x"), (-a, a), (0, H))]
        pos_orig = [(("y", "x"), (0, a), (c * X ** 2, H))]
        neg_orig = [(("y", "x"), (-a, 0), (c * X ** 2, H))]
        sol = [
            rf"The region $R$ spans $-{a}\le x\le {a}$, so solving $y={ltex(c*X**2)}$ for $x$ gives two branches: $-{ltex(sp.sqrt(Y/c))}\le x\le {ltex(sp.sqrt(Y/c))}$.",
            rf"Replacing the lower limit by $0$ drops the left half ($x<0$) of the parabola.",
            "The lower inner limit omits the left half ($x<0$) of the region, so $J$ integrates only over the right half of $R$.",
        ]
    elif scen == 1:
        H = c * a * a
        orig = [(("y", "x"), (0, a), (c * X ** 2, H))]
        stud = [(("x", "y"), (0, H), (sp.sqrt(Y / c), 0))]
        box = [(("y", "x"), (0, a), (0, H))]
        pos_orig = orig
        neg_orig = []
        sol = [
            rf"On $0\le y\le {H}$, horizontal slices of $R$ run from $x=0$ on the left to $x={ltex(sp.sqrt(Y/c))}$ on the right.",
            rf"The student wrote the inner limits from ${ltex(sp.sqrt(Y/c))}$ down to $0$, which reverses the orientation of every slice.",
            "The inner limits are reversed, so $J=-I$ for every continuous function $f$.",
        ]
    elif scen == 2:
        H = c * a * a
        orig = [(("y", "x"), (0, a), (0, c * X ** 2))]
        stud = [(("x", "y"), (0, H), (0, sp.sqrt(Y / c)))]
        box = [(("y", "x"), (0, a), (0, H))]
        pos_orig = orig
        neg_orig = []
        sol = [
            rf"The original region $R$ lies below the parabola $y={ltex(c*X**2)}$ for $0\le x\le {a}$, so horizontal slices run from $x={ltex(sp.sqrt(Y/c))}$ to $x={a}$.",
            rf"Integrating from $x=0$ to $x={ltex(sp.sqrt(Y/c))}$ instead covers the region above the parabola inside $[0,{a}]\times[0,{H}]$.",
            "The inner limits describe the complementary region inside the bounding rectangle instead of $R$.",
        ]
    else:
        k = rng.randint(2, 4)
        H = k * a
        orig = [(("y", "x"), (0, a), (k * X, H))]
        stud = [(("x", "y"), (k * X, H), (0, a))]
        box = [(("y", "x"), (0, a), (0, H))]
        pos_orig = orig
        neg_orig = []
        sol = [
            "In a valid iterated integral, the outer limits of integration must be constants.",
            rf"The student simply swapped the two integral signs, leaving ${k}x$ in the outer limit of $J$.",
            "The outer limits still contain a variable, so $J$ is not a valid iterated integral.",
        ]

    claims = [
        ("The lower inner limit omits the left half ($x<0$) of the region, so $J$ integrates only over the right half of $R$.",
         "region", "Here $R$ lies entirely in $x\\ge 0$, so there is no left half to omit."),
        ("The inner limits are reversed, so $J=-I$ for every continuous function $f$.",
         "sign", "The inner limits of $J$ run from the smaller value up to the larger one, so no sign change occurs."),
        ("The inner limits describe the complementary region inside the bounding rectangle instead of $R$.",
         "region", "This would require $J$ to be a valid integral over exactly the part of the rectangle outside $R$, and it is not."),
        ("The outer limits still contain a variable, so $J$ is not a valid iterated integral.",
         "concept", "Both outer limits of $J$ are constants, so $J$ is a valid iterated integral."),
        ("$J$ is equivalent to $I$ for every continuous function $f$.",
         "misread", "For $f(x,y)=1$, $I$ is the area of $R$, and $J$ does not give that number."),
    ]

    order_idx = [scen] + [i for i in range(5) if i != scen]
    opts = [claims[i][0] for i in order_idx]
    distractors = [(claims[i][0], claims[i][1], claims[i][2]) for i in order_idx[1:]]

    def check():
        o_lo, o_hi = sp.sympify(stud[0][1][0]), sp.sympify(stud[0][1][1])
        outer_has_var = bool(o_lo.free_symbols | o_hi.free_symbols)
        if outer_has_var:
            truth = [False, False, False, True, False]
        else:
            I_vals = [_eval_2d_terms(orig, f) for f in _F2_TESTS]
            J_vals = [_eval_2d_terms(stud, f) for f in _F2_TESTS]
            B_vals = [_eval_2d_terms(box, f) for f in _F2_TESTS]
            P_vals = [_eval_2d_terms(pos_orig, f) for f in _F2_TESTS]
            N_vals = [_eval_2d_terms(neg_orig, f) for f in _F2_TESTS] if neg_orig else [0.0, 0.0]
            has_left = any(abs(v) > 1e-5 for v in N_vals)
            is_right_half = has_left and all(_close(j, p) for j, p in zip(J_vals, P_vals))
            is_neg = all(_close(j, -i) and abs(i) > 1e-5 for i, j in zip(I_vals, J_vals))
            is_comp = (not all(_close(j, i) for i, j in zip(I_vals, J_vals))) and \
                all(_close(i + j, b) for i, j, b in zip(I_vals, J_vals, B_vals))
            is_eq = all(_close(j, i) for i, j in zip(I_vals, J_vals))
            truth = [is_right_half, is_neg, is_comp, False, is_eq]
        return [truth[i] for i in order_idx]

    return Q(
        stem=(
            rf"Let $f(x,y)$ be a continuous function on the plane. To reverse the order of integration in "
            rf"$I = {_int2_tex(orig)[1:-1]}$, a student writes $J = {_int2_tex(stud)[1:-1]}$. "
            rf"Which statement accurately describes the student's work?"
        ),
        answer=opts[0],
        distractors=distractors,
        solution=sol,
        idea="Sketch the region of both integrals and check signs, symmetry branches, and constant outer limits to diagnose order-reversal errors.",
        hints=[
            "First check whether the outer limits of $J$ are constants.",
            "Sketch the region $R$ of $I$ and compare it slice-by-slice against the limits of $J$ (test $f(x,y)=1$ if unsure).",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 8. Level 5 | order-reversal | invalid-use | Fubini's Theorem failure
# ---------------------------------------------------------------------------
@family("int_order.fubini_counterexample", ["order-reversal", "double-general"], 5, "invalid-use", 90,
        "When Fubini's Theorem does not allow order reversal")
def fubini_counterexample(rng):
    kind_f = rng.randint(0, 1)
    k = nz(rng, -3, 3)
    a = rng.randint(1, 4)
    if kind_f == 0:
        f_expr = k * (X ** 2 - Y ** 2) / (X ** 2 + Y ** 2) ** 2
        i1_exact = sp.Rational(k, 4) * sp.pi
        f_num = lambda x, y, _k=k: _k * (x * x - y * y) / ((x * x + y * y) ** 2)
        inner_hint = rf"\frac{{{ltex(k*Y)}}}{{x^2+y^2}}"
    else:
        f_expr = k * (X - Y) / (X + Y) ** 3
        i1_exact = sp.Rational(k, 2)
        f_num = lambda x, y, _k=k: _k * (x - y) / ((x + y) ** 3)
        inner_hint = rf"\frac{{{ltex(k*Y)}}}{{(x+y)^2}}"

    opts = [
        r"$f$ is unbounded near $(0,0)$ and $\iint_R |f(x,y)|\,dA$ diverges, so $f$ fails the continuity and absolute-integrability hypotheses of Fubini's Theorem.",
        r"The region $R$ is not a rectangle, so Fubini's Theorem does not apply.",
        r"$f(y,x)=f(x,y)$ on $R$, which forces the two iterated integrals to have opposite signs.",
        rf"For every $x\in(0,{a}]$, the inner integral $\int_0^{{{a}}} f(x,y)\,dy$ diverges.",
        r"Fubini's Theorem applies only to functions that do not change sign on $R$, and $f$ takes both signs.",
    ]

    def check():
        # Indefinite rational antiderivatives avoid Piecewise branches on x>0, y>0
        F_y = sp.integrate(f_expr, Y)
        inner_expr = sp.simplify(F_y.subs(Y, a) - F_y.subs(Y, 0))
        inner_mid = float(sp.N(inner_expr.subs(X, sp.Rational(a, 2))))
        inner_diverges = not math.isfinite(inner_mid)
        inner_fn = sp.lambdify(X, inner_expr, "math")
        ts, ws = _SGL24
        i1 = a * sum(w * float(inner_fn(a * t)) for t, w in zip(ts, ws))

        F_x = sp.integrate(f_expr, X)
        inner_x = sp.simplify(F_x.subs(X, a) - F_x.subs(X, 0))
        inner_xfn = sp.lambdify(Y, inner_x, "math")
        i2 = a * sum(w * float(inner_xfn(a * t)) for t, w in zip(ts, ws))

        # Test unboundedness & 1/r^2 scaling near origin along ray theta = pi/8
        th = math.pi / 8.0
        s1 = (1e-2 ** 2) * abs(f_num(1e-2 * math.cos(th), 1e-2 * math.sin(th)))
        s2 = (1e-4 ** 2) * abs(f_num(1e-4 * math.cos(th), 1e-4 * math.sin(th)))
        unbounded_non_abs = (abs(f_num(1e-4, 0.0)) > 1e6) and (s1 > 1e-3) and _close(s1, s2, tol=1e-5) and (abs(i1 - i2) > 1e-3)
        not_rect = not (a > 0)
        is_symmetric = _close(f_num(a / 2.0, a / 3.0), f_num(a / 3.0, a / 2.0))
        # The sign claim is false if a sign-changing continuous function has equal iterated integrals
        g = lambda x, y: x - 2.0 * y
        g1 = _eval_2d_terms([(("y", "x"), (0, a), (0, a))], g)
        g2 = _eval_2d_terms([(("x", "y"), (0, a), (0, a))], g)
        sign_rule = not _close(g1, g2)
        return [unbounded_non_abs, not_rect, is_symmetric, inner_diverges, sign_rule]

    return Q(
        stem=(
            rf"Let $R=[0,{a}]\times[0,{a}]$ and define $f(x,y)={ltex(f_expr)}$ for $(x,y)\ne(0,0)$, with $f(0,0)=0$. "
            rf"Both iterated integrals $\int_0^{{{a}}}\int_0^{{{a}}} f(x,y)\,dy\,dx$ and $\int_0^{{{a}}}\int_0^{{{a}}} f(x,y)\,dx\,dy$ converge, "
            rf"yet they give opposite nonzero values (${ltex(i1_exact)}$ and ${ltex(-i1_exact)}$). "
            rf"Why does this not contradict Fubini's Theorem?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "misread", rf"The domain $[0,{a}]\times[0,{a}]$ is a closed square, which is a rectangle."),
            (opts[2], "sign", r"Swapping $x$ and $y$ gives $f(y,x)=-f(x,y)$, not $f(y,x)=f(x,y)$."),
            (opts[3], "calculation", rf"For any fixed $x>0$, the denominator is bounded away from $0$ on $[0,{a}]$, so the inner integral converges."),
            (opts[4], "theorem", r"The theorem has no sign condition: every continuous function on $R$, such as $x-2y$, has equal iterated integrals even if it changes sign."),
        ],
        solution=[
            rf"Using $\frac{{\partial}}{{\partial y}}\left({inner_hint}\right)={ltex(f_expr)}$, the $dy\,dx$ integral evaluates to ${ltex(i1_exact)}$, while antisymmetry $f(y,x)=-f(x,y)$ makes the $dx\,dy$ integral ${ltex(-i1_exact)}$.",
            r"Near $(0,0)$, $|f(r\cos\theta,r\sin\theta)|$ scales like $1/r^2$, so $f$ is unbounded at the origin and $\iint_R |f|\,dA = \infty$.",
            opts[0],
        ],
        idea="Fubini's Theorem requires continuity on the closed region (or convergence of the integral of $|f|$). A singularity at a single corner can make the two iterated orders disagree.",
        hints=[
            rf"Check the hypotheses of Fubini's Theorem on the closed square $[0,{a}]\times[0,{a}]$.",
            r"How does $|f(x,y)|$ behave along a ray $(r\cos\theta, r\sin\theta)$ as $r\to 0^+$?",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 9. Level 1 | triple-order | order-change | All six orders of a tetrahedron
# ---------------------------------------------------------------------------
@family("int_order.tetrahedron_six_orders", ["triple-order", "triple-integrals", "planes"], 1, "order-change", 105,
        "All six orders of integration for a tetrahedron")
def tetrahedron_six_orders(rng):
    while True:
        base_triple = rng.choice([(1, 2, 4), (1, 2, 6), (1, 3, 6), (2, 3, 6), (2, 4, 6), (2, 3, 4)])
        ints = list(base_triple)
        rng.shuffle(ints)
        L = {"x": sp.Integer(ints[0]), "y": sp.Integer(ints[1]), "z": sp.Integer(ints[2])}
        all_orders = list(itertools.permutations(AXES))
        src = rng.choice(all_orders)
        tgt = rng.choice([o for o in all_orders if o != src])

        def tet_term(order):
            v1, v2, v3 = order
            s2, s3 = SYM[v2], SYM[v3]
            return (
                order,
                (0, L[v3]),
                (0, sp.expand(L[v2] * (1 - s3 / L[v3]))),
                (0, sp.expand(L[v1] * (1 - s3 / L[v3] - s2 / L[v2]))),
            )

        orig = [tet_term(src)]
        ans = [tet_term(tgt)]
        v1, v2, v3 = tgt
        s1, s2, s3 = SYM[v1], SYM[v2], SYM[v3]
        wrong_outer = L[src[2]] if L[src[2]] != L[v3] else L[v2]
        wrongs = [
            ([(tgt, (0, L[v3]),
               (0, sp.expand(L[v2] * (1 - s3 / L[v3] - s1 / L[v1]))),
               (0, sp.expand(L[v1] * (1 - s3 / L[v3] - s2 / L[v2]))))], "region",
             rf"The middle limit cannot depend on the innermost variable ${v1}$; set ${v1}=0$ to find the 2D projection."),
            ([(tgt, (0, L[v3]),
               (0, L[v2]),
               (0, sp.expand(L[v1] * (1 - s3 / L[v3] - s2 / L[v2]))))], "region",
             rf"The projection onto the ${v2}{v3}$-plane is a triangle, not the rectangle $[0,{L[v3]}]\times[0,{L[v2]}]$."),
            ([(tgt, (0, wrong_outer),
               (0, sp.expand(L[v2] * (1 - s3 / L[v3]))),
               (0, sp.expand(L[v1] * (1 - s3 / L[v3] - s2 / L[v2]))))], "coordinates",
             rf"The outer ${v3}$-limit must be the ${v3}$-intercept ${L[v3]}$, not ${wrong_outer}$."),
            ([(tgt, (0, L[v3]),
               (0, sp.expand(L[v2] * (1 - s3 / L[v3]))),
               (0, sp.expand(L[v1] * (1 - s3 / L[v2] - s2 / L[v3]))))], "algebra",
             rf"The coefficients of ${v2}$ and ${v3}$ were swapped when solving the plane equation for ${v1}$."),
        ]
        cands = [ans, *[w[0] for w in wrongs]]
        opts = [_int3_tex(c) for c in cands]
        chk = _check_3d_equiv(orig, cands)
        if len(set(opts)) == 5 and chk() == [True, False, False, False, False]:
            break

    K = sp.lcm(L["x"], sp.lcm(L["y"], L["z"]))
    plane_eq = sp.expand(K * (X / L["x"] + Y / L["y"] + Z / L["z"]))
    tgt_str = rf"$d{v1}\,d{v2}\,d{v3}$"
    return Q(
        stem=(
            rf"Let $f(x,y,z)$ be continuous on the first-octant tetrahedron $D$ bounded by the coordinate planes and ${ltex(plane_eq)}={K}$. "
            rf"Rewrite {_int3_tex(orig)} in the order {tgt_str}."
        ),
        answer=opts[0],
        distractors=[(opts[i + 1], wrongs[i][1], wrongs[i][2]) for i in range(4)],
        solution=[
            rf"The solid $D$ is defined by $x\ge 0$, $y\ge 0$, $z\ge 0$, and $\frac{{x}}{{{L['x']}}}+\frac{{y}}{{{L['y']}}}+\frac{{z}}{{{L['z']}}}\le 1$.",
            rf"Solving for the inner variable ${v1}$ gives $0\le {v1}\le {ltex(ans[0][3][1])}$.",
            rf"Setting ${v1}=0$ projects $D$ onto the ${v2}{v3}$-plane: $0\le {v3}\le {L[v3]}$ and $0\le {v2}\le {ltex(ans[0][2][1])}$.",
            rf"Thus the reordered integral is {opts[0]}.",
        ],
        idea="For a first-octant tetrahedron, solve the plane for the inner variable, set the inner variable to zero for the 2D shadow, and set both inner variables to zero for the outer intercept.",
        hints=[
            rf"Solve ${ltex(plane_eq)}={K}$ for the inner variable ${v1}$ to get the inner upper limit.",
            rf"Set ${v1}=0$ in the plane equation to find the triangular shadow in the ${v2}{v3}$-plane.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 10. Level 2 | triple-order | equivalent | All six orders of a wedge
# ---------------------------------------------------------------------------
@family("int_order.wedge_six_orders", ["triple-order", "triple-integrals"], 2, "equivalent", 120,
        "Changing the order of integration over a wedge")
def wedge_six_orders(rng):
    while True:
        u, v, w = rng.choice(list(itertools.permutations(AXES)))
        su, sv, sw = SYM[u], SYM[v], SYM[w]
        a = rng.randint(1, 3)
        m = rng.randint(2, 3)
        p = rng.randint(2, 3)

        # Chain: 0 <= u/p <= v <= m*w <= m*a
        orders_map = {
            (u, v, w): ((0, a), (0, m * sw), (0, p * sv)),
            (v, u, w): ((0, a), (0, p * m * sw), (su / p, m * sw)),
            (u, w, v): ((0, m * a), (sv / m, a), (0, p * sv)),
            (w, u, v): ((0, m * a), (0, p * sv), (sv / m, a)),
            (w, v, u): ((0, p * m * a), (su / p, m * a), (sv / m, a)),
            (v, w, u): ((0, p * m * a), (su / (p * m), a), (su / p, m * sw)),
        }
        src = (u, v, w)
        tgt = rng.choice([o for o in orders_map if o != src])
        orig = [(src, *orders_map[src])]
        ans = [(tgt, *orders_map[tgt])]
        ob, mb, ib = orders_map[tgt]
        v1, v2, v3 = tgt

        # Build 4 targeted real-mistake distractors for the chosen target order
        if tgt == (v, u, w):
            wrongs = [
                ([(tgt, ob, (0, p * m * a), ib)], "region",
                 rf"The middle limit for ${u}$ depends on ${w}$: $0\le {u}\le {p*m}{w}$, not the constant ${p*m*a}$."),
                ([(tgt, ob, mb, (0, m * sw))], "region",
                 rf"Since ${u}\le {p}{v}$, the lower bound for ${v}$ is ${u}/{p}$, not $0$."),
                ([(tgt, ob, (0, p * sv), ib)], "region",
                 rf"The middle limit cannot depend on the inner variable ${v}$."),
                ([(tgt, ob, mb, (p * su, m * sw))], "algebra",
                 rf"Solving ${u}={p}{v}$ for ${v}$ gives ${v}={u}/{p}$, not ${v}={p}{u}$."),
            ]
        elif tgt == (u, w, v):
            wrongs = [
                ([(tgt, ob, (0, sv / m), ib)], "region",
                 rf"Since ${v}\le {m}{w}\le {m*a}$, we have ${v}/{m}\le {w}\le {a}$, not $0\le {w}\le {v}/{m}$."),
                ([(tgt, ob, (0, a), ib)], "region",
                 rf"The lower limit for ${w}$ is ${v}/{m}$ from ${v}\le {m}{w}$, not $0$."),
                ([(tgt, ob, (m * sv, a), ib)], "algebra",
                 rf"Solving ${v}={m}{w}$ for ${w}$ gives ${w}={v}/{m}$, not ${w}={m}{v}$."),
                ([(tgt, (0, a), mb, ib)], "coordinates",
                 rf"The outer ${v}$-limit reaches ${m*a}$, not ${a}$."),
            ]
        elif tgt == (w, u, v):
            wrongs = [
                ([(tgt, ob, mb, (0, sv / m))], "region",
                 rf"The inequality ${v}\le {m}{w}\le {m*a}$ gives ${v}/{m}\le {w}\le {a}$, not $0\le {w}\le {v}/{m}$."),
                ([(tgt, ob, mb, (0, a))], "region",
                 rf"The lower limit for ${w}$ is ${v}/{m}$, not $0$."),
                ([(tgt, ob, mb, (m * sv, a))], "algebra",
                 rf"Solving ${v}={m}{w}$ for ${w}$ gives ${w}={v}/{m}$, not ${w}={m}{v}$."),
                ([(tgt, ob, (0, p * m * sw), ib)], "region",
                 rf"The middle limit for ${u}$ cannot contain the inner variable ${w}$."),
            ]
        elif tgt == (w, v, u):
            wrongs = [
                ([(tgt, ob, (0, m * a), ib)], "region",
                 rf"From ${u}\le {p}{v}$, the middle lower limit for ${v}$ must be ${u}/{p}$, not $0$."),
                ([(tgt, ob, mb, (0, sv / m))], "region",
                 rf"Since ${v}\le {m}{w}\le {m*a}$, ${w}$ runs from ${v}/{m}$ to ${a}$, not from $0$ to ${v}/{m}$."),
                ([(tgt, ob, (su / p, m * sw), ib)], "region",
                 rf"The middle limit for ${v}$ cannot depend on the inner variable ${w}$."),
                ([(tgt, ob, (p * su, m * a), ib)], "algebra",
                 rf"Inverting ${u}={p}{v}$ gives ${v}={u}/{p}$, not ${v}={p}{u}$."),
            ]
        else:  # (v, w, u)
            wrongs = [
                ([(tgt, ob, (0, a), ib)], "region",
                 rf"Projecting $0\le {u}/{p}\le {v}\le {m}{w}$ onto the ${u}{w}$-plane requires ${u}\le {p*m}{w}$, so ${w}\ge {u}/{p*m}$."),
                ([(tgt, ob, (su / m, a), ib)], "algebra",
                 rf"Combining ${u}\le {p}{v}$ and ${v}\le {m}{w}$ gives ${w}\ge {u}/{p*m}$, not ${u}/{m}$."),
                ([(tgt, ob, mb, (0, m * sw))], "region",
                 rf"The lower limit for ${v}$ is ${u}/{p}$ from ${u}\le {p}{v}$, not $0$."),
                ([(tgt, ob, (sv / m, a), ib)], "region",
                 rf"The middle limit for ${w}$ cannot depend on the inner variable ${v}$."),
            ]

        cands = [ans, *[w_item[0] for w_item in wrongs]]
        opts = [_int3_tex(c) for c in cands]
        chk = _check_3d_equiv(orig, cands)
        if len(set(opts)) == 5 and chk() == [True, False, False, False, False]:
            break

    tgt_str = rf"$d{v1}\,d{v2}\,d{v3}$"
    return Q(
        stem=(
            rf"Let $f(x,y,z)$ be continuous on space. Which triple integral in the order {tgt_str} "
            rf"is equivalent to {_int3_tex(orig)}?"
        ),
        answer=opts[0],
        distractors=[(opts[i + 1], wrongs[i][1], wrongs[i][2]) for i in range(4)],
        solution=[
            rf"Translate the given limits into one chain of inequalities: $0\le {ltex(su/p)}\le {v}\le {m}{w}\le {m*a}$.",
            rf"For the order {tgt_str}, read off the bounds from outside in: outer ${ltex(ob[0])}\le {v3}\le {ltex(ob[1])}$, middle ${ltex(mb[0])}\le {v2}\le {ltex(mb[1])}$, inner ${ltex(ib[0])}\le {v1}\le {ltex(ib[1])}$.",
            rf"Hence the equivalent triple integral is {opts[0]}.",
        ],
        idea="Writing all triple-integral bounds as a single chain of inequalities lets you read off any of the six integration orders without missing a projection constraint.",
        hints=[
            rf"Combine the given limits into one chain of inequalities relating ${u}$, ${v}$, and ${w}$.",
            rf"Eliminate the inner variable ${v1}$ to get the shadow inequality between ${v2}$ and ${v3}$.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 11. Level 2 | triple-order | region | Projecting a curved 3D solid onto a coordinate plane
# ---------------------------------------------------------------------------
@family("int_order.solid_projection_match", ["triple-order", "triple-integrals", "cylinders-traces"], 2, "region", 90,
        "Projecting a solid onto a coordinate plane")
def solid_projection_match(rng):
    var = rng.randint(0, 1)
    plane = rng.choice(["xz", "yz"])
    a = rng.randint(2, 3)
    c = rng.randint(1, 2)
    k = rng.randint(1, 3)
    ca2 = c * a * a
    H = k * ca2

    if var == 0:
        # 0 <= x <= a, c*x^2 <= y <= c*a^2, 0 <= z <= k*(c*a^2 - y)
        orig = [(("z", "y", "x"), (0, a), (c * X ** 2, ca2), (0, sp.expand(k * (ca2 - Y))))]
        if plane == "xz":
            inner_var = "y"
            u_sym, v_sym = X, Z
            u_max, v_max = float(a), float(H)
            cands = [
                ((0, a), (0, sp.expand(k * c * (a * a - X ** 2))), None, None),
                ((0, a), (0, H), "region",
                 rf"Setting $y=0$ ignores the boundary $y\ge {ltex(c*X**2)}$, producing the bounding rectangle instead of the parabolic shadow."),
                ((0, a), (0, k * c * X ** 2), "algebra",
                 rf"Substituting $y={ltex(c*X**2)}$ into $z={ltex(sp.expand(k*(ca2-Y)))}$ gives $z={ltex(sp.expand(k*c*(a*a-X**2)))}$, not ${ltex(k*c*X**2)}$."),
                ((0, a), (k * c * X ** 2, H), "region",
                 "This describes the region above the upward parabola instead of the region below the downward parabola."),
                ((0, a), (0, sp.expand(k * c * a * (a - X))), "region",
                 rf"The projection boundary is parabolic (from $y={ltex(c*X**2)}$), not a straight line."),
            ]

            def in_true(xv, zv):
                if not (0.0 <= xv <= a and zv >= 0.0):
                    return False
                y_lo = c * xv * xv
                y_hi = min(float(ca2), ca2 - zv / k)
                return y_lo <= y_hi

            sol = [
                rf"From the integral, $D$ satisfies $0\le x\le {a}$, ${ltex(c*X**2)}\le y\le {ca2}$, and $0\le z\le {ltex(sp.expand(k*(ca2-Y)))}$.",
                rf"For fixed $x\in[0,{a}]$, $z$ reaches its largest value when $y$ is as small as possible, namely $y={ltex(c*X**2)}$.",
                rf"Thus the $xz$-projection is $0\le x\le {a},\ 0\le z\le {ltex(sp.expand(k*c*(a*a-X**2)))}$.",
            ]
        else:
            inner_var = "x"
            u_sym, v_sym = Y, Z
            u_max, v_max = float(ca2), float(H)
            cands = [
                ((0, ca2), (0, sp.expand(k * (ca2 - Y))), None, None),
                ((0, ca2), (0, H), "region",
                 rf"The roof $z={ltex(sp.expand(k*(ca2-Y)))}$ restricts $z$ below a slanted line, not the constant ${H}$."),
                ((0, ca2), (sp.expand(k * (ca2 - Y)), H), "region",
                 "This picks the triangle above the slanted roof instead of the triangle below it."),
                ((0, a), (0, sp.expand(k * (ca2 - Y))), "coordinates",
                 rf"Since $y$ reaches ${ca2}$ (not ${a}$), the $y$-interval is $[0,{ca2}]$."),
                ((0, ca2), (0, k * Y), "algebra",
                 rf"The roof $z={ltex(sp.expand(k*(ca2-Y)))}$ decreases with $y$ rather than increasing as ${ltex(k*Y)}$."),
            ]

            def in_true(yv, zv):
                if not (0.0 <= yv <= ca2 and 0.0 <= zv <= k * (ca2 - yv)):
                    return False
                x_hi = min(float(a), math.sqrt(yv / c))
                return 0.0 <= x_hi

            sol = [
                rf"From the integral, $0\le x\le {a}$, ${ltex(c*X**2)}\le y\le {ca2}$, and $0\le z\le {ltex(sp.expand(k*(ca2-Y)))}$.",
                rf"For every $(y,z)$ with $0\le y\le {ca2}$ and $0\le z\le {ltex(sp.expand(k*(ca2-Y)))}$, taking $x=0$ lies in $D$.",
                rf"Thus the $yz$-projection is the triangle $0\le y\le {ca2},\ 0\le z\le {ltex(sp.expand(k*(ca2-Y)))}$.",
            ]
    else:
        # 0 <= x <= a, 0 <= y <= c*x^2, 0 <= z <= k*y
        orig = [(("z", "y", "x"), (0, a), (0, c * X ** 2), (0, k * Y))]
        if plane == "xz":
            inner_var = "y"
            u_sym, v_sym = X, Z
            u_max, v_max = float(a), float(H)
            cands = [
                ((0, a), (0, k * c * X ** 2), None, None),
                ((0, a), (k * c * X ** 2, H), "region",
                 "This picks the complementary region above the parabola instead of the region below it."),
                ((0, a), (0, H), "region",
                 rf"The upper bound $z\le {ltex(k*Y)}\le {ltex(k*c*X**2)}$ depends on $x$ rather than staying at ${H}$."),
                ((0, a), (0, sp.expand(k * c * (a * a - X ** 2))), "algebra",
                 rf"Since $z\le {ltex(k*Y)}$ and $y\le {ltex(c*X**2)}$, the height increases with $x$ as ${ltex(k*c*X**2)}$."),
                ((0, a), (0, k * c * a * X), "region",
                 rf"The projection boundary is parabolic (from $y={ltex(c*X**2)}$), not linear."),
            ]

            def in_true(xv, zv):
                if not (0.0 <= xv <= a and zv >= 0.0):
                    return False
                y_lo = zv / k
                y_hi = c * xv * xv
                return y_lo <= y_hi

            sol = [
                rf"The solid $D$ satisfies $0\le x\le {a}$, $0\le y\le {ltex(c*X**2)}$, and $0\le z\le {ltex(k*Y)}$.",
                rf"For fixed $x\in[0,{a}]$, the largest $z$ occurs at the largest $y$, which is $y={ltex(c*X**2)}$, giving $0\le z\le {ltex(k*c*X**2)}$.",
                rf"Thus the $xz$-projection is $0\le x\le {a},\ 0\le z\le {ltex(k*c*X**2)}$.",
            ]
        else:
            inner_var = "x"
            u_sym, v_sym = Y, Z
            u_max, v_max = float(ca2), float(H)
            cands = [
                ((0, ca2), (0, k * Y), None, None),
                ((0, ca2), (k * Y, H), "region",
                 rf"This selects the complementary triangle above $z={ltex(k*Y)}$ instead of the triangle below it."),
                ((0, ca2), (0, sp.expand(k * (ca2 - Y))), "algebra",
                 rf"The upper plane is $z={ltex(k*Y)}$, which rises with $y$ rather than falling."),
                ((0, a), (0, k * Y), "coordinates",
                 rf"Since $y$ runs up to ${ca2}$ on $0\le x\le {a}$, the outer $y$-bound is ${ca2}$, not ${a}$."),
                ((0, ca2), (0, H), "region",
                 rf"The upper bound $z\le {ltex(k*Y)}$ produces a triangle, not a rectangle."),
            ]

            def in_true(yv, zv):
                if not (0.0 <= yv <= ca2 and 0.0 <= zv <= k * yv):
                    return False
                x_lo = math.sqrt(yv / c)
                return x_lo <= a

            sol = [
                rf"The solid $D$ satisfies $0\le x\le {a}$, $0\le y\le {ltex(c*X**2)}$, and $0\le z\le {ltex(k*Y)}$.",
                rf"For any $(y,z)$ with $0\le y\le {ca2}$ and $0\le z\le {ltex(k*Y)}$, choosing $x={a}$ places $(x,y,z)$ inside $D$.",
                rf"Thus the $yz$-projection is the triangle $0\le y\le {ca2},\ 0\le z\le {ltex(k*Y)}$.",
            ]

    def fmt_region(u_b, v_b):
        return rf"${ltex(u_b[0])}\le {u_sym}\le {ltex(u_b[1])},\ {ltex(v_b[0])}\le {v_sym}\le {ltex(v_b[1])}$"

    opts = [fmt_region(item[0], item[1]) for item in cands]

    def check():
        res = []
        for u_b, v_b, _, _ in cands:
            u0, u1 = float(sp.N(u_b[0])), float(sp.N(u_b[1]))
            v_lo_fn = sp.lambdify(u_sym, v_b[0], "math")
            v_hi_fn = sp.lambdify(u_sym, v_b[1], "math")
            match = True
            for i in range(25):
                uv = (i + 0.37) / 25.0 * u_max
                for j in range(25):
                    vv = (j + 0.41) / 25.0 * v_max
                    in_c = (u0 <= uv <= u1) and (float(v_lo_fn(uv)) <= vv <= float(v_hi_fn(uv)))
                    if in_c != in_true(uv, vv):
                        match = False
                        break
                if not match:
                    break
            res.append(match)
        return res

    return Q(
        stem=(
            rf"A solid $D$ is the region of integration of {_int3_tex(orig)}. "
            rf"To rewrite this integral with $d{inner_var}$ as the innermost differential, you first project $D$ onto the ${plane}$-plane. "
            rf"Which inequalities describe that projection?"
        ),
        answer=opts[0],
        distractors=[(opts[i], cands[i][2], cands[i][3]) for i in range(1, 5)],
        solution=sol,
        idea="The projection onto a coordinate plane consists of all pairs of coordinates for which the eliminated variable has at least one valid value inside the solid.",
        hints=[
            "Write out the three inequalities that define the solid $D$.",
            rf"A point in the ${plane}$-plane lies in the shadow precisely when the lower bound for ${inner_var}$ is less than or equal to the upper bound for ${inner_var}$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 12. Level 3 | triple-order | compute | Evaluate 3D integral impossible in given order
# ---------------------------------------------------------------------------
@family("int_order.impossible_3d_eval", ["triple-order", "triple-integrals", "pre-integration"], 3, "compute", 150,
        "Evaluating a triple integral by changing order")
def impossible_3d_eval(rng):
    while True:
        tpl = rng.randint(0, 3)
        m = rng.randint(1, 4)
        if tpl == 0:
            k = rng.randint(1, 2)
            H, c = rng.choice([(1, 1), (1, 2), (1, 3), (2, 1), (1, -1), (1, -2)])
            integrand = sp.exp(c * Z ** 3)
            ans = sp.simplify(sp.Rational(m * k * k, 6 * c) * (sp.exp(c * H ** 3) - 1))
            f_num = lambda x, y, z, _c=c: math.exp(_c * z * z * z)
            w_list = [
                (sp.simplify(2 * ans), "calculation",
                 rf"This omits the factor $\frac{{1}}{{2}}$ from integrating ${ltex(m*X)}\,dx$ over $[0,{ltex(k*Z)}]$."),
                (sp.simplify(3 * ans), "calculation",
                 rf"This omits the factor $\frac{{1}}{{3}}$ from the substitution $u={ltex(c*Z**3)}$."),
                (sp.simplify(-ans), "sign",
                 "Reversing one of the inner limits flips the sign of the triple integral."),
                (sp.simplify(sp.Rational(m * k * k, 6 * c) * sp.exp(c * H ** 3)), "algebra",
                 r"This drops the lower-limit contribution at $z=0$, where $e^0=1$."),
            ]
        elif tpl == 1:
            k = rng.randint(1, 2)
            c = rng.randint(1, 4)
            H = sp.cbrt(sp.pi / c)
            integrand = sp.sin(c * Z ** 3)
            ans = sp.Rational(m * k * k, 3 * c)
            f_num = lambda x, y, z, _c=c: math.sin(_c * z * z * z)
            w_list = [
                (sp.simplify(2 * ans), "calculation",
                 rf"This omits the factor $\frac{{1}}{{2}}$ from integrating ${ltex(m*X)}\,dx$ over $[0,{ltex(k*Z)}]$."),
                (sp.simplify(3 * ans), "calculation",
                 rf"This omits the factor $\frac{{1}}{{3}}$ from $u={ltex(c*Z**3)}$, $du={3*c}z^2\,dz$."),
                (sp.simplify(-ans), "sign",
                 r"The antiderivative of $\sin u$ is $-\cos u$, so a sign error negates the answer."),
                (sp.Rational(m * k * k, 6 * c), "calculation",
                 rf"Evaluating $[-\cos({ltex(c*Z**3)})]_0^{{{ltex(H)}}}$ gives $1-(-1)=2$, not $1$."),
            ]
        elif tpl == 2:
            k = rng.randint(2, 3)
            c = rng.randint(1, 4)
            H = sp.cbrt(sp.pi / (2 * c))
            integrand = sp.cos(c * Z ** 3)
            ans = sp.Rational(m * k * k, 6 * c)
            f_num = lambda x, y, z, _c=c: math.cos(_c * z * z * z)
            w_list = [
                (sp.simplify(2 * ans), "calculation",
                 rf"This omits the factor $\frac{{1}}{{2}}$ from integrating ${ltex(m*X)}\,dx$ over $[0,{ltex(k*Z)}]$."),
                (sp.simplify(3 * ans), "calculation",
                 rf"This omits the factor $\frac{{1}}{{3}}$ from $u={ltex(c*Z**3)}$, $du={3*c}z^2\,dz$."),
                (sp.simplify(-ans), "sign",
                 r"The antiderivative of $\cos u$ is $+\sin u$, not $-\sin u$."),
                (sp.Rational(m * k, 6 * c), "algebra",
                 rf"Integrating $x$ from $0$ to ${k}z$ produces $({k}z)^2/2$, not ${k}z^2/2$."),
            ]
        else:
            k = rng.randint(1, 2)
            H, b = rng.choice([(2, 1), (3, 9), (4, 36)])
            integrand = sp.sqrt(Z ** 3 + b)
            hi_v = sp.Integer(H ** 3 + b)
            lo_v = sp.Integer(b)
            ans = sp.Rational(m * k * k, 9) * (sp.sqrt(hi_v) ** 3 - sp.sqrt(lo_v) ** 3)
            f_num = lambda x, y, z, _b=b: math.sqrt(z * z * z + _b)
            w_list = [
                (sp.simplify(2 * ans), "calculation",
                 rf"This omits the factor $\frac{{1}}{{2}}$ from integrating ${ltex(m*X)}\,dx$ over $[0,{ltex(k*Z)}]$."),
                (sp.simplify(3 * ans), "calculation",
                 rf"This omits the factor $\frac{{1}}{{3}}$ from $u=z^3+{b}$, $du=3z^2\,dz$."),
                (sp.simplify(-ans), "sign",
                 "Reversing an integration limit negates the integral."),
                (sp.Rational(m * k * k, 9) * sp.sqrt(hi_v) ** 3, "algebra",
                 rf"This drops the lower-limit term at $z=0$, where $u={b}$ is nonzero."),
            ]

        orig = [(("z", "y", "x"), (0, k * H), (0, m * X), (X / k, H))]
        vals = [ans, *[w[0] for w in w_list]]
        if len({sp.simplify(v) for v in vals}) == 5:
            chk_val = _eval_3d_terms(orig, f_num, rule=_CGL20)
            if chk_val is not None and _close(float(sp.N(ans)), chk_val, tol=1e-9):
                break

    coeff = sp.Rational(m * k * k, 2)
    if tpl == 3:
        u_tex, du_tex, g_tex = rf"z^3+{b}", "3z^2", r"\sqrt{u}"
        u_lo, u_hi, pre = b, H ** 3 + b, coeff / 3
    else:
        u_tex, du_tex, g_tex = ltex(c * Z ** 3), ltex(3 * c * Z ** 2), ("e^u", r"\sin u", r"\cos u")[tpl]
        u_lo, u_hi, pre = 0, sp.simplify(c * H ** 3), coeff / (3 * c)
    return Q(
        stem=rf"Evaluate the triple integral {_int3_tex(orig, ltex(integrand))}.",
        answer=ans,
        distractors=w_list,
        solution=[
            rf"The integrand ${ltex(integrand)}$ has no elementary antiderivative in $z$. Rewrite the bounds $0\le x\le {ltex(k*H)}$, $0\le y\le {ltex(m*X)}$, ${ltex(X/k)}\le z\le {ltex(H)}$ with $dz$ outermost.",
            rf"In $dy\,dx\,dz$ order, $0\le z\le {ltex(H)}$, $0\le x\le {ltex(k*Z)}$, and $0\le y\le {ltex(m*X)}$.",
            rf"Integrating in $y$ then $x$ gives $\int_0^{{{ltex(H)}}} {ltex(coeff * Z**2 * integrand)}\,dz$.",
            rf"With $u={u_tex}$, $du={du_tex}\,dz$, this becomes ${_coef(pre)}\int_{{{ltex(u_lo)}}}^{{{ltex(u_hi)}}} {g_tex}\,du={ltex(ans)}$.",
        ],
        idea="Moving a difficult variable to the outermost integral lets the two inner integrals generate the $z^2$ factor needed for $u$-substitution.",
        hints=[
            r"Move $dz$ to the outermost position so you integrate in $y$ and $x$ first.",
            rf"Rewrite $0\le x\le {ltex(k*H)}$ and ${ltex(X/k)}\le z\le {ltex(H)}$ as $0\le z\le {ltex(H)}$ and $0\le x\le {ltex(k*Z)}$.",
        ],
        check=chk_val,
    )


# ---------------------------------------------------------------------------
# 13. Level 3 | triple-order | reverse | Recover parameters in reordered curved triple integral
# ---------------------------------------------------------------------------
@family("int_order.triple_recover_bounds", ["triple-order", "triple-integrals"], 3, "reverse", 135,
        "Recovering parameters in a reordered triple integral")
def triple_recover_bounds(rng):
    a = rng.randint(2, 4)
    c = rng.randint(2, 4)
    k = rng.randint(2, 4)
    b = c * a * a
    H = k * b
    p_ans = sp.Integer(a)
    q_ans = sp.Integer(k * c)
    t_ans = sp.Rational(1, k)
    ans = sp.Tuple(p_ans, q_ans, t_ans)
    wrongs = [
        (sp.Tuple(p_ans, q_ans, sp.Integer(k)), "algebra",
         rf"Solving $z={H}-{k}y$ for $y$ gives $y={b}-z/{k}$, so $t=1/{k}$, not ${k}$."),
        (sp.Tuple(sp.Integer(b), q_ans, t_ans), "coordinates",
         rf"Since $0\le x\le \sqrt{{y/{c}}}$ and $y\le {b}$, the maximum $x$-value is $\sqrt{{{b}/{c}}}={a}$, not ${b}$."),
        (sp.Tuple(p_ans, sp.Integer(k), t_ans), "algebra",
         rf"Substituting $y={c}x^2$ into $z={H}-{k}y$ gives $z={k*c}({a**2}-x^2)$, so $q={k*c}$, not ${k}$."),
        (sp.Tuple(p_ans, sp.Rational(k, c), t_ans), "algebra",
         rf"Substituting $y={c}x^2$ multiplies ${k}$ by ${c}$, rather than dividing ${k}$ by ${c}$."),
    ]

    # Independent check: find p from max x, q from max z at x=0, and t from matching original volume
    p_chk = sp.sqrt(sp.Rational(b, c))
    q_chk = sp.Rational(H, p_chk ** 2)
    t_sym = sp.Symbol("t_sym", positive=True)
    v_orig = sp.integrate(sp.integrate(sp.sqrt(Y / c), (Z, 0, H - k * Y)), (Y, 0, b))
    v_reord = sp.integrate(
        sp.integrate((b - t_sym * Z) - c * X ** 2, (Z, 0, q_chk * (p_chk ** 2 - X ** 2))),
        (X, 0, p_chk),
    )
    t_chk = sp.solve(sp.Eq(v_reord, v_orig), t_sym)[0]
    chk = sp.Tuple(p_chk, q_chk, t_chk)

    orig_tex = _int3_tex([(("x", "z", "y"), (0, b), (0, sp.expand(H - k * Y)), (0, sp.sqrt(Y / c)))])
    reord_tex = rf"$\int_0^p \int_0^{{q(p^2-x^2)}} \int_{{{c}x^2}}^{{{b}-tz}} f(x,y,z)\,dy\,dz\,dx$"
    return Q(
        stem=(
            rf"Let $p,q,t>0$ be constants such that for every continuous function $f(x,y,z)$, "
            rf"{orig_tex} equals {reord_tex}. Find the ordered triple $(p, q, t)$."
        ),
        answer=ans,
        distractors=wrongs,
        solution=[
            rf"The given integral describes $0\le y\le {b}$, $0\le z\le {H}-{k}y$, and $0\le x\le \sqrt{{y/{c}}}$ (so $x\ge 0$ and ${c}x^2\le y$).",
            rf"Solving $z\le {H}-{k}y$ for $y$ gives $y\le {b}-\frac{{1}}{{{k}}}z$, so $t=\frac{{1}}{{{k}}}$ and ${c}x^2\le y\le {b}-\frac{{1}}{{{k}}}z$.",
            rf"Requiring ${c}x^2\le {b}-\frac{{1}}{{{k}}}z$ yields $0\le z\le {k*c}({a**2}-x^2)$ for $0\le x\le {a}$, so $p={a}$ and $q={k*c}$.",
            rf"Therefore $(p,q,t)={ltex(ans)}$.",
        ],
        idea="To move $y$ innermost, collect all inequalities involving $y$ into a single interval $y_{\\min}\\le y\\le y_{\\max}$; requiring $y_{\\min}\\le y_{\\max}$ produces the $xz$-projection.",
        hints=[
            rf"Rewrite $0\le x\le \sqrt{{y/{c}}}$ and $z\le {H}-{k}y$ as lower and upper bounds on $y$.",
            r"Set the lower bound of $y$ less than or equal to the upper bound of $y$ to get the upper limit of $z$.",
        ],
        check=chk,
    )


# ---------------------------------------------------------------------------
# 14. Level 4 | triple-order | find-error | Spot the error in a reordered triple integral
# ---------------------------------------------------------------------------
@family("int_order.find_error_3d", ["triple-order", "triple-integrals"], 4, "find-error", 120,
        "Finding the error in a reordered triple integral")
def find_error_3d(rng):
    scen = rng.randint(0, 3)
    if scen in (0, 1, 3):
        ints = list(rng.choice([(1, 2, 4), (2, 3, 6), (1, 3, 6), (2, 4, 6)]))
        rng.shuffle(ints)
        a, b, c = sp.Integer(ints[0]), sp.Integer(ints[1]), sp.Integer(ints[2])
        orig = [(("z", "y", "x"), (0, a), (0, sp.expand(b * (1 - X / a))), (0, sp.expand(c * (1 - X / a - Y / b))))]
        if scen == 0:
            stud = [(("x", "y", "z"), (0, c), (0, sp.expand(b * (1 - Z / c - X / a))), (0, sp.expand(a * (1 - Y / b - Z / c))))]
            sol = [
                "In $dx\\,dy\\,dz$ order, $x$ is integrated out first, so the middle $y$-limits may depend only on $z$.",
                rf"The student left $x$ inside the middle upper limit ${ltex(stud[0][2][1])}$.",
                "The middle limits depend on the innermost variable, which has already been integrated out.",
            ]
        elif scen == 1:
            # Only the outer limits are wrong; the middle limits must not contain x, or claim 0 would also be true.
            stud = [(("x", "y", "z"), (0, sp.expand(c * (1 - X / a - Y / b))), (0, sp.expand(b * (1 - Z / c))), (0, sp.expand(a * (1 - Y / b - Z / c))))]
            sol = [
                rf"The outermost integral must have constant limits; here $z$ should run from $0$ to ${c}$.",
                rf"The student found correct inner and middle limits but kept the old upper limit ${ltex(stud[0][1][1])}$ for $z$, which depends on $x$ and $y$.",
                "The outer limits contain a variable instead of constants.",
            ]
        else:
            stud = [(("x", "y", "z"), (0, c), (0, sp.expand(b * (1 - Z / c))), (sp.expand(a * (1 - Y / b - Z / c)), 0))]
            sol = [
                rf"For $(y,z)$ in the $yz$-projection, $x$ runs from $0$ up to ${ltex(stud[0][3][0])}$.",
                "The student wrote the inner limits from the plane down to $0$, which negates every inner integral.",
                "The upper and lower limits of one integral are reversed, so $J=-I$ for every continuous function $f$.",
            ]
        in_orig = lambda xv, yv, zv, _a=float(a), _b=float(b), _c=float(c): (
            xv >= 0 and yv >= 0 and zv >= 0 and xv / _a + yv / _b + zv / _c <= 1.0 + 1e-12
        )
        bbox = (float(a), float(b), float(c))
    else:
        a = rng.randint(1, 3)
        m = rng.randint(2, 3)
        c = rng.randint(1, 3)
        k = rng.randint(1, 2)
        orig = [(("z", "y", "x"), (0, a), (0, m * X), (0, c + k * Y))]
        stud = [(("z", "x", "y"), (0, m * a), (0, a), (0, c + k * Y))]
        in_orig = lambda xv, yv, zv, _a=float(a), _m=float(m), _c=float(c), _k=float(k): (
            0 <= xv <= _a and 0 <= yv <= _m * xv and 0 <= zv <= _c + _k * yv
        )
        bbox = (float(a), float(m * a), float(c + k * m * a))
        sol = [
            rf"In the $xy$-plane, $D$ projects onto the triangle $0\le y\le {m*a}$, $y/{m}\le x\le {a}$.",
            rf"Using $0\le x\le {a}$ replaces that triangle by the full rectangle $[0,{a}]\times[0,{m*a}]$, strictly enlarging the solid.",
            "A middle limit uses a constant from the bounding box instead of the projection boundary, so $J$ integrates over a strictly larger solid than $D$.",
        ]

    claims = [
        ("The middle limits depend on the innermost variable, which has already been integrated out.",
         "region", "The variable of the innermost differential does not appear in the middle limits of $J$."),
        ("The outer limits contain a variable instead of constants.",
         "concept", "Both outer limits of $J$ are constants, so the outer integral is not the problem."),
        ("A middle limit uses a constant from the bounding box instead of the projection boundary, so $J$ integrates over a strictly larger solid than $D$.",
         "region", "The middle upper limit of $J$ is a slanted boundary, not a constant taken from the bounding box."),
        ("The upper and lower limits of one integral are reversed, so $J=-I$ for every continuous function $f$.",
         "sign", "Every integral in $J$ has $0$ as its lower limit and the far boundary as its upper limit, so none is reversed."),
        ("$J$ is equivalent to $I$ for every continuous function $f$.",
         "misread", "For $f(x,y,z)=1$, $I$ is the volume of $D$, and $J$ does not give that number."),
    ]
    order_idx = [scen] + [i for i in range(5) if i != scen]
    opts = [claims[i][0] for i in order_idx]
    distractors = [(claims[i][0], claims[i][1], claims[i][2]) for i in order_idx[1:]]

    def check():
        (v1, v2, v3), (o1, o2), (m1, m2), (i1, i2) = stud[0]
        o_syms = sp.sympify(o1).free_symbols | sp.sympify(o2).free_symbols
        m_syms = sp.sympify(m1).free_symbols | sp.sympify(m2).free_symbols
        outer_bad = bool(o_syms)
        mid_has_inner = SYM[v1] in m_syms
        if outer_bad or mid_has_inner:
            truth = [mid_has_inner, outer_bad, False, False, False]
        else:
            I_vals = [_eval_3d_terms(orig, f) for f in _F3_TESTS]
            J_vals = [_eval_3d_terms(stud, f) for f in _F3_TESTS]
            I_vol = _eval_3d_terms(orig, lambda x, y, z: 1.0)
            J_vol = _eval_3d_terms(stud, lambda x, y, z: 1.0)
            is_eq = all(_close(j, i) for i, j in zip(I_vals, J_vals))
            is_neg = all(_close(j, -i) and abs(i) > 1e-5 for i, j in zip(I_vals, J_vals))
            # Check strict superset D subsetneq D_J on a deterministic 3D sample grid
            o1f, o2f = float(sp.N(o1)), float(sp.N(o2))
            m1fn = sp.lambdify(SYM[v3], m1, "math")
            m2fn = sp.lambdify(SYM[v3], m2, "math")
            i1fn = sp.lambdify((SYM[v3], SYM[v2]), i1, "math")
            i2fn = sp.lambdify((SYM[v3], SYM[v2]), i2, "math")
            all_in_J = True
            has_extra = False
            bx, by, bz = bbox
            for ix in range(10):
                xv = (ix + 0.37) / 10.0 * bx
                for iy in range(10):
                    yv = (iy + 0.41) / 10.0 * by
                    for iz in range(10):
                        zv = (iz + 0.43) / 10.0 * bz
                        pt = {"x": xv, "y": yv, "z": zv}
                        u, v, w = pt[v3], pt[v2], pt[v1]
                        in_j = (o1f <= u <= o2f) and (m1fn(u) <= v <= m2fn(u)) and (i1fn(u, v) <= w <= i2fn(u, v))
                        in_d = in_orig(xv, yv, zv)
                        if in_d and not in_j:
                            all_in_J = False
                        if in_j and not in_d:
                            has_extra = True
            is_larger = (not is_eq) and (not is_neg) and all_in_J and has_extra and (J_vol > I_vol + 1e-5)
            truth = [False, False, is_larger, is_neg, is_eq]
        return [truth[i] for i in order_idx]

    return Q(
        stem=(
            rf"Let $f(x,y,z)$ be continuous on space. To rewrite $I = {_int3_tex(orig)[1:-1]}$ in a new order, "
            rf"a student writes $J = {_int3_tex(stud)[1:-1]}$. Which statement accurately describes $J$?"
        ),
        answer=opts[0],
        distractors=distractors,
        solution=sol,
        idea="Every valid triple integral obeys strict variable-dependency rules (outer: constants; middle: outer variable only; inner: outer and middle) and must match the exact 2D shadow of $D$.",
        hints=[
            "Check variable dependencies first: outer limits must be constants, and middle limits may depend only on the outer variable.",
            "If the dependencies are valid, compare the 2D projection and the order of lower/upper limits against the original solid $D$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 15. Level 5 | triple-order | concept | Which triple orders require splitting
# ---------------------------------------------------------------------------
def _polytope_order_splits(ineqs, order):
    """Exact Fourier-Motzkin + active-face test for whether a convex polytope splits in `order`.

    Each inequality in `ineqs` is (ax, ay, az, rhs) representing ax*x + ay*y + az*z <= rhs.
    `order` is (v_in, v_mid, v_out) with indices in {0, 1, 2}.
    """
    v_in, v_mid, v_out = order

    def fm_elim(system, var_idx):
        pos = [row for row in system if row[var_idx] > 0]
        neg = [row for row in system if row[var_idx] < 0]
        zero = [row for row in system if row[var_idx] == 0]
        out = list(zero)
        for p in pos:
            cp = p[var_idx]
            for n in neg:
                cn = -n[var_idx]
                comb = tuple(cn * p[k] + cp * n[k] for k in range(4))
                if any(comb[k] != 0 for k in range(3)):
                    out.append(comb)
        return out

    ineqs_2d = fm_elim(ineqs, v_in)
    ineqs_1d = fm_elim(ineqs_2d, v_mid)

    out_lo = max(-row[3] / (-row[v_out]) for row in ineqs_1d if row[v_out] < 0)
    out_hi = min(row[3] / row[v_out] for row in ineqs_1d if row[v_out] > 0)
    out_lo, out_hi = float(out_lo), float(out_hi)

    # Helper to test if a family of linear bounds switches active face across sample points
    mid_upper_faces, mid_lower_faces = set(), set()
    in_upper_faces, in_lower_faces = set(), set()

    mid_pos = [r for r in ineqs_2d if r[v_mid] > 0]
    mid_neg = [r for r in ineqs_2d if r[v_mid] < 0]
    in_pos = [r for r in ineqs if r[v_in] > 0]
    in_neg = [r for r in ineqs if r[v_in] < 0]

    def norm_mid(r):
        c = float(r[v_mid])
        return (round(float(r[v_out]) / c, 7), round(float(r[3]) / c, 7))

    def norm_in(r):
        c = float(r[v_in])
        return (round(float(r[v_mid]) / c, 7), round(float(r[v_out]) / c, 7), round(float(r[3]) / c, 7))

    for j in range(19):
        t = out_lo + (j + 0.37) / 19.0 * (out_hi - out_lo)
        # Upper and lower bounds for v_mid at v_out = t
        ups = [((float(r[3]) - float(r[v_out]) * t) / float(r[v_mid]), norm_mid(r)) for r in mid_pos]
        los = [((float(r[3]) - float(r[v_out]) * t) / float(r[v_mid]), norm_mid(r)) for r in mid_neg]
        u_min = min(val for val, _ in ups)
        l_max = max(val for val, _ in los)
        act_u = {f for val, f in ups if abs(val - u_min) < 1e-8}
        act_l = {f for val, f in los if abs(val - l_max) < 1e-8}
        if len(act_u) == 1:
            mid_upper_faces.update(act_u)
        if len(act_l) == 1:
            mid_lower_faces.update(act_l)

        # Sample interior v_mid values in (l_max, u_min) to test v_in active faces
        for m in range(11):
            s = l_max + (m + 0.41) / 11.0 * (u_min - l_max)
            iups = [((float(r[3]) - float(r[v_mid]) * s - float(r[v_out]) * t) / float(r[v_in]), norm_in(r)) for r in in_pos]
            ilos = [((float(r[3]) - float(r[v_mid]) * s - float(r[v_out]) * t) / float(r[v_in]), norm_in(r)) for r in in_neg]
            iu_min = min(val for val, _ in iups)
            il_max = max(val for val, _ in ilos)
            iact_u = {f for val, f in iups if abs(val - iu_min) < 1e-8}
            iact_l = {f for val, f in ilos if abs(val - il_max) < 1e-8}
            if len(iact_u) == 1:
                in_upper_faces.update(iact_u)
            if len(iact_l) == 1:
                in_lower_faces.update(iact_l)

    return (len(mid_upper_faces) > 1 or len(mid_lower_faces) > 1 or
            len(in_upper_faces) > 1 or len(in_lower_faces) > 1)


@family("int_order.triple_split_orders", ["triple-order", "triple-integrals"], 5, "concept", 120,
        "Which triple integration orders require splitting")
def triple_split_orders(rng):
    solid_type = rng.randint(0, 1)
    w_idx = rng.randint(0, 2)
    other_idx = [i for i in range(3) if i != w_idx]
    u_idx, v_idx = other_idx[0], other_idx[1]
    u, v, w = AXES[u_idx], AXES[v_idx], AXES[w_idx]

    a = rng.randint(1, 4)
    b = rng.randint(1, 4)
    c = rng.randint(1, 4)

    def make_ineq(coeffs_dict, rhs):
        return (
            sp.Rational(coeffs_dict.get(0, 0)),
            sp.Rational(coeffs_dict.get(1, 0)),
            sp.Rational(coeffs_dict.get(2, 0)),
            sp.Rational(rhs),
        )

    def order_tex(ord_idx):
        return rf"$d{AXES[ord_idx[0]]}\,d{AXES[ord_idx[1]]}\,d{AXES[ord_idx[2]]}$"

    if solid_type == 0:
        # First-octant quarter-pyramid: u>=0, v>=0, w>=0, u/a + w/c <= 1, v/b + w/c <= 1
        ineqs = [
            make_ineq({u_idx: -1}, 0),
            make_ineq({v_idx: -1}, 0),
            make_ineq({w_idx: -1}, 0),
            make_ineq({u_idx: sp.Rational(1, a), w_idx: sp.Rational(1, c)}, 1),
            make_ineq({v_idx: sp.Rational(1, b), w_idx: sp.Rational(1, c)}, 1),
        ]
        # Splitting orders have w_idx innermost (2 of them); 4 orders are single!
        split_orders = [(w_idx, u_idx, v_idx), (w_idx, v_idx, u_idx)]
        single_orders = [
            (u_idx, v_idx, w_idx),
            (v_idx, u_idx, w_idx),
            (u_idx, w_idx, v_idx),
            (v_idx, w_idx, u_idx),
        ]
        ans_ord = rng.choice(split_orders)
        cand_ords = [ans_ord, *single_orders]
        p1 = sp.expand(c * (1 - SYM[u] / a))
        p2 = sp.expand(c * (1 - SYM[v] / b))
        stem = (
            rf"Let $D$ be the solid in the first octant that lies below both slanted planes "
            rf"${w}={ltex(p1)}$ and ${w}={ltex(p2)}$. "
            rf"Suppose we write $\iiint_D f(x,y,z)\,dV$ using only smooth algebraic expressions for the limits "
            rf"(no $\min$, $\max$, or absolute values). Which integration order must be split into more than one triple integral?"
        )
        distractors = [
            (order_tex(o), "region",
             rf"In the order {order_tex(o)}, each variable has a single linear lower and upper boundary without crossing the ridge ${ltex(SYM[u]/a)}={ltex(SYM[v]/b)}$.")
            for o in single_orders
        ]
        sol = [
            rf"The solid $D$ is defined by $0\le {w}\le {c}$, $0\le {u}\le {ltex(sp.expand(a*(1-SYM[w]/c)))}$, and $0\le {v}\le {ltex(sp.expand(b*(1-SYM[w]/c)))}$.",
            rf"Whenever ${w}$ is NOT the innermost variable, each inner and middle variable has one clean lower and upper face, so a single triple integral suffices.",
            rf"When $d{w}$ is innermost, the upper limit is ${w}=\min({ltex(p1)}, {ltex(p2)})$, which changes faces along ${ltex(SYM[u]/a)}={ltex(SYM[v]/b)}$ and forces a split. Thus the answer is {order_tex(ans_ord)}.",
        ]
        want_split = True
    else:
        # Full rectangular pyramid: w >= 0, +-u/a + w/c <= 1, +-v/b + w/c <= 1
        ineqs = [
            make_ineq({w_idx: -1}, 0),
            make_ineq({u_idx: sp.Rational(1, a), w_idx: sp.Rational(1, c)}, 1),
            make_ineq({u_idx: -sp.Rational(1, a), w_idx: sp.Rational(1, c)}, 1),
            make_ineq({v_idx: sp.Rational(1, b), w_idx: sp.Rational(1, c)}, 1),
            make_ineq({v_idx: -sp.Rational(1, b), w_idx: sp.Rational(1, c)}, 1),
        ]
        single_orders = [(u_idx, v_idx, w_idx), (v_idx, u_idx, w_idx)]
        split_orders = [
            (u_idx, w_idx, v_idx),
            (v_idx, w_idx, u_idx),
            (w_idx, u_idx, v_idx),
            (w_idx, v_idx, u_idx),
        ]
        ans_ord = rng.choice(single_orders)
        cand_ords = [ans_ord, *split_orders]
        stem = (
            rf"Let $D$ be the rectangular pyramid with base $[-{a},{a}]\times[-{b},{b}]$ in the plane ${w}=0$ "
            rf"and apex at ${w}={c}$ (so $0\le {w}\le {c}$, $|{u}|\le {ltex(sp.expand(a*(1-SYM[w]/c)))}$, and $|{v}|\le {ltex(sp.expand(b*(1-SYM[w]/c)))}$). "
            rf"Suppose we write $\iiint_D f(x,y,z)\,dV$ using only smooth algebraic expressions for the limits "
            rf"(no $\min$, $\max$, or absolute values). Which integration order can be written as a single triple integral without splitting $D$?"
        )
        distractors = [
            (order_tex(o), "region",
             rf"In the order {order_tex(o)}, the upper bound for ${w}$ switches between tilted pyramid faces, so $D$ must be split.")
            for o in split_orders
        ]
        sol = [
            rf"Cross-sections at a fixed ${w}\in[0,{c}]$ are single rectangles ${ltex(sp.expand(-a*(1-SYM[w]/c)))}\le {u}\le {ltex(sp.expand(a*(1-SYM[w]/c)))}$ and ${ltex(sp.expand(-b*(1-SYM[w]/c)))}\le {v}\le {ltex(sp.expand(b*(1-SYM[w]/c)))}$.",
            rf"Thus any order with $d{w}$ outermost requires only one triple integral, while any order integrating $d{w}$ earlier crosses the creases at ${u}=0$, ${v}=0$, or the diagonals.",
            rf"Therefore {order_tex(ans_ord)} is the single-integral order.",
        ]
        want_split = False

    def check():
        return [_polytope_order_splits(ineqs, o) == want_split for o in cand_ords]

    return Q(
        stem=stem,
        answer=order_tex(ans_ord),
        distractors=distractors,
        solution=sol,
        idea="A triple integral needs no splitting in an order only when both the inner bounds and the 2D projection bounds stay on a single smooth face throughout the domain.",
        hints=[
            rf"Think about what the cross-sections look like when you fix ${w}$ versus when you integrate with respect to ${w}$ first.",
            r"A split is forced whenever an upper or lower limit switches from one plane face to another across a ridge.",
        ],
        check=check,
    )
