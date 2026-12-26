"""Question families for double integrals in polar coordinates and triple integrals in cylindrical coordinates.

Purdue MA 26100, Briggs 3rd edition notation.
"""
import functools
import math
import mpmath
import sympy as sp
from gen.core import Q, family, tex


def _tex(e):
    return tex(e).replace(r"\log", r"\ln")


@functools.lru_cache(maxsize=12)
def _gl_nodes_weights(n):
    """Gauss-Legendre nodes and weights on [-1, 1] computed via Newton's method."""
    nodes, weights = [], []
    for k in range(1, n + 1):
        x = math.cos(math.pi * (k - 0.25) / (n + 0.5))
        for _ in range(14):
            p0, p1 = 1.0, x
            for j in range(2, n + 1):
                p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-15:
                break
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * dp * dp))
    return tuple(nodes), tuple(weights)


def _gl_quad(fn, a, b, n=24):
    """1D Gauss-Legendre quadrature of fn on [a, b]."""
    nodes, weights = _gl_nodes_weights(n)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    return half * sum(w * fn(mid + half * t) for t, w in zip(nodes, weights))


def _all_distinct(vals):
    """Return True if all sympy/numeric expressions are finite reals and pairwise distinct."""
    nums = []
    for v in vals:
        c = complex(sp.N(sp.sympify(v), 25))
        if abs(c.imag) > 1e-9 or math.isnan(c.real) or math.isinf(c.real):
            return False
        for prev in nums:
            if abs(c.real - prev) <= 1e-6 * max(1.0, abs(c.real), abs(prev)):
                return False
        nums.append(c.real)
    return True


def _coef_tex(c, body):
    """Format c * body cleanly in LaTeX without a leading 1."""
    return body if c == 1 else f"{c}{body}"


def _cartesian_radial_q1(a, b, ftype, c, k=0):
    """Independent Cartesian integration over the first-quadrant annulus a <= r <= b."""
    a_f, b_f, c_f, k_f = float(a), float(b), float(c), float(k)

    def inner_y(x, y1, y2):
        if ftype == "sq":
            return c_f * (x * x * (y2 - y1) + (y2**3 - y1**3) / 3.0)
        if ftype == "linear_sq":
            return c_f * ((x * x + k_f) * (y2 - y1) + (y2**3 - y1**3) / 3.0)
        if ftype == "sqrt":
            if x <= 1e-15:
                return 0.5 * c_f * (y2 * y2 - y1 * y1)
            f2 = y2 * math.hypot(x, y2) + x * x * math.asinh(y2 / x)
            f1 = y1 * math.hypot(x, y1) + x * x * math.asinh(y1 / x)
            return 0.5 * c_f * (f2 - f1)
        raise ValueError(ftype)

    with mpmath.workdps(15):
        total = 0.0
        if a_f > 0:
            total += float(
                mpmath.quad(
                    lambda x: inner_y(
                        float(x),
                        math.sqrt(max(0.0, a_f * a_f - float(x) ** 2)),
                        math.sqrt(max(0.0, b_f * b_f - float(x) ** 2)),
                    ),
                    [0.0, a_f],
                )
            )
        total += float(
            mpmath.quad(
                lambda x: inner_y(
                    float(x),
                    0.0,
                    math.sqrt(max(0.0, b_f * b_f - float(x) ** 2)),
                ),
                [a_f, b_f],
            )
        )
    return total


# ---------------------------------------------------------------------------
# 1. Polar integral over an annulus / sector (Level 1, compute)
# ---------------------------------------------------------------------------
@family("int_polar.annulus_radial", ["polar-integrals", "pre-integration"], 1, "compute", 90,
        "Polar integral over a circular annulus or sector")
def annulus_radial(rng):
    r = sp.Symbol("r", positive=True)
    regions = [
        ("first", r"in the first quadrant ($x \ge 0,\ y \ge 0$)", sp.Integer(0), sp.pi / 2, 1),
        ("upper", r"in the upper half-plane ($y \ge 0$)", sp.Integer(0), sp.pi, 2),
        ("right", r"in the right half-plane ($x \ge 0$)", -sp.pi / 2, sp.pi / 2, 2),
        ("full", r"(the full annulus)", sp.Integer(0), 2 * sp.pi, 4),
    ]
    while True:
        a, b = rng.choice([(1, 2), (1, 3), (2, 3), (2, 4), (1, 4), (3, 4)])
        rkey, rdesc, th1, th2, n_quads = rng.choice(regions)
        dth = th2 - th1
        c = rng.choice([1, 2, 3, 4])
        ftype = rng.choice(["sq", "sqrt", "linear_sq"])
        k = rng.choice([1, 2, 3]) if ftype == "linear_sq" else 0

        if ftype == "sq":
            f_cart_tex = _coef_tex(c, r"(x^2 + y^2)")
            f_pol = c * r**2
        elif ftype == "sqrt":
            f_cart_tex = _coef_tex(c, r"\sqrt{x^2 + y^2}")
            f_pol = c * r
        else:
            f_cart_tex = _coef_tex(c, rf"(x^2 + y^2 + {k})")
            f_pol = c * (r**2 + k)

        ans = sp.simplify(dth * sp.integrate(f_pol * r, (r, a, b)))
        d_no_r = sp.simplify(dth * sp.integrate(f_pol, (r, a, b)))
        wrong_dth = 2 * sp.pi if dth != 2 * sp.pi else sp.pi
        d_angle = sp.simplify(wrong_dth * sp.integrate(f_pol * r, (r, a, b)))
        d_sq_lim = sp.simplify(dth * sp.integrate(f_pol * r, (r, a**2, b**2)))
        d_disk = sp.simplify(dth * sp.integrate(f_pol * r, (r, 0, b)))

        if _all_distinct([ans, d_no_r, d_angle, d_sq_lim, d_disk]):
            break

    def check():
        return n_quads * _cartesian_radial_q1(a, b, ftype, c, k)

    wrong_angle_msg = (
        r"This uses $\Delta\theta = 2\pi$ instead of matching the angle span of the region."
        if dth != 2 * sp.pi
        else r"This uses $\Delta\theta = \pi$ instead of the full angle span $2\pi$."
    )
    integ_tex = rf"\left({_tex(sp.expand(f_pol * r))}\right)" if ftype == "linear_sq" else _tex(sp.expand(f_pol * r))
    return Q(
        stem=(
            rf"Evaluate $\iint_R {f_cart_tex}\,dA$, where $R$ is the region "
            rf"${a**2} \le x^2 + y^2 \le {b**2}$ {rdesc}."
        ),
        answer=ans,
        distractors=[
            (d_no_r, "coordinates", r"The Jacobian factor $r$ in $dA = r\,dr\,d\theta$ was omitted."),
            (d_angle, "region", wrong_angle_msg),
            (d_sq_lim, "algebra", rf"This uses $r \in [{a**2}, {b**2}]$ instead of taking square roots to get $r \in [{a}, {b}]$."),
            (d_disk, "region", rf"This integrates from $r = 0$ to $r = {b}$, ignoring the inner circular hole $r < {a}$."),
        ],
        solution=[
            rf"In polar coordinates, $x^2 + y^2 = r^2$, so ${a} \le r \le {b}$ and ${_tex(th1)} \le \theta \le {_tex(th2)}$.",
            rf"With $dA = r\,dr\,d\theta$, the integral becomes $\int_{{{_tex(th1)}}}^{{{_tex(th2)}}} \int_{{{a}}}^{{{b}}} {integ_tex}\,dr\,d\theta$.",
            rf"Evaluating the separated integrals gives $\left({_tex(dth)}\right)\left({_tex(sp.integrate(f_pol * r, (r, a, b)))}\right) = {_tex(ans)}$.",
        ],
        idea=r"Convert $x^2+y^2=r^2$ in both the region and the integrand, take square roots for the $r$-bounds, and include $dA = r\,dr\,d\theta$.",
        hints=[
            rf"Rewrite ${a**2} \le x^2 + y^2 \le {b**2}$ as bounds on $r = \sqrt{{x^2 + y^2}}$.",
            r"Do not forget the extra factor of $r$ when replacing $dA$ by $r\,dr\,d\theta$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 2. Convert Cartesian iterated integral to polar setup (Level 2, equivalent)
# ---------------------------------------------------------------------------
@family("int_polar.cartesian_to_polar_setup", ["polar-integrals", "double-general"], 2, "equivalent", 105,
        "Convert a Cartesian iterated integral to polar coordinates")
def cartesian_to_polar_setup(rng):
    r, th = sp.symbols("r theta", real=True)

    def fmt_polar(t1, t2, r1, r2, expr):
        return rf"$\int_{{{_tex(t1)}}}^{{{_tex(t2)}}} \int_{{{_tex(r1)}}}^{{{_tex(r2)}}} {_tex(expr)}\,dr\,d\theta$"

    while True:
        R = rng.choice([2, 3, 4, 5])
        c = rng.choice([1, 2, 3])
        case = rng.choice(["q1", "upper", "right", "q1_upper", "q1_lower", "left"])

        if case == "q1":
            f_choice = rng.choice(["r2", "sqrt", "y", "x"])
        elif case == "upper":
            f_choice = rng.choice(["r2", "sqrt", "y"])
        elif case == "right":
            f_choice = rng.choice(["x", "x_r2"])
        elif case == "q1_upper":
            f_choice = rng.choice(["y", "x", "y_r2"])
        elif case == "q1_lower":
            f_choice = rng.choice(["x", "y", "x_r2"])
        else:  # left
            f_choice = rng.choice(["x", "x_r2"])

        if f_choice == "r2":
            f_tex = _coef_tex(c, r"(x^2 + y^2)")
            f_pol = c * r**2
            f_xy = lambda x, y, c=c: c * (x * x + y * y)
        elif f_choice == "sqrt":
            f_tex = _coef_tex(c, r"\sqrt{x^2 + y^2}")
            f_pol = c * r
            f_xy = lambda x, y, c=c: c * math.hypot(x, y)
        elif f_choice == "x":
            f_tex = _coef_tex(c, "x")
            f_pol = c * r * sp.cos(th)
            f_xy = lambda x, y, c=c: c * x
        elif f_choice == "y":
            f_tex = _coef_tex(c, "y")
            f_pol = c * r * sp.sin(th)
            f_xy = lambda x, y, c=c: c * y
        elif f_choice == "x_r2":
            f_tex = _coef_tex(c, r"x(x^2 + y^2)")
            f_pol = c * r**3 * sp.cos(th)
            f_xy = lambda x, y, c=c: c * x * (x * x + y * y)
        else:  # y_r2
            f_tex = _coef_tex(c, r"y(x^2 + y^2)")
            f_pol = c * r**3 * sp.sin(th)
            f_xy = lambda x, y, c=c: c * y * (x * x + y * y)

        if case == "q1":
            full_cart = rf"\int_{{0}}^{{{R}}} \int_{{0}}^{{\sqrt{{{R**2} - x^2}}}} {f_tex}\,dy\,dx"
            th1, th2, wrong_th1, wrong_th2 = sp.Integer(0), sp.pi / 2, sp.Integer(0), sp.pi
            wrong_r2 = R**2
            wrong_r_reason = rf"This uses $R^2 = {R**2}$ as the upper limit of $r$ instead of the radius $R = {R}$."
            cart_bounds_ok = lambda x, y, R=R: (0 <= x <= R + 1e-9) and (0 <= y <= math.sqrt(max(0.0, R**2 - x**2)) + 1e-9)
            cart_area = math.pi * R**2 / 4.0
        elif case == "upper":
            full_cart = rf"\int_{{-{R}}}^{{{R}}} \int_{{0}}^{{\sqrt{{{R**2} - x^2}}}} {f_tex}\,dy\,dx"
            th1, th2, wrong_th1, wrong_th2 = sp.Integer(0), sp.pi, sp.Integer(0), 2 * sp.pi
            wrong_r2 = R**2
            wrong_r_reason = rf"This uses ${R**2}$ as the upper limit of $r$ instead of the radius ${R}$."
            cart_bounds_ok = lambda x, y, R=R: (-R - 1e-9 <= x <= R + 1e-9) and (0 <= y <= math.sqrt(max(0.0, R**2 - x**2)) + 1e-9)
            cart_area = math.pi * R**2 / 2.0
        elif case == "right":
            full_cart = rf"\int_{{-{R}}}^{{{R}}} \int_{{0}}^{{\sqrt{{{R**2} - y^2}}}} {f_tex}\,dx\,dy"
            th1, th2, wrong_th1, wrong_th2 = -sp.pi / 2, sp.pi / 2, sp.Integer(0), sp.pi
            wrong_r2 = R**2
            wrong_r_reason = rf"This uses ${R**2}$ as the upper limit of $r$ instead of the radius ${R}$."
            cart_bounds_ok = lambda x, y, R=R: (-R - 1e-9 <= y <= R + 1e-9) and (0 <= x <= math.sqrt(max(0.0, R**2 - y**2)) + 1e-9)
            cart_area = math.pi * R**2 / 2.0
        elif case == "q1_upper":
            R_over_sq2 = sp.Rational(R, 1) / sp.sqrt(2)
            full_cart = rf"\int_{{0}}^{{{_tex(R_over_sq2)}}} \int_{{x}}^{{\sqrt{{{R**2} - x^2}}}} {f_tex}\,dy\,dx"
            th1, th2, wrong_th1, wrong_th2 = sp.pi / 4, sp.pi / 2, sp.Integer(0), sp.pi / 4
            wrong_r2 = R_over_sq2
            wrong_r_reason = rf"This takes the outer $x$-limit ${_tex(R_over_sq2)}$ as the radius instead of the circle radius ${R}$."
            cart_bounds_ok = lambda x, y, R=R: (0 <= x <= R / math.sqrt(2) + 1e-9) and (x - 1e-9 <= y <= math.sqrt(max(0.0, R**2 - x**2)) + 1e-9)
            cart_area = math.pi * R**2 / 8.0
        elif case == "q1_lower":
            R_over_sq2 = sp.Rational(R, 1) / sp.sqrt(2)
            full_cart = rf"\int_{{0}}^{{{_tex(R_over_sq2)}}} \int_{{y}}^{{\sqrt{{{R**2} - y^2}}}} {f_tex}\,dx\,dy"
            th1, th2, wrong_th1, wrong_th2 = sp.Integer(0), sp.pi / 4, sp.pi / 4, sp.pi / 2
            wrong_r2 = R_over_sq2
            wrong_r_reason = rf"This takes the outer $y$-limit ${_tex(R_over_sq2)}$ as the radius instead of the circle radius ${R}$."
            cart_bounds_ok = lambda x, y, R=R: (0 <= y <= R / math.sqrt(2) + 1e-9) and (y - 1e-9 <= x <= math.sqrt(max(0.0, R**2 - y**2)) + 1e-9)
            cart_area = math.pi * R**2 / 8.0
        else:  # left
            full_cart = rf"\int_{{-{R}}}^{{{R}}} \int_{{ -\sqrt{{{R**2} - y^2}} }}^{{0}} {f_tex}\,dx\,dy"
            th1, th2, wrong_th1, wrong_th2 = sp.pi / 2, 3 * sp.pi / 2, sp.Integer(0), sp.pi
            wrong_r2 = R**2
            wrong_r_reason = rf"This uses ${R**2}$ as the upper limit of $r$ instead of the radius ${R}$."
            cart_bounds_ok = lambda x, y, R=R: (-R - 1e-9 <= y <= R + 1e-9) and (-math.sqrt(max(0.0, R**2 - y**2)) - 1e-9 <= x <= 1e-9)
            cart_area = math.pi * R**2 / 2.0

        integ_true = sp.simplify(f_pol * r)
        integ_no_r = sp.simplify(f_pol)
        integ_extra_r = sp.simplify(f_pol * r**2)

        specs = [
            (th1, th2, sp.Integer(0), sp.Integer(R), integ_true),
            (th1, th2, sp.Integer(0), sp.Integer(R), integ_no_r),
            (wrong_th1, wrong_th2, sp.Integer(0), sp.Integer(R), integ_true),
            (th1, th2, sp.Integer(0), wrong_r2, integ_true),
            (th1, th2, sp.Integer(0), sp.Integer(R), integ_extra_r),
        ]
        opts = [fmt_polar(*s) for s in specs]
        # Verify all 5 numerical integral values are distinct too
        vals = [
            complex(sp.N(sp.integrate(sp.integrate(ex, (r, r1, r2)), (th, t1, t2)), 20)).real
            for (t1, t2, r1, r2, ex) in specs
        ]
        if len(set(opts)) == 5 and all(abs(vals[i] - vals[j]) > 1e-5 for i in range(5) for j in range(i)):
            break

    def check():
        out = []
        for (t1, t2, r1, r2, ex) in specs:
            t1_f, t2_f, r1_f, r2_f = float(sp.N(t1)), float(sp.N(t2)), float(sp.N(r1)), float(sp.N(r2))
            # 1. Region check: sample interior points and compare area
            area_ok = abs(0.5 * (t2_f - t1_f) * (r2_f**2 - r1_f**2) - cart_area) < 1e-7
            pts_ok = (r1_f >= -1e-9) and (r2_f > r1_f)
            if pts_ok:
                for alpha in (0.2, 0.5, 0.8):
                    for beta in (0.2, 0.5, 0.8):
                        rv = r1_f + alpha * (r2_f - r1_f)
                        tv = t1_f + beta * (t2_f - t1_f)
                        if not cart_bounds_ok(rv * math.cos(tv), rv * math.sin(tv)):
                            pts_ok = False
                            break
            # 2. Integrand check: verify ex(r, th) == f(r cos th, r sin th) * r
            f_num = sp.lambdify((r, th), ex, "math")
            integ_ok = True
            for rv in (0.4, 1.1, 1.7):
                for tv in (0.3, 1.1, 2.2):
                    expected = f_xy(rv * math.cos(tv), rv * math.sin(tv)) * rv
                    if abs(f_num(rv, tv) - expected) > 1e-8:
                        integ_ok = False
                        break
            out.append(bool(area_ok and pts_ok and integ_ok))
        return out

    return Q(
        stem=(
            rf"Which polar iterated integral is equivalent to "
            rf"${full_cart}$ (describing the same region and integrand)?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "coordinates", r"The Jacobian factor $r$ from $dA = r\,dr\,d\theta$ is missing."),
            (opts[2], "region", rf"The angle interval $[{_tex(wrong_th1)}, {_tex(wrong_th2)}]$ does not match the Cartesian region."),
            (opts[3], "region", wrong_r_reason),
            (opts[4], "coordinates", r"An extra factor of $r$ was multiplied into the integrand, giving $r^2\,dr\,d\theta$ instead of $r\,dr\,d\theta$."),
        ],
        solution=[
            rf"Sketch the Cartesian bounds: the circular arc has radius $R = {R}$ (since $x^2 + y^2 = {R**2}$), so $0 \le r \le {R}$.",
            rf"The rays bounding the region correspond to ${_tex(th1)} \le \theta \le {_tex(th2)}$.",
            rf"Substituting $x = r\cos\theta$, $y = r\sin\theta$, and $dA = r\,dr\,d\theta$ turns ${f_tex}\,dA$ into ${_tex(integ_true)}\,dr\,d\theta$, giving {opts[0]}.",
        ],
        idea=r"Sketch the Cartesian region first to read off the polar limits for $r$ and $\theta$, then substitute $x=r\cos\theta$, $y=r\sin\theta$, and $dA=r\,dr\,d\theta$.",
        hints=[
            rf"Rewrite the square-root boundary as $x^2 + y^2 = {R**2}$ to find the radius.",
            r"Check which quadrant or half-plane the outer and inner inequalities select before choosing $\theta$-limits.",
            r"Remember to multiply the converted integrand by $r$ for $dA = r\,dr\,d\theta$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 3. Diagnose a flawed polar integral setup / missing r error (Level 2, find-error)
# ---------------------------------------------------------------------------
@family("int_polar.missing_r_error", ["polar-integrals"], 2, "find-error", 95,
        "Diagnose the error in a polar double integral solution")
def missing_r_error(rng):
    r = sp.Symbol("r", positive=True)
    regions = [
        ("full", r"the disk $x^2 + y^2 \le {a2}$", sp.Integer(0), 2 * sp.pi, sp.Integer(0), sp.pi),
        ("upper", r"the upper half-disk $x^2 + y^2 \le {a2}$, $y \ge 0$", sp.Integer(0), sp.pi, sp.Integer(0), 2 * sp.pi),
        ("first", r"the first-quadrant quarter-disk $x^2 + y^2 \le {a2}$, $x \ge 0$, $y \ge 0$", sp.Integer(0), sp.pi / 2, sp.Integer(0), sp.pi),
    ]
    a = rng.choice([2, 3, 4])
    c = rng.choice([1, 2, 3])
    _, r_tmpl, th1, th2, bad_th1, bad_th2 = rng.choice(regions)
    rdesc = r_tmpl.format(a2=a**2)
    ftype = rng.choice(["sq", "sqrt", "plus_k"])
    k = rng.choice([1, 2]) if ftype == "plus_k" else 0

    if ftype == "sq":
        f_tex = _coef_tex(c, r"(x^2 + y^2)")
        f_pol = c * r**2
    elif ftype == "sqrt":
        f_tex = _coef_tex(c, r"\sqrt{x^2 + y^2}")
        f_pol = c * r
    else:
        f_tex = _coef_tex(c, rf"(x^2 + y^2 + {k})")
        f_pol = c * (r**2 + k)

    true_integ = sp.expand(f_pol * r)
    true_val = sp.simplify((th2 - th1) * sp.integrate(true_integ, (r, 0, a)))

    # Emphasize missing_r while keeping all 4 error modes active so students must inspect the steps
    err_kind = rng.choice(["missing_r", "missing_r", "sq_radius", "wrong_theta", "arith"])

    s_th1, s_th2, s_a, s_integ = th1, th2, a, true_integ
    if err_kind == "missing_r":
        s_integ = sp.expand(f_pol)
        s_val = sp.simplify((s_th2 - s_th1) * sp.integrate(s_integ, (r, 0, s_a)))
    elif err_kind == "sq_radius":
        s_a = a**2
        s_val = sp.simplify((s_th2 - s_th1) * sp.integrate(s_integ, (r, 0, s_a)))
    elif err_kind == "wrong_theta":
        s_th1, s_th2 = bad_th1, bad_th2
        s_val = sp.simplify((s_th2 - s_th1) * sp.integrate(s_integ, (r, 0, s_a)))
    else:  # arith: dropped the denominator in the r-antiderivative (multiplied by 2)
        s_val = sp.simplify(2 * true_val)

    opt_map = {
        "missing_r": (
            r"Step 2 omits the Jacobian factor $r$ from the polar area element $dA = r\,dr\,d\theta$.",
            "coordinates",
            r"Step 2 already includes the Jacobian factor $r$ from $dA = r\,dr\,d\theta$.",
        ),
        "sq_radius": (
            rf"Step 1 uses $r \le {a**2}$ instead of taking the square root to get $r \le {a}$.",
            "algebra",
            rf"Step 1 correctly takes the square root of ${a**2}$ to get $0 \le r \le {a}$.",
        ),
        "wrong_theta": (
            r"Step 1 uses the wrong $\theta$-interval for the described region $R$.",
            "region",
            rf"Step 1's $\theta$-interval $[{_tex(th1)}, {_tex(th2)}]$ matches the described region.",
        ),
        "arith": (
            r"Steps 1 and 2 are both correct, but Step 3 evaluates the iterated integral incorrectly.",
            "calculation",
            r"Step 3 actually evaluates the integral written in Step 2 accurately; look earlier.",
        ),
        "correct": (
            r"There is no error; all three steps and the final value are correct.",
            "misread",
            r"One of the steps contains a definite mistake that changes the value of the integral.",
        ),
    }

    keys_order = [err_kind] + [k_name for k_name in ["missing_r", "sq_radius", "wrong_theta", "arith", "correct"] if k_name != err_kind]
    ans_text = opt_map[err_kind][0]
    distractors = [(opt_map[k_name][0], opt_map[k_name][1], opt_map[k_name][2]) for k_name in keys_order[1:]]

    def check():
        step2_exact = sp.simplify((s_th2 - s_th1) * sp.integrate(s_integ, (r, 0, s_a)))
        flags = {
            "missing_r": (
                (s_th1, s_th2) == (th1, th2)
                and s_a == a
                and sp.simplify(s_integ - f_pol) == 0
                and sp.simplify(s_integ - f_pol * r) != 0
                and sp.simplify(s_val - step2_exact) == 0
            ),
            "sq_radius": (
                (s_th1, s_th2) == (th1, th2)
                and s_a == a**2
                and s_a != a
                and sp.simplify(s_integ - true_integ) == 0
                and sp.simplify(s_val - step2_exact) == 0
            ),
            "wrong_theta": (
                (s_th1, s_th2) != (th1, th2)
                and s_a == a
                and sp.simplify(s_integ - true_integ) == 0
                and sp.simplify(s_val - step2_exact) == 0
            ),
            "arith": (
                (s_th1, s_th2) == (th1, th2)
                and s_a == a
                and sp.simplify(s_integ - true_integ) == 0
                and sp.simplify(s_val - true_val) != 0
            ),
            "correct": (
                (s_th1, s_th2) == (th1, th2)
                and s_a == a
                and sp.simplify(s_integ - true_integ) == 0
                and sp.simplify(s_val - true_val) == 0
            ),
        }
        return [bool(flags[k_name]) for k_name in keys_order]

    s_integ_tex = rf"\left({_tex(s_integ)}\right)" if ftype == "plus_k" else _tex(s_integ)
    true_integ_tex = rf"\left({_tex(true_integ)}\right)" if ftype == "plus_k" else _tex(true_integ)
    stem = (
        rf"To evaluate $\iint_R {f_tex}\,dA$ over {rdesc}, a student writes: "
        rf"**Step 1:** $0 \le r \le {s_a}$ and ${_tex(s_th1)} \le \theta \le {_tex(s_th2)}$. "
        rf"**Step 2:** $\int_{{{_tex(s_th1)}}}^{{{_tex(s_th2)}}} \int_{{0}}^{{{s_a}}} {s_integ_tex}\,dr\,d\theta$. "
        rf"**Step 3:** Evaluating the integral gives ${_tex(s_val)}$. "
        r"Which statement accurately describes the student's work?"
    )

    return Q(
        stem=stem,
        answer=ans_text,
        distractors=distractors,
        solution=[
            rf"For {rdesc}, the correct polar bounds are $0 \le r \le {a}$ and ${_tex(th1)} \le \theta \le {_tex(th2)}$.",
            rf"With $dA = r\,dr\,d\theta$, the correct polar integral is $\int_{{{_tex(th1)}}}^{{{_tex(th2)}}} \int_{{0}}^{{{a}}} {true_integ_tex}\,dr\,d\theta = {_tex(true_val)}$.",
            rf"Comparing against the student's work shows: {ans_text}",
        ],
        idea=r"Always verify three things when converting to polar coordinates: take square roots for $r$-bounds, match $\theta$ to the region, and include $r$ in $dA = r\,dr\,d\theta$.",
        hints=[
            rf"Check the polar limits of $r$ and $\theta$ for {rdesc} first.",
            r"Convert the integrand to polar coordinates and check whether the extra factor $r$ from $dA = r\,dr\,d\theta$ is present.",
            r"Finally, recompute the integral written in Step 2 to verify Step 3.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 4. Evaluate a Cartesian integral by switching to polar (Level 3, substitution)
# ---------------------------------------------------------------------------
@family("int_polar.cartesian_eval_polar", ["polar-integrals", "double-general", "pre-integration"], 3, "substitution", 135,
        "Evaluate a Cartesian double integral by switching to polar")
def cartesian_eval_polar(rng):
    while True:
        ftype = rng.choice(["exp_neg", "inv_one_plus", "trig_r2", "inv_sq"])
        reg = rng.choice(["q1", "upper", "right", "q1_upper"])
        if ftype == "trig_r2" and reg == "q1_upper":
            reg = rng.choice(["q1", "upper", "right"])

        if ftype == "exp_neg":
            a = rng.choice([2, 3])
            c = rng.choice([1, 2, 4])
            a_sym = sp.Integer(a)
            a2_sym = sp.Integer(a**2)
            f_cart_tex = _coef_tex(c, r"e^{-(x^2 + y^2)}")
            f_xy = lambda x, y, c=c: c * math.exp(-(x * x + y * y))
        elif ftype == "inv_one_plus":
            a = rng.choice([2, 3, 4])
            c = rng.choice([2, 4, 6])
            a_sym = sp.Integer(a)
            a2_sym = sp.Integer(a**2)
            f_cart_tex = rf"\frac{{{c}}}{{1 + x^2 + y^2}}"
            f_xy = lambda x, y, c=c: c / (1.0 + x * x + y * y)
        elif ftype == "inv_sq":
            a = rng.choice([2, 3, 4])
            c = rng.choice([2, 4, 6])
            a_sym = sp.Integer(a)
            a2_sym = sp.Integer(a**2)
            f_cart_tex = rf"\frac{{{c}}}{{(1 + x^2 + y^2)^2}}"
            f_xy = lambda x, y, c=c: c / (1.0 + x * x + y * y) ** 2
        else:  # trig_r2
            sub_trig = rng.choice(["sin_pi", "sin_half", "cos_half"])
            c = rng.choice([1, 2, 3, 4])
            if sub_trig == "sin_pi":
                a2_sym = sp.pi
                a_sym = sp.sqrt(sp.pi)
                f_cart_tex = _coef_tex(c, r"\sin(x^2 + y^2)")
                f_xy = lambda x, y, c=c: c * math.sin(x * x + y * y)
            elif sub_trig == "sin_half":
                a2_sym = sp.pi / 2
                a_sym = sp.sqrt(sp.pi / 2)
                f_cart_tex = _coef_tex(c, r"\sin(x^2 + y^2)")
                f_xy = lambda x, y, c=c: c * math.sin(x * x + y * y)
            else:
                a2_sym = sp.pi / 2
                a_sym = sp.sqrt(sp.pi / 2)
                f_cart_tex = _coef_tex(c, r"\cos(x^2 + y^2)")
                f_xy = lambda x, y, c=c: c * math.cos(x * x + y * y)

        if reg == "q1":
            th1, th2 = sp.Integer(0), sp.pi / 2
            dth = sp.pi / 2
            wrong_dth = 2 * sp.pi
            cart_int_tex = rf"\int_{{0}}^{{{_tex(a_sym)}}} \int_{{0}}^{{\sqrt{{{_tex(a2_sym)} - x^2}}}} {f_cart_tex}\,dy\,dx"
            reg_words = rf"the first-quadrant quarter-disk of radius ${_tex(a_sym)}$"
        elif reg == "upper":
            th1, th2 = sp.Integer(0), sp.pi
            dth = sp.pi
            wrong_dth = sp.pi / 2
            cart_int_tex = rf"\int_{{-{_tex(a_sym)}}}^{{{_tex(a_sym)}}} \int_{{0}}^{{\sqrt{{{_tex(a2_sym)} - x^2}}}} {f_cart_tex}\,dy\,dx"
            reg_words = rf"the upper half-disk of radius ${_tex(a_sym)}$"
        elif reg == "right":
            th1, th2 = -sp.pi / 2, sp.pi / 2
            dth = sp.pi
            wrong_dth = sp.pi / 2
            cart_int_tex = rf"\int_{{-{_tex(a_sym)}}}^{{{_tex(a_sym)}}} \int_{{0}}^{{\sqrt{{{_tex(a2_sym)} - y^2}}}} {f_cart_tex}\,dx\,dy"
            reg_words = rf"the right half-disk of radius ${_tex(a_sym)}$"
        else:  # q1_upper
            th1, th2 = sp.pi / 4, sp.pi / 2
            dth = sp.pi / 4
            wrong_dth = sp.pi
            top_x = sp.simplify(a_sym / sp.sqrt(2))
            cart_int_tex = rf"\int_{{0}}^{{{_tex(top_x)}}} \int_{{x}}^{{\sqrt{{{_tex(a2_sym)} - x^2}}}} {f_cart_tex}\,dy\,dx"
            reg_words = rf"the circular sector $\pi/4 \le \theta \le \pi/2$, $0 \le r \le {_tex(a_sym)}$"

        half_c_tex = "" if c == 2 else _tex(sp.Rational(c, 2))
        if ftype == "exp_neg":
            r_val = sp.simplify(sp.Rational(c, 2) * (1 - sp.exp(-a2_sym)))
            ans = sp.simplify(dth * r_val)
            d1 = sp.simplify(2 * ans)
            d2 = sp.simplify(c * dth / 2 * (1 - sp.exp(-a_sym)))
            d3 = sp.simplify(c * wrong_dth / 2 * (1 - sp.exp(-a2_sym)))
            d4 = sp.simplify(c * dth / 2 * (1 + sp.exp(-a2_sym)))
            d_specs = [
                (d1, "calculation", r"The factor $\tfrac{1}{2}$ from the substitution $u = r^2$, $du = 2r\,dr$ was forgotten."),
                (d2, "algebra", rf"The upper $r$-limit ${a}$ was not squared when substituting $u = r^2$."),
                (d3, "region", r"The $\theta$-interval did not match the given Cartesian region."),
                (d4, "sign", rf"A sign error occurred when evaluating $\left[-e^{{-u}}\right]_0^{{{a**2}}}$ at the endpoints."),
            ]
            sub_step = (
                rf"With $x^2 + y^2 = r^2$ and $dA = r\,dr\,d\theta$, substitute $u = r^2$ ($du = 2r\,dr$, $0 \le u \le {a**2}$): "
                rf"$\int_0^{{{a}}} {_coef_tex(c, r'r e^{-r^2}')}\,dr = {half_c_tex}\int_0^{{{a**2}}} e^{{-u}}\,du = {_tex(r_val)}$."
            )
        elif ftype == "inv_one_plus":
            r_val = sp.simplify(sp.Rational(c, 2) * sp.log(1 + a2_sym))
            ans = sp.simplify(dth * r_val)
            d1 = sp.simplify(2 * ans)
            d2 = sp.simplify(c * dth / 2 * sp.log(1 + a_sym))
            d3 = sp.simplify(c * wrong_dth / 2 * sp.log(1 + a2_sym))
            d4 = sp.simplify(c * dth / 2 * sp.log(1 + a2_sym**2))
            d_specs = [
                (d1, "calculation", r"The factor $\tfrac{1}{2}$ from $u = 1 + r^2$, $du = 2r\,dr$ was forgotten."),
                (d2, "algebra", rf"The upper $r$-limit ${a}$ was not squared inside $\ln(1 + r^2)$."),
                (d3, "region", r"The $\theta$-interval did not match the given Cartesian region."),
                (d4, "region", rf"This uses $r = {a**2}$ instead of $r = {a}$ as the upper radial limit."),
            ]
            sub_step = (
                rf"With $x^2 + y^2 = r^2$ and $dA = r\,dr\,d\theta$, substitute $u = 1 + r^2$ ($du = 2r\,dr$, $1 \le u \le {1 + a**2}$): "
                rf"$\int_0^{{{a}}} \frac{{{_coef_tex(c, 'r')}}}{{1 + r^2}}\,dr = {half_c_tex}\int_1^{{{1 + a**2}}} \frac{{1}}{{u}}\,du = {_tex(r_val)}$."
            )
        elif ftype == "inv_sq":
            r_val = sp.simplify(sp.Rational(c, 2) * (1 - sp.Rational(1, 1 + a**2)))
            ans = sp.simplify(dth * r_val)
            d1 = sp.simplify(2 * ans)
            d2 = sp.simplify(c * dth / 2 * sp.Rational(1, 1 + a**2))
            d3 = sp.simplify(c * wrong_dth / 2 * (1 - sp.Rational(1, 1 + a**2)))
            d4 = sp.simplify(c * dth / 2 * (1 - sp.Rational(1, 1 + a)))
            d_specs = [
                (d1, "calculation", r"The factor $\tfrac{1}{2}$ from $u = 1 + r^2$, $du = 2r\,dr$ was forgotten."),
                (d2, "calculation", r"This drops both the lower-limit contribution at $r = 0$ and the minus sign from $\int u^{-2}\,du = -u^{-1}$."),
                (d3, "region", r"The $\theta$-interval did not match the given Cartesian region."),
                (d4, "algebra", rf"The upper $r$-limit ${a}$ was not squared when substituting $u = 1 + r^2$."),
            ]
            sub_step = (
                rf"With $x^2 + y^2 = r^2$ and $dA = r\,dr\,d\theta$, substitute $u = 1 + r^2$ ($du = 2r\,dr$, $1 \le u \le {1 + a**2}$): "
                rf"$\int_0^{{{a}}} \frac{{{_coef_tex(c, 'r')}}}{{(1 + r^2)^2}}\,dr = {half_c_tex}\int_1^{{{1 + a**2}}} u^{{-2}}\,du = {_tex(r_val)}$."
            )
        else:  # trig_r2
            if sub_trig == "sin_pi":
                r_int = sp.Integer(1)
                trig_fn = r"\sin"
                d3_msg = r"This misreads $[-\cos u]_0^\pi$ as $-1 + 1 = 0$ instead of $1 + 1 = 2$."
            elif sub_trig == "sin_half":
                r_int = sp.Rational(1, 2)
                trig_fn = r"\sin"
                d3_msg = r"This ignores the $r = 0$ endpoint in $[-\cos u]_0^{\pi/2}$, where $-\cos 0 = -1 \ne 0$."
            else:
                r_int = sp.Rational(1, 2)
                trig_fn = r"\cos"
                d3_msg = r"This confuses $\sin(\pi/2) = 1$ with $\cos(\pi/2) = 0$ when evaluating the antiderivative."
            r_val = sp.simplify(c * r_int)
            ans = sp.simplify(dth * r_val)
            d1 = sp.simplify(2 * ans)
            d2 = sp.simplify(ans * wrong_dth / dth)
            d3 = sp.Integer(0)
            d4 = sp.simplify(-ans)
            d_specs = [
                (d1, "calculation", r"The factor $\tfrac{1}{2}$ from the substitution $u = r^2$, $du = 2r\,dr$ was omitted."),
                (d2, "region", r"The $\theta$-interval did not match the given Cartesian region."),
                (d3, "calculation", d3_msg),
                (d4, "sign", r"The antiderivative of the trigonometric function has the wrong sign."),
            ]
            sub_step = (
                rf"With $x^2 + y^2 = r^2$ and $dA = r\,dr\,d\theta$, substitute $u = r^2$ ($du = 2r\,dr$, $0 \le u \le {_tex(a2_sym)}$): "
                rf"$\int_0^{{{_tex(a_sym)}}} {_coef_tex(c, rf'r{trig_fn}(r^2)')}\,dr = {half_c_tex}\int_0^{{{_tex(a2_sym)}}} {trig_fn}(u)\,du = {_tex(r_val)}$."
            )

        if _all_distinct([ans, *(d[0] for d in d_specs)]):
            break

    a_float = float(sp.N(a_sym))

    def check():
        from scipy.integrate import quad

        # Integrate the original Cartesian integrand, not the polar solution.
        # The sine substitution smooths the circular boundary. Adaptive
        # quadrature resolves the narrow peak near zero for rational functions.
        def integrate(fn, lo, hi):
            return quad(fn, lo, hi, epsabs=1e-11, epsrel=1e-11)[0]

        def outer(u):
            coord = a_float * math.sin(u)
            hi = a_float * math.cos(u)
            lo = coord if reg == "q1_upper" else 0.0
            if reg == "right":
                inner = integrate(lambda x: f_xy(x, coord), lo, hi)
            else:
                inner = integrate(lambda y: f_xy(coord, y), lo, hi)
            return a_float * math.cos(u) * inner

        if reg in ("upper", "right"):
            # Split at zero so the peak is an endpoint of each subinterval.
            return integrate(outer, -math.pi / 2, 0.0) + integrate(outer, 0.0, math.pi / 2)
        upper = math.pi / 4 if reg == "q1_upper" else math.pi / 2
        return integrate(outer, 0.0, upper)

    return Q(
        stem=rf"Evaluate the integral ${cart_int_tex}$ by converting to polar coordinates.",
        answer=ans,
        distractors=d_specs,
        solution=[
            rf"The Cartesian limits describe {reg_words}, so $0 \le r \le {_tex(a_sym)}$ and ${_tex(th1)} \le \theta \le {_tex(th2)}$.",
            sub_step,
            rf"Multiplying by the $\theta$-integral $\Delta\theta = {_tex(dth)}$ yields $\left({_tex(dth)}\right)\left({_tex(r_val)}\right) = {_tex(ans)}$.",
        ],
        idea=r"When an integrand is a function of $x^2+y^2$ over a circular sector, switching to polar coordinates supplies the factor $r$ needed for $u = r^2$.",
        hints=[
            r"Sketch the region of integration from the Cartesian limits to find the bounds on $r$ and $\theta$.",
            r"After including $dA = r\,dr\,d\theta$, use a $u$-substitution with $u = r^2$ (or $u = 1 + r^2$).",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 5. Polar integral over a circle not centred at the origin (Level 3, region)
# ---------------------------------------------------------------------------
@family("int_polar.offset_circle", ["polar-integrals", "pre-trig", "pre-algebra"], 3, "region", 150,
        "Polar integral over an off-centre circular disk")
def offset_circle(rng):
    while True:
        axis = rng.choice(["x", "y"])
        half_only = rng.choice([False, True])
        a = rng.choice([1, 2, 3])
        c = rng.choice([1, 2, 3])
        ftype = rng.choice(["sqrt", "sq"])
        form_style = rng.choice(["expanded", "completed"])

        if axis == "x":
            if form_style == "expanded":
                circ_tex = rf"x^2 + y^2 \le {2 * a}x"
            else:
                circ_tex = rf"(x - {a})^2 + y^2 \le {a**2}"
            polar_bnd = rf"{2 * a}\cos\theta"
            if half_only:
                reg_desc = rf"the region in the first quadrant ($y \ge 0$) where ${circ_tex}$"
                th1, th2 = sp.Integer(0), sp.pi / 2
            else:
                reg_desc = rf"the disk ${circ_tex}$"
                th1, th2 = -sp.pi / 2, sp.pi / 2
        else:
            if form_style == "expanded":
                circ_tex = rf"x^2 + y^2 \le {2 * a}y"
            else:
                circ_tex = rf"x^2 + (y - {a})^2 \le {a**2}"
            polar_bnd = rf"{2 * a}\sin\theta"
            if half_only:
                reg_desc = rf"the region in the first quadrant ($x \ge 0$) where ${circ_tex}$"
                th1, th2 = sp.Integer(0), sp.pi / 2
            else:
                reg_desc = rf"the disk ${circ_tex}$"
                th1, th2 = sp.Integer(0), sp.pi

        trig_word = r"\cos\theta" if axis == "x" else r"\sin\theta"
        trig_name = r"\cos" if axis == "x" else r"\sin"
        if ftype == "sqrt":
            f_tex = _coef_tex(c, r"\sqrt{x^2 + y^2}")
            # int r^2 dr = (2a trig)^3 / 3; int cos^3 or sin^3 = 4/3 (full) or 2/3 (half)
            ans = sp.Rational(16 if half_only else 32, 9) * c * a**3
            d_double = 2 * ans
            d_half_rad = sp.Rational(1, 8) * ans
            d_trig = sp.Rational(3, 2) * ans
            d_pow = 3 * ans
            d_double_msg = (
                r"This integrates over the entire disk instead of only the first-quadrant half."
                if half_only
                else r"This doubles the full-disk integral (for example, by multiplying by $2$ when applying symmetry or tracing the disk twice with $r \ge 0$)."
            )
            d_trig_msg = (
                r"This evaluates $\int \cos^3\theta\,d\theta$ without subtracting the $\tfrac{1}{3}\sin^3\theta$ term."
                if axis == "x"
                else r"This evaluates $\int \sin^3\theta\,d\theta$ without including the $+\tfrac{1}{3}\cos^3\theta$ term."
            )
            d_specs = [
                (d_double, "region", d_double_msg),
                (d_half_rad, "algebra", rf"This writes the circle boundary as $r = {_coef_tex(a, trig_word)}$ instead of $r = {polar_bnd}$."),
                (d_trig, "prerequisite", d_trig_msg),
                (d_pow, "calculation", r"The factor $\tfrac{1}{3}$ from $\int r^2\,dr = \tfrac{1}{3}r^3$ was omitted."),
            ]
        else:  # sq: c(x^2 + y^2)
            f_tex = _coef_tex(c, r"(x^2 + y^2)")
            # int r^3 dr = 4 a^4 trig^4; int trig^4 = 3 pi / 8 (full) or 3 pi / 16 (half)
            ans = sp.Rational(3, 4 if half_only else 2) * sp.pi * c * a**4
            d_double = 2 * ans
            d_origin = sp.Rational(1, 3) * ans
            d_half_rad = sp.Rational(1, 16) * ans
            d_trig = sp.Rational(4, 3) * ans
            d_double_msg = (
                r"This integrates over the entire disk instead of only the first-quadrant half."
                if half_only
                else r"This integrates $\theta$ over $[0, 2\pi]$, sweeping the off-centre disk twice."
            )
            d_origin_msg = (
                rf"This treats the half-disk as an origin-centred semicircle ($0 \le r \le {a}$, $\Delta\theta = \pi$), ignoring the shift."
                if half_only
                else rf"This treats the disk as centred at the origin ($0 \le r \le {a}$, $0 \le \theta \le 2\pi$), ignoring the shift."
            )
            d_specs = [
                (d_double, "region", d_double_msg),
                (d_origin, "region", d_origin_msg),
                (d_half_rad, "algebra", rf"This uses $r = {_coef_tex(a, trig_word)}$ instead of $r = {polar_bnd}$."),
                (d_trig, "prerequisite", rf"This uses $\tfrac{{1}}{{2}}$ instead of $\tfrac{{3}}{{8}}$ for the average value of ${trig_name}^4\theta$."),
            ]

        if _all_distinct([ans, *(d[0] for d in d_specs)]):
            break

    def check():
        # Independent shifted-Cartesian integration: u^2 + v^2 <= a^2 centered at (a,0) or (0,a)
        a_f, c_f = float(a), float(c)
        if ftype == "sq":
            def outer_sq(s):
                u = a_f * math.sin(s)
                v_hi = a_f * math.cos(s)
                v_lo = 0.0 if half_only else -v_hi
                # Inner integral of c * ((a + u)^2 + v^2) dv from v_lo to v_hi
                inner = c_f * ((a_f + u) ** 2 * (v_hi - v_lo) + (v_hi**3 - v_lo**3) / 3.0)
                return a_f * math.cos(s) * inner
            return _gl_quad(outer_sq, -math.pi / 2.0, math.pi / 2.0, n=24)

        # ftype == "sqrt": exact inner v-integral + 1D mpmath.quad over u in [-a, a]
        def inner_sqrt(u_val):
            u = float(u_val)
            x_sh = a_f + u
            v_hi = math.sqrt(max(0.0, a_f * a_f - u * u))
            v_lo = 0.0 if half_only else -v_hi
            if x_sh <= 1e-15:
                return 0.5 * c_f * (v_hi * v_hi - v_lo * v_lo)
            f2 = v_hi * math.hypot(x_sh, v_hi) + x_sh * x_sh * math.asinh(v_hi / x_sh)
            f1 = v_lo * math.hypot(x_sh, v_lo) + x_sh * x_sh * math.asinh(v_lo / x_sh)
            return 0.5 * c_f * (f2 - f1)

        with mpmath.workdps(15):
            return float(mpmath.quad(inner_sqrt, [-a_f, a_f]))

    pow_r = 2 if ftype == "sqrt" else 3
    pow_trig = 3 if ftype == "sqrt" else 4
    return Q(
        stem=rf"Evaluate $\iint_R {f_tex}\,dA$, where $R$ is {reg_desc}.",
        answer=ans,
        distractors=d_specs,
        solution=[
            rf"Rewrite ${circ_tex}$ in polar coordinates: $r^2 \le {2 * a}r{trig_word}$, so $0 \le r \le {polar_bnd}$.",
            rf"The condition $r \ge 0$ (and the quadrant restriction if present) gives ${_tex(th1)} \le \theta \le {_tex(th2)}$.",
            rf"With $dA = r\,dr\,d\theta$, compute $\int_{{{_tex(th1)}}}^{{{_tex(th2)}}} \int_{{0}}^{{{polar_bnd}}} {_coef_tex(c, f'r^{pow_r}')}\,dr\,d\theta$, which is a constant times $\int_{{{_tex(th1)}}}^{{{_tex(th2)}}} {trig_name}^{pow_trig}\theta\,d\theta$. The original integral equals ${_tex(ans)}$.",
        ],
        idea=r"An off-centre circle through the origin has polar equation $r = 2a\cos\theta$ (with $-\pi/2 \le \theta \le \pi/2$) or $r = 2a\sin\theta$ (with $0 \le \theta \le \pi$). Sweeping $[0, 2\pi]$ traces it twice.",
        hints=[
            rf"Expand ${circ_tex}$ (if needed) and substitute $x^2 + y^2 = r^2$ and $x = r\cos\theta$ or $y = r\sin\theta$.",
            rf"Find the interval of $\theta$ where ${trig_word} \ge 0$ (and restrict to $[0, \pi/2]$ if in the first quadrant).",
            r"Use $\cos^2\theta = 1 - \sin^2\theta$ for odd powers or half-angle identities for even powers.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 6. Reverse problem: find unknown sector angle or integrand constant (Level 3, reverse)
# ---------------------------------------------------------------------------
@family("int_polar.reverse_radius", ["polar-integrals", "volume-between"], 3, "reverse", 125,
        "Find an unknown parameter from a polar integral value")
def reverse_radius(rng):
    sub = rng.choice(["angle", "const"])

    if sub == "angle":
        while True:
            alpha = rng.choice([sp.pi / 6, sp.pi / 4, sp.pi / 3, sp.pi / 2, 2 * sp.pi / 3, 3 * sp.pi / 4, sp.pi, 3 * sp.pi / 2])
            R0 = rng.choice([2, 3, 4])
            c = rng.choice([1, 2, 3])
            surf = rng.choice(["cone", "parab"])

            if surf == "cone":
                p = 1
                surf_tex = _coef_tex(c, r"\sqrt{x^2 + y^2}")
                V = sp.simplify(alpha * c * sp.Rational(R0**3, 3))
                d_no_r = sp.simplify(V / (c * sp.Rational(R0**2, 2)))
                d_no_den = sp.simplify(V / (c * R0**3))
                d_area = sp.simplify(V / (c * sp.Integer(R0**2)))
                d_half = sp.simplify(alpha / 2)
                d_specs = [
                    (d_no_r, "coordinates", r"The Jacobian factor $r$ in $dA = r\,dr\,d\theta$ was omitted when setting up the volume integral."),
                    (d_no_den, "calculation", r"The denominator $3$ from $\int r^2\,dr = \tfrac{1}{3}r^3$ was dropped."),
                    (d_area, "formula", rf"This divides by ${c * R0**2}$ instead of the integrated radial factor ${_tex(sp.Rational(c * R0**3, 3))}$."),
                    (d_half, "region", r"This integrates $\theta$ over $[-\alpha, \alpha]$ (giving $2\alpha$) instead of $[0, \alpha]$, halving the solved value of $\alpha$."),
                ]
            else:
                p = 2
                surf_tex = _coef_tex(c, r"(x^2 + y^2)")
                V = sp.simplify(alpha * c * sp.Rational(R0**4, 4))
                d_no_r = sp.simplify(V / (c * sp.Rational(R0**3, 3)))
                d_no_den = sp.simplify(V / (c * R0**4))
                d_area = sp.simplify(V / (c * sp.Rational(R0**2, 2)))
                d_half = sp.simplify(alpha / 2)
                d_area_msg = (
                    rf"This uses the sector area formula $\tfrac{{1}}{{2}}({R0})^2\alpha$ instead of integrating $r^3\,dr$."
                    if c == 1
                    else rf"This multiplies ${c}$ by the sector area $\tfrac{{1}}{{2}}({R0})^2\alpha$ instead of integrating ${c}r^3\,dr$."
                )
                d_specs = [
                    (d_no_r, "coordinates", r"The Jacobian factor $r$ in $dA = r\,dr\,d\theta$ was omitted."),
                    (d_no_den, "calculation", r"The denominator $4$ from $\int r^3\,dr = \tfrac{1}{4}r^4$ was dropped."),
                    (d_area, "formula", d_area_msg),
                    (d_half, "calculation", r"This confuses the factor $\tfrac{1}{4}$ from $\int r^3\,dr$ with $\tfrac{1}{2}$ when solving for $\alpha$."),
                ]

            if _all_distinct([alpha, *(d[0] for d in d_specs)]):
                break

        def check():
            # Independent horizontal z-slicing: cylinder sector minus bowl interior
            z_sym, al_sym = sp.symbols("z al", positive=True)
            z_max = c * R0**p
            # At height z, radius of surface is (z/c)^(1/p); sector area is (1/2) * al * r^2
            cyl_vol = sp.Rational(1, 2) * al_sym * R0**2 * z_max
            bowl_vol = sp.integrate(sp.Rational(1, 2) * al_sym * (z_sym / c) ** sp.Rational(2, p), (z_sym, 0, z_max))
            sols = sp.solve(sp.Eq(cyl_vol - bowl_vol, V), al_sym)
            return sols[0]

        return Q(
            stem=(
                rf"Let $R$ be the circular sector $0 \le r \le {R0}$, $0 \le \theta \le \alpha$ (with $0 < \alpha \le 2\pi$). "
                rf"If the volume under the surface $z = {surf_tex}$ above $R$ is ${_tex(V)}$, find $\alpha$."
            ),
            answer=alpha,
            distractors=d_specs,
            solution=[
                rf"In polar coordinates, $V = \int_0^\alpha \int_0^{{{R0}}} {_coef_tex(c, f'r^{p + 1}')}\,dr\,d\theta = \alpha \cdot {_tex(sp.Rational(c * R0**(p + 2), p + 2))}$.",
                rf"Setting this equal to ${_tex(V)}$ gives $\alpha = {_tex(V)} \div {_tex(sp.Rational(c * R0**(p + 2), p + 2))} = {_tex(alpha)}$.",
            ],
            idea=r"Express the volume as a polar integral in terms of the unknown angle $\alpha$, evaluate the $r$-integral, and solve the resulting linear equation.",
            hints=[
                r"Write the volume as $\iint_R z\,dA$ in polar coordinates with upper $\theta$-limit $\alpha$.",
                r"Do not forget $dA = r\,dr\,d\theta$, then solve for $\alpha$.",
            ],
            check=check,
        )

    # sub == "const": find constant k in \iint_R (x^2 + y^2 + k) dA = V
    regions = [
        ("full", r"the disk $x^2 + y^2 \le {R2}$", sp.Integer(0), 2 * sp.pi, 4),
        ("upper", r"the upper half-disk $x^2 + y^2 \le {R2}$, $y \ge 0$", sp.Integer(0), sp.pi, 2),
        ("first", r"the first-quadrant quarter-disk $x^2 + y^2 \le {R2}$, $x \ge 0$, $y \ge 0$", sp.Integer(0), sp.pi / 2, 1),
    ]
    while True:
        R0 = rng.choice([2, 3, 4])
        k_val = rng.choice([1, 2, 3, 4, 5, -1, -2])
        _, r_tmpl, th1, th2, n_quads = rng.choice(regions)
        dth = th2 - th1
        rdesc = r_tmpl.format(R2=R0**2)

        V = sp.simplify(dth * (sp.Rational(R0**4, 4) + k_val * sp.Rational(R0**2, 2)))
        ans = sp.Integer(k_val)

        # Real mistakes solving for k
        d_no_r = sp.simplify((V / dth - sp.Rational(R0**3, 3)) / R0)
        wrong_dth = sp.pi if dth == 2 * sp.pi else 2 * sp.pi
        d_angle = sp.simplify((V / wrong_dth - sp.Rational(R0**4, 4)) / sp.Rational(R0**2, 2))
        d_k_nor = sp.simplify((V / dth - sp.Rational(R0**4, 4)) / R0)
        d_sign = sp.simplify((V / dth + sp.Rational(R0**4, 4)) / sp.Rational(R0**2, 2))

        if V > 0 and _all_distinct([ans, d_no_r, d_angle, d_k_nor, d_sign]):
            break

    def check():
        # Independent Cartesian evaluation of I0 = \iint_R (x^2+y^2) dA and A = \iint_R 1 dA
        i0 = n_quads * _cartesian_radial_q1(0, R0, "sq", 1)
        area = n_quads * _gl_quad(lambda u: float(R0) * math.cos(u) * (float(R0) * math.cos(u)), 0.0, math.pi / 2.0, n=24)
        return (float(sp.N(V)) - i0) / area

    return Q(
        stem=(
            rf"Let $R$ be {rdesc}. Find the constant $k$ such that "
            rf"$\iint_R (x^2 + y^2 + k)\,dA = {_tex(V)}$."
        ),
        answer=ans,
        distractors=[
            (d_no_r, "coordinates", r"The Jacobian factor $r$ in $dA = r\,dr\,d\theta$ was omitted before integrating."),
            (d_angle, "region", r"The wrong $\theta$-span was used when integrating over the region $R$."),
            (d_k_nor, "algebra", r"The constant $k$ was integrated as $k\,dr$ instead of $k r\,dr$."),
            (d_sign, "sign", r"The $\int r^3\,dr$ term was added rather than subtracted when solving for $k$."),
        ],
        solution=[
            rf"Convert to polar coordinates ($0 \le r \le {R0}$, ${_tex(th1)} \le \theta \le {_tex(th2)}$): "
            rf"$\int_{{{_tex(th1)}}}^{{{_tex(th2)}}} \int_0^{{{R0}}} (r^3 + k r)\,dr\,d\theta = {_tex(dth)}\left({_tex(sp.Rational(R0**4, 4))} + {_tex(sp.Rational(R0**2, 2))}k\right)$.",
            rf"Equating this to ${_tex(V)}$ gives ${_tex(sp.Rational(R0**4, 4))} + {_tex(sp.Rational(R0**2, 2))}k = {_tex(sp.simplify(V / dth))}$.",
            rf"Solving for $k$ yields $k = {_tex(ans)}$.",
        ],
        idea=r"Distribute the polar factor $r$ across every term in the integrand—including constants—before integrating and solving for the unknown.",
        hints=[
            r"Write $(x^2 + y^2 + k)\,dA = (r^2 + k)\,r\,dr\,d\theta = (r^3 + k r)\,dr\,d\theta$.",
            rf"Evaluate the integral in terms of $k$, set it equal to ${_tex(V)}$, and solve the linear equation.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 7. Conceptual effect of omitting the polar factor r (Level 5, concept)
# ---------------------------------------------------------------------------
@family("int_polar.jacobian_compare_concept", ["polar-integrals"], 5, "concept", 90,
        "How omitting the polar Jacobian factor r affects an integral")
def jacobian_compare_concept(rng):
    case = rng.choice(["outer", "inner", "straddle"])
    sign = rng.choice([1, -1])
    if case == "outer":
        a, b = rng.choice([(1, 2), (1, 3), (2, 3), (2, 4), (2, 5)])
    elif case == "inner":
        a, b = rng.choice([
            (sp.Integer(0), sp.Integer(1)),
            (sp.Integer(0), sp.Rational(1, 2)),
            (sp.Rational(1, 4), sp.Rational(3, 4)),
            (sp.Rational(1, 2), sp.Integer(1)),
            (sp.Integer(0), sp.Rational(3, 4)),
        ])
    else:
        a, b = rng.choice([
            (sp.Integer(0), sp.Integer(2)),
            (sp.Integer(0), sp.Integer(3)),
            (sp.Rational(1, 2), sp.Integer(2)),
            (sp.Rational(1, 2), sp.Integer(3)),
            (sp.Rational(1, 3), sp.Integer(2)),
        ])

    th_choices = [
        (r"0 \le \theta \le 2\pi", sp.Integer(0), 2 * sp.pi),
        (r"0 \le \theta \le \pi", sp.Integer(0), sp.pi),
        (r"0 \le \theta \le \frac{\pi}{2}", sp.Integer(0), sp.pi / 2),
        (r"0 \le \theta \le \frac{\pi}{3}", sp.Integer(0), sp.pi / 3),
    ]
    th_tex, th1, th2 = rng.choice(th_choices)
    dth_f = float(sp.N(th2 - th1))
    avg = sp.Rational(1, 2) * (a + b)

    sign_word = "positive" if sign > 0 else "negative"
    sign_ineq = r"f(x,y) > 0" if sign > 0 else r"f(x,y) < 0"

    if case == "outer":
        true_key = "gt" if sign > 0 else "lt"
    elif case == "inner":
        true_key = "lt" if sign > 0 else "gt"
    else:
        true_key = "indet"

    if case == "inner" and sign > 0:
        gt_msg = rf"On $({_tex(a)}, {_tex(b)})$ we have $r < 1$ and $f > 0$, so $(r - 1)f < 0$ and $I < J$."
    elif case == "outer" and sign < 0:
        gt_msg = rf"On $({_tex(a)}, {_tex(b)})$ we have $r > 1$ and $f < 0$, so $(r - 1)f < 0$ and $I < J$."
    else:
        gt_msg = rf"Because ${_tex(a)} < 1 < {_tex(b)}$, $(r - 1)f$ changes sign at $r = 1$, so $I > J$ does not hold for every $f$."

    if case == "outer" and sign > 0:
        lt_msg = rf"On $({_tex(a)}, {_tex(b)})$ we have $r > 1$ and $f > 0$, so $(r - 1)f > 0$ and $I > J$."
    elif case == "inner" and sign < 0:
        lt_msg = rf"On $({_tex(a)}, {_tex(b)})$ we have $r < 1$ and $f < 0$, so $(r - 1)f > 0$ and $I > J$."
    else:
        lt_msg = rf"Because ${_tex(a)} < 1 < {_tex(b)}$, $(r - 1)f$ changes sign at $r = 1$, so $I < J$ does not hold for every $f$."

    opts_info = {
        "gt": (
            r"$I > J$ for every such function $f$.",
            "concept",
            gt_msg,
        ),
        "lt": (
            r"$I < J$ for every such function $f$.",
            "concept",
            lt_msg,
        ),
        "eq": (
            r"$I = J$ for every such function $f$.",
            "coordinates",
            r"The factor $r$ only equals $1$ on a single circle, so $I - J = \iint (r - 1)f\,dr\,d\theta$ does not vanish identically.",
        ),
        "indet": (
            r"No single inequality holds for all such functions $f$: depending on $f$, $I$ can be greater than, less than, or equal to $J$.",
            "concept",
            rf"Since $r - 1$ keeps a constant sign on $({_tex(a)}, {_tex(b)})$ and ${sign_ineq}$, $(r - 1)f$ keeps a definite sign.",
        ),
        "avg": (
            rf"$I = {_tex(avg)}\,J$ for every such function $f$.",
            "formula",
            rf"Replacing $r$ by the midpoint radius ${_tex(avg)}$ works for constant functions $f$, but fails for general continuous functions $f$.",
        ),
    }

    keys_order = [true_key] + [k for k in ["gt", "lt", "indet", "eq", "avg"] if k != true_key]
    ans_text = opts_info[true_key][0]
    distractors = [(opts_info[k][0], opts_info[k][1], opts_info[k][2]) for k in keys_order[1:]]

    def check():
        a_f, b_f, avg_f = float(a), float(b), float(avg)
        # Test a suite of strictly positive continuous radial profiles (scaled by sign)
        profiles = [
            lambda r: 1.0,
            lambda r: math.exp(-25.0 * (r - a_f)),
            lambda r: math.exp(-25.0 * (b_f - r)),
            lambda r: 1.0 + (r - a_f) ** 4,
            lambda r: 1.0 + (b_f - r) ** 4,
        ]
        vals = []
        for g in profiles:
            ival = dth_f * _gl_quad(lambda r: sign * g(r) * r, a_f, b_f, n=28)
            jval = dth_f * _gl_quad(lambda r: sign * g(r), a_f, b_f, n=28)
            vals.append((ival, jval))
        res = {
            "gt": all(iv - jv > 1e-9 for iv, jv in vals),
            "lt": all(jv - iv > 1e-9 for iv, jv in vals),
            "eq": all(abs(iv - jv) <= 1e-9 for iv, jv in vals),
            "indet": any(iv - jv > 1e-9 for iv, jv in vals) and any(jv - iv > 1e-9 for iv, jv in vals),
            "avg": all(abs(iv - avg_f * jv) <= 1e-6 * max(1.0, abs(jv)) for iv, jv in vals),
        }
        return [bool(res[k]) for k in keys_order]

    if case == "outer":
        reason_step = rf"On the interior of $R$, $r > 1$, so $r - 1 > 0$. Since ${sign_ineq}$, $(r - 1)f$ is strictly {sign_word} on the interior."
    elif case == "inner":
        opp = "negative" if sign > 0 else "positive"
        reason_step = rf"On the interior of $R$, $0 < r < 1$, so $r - 1 < 0$. Since ${sign_ineq}$, $(r - 1)f$ is strictly {opp} on the interior."
    else:
        reason_step = rf"Since ${_tex(a)} < 1 < {_tex(b)}$, the factor $r - 1$ is negative for $r < 1$ and positive for $r > 1$. Concentrating $f$ near $r = {_tex(a)}$ or near $r = {_tex(b)}$ gives opposite signs for $I - J$, and a combination gives $I = J$."

    return Q(
        stem=(
            rf"Let $R$ be the polar region ${_tex(a)} \le r \le {_tex(b)}$, ${th_tex}$, "
            rf"and let $f$ be a continuous function satisfying ${sign_ineq}$ everywhere on $R$. "
            rf"Compare the true integral $I = \iint_R f(x,y)\,dA$ with the erroneous integral "
            rf"$J = \int_{{{_tex(th1)}}}^{{{_tex(th2)}}} \int_{{{_tex(a)}}}^{{{_tex(b)}}} f(r\cos\theta, r\sin\theta)\,dr\,d\theta$ "
            r"obtained by omitting the factor $r$. Which statement is true?"
        ),
        answer=ans_text,
        distractors=distractors,
        solution=[
            rf"Subtracting the two integrals gives $I - J = \int_{{{_tex(th1)}}}^{{{_tex(th2)}}} \int_{{{_tex(a)}}}^{{{_tex(b)}}} (r - 1)\,f(r\cos\theta, r\sin\theta)\,dr\,d\theta$.",
            reason_step,
            ans_text,
        ],
        idea=r"Write $I - J = \iint (r - 1)f\,dr\,d\theta$: the factor $r$ increases area weight where $r > 1$ and decreases it where $r < 1$.",
        hints=[
            r"Express $I - J$ as a single double integral with $(r - 1)$ factored out.",
            rf"Check whether $r - 1$ keeps the same sign throughout $({_tex(a)}, {_tex(b)})$ or changes sign at $r = 1$.",
            rf"Account for the sign of $f$ (${sign_ineq}$) when determining the sign of $(r - 1)f$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 8. Basic triple integral over a cylinder or cylindrical shell (Level 1, compute)
# ---------------------------------------------------------------------------
@family("int_polar.cyl_solid_basic", ["cylindrical", "triple-integrals"], 1, "compute", 95,
        "Triple integral over a cylinder or cylindrical shell")
def cyl_solid_basic(rng):
    r, z = sp.symbols("r z", positive=True)
    regions = [
        ("full", "", sp.Integer(0), 2 * sp.pi, 4),
        ("upper", r", $y \ge 0$", sp.Integer(0), sp.pi, 2),
        ("first", r", $x \ge 0$, $y \ge 0$", sp.Integer(0), sp.pi / 2, 1),
    ]
    while True:
        a, b = rng.choice([(0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
        z1, z2 = rng.choice([(0, 2), (0, 3), (0, 4), (1, 3), (1, 4)])
        _, ang_extra, th1, th2, n_quads = rng.choice(regions)
        dth = th2 - th1
        c = rng.choice([1, 2, 3])
        ftype = rng.choice(["z_sq", "z_sqrt", "z2_sq"])

        if ftype == "z_sq":
            f_tex = _coef_tex(c, r"z(x^2 + y^2)")
            f_r, f_z, cart_ft = c * r**2, z, "sq"
            z_bad = z2**2 - z1**2  # forgot 1/2
        elif ftype == "z_sqrt":
            f_tex = _coef_tex(c, r"z\sqrt{x^2 + y^2}")
            f_r, f_z, cart_ft = c * r, z, "sqrt"
            z_bad = z2**2 - z1**2  # forgot 1/2
        else:
            f_tex = _coef_tex(c, r"z^2(x^2 + y^2)")
            f_r, f_z, cart_ft = c * r**2, z**2, "sq"
            z_bad = z2**3 - z1**3  # forgot 1/3

        z_int = sp.integrate(f_z, (z, z1, z2))
        r_int = sp.integrate(f_r * r, (r, a, b))
        ans = sp.simplify(dth * z_int * r_int)

        d_no_r = sp.simplify(dth * z_int * sp.integrate(f_r, (r, a, b)))
        d_sq_lim = sp.simplify(dth * z_int * sp.integrate(f_r * r, (r, a**2, b**2)))
        wrong_dth = sp.pi if dth == 2 * sp.pi else 2 * sp.pi
        d_angle = sp.simplify(wrong_dth * z_int * r_int)
        d_z_den = sp.simplify(dth * z_bad * r_int)

        if _all_distinct([ans, d_no_r, d_sq_lim, d_angle, d_z_den]):
            break

    rad_desc = rf"x^2 + y^2 \le {b**2}" if a == 0 else rf"{a**2} \le x^2 + y^2 \le {b**2}"

    def check():
        z_exact = float(sp.N(sp.integrate(f_z, (z, z1, z2))))
        return z_exact * n_quads * _cartesian_radial_q1(a, b, cart_ft, c)

    return Q(
        stem=(
            rf"Evaluate $\iiint_D {f_tex}\,dV$, where $D$ is the solid region defined by "
            rf"${rad_desc}$, ${z1} \le z \le {z2}${ang_extra}."
        ),
        answer=ans,
        distractors=[
            (d_no_r, "coordinates", r"The Jacobian factor $r$ in $dV = r\,dz\,dr\,d\theta$ was omitted."),
            (d_sq_lim, "algebra", rf"This uses $r$-limits $[{a**2}, {b**2}]$ instead of taking square roots to get $[{a}, {b}]$."),
            (d_angle, "region", r"The $\theta$-span does not match the horizontal cross-section of $D$."),
            (d_z_den, "calculation", r"The power-rule denominator was dropped when integrating with respect to $z$."),
        ],
        solution=[
            rf"In cylindrical coordinates, $D$ is given by ${a} \le r \le {b}$, ${_tex(th1)} \le \theta \le {_tex(th2)}$, and ${z1} \le z \le {z2}$.",
            rf"With $dV = r\,dz\,dr\,d\theta$, the integral separates as $\left(\int_{{{_tex(th1)}}}^{{{_tex(th2)}}} d\theta\right)\left(\int_{{{a}}}^{{{b}}} {_tex(f_r * r)}\,dr\right)\left(\int_{{{z1}}}^{{{z2}}} {_tex(f_z)}\,dz\right)$.",
            rf"Multiplying the three factors gives $\left({_tex(dth)}\right)\left({_tex(r_int)}\right)\left({_tex(z_int)}\right) = {_tex(ans)}$.",
        ],
        idea=r"When the bounds on $r$, $\theta$, and $z$ are constants and the integrand factors, a cylindrical triple integral splits into a product of three 1D integrals—always keeping $r$ inside the $r$-integral.",
        hints=[
            rf"Take square roots in ${rad_desc}$ to obtain the limits on $r$.",
            r"Include $dV = r\,dz\,dr\,d\theta$ and separate the $r$, $\theta$, and $z$ integrals.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 9. Rewrite a Cartesian triple integral in cylindrical coordinates (Level 2, equivalent)
# ---------------------------------------------------------------------------
@family("int_polar.cyl_cartesian_setup", ["cylindrical", "triple-integrals"], 2, "equivalent", 115,
        "Convert a Cartesian triple integral to cylindrical coordinates")
def cyl_cartesian_setup(rng):
    r, th, z = sp.symbols("r theta z", real=True)

    def fmt_cyl(t1, t2, r1, r2, z1, z2, ex):
        return (
            rf"$\int_{{{_tex(t1)}}}^{{{_tex(t2)}}} "
            rf"\int_{{{_tex(r1)}}}^{{{_tex(r2)}}} "
            rf"\int_{{{_tex(z1)}}}^{{{_tex(z2)}}} "
            rf"{_tex(ex)}\,dz\,dr\,d\theta$"
        )

    while True:
        a = rng.choice([2, 3, 4])
        shadow = rng.choice(["full", "upper", "first"])
        solid = rng.choice(["parab", "cone", "hemi", "cone_parab"])
        f_kind = rng.choice(["z", "r2", "z_r2", "z_sqrt"])

        if shadow == "full":
            th1, th2, wrong_th1, wrong_th2 = sp.Integer(0), 2 * sp.pi, sp.Integer(0), sp.pi
            xy_int_tex = rf"\int_{{-{a}}}^{{{a}}} \int_{{ -\sqrt{{{a**2} - x^2}} }}^{{ \sqrt{{{a**2} - x^2}} }}"
            shadow_ok = lambda x, y, a=a: x * x + y * y <= a * a + 1e-9
            shadow_area = math.pi * a**2
        elif shadow == "upper":
            th1, th2, wrong_th1, wrong_th2 = sp.Integer(0), sp.pi, sp.Integer(0), 2 * sp.pi
            xy_int_tex = rf"\int_{{-{a}}}^{{{a}}} \int_{{0}}^{{ \sqrt{{{a**2} - x^2}} }}"
            shadow_ok = lambda x, y, a=a: (x * x + y * y <= a * a + 1e-9) and (y >= -1e-9)
            shadow_area = math.pi * a**2 / 2.0
        else:
            th1, th2, wrong_th1, wrong_th2 = sp.Integer(0), sp.pi / 2, sp.Integer(0), sp.pi
            xy_int_tex = rf"\int_{{0}}^{{{a}}} \int_{{0}}^{{ \sqrt{{{a**2} - x^2}} }}"
            shadow_ok = lambda x, y, a=a: (x * x + y * y <= a * a + 1e-9) and (x >= -1e-9) and (y >= -1e-9)
            shadow_area = math.pi * a**2 / 4.0

        if solid == "parab":
            z1_cart_tex, z2_cart_tex = r"x^2 + y^2", str(a**2)
            z1_pol, z2_pol = r**2, sp.Integer(a**2)
            bad_z1, bad_z2 = r, sp.Integer(a**2)
            z1_xy = lambda x, y: x * x + y * y
            z2_xy = lambda x, y, a=a: float(a**2)
            bad_r1, bad_r2 = sp.Integer(0), sp.Integer(a**2)
            bad_r_msg = rf"The upper limit of $r$ should be the radius ${a}$, not ${a**2}$."
            bad_z_msg = r"The paraboloid $z = x^2 + y^2$ converts to $z = r^2$, not $z = r$."
        elif solid == "cone":
            z1_cart_tex, z2_cart_tex = r"\sqrt{x^2 + y^2}", str(a)
            z1_pol, z2_pol = r, sp.Integer(a)
            bad_z1, bad_z2 = r**2, sp.Integer(a)
            z1_xy = lambda x, y: math.hypot(x, y)
            z2_xy = lambda x, y, a=a: float(a)
            bad_r1, bad_r2 = sp.Integer(0), sp.Integer(a**2)
            bad_r_msg = rf"The upper limit of $r$ should be ${a}$, not ${a**2}$."
            bad_z_msg = r"The cone $z = \sqrt{x^2 + y^2}$ converts to $z = r$, not $z = r^2$."
        elif solid == "hemi":
            z1_cart_tex, z2_cart_tex = "0", rf"\sqrt{{{a**2} - x^2 - y^2}}"
            z1_pol, z2_pol = sp.Integer(0), sp.sqrt(a**2 - r**2)
            bad_z1, bad_z2 = sp.Integer(0), sp.sqrt(a**2 - r)
            z1_xy = lambda x, y: 0.0
            z2_xy = lambda x, y, a=a: math.sqrt(max(0.0, a**2 - x * x - y * y))
            bad_r1, bad_r2 = sp.Integer(-a), sp.Integer(a)
            bad_r_msg = rf"In cylindrical coordinates $r \ge 0$, so the radial interval is $[0, {a}]$, not $[-{a}, {a}]$."
            bad_z_msg = rf"Since $x^2 + y^2 = r^2$, the upper hemisphere is $z = \sqrt{{{a**2} - r^2}}$, not $\sqrt{{{a**2} - r}}$."
        else:  # cone_parab
            H = a + a**2
            z1_cart_tex, z2_cart_tex = r"\sqrt{x^2 + y^2}", rf"{H} - x^2 - y^2"
            z1_pol, z2_pol = r, sp.Integer(H) - r**2
            bad_z1, bad_z2 = r**2, sp.Integer(H) - r**2
            z1_xy = lambda x, y: math.hypot(x, y)
            z2_xy = lambda x, y, H=H: float(H) - x * x - y * y
            bad_r1, bad_r2 = sp.Integer(0), sp.Integer(a**2)
            bad_r_msg = rf"The upper limit of $r$ is the radius ${a}$, not ${a**2}$."
            bad_z_msg = r"The cone $z = \sqrt{x^2 + y^2}$ converts to $z = r$, not $z = r^2$."

        if f_kind == "z":
            f_tex = "z"
            f_pol = z
            f_xyz = lambda x, y, zv: zv
        elif f_kind == "r2":
            f_tex = r"(x^2 + y^2)"
            f_pol = r**2
            f_xyz = lambda x, y, zv: x * x + y * y
        elif f_kind == "z_r2":
            f_tex = r"z(x^2 + y^2)"
            f_pol = z * r**2
            f_xyz = lambda x, y, zv: zv * (x * x + y * y)
        else:
            f_tex = r"z\sqrt{x^2 + y^2}"
            f_pol = z * r
            f_xyz = lambda x, y, zv: zv * math.hypot(x, y)

        integ_true = sp.simplify(f_pol * r)
        integ_no_r = sp.simplify(f_pol)

        specs = [
            (th1, th2, sp.Integer(0), sp.Integer(a), z1_pol, z2_pol, integ_true),
            (th1, th2, sp.Integer(0), sp.Integer(a), z1_pol, z2_pol, integ_no_r),
            (th1, th2, sp.Integer(0), sp.Integer(a), bad_z1, bad_z2, integ_true),
            (wrong_th1, wrong_th2, sp.Integer(0), sp.Integer(a), z1_pol, z2_pol, integ_true),
            (th1, th2, bad_r1, bad_r2, z1_pol, z2_pol, integ_true),
        ]
        opts = [fmt_cyl(*s) for s in specs]
        if len(set(opts)) == 5:
            break

    cart_tex = rf"{xy_int_tex} \int_{{{z1_cart_tex}}}^{{{z2_cart_tex}}} {f_tex}\,dz\,dy\,dx"

    def check():
        out = []
        for (t1, t2, r1, r2, cz1, cz2, cex) in specs:
            t1_f, t2_f, r1_f, r2_f = float(sp.N(t1)), float(sp.N(t2)), float(sp.N(r1)), float(sp.N(r2))
            # 1. Shadow check
            area_ok = (r1_f >= -1e-9) and (r2_f > r1_f) and abs(0.5 * (t2_f - t1_f) * (r2_f**2 - r1_f**2) - shadow_area) < 1e-7
            pts_ok = area_ok
            if pts_ok:
                for al in (0.2, 0.5, 0.8):
                    for bt in (0.2, 0.5, 0.8):
                        rv = r1_f + al * (r2_f - r1_f)
                        tv = t1_f + bt * (t2_f - t1_f)
                        if not shadow_ok(rv * math.cos(tv), rv * math.sin(tv)):
                            pts_ok = False
                            break
            # 2. z-bounds check at sample interior (r, th) points
            z1_fn = sp.lambdify(r, cz1, "math")
            z2_fn = sp.lambdify(r, cz2, "math")
            z_ok = True
            for rv in (0.25 * a, 0.55 * a, 0.8 * a):
                tv = 0.5 * (float(sp.N(th1)) + float(sp.N(th2)))
                xv, yv = rv * math.cos(tv), rv * math.sin(tv)
                try:
                    if abs(z1_fn(rv) - z1_xy(xv, yv)) > 1e-7 or abs(z2_fn(rv) - z2_xy(xv, yv)) > 1e-7:
                        z_ok = False
                        break
                except ValueError:
                    z_ok = False
                    break
            # 3. Integrand check: cex(r, th, z) == f(r cos th, r sin th, z) * r
            ex_fn = sp.lambdify((r, th, z), cex, "math")
            ex_ok = True
            for rv in (0.4, 1.3):
                for zv in (0.7, 1.5):
                    tv = 0.6
                    if abs(ex_fn(rv, tv, zv) - f_xyz(rv * math.cos(tv), rv * math.sin(tv), zv) * rv) > 1e-7:
                        ex_ok = False
                        break
            out.append(bool(pts_ok and z_ok and ex_ok))
        return out

    return Q(
        stem=rf"Which cylindrical iterated integral is equivalent to ${cart_tex}$?",
        answer=opts[0],
        distractors=[
            (opts[1], "coordinates", r"The Jacobian factor $r$ from $dV = r\,dz\,dr\,d\theta$ is missing."),
            (opts[2], "coordinates", bad_z_msg),
            (opts[3], "region", rf"The $\theta$-interval $[{_tex(wrong_th1)}, {_tex(wrong_th2)}]$ does not match the $xy$-projection."),
            (opts[4], "region", bad_r_msg),
        ],
        solution=[
            rf"The $xy$-projection has radius $a = {a}$ and angle span ${_tex(th1)} \le \theta \le {_tex(th2)}$, giving $0 \le r \le {a}$.",
            rf"Converting the $z$-bounds via $x^2 + y^2 = r^2$ gives ${_tex(z1_pol)} \le z \le {_tex(z2_pol)}$.",
            rf"Replacing ${f_tex}\,dz\,dy\,dx$ by ${_tex(integ_true)}\,dz\,dr\,d\theta$ yields {opts[0]}.",
        ],
        idea=r"Convert the $xy$-shadow to polar limits ($r \ge 0$), rewrite the $z$-surfaces in terms of $r$, and replace $dV$ by $r\,dz\,dr\,d\theta$.",
        hints=[
            r"Read the outer two integrals first to determine the circular shadow in the $xy$-plane.",
            r"Convert $x^2 + y^2$ to $r^2$ and $\sqrt{x^2 + y^2}$ to $r$ in both the $z$-limits and the integrand.",
            r"Include the factor $r$ in $dV = r\,dz\,dr\,d\theta$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 10. Volume or integral between a paraboloid and a cone (Level 3, compute)
# ---------------------------------------------------------------------------
@family("int_polar.cyl_paraboloid_cone", ["cylindrical", "triple-integrals", "quadrics"], 3, "compute", 140,
        "Cylindrical integral over a solid bounded by paraboloids and cones")
def cyl_paraboloid_cone(rng):
    r, z = sp.symbols("r z", positive=True)
    while True:
        solid = rng.choice(["cone_downparab", "upparab_cone", "two_parabs"])
        if solid == "cone_downparab":
            m = rng.choice([1, 2])
            k = rng.choice([1, 2, 3])
            R = rng.choice([1, 2, 3])
            H = m * R**2 + k * R
            z_bot = k * r
            z_top = H - m * r**2
            bot_tex = rf"z = {_coef_tex(k, r'\sqrt{x^2 + y^2}')}"
            top_tex = rf"z = {H} - {_coef_tex(m, r'(x^2 + y^2)')}"
            f_choice = rng.choice(["one", "sqrt"])
        elif solid == "upparab_cone":
            m = rng.choice([1, 2])
            R = rng.choice([2, 3, 4])
            k = m * R
            z_bot = m * r**2
            z_top = k * r
            bot_tex = rf"z = {_coef_tex(m, r'(x^2 + y^2)')}"
            top_tex = rf"z = {_coef_tex(k, r'\sqrt{x^2 + y^2}')}"
            f_choice = rng.choice(["one", "r2", "z"])
        else:  # two_parabs
            m1 = rng.choice([1, 2, 3])
            m2 = rng.choice([1, 2, 3])
            R = rng.choice([1, 2, 3])
            H = (m1 + m2) * R**2
            z_bot = m1 * r**2
            z_top = H - m2 * r**2
            bot_tex = rf"z = {_coef_tex(m1, r'(x^2 + y^2)')}"
            top_tex = rf"z = {H} - {_coef_tex(m2, r'(x^2 + y^2)')}"
            f_choice = rng.choice(["one", "r2", "z"])

        if f_choice == "one":
            f_pol = sp.Integer(1)
            ask_prefix = "Find the volume of the solid $D$"
            f_tex = "1"
        elif f_choice == "sqrt":
            c = rng.choice([1, 2, 3])
            f_pol = c * r
            f_tex = _coef_tex(c, r"\sqrt{x^2 + y^2}")
            ask_prefix = rf"Evaluate $\iiint_D {f_tex}\,dV$, where $D$ is the solid"
        elif f_choice == "r2":
            c = rng.choice([1, 2])
            f_pol = c * r**2
            f_tex = _coef_tex(c, r"(x^2 + y^2)")
            ask_prefix = rf"Evaluate $\iiint_D {f_tex}\,dV$, where $D$ is the solid"
        else:  # z
            f_pol = z
            f_tex = "z"
            ask_prefix = r"Evaluate $\iiint_D z\,dV$, where $D$ is the solid"

        ans = sp.simplify(2 * sp.pi * sp.integrate(sp.integrate(f_pol * r, (z, z_bot, z_top)), (r, 0, R)))
        d_no_r = sp.simplify(2 * sp.pi * sp.integrate(sp.integrate(f_pol, (z, z_bot, z_top)), (r, 0, R)))
        d_zero_bot = sp.simplify(2 * sp.pi * sp.integrate(sp.integrate(f_pol * r, (z, 0, z_top)), (r, 0, R)))
        d_half_angle = sp.simplify(ans / 2)
        # Adding instead of subtracting the lower surface (sign error on z_bot)
        z_inner_sum = sp.integrate(f_pol, (z, 0, z_top)) + sp.integrate(f_pol, (z, 0, z_bot))
        d_add_bot = sp.simplify(2 * sp.pi * sp.integrate(z_inner_sum * r, (r, 0, R)))

        if _all_distinct([ans, d_no_r, d_zero_bot, d_half_angle, d_add_bot]):
            break

    def check():
        # Independent horizontal z-slicing (dr dz order)
        if solid == "cone_downparab":
            z_mid = k * R
            part1 = sp.integrate(2 * sp.pi * sp.integrate(f_pol * r, (r, 0, z / k)), (z, 0, z_mid))
            part2 = sp.integrate(2 * sp.pi * sp.integrate(f_pol * r, (r, 0, sp.sqrt((H - z) / m))), (z, z_mid, H))
            return sp.simplify(part1 + part2)
        if solid == "upparab_cone":
            z_max = k * R
            return sp.simplify(sp.integrate(2 * sp.pi * sp.integrate(f_pol * r, (r, z / k, sp.sqrt(z / m))), (z, 0, z_max)))
        # two_parabs
        z_mid = m1 * R**2
        part1 = sp.integrate(2 * sp.pi * sp.integrate(f_pol * r, (r, 0, sp.sqrt(z / m1))), (z, 0, z_mid))
        part2 = sp.integrate(2 * sp.pi * sp.integrate(f_pol * r, (r, 0, sp.sqrt((H - z) / m2))), (z, z_mid, H))
        return sp.simplify(part1 + part2)

    z_inner = sp.simplify(sp.integrate(f_pol, (z, z_bot, z_top)))
    return Q(
        stem=rf"{ask_prefix} bounded below by ${bot_tex}$ and above by ${top_tex}$.",
        answer=ans,
        distractors=[
            (d_no_r, "coordinates", r"The Jacobian factor $r$ in $dV = r\,dz\,dr\,d\theta$ was omitted."),
            (d_zero_bot, "region", r"This integrates from $z = 0$ to the upper surface, ignoring the lower bounding surface."),
            (d_half_angle, "calculation", r"This uses $\pi$ instead of $2\pi$ for the full revolution $0 \le \theta \le 2\pi$."),
            (d_add_bot, "sign", r"The lower surface contribution was added rather than subtracted when evaluating the $z$-integral."),
        ],
        solution=[
            rf"Set the two surfaces equal in cylindrical coordinates: ${_tex(z_bot)} = {_tex(z_top)}$ gives $r = {R}$ (for $r > 0$), so the shadow is the disk $0 \le r \le {R}$, $0 \le \theta \le 2\pi$.",
            rf"Integrate over $z$ first: $\int_{{{_tex(z_bot)}}}^{{{_tex(z_top)}}} {_tex(f_pol)}\,dz = {_tex(z_inner)}$.",
            rf"Multiply by $r$ and integrate over $r \in [0, {R}]$ and $\theta \in [0, 2\pi]$: $2\pi \int_0^{{{R}}} \left({_tex(sp.expand(z_inner * r))}\right)\,dr = {_tex(ans)}$.",
        ],
        idea=r"Find the intersection curve of the top and bottom surfaces to get the shadow radius $R$, then integrate $r\,dz\,dr\,d\theta$ from the lower surface to the upper surface.",
        hints=[
            r"Convert both surfaces to cylindrical coordinates and solve $z_{\text{bottom}} = z_{\text{top}}$ for $r \ge 0$.",
            r"Set up $\int_0^{2\pi} \int_0^R \int_{z_{\text{bottom}}}^{z_{\text{top}}} f\,r\,dz\,dr\,d\theta$ and integrate with respect to $z$ first.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 11. Sphere with cylinder or plane cap via cylindrical coordinates (Level 4, multi-topic)
# ---------------------------------------------------------------------------
@family("int_polar.cyl_icecream_sphere", ["cylindrical", "triple-integrals", "spheres-space"], 4, "multi-topic", 160,
        "Cylindrical integral inside a sphere with a cylinder or plane")
def cyl_icecream_sphere(rng):
    triples = [(3, 4, 5), (4, 3, 5), (6, 8, 10), (8, 6, 10), (5, 12, 13), (12, 5, 13)]
    z = sp.Symbol("z", real=True)

    while True:
        a, b, R = rng.choice(triples)
        variant = rng.choice(["napkin_vol", "hemi_cyl_vol", "hemi_out_z", "cap_z"])

        if variant == "napkin_vol":
            stem = (
                rf"Find the volume of the solid $D$ that lies inside the sphere $x^2 + y^2 + z^2 \le {R**2}$ "
                rf"and outside the cylinder $x^2 + y^2 = {a**2}$."
            )
            ans = sp.Rational(4, 3) * sp.pi * b**3
            d1 = sp.Rational(2, 3) * sp.pi * b**3
            d2 = sp.Rational(4, 3) * sp.pi * (R**3 - b**3)
            d3 = sp.Rational(8, 3) * sp.pi * b**3
            d4 = sp.Rational(4, 3) * sp.pi * R**3 - 2 * sp.pi * a**2 * b
            d_specs = [
                (d1, "region", rf"This integrates only $z \ge 0$ (the upper half) instead of $-\sqrt{{{R**2} - r^2}} \le z \le \sqrt{{{R**2} - r^2}}$."),
                (d2, "region", rf"This integrates inside the cylinder ($0 \le r \le {a}$) instead of outside (${a} \le r \le {R}$)."),
                (d3, "calculation", rf"The factor $\tfrac{{1}}{{2}}$ from the substitution $u = {R**2} - r^2$, $du = -2r\,dr$ was omitted."),
                (d4, "region", rf"This subtracts only a flat cylinder of height ${2 * b}$ from the sphere, neglecting the two curved polar caps."),
            ]
            sol = [
                rf"In cylindrical coordinates, ${a} \le r \le {R}$, $0 \le \theta \le 2\pi$, and $-\sqrt{{{R**2} - r^2}} \le z \le \sqrt{{{R**2} - r^2}}$.",
                rf"Integrating in $z$ and $\theta$ gives $V = 2\pi \int_{{{a}}}^{{{R}}} 2r\sqrt{{{R**2} - r^2}}\,dr = 4\pi\left[-\tfrac{{1}}{{3}}({R**2} - r^2)^{{3/2}}\right]_{{{a}}}^{{{R}}}$.",
                rf"Since ${R**2} - {a**2} = {b**2}$, $V = \frac{{4\pi}}{{3}}({b**2})^{{3/2}} = {_tex(ans)}$.",
            ]
            hints = [
                rf"Outside the cylinder and inside the sphere means ${a} \le r \le {R}$ and $|z| \le \sqrt{{{R**2} - r^2}}$.",
                rf"After integrating over $z$, use $u = {R**2} - r^2$ and note that ${R**2} - {a**2} = {b**2}$.",
            ]
        elif variant == "hemi_cyl_vol":
            stem = (
                rf"Find the volume of the solid $D$ that lies inside the sphere $x^2 + y^2 + z^2 \le {R**2}$, "
                rf"above the plane $z = 0$, and inside the cylinder $x^2 + y^2 \le {a**2}$."
            )
            ans = sp.Rational(2, 3) * sp.pi * (R**3 - b**3)
            d1 = sp.Rational(4, 3) * sp.pi * (R**3 - b**3)
            d2 = sp.Rational(2, 3) * sp.pi * b**3
            d3 = sp.Rational(2, 3) * sp.pi * R**3
            d4 = sp.pi * a**2 * b
            d_specs = [
                (d1, "region", r"This includes both $z \ge 0$ and $z \le 0$ instead of staying above $z = 0$."),
                (d2, "region", rf"This integrates outside the cylinder (${a} \le r \le {R}$) instead of inside ($0 \le r \le {a}$)."),
                (d3, "calculation", rf"This computes the entire upper hemisphere, forgetting to stop at $r = {a}$."),
                (d4, "region", rf"This finds only the flat cylinder up to $z = {b}$, leaving off the spherical dome above it."),
            ]
            sol = [
                rf"In cylindrical coordinates, $0 \le r \le {a}$, $0 \le \theta \le 2\pi$, and $0 \le z \le \sqrt{{{R**2} - r^2}}$.",
                rf"Thus $V = 2\pi \int_0^{{{a}}} r\sqrt{{{R**2} - r^2}}\,dr = 2\pi\left[-\tfrac{{1}}{{3}}({R**2} - r^2)^{{3/2}}\right]_0^{{{a}}}$.",
                rf"Using ${R**2} - {a**2} = {b**2}$ gives $V = \frac{{2\pi}}{{3}}({R}^3 - {b}^3) = {_tex(ans)}$.",
            ]
            hints = [
                rf"Describe $D$ in cylindrical coordinates with $0 \le r \le {a}$ and $0 \le z \le \sqrt{{{R**2} - r^2}}$.",
                rf"Use $u = {R**2} - r^2$ and simplify $\sqrt{{{R**2} - {a**2}}} = {b}$.",
            ]
        elif variant == "hemi_out_z":
            stem = (
                rf"Evaluate $\iiint_D z\,dV$, where $D$ is the solid inside the sphere $x^2 + y^2 + z^2 \le {R**2}$, "
                rf"above $z = 0$, and outside the cylinder $x^2 + y^2 = {a**2}$."
            )
            ans = sp.Rational(1, 4) * sp.pi * b**4
            d1 = sp.Rational(1, 2) * sp.pi * b**4
            d2 = sp.Rational(1, 4) * sp.pi * (R**4 - b**4)
            d3 = sp.pi * (R**2 * (R - a) - sp.Rational(R**3 - a**3, 3))
            d4 = sp.Rational(1, 8) * sp.pi * b**4
            d_specs = [
                (d1, "calculation", rf"The factor $\tfrac{{1}}{{2}}$ from $\int_0^{{\sqrt{{{R**2}-r^2}}}} z\,dz = \tfrac{{1}}{{2}}({R**2} - r^2)$ was omitted."),
                (d2, "region", rf"This integrates inside the cylinder ($0 \le r \le {a}$) instead of outside (${a} \le r \le {R}$)."),
                (d3, "coordinates", r"The Jacobian factor $r$ from $dV = r\,dz\,dr\,d\theta$ was omitted."),
                (d4, "calculation", r"This uses $\pi$ instead of $2\pi$ for the $\theta$-integral."),
            ]
            sol = [
                rf"In cylindrical coordinates, ${a} \le r \le {R}$, $0 \le \theta \le 2\pi$, and $0 \le z \le \sqrt{{{R**2} - r^2}}$.",
                rf"The $z$-integral gives $\int_0^{{\sqrt{{{R**2} - r^2}}}} z\,dz = \tfrac{{1}}{{2}}({R**2} - r^2)$, so the triple integral becomes $\pi \int_{{{a}}}^{{{R}}} ({R**2} - r^2)r\,dr$.",
                rf"Setting $u = {R**2} - r^2$ ($u({a}) = {b**2}$, $u({R}) = 0$) gives $\frac{{\pi}}{{2}}\int_0^{{{b**2}}} u\,du = \frac{{\pi}}{{4}}({b**2})^2 = {_tex(ans)}$.",
            ]
            hints = [
                rf"Integrate $z$ from $0$ to $\sqrt{{{R**2} - r^2}}$ first—the square root disappears when squared.",
                rf"Then integrate over ${a} \le r \le {R}$ using $u = {R**2} - r^2$.",
            ]
        else:  # cap_z
            stem = (
                rf"Evaluate $\iiint_D z\,dV$, where $D$ is the spherical cap inside the sphere "
                rf"$x^2 + y^2 + z^2 \le {R**2}$ and above the plane $z = {b}$."
            )
            ans = sp.Rational(1, 4) * sp.pi * a**4
            d1 = sp.Rational(1, 2) * sp.pi * a**4
            d2 = sp.Rational(1, 4) * sp.pi * (R**4 - b**4)
            d3 = sp.Rational(2, 3) * sp.pi * a**3
            d4 = sp.Rational(1, 3) * sp.pi * (R - b) ** 2 * (2 * R + b)
            d_specs = [
                (d1, "calculation", r"The factor $\tfrac{1}{2}$ from $\int z\,dz = \tfrac{1}{2}z^2$ was omitted."),
                (d2, "region", rf"This uses $z = 0$ instead of $z = {b}$ as the lower limit of $z$."),
                (d3, "coordinates", r"The Jacobian factor $r$ from $dV = r\,dz\,dr\,d\theta$ was omitted."),
                (d4, "misread", r"This computes the volume $\iiint_D 1\,dV$ of the spherical cap instead of $\iiint_D z\,dV$."),
            ]
            sol = [
                rf"The plane $z = {b}$ meets the sphere where $x^2 + y^2 = {R**2} - {b**2} = {a**2}$, so the shadow is $0 \le r \le {a}$, $0 \le \theta \le 2\pi$.",
                rf"Integrating $z$ from ${b}$ to $\sqrt{{{R**2} - r^2}}$ gives $\tfrac{{1}}{{2}}({R**2} - r^2 - {b**2}) = \tfrac{{1}}{{2}}({a**2} - r^2)$.",
                rf"Thus $\iiint_D z\,dV = 2\pi \int_0^{{{a}}} \tfrac{{1}}{{2}}({a**2} - r^2)r\,dr = \pi\left[\tfrac{{{a**2} r^2}}{{2}} - \tfrac{{r^4}}{{4}}\right]_0^{{{a}}} = {_tex(ans)}$.",
            ]
            hints = [
                rf"Intersect $z = {b}$ with $x^2 + y^2 + z^2 = {R**2}$ to find the radius of the $xy$-projection.",
                rf"Integrate $z$ from ${b}$ to $\sqrt{{{R**2} - r^2}}$ first, then multiply by $r$ and integrate over the disk.",
            ]

        if _all_distinct([ans, *(d[0] for d in d_specs)]):
            break

    def check():
        # Independent horizontal disk/washer z-slicing
        if variant == "napkin_vol":
            return sp.simplify(sp.integrate(sp.pi * (R**2 - z**2 - a**2), (z, -b, b)))
        if variant == "hemi_cyl_vol":
            return sp.simplify(sp.integrate(sp.pi * a**2, (z, 0, b)) + sp.integrate(sp.pi * (R**2 - z**2), (z, b, R)))
        if variant == "hemi_out_z":
            return sp.simplify(sp.integrate(z * sp.pi * (R**2 - z**2 - a**2), (z, 0, b)))
        return sp.simplify(sp.integrate(z * sp.pi * (R**2 - z**2), (z, b, R)))

    return Q(
        stem=stem,
        answer=ans,
        distractors=d_specs,
        solution=sol,
        idea=r"In cylindrical coordinates, a sphere boundary $z = \pm\sqrt{R^2 - r^2}$ pairs naturally with the Jacobian factor $r$ for a clean $u = R^2 - r^2$ substitution.",
        hints=hints,
        check=check,
    )


# ---------------------------------------------------------------------------
# 12. Centre of mass z-coordinate of a solid of revolution (Level 4, multi-topic)
# ---------------------------------------------------------------------------
@family("int_polar.cyl_center_of_mass", ["cylindrical", "mass-center", "triple-integrals"], 4, "multi-topic", 165,
        "Centre of mass of a solid of revolution in cylindrical coordinates")
def cyl_center_of_mass(rng):
    r, z = sp.symbols("r z", positive=True)

    while True:
        solid = rng.choice(["up_parab", "down_parab", "up_cone", "down_cone"])
        dens_kind = rng.choice(["const", "z", "r"])
        c = rng.choice([1, 2, 3]) if dens_kind != "const" else 1

        if solid == "up_parab":
            m = rng.choice([1, 2])
            R = rng.choice([2, 3])
            H = m * R**2
            z_bot, z_top = m * r**2, sp.Integer(H)
            solid_desc = rf"bounded below by the paraboloid $z = {_coef_tex(m, r'(x^2 + y^2)')}$ and above by the plane $z = {H}$"
            r_of_z = sp.sqrt(z / m)
        elif solid == "down_parab":
            m = rng.choice([1, 2])
            R = rng.choice([2, 3])
            H = m * R**2
            z_bot, z_top = sp.Integer(0), H - m * r**2
            solid_desc = rf"bounded below by $z = 0$ and above by the paraboloid $z = {H} - {_coef_tex(m, r'(x^2 + y^2)')}$"
            r_of_z = sp.sqrt((H - z) / m)
        elif solid == "up_cone":
            k = rng.choice([1, 2])
            R = rng.choice([2, 3, 4])
            H = k * R
            z_bot, z_top = k * r, sp.Integer(H)
            solid_desc = rf"bounded below by the cone $z = {_coef_tex(k, r'\sqrt{x^2 + y^2}')}$ and above by the plane $z = {H}$"
            r_of_z = z / k
        else:  # down_cone
            k = rng.choice([1, 2])
            R = rng.choice([2, 3, 4])
            H = k * R
            z_bot, z_top = sp.Integer(0), H - k * r
            solid_desc = rf"bounded below by $z = 0$ and above by the cone $z = {H} - {_coef_tex(k, r'\sqrt{x^2 + y^2}')}$"
            r_of_z = (H - z) / k

        if dens_kind == "const":
            delta = sp.Integer(1)
            dens_desc = "with constant density"
        elif dens_kind == "z":
            delta = c * z
            dens_desc = rf"with density $\delta(x,y,z) = {_coef_tex(c, 'z')}$"
        else:
            delta = c * r
            dens_desc = rf"with density $\delta(x,y,z) = {_coef_tex(c, r'\sqrt{x^2 + y^2}')}$"

        mass = sp.simplify(2 * sp.pi * sp.integrate(sp.integrate(delta * r, (z, z_bot, z_top)), (r, 0, R)))
        mxy = sp.simplify(2 * sp.pi * sp.integrate(sp.integrate(z * delta * r, (z, z_bot, z_top)), (r, 0, R)))
        zbar = sp.simplify(mxy / mass)

        # Distractors (all positive rationals, same form as zbar)
        mass_nor = sp.simplify(2 * sp.pi * sp.integrate(sp.integrate(delta, (z, z_bot, z_top)), (r, 0, R)))
        mxy_nor = sp.simplify(2 * sp.pi * sp.integrate(sp.integrate(z * delta, (z, z_bot, z_top)), (r, 0, R)))
        d_no_r = sp.simplify(mxy_nor / mass_nor)
        d_mid = sp.Rational(H, 2)
        d_flip = sp.simplify(H - zbar)

        if dens_kind != "const":
            vol = sp.simplify(2 * sp.pi * sp.integrate(sp.integrate(r, (z, z_bot, z_top)), (r, 0, R)))
            mxy_unif = sp.simplify(2 * sp.pi * sp.integrate(sp.integrate(z * r, (z, z_bot, z_top)), (r, 0, R)))
            d4 = sp.simplify(mxy_unif / vol)
            d4_cat = "concept"
            d4_msg = r"This computes the unweighted geometric centroid, ignoring the variable density $\delta$."
        else:
            d4 = sp.simplify(2 * zbar)
            d4_cat = "calculation"
            d4_msg = r"This drops the factor $\tfrac{1}{2}$ when evaluating $\int z\,dz = \tfrac{1}{2}z^2$ in $M_{xy}$."

        if _all_distinct([zbar, d_no_r, d_mid, d_flip, d4]):
            break

    def check():
        # Independent horizontal z-slicing
        m_chk = sp.integrate(2 * sp.pi * sp.integrate(delta * r, (r, 0, r_of_z)), (z, 0, H))
        mxy_chk = sp.integrate(2 * sp.pi * z * sp.integrate(delta * r, (r, 0, r_of_z)), (z, 0, H))
        return sp.simplify(mxy_chk / m_chk)

    mass_step = (
        rf"Taking constant density $\delta = 1$ (any constant cancels in $\bar{{z}}$), $M = \iiint_D 1\,dV = {_tex(mass)}$ and $M_{{xy}} = \iiint_D z\,dV = {_tex(mxy)}$."
        if dens_kind == "const"
        else rf"Compute mass $M = \iiint_D \delta\,dV = {_tex(mass)}$ and moment $M_{{xy}} = \iiint_D z\,\delta\,dV = {_tex(mxy)}$."
    )
    return Q(
        stem=rf"Find $\bar{{z}}$, the $z$-coordinate of the centre of mass of the solid $D$ {solid_desc}, {dens_desc}.",
        answer=zbar,
        distractors=[
            (d_no_r, "coordinates", r"The Jacobian factor $r$ was omitted from $dV = r\,dz\,dr\,d\theta$ in both $M$ and $M_{xy}$ (it does not cancel)."),
            (d_mid, "concept", rf"This simply takes the midpoint ${H}/2$ of the $z$-range, ignoring how the cross-sectional area varies with $z$."),
            (d_flip, "region", rf"This reports ${H} - \bar{{z}}$, reflecting the solid upside down."),
            (d4, d4_cat, d4_msg),
        ],
        solution=[
            rf"In cylindrical coordinates, $0 \le r \le {R}$, $0 \le \theta \le 2\pi$, and ${_tex(z_bot)} \le z \le {_tex(z_top)}$.",
            mass_step,
            rf"Therefore $\bar{{z}} = \dfrac{{M_{{xy}}}}{{M}} = \dfrac{{{_tex(mxy)}}}{{{_tex(mass)}}} = {_tex(zbar)}$.",
        ],
        idea=r"The centre of mass height is $\bar{z} = M_{xy}/M$. The polar factor $r$ weights outer radii more heavily and does not cancel out of the ratio.",
        hints=[
            r"Set up both $M = \iiint_D \delta\,dV$ and $M_{xy} = \iiint_D z\,\delta\,dV$ in cylindrical coordinates.",
            r"Be sure to include $dV = r\,dz\,dr\,d\theta$ in both integrals; omitting $r$ changes the ratio.",
            r"Divide $M_{xy}$ by $M$ to find $\bar{z}$, and check that $0 < \bar{z} < H$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 13. Change the order of integration in cylindrical coordinates (Level 4, order-change)
# ---------------------------------------------------------------------------
@family("int_polar.cyl_order_change", ["cylindrical", "triple-order"], 4, "order-change", 130,
        "Reverse the order of dz and dr in a cylindrical triple integral")
def cyl_order_change(rng):
    r, z = sp.symbols("r z", positive=True)

    def fmt_order(order, t1, t2, o1, o2, i1, i2, has_r):
        jac = r"f(r,\theta,z)\,r" if has_r else r"f(r,\theta,z)"
        diffs = r"dr\,dz\,d\theta" if order == "dr_dz" else r"dz\,dr\,d\theta"
        return rf"$\int_{{{_tex(t1)}}}^{{{_tex(t2)}}} \int_{{{_tex(o1)}}}^{{{_tex(o2)}}} \int_{{{_tex(i1)}}}^{{{_tex(i2)}}} {jac}\,{diffs}$"

    while True:
        th1, th2 = rng.choice([(sp.Integer(0), 2 * sp.pi), (sp.Integer(0), sp.pi), (sp.Integer(0), sp.pi / 2)])
        variant = rng.choice(["in_up_parab", "under_cone", "in_cone", "under_down_parab", "out_up_parab_rev"])
        R = rng.choice([2, 3, 4])

        if variant == "in_up_parab":
            m = rng.choice([1, 2, 3])
            H = m * R**2
            src_order, dst_order = "dz_dr", "dr_dz"
            src = (sp.Integer(0), sp.Integer(R), m * r**2, sp.Integer(H))
            cand = [
                (sp.Integer(0), sp.Integer(H), sp.Integer(0), sp.sqrt(z / m), True),
                (sp.Integer(0), sp.Integer(H), sp.sqrt(z / m), sp.Integer(R), True),
                (sp.Integer(0), sp.Integer(H), sp.Integer(0), m * z**2, True),
                (sp.Integer(0), sp.Integer(R), sp.Integer(0), sp.sqrt(z / m), True),
                (sp.Integer(0), sp.Integer(H), sp.Integer(0), sp.sqrt(z / m), False),
            ]
            d_meta = [
                ("region", r"This selects the complementary region outside the paraboloid instead of inside it."),
                ("algebra", rf"The curve $z = {_coef_tex(m, 'r^2')}$ was not inverted to $r = {_tex(sp.sqrt(z / m))}$."),
                ("region", rf"The outer $z$-limit should be the top height ${H}$, not the radius ${R}$."),
                ("coordinates", r"The Jacobian factor $r$ was dropped when changing the order of integration."),
            ]
            curve_step = rf"In the $rz$-plane, $0 \le r \le {R}$ and ${_tex(m * r**2)} \le z \le {H}$ describes the region above $z = {_tex(m * r**2)}$ and below $z = {H}$."
        elif variant == "under_cone":
            k = rng.choice([2, 3])
            H = k * R
            src_order, dst_order = "dz_dr", "dr_dz"
            src = (sp.Integer(0), sp.Integer(R), sp.Integer(0), k * r)
            cand = [
                (sp.Integer(0), sp.Integer(H), z / k, sp.Integer(R), True),
                (sp.Integer(0), sp.Integer(H), sp.Integer(0), z / k, True),
                (sp.Integer(0), sp.Integer(H), k * z, sp.Integer(R), True),
                (sp.Integer(0), sp.Integer(R), z / k, sp.Integer(R), True),
                (sp.Integer(0), sp.Integer(H), z / k, sp.Integer(R), False),
            ]
            d_meta = [
                ("region", rf"This integrates inside the cone ($0 \le r \le z/{k}$) rather than underneath it ($z/{k} \le r \le {R}$)."),
                ("algebra", rf"Solving $z = {k}r$ for $r$ gives $r = z/{k}$, not $r = {k}z$."),
                ("region", rf"The maximum height of the cone at $r = {R}$ is $z = {H}$, not $z = {R}$."),
                ("coordinates", r"The Jacobian factor $r$ was dropped when changing the order of integration."),
            ]
            curve_step = rf"In the $rz$-plane, $0 \le r \le {R}$ and $0 \le z \le {k}r$ is the triangle below the line $z = {k}r$, so $z/{k} \le r \le {R}$ for $0 \le z \le {H}$."
        elif variant == "in_cone":
            k = rng.choice([2, 3])
            H = k * R
            src_order, dst_order = "dz_dr", "dr_dz"
            src = (sp.Integer(0), sp.Integer(R), k * r, sp.Integer(H))
            cand = [
                (sp.Integer(0), sp.Integer(H), sp.Integer(0), z / k, True),
                (sp.Integer(0), sp.Integer(H), z / k, sp.Integer(R), True),
                (sp.Integer(0), sp.Integer(H), sp.Integer(0), k * z, True),
                (sp.Integer(0), sp.Integer(R), sp.Integer(0), z / k, True),
                (sp.Integer(0), sp.Integer(H), sp.Integer(0), z / k, False),
            ]
            d_meta = [
                ("region", rf"This integrates outside the cone ($z/{k} \le r \le {R}$) instead of inside it ($0 \le r \le z/{k}$)."),
                ("algebra", rf"Solving $z = {k}r$ for $r$ gives $r = z/{k}$, not $r = {k}z$."),
                ("region", rf"The outer $z$-limit is the top plane $z = {H}$, not $z = {R}$."),
                ("coordinates", r"The Jacobian factor $r$ was dropped when changing the order of integration."),
            ]
            curve_step = rf"In the $rz$-plane, $0 \le r \le {R}$ and ${k}r \le z \le {H}$ is the triangle above $z = {k}r$, so $0 \le r \le z/{k}$ for $0 \le z \le {H}$."
        elif variant == "under_down_parab":
            m = rng.choice([1, 2])
            H = m * R**2
            src_order, dst_order = "dz_dr", "dr_dz"
            src = (sp.Integer(0), sp.Integer(R), sp.Integer(0), H - m * r**2)
            cand = [
                (sp.Integer(0), sp.Integer(H), sp.Integer(0), sp.sqrt((H - z) / m), True),
                (sp.Integer(0), sp.Integer(H), sp.sqrt((H - z) / m), sp.Integer(R), True),
                (sp.Integer(0), sp.Integer(H), sp.Integer(0), sp.sqrt(z / m), True),
                (sp.Integer(0), sp.Integer(R), sp.Integer(0), sp.sqrt((H - z) / m), True),
                (sp.Integer(0), sp.Integer(H), sp.Integer(0), sp.sqrt((H - z) / m), False),
            ]
            d_meta = [
                ("region", r"This integrates outside the downward paraboloid instead of under it."),
                ("algebra", rf"Solving $z = {H} - {_tex(m * r**2)}$ for $r$ gives ${_tex(sp.sqrt((H - z) / m))}$, not ${_tex(sp.sqrt(z / m))}$."),
                ("region", rf"At $r = 0$, the apex reaches $z = {H}$, not $z = {R}$."),
                ("coordinates", r"The Jacobian factor $r$ was dropped when changing the order of integration."),
            ]
            curve_step = rf"In the $rz$-plane, $0 \le z \le {H} - {_tex(m * r**2)}$ gives $0 \le z \le {H}$ and $0 \le r \le {_tex(sp.sqrt((H - z) / m))}$."
        else:  # out_up_parab_rev: given dr dz, rewrite as dz dr
            m = rng.choice([1, 2])
            H = m * R**2
            src_order, dst_order = "dr_dz", "dz_dr"
            src = (sp.Integer(0), sp.Integer(H), sp.sqrt(z / m), sp.Integer(R))
            cand = [
                (sp.Integer(0), sp.Integer(R), sp.Integer(0), m * r**2, True),
                (sp.Integer(0), sp.Integer(R), m * r**2, sp.Integer(H), True),
                (sp.Integer(0), sp.Integer(H), sp.Integer(0), m * r**2, True),
                (sp.Integer(0), sp.Integer(R), sp.Integer(0), m * r, True),
                (sp.Integer(0), sp.Integer(R), sp.Integer(0), m * r**2, False),
            ]
            d_meta = [
                ("region", rf"This integrates above the paraboloid (${_tex(m * r**2)} \le z \le {H}$) instead of below it ($0 \le z \le {_tex(m * r**2)}$)."),
                ("region", rf"The outer $r$-limit is the cylinder radius $r = {R}$, not the height ${H}$."),
                ("algebra", rf"Squaring $r = {_tex(sp.sqrt(z / m))}$ gives $z = {_tex(m * r**2)}$, not $z = {_tex(m * r)}$."),
                ("coordinates", r"The Jacobian factor $r$ was dropped when changing the order of integration."),
            ]
            curve_step = rf"In the $rz$-plane, $0 \le z \le {H}$ and ${_tex(sp.sqrt(z / m))} \le r \le {R}$ lies below $z = {_tex(m * r**2)}$, so $0 \le r \le {R}$ and $0 \le z \le {_tex(m * r**2)}$."

        src_tex = fmt_order(src_order, th1, th2, *src, True)
        opts = [fmt_order(dst_order, th1, th2, *c_spec) for c_spec in cand]
        if len(set(opts)) == 5:
            break

    target_order_tex = r"$dr\,dz\,d\theta$" if dst_order == "dr_dz" else r"$dz\,dr\,d\theta$"

    def eval_spec(order, o1, o2, i1, i2, has_r, test_fn):
        integrand = test_fn * (r if has_r else sp.Integer(1))
        if order == "dz_dr":
            inner = sp.integrate(integrand, (z, i1, i2))
            return sp.N(sp.integrate(inner, (r, o1, o2)), 20)
        inner = sp.integrate(integrand, (r, i1, i2))
        return sp.N(sp.integrate(inner, (z, o1, o2)), 20)

    def check():
        test_fns = [sp.Integer(1), z, r**2]
        ref = [complex(eval_spec(src_order, *src, True, fn)).real for fn in test_fns]
        out = []
        for c_spec in cand:
            ok = True
            for fn, rv in zip(test_fns, ref):
                cv = complex(eval_spec(dst_order, *c_spec, fn))
                if abs(cv.imag) > 1e-8 or abs(cv.real - rv) > 1e-6 * max(1.0, abs(rv)):
                    ok = False
                    break
            out.append(ok)
        return out

    return Q(
        stem=(
            rf"Rewrite the cylindrical triple integral {src_tex} (for an arbitrary continuous function $f$) "
            rf"in the order {target_order_tex}."
        ),
        answer=opts[0],
        distractors=[(opts[i + 1], d_meta[i][0], d_meta[i][1]) for i in range(4)],
        solution=[
            curve_step,
            rf"Keeping the $\theta$-bounds $[{_tex(th1)}, {_tex(th2)}]$ and the cylindrical volume element $r\,{target_order_tex.strip('$')}$ unchanged gives {opts[0]}.",
        ],
        idea=r"Treat $(r, z)$ as a 2D region in the $rz$-half-plane ($r \ge 0$), sketch its boundary curve, reverse the limits just like a double integral, and always keep the factor $r$.",
        hints=[
            r"Sketch the 2D cross-section in the $rz$-plane ($r \ge 0$) defined by the inner two integrals.",
            r"Solve the boundary equation for the new inner variable, and keep the factor $r$ in the integrand.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 14. Symmetry and vanishing cylindrical triple integrals (Level 5, unfamiliar)
# ---------------------------------------------------------------------------
@family("int_polar.cyl_symmetry_vanish", ["cylindrical", "triple-integrals"], 5, "unfamiliar", 105,
        "Symmetry of cylindrical triple integrals on shifted and cut solids")
def cyl_symmetry_vanish(rng):
    scenario = rng.choice(["shift_x", "shift_y", "half_parab_y", "half_cone_x", "quarter_sym_z", "full_parab"])
    a = rng.choice([2, 3, 4])
    H = rng.choice([2, 3, 4])
    m = rng.choice([1, 2])

    if scenario == "shift_x":
        solid_desc = rf"the shifted cylinder $(x - {a})^2 + y^2 \le {a**2}$, $0 \le z \le {H}$"
        th1, th2 = -math.pi / 2.0, math.pi / 2.0
        rmax_fn = lambda th, a=a: 2.0 * a * math.cos(th)
        z1_fn, z2_fn = (lambda r: 0.0), (lambda r, H=H: float(H))
        items = [
            (r"\iiint_D y(x^2 + y^2 + z)\,dV", lambda x, y, z: y * (x * x + y * y + z), None, None),
            (r"\iiint_D x(x^2 + y^2 + z)\,dV", lambda x, y, z: x * (x * x + y * y + z), "region",
             r"Because the cylinder is shifted to $x \ge 0$, $x$ is positive everywhere inside $D$, so this integral is positive."),
            (r"\iiint_D (x^2 - y^2)z\,dV", lambda x, y, z: (x * x - y * y) * z, "coordinates",
             r"On an origin-centred cylinder $\int_0^{2\pi}\cos(2\theta)\,d\theta = 0$, but on the shifted cylinder $r = 2a\cos\theta$ weights $\theta \approx 0$ more heavily, making this positive."),
            (r"\iiint_D x y^2\,dV", lambda x, y, z: x * y * y, "concept",
             r"Both $x > 0$ and $y^2 > 0$ inside $D$, so the integrand never changes sign."),
            (r"\iiint_D z(x^2 + y^2)\,dV", lambda x, y, z: z * (x * x + y * y), "sign",
             r"Every factor in $z(x^2 + y^2)$ is positive in the interior of $D$."),
        ]
        sym_explain = rf"$D$ is symmetric across the plane $y = 0$ (since replacing $y$ by $-y$ preserves $(x - {a})^2 + y^2 \le {a**2}$ and $0 \le z \le {H}$), and $y(x^2 + y^2 + z)$ is odd in $y$."
    elif scenario == "shift_y":
        solid_desc = rf"the shifted cylinder $x^2 + (y - {a})^2 \le {a**2}$, $0 \le z \le {H}$"
        th1, th2 = 0.0, math.pi
        rmax_fn = lambda th, a=a: 2.0 * a * math.sin(th)
        z1_fn, z2_fn = (lambda r: 0.0), (lambda r, H=H: float(H))
        items = [
            (r"\iiint_D x(x^2 + y^2 + z)\,dV", lambda x, y, z: x * (x * x + y * y + z), None, None),
            (r"\iiint_D y(x^2 + y^2 + z)\,dV", lambda x, y, z: y * (x * x + y * y + z), "region",
             r"Because the cylinder is shifted into $y \ge 0$, $y > 0$ everywhere inside $D$, making this integral positive."),
            (r"\iiint_D (y^2 - x^2)z\,dV", lambda x, y, z: (y * y - x * x) * z, "coordinates",
             r"The shift to $y \ge 0$ makes $y^2$ larger than $x^2$ on average across $D$, so the integral is positive rather than zero."),
            (r"\iiint_D x^2 y\,dV", lambda x, y, z: x * x * y, "concept",
             r"Inside $D$, both $x^2 > 0$ and $y > 0$, so the integral is strictly positive."),
            (r"\iiint_D z(x^2 + y^2)\,dV", lambda x, y, z: z * (x * x + y * y), "sign",
             r"Every factor in $z(x^2 + y^2)$ is positive in the interior of $D$."),
        ]
        sym_explain = rf"$D$ is symmetric across the plane $x = 0$ (replacing $x$ by $-x$ preserves $x^2 + (y - {a})^2 \le {a**2}$), and $x(x^2 + y^2 + z)$ is odd in $x$."
    elif scenario == "half_parab_y":
        H_p = m * a**2
        solid_desc = rf"the half-paraboloid solid ${_coef_tex(m, r'(x^2 + y^2)')} \le z \le {H_p}$, $y \ge 0$"
        th1, th2 = 0.0, math.pi
        rmax_fn = lambda th, a=a: float(a)
        z1_fn, z2_fn = (lambda r, m=m: float(m) * r * r), (lambda r, H_p=H_p: float(H_p))
        items = [
            (r"\iiint_D x(x^2 + y^2 + z)\,dV", lambda x, y, z: x * (x * x + y * y + z), None, None),
            (r"\iiint_D y(x^2 + y^2 + z)\,dV", lambda x, y, z: y * (x * x + y * y + z), "region",
             r"Since $y \ge 0$ on $D$, the integrand is strictly positive in the interior of $D$."),
            (r"\iiint_D x^2 y\,dV", lambda x, y, z: x * x * y, "concept",
             r"Although $D$ is symmetric in $x$, $x^2$ is even in $x$ and $y > 0$, so the integral is positive."),
            (r"\iiint_D (x + y)z\,dV", lambda x, y, z: (x + y) * z, "algebra",
             r"The $xz$ term integrates to $0$, leaving $\iiint_D yz\,dV > 0$."),
            (r"\iiint_D z(x^2 + y^2)\,dV", lambda x, y, z: z * (x * x + y * y), "sign",
             r"Both $z$ and $x^2 + y^2$ are positive everywhere in the interior of $D$."),
        ]
        sym_explain = r"In cylindrical coordinates $0 \le \theta \le \pi$, so $D$ is symmetric across $x = 0$ ($\int_0^\pi \cos\theta\,d\theta = 0$), and $x(x^2 + y^2 + z)$ is odd in $x$."
    elif scenario == "half_cone_x":
        solid_desc = rf"the half-cone solid $\sqrt{{x^2 + y^2}} \le z \le {a}$, $x \ge 0$"
        th1, th2 = -math.pi / 2.0, math.pi / 2.0
        rmax_fn = lambda th, a=a: float(a)
        z1_fn, z2_fn = (lambda r: r), (lambda r, a=a: float(a))
        items = [
            (r"\iiint_D y(x^2 + y^2 + z)\,dV", lambda x, y, z: y * (x * x + y * y + z), None, None),
            (r"\iiint_D x(x^2 + y^2 + z)\,dV", lambda x, y, z: x * (x * x + y * y + z), "region",
             r"Since $x \ge 0$ on $D$, this integrand is strictly positive in the interior of $D$."),
            (r"\iiint_D x y^2\,dV", lambda x, y, z: x * y * y, "concept",
             r"Both $x > 0$ and $y^2 > 0$ inside $D$, so this integral is strictly positive."),
            (r"\iiint_D (x + y)z\,dV", lambda x, y, z: (x + y) * z, "algebra",
             r"The $yz$ term vanishes by symmetry, leaving $\iiint_D xz\,dV > 0$."),
            (r"\iiint_D z(x^2 + y^2)\,dV", lambda x, y, z: z * (x * x + y * y), "sign",
             r"Both $z$ and $x^2 + y^2$ are positive throughout the interior of $D$."),
        ]
        sym_explain = r"In cylindrical coordinates $-\pi/2 \le \theta \le \pi/2$, so $D$ is symmetric across $y = 0$ ($\int_{-\pi/2}^{\pi/2} \sin\theta\,d\theta = 0$), and $y(x^2 + y^2 + z)$ is odd in $y$."
    elif scenario == "quarter_sym_z":
        solid_desc = rf"the quarter-cylinder $x^2 + y^2 \le {a**2}$, $x \ge 0$, $y \ge 0$, $-{H} \le z \le {H}$"
        th1, th2 = 0.0, math.pi / 2.0
        rmax_fn = lambda th, a=a: float(a)
        z1_fn, z2_fn = (lambda r, H=H: -float(H)), (lambda r, H=H: float(H))
        items = [
            (r"\iiint_D z(x^2 + y^2 + 1)\,dV", lambda x, y, z: z * (x * x + y * y + 1.0), None, None),
            (r"\iiint_D x(z^2 + 1)\,dV", lambda x, y, z: x * (z * z + 1.0), "region",
             r"Because $D$ lies in the first quadrant, $x > 0$ throughout the interior, so this integral is positive."),
            (r"\iiint_D y(z^2 + 1)\,dV", lambda x, y, z: y * (z * z + 1.0), "region",
             r"Because $D$ lies in the first quadrant, $y > 0$ throughout the interior, so this integral is positive."),
            (r"\iiint_D x y (z^2 + 1)\,dV", lambda x, y, z: x * y * (z * z + 1.0), "concept",
             r"Every factor is positive inside $D$, so there is no cancellation."),
            (r"\iiint_D z^2(x^2 + y^2)\,dV", lambda x, y, z: z * z * (x * x + y * y), "sign",
             r"Although $D$ is symmetric in $z$, $z^2$ is even in $z$ and strictly positive for $z \ne 0$."),
        ]
        sym_explain = rf"$D$ is symmetric across the plane $z = 0$ (since $-{H} \le z \le {H}$), and $z(x^2 + y^2 + 1)$ is odd in $z$."
    else:  # full_parab
        H_p = m * a**2
        solid_desc = rf"the full paraboloid solid ${_coef_tex(m, r'(x^2 + y^2)')} \le z \le {H_p}$"
        th1, th2 = 0.0, 2.0 * math.pi
        rmax_fn = lambda th, a=a: float(a)
        z1_fn, z2_fn = (lambda r, m=m: float(m) * r * r), (lambda r, H_p=H_p: float(H_p))
        items = [
            (r"\iiint_D (x^2 - y^2)z\,dV", lambda x, y, z: (x * x - y * y) * z, None, None),
            (r"\iiint_D x^2 z\,dV", lambda x, y, z: x * x * z, "concept",
             r"Unlike $x$, the function $x^2$ is nonnegative, so $x^2 z > 0$ inside $D$."),
            (r"\iiint_D y^2 z\,dV", lambda x, y, z: y * y * z, "concept",
             r"Both $y^2 \ge 0$ and $z > 0$ on $D$, so this integral is strictly positive."),
            (r"\iiint_D (x^2 + y^2)z\,dV", lambda x, y, z: (x * x + y * y) * z, "sign",
             r"Both $x^2 + y^2$ and $z$ are positive throughout the interior of $D$."),
            (r"\iiint_D (x^2 + y^2 + x)z\,dV", lambda x, y, z: (x * x + y * y + x) * z, "algebra",
             r"The $xz$ term vanishes by symmetry, leaving $\iiint_D (x^2 + y^2)z\,dV > 0$."),
        ]
        sym_explain = r"In cylindrical coordinates, $(x^2 - y^2)z = r^2 z \cos(2\theta)$, and $\int_0^{2\pi} \cos(2\theta)\,d\theta = 0$ while $r$ and $z$ bounds are independent of $\theta$."

    opts = [f"${it[0]}$" for it in items]

    def check():
        out = []
        for _, fn, _, _ in items:
            def int_th(th_v):
                rm = rmax_fn(th_v)
                if rm <= 1e-12:
                    return 0.0
                c_th, s_th = math.cos(th_v), math.sin(th_v)
                def int_r(rv):
                    x_v, y_v = rv * c_th, rv * s_th
                    return rv * _gl_quad(lambda zv: fn(x_v, y_v, zv), z1_fn(rv), z2_fn(rv), n=6)
                return _gl_quad(int_r, 0.0, rm, n=8)
            val = _gl_quad(int_th, th1, th2, n=16)
            out.append(abs(val) < 1e-9)
        return out

    return Q(
        stem=rf"Let $D$ be {solid_desc}. Which of the following triple integrals equals $0$?",
        answer=opts[0],
        distractors=[(opts[i], items[i][2], items[i][3]) for i in range(1, 5)],
        solution=[
            sym_explain,
            rf"Therefore {opts[0]} $= 0$, while each of the other four integrals has a positive value over $D$.",
        ],
        idea=r"Before claiming a cylindrical integral vanishes by $\theta$-symmetry, check whether the region's $r$- and $\theta$-limits actually possess that symmetry—shifted cylinders break origin-centred symmetry.",
        hints=[
            r"Determine which coordinate reflections ($x \mapsto -x$, $y \mapsto -y$, $z \mapsto -z$) or rotations leave $D$ unchanged.",
            r"An integral vanishes if the integrand is odd under a symmetry of $D$, or if a $\theta$-factor integrates to $0$ over a $\theta$-independent $r$- and $z$-domain.",
        ],
        check=check,
    )
