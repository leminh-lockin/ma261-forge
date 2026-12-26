"""Question families for Curves and Motion (Purdue MA 26100, Briggs 3rd ed., Ch. 12.1 & 14.1-14.3)."""
import math
import re
import mpmath
import sympy as sp
from gen.core import Q, family, nz, tex, vec

t = sp.Symbol("t", real=True)
_X, _Y, _Z = sp.symbols("x y z")


def _to_real(val):
    v = complex(sp.N(sp.sympify(val), 20))
    if abs(v.imag) > 1e-9 or math.isnan(v.real) or math.isinf(v.real):
        raise ValueError(f"Non-real value: {val}")
    return v.real


def _distinct_numeric(vals):
    """True if all 5 scalar or Tuple values are finite reals and pairwise separated."""
    if len(vals) != 5:
        return False
    pts = []
    for v in vals:
        if isinstance(v, (tuple, list, sp.Tuple, sp.MatrixBase)):
            pts.append(tuple(_to_real(c) for c in v))
        else:
            pts.append((_to_real(v),))
    for i in range(5):
        for j in range(i):
            if len(pts[i]) != len(pts[j]):
                continue
            dist = max(abs(a - b) for a, b in zip(pts[i], pts[j]))
            scale = max(1.0, *(max(abs(a), abs(b)) for a, b in zip(pts[i], pts[j])))
            if dist <= 1e-5 * scale:
                return False
    return True


def _distinct_strings(opts):
    return len({re.sub(r"\s+", "", o) for o in opts}) == 5


def _sq_term(var_sym, shift, radius):
    base = sp.latex(var_sym) if shift == 0 else rf"({sp.latex(var_sym - shift)})"
    sq = rf"{base}^2"
    return sq if radius == 1 else rf"\frac{{{sq}}}{{{radius ** 2}}}"


def _norm_plane(a, b, c, d):
    a, b, c, d = int(a), int(b), int(c), int(d)
    g = math.gcd(math.gcd(abs(a), abs(b)), math.gcd(abs(c), abs(d)))
    if g > 1:
        a, b, c, d = a // g, b // g, c // g, d // g
    for v in (a, b, c):
        if v != 0:
            if v < 0:
                a, b, c, d = -a, -b, -c, -d
            break
    return (a, b, c, d)


def _plane_tex(a, b, c, d):
    a, b, c, d = _norm_plane(a, b, c, d)
    lhs = sp.latex(a * _X + b * _Y + c * _Z)
    return rf"${lhs} = {d}$"


# ---------------------------------------------------------------------------
# 1. parametric-2d (Level 1, compute)
# ---------------------------------------------------------------------------
@family("curves_motion.parametric_tangent_slope", ["parametric-2d"], 1, "compute", 60, "Slope of a parametric curve")
def parametric_tangent_slope(rng):
    while True:
        mode = rng.choice(["poly", "trig"])
        if mode == "poly":
            a, p = nz(rng, -3, 3), nz(rng, -2, 2)
            b, q = rng.randint(-4, 4), rng.randint(-4, 4)
            c, r = rng.randint(-3, 3), rng.randint(-3, 3)
            x_expr = a * t**2 + b * t + c
            y_expr = p * t**3 + q * t + r
            t0 = sp.Integer(rng.choice([-2, -1, 1, 2]))
        else:
            a, b = nz(rng, -4, 4), nz(rng, -4, 4)
            c, r = rng.randint(-3, 3), rng.randint(-3, 3)
            x_expr = a * sp.cos(t) + c
            y_expr = b * sp.sin(t) + r
            t0 = rng.choice([sp.pi / 6, sp.pi / 4, sp.pi / 3, 2 * sp.pi / 3, 3 * sp.pi / 4, 5 * sp.pi / 6])
        dx_expr, dy_expr = sp.diff(x_expr, t), sp.diff(y_expr, t)
        x0 = sp.simplify(x_expr.subs(t, t0))
        y0 = sp.simplify(y_expr.subs(t, t0))
        dx0 = sp.simplify(dx_expr.subs(t, t0))
        dy0 = sp.simplify(dy_expr.subs(t, t0))
        if x0 == 0 or y0 == 0 or dx0 == 0 or dy0 == 0:
            continue
        ans = sp.simplify(dy0 / dx0)
        wrong = [
            sp.simplify(dx0 / dy0),
            sp.simplify(y0 / x0),
            sp.simplify(dy0),
            sp.simplify(-dy0 / dx0),
        ]
        if _distinct_numeric([ans, *wrong]):
            break

    sign_msg = (
        r"This differentiates $\cos t$ as $+\sin t$, so $x'(t)$ and the slope get the wrong sign."
        if mode == "trig"
        else r"This loses a minus sign when evaluating or dividing $y'(t_0)$ and $x'(t_0)$."
    )

    def check():
        with mpmath.workdps(30):
            xf = sp.lambdify(t, x_expr, "mpmath")
            yf = sp.lambdify(t, y_expr, "mpmath")
            t0m = mpmath.mpf(str(sp.N(t0, 30)))
            x0m = xf(t0m)
            h = mpmath.mpf("1e-8")
            step = mpmath.mpf("1e-9")
            tp = mpmath.findroot(lambda s: xf(s) - (x0m + h), (t0m, t0m + step))
            tm = mpmath.findroot(lambda s: xf(s) - (x0m - h), (t0m, t0m - step))
            return float((yf(tp) - yf(tm)) / (2 * h))

    return Q(
        stem=rf"A plane curve is given by $x(t) = {tex(x_expr)}$ and $y(t) = {tex(y_expr)}$ for $t \in \mathbb{{R}}$. Find the slope $\frac{{dy}}{{dx}}$ of the tangent line at $t = {tex(t0)}$.",
        answer=ans,
        distractors=[
            (wrong[0], "formula", r"This computes $\frac{dx/dt}{dy/dt}$ instead of $\frac{dy/dt}{dx/dt}$."),
            (wrong[1], "concept", r"This divides the coordinates $y(t_0)$ and $x(t_0)$ instead of their derivatives."),
            (wrong[2], "formula", r"This computes $y'(t_0)$ alone and forgets to divide by $x'(t_0)$."),
            (wrong[3], "sign", sign_msg),
        ],
        solution=[
            rf"Differentiate each component: $x'(t) = {tex(dx_expr)}$ and $y'(t) = {tex(dy_expr)}$.",
            rf"At $t = {tex(t0)}$, $x'({tex(t0)}) = {tex(dx0)}$ and $y'({tex(t0)}) = {tex(dy0)}$.",
            rf"Therefore $\frac{{dy}}{{dx}} = \frac{{y'({tex(t0)})}}{{x'({tex(t0)})}} = {tex(ans)}$.",
        ],
        idea=r"By the chain rule, the slope of a smooth parametric curve is $\frac{dy}{dx} = \frac{dy/dt}{dx/dt}$ wherever $x'(t) \ne 0$.",
        hints=[
            r"Differentiate $x(t)$ and $y(t)$ separately with respect to $t$.",
            r"Use the parametric slope formula $\frac{dy}{dx} = \frac{y'(t)}{x'(t)}$ and evaluate at $t = t_0$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 2. parametric-2d (Level 2, sign-orientation)
# ---------------------------------------------------------------------------
@family("curves_motion.parametric_orientation", ["parametric-2d"], 2, "sign-orientation", 75, "Curve, range and orientation in the plane")
def parametric_orientation(rng):
    h, k = rng.randint(-3, 3), rng.randint(-3, 3)
    a, b = rng.choice([(2, 2), (3, 3), (2, 3), (3, 2), (1, 3), (3, 1), (2, 4), (4, 2)])
    sx, sy = rng.choice([-1, 1]), rng.choice([-1, 1])
    pattern = rng.choice(["cos_sin_0_pi", "cos_sin_half", "sin_cos_0_pi", "sin_cos_half"])

    if pattern == "cos_sin_0_pi":
        x_expr, y_expr = h + sx * a * sp.cos(t), k + sy * b * sp.sin(t)
        t1, t2 = sp.Integer(0), sp.pi
        half = "upper" if sy > 0 else "lower"
        orient = "counterclockwise" if sx * sy > 0 else "clockwise"
    elif pattern == "cos_sin_half":
        x_expr, y_expr = h + sx * a * sp.cos(t), k + sy * b * sp.sin(t)
        t1, t2 = -sp.pi / 2, sp.pi / 2
        half = "right" if sx > 0 else "left"
        orient = "counterclockwise" if sx * sy > 0 else "clockwise"
    elif pattern == "sin_cos_0_pi":
        x_expr, y_expr = h + sx * a * sp.sin(t), k + sy * b * sp.cos(t)
        t1, t2 = sp.Integer(0), sp.pi
        half = "right" if sx > 0 else "left"
        orient = "clockwise" if sx * sy > 0 else "counterclockwise"
    else:
        x_expr, y_expr = h + sx * a * sp.sin(t), k + sy * b * sp.cos(t)
        t1, t2 = -sp.pi / 2, sp.pi / 2
        half = "upper" if sy > 0 else "lower"
        orient = "clockwise" if sx * sy > 0 else "counterclockwise"

    opp_half_map = {"upper": "lower", "lower": "upper", "right": "left", "left": "right"}
    opp_half = opp_half_map[half]
    opp_orient = "clockwise" if orient == "counterclockwise" else "counterclockwise"

    if a == b:
        shape = "circle"
        eq_str = rf"{_sq_term(_X, h, 1)} + {_sq_term(_Y, k, 1)} = {a ** 2}"
    else:
        shape = "ellipse"
        eq_str = rf"{_sq_term(_X, h, a)} + {_sq_term(_Y, k, b)} = 1"

    specs = [
        (half, orient),
        (half, opp_orient),
        (opp_half, orient),
        (opp_half, opp_orient),
        ("full", orient),
    ]

    def fmt(sp_half, sp_orient):
        if sp_half == "full":
            return rf"The entire {shape} ${eq_str}$, traced once {sp_orient}."
        return rf"The {sp_half} half of the {shape} ${eq_str}$, traced {sp_orient}."

    opts = [fmt(sh, so) for sh, so in specs]

    def check():
        xf = sp.lambdify(t, x_expr, "math")
        yf = sp.lambdify(t, y_expr, "math")
        t1f, t2f = float(t1), float(t2)
        n_pts = 32
        ts = [t1f + (t2f - t1f) * j / n_pts for j in range(n_pts + 1)]
        xs = [xf(tv) for tv in ts]
        ys = [yf(tv) for tv in ts]
        on_curve = all(abs(((xv - h) / a) ** 2 + ((yv - k) / b) ** 2 - 1.0) < 1e-9 for xv, yv in zip(xs, ys))
        us = [(xv - h) / a for xv in xs]
        vs = [(yv - k) / b for yv in ys]
        cross_signs = [us[j] * vs[j + 1] - vs[j] * us[j + 1] for j in range(n_pts)]
        actual_orient = "counterclockwise" if all(c > 0 for c in cross_signs) else ("clockwise" if all(c < 0 for c in cross_signs) else "mixed")
        total_ang = sum(math.acos(max(-1.0, min(1.0, us[j] * us[j + 1] + vs[j] * vs[j + 1]))) for j in range(n_pts))
        ixs, iys = xs[1:-1], ys[1:-1]
        out = []
        for sp_half, sp_orient in specs:
            if not on_curve or sp_orient != actual_orient:
                out.append(False)
                continue
            if sp_half == "full":
                out.append(total_ang > 6.0)
            elif sp_half == "upper":
                out.append(total_ang < 4.0 and all(yv > k for yv in iys))
            elif sp_half == "lower":
                out.append(total_ang < 4.0 and all(yv < k for yv in iys))
            elif sp_half == "right":
                out.append(total_ang < 4.0 and all(xv > h for xv in ixs))
            else:
                out.append(total_ang < 4.0 and all(xv < h for xv in ixs))
        return out

    t_mid = sp.simplify((t1 + t2) / 2)
    p_start = (sp.simplify(x_expr.subs(t, t1)), sp.simplify(y_expr.subs(t, t1)))
    p_mid = (sp.simplify(x_expr.subs(t, t_mid)), sp.simplify(y_expr.subs(t, t_mid)))
    p_end = (sp.simplify(x_expr.subs(t, t2)), sp.simplify(y_expr.subs(t, t2)))

    return Q(
        stem=rf"Which description matches the plane curve $x(t) = {tex(x_expr)}$, $y(t) = {tex(y_expr)}$ for ${tex(t1)} \le t \le {tex(t2)}$ as $t$ increases?",
        answer=opts[0],
        distractors=[
            (opts[1], "orientation", "The curve lies on the correct half, but increasing $t$ moves in the opposite direction."),
            (opts[2], "region", "Checking the midpoint value of $t$ places the curve on the other half."),
            (opts[3], "orientation", "Both the half of the curve and the direction of travel are reversed."),
            (opts[4], "misread", r"Eliminating $t$ ignores the interval of length $\pi$, which traces only half the curve."),
        ],
        solution=[
            rf"Eliminating $t$ using $\cos^2 t + \sin^2 t = 1$ gives the {shape} ${eq_str}$.",
            rf"Evaluate three sample points: at $t = {tex(t1)}$, $({tex(p_start[0])}, {tex(p_start[1])})$; at $t = {tex(t_mid)}$, $({tex(p_mid[0])}, {tex(p_mid[1])})$; at $t = {tex(t2)}$, $({tex(p_end[0])}, {tex(p_end[1])})$.",
            rf"Following those points in order gives: {opts[0]}",
        ],
        idea="Eliminating the parameter gives the underlying Cartesian curve, but sample points in increasing order of $t$ are needed for the range and orientation.",
        hints=[
            r"Eliminate $t$ using $\cos^2 t + \sin^2 t = 1$ to identify the full circle or ellipse.",
            "Plug in the start, midpoint, and end values of $t$ to determine which half is traced and in which direction.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 3. parametric-2d (Level 3, compute)
# ---------------------------------------------------------------------------
@family("curves_motion.parametric_second_deriv", ["parametric-2d"], 3, "compute", 90, "Second derivative of a parametric curve")
def parametric_second_deriv(rng):
    while True:
        a = nz(rng, -3, 3)
        b = rng.randint(-4, 4)
        c = rng.randint(-3, 3)
        p = nz(rng, -2, 2)
        q = rng.randint(-3, 3)
        r = rng.randint(-4, 4)
        s_c = rng.randint(-2, 2)
        t0 = sp.Integer(rng.choice([-2, -1, 1, 2]))
        x_expr = a * t**2 + b * t + c
        y_expr = p * t**3 + q * t**2 + r * t + s_c
        xp_e, yp_e = sp.diff(x_expr, t), sp.diff(y_expr, t)
        xpp_e, ypp_e = sp.diff(xp_e, t), sp.diff(yp_e, t)
        xp = int(xp_e.subs(t, t0))
        yp = int(yp_e.subs(t, t0))
        xpp = int(xpp_e.subs(t, t0))
        ypp = int(ypp_e.subs(t, t0))
        if abs(xp) < 2 or yp == 0 or xpp == 0 or ypp == 0:
            continue
        ans = sp.Rational(xp * ypp - yp * xpp, xp**3)
        wrong = [
            sp.Rational(ypp, xpp),
            sp.Rational(xp * ypp - yp * xpp, xp**2),
            sp.Rational(yp * xpp - xp * ypp, xp**3),
            sp.Rational(ypp, xp**2),
        ]
        if _distinct_numeric([ans, *wrong]):
            break

    def check():
        with mpmath.workdps(30):
            xf = sp.lambdify(t, x_expr, "mpmath")
            yf = sp.lambdify(t, y_expr, "mpmath")
            t0m = mpmath.mpf(int(t0))
            x0m, y0m = xf(t0m), yf(t0m)
            h = mpmath.mpf("1e-6")
            step = mpmath.mpf("1e-9")
            tp = mpmath.findroot(lambda u: xf(u) - (x0m + h), (t0m, t0m + step))
            tm = mpmath.findroot(lambda u: xf(u) - (x0m - h), (t0m, t0m - step))
            return float((yf(tp) - 2 * y0m + yf(tm)) / (h**2))

    return Q(
        stem=rf"A curve in the plane is parametrized by $x(t) = {tex(x_expr)}$ and $y(t) = {tex(y_expr)}$ for $t \in \mathbb{{R}}$. Compute $\left.\frac{{d^2 y}}{{dx^2}}\right|_{{t = {tex(t0)}}}$.",
        answer=ans,
        distractors=[
            (wrong[0], "formula", r"This divides $y''(t)$ by $x''(t)$ instead of differentiating $\frac{dy}{dx}$ with respect to $x$."),
            (wrong[1], "formula", r"This computes $\frac{d}{dt}\left(\frac{dy}{dx}\right)$ and forgets the extra division by $x'(t)$."),
            (wrong[2], "sign", r"The terms in the numerator of the quotient rule for $\frac{d}{dt}\left(\frac{y'}{x'}\right)$ were subtracted in reverse order."),
            (wrong[3], "formula", r"This drops the $x''(t)$ term when differentiating $\frac{y'(t)}{x'(t)}$ with respect to $t$."),
        ],
        solution=[
            rf"Find the first and second derivatives: $x'({tex(t0)}) = {xp}$, $x''({tex(t0)}) = {xpp}$, $y'({tex(t0)}) = {yp}$, and $y''({tex(t0)}) = {ypp}$.",
            rf"Use $\frac{{d^2 y}}{{dx^2}} = \frac{{\frac{{d}}{{dt}}(y'/x')}}{{x'}} = \frac{{x' y'' - y' x''}}{{(x')^3}}$.",
            rf"Substituting at $t = {tex(t0)}$ gives $\frac{{({xp})({ypp}) - ({yp})({xpp})}}{{({xp})^3}} = {tex(ans)}$.",
        ],
        idea=r"The second derivative of a parametric curve is $\frac{d^2y}{dx^2} = \frac{\frac{d}{dt}(dy/dx)}{dx/dt}$, never $\frac{y''(t)}{x''(t)}$.",
        hints=[
            r"First write $\frac{dy}{dx} = \frac{y'(t)}{x'(t)}$ as a function of $t$.",
            r"Differentiate $\frac{dy}{dx}$ with respect to $t$ using the quotient rule, then divide by $x'(t)$ once more.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 4. vector-functions (Level 1, compute)
# ---------------------------------------------------------------------------
@family("curves_motion.vector_limit", ["vector-functions"], 1, "compute", 75, "Limit of a vector-valued function")
def vector_limit(rng):
    while True:
        a = rng.choice([-2, -1, 0, 1, 2])
        b = nz(rng, -5, 5)
        k = rng.choice([-5, -4, -3, -2, 2, 3, 4, 5])
        m = rng.choice([1, 2, 3]) if a == 0 else 1
        p = rng.choice([-4, -3, -2, 2, 3, 4])
        if a + b == 0 or sp.Rational(k, m) == 1:
            continue

        u = t - a
        num1 = sp.expand((t - a) * (t + b))
        den1 = u
        L1 = sp.Integer(a + b)

        num2 = sp.sin(sp.expand(k * u))
        den2 = sp.expand(m * u)
        L2 = sp.Rational(k, m)

        num3 = sp.exp(sp.expand(p * u)) - 1
        den3 = u
        L3 = sp.Integer(p)

        ans = sp.Tuple(L1, L2, L3)
        bad_L1 = sp.Integer(a - b)  # second factor misread as (t - b)
        wrong = [
            sp.Tuple(L1, sp.Integer(1), L3),
            sp.Tuple(L1, L2, sp.Integer(1)),
            sp.Tuple(bad_L1, L2, L3),
            sp.Tuple(L1, sp.Integer(0), L3),
        ]
        if _distinct_numeric([ans, *wrong]):
            break

    tex_c1 = rf"\frac{{{tex(num1)}}}{{{tex(den1)}}}"
    tex_c2 = rf"\frac{{\sin({tex(sp.expand(k * u))})}}{{{tex(den2)}}}"
    tex_c3 = rf"\frac{{e^{{{tex(sp.expand(p * u))}}} - 1}}{{{tex(den3)}}}"

    pairs = [(num1, den1), (num2, den2), (num3, den3)]

    def check():
        with mpmath.workdps(30):
            am = mpmath.mpf(a)
            h = mpmath.mpf("1e-10")
            vals = []
            for num_e, den_e in pairs:
                nf = sp.lambdify(t, num_e, "mpmath")
                df = sp.lambdify(t, den_e, "mpmath")
                vp = nf(am + h) / df(am + h)
                vm = nf(am - h) / df(am - h)
                vals.append(float((vp + vm) / 2))
            return sp.Tuple(*vals)

    return Q(
        stem=rf"Evaluate the limit $\lim_{{t \to {a}}} \mathbf r(t)$ for $\mathbf r(t) = \left\langle {tex_c1},\; {tex_c2},\; {tex_c3} \right\rangle$. Give the resulting vector as an ordered triple $(x, y, z)$.",
        answer=ans,
        distractors=[
            (wrong[0], "formula", r"This replaces $\lim_{u \to 0}\frac{\sin(ku)}{mu}$ by $1$ instead of $\frac{k}{m}$."),
            (wrong[1], "formula", r"This drops the chain-rule factor when evaluating the exponential limit."),
            (wrong[2], "sign", rf"A sign error in factoring the first numerator turns the factor ${tex(t + b)}$ into ${tex(t - b)}$."),
            (wrong[3], "concept", r"This treats $\frac{\sin(0)}{0}$ as $0$ instead of evaluating the indeterminate form."),
        ],
        solution=[
            rf"Take the limit of each component separately as $t \to {a}$.",
            rf"First component: $\frac{{({tex(t - a)})({tex(t + b)})}}{{{tex(t - a)}}} = {tex(t + b)} \to {tex(L1)}$. Second component: since $\frac{{\sin w}}{{w}} \to 1$ as $w = {tex(sp.expand(k * u))} \to 0$, $\frac{{\sin({tex(sp.expand(k * u))})}}{{{tex(den2)}}} \to {tex(L2)}$. Third component: by L'Hôpital's rule, $\frac{{{p} e^{{{tex(sp.expand(p * u))}}}}}{{1}} \to {tex(L3)}$.",
            rf"Thus $\lim_{{t \to {a}}} \mathbf r(t) = {tex(ans)}$.",
        ],
        idea="The limit of a vector-valued function is computed component by component and exists exactly when every component limit exists.",
        hints=[
            "Compute the three scalar limits independently.",
            "Factor the polynomial numerator in the first component, and use standard trig and exponential limits (or L'Hôpital's rule) for the second and third.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 5. vector-functions (Level 2, equivalent)
# ---------------------------------------------------------------------------
@family("curves_motion.curve_on_surface", ["vector-functions", "quadrics"], 2, "equivalent", 75, "Surface containing a space curve")
def curve_on_surface(rng):
    a, b = rng.choice([(2, 1), (1, 2), (2, 3), (3, 2), (3, 1), (1, 3), (2, 2), (3, 3), (4, 2), (2, 4)])
    c = rng.choice([1, 2, 3])
    w = rng.choice([1, 2, 3])
    d = nz(rng, -3, 3)
    kind_surf = rng.choice(["paraboloid", "cone", "hyperboloid", "ellipsoid"])

    x_sq = _sq_term(_X, 0, a)
    y_sq = _sq_term(_Y, 0, b)
    x_mul = rf"{a ** 2} x^2" if a > 1 else r"x^2"
    y_mul = rf"{b ** 2} y^2" if b > 1 else r"y^2"
    z_sq = _sq_term(_Z, 0, c)

    if kind_surf == "paraboloid":
        r_vec = [a * t * sp.cos(w * t), b * t * sp.sin(w * t), c * t**2 + d]
        z_lin = sp.latex(_Z - d) if c == 1 else rf"\frac{{{sp.latex(_Z - d)}}}{{{c}}}"
        z_bad_shift = sp.latex(_Z + d) if c == 1 else rf"\frac{{{sp.latex(_Z + d)}}}{{{c}}}"
        z_sq_shift = rf"({sp.latex(_Z - d)})^2" if c == 1 else rf"\frac{{({sp.latex(_Z - d)})^2}}{{{c ** 2}}}"
        opts = [
            rf"${x_sq} + {y_sq} = {z_lin}$",
            rf"${x_sq} + {y_sq} = {z_bad_shift}$",
            rf"${x_sq} + {y_sq} = {z_sq_shift}$",
            rf"${x_mul} + {y_mul} = {z_lin}$",
            rf"${x_sq} - {y_sq} = {z_lin}$",
        ]
        res_fns = [
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 - (z - d) / c,
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 - (z + d) / c,
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 - ((z - d) / c) ** 2,
            lambda x, y, z: a**2 * x**2 + b**2 * y**2 - (z - d) / c,
            lambda x, y, z: x**2 / a**2 - y**2 / b**2 - (z - d) / c,
        ]
        reasons = [
            ("sign", rf"Solving $z = {tex(r_vec[2])}$ for $t^2$ gives $t^2 = {z_lin}$; here the constant was moved with the wrong sign."),
            ("algebra", rf"The expression ${z_lin}$ already equals $t^2$, so squaring it produces $t^4$ instead of $t^2$."),
            ("algebra", rf"Isolating cosine and sine divides $x$ by ${a}$ and $y$ by ${b}$, so ${a ** 2}$ and ${b ** 2}$ must divide $x^2$ and $y^2$, not multiply them."),
            ("formula", rf"Eliminating $\cos({tex(w * t)})$ and $\sin({tex(w * t)})$ requires adding the squares, not subtracting them."),
        ]
        sol_steps = [
            rf"Isolate the trig factors: $\frac{{x}}{{{a}}} = t\cos({tex(w * t)})$ and $\frac{{y}}{{{b}}} = t\sin({tex(w * t)})$.",
            rf"Square and add to get ${x_sq} + {y_sq} = t^2$, and note $t^2 = {z_lin}$ from the $z$-component.",
            rf"Therefore every point on the curve lies on the elliptic paraboloid {opts[0]}.",
        ]
    elif kind_surf == "cone":
        r_vec = [a * t * sp.cos(w * t), b * t * sp.sin(w * t), c * t]
        z_lin = r"z" if c == 1 else rf"\frac{{z}}{{{c}}}"
        opts = [
            rf"${x_sq} + {y_sq} = {z_sq}$",
            rf"${x_sq} + {y_sq} = {z_lin}$",
            rf"${x_sq} + {y_sq} - {z_sq} = 1$",
            rf"${x_sq} - {y_sq} = {z_sq}$",
            rf"${x_mul} + {y_mul} = {z_sq}$",
        ]
        res_fns = [
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 - z**2 / c**2,
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 - z / c,
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 - z**2 / c**2 - 1,
            lambda x, y, z: x**2 / a**2 - y**2 / b**2 - z**2 / c**2,
            lambda x, y, z: a**2 * x**2 + b**2 * y**2 - z**2 / c**2,
        ]
        reasons = [
            ("algebra", rf"The left-hand side equals $t^2$ but ${z_lin} = t$, so the right-hand side must be squared."),
            ("concept", "The curve passes through the origin at $t = 0$, so the surface must be a cone ($= 0$), not a hyperboloid ($= 1$)."),
            ("sign", rf"Using $\cos^2({tex(w * t)}) + \sin^2({tex(w * t)}) = 1$ requires a plus sign between the $x^2$ and $y^2$ terms."),
            ("algebra", rf"Isolating cosine and sine divides $x$ by ${a}$ and $y$ by ${b}$, so ${a ** 2}$ and ${b ** 2}$ belong in the denominators."),
        ]
        sol_steps = [
            rf"Compute ${x_sq} + {y_sq} = t^2(\cos^2({tex(w * t)}) + \sin^2({tex(w * t)})) = t^2$.",
            rf"From $z = {tex(c * t)}$, we have $t^2 = {z_sq}$.",
            rf"Thus the entire curve lies on the elliptic cone {opts[0]}.",
        ]
    elif kind_surf == "hyperboloid":
        r_vec = [a * sp.cosh(t) * sp.cos(w * t), b * sp.cosh(t) * sp.sin(w * t), c * sp.sinh(t)]
        opts = [
            rf"${x_sq} + {y_sq} - {z_sq} = 1$",
            rf"${x_sq} + {y_sq} + {z_sq} = 1$",
            rf"${x_sq} + {y_sq} - {z_sq} = 0$",
            rf"${x_sq} + {y_sq} - {z_sq} = -1$",
            rf"${x_mul} + {y_mul} - {z_sq} = 1$",
        ]
        res_fns = [
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 - z**2 / c**2 - 1,
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 + z**2 / c**2 - 1,
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 - z**2 / c**2,
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 - z**2 / c**2 + 1,
            lambda x, y, z: a**2 * x**2 + b**2 * y**2 - z**2 / c**2 - 1,
        ]
        reasons = [
            ("prerequisite", r"Hyperbolic functions satisfy $\cosh^2 t - \sinh^2 t = 1$, not $\cosh^2 t + \sinh^2 t = 1$."),
            ("formula", r"Because $\cosh^2 t - \sinh^2 t = 1$, the right-hand side is $1$, not $0$."),
            ("sign", r"Since $\cosh^2 t > \sinh^2 t$, subtracting $\sinh^2 t$ gives $+1$, not $-1$."),
            ("algebra", rf"The factors ${a ** 2}$ and ${b ** 2}$ should divide $x^2$ and $y^2$, not multiply them."),
        ]
        sol_steps = [
            rf"Square and add the scaled $x$- and $y$-components: ${x_sq} + {y_sq} = \cosh^2 t$.",
            rf"Subtract ${z_sq} = \sinh^2 t$ and apply $\cosh^2 t - \sinh^2 t = 1$.",
            rf"Hence the curve lies on the hyperboloid of one sheet {opts[0]}.",
        ]
    else:
        w = rng.choice([2, 3, 4])
        r_vec = [a * sp.sin(t) * sp.cos(w * t), b * sp.sin(t) * sp.sin(w * t), c * sp.cos(t)]
        z_lin = r"z" if c == 1 else rf"\frac{{z}}{{{c}}}"
        opts = [
            rf"${x_sq} + {y_sq} + {z_sq} = 1$",
            rf"${x_sq} + {y_sq} - {z_sq} = 1$",
            rf"${x_sq} + {y_sq} - {z_sq} = 0$",
            rf"${x_mul} + {y_mul} + {z_sq} = 1$",
            rf"${x_sq} + {y_sq} + {z_lin} = 1$",
        ]
        res_fns = [
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 + z**2 / c**2 - 1,
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 - z**2 / c**2 - 1,
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 - z**2 / c**2,
            lambda x, y, z: a**2 * x**2 + b**2 * y**2 + z**2 / c**2 - 1,
            lambda x, y, z: x**2 / a**2 + y**2 / b**2 + z / c - 1,
        ]
        reasons = [
            ("sign", r"Adding $\sin^2 t$ and $\cos^2 t$ gives $1$; subtracting $\cos^2 t$ does not stay constant."),
            ("concept", r"Lying on this cone would require $\sin^2 t = \cos^2 t$ for every $t$, which is false (try $t = 0$)."),
            ("algebra", rf"Isolating the trig functions divides $x$ by ${a}$ and $y$ by ${b}$, putting ${a ** 2}$ and ${b ** 2}$ in the denominators."),
            ("algebra", r"The $z$-component must be squared to match $\sin^2 t + \cos^2 t = 1$."),
        ]
        sol_steps = [
            rf"Combine the $x$- and $y$-components: ${x_sq} + {y_sq} = \sin^2 t (\cos^2({tex(w * t)}) + \sin^2({tex(w * t)})) = \sin^2 t$.",
            rf"Add ${z_sq} = \cos^2 t$ to obtain $\sin^2 t + \cos^2 t = 1$.",
            rf"Therefore the curve lies on the ellipsoid {opts[0]}.",
        ]

    def check():
        rfs = [sp.lambdify(t, comp, "math") for comp in r_vec]
        ts = [-1.7, -0.9, -0.35, 0.45, 1.1, 1.8, 2.3]
        pts = [(rfs[0](tv), rfs[1](tv), rfs[2](tv)) for tv in ts]
        return [max(abs(fn(xv, yv, zv)) for xv, yv, zv in pts) < 1e-9 for fn in res_fns]

    return Q(
        stem=rf"The space curve $\mathbf r(t) = {vec(r_vec)}$ ($t \in \mathbb{{R}}$) lies completely on which quadric surface?",
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=sol_steps,
        idea="To find a surface holding a space curve, eliminate the parameter using identities among the scaled components $x(t), y(t), z(t)$.",
        hints=[
            "Divide $x(t)$ and $y(t)$ by their constant amplitudes before squaring and adding.",
            "Compare the resulting function of $t$ with the $z$-component using a Pythagorean or hyperbolic identity.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 6. vector-functions (Level 3, equivalent)
# ---------------------------------------------------------------------------
@family("curves_motion.intersection_curve", ["vector-functions", "cylinders-traces"], 3, "equivalent", 90, "Parametrizing the intersection of two surfaces")
def intersection_curve(rng):
    R = rng.choice([2, 3, 4])
    orient = rng.choice(["counterclockwise", "clockwise"])
    surf_type = rng.choice(["plane", "saddle"])

    x_ok = R * sp.cos(t) if orient == "counterclockwise" else R * sp.sin(t)
    y_ok = R * sp.sin(t) if orient == "counterclockwise" else R * sp.cos(t)
    x_opp = R * sp.sin(t) if orient == "counterclockwise" else R * sp.cos(t)
    y_opp = R * sp.cos(t) if orient == "counterclockwise" else R * sp.sin(t)
    x_r2 = (R**2) * (sp.cos(t) if orient == "counterclockwise" else sp.sin(t))
    y_r2 = (R**2) * (sp.sin(t) if orient == "counterclockwise" else sp.cos(t))

    if surf_type == "plane":
        p, q = nz(rng, -3, 3), nz(rng, -3, 3)
        d = nz(rng, -4, 4)
        surf2_tex = rf"${sp.latex(p * _X + q * _Y + _Z)} = {d}$"
        z_ok = d - p * x_ok - q * y_ok
        z_opp = d - p * x_opp - q * y_opp
        z_r2 = d - p * x_r2 - q * y_r2
        z_bad_xy = d + p * x_ok + q * y_ok
        z_bad_d = -d - p * x_ok - q * y_ok

        cands = [
            [x_ok, y_ok, z_ok],
            [x_opp, y_opp, z_opp],
            [x_r2, y_r2, z_r2],
            [x_ok, y_ok, z_bad_xy],
            [x_ok, y_ok, z_bad_d],
        ]
        s1_fn = lambda x, y, z: x**2 + y**2 - R**2
        s2_fn = lambda x, y, z: p * x + q * y + z - d
        reasons = [
            ("orientation", "This lies on the intersection curve but traverses it in the opposite direction when viewed from above."),
            ("algebra", rf"The cylinder $x^2 + y^2 = {R ** 2}$ has radius ${R}$, not ${R ** 2}$."),
            ("sign", "When solving the plane equation for $z$, the $x$ and $y$ terms change sign when moved to the right-hand side."),
            ("sign", rf"The constant ${d}$ is already on the right-hand side, so its sign must not change when solving for $z$."),
        ]
        sol_steps = [
            rf"Parametrize the cylinder $x^2 + y^2 = {R ** 2}$ {orient} from above with $x(t) = {tex(x_ok)}$ and $y(t) = {tex(y_ok)}$ for $0 \le t \le 2\pi$.",
            rf"Solve the plane equation for $z$: $z = {sp.latex(d - p * _X - q * _Y)} = {tex(z_ok)}$.",
            rf"Thus $\mathbf r(t) = {vec(cands[0])}$ for $0 \le t \le 2\pi$.",
        ]
    else:
        k = rng.choice([-2, -1, 1, 2])
        d = nz(rng, -3, 3)
        surf2_tex = rf"$z = {sp.latex(k * _X * _Y + d)}$"
        z_ok = k * x_ok * y_ok + d
        z_opp = k * x_opp * y_opp + d
        z_no_r2 = k * R * (sp.cos(t) * sp.sin(t)) + d
        z_r2 = k * x_r2 * y_r2 + d
        z_bad_k = -k * x_ok * y_ok + d

        cands = [
            [x_ok, y_ok, z_ok],
            [x_opp, y_opp, z_opp],
            [x_ok, y_ok, z_no_r2],
            [x_r2, y_r2, z_r2],
            [x_ok, y_ok, z_bad_k],
        ]
        s1_fn = lambda x, y, z: x**2 + y**2 - R**2
        s2_fn = lambda x, y, z: z - (k * x * y + d)
        reasons = [
            ("orientation", "This parametrizes the same intersection curve, but in the opposite direction when viewed from above."),
            ("algebra", rf"Multiplying $x(t)$ and $y(t)$ produces a factor of $R^2 = {R ** 2}$, not $R = {R}$."),
            ("algebra", rf"The cylinder $x^2 + y^2 = {R ** 2}$ has radius ${R}$, not ${R ** 2}$."),
            ("sign", "The $z$-component has the opposite sign on the $xy$ term."),
        ]
        sol_steps = [
            rf"Parametrize $x^2 + y^2 = {R ** 2}$ {orient} from above with $x(t) = {tex(x_ok)}$ and $y(t) = {tex(y_ok)}$ for $0 \le t \le 2\pi$.",
            rf"Substitute into {surf2_tex} to obtain $z(t) = {tex(z_ok)}$.",
            rf"Hence $\mathbf r(t) = {vec(cands[0])}$ for $0 \le t \le 2\pi$.",
        ]

    opts = [rf"$\mathbf r(t) = {vec(c)}$" for c in cands]

    def check():
        ts = [0.25 + 0.5 * j for j in range(12)]
        h = 1e-6
        out = []
        for c_exprs in cands:
            fs = [sp.lambdify(t, e, "math") for e in c_exprs]
            on_both = all(abs(s1_fn(fs[0](tv), fs[1](tv), fs[2](tv))) < 1e-9 and abs(s2_fn(fs[0](tv), fs[1](tv), fs[2](tv))) < 1e-9 for tv in ts)
            areas = []
            for tv in ts:
                xv, yv = fs[0](tv), fs[1](tv)
                xp = (fs[0](tv + h) - fs[0](tv - h)) / (2 * h)
                yp = (fs[1](tv + h) - fs[1](tv - h)) / (2 * h)
                areas.append(xv * yp - yv * xp)
            orient_ok = all(a_val > 0 for a_val in areas) if orient == "counterclockwise" else all(a_val < 0 for a_val in areas)
            out.append(on_both and orient_ok)
        return out

    return Q(
        stem=rf"Which vector function $\mathbf r(t)$, for $0 \le t \le 2\pi$, parametrizes the curve of intersection of the cylinder $x^2 + y^2 = {R ** 2}$ and the surface {surf2_tex}, oriented {orient} when viewed from above (from the positive $z$-axis)?",
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=sol_steps,
        idea="Parametrize the simpler constraint (often a cylinder) with the required orientation first, then substitute into the second surface equation for the remaining variable.",
        hints=[
            rf"Start by parametrizing the circle $x^2 + y^2 = {R ** 2}$ in the $xy$-plane with the required orientation.",
            "Substitute your formulas for $x(t)$ and $y(t)$ into the second surface equation to solve for $z(t)$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 7. vector-derivatives (Level 2, compute)
# ---------------------------------------------------------------------------
@family("curves_motion.tangent_line_curve", ["vector-derivatives", "lines-space"], 2, "compute", 90, "Tangent line of a space curve meeting a plane")
def tangent_line_curve(rng):
    planes = [(2, "xy", "z = 0"), (1, "xz", "y = 0"), (0, "yz", "x = 0")]
    while True:
        axis, plane_name, plane_eq = rng.choice(planes)
        t0 = rng.choice([-1, 1, 2])
        c2 = [nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)]
        c1 = [rng.randint(-3, 3), rng.randint(-3, 3), rng.randint(-3, 3)]
        c0 = [rng.randint(-4, 4), rng.randint(-4, 4), rng.randint(-4, 4)]
        # Make one non-target component cubic for variety
        cubic_idx = (axis + 1) % 3
        r_exprs = [
            c2[i] * t**3 + c1[i] * t + c0[i] if i == cubic_idx else c2[i] * t**2 + c1[i] * t + c0[i]
            for i in range(3)
        ]
        v_exprs = [sp.diff(e, t) for e in r_exprs]
        a_exprs = [sp.diff(e, t) for e in v_exprs]

        r0 = [int(e.subs(t, t0)) for e in r_exprs]
        v0 = [int(e.subs(t, t0)) for e in v_exprs]
        a0 = [int(e.subs(t, t0)) for e in a_exprs]

        if r0[axis] == 0 or v0[axis] == 0 or a0[axis] == 0:
            continue
        if (2 * r0[axis]) % v0[axis] != 0:
            continue
        s = sp.Rational(-r0[axis], v0[axis])
        if abs(s) > 4:
            continue

        ans = sp.Tuple(*(r0[i] + s * v0[i] for i in range(3)))
        # Distractor 1: sign error s -> -s in the other two coordinates (still on the coordinate plane)
        d1 = sp.Tuple(*(sp.Integer(0) if i == axis else r0[i] - s * v0[i] for i in range(3)))
        # Distractor 2: forgot base point r(t0) in the non-zero coordinates
        d2 = sp.Tuple(*(sp.Integer(0) if i == axis else s * v0[i] for i in range(3)))
        # Distractor 3: swapped r(t0) and r'(t0) in the line equation L(s) = r'(t0) + s*r(t0)
        s_swap = sp.Rational(-v0[axis], r0[axis])
        d3 = sp.Tuple(*(v0[i] + s_swap * r0[i] for i in range(3)))
        # Distractor 4: used acceleration r''(t0) instead of tangent vector r'(t0)
        s_acc = sp.Rational(-r0[axis], a0[axis])
        d4 = sp.Tuple(*(r0[i] + s_acc * a0[i] for i in range(3)))
        wrong = [d1, d2, d3, d4]
        if _distinct_numeric([ans, *wrong]):
            break

    def check():
        with mpmath.workdps(30):
            rfs = [sp.lambdify(t, e, "mpmath") for e in r_exprs]
            t0m = mpmath.mpf(t0)
            h = mpmath.mpf("1e-9")
            r_num = [f(t0m) for f in rfs]
            v_num = [(f(t0m + h) - f(t0m - h)) / (2 * h) for f in rfs]
            s_num = -r_num[axis] / v_num[axis]
            return sp.Tuple(*(float(r_num[i] + s_num * v_num[i]) for i in range(3)))

    return Q(
        stem=rf"Find the point $(x, y, z)$ where the tangent line to the curve $\mathbf r(t) = {vec(r_exprs)}$ at $t = {t0}$ intersects the ${plane_name}$-plane (${plane_eq}$).",
        answer=ans,
        distractors=[
            (wrong[0], "sign", "A sign error when solving for the line parameter reversed the displacement along the tangent vector."),
            (wrong[1], "formula", r"This computes only $s\mathbf r'(t_0)$ and forgets to add the base point $\mathbf r(t_0)$."),
            (wrong[2], "concept", r"This swaps the base point $\mathbf r(t_0)$ and the direction vector $\mathbf r'(t_0)$ in the line equation."),
            (wrong[3], "concept", r"This uses the acceleration $\mathbf r''(t_0)$ instead of the tangent vector $\mathbf r'(t_0)$ as the line direction."),
        ],
        solution=[
            rf"Evaluate position and tangent vector at $t = {t0}$: $\mathbf r({t0}) = {vec(r0)}$ and $\mathbf r'({t0}) = {vec(v0)}$.",
            rf"The tangent line is $\mathbf L(s) = {vec(r0)} + s{vec(v0)}$. Setting ${plane_eq}$ gives ${tex(r0[axis] + v0[axis] * sp.Symbol('s'))} = 0$, so $s = {tex(s)}$.",
            rf"Substituting $s = {tex(s)}$ into $\mathbf L(s)$ yields the intersection point ${tex(ans)}$.",
        ],
        idea=r"The tangent line to $\mathbf r(t)$ at $t = t_0$ passes through $\mathbf r(t_0)$ with direction $\mathbf r'(t_0)$: $\mathbf L(s) = \mathbf r(t_0) + s\mathbf r'(t_0)$.",
        hints=[
            rf"Compute both $\mathbf r({t0})$ and $\mathbf r'({t0})$.",
            rf"Write $\mathbf L(s) = \mathbf r({t0}) + s\mathbf r'({t0})$ and solve for $s$ using ${plane_eq}$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 8. vector-derivatives (Level 3, compute)
# ---------------------------------------------------------------------------
@family("curves_motion.cross_product_deriv", ["vector-derivatives", "cross-product"], 3, "compute", 90, "Derivative of a cross product")
def cross_product_deriv(rng):
    u_name, v_name = rng.choice([("u", "v"), ("f", "g"), ("p", "q")])
    t0 = rng.choice([0, 1, 2, 3])
    while True:
        u0 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        du0 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        v0 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        dv0 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        term1 = du0.cross(v0)
        term2 = u0.cross(dv0)
        if term1.is_zero_matrix or term2.is_zero_matrix:
            continue
        ans_v = term1 + term2
        wrong_vs = [
            du0.cross(dv0),
            term1 - term2,       # du x v + dv x u (swapped second cross product)
            -term1 + term2,      # v x du + u x dv (swapped first cross product)
            -(term1 + term2),    # reversed both cross products
        ]
        ans = sp.Tuple(*ans_v)
        wrong = [sp.Tuple(*w) for w in wrong_vs]
        if _distinct_numeric([ans, *wrong]):
            break

    def check():
        with mpmath.workdps(30):
            t0m = mpmath.mpf(t0)
            h = mpmath.mpf("1e-9")
            u_l = [mpmath.mpf(int(c)) for c in u0]
            du_l = [mpmath.mpf(int(c)) for c in du0]
            v_l = [mpmath.mpf(int(c)) for c in v0]
            dv_l = [mpmath.mpf(int(c)) for c in dv0]

            def w_fn(s):
                dt = s - t0m
                U = [u_l[i] + dt * du_l[i] for i in range(3)]
                V = [v_l[i] + dt * dv_l[i] for i in range(3)]
                return [
                    U[1] * V[2] - U[2] * V[1],
                    U[2] * V[0] - U[0] * V[2],
                    U[0] * V[1] - U[1] * V[0],
                ]

            wp, wm = w_fn(t0m + h), w_fn(t0m - h)
            return sp.Tuple(*(float((wp[i] - wm[i]) / (2 * h)) for i in range(3)))

    U, V = rf"\mathbf {u_name}", rf"\mathbf {v_name}"
    return Q(
        stem=rf"Differentiable vector functions ${U}(t)$ and ${V}(t)$ satisfy ${U}({t0}) = {vec(u0)}$, ${U}'({t0}) = {vec(du0)}$, ${V}({t0}) = {vec(v0)}$, and ${V}'({t0}) = {vec(dv0)}$. Compute $\left.\frac{{d}}{{dt}}\!\left[{U}(t) \times {V}(t)\right]\right|_{{t={t0}}}$ as an ordered triple $(x, y, z)$.",
        answer=ans,
        distractors=[
            (wrong[0], "formula", rf"This computes ${U}'({t0}) \times {V}'({t0})$ instead of applying the product rule."),
            (wrong[1], "orientation", rf"This reverses the second cross product to ${V}'({t0}) \times {U}({t0})$, flipping its sign."),
            (wrong[2], "orientation", rf"This reverses the first cross product to ${V}({t0}) \times {U}'({t0})$, flipping its sign."),
            (wrong[3], "sign", "This reverses the order in both cross products, negating the entire derivative."),
        ],
        solution=[
            rf"Use the cross-product rule, preserving factor order: $({U} \times {V})' = {U}' \times {V} + {U} \times {V}'$.",
            rf"Compute ${U}'({t0}) \times {V}({t0}) = {vec(term1)}$ and ${U}({t0}) \times {V}'({t0}) = {vec(term2)}$.",
            rf"Adding the two vectors gives ${tex(ans)}$.",
        ],
        idea=r"The cross product obeys the product rule $(\mathbf u \times \mathbf v)' = \mathbf u' \times \mathbf v + \mathbf u \times \mathbf v'$, and the left-to-right order of factors must be kept in every term.",
        hints=[
            rf"Apply the product rule to ${U}(t) \times {V}(t)$ without changing the left-to-right order of the factors.",
            rf"Compute ${U}'({t0}) \times {V}({t0})$ and ${U}({t0}) \times {V}'({t0})$ separately, then add them.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 9. vector-derivatives (Level 4, find-error)
# ---------------------------------------------------------------------------
@family("curves_motion.vector_deriv_find_error", ["vector-derivatives", "cross-product"], 4, "find-error", 90, "Find the error in a vector derivative derivation")
def vector_deriv_find_error(rng):
    scen = rng.choice([0, 1, 2, 3])
    # Concrete polynomial test curves used by check() to test every option's claim
    r_test = sp.Matrix([t + 1, t**2, t**3 - t])
    u_test = sp.Matrix([t + 2, t**2 - 1, 2 * t])
    v_test = sp.Matrix([t**2, 1 - t, t**3 + 1])

    if scen == 0:
        rn = rng.choice(["r", "p", "q", "c"])
        R = rf"\mathbf {rn}"
        stem = (
            rf"A student differentiates ${R}(t) \times {R}'(t)$ for a twice-differentiable curve ${R}(t)$ as follows: "
            rf"Step 1: $\frac{{d}}{{dt}}[{R}(t) \times {R}'(t)] = {R}'(t) \times {R}'(t) + {R}''(t) \times {R}(t)$. "
            rf"Step 2: Since ${R}'(t) \times {R}'(t) = \mathbf 0$, drop the first term. "
            rf"Step 3: Conclude $\frac{{d}}{{dt}}[{R}(t) \times {R}'(t)] = {R}''(t) \times {R}(t)$. "
            r"Which statement about the student's work is correct?"
        )
        opts = [
            rf"Step 1 reverses the second cross product; the product rule gives ${R}(t) \times {R}''(t)$, not ${R}''(t) \times {R}(t)$.",
            rf"Step 2 is wrong because ${R}'(t) \times {R}'(t)$ equals $\lVert {R}'(t)\rVert^2$ rather than $\mathbf 0$.",
            rf"Step 1 misses a factor of $2$; the derivative is $2({R}(t) \times {R}''(t))$.",
            rf"The product rule does not apply here; the derivative is ${R}'(t) \times {R}''(t)$.",
            rf"Every step is valid, so $\frac{{d}}{{dt}}[{R}(t) \times {R}'(t)] = {R}''(t) \times {R}(t)$ always holds.",
        ]
        reasons = [
            ("concept", "The cross product of any vector with itself is always the zero vector, not its squared length."),
            ("formula", "The first term vanishes, leaving a single cross product with no factor of $2$."),
            ("formula", "The cross product satisfies a product rule; you cannot differentiate both factors at once."),
            ("orientation", "Reversing the order of a cross product changes its sign, so Step 1 introduces a sign error."),
        ]
        sol = [
            rf"The product rule preserves factor order: $\frac{{d}}{{dt}}[{R} \times {R}'] = {R}' \times {R}' + {R} \times {R}''$.",
            rf"Step 1 swapped ${R} \times {R}''$ into ${R}'' \times {R} = -({R} \times {R}'')$, changing the sign.",
            opts[0],
        ]
        idea = "Cross-product differentiation must preserve factor order because $\\mathbf a \\times \\mathbf b = -(\\mathbf b \\times \\mathbf a)$."

        def check():
            rp = r_test.diff(t)
            rpp = rp.diff(t)
            lhs = r_test.cross(rp).diff(t).subs(t, 2)
            t_ok = r_test.cross(rpp).subs(t, 2)
            t_rev = rpp.cross(r_test).subs(t, 2)
            return [
                lhs == t_ok and t_ok != t_rev,
                rp.cross(rp).subs(t, 2) == sp.Matrix([rp.dot(rp).subs(t, 2), 0, 0]),
                lhs == 2 * t_ok,
                lhs == rp.cross(rpp).subs(t, 2),
                lhs == t_rev,
            ]

    elif scen == 1:
        un, vn = rng.choice([("u", "v"), ("f", "g"), ("a", "b")])
        k = rng.choice([2, 3, 4])
        U, V = rf"\mathbf {un}", rf"\mathbf {vn}"
        stem = (
            rf"A student differentiates ${U}({k}t) \cdot {V}(t)$ for differentiable vector functions ${U}, {V}$ as follows: "
            rf"Step 1: Apply the product rule to get $\frac{{d}}{{dt}}[{U}({k}t)] \cdot {V}(t) + {U}({k}t) \cdot {V}'(t)$. "
            rf"Step 2: Write $\frac{{d}}{{dt}}[{U}({k}t)] = {U}'({k}t)$. "
            rf"Step 3: Conclude $\frac{{d}}{{dt}}[{U}({k}t) \cdot {V}(t)] = {U}'({k}t)\cdot {V}(t) + {U}({k}t)\cdot {V}'(t)$. "
            r"Which statement about the student's work is correct?"
        )
        opts = [
            rf"Step 2 omits the chain-rule factor ${k}$; the derivative of ${U}({k}t)$ is ${k}{U}'({k}t)$.",
            rf"Step 1 is wrong because the derivative of a dot product is $\frac{{d}}{{dt}}[{U}({k}t)] \cdot {V}'(t)$.",
            rf"Step 2 should divide by ${k}$, giving $\frac{{1}}{{{k}}}{U}'({k}t)$ instead of ${k}{U}'({k}t)$.",
            rf"Step 1 has the wrong sign; the dot-product rule subtracts the second term.",
            rf"Every step is valid, so $\frac{{d}}{{dt}}[{U}({k}t)\cdot {V}(t)] = {U}'({k}t)\cdot {V}(t) + {U}({k}t)\cdot {V}'(t)$ always holds.",
        ]
        reasons = [
            ("formula", "The dot product obeys the standard product rule, not the dot product of the two derivatives."),
            ("algebra", "The chain rule multiplies by the derivative of the inner function, rather than dividing by it."),
            ("sign", "The product rule for dot products adds the two terms."),
            ("formula", rf"By the chain rule, differentiating ${U}({k}t)$ brings out a factor of ${k}$."),
        ]
        sol = [
            rf"Step 1 correctly applies the dot-product rule to ${U}({k}t) \cdot {V}(t)$.",
            rf"By the chain rule for vector functions, $\frac{{d}}{{dt}}[{U}({k}t)] = {k}{U}'({k}t)$, which Step 2 missed.",
            opts[0],
        ]
        idea = r"The chain rule applies componentwise to vector functions: $\frac{d}{dt}[\mathbf u(g(t))] = g'(t)\mathbf u'(g(t))$."

        def check():
            uk = u_test.subs(t, k * t)
            up_at_kt = u_test.diff(t).subs(t, k * t)
            vp = v_test.diff(t)
            true_du = uk.diff(t).subs(t, 2)
            true_dot_d = sp.diff(uk.dot(v_test), t).subs(t, 2)
            return [
                true_du == (k * up_at_kt).subs(t, 2) and true_du != up_at_kt.subs(t, 2),
                true_dot_d == uk.diff(t).dot(vp).subs(t, 2),
                true_du == (sp.Rational(1, k) * up_at_kt).subs(t, 2),
                true_dot_d == (uk.diff(t).dot(v_test) - uk.dot(vp)).subs(t, 2),
                true_dot_d == (up_at_kt.dot(v_test) + uk.dot(vp)).subs(t, 2),
            ]

    elif scen == 2:
        rn = rng.choice(["r", "p", "q", "w"])
        R = rf"\mathbf {rn}"
        stem = (
            rf"For a differentiable vector function ${R}(t)$ with ${R}(t) \ne \mathbf 0$, a student computes $\frac{{d}}{{dt}}\lVert {R}(t)\rVert$ as follows: "
            rf"Step 1: Rewrite $\lVert {R}(t)\rVert = ({R}(t) \cdot {R}(t))^{{1/2}}$. "
            rf"Step 2: Differentiate to get $\frac{{1}}{{2}}({R}(t) \cdot {R}(t))^{{-1/2}}({R}'(t) \cdot {R}'(t))$. "
            rf"Step 3: Simplify to $\frac{{\lVert {R}'(t)\rVert^2}}{{2\lVert {R}(t)\rVert}}$. "
            r"Which statement about the student's work is correct?"
        )
        opts = [
            rf"Step 2 misapplies the product rule to ${R}(t)\cdot {R}(t)$; its derivative is $2{R}(t)\cdot {R}'(t)$, giving $\frac{{{R}(t)\cdot {R}'(t)}}{{\lVert {R}(t)\rVert}}$.",
            rf"Step 1 is wrong because $\lVert {R}(t)\rVert$ equals ${R}(t)\cdot {R}(t)$ without a square root.",
            rf"The chain rule is not needed because $\frac{{d}}{{dt}}\lVert {R}(t)\rVert = \lVert {R}'(t)\rVert$ for every smooth curve.",
            rf"Step 2 uses the wrong exponent; the outer power rule should keep exponent $+1/2$ instead of $-1/2$.",
            rf"Every step is valid, so $\frac{{d}}{{dt}}\lVert {R}(t)\rVert = \frac{{\lVert {R}'(t)\rVert^2}}{{2\lVert {R}(t)\rVert}}$ always holds.",
        ]
        reasons = [
            ("formula", r"The dot product of a vector with itself is the squared length, so the square root in Step 1 is right."),
            ("concept", "The derivative of the magnitude is not the magnitude of the derivative; consider circular motion."),
            ("algebra", r"Differentiating $u^{1/2}$ correctly reduces the exponent by $1$ to $u^{-1/2}$."),
            ("formula", rf"Differentiating ${R} \cdot {R}$ yields $2{R} \cdot {R}'$, not ${R}' \cdot {R}'$."),
        ]
        sol = [
            rf"Step 1 is valid because $\lVert {R}(t)\rVert = \sqrt{{{R}(t)\cdot {R}(t)}}$.",
            rf"By the product rule, $\frac{{d}}{{dt}}({R}\cdot {R}) = {R}'\cdot {R} + {R}\cdot {R}' = 2{R}\cdot {R}'$, so $\frac{{d}}{{dt}}\lVert {R}\rVert = \frac{{{R}\cdot {R}'}}{{\lVert {R}\rVert}}$.",
            opts[0],
        ]
        idea = r"Because $\lVert\mathbf r\rVert^2 = \mathbf r \cdot \mathbf r$, differentiating gives $\frac{d}{dt}\lVert\mathbf r(t)\rVert = \frac{\mathbf r(t)\cdot\mathbf r'(t)}{\lVert\mathbf r(t)\rVert}$."

        def check():
            rp = r_test.diff(t)
            norm_r = sp.sqrt(r_test.dot(r_test))
            d_norm = sp.simplify(sp.diff(norm_r, t).subs(t, 2))
            val_r = r_test.subs(t, 2)
            val_rp = rp.subs(t, 2)
            nr = sp.sqrt(val_r.dot(val_r))
            nrp = sp.sqrt(val_rp.dot(val_rp))
            return [
                sp.simplify(d_norm - val_r.dot(val_rp) / nr) == 0,
                sp.simplify(nr - val_r.dot(val_r)) == 0,
                sp.simplify(d_norm - nrp) == 0,
                sp.simplify(d_norm - sp.Rational(1, 2) * nr * (2 * val_r.dot(val_rp))) == 0,
                sp.simplify(d_norm - nrp**2 / (2 * nr)) == 0,
            ]

    else:
        rn = rng.choice(["r", "p", "q"])
        b_lim = rng.choice([1, 2, 3])
        R = rf"\mathbf {rn}"
        stem = (
            rf"A student evaluates $\int_0^{{{b_lim}}} {R}(t) \times {R}''(t)\,dt$ for a curve ${R}(t)$ with continuous second derivative as follows: "
            rf"Step 1: Compute $\frac{{d}}{{dt}}[{R}'(t) \times {R}(t)] = {R}''(t) \times {R}(t) + {R}'(t) \times {R}'(t)$. "
            rf"Step 2: Simplify ${R}''(t) \times {R}(t) + \mathbf 0 = {R}(t) \times {R}''(t)$. "
            rf"Step 3: Conclude $\int_0^{{{b_lim}}} {R}(t) \times {R}''(t)\,dt = {R}'({b_lim})\times {R}({b_lim}) - {R}'(0)\times {R}(0)$. "
            r"Which statement about the student's work is correct?"
        )
        opts = [
            rf"Step 2 ignores anticommutativity: ${R}''(t)\times {R}(t) = -{R}(t)\times {R}''(t)$, so an antiderivative is ${R}(t)\times {R}'(t)$.",
            rf"Step 1 is wrong because ${R}'(t)\times {R}'(t)$ does not vanish for a general curve.",
            rf"Step 3 applies the Fundamental Theorem backwards; a definite integral is the value at the lower limit minus the value at the upper limit.",
            rf"The Fundamental Theorem of Calculus does not apply to componentwise integrals of vector functions.",
            rf"Every step is valid, so $\int_0^{{{b_lim}}} {R}(t)\times {R}''(t)\,dt = {R}'({b_lim})\times {R}({b_lim}) - {R}'(0)\times {R}(0)$ always holds.",
        ]
        reasons = [
            ("concept", "The cross product of any vector with itself is always the zero vector."),
            ("sign", "The Fundamental Theorem evaluates at the upper limit minus the lower limit."),
            ("theorem", "Vector integrals are computed componentwise, so the Fundamental Theorem applies directly."),
            ("orientation", "Step 2 swapped the order of a cross product without introducing a minus sign."),
        ]
        sol = [
            rf"Step 1 is correct, and ${R}'(t)\times {R}'(t) = \mathbf 0$.",
            rf"However, ${R}''(t)\times {R}(t) = -({R}(t)\times {R}''(t))$, so $\frac{{d}}{{dt}}[{R}(t)\times {R}'(t)] = {R}(t)\times {R}''(t)$.",
            opts[0],
        ]
        idea = r"Because the cross product is anticommutative, $\frac{d}{dt}(\mathbf r \times \mathbf r') = \mathbf r \times \mathbf r''$, whereas $\frac{d}{dt}(\mathbf r' \times \mathbf r) = -\mathbf r \times \mathbf r''$."

        def check():
            rp = r_test.diff(t)
            rpp = rp.diff(t)
            integ = sp.Matrix([sp.integrate((r_test.cross(rpp))[i], (t, 0, b_lim)) for i in range(3)])
            antideriv = r_test.cross(rp)
            ftc_good = antideriv.subs(t, b_lim) - antideriv.subs(t, 0)
            student_end = rp.cross(r_test).subs(t, b_lim) - rp.cross(r_test).subs(t, 0)
            return [
                rpp.cross(r_test).subs(t, 2) == -(r_test.cross(rpp).subs(t, 2)) and integ == ftc_good,
                rp.cross(rp).subs(t, 2) != sp.Matrix([0, 0, 0]),
                sp.Matrix([sp.integrate((rpp.cross(r_test))[i], (t, 0, b_lim)) for i in range(3)]) == -student_end,
                integ != ftc_good,
                integ == student_end,
            ]

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=sol,
        idea=idea,
        hints=[
            "Check each step one by one against the vector product, chain, and cross-product rules.",
            "Pay special attention to whether a scalar factor or cross-product sign was dropped.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 10. motion (Level 2, compute)
# ---------------------------------------------------------------------------
@family("curves_motion.speed_rate_vs_accel", ["motion", "vector-derivatives"], 2, "compute", 75, "Rate of change of speed at an instant")
def speed_rate_vs_accel(rng):
    quads = [(1, 2, 2, 3), (2, 3, 6, 7), (1, 4, 8, 9), (2, 6, 9, 11), (3, 4, 0, 5), (3, 4, 12, 13)]
    while True:
        q0, q1, q2, v_len = rng.choice(quads)
        comps = [q0, q1, q2]
        rng.shuffle(comps)
        v_target = [rng.choice([-1, 1]) * c for c in comps]
        t0 = rng.choice([-1, 1, 2])
        c_quad = [rng.randint(-3, 3) for _ in range(3)]
        if all(c == 0 for c in c_quad):
            continue
        d_lin = [v_target[i] - 2 * c_quad[i] * t0 for i in range(3)]
        if max(abs(d) for d in d_lin) > 12:
            continue
        e_const = [rng.randint(-4, 4) for _ in range(3)]
        r_exprs = [c_quad[i] * t**2 + d_lin[i] * t + e_const[i] for i in range(3)]
        v0 = sp.Matrix(v_target)
        a0 = sp.Matrix([2 * c for c in c_quad])
        vda = int(v0.dot(a0))
        if vda == 0 or v0.cross(a0).is_zero_matrix:
            continue
        ans = sp.Rational(vda, v_len)
        wrong = [
            sp.sqrt(a0.dot(a0)),
            sp.Integer(vda),
            sp.Rational(vda, v_len**2),
            sp.Integer(v_len),
        ]
        if _distinct_numeric([ans, *wrong]):
            break

    def check():
        with mpmath.workdps(30):
            rfs = [sp.lambdify(t, e, "mpmath") for e in r_exprs]
            h1 = mpmath.mpf("1e-10")
            h2 = mpmath.mpf("1e-7")

            def speed(s):
                vs = [(f(s + h1) - f(s - h1)) / (2 * h1) for f in rfs]
                return mpmath.sqrt(vs[0] ** 2 + vs[1] ** 2 + vs[2] ** 2)

            t0m = mpmath.mpf(t0)
            return float((speed(t0m + h2) - speed(t0m - h2)) / (2 * h2))

    return Q(
        stem=rf"A particle moves along $\mathbf r(t) = {vec(r_exprs)}$ for $t \in \mathbb{{R}}$. Find the rate of change of its speed, $\left.\frac{{d}}{{dt}}\lVert\mathbf v(t)\rVert\right|_{{t={t0}}}$.",
        answer=ans,
        distractors=[
            (wrong[0], "concept", r"This computes $\lVert\mathbf a(t_0)\rVert$; the rate of change of speed is only the tangential component of acceleration."),
            (wrong[1], "formula", r"This computes $\mathbf v(t_0)\cdot\mathbf a(t_0)$ and forgets to divide by the speed $\lVert\mathbf v(t_0)\rVert$."),
            (wrong[2], "formula", r"This divides $\mathbf v(t_0)\cdot\mathbf a(t_0)$ by $\lVert\mathbf v(t_0)\rVert^2$ instead of $\lVert\mathbf v(t_0)\rVert$."),
            (wrong[3], "misread", rf"This gives the speed $\lVert\mathbf v({t0})\rVert$ rather than its derivative."),
        ],
        solution=[
            rf"Differentiate to find $\mathbf v({t0}) = {vec(v0)}$ and $\mathbf a({t0}) = {vec(a0)}$.",
            rf"The speed is $\lVert\mathbf v({t0})\rVert = {v_len}$ and $\mathbf v({t0})\cdot\mathbf a({t0}) = {vda}$.",
            rf"Differentiating $\lVert\mathbf v\rVert^2 = \mathbf v\cdot\mathbf v$ gives $2\lVert\mathbf v\rVert\frac{{d}}{{dt}}\lVert\mathbf v\rVert = 2\mathbf v\cdot\mathbf a$, so at $t = {t0}$ we get $\frac{{d}}{{dt}}\lVert\mathbf v\rVert = \frac{{\mathbf v \cdot \mathbf a}}{{\lVert\mathbf v\rVert}} = {tex(ans)}$.",
        ],
        idea=r"The rate of change of speed is $\frac{d}{dt}\lVert\mathbf v\rVert = \frac{\mathbf v \cdot \mathbf a}{\lVert\mathbf v\rVert}$, which differs from $\lVert\mathbf a\rVert$ whenever the path curves.",
        hints=[
            r"Differentiate $\lVert\mathbf v(t)\rVert^2 = \mathbf v(t)\cdot\mathbf v(t)$ with respect to $t$.",
            rf"Evaluate $\mathbf v({t0})$, $\mathbf a({t0})$, and $\lVert\mathbf v({t0})\rVert$, then compute $\frac{{\mathbf v({t0})\cdot\mathbf a({t0})}}{{\lVert\mathbf v({t0})\rVert}}$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 11. motion (Level 3, multi-topic)
# ---------------------------------------------------------------------------
@family("curves_motion.collide_vs_cross", ["motion", "vector-functions"], 3, "multi-topic", 105, "Particles colliding versus paths crossing")
def collide_vs_cross(rng):
    case = rng.choice(["cross", "collide", "miss"])
    quad = rng.choice([False, True])
    while True:
        P = sp.Matrix([rng.randint(-4, 4) for _ in range(3)])
        u = sp.Matrix([nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)])
        v = sp.Matrix([nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)])
        if u[0] * v[1] - u[1] * v[0] == 0:
            continue
        if case == "collide":
            t1 = t2 = rng.randint(1, 4)
            delta = 0
        elif case == "cross":
            t1, t2 = rng.sample([1, 2, 3, 4], 2)
            delta = 0
        else:
            t1 = rng.randint(1, 4)
            t2 = rng.randint(1, 4)
            delta = nz(rng, -3, 3)

        r1 = [sp.expand(P[i] + (t - t1) * u[i]) for i in range(3)]
        if quad:
            r2 = [
                sp.expand(P[0] + (t - t2) * v[0]),
                sp.expand(P[1] + (t - t2) * v[1]),
                sp.expand(P[2] + (t**2 - t2**2) + delta),
            ]
        else:
            r2 = [
                sp.expand(P[0] + (t - t2) * v[0]),
                sp.expand(P[1] + (t - t2) * v[1]),
                sp.expand(P[2] + (t - t2) * v[2] + delta),
            ]

        P_tup = (int(P[0]), int(P[1]), int(P[2]))
        Q_mat = P + (t2 - t1) * u if t1 != t2 else P + u
        Q_tup = (int(Q_mat[0]), int(Q_mat[1]), int(Q_mat[2]))
        if Q_tup != P_tup:
            break

    s_par = sp.Symbol("s", real=True)
    xy_eqs = " and ".join(rf"${tex(r1[i])} = {tex(r2[i].subs(t, s_par))}$" for i in range(2))
    opt_map = {
        ("collide", P_tup): rf"The particles collide at $({P_tup[0]}, {P_tup[1]}, {P_tup[2]})$.",
        ("cross", P_tup): rf"The paths intersect at $({P_tup[0]}, {P_tup[1]}, {P_tup[2]})$, but the particles do not collide.",
        ("collide", Q_tup): rf"The particles collide at $({Q_tup[0]}, {Q_tup[1]}, {Q_tup[2]})$.",
        ("cross", Q_tup): rf"The paths intersect at $({Q_tup[0]}, {Q_tup[1]}, {Q_tup[2]})$, but the particles do not collide.",
        ("miss", None): r"The paths do not intersect for $t \ge 0$, so the particles do not collide.",
    }

    if case == "collide":
        order = [("collide", P_tup), ("cross", P_tup), ("collide", Q_tup), ("cross", Q_tup), ("miss", None)]
        reasons = [
            ("concept", rf"Both particles reach $({P_tup[0]}, {P_tup[1]}, {P_tup[2]})$ at the same time $t = {t1}$, so they collide."),
            ("calculation", rf"Substituting $t = {t1}$ into $\mathbf r_1(t)$ gives $({P_tup[0]}, {P_tup[1]}, {P_tup[2]})$, not $({Q_tup[0]}, {Q_tup[1]}, {Q_tup[2]})$."),
            ("calculation", "This point does not lie on both trajectories."),
            ("algebra", rf"Setting $t = s = {t1}$ satisfies all three component equations."),
        ]
        sol = [
            rf"Use separate parameters $t$ and $s$ in $\mathbf r_1(t) = \mathbf r_2(s)$. The $x$- and $y$-equations {xy_eqs} give only $t = {t1}$ and $s = {t2}$.",
            rf"Check the $z$-component: $z_1({t1}) = {P_tup[2]} = z_2({t2})$, and both parameters are nonnegative.",
            rf"Since $t = s = {t1}$, the particles are at $({P_tup[0]}, {P_tup[1]}, {P_tup[2]})$ at the same instant, so they collide there.",
        ]
    elif case == "cross":
        order = [("cross", P_tup), ("collide", P_tup), ("collide", Q_tup), ("cross", Q_tup), ("miss", None)]
        reasons = [
            ("concept", rf"The particles reach $({P_tup[0]}, {P_tup[1]}, {P_tup[2]})$ at different times (the first at $t = {t1}$, the second at $t = {t2}$), so they do not collide."),
            ("misread", "Using the second particle's time inside the first particle's formula gives the wrong point."),
            ("calculation", rf"Evaluating $\mathbf r_1$ at $t = {t2}$ instead of $t = {t1}$ produces the wrong intersection point."),
            ("concept", "Setting $\\mathbf r_1(t) = \\mathbf r_2(t)$ with one parameter misses crossings that occur at different times."),
        ]
        sol = [
            rf"To test whether paths cross, solve $\mathbf r_1(t) = \mathbf r_2(s)$ with two separate parameters. The $x$- and $y$-equations {xy_eqs} give only $t = {t1}$ and $s = {t2}$.",
            rf"Check the $z$-component: $z_1({t1}) = {P_tup[2]} = z_2({t2})$, so the paths intersect at $({P_tup[0]}, {P_tup[1]}, {P_tup[2]})$.",
            rf"Because $t = {t1} \ne {t2} = s$, the particles pass through that point at different times and do not collide.",
        ]
    else:
        order = [("miss", None), ("cross", P_tup), ("collide", P_tup), ("cross", Q_tup), ("collide", Q_tup)]
        z1_val = int(r1[2].subs(t, t1))
        z2_val = int(r2[2].subs(t, t2))
        reasons = [
            ("misread", rf"The $x$- and $y$-coordinates of $\mathbf r_1({t1})$ and $\mathbf r_2({t2})$ match, but $z_1({t1}) = {z1_val} \ne {z2_val} = z_2({t2})$."),
            ("concept", "Checking only the $x$- and $y$-components ignores the mismatch in the $z$-component."),
            ("calculation", "This point does not lie on both trajectories."),
            ("calculation", "The two curves never share a point in space for any parameters."),
        ]
        sol = [
            rf"Set $\mathbf r_1(t) = \mathbf r_2(s)$ with independent parameters $t, s \ge 0$. The $x$- and $y$-equations {xy_eqs} give only $t = {t1}$ and $s = {t2}$.",
            rf"Compare the $z$-components: $z_1({t1}) = {z1_val}$ while $z_2({t2}) = {z2_val}$, which are unequal.",
            "Therefore the paths do not intersect for $t \\ge 0$, and the particles do not collide.",
        ]

    opts = [opt_map[k] for k in order]

    def check():
        s_sym = sp.Symbol("s", real=True)
        eqs = [r1[i] - r2[i].subs(t, s_sym) for i in range(3)]
        sols = sp.solve(eqs, (t, s_sym), dict=True)
        cross_pts = set()
        collide_pts = set()
        for sol_d in sols:
            tv, sv = sol_d[t], sol_d[s_sym]
            if tv.is_real and sv.is_real and tv >= 0 and sv >= 0:
                pt = tuple(int(sp.simplify(r1[i].subs(t, tv))) for i in range(3))
                cross_pts.add(pt)
                if sp.simplify(tv - sv) == 0:
                    collide_pts.add(pt)
        res = []
        for kind_opt, pt_opt in order:
            if kind_opt == "collide":
                res.append(pt_opt in collide_pts)
            elif kind_opt == "cross":
                res.append((pt_opt in cross_pts) and (pt_opt not in collide_pts))
            else:
                res.append(len(cross_pts) == 0)
        return res

    return Q(
        stem=rf"Two particles move in space for $t \ge 0$ along $\mathbf r_1(t) = {vec(r1)}$ and $\mathbf r_2(t) = {vec(r2)}$. Which statement is true?",
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=sol,
        idea=r"Paths intersect when $\mathbf r_1(t) = \mathbf r_2(s)$ has a solution for some $t, s$ in the domain; particles collide only when $t = s$.",
        hints=[
            r"Use two different parameters, $t$ and $s$, to solve $\mathbf r_1(t) = \mathbf r_2(s)$.",
            "Solve two component equations for $(t, s)$ and always verify the third component before deciding whether $t = s$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 12. motion (Level 3, concept)
# ---------------------------------------------------------------------------
@family("curves_motion.constant_speed_facts", ["motion", "dot-product", "vector-derivatives"], 3, "concept", 75, "Consequences of constant speed or spherical motion")
def constant_speed_facts(rng):
    scen = rng.choice([0, 1, 2])

    if scen == 0:
        c = rng.choice([2, 3, 5, 7])
        stem = rf"A particle moves along a twice-differentiable space curve $\mathbf r(t)$ with constant speed $\lVert \mathbf v(t)\rVert = {c}$ for all $t \in \mathbb{{R}}$. Which statement must be true for all $t$?"
        opts = [
            r"$\mathbf v(t)\cdot\mathbf a(t) = 0$",
            r"$\mathbf a(t) = \mathbf 0$",
            r"$\lVert \mathbf a(t)\rVert$ is constant",
            r"$\mathbf r(t)\cdot\mathbf v(t) = 0$",
            r"$\mathbf v(t)\times\mathbf a(t) = \mathbf 0$",
        ]
        reasons = [
            ("concept", "Constant speed still allows the direction of velocity to change, as in uniform circular motion."),
            ("concept", "A constant-speed particle can turn more sharply in some regions than others, varying $\\lVert\\mathbf a(t)\\rVert$."),
            ("misread", "Position and velocity are orthogonal when distance from the origin is constant, not when speed is constant."),
            ("concept", "A zero cross product forces acceleration parallel to velocity; constant speed makes them orthogonal."),
        ]
        sol = [
            rf"Since $\lVert\mathbf v(t)\rVert = {c}$, we have $\mathbf v(t)\cdot\mathbf v(t) = {c ** 2}$ for all $t$.",
            r"Differentiating both sides gives $2\mathbf v(t)\cdot\mathbf v'(t) = 0$, so $\mathbf v(t)\cdot\mathbf a(t) = 0$.",
            rf"Thus {opts[0]} must hold for all $t$.",
        ]
        idea = r"Constant speed means $\mathbf v \cdot \mathbf v$ is constant, whose derivative forces $\mathbf v(t) \cdot \mathbf a(t) = 0$ (acceleration is orthogonal to velocity)."

        def check():
            # Three curves with constant speed c:
            # 1) straight line (a = 0, r.v != 0)
            # 2) circle (a != 0, v x a != 0)
            # 3) turning curve with v(t) = c <cos(t^2), sin(t^2), 0> (|a(t)| = 2c|t| not constant)
            ts = [1.0, 2.0]
            curves = []
            # Line
            curves.append(
                [
                    (sp.Matrix([c * tv + 1, 1, 0]), sp.Matrix([c, 0, 0]), sp.Matrix([0, 0, 0]))
                    for tv in ts
                ]
            )
            # Circle
            curves.append(
                [
                    (
                        sp.Matrix([c * math.cos(tv), c * math.sin(tv), 0]),
                        sp.Matrix([-c * math.sin(tv), c * math.cos(tv), 0]),
                        sp.Matrix([-c * math.cos(tv), -c * math.sin(tv), 0]),
                    )
                    for tv in ts
                ]
            )
            # Non-constant curvature, constant speed
            with mpmath.workdps(25):
                pts3 = []
                for tv in ts:
                    rx = float(mpmath.quad(lambda u: c * mpmath.cos(u**2), [0, tv]))
                    ry = float(mpmath.quad(lambda u: c * mpmath.sin(u**2), [0, tv]))
                    pts3.append(
                        (
                            sp.Matrix([rx, ry, 0]),
                            sp.Matrix([c * math.cos(tv**2), c * math.sin(tv**2), 0]),
                            sp.Matrix([-2 * c * tv * math.sin(tv**2), 2 * c * tv * math.cos(tv**2), 0]),
                        )
                    )
                curves.append(pts3)
            # Verify all 3 curves truly have speed c
            assert all(abs(float(v.norm()) - c) < 1e-7 for crv in curves for _, v, _ in crv)
            p0 = all(abs(float(v.dot(a))) < 1e-7 for crv in curves for _, v, a in crv)
            p1 = all(float(a.norm()) < 1e-7 for crv in curves for _, _, a in crv)
            p2 = all(abs(float(crv[0][2].norm()) - float(crv[1][2].norm())) < 1e-7 for crv in curves)
            p3 = all(abs(float(r.dot(v))) < 1e-7 for crv in curves for r, v, _ in crv)
            p4 = all(float(v.cross(a).norm()) < 1e-7 for crv in curves for _, v, a in crv)
            return [p0, p1, p2, p3, p4]

    elif scen == 1:
        R = rng.choice([2, 3, 4, 5])
        stem = rf"A particle moves on the sphere $x^2 + y^2 + z^2 = {R ** 2}$ along a twice-differentiable curve $\mathbf r(t)$ for all $t \in \mathbb{{R}}$. Which statement must be true for all $t$?"
        opts = [
            r"$\mathbf r(t)\cdot\mathbf v(t) = 0$",
            r"$\mathbf v(t)\cdot\mathbf a(t) = 0$",
            r"$\mathbf r(t)\cdot\mathbf a(t) = 0$",
            r"$\lVert \mathbf v(t)\rVert$ is constant",
            r"$\mathbf r(t)\times\mathbf v(t)$ is constant",
        ]
        reasons = [
            ("concept", "A particle on a sphere can speed up or slow down, so velocity and acceleration need not be orthogonal."),
            ("formula", r"Differentiating $\mathbf r\cdot\mathbf v = 0$ gives $\mathbf r\cdot\mathbf a + \lVert\mathbf v\rVert^2 = 0$, so $\mathbf r\cdot\mathbf a = -\lVert\mathbf v\rVert^2$."),
            ("concept", "Staying at fixed distance from the origin does not restrict how fast the particle moves."),
            ("concept", "A particle can weave across the sphere without staying in a single plane through the origin."),
        ]
        sol = [
            rf"Because the particle stays on the sphere of radius ${R}$, $\mathbf r(t)\cdot\mathbf r(t) = {R ** 2}$ for all $t$.",
            r"Differentiating with respect to $t$ yields $2\mathbf r(t)\cdot\mathbf r'(t) = 0$, hence $\mathbf r(t)\cdot\mathbf v(t) = 0$.",
            rf"Therefore {opts[0]} must hold for all $t$.",
        ]
        idea = r"Motion on a sphere centered at the origin means $\lVert\mathbf r(t)\rVert$ is constant, so velocity is always tangent to the sphere: $\mathbf r(t)\cdot\mathbf v(t) = 0$."

        def check():
            r1 = sp.Matrix([R * sp.cos(t**2), R * sp.sin(t**2), 0])
            r2 = sp.Matrix([R * sp.cos(t) * sp.cos(2 * t), R * sp.sin(t) * sp.cos(2 * t), R * sp.sin(2 * t)])
            ts = [0.7, 1.3]
            curves = []
            for r_e in (r1, r2):
                v_e, a_e = r_e.diff(t), r_e.diff(t, 2)
                curves.append(
                    [
                        (
                            sp.Matrix([float(r_e[i].subs(t, tv)) for i in range(3)]),
                            sp.Matrix([float(v_e[i].subs(t, tv)) for i in range(3)]),
                            sp.Matrix([float(a_e[i].subs(t, tv)) for i in range(3)]),
                        )
                        for tv in ts
                    ]
                )
            p0 = all(abs(float(r.dot(v))) < 1e-7 for crv in curves for r, v, _ in crv)
            p1 = all(abs(float(v.dot(a))) < 1e-7 for crv in curves for _, v, a in crv)
            p2 = all(abs(float(r.dot(a))) < 1e-7 for crv in curves for r, _, a in crv)
            p3 = all(abs(float(crv[0][1].norm()) - float(crv[1][1].norm())) < 1e-7 for crv in curves)
            p4 = all(float((crv[0][0].cross(crv[0][1]) - crv[1][0].cross(crv[1][1])).norm()) < 1e-7 for crv in curves)
            return [p0, p1, p2, p3, p4]

    else:
        R = rng.choice([2, 3, 4, 5])
        stem = rf"A particle moves on the sphere $\lVert \mathbf r(t)\rVert = {R}$ along a twice-differentiable curve with $\mathbf v(t) \ne \mathbf 0$ for all $t \in \mathbb{{R}}$. Which expression equals $\mathbf r(t)\cdot\mathbf a(t)$ for all $t$?"
        opts = [
            r"$-\lVert \mathbf v(t)\rVert^2$",
            r"$0$",
            r"$\lVert \mathbf v(t)\rVert^2$",
            rf"$-{R ** 2}$",
            r"$-\lVert \mathbf v(t)\rVert$",
        ]
        reasons = [
            ("concept", r"Differentiating $\mathbf r\cdot\mathbf v = 0$ creates a nonzero $\mathbf v\cdot\mathbf v$ term."),
            ("sign", r"Solving $\mathbf v\cdot\mathbf v + \mathbf r\cdot\mathbf a = 0$ for $\mathbf r\cdot\mathbf a$ introduces a minus sign."),
            ("formula", r"The dot product $\mathbf r\cdot\mathbf a$ equals $-\lVert\mathbf v\rVert^2$, not $-\lVert\mathbf r\rVert^2$."),
            ("formula", r"Because $\mathbf v\cdot\mathbf v = \lVert\mathbf v\rVert^2$, the speed must be squared."),
        ]
        sol = [
            rf"Since $\mathbf r(t)\cdot\mathbf r(t) = {R ** 2}$, differentiating once gives $\mathbf r(t)\cdot\mathbf v(t) = 0$.",
            r"Differentiating a second time with the product rule gives $\mathbf v(t)\cdot\mathbf v(t) + \mathbf r(t)\cdot\mathbf a(t) = 0$.",
            r"Therefore $\mathbf r(t)\cdot\mathbf a(t) = -\lVert\mathbf v(t)\rVert^2$.",
        ]
        idea = r"Differentiating $\mathbf r\cdot\mathbf v = 0$ once more yields $\mathbf r\cdot\mathbf a = -\lVert\mathbf v\rVert^2$, so the radial component of acceleration always points inward, although a tangential component may also be present."

        def check():
            r_e = sp.Matrix([R * sp.cos(t**2), R * sp.sin(t**2), 0])
            v_e, a_e = r_e.diff(t), r_e.diff(t, 2)
            ts = [0.7, 1.3]
            vals = []
            for tv in ts:
                rv = sp.Matrix([float(r_e[i].subs(t, tv)) for i in range(3)])
                vv = sp.Matrix([float(v_e[i].subs(t, tv)) for i in range(3)])
                av = sp.Matrix([float(a_e[i].subs(t, tv)) for i in range(3)])
                ra = float(rv.dot(av))
                sp2 = float(vv.dot(vv))
                sp1 = math.sqrt(sp2)
                vals.append((ra, [-sp2, 0.0, sp2, -float(R**2), -sp1]))
            return [all(abs(ra - cands[i]) < 1e-7 for ra, cands in vals) for i in range(5)]

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=sol,
        idea=idea,
        hints=[
            "Rewrite the constant-magnitude condition as a dot product equal to a constant.",
            "Differentiate the dot product equation with respect to $t$ using the product rule.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 13. motion (Level 5, counterexample)
# ---------------------------------------------------------------------------
@family("curves_motion.motion_counterexample", ["motion", "vector-derivatives"], 5, "counterexample", 90, "Counterexamples to false motion claims")
def motion_counterexample(rng):
    claim_id = rng.choice([0, 1, 2, 3])
    a = rng.choice([1, 2, 3])
    b = rng.choice([1, 2, 3])
    c = rng.choice([1, 2, 3])
    var_r = rng.choice(["r", "p", "q"])
    R = rf"\mathbf {var_r}"

    if claim_id == 0:
        stem = rf"Consider the false claim: 'If a twice-differentiable curve ${R}(t)$ has constant speed for all $t \in \mathbb{{R}}$, then $\mathbf a(t) = \mathbf 0$ for all $t$.' Which position function ${R}(t)$ is a counterexample?"
        curves = [
            sp.Matrix([a * sp.cos(b * t), a * sp.sin(b * t), 0]),
            sp.Matrix([a * t + b, 2 * a * t, -a * t]),
            sp.Matrix([a * sp.cos(b * t), (a + 1) * sp.sin(b * t), 0]),
            sp.Matrix([a * t**2, b * t, 0]),
            sp.Matrix([a * sp.cos(b * t**2), a * sp.sin(b * t**2), 0]),
        ]
        reasons = [
            ("concept", "This line has constant speed and also zero acceleration, so it satisfies the claim."),
            ("concept", "This ellipse does not have constant speed, so it fails the hypothesis of the claim."),
            ("concept", "This parabola has non-constant speed, so it fails the hypothesis of constant speed."),
            ("misread", "Although this stays on a circle, its speed grows linearly with $|t|$ and is not constant."),
        ]
        sol = [
            "A counterexample must satisfy the hypothesis (constant speed) while violating the conclusion (nonzero acceleration).",
            rf"For ${R}(t) = {vec(curves[0])}$, the speed is constant at ${a * b}$, while $\lVert\mathbf a(t)\rVert = {a * b * b} \ne 0$.",
            rf"Hence ${R}(t) = {vec(curves[0])}$ is the counterexample.",
        ]
        idea = "Uniform circular motion has constant speed yet nonzero centripetal acceleration directed toward the center."
    elif claim_id == 1:
        stem = rf"Consider the false claim: 'If ${R}(t)$ is twice-differentiable with $\mathbf v(t) \ne \mathbf 0$ for all $t > 0$, then $\frac{{d}}{{dt}}\lVert\mathbf v(t)\rVert = \lVert\mathbf a(t)\rVert$ for all $t > 0$.' Which position function ${R}(t)$ is a counterexample?"
        curves = [
            sp.Matrix([a * sp.cos(b * t), a * sp.sin(b * t), c * t]),
            sp.Matrix([a * t**2, b * t**2, 0]),
            sp.Matrix([a * sp.exp(b * t), 0, 0]),
            sp.Matrix([a * t + 1, b * t - 1, c * t]),
            sp.Matrix([a * t**3, b * t**3, c * t**3]),
        ]
        reasons = [
            ("concept", "This particle accelerates forward along a straight ray for $t > 0$, so both sides are equal."),
            ("concept", "This moves in a straight line in the positive direction with positive acceleration, so both sides agree."),
            ("concept", "Constant velocity makes both $\\frac{d}{dt}\\lVert\\mathbf v\\rVert$ and $\\lVert\\mathbf a\\rVert$ equal to $0$."),
            ("concept", "For $t > 0$, velocity and acceleration point in the same fixed direction, so $\\frac{d}{dt}\\lVert\\mathbf v\\rVert = \\lVert\\mathbf a\\rVert$."),
        ]
        sol = [
            r"We need a curve with $\mathbf v(t) \ne \mathbf 0$ where $\frac{d}{dt}\lVert\mathbf v(t)\rVert \ne \lVert\mathbf a(t)\rVert$.",
            rf"For the helix ${R}(t) = {vec(curves[0])}$, the speed is constant so $\frac{{d}}{{dt}}\lVert\mathbf v\rVert = 0$, whereas $\lVert\mathbf a(t)\rVert = {a * b * b} > 0$.",
            rf"Thus ${R}(t) = {vec(curves[0])}$ is the counterexample.",
        ]
        idea = r"The equality $\frac{d}{dt}\lVert\mathbf v\rVert = \lVert\mathbf a\rVert$ holds only when acceleration is zero or points in the same direction as velocity; any curved path breaks it."
    elif claim_id == 2:
        stem = rf"Consider the false claim: 'If a twice-differentiable curve ${R}(t)$ has constant acceleration magnitude $\lVert\mathbf a(t)\rVert$ for all $t \in \mathbb{{R}}$, then its speed $\lVert\mathbf v(t)\rVert$ is also constant.' Which position function ${R}(t)$ is a counterexample?"
        curves = [
            sp.Matrix([a * t, b * t**2, 0]),
            sp.Matrix([a * sp.cos(b * t), a * sp.sin(b * t), 0]),
            sp.Matrix([a * sp.cos(b * t), a * sp.sin(b * t), c * t]),
            sp.Matrix([a * t, b * t, c * t]),
            sp.Matrix([a * t**3, b * t, 0]),
        ]
        reasons = [
            ("concept", "Uniform circular motion has constant $\\lVert\\mathbf a\\rVert$ and constant speed, so it agrees with the claim."),
            ("concept", "This helix has constant $\\lVert\\mathbf a\\rVert$ and constant speed, so it is not a counterexample."),
            ("concept", "This line has $\\lVert\\mathbf a\\rVert = 0$ and constant speed, so it satisfies the claim."),
            ("misread", "Here $\\lVert\\mathbf a(t)\\rVert$ grows linearly with $|t|$, so the curve fails the hypothesis."),
        ]
        sol = [
            r"We need constant $\lVert\mathbf a(t)\rVert$ paired with non-constant speed $\lVert\mathbf v(t)\rVert$.",
            rf"For ${R}(t) = {vec(curves[0])}$, $\mathbf a(t) = \langle 0, {2 * b}, 0\rangle$ has constant length ${2 * b}$, while $\lVert\mathbf v(t)\rVert = \sqrt{{{a ** 2} + {4 * b ** 2}t^2}}$ varies with $t$.",
            rf"Therefore ${R}(t) = {vec(curves[0])}$ is the counterexample.",
        ]
        idea = "Constant acceleration (such as parabolic projectile motion) has constant acceleration magnitude while speed changes continuously."
    else:
        stem = rf"Consider the false claim: 'If a twice-differentiable curve ${R}(t)$ satisfies ${R}(t)\cdot\mathbf v(t) = 0$ for all $t \in \mathbb{{R}}$, then its speed $\lVert\mathbf v(t)\rVert$ is constant.' Which position function ${R}(t)$ is a counterexample?"
        curves = [
            sp.Matrix([a * sp.cos(b * t**2), a * sp.sin(b * t**2), 0]),
            sp.Matrix([a * sp.cos(b * t), a * sp.sin(b * t), 0]),
            sp.Matrix([a * sp.cos(b * t), (a + 1) * sp.sin(b * t), 0]),
            sp.Matrix([a * sp.cos(b * t), a * sp.sin(b * t), c * t]),
            sp.Matrix([a * t, b * t, 0]),
        ]
        reasons = [
            ("concept", rf"This circle has both ${R}\cdot\mathbf v = 0$ and constant speed, so it satisfies the claim."),
            ("concept", rf"On this ellipse, $\lVert {R}(t)\rVert$ is not constant, so ${R}\cdot\mathbf v$ is not identically zero."),
            ("concept", rf"On this helix ${R}(t)\cdot\mathbf v(t) = {tex(c ** 2 * t)}$, which is not identically zero, so the hypothesis fails."),
            ("concept", "Along this line through the origin, position and velocity are parallel, not orthogonal."),
        ]
        sol = [
            rf"A counterexample must keep $\lVert {R}(t)\rVert$ constant (so ${R}\cdot\mathbf v = 0$) while varying the speed.",
            rf"For ${R}(t) = {vec(curves[0])}$, $\lVert {R}(t)\rVert = {a}$ is constant, so ${R}\cdot\mathbf v = 0$, yet $\lVert\mathbf v(t)\rVert = {2 * a * b}|t|$ is not constant.",
            rf"Hence ${R}(t) = {vec(curves[0])}$ is the counterexample.",
        ]
        idea = r"The condition $\mathbf r\cdot\mathbf v = 0$ forces motion on a sphere or circle of fixed radius, but the particle can still speed up or slow down."

    stem = rf"Let ${R}(t)$ be a position function with velocity $\mathbf v = {R}'$ and acceleration $\mathbf a = \mathbf v'$. " + stem
    opts = [rf"${R}(t) = {vec(crv)}$" for crv in curves]

    def check():
        ts = [0.5, 1.3, 2.1]
        out = []
        for r_e in curves:
            v_e = r_e.diff(t)
            a_e = v_e.diff(t)
            speeds, amags, dspeeds, rdotvs = [], [], [], []
            for tv in ts:
                rv = [float(sp.N(r_e[i].subs(t, tv), 20)) for i in range(3)]
                vv = [float(sp.N(v_e[i].subs(t, tv), 20)) for i in range(3)]
                av = [float(sp.N(a_e[i].subs(t, tv), 20)) for i in range(3)]
                sp_v = math.sqrt(sum(x * x for x in vv))
                am_v = math.sqrt(sum(x * x for x in av))
                va = sum(x * y for x, y in zip(vv, av))
                rv_d = sum(x * y for x, y in zip(rv, vv))
                speeds.append(sp_v)
                amags.append(am_v)
                dspeeds.append(va / sp_v if sp_v > 1e-12 else 0.0)
                rdotvs.append(rv_d)
            if claim_id == 0:
                hyp = (max(speeds) - min(speeds)) < 1e-7
                conc = max(amags) < 1e-7
            elif claim_id == 1:
                hyp = min(speeds) > 1e-7
                conc = max(abs(ds - am) for ds, am in zip(dspeeds, amags)) < 1e-7
            elif claim_id == 2:
                hyp = (max(amags) - min(amags)) < 1e-7
                conc = (max(speeds) - min(speeds)) < 1e-7
            else:
                hyp = max(abs(x) for x in rdotvs) < 1e-7
                conc = (max(speeds) - min(speeds)) < 1e-7
            out.append(hyp and not conc)
        return out

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=sol,
        idea=idea,
        hints=[
            "A valid counterexample must satisfy the 'if' hypothesis AND make the 'then' conclusion false.",
            "Test each candidate's velocity and acceleration to rule out curves that fail the hypothesis or satisfy the conclusion.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 14. projectiles (Level 2, compute)
# ---------------------------------------------------------------------------
@family("curves_motion.ivp_position", ["projectiles", "vector-derivatives", "motion"], 2, "compute", 105, "Position from acceleration and initial values")
def ivp_position(rng):
    while True:
        t0 = rng.choice([0, 1])
        t1 = rng.choice([2, 3])
        c = [rng.randint(-2, 2), rng.randint(-2, 2), rng.randint(-2, 2)]
        b = [rng.randint(-3, 3), rng.randint(-3, 3), rng.randint(-3, 3)]
        if all(x == 0 for x in c) or all(x == 0 for x in b):
            continue
        v0 = [rng.randint(-4, 4) for _ in range(3)]
        r0 = [rng.randint(-4, 4) for _ in range(3)]
        if v0 == r0 or all(x == 0 for x in v0) or all(x == 0 for x in r0):
            continue

        a_exprs = [6 * c[i] * t + 2 * b[i] for i in range(3)]
        A1 = [3 * c[i] * t**2 + 2 * b[i] * t for i in range(3)]
        A2 = [c[i] * t**3 + b[i] * t**2 for i in range(3)]

        # True v(t) and r(t)
        v_exprs = [A1[i] + (v0[i] - A1[i].subs(t, t0)) for i in range(3)]
        r_exprs = [A2[i] + (v0[i] - A1[i].subs(t, t0)) * (t - t0) + (r0[i] - A2[i].subs(t, t0)) for i in range(3)]

        ans = sp.Tuple(*(sp.Integer(r_exprs[i].subs(t, t1)) for i in range(3)))

        # Distractor 1: swapped r0 and v0 when fixing constants
        d1 = sp.Tuple(*(sp.Integer(A2[i].subs(t, t1) - A2[i].subs(t, t0) + (r0[i] - A1[i].subs(t, t0)) * (t1 - t0) + v0[i]) for i in range(3)))
        # Distractor 2: omitted v0 (set v(t0) = 0)
        d2 = sp.Tuple(*(sp.Integer(A2[i].subs(t, t1) - A2[i].subs(t, t0) - A1[i].subs(t, t0) * (t1 - t0) + r0[i]) for i in range(3)))
        # Distractor 3: if t0 == 1, plugged v0, r0 directly as t=0 constants; if t0 == 0, forgot to multiply v0 by t
        if t0 == 1:
            d3 = sp.Tuple(*(sp.Integer(A2[i].subs(t, t1) + v0[i] * t1 + r0[i]) for i in range(3)))
            d3_cat = "concept"
            d3_msg = "This plugs the initial values at $t = 1$ directly in as the integration constants at $t = 0$."
        else:
            d3 = sp.Tuple(*(sp.Integer(A2[i].subs(t, t1) + v0[i] + r0[i]) for i in range(3)))
            d3_cat = "formula"
            d3_msg = r"This adds $\mathbf v(0)$ as a constant instead of integrating it to $\mathbf v(0)t$."
        # Distractor 4: forgot initial position r0
        d4 = sp.Tuple(*(sp.Integer(r_exprs[i].subs(t, t1) - r0[i]) for i in range(3)))
        wrong = [d1, d2, d3, d4]
        if _distinct_numeric([ans, *wrong]):
            break

    def check():
        with mpmath.workdps(30):
            afs = [sp.lambdify(t, comp, "mpmath") for comp in a_exprs]
            t0m, t1m = mpmath.mpf(t0), mpmath.mpf(t1)
            out = []
            for i in range(3):
                integ = mpmath.quad(lambda u, f=afs[i]: (t1m - u) * f(u), [t0m, t1m])
                out.append(float(mpmath.mpf(r0[i]) + (t1m - t0m) * mpmath.mpf(v0[i]) + integ))
            return sp.Tuple(*out)

    return Q(
        stem=rf"A particle has acceleration $\mathbf a(t) = {vec(a_exprs)}$ with $\mathbf v({t0}) = {vec(v0)}$ and $\mathbf r({t0}) = {vec(r0)}$. Find its position $\mathbf r({t1})$ as an ordered triple $(x, y, z)$.",
        answer=ans,
        distractors=[
            (wrong[0], "misread", rf"This swaps $\mathbf r({t0})$ and $\mathbf v({t0})$ when solving for the integration constants."),
            (wrong[1], "formula", rf"This takes $\mathbf v({t0}) = \mathbf 0$ instead of using the given initial velocity."),
            (wrong[2], d3_cat, d3_msg),
            (wrong[3], "formula", rf"This omits the initial position $\mathbf r({t0})$ in the final step."),
        ],
        solution=[
            rf"Integrate $\mathbf a(t)$ and apply $\mathbf v({t0}) = {vec(v0)}$ to get $\mathbf v(t) = {vec([sp.expand(e) for e in v_exprs])}$.",
            rf"Integrate $\mathbf v(t)$ and apply $\mathbf r({t0}) = {vec(r0)}$ to get $\mathbf r(t) = {vec([sp.expand(e) for e in r_exprs])}$.",
            rf"Evaluating at $t = {t1}$ gives $\mathbf r({t1}) = {tex(ans)}$.",
        ],
        idea="Solve a vector initial value problem in two stages: integrate acceleration and match the initial velocity, then integrate velocity and match the initial position.",
        hints=[
            rf"First integrate $\mathbf a(t)$ componentwise and solve for the constant vector using $\mathbf v({t0})$.",
            rf"Then integrate $\mathbf v(t)$ componentwise and solve for the second constant vector using $\mathbf r({t0})$ before plugging in $t = {t1}$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 15. projectiles (Level 3, reverse)
# ---------------------------------------------------------------------------
@family("curves_motion.projectile_target_speed", ["projectiles", "motion"], 3, "reverse", 105, "Launch speed to hit an elevated target")
def projectile_target_speed(rng):
    triples = [(3, 4, 5), (4, 3, 5), (5, 12, 13), (12, 5, 13)]
    while True:
        p, q, r = rng.choice(triples)
        m = rng.choice([6, 8, 10, 12, 14, 15, 16])
        valid_T = [T for T in (1, 2, 3, 4) if q * m * T - 16 * T**2 > 0]
        if not valid_T:
            continue
        T = rng.choice(valid_T)
        v0 = r * m
        D = p * m * T
        H = q * m * T - 16 * T**2

        ans = sp.Integer(v0)
        d1 = sp.simplify(sp.sqrt(2) * v0)
        d2 = sp.simplify(sp.sqrt(sp.Rational(16 * D * r * r, p * q)))
        d3 = sp.Integer(p * m)
        d4 = sp.simplify(sp.Rational(4 * D * r, p) / sp.sqrt(H))
        wrong = [d1, d2, d3, d4]
        if _distinct_numeric([ans, *wrong]):
            break

    def check():
        # Independent numerical bisection on trajectory height y(D; s) = H
        lo, hi = 0.1, 2000.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            t_hit = D / (mid * (p / r))
            y_hit = (mid * (q / r)) * t_hit - 16.0 * t_hit * t_hit
            if y_hit < H:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    return Q(
        stem=rf"A projectile is launched from the origin $(0, 0)$ in a vertical $xy$-plane ($y$-axis pointing up, distances in feet) at an angle $\theta$ above the horizontal with $\cos\theta = \frac{{{p}}}{{{r}}}$ and $\sin\theta = \frac{{{q}}}{{{r}}}$. Take $g = 32\text{{ ft/s}}^2$ and neglect air resistance. Find the initial speed $v_0$ (in ft/s) needed for the projectile to pass through the target point $({D}, {H})$.",
        answer=ans,
        distractors=[
            (wrong[0], "formula", r"This uses $-gt^2 = -32t^2$ instead of $-\frac{1}{2}gt^2 = -16t^2$ for the vertical position."),
            (wrong[1], "formula", rf"This applies the level-ground range formula $D = \frac{{v_0^2 \sin 2\theta}}{{g}}$, ignoring the target height $H = {H}$."),
            (wrong[2], "concept", r"This gives only the horizontal velocity component $v_0\cos\theta$, not the launch speed $v_0$."),
            (wrong[3], "concept", r"This takes the target as the highest point, so that $H = 16t^2$ gives $t = \frac{\sqrt H}{4}$, but the target is not the peak of this trajectory."),
        ],
        solution=[
            rf"The position equations are $x(t) = \frac{{{p}}}{{{r}}} v_0 t$ and $y(t) = \frac{{{q}}}{{{r}}} v_0 t - 16t^2$.",
            rf"Setting $x(t) = {D}$ gives $v_0 t = {r * m * T}$. Substituting into $y(t) = {H}$ gives ${q * m * T} - 16t^2 = {H}$, so $16t^2 = {16 * T ** 2}$ and $t = {T}\text{{ s}}$.",
            rf"Therefore $v_0 = \frac{{{r * m * T}}}{{{T}}} = {v0}\text{{ ft/s}}$.",
        ],
        idea="When a target is not at launch height, eliminate $v_0 t$ directly from the parametric equations $x(t)$ and $y(t)$ instead of using the level-ground range formula.",
        hints=[
            r"Write $x(t) = (v_0\cos\theta)t$ and $y(t) = (v_0\sin\theta)t - 16t^2$.",
            r"Solve $x(t) = D$ for the product $v_0 t$, substitute it into $y(t) = H$ to find $t$, and then solve for $v_0$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 16. projectiles (Level 5, missing-info)
# ---------------------------------------------------------------------------
@family("curves_motion.projectile_missing_info", ["projectiles", "motion"], 5, "missing-info", 90, "What partial projectile data determines")
def projectile_missing_info(rng):
    g = 32.0
    variant = rng.choice(["flight_time", "max_height", "init_speed", "init_vy", "horizontal"])

    if variant == "flight_time":
        T_val = rng.choice([2, 4, 6, 8])
        stem = rf"A projectile is launched from $(0, 0)$ over level ground with unknown initial speed $v_0 > 0$ and unknown launch angle $\theta \in (0, \pi/2)$ under gravity $g = 32\text{{ ft/s}}^2$ (neglecting air resistance). You are told only that it returns to ground level $y = 0$ at $t = {T_val}\text{{ s}}$. Which quantity is uniquely determined by this information?"
        opts = [
            "The maximum height reached by the projectile.",
            "The horizontal range where it lands.",
            "The initial speed of the projectile.",
            "The launch angle above the horizontal.",
            "The speed of the projectile when it hits the ground.",
        ]
        reasons = [
            ("concept", "The horizontal range equals $v_{0x} T$, and the horizontal velocity $v_{0x}$ is not constrained."),
            ("concept", "The initial speed depends on both $v_{0x}$ and $v_{0y}$, while flight time fixes only $v_{0y}$."),
            ("concept", "Any acute angle can produce the same flight time by choosing $v_0 = \\frac{gT}{2\\sin\\theta}$."),
            ("formula", "Impact speed on level ground equals initial speed $v_0$, which still depends on the unknown $v_{0x}$."),
        ]
        sol = [
            rf"On level ground, $y(t) = v_{{0y}} t - 16t^2 = 0$ at $t = {T_val}$ uniquely determines $v_{{0y}} = {16 * T_val}\text{{ ft/s}}$.",
            rf"The maximum height depends only on $v_{{0y}}$: $H = \frac{{v_{{0y}}^2}}{{2g}} = {4 * T_val ** 2}\text{{ ft}}$, whereas $v_{{0x}}$ remains arbitrary.",
            opts[0],
        ]

        def check():
            v0y = g * T_val / 2.0
            launches = [(v0x, v0y) for v0x in (10.0, 22.0, 35.0, 50.0, 75.0)]
            cols = [
                [vy**2 / (2.0 * g) for _, vy in launches],
                [vx * T_val for vx, _ in launches],
                [math.hypot(vx, vy) for vx, vy in launches],
                [math.atan2(vy, vx) for vx, vy in launches],
                [math.hypot(vx, vy - g * T_val) for vx, vy in launches],
            ]
            return [max(col) - min(col) < 1e-9 for col in cols]

    elif variant == "max_height":
        H_val = rng.choice([16, 36, 64, 100])
        stem = rf"A projectile is launched from $(0, 0)$ over level ground with unknown initial speed $v_0 > 0$ and unknown launch angle $\theta \in (0, \pi/2)$ under gravity $g = 32\text{{ ft/s}}^2$ (neglecting air resistance). You are told only that its maximum height is ${H_val}\text{{ ft}}$. Which quantity is uniquely determined by this information?"
        opts = [
            "The total time of flight until it returns to ground level.",
            "The horizontal range where it lands.",
            "The initial speed of the projectile.",
            "The launch angle above the horizontal.",
            "The speed of the projectile at its highest point.",
        ]
        reasons = [
            ("concept", "The horizontal range depends on $v_{0x}$, which does not affect the maximum height."),
            ("concept", "Maximum height fixes only the vertical component $v_{0y}$, leaving $v_0$ undetermined."),
            ("concept", "Different launch angles can reach the same peak height by adjusting the initial speed."),
            ("concept", "At the highest point, the speed equals $v_{0x}$, which can be any positive number."),
        ]
        sol = [
            rf"The peak height $H = \frac{{v_{{0y}}^2}}{{2g}} = {H_val}$ uniquely determines $v_{{0y}} = \sqrt{{2gH}}$, while $v_{{0x}}$ is free.",
            r"Therefore the time of flight $T = \frac{2v_{0y}}{g} = 2\sqrt{\frac{2H}{g}}$ is uniquely fixed.",
            opts[0],
        ]

        def check():
            v0y = math.sqrt(2.0 * g * H_val)
            launches = [(v0x, v0y) for v0x in (10.0, 22.0, 35.0, 50.0, 75.0)]
            cols = [
                [2.0 * vy / g for _, vy in launches],
                [vx * (2.0 * vy / g) for vx, vy in launches],
                [math.hypot(vx, vy) for vx, vy in launches],
                [math.atan2(vy, vx) for vx, vy in launches],
                [vx for vx, _ in launches],
            ]
            return [max(col) - min(col) < 1e-9 for col in cols]

    elif variant == "init_speed":
        v0_val = rng.choice([40, 60, 80, 100])
        stem = rf"A projectile is launched from $(0, 0)$ over level ground with known initial speed $v_0 = {v0_val}\text{{ ft/s}}$ and unknown launch angle $\theta \in (0, \pi/2)$ under gravity $g = 32\text{{ ft/s}}^2$ (neglecting air resistance). Which quantity is uniquely determined by this information?"
        opts = [
            "The speed of the projectile when it returns to ground level.",
            "The total time of flight until it returns to ground level.",
            "The maximum height reached by the projectile.",
            "The horizontal range where it lands.",
            "The speed of the projectile at its highest point.",
        ]
        reasons = [
            ("concept", r"Flight time $T = \frac{2v_0\sin\theta}{g}$ varies with the unknown angle $\theta$."),
            ("concept", r"Maximum height $H = \frac{v_0^2\sin^2\theta}{2g}$ varies with the unknown angle $\theta$."),
            ("concept", r"Range $R = \frac{v_0^2\sin 2\theta}{g}$ depends on the launch angle $\theta$."),
            ("concept", r"At the peak the speed is $v_0\cos\theta$, which changes with $\theta$."),
        ]
        sol = [
            r"When the projectile returns to $y = 0$ at $T = \frac{2v_0\sin\theta}{g}$, its velocity is $\langle v_0\cos\theta, -v_0\sin\theta\rangle$.",
            rf"Its impact speed is $\sqrt{{v_0^2\cos^2\theta + v_0^2\sin^2\theta}} = v_0 = {v0_val}\text{{ ft/s}}$, independent of $\theta$.",
            opts[0],
        ]

        def check():
            thetas = [0.25, 0.5, 0.75, 1.0, 1.25]
            launches = [(v0_val * math.cos(th), v0_val * math.sin(th)) for th in thetas]
            cols = [
                [math.hypot(vx, vy - g * (2.0 * vy / g)) for vx, vy in launches],
                [2.0 * vy / g for _, vy in launches],
                [vy**2 / (2.0 * g) for _, vy in launches],
                [vx * (2.0 * vy / g) for vx, vy in launches],
                [vx for vx, _ in launches],
            ]
            return [max(col) - min(col) < 1e-9 for col in cols]

    elif variant == "init_vy":
        vy_val = rng.choice([32, 48, 64, 96])
        stem = rf"A projectile is launched from $(0, 0)$ over level ground with unknown initial speed $v_0 > 0$ and unknown launch angle $\theta \in (0, \pi/2)$ under gravity $g = 32\text{{ ft/s}}^2$ (neglecting air resistance). You are told only that the initial vertical velocity component is $v_{{0y}} = {vy_val}\text{{ ft/s}}$. Which quantity is uniquely determined by this information?"
        opts = [
            "The maximum height reached by the projectile.",
            "The horizontal range where it lands.",
            "The initial speed of the projectile.",
            "The launch angle above the horizontal.",
            "The speed of the projectile at its highest point.",
        ]
        reasons = [
            ("concept", "The horizontal range requires knowing $v_{0x}$ in addition to $v_{0y}$."),
            ("concept", "The initial speed $\\sqrt{v_{0x}^2 + v_{0y}^2}$ cannot be found without $v_{0x}$."),
            ("concept", "The launch angle satisfies $\\tan\\theta = v_{0y}/v_{0x}$, which depends on $v_{0x}$."),
            ("concept", "At the highest point, vertical velocity is $0$, so the speed equals the unknown $v_{0x}$."),
        ]
        sol = [
            rf"Vertical motion is independent of $v_{{0x}}$: $y(t) = {vy_val}t - 16t^2$.",
            rf"Thus the maximum height $H = \frac{{v_{{0y}}^2}}{{2g}} = {vy_val ** 2 // 64}\text{{ ft}}$ is uniquely fixed, while horizontal quantities remain unknown.",
            opts[0],
        ]

        def check():
            launches = [(v0x, float(vy_val)) for v0x in (10.0, 22.0, 35.0, 50.0, 75.0)]
            cols = [
                [vy**2 / (2.0 * g) for _, vy in launches],
                [vx * (2.0 * vy / g) for vx, vy in launches],
                [math.hypot(vx, vy) for vx, vy in launches],
                [math.atan2(vy, vx) for vx, vy in launches],
                [vx for vx, _ in launches],
            ]
            return [max(col) - min(col) < 1e-9 for col in cols]

    else:
        h0_val = rng.choice([16, 64, 100, 144])
        stem = rf"A projectile is launched horizontally ($\theta = 0$) from height $h_0 = {h0_val}\text{{ ft}}$ above level ground with unknown initial speed $v_0 > 0$ under gravity $g = 32\text{{ ft/s}}^2$ (neglecting air resistance). Which quantity is uniquely determined by this information?"
        opts = [
            "The time until the projectile hits the ground.",
            "The horizontal distance traveled before hitting the ground.",
            "The speed of the projectile when it hits the ground.",
            "The angle at which the projectile hits the ground.",
            "The horizontal component of velocity at impact.",
        ]
        reasons = [
            ("concept", "Horizontal distance equals $v_0 T$, which varies linearly with the unknown $v_0$."),
            ("formula", "Impact speed is $\\sqrt{v_0^2 + 2gh_0}$, which depends on $v_0$."),
            ("concept", "The impact angle depends on the ratio of vertical to horizontal velocity at impact."),
            ("misread", "Horizontal velocity stays equal to the unknown initial speed $v_0$."),
        ]
        sol = [
            rf"With $\theta = 0$, the vertical position is $y(t) = {h0_val} - 16t^2$, independent of $v_0$.",
            rf"Setting $y(T) = 0$ uniquely fixes $T = {tex(sp.sqrt(sp.Rational(h0_val, 16)))}\text{{ s}}$, while every horizontal quantity still depends on $v_0$.",
            opts[0],
        ]

        def check():
            # March each launch to the ground in small constant-acceleration steps and read every quantity at impact
            impacts = []
            for v0 in (10.0, 22.0, 35.0, 50.0, 75.0):
                dt = 1.0 / 1024
                time, x, y, vx, vy = 0.0, 0.0, float(h0_val), v0, 0.0
                while y > 0:
                    x, y = x + vx * dt, y + vy * dt - 0.5 * g * dt * dt
                    vy -= g * dt
                    time += dt
                impacts.append((time, x, vx, vy))
            cols = [
                [T for T, _, _, _ in impacts],
                [x for _, x, _, _ in impacts],
                [math.hypot(vx, vy) for _, _, vx, vy in impacts],
                [math.atan2(-vy, vx) for _, _, vx, vy in impacts],
                [vx for _, _, vx, _ in impacts],
            ]
            return [max(col) - min(col) < 1e-9 for col in cols]

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=sol,
        idea="In ideal projectile motion, horizontal and vertical motions decouple: vertical data alone fixes vertical quantities, while speed-only data fixes impact speed by symmetry.",
        hints=[
            "Separate the motion into $x(t)$ and $y(t)$ and check which components are constrained by the given data.",
            "Ask which quantity stays unchanged if you vary the unconstrained initial parameter.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 17. vector-derivatives (Level 5, unfamiliar)
# ---------------------------------------------------------------------------
@family("curves_motion.central_force_plane", ["vector-derivatives", "motion", "cross-product", "planes"], 5, "unfamiliar", 120, "Plane of motion under a central force")
def central_force_plane(rng):
    while True:
        r0 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        v0 = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        n = r0.cross(v0)
        if n.is_zero_matrix or n[1] == 0 or (n[0] == 0 and n[2] == 0):
            continue
        rv = int(r0.dot(v0))
        if rv == 0:
            continue
        n_mid = sp.Matrix([n[0], -n[1], n[2]])
        d_mid = int(n_mid.dot(r0))
        planes = [
            _norm_plane(n[0], n[1], n[2], 0),
            _norm_plane(r0[0], r0[1], r0[2], int(r0.dot(r0))),
            _norm_plane(v0[0], v0[1], v0[2], rv),
            _norm_plane(n_mid[0], n_mid[1], n_mid[2], d_mid),
            _norm_plane(n[0], n[1], n[2], rv),
        ]
        if len(set(planes)) != 5:
            continue
        opts = [_plane_tex(*pl) for pl in planes]
        if _distinct_strings(opts):
            break

    def check():
        # Test two concrete central-force trajectories matching r(0)=r0, v(0)=v0:
        # 1) a = -r -> r(t) = r0 cos(t) + v0 sin(t)
        # 2) a = +r -> r(t) = r0 cosh(t) + v0 sinh(t)
        r0f = [float(r0[i]) for i in range(3)]
        v0f = [float(v0[i]) for i in range(3)]
        ts = [0.0, 0.7, 1.4, 2.1]
        pts = []
        for tv in ts:
            pts.append([r0f[i] * math.cos(tv) + v0f[i] * math.sin(tv) for i in range(3)])
            pts.append([r0f[i] * math.cosh(tv) + v0f[i] * math.sinh(tv) for i in range(3)])
        return [
            all(abs(a * p[0] + b * p[1] + c * p[2] - d) < 1e-9 for p in pts)
            for (a, b, c, d) in planes
        ]

    return Q(
        stem=rf"A particle moves in space under a central force, so its acceleration satisfies $\mathbf a(t) = f(t)\mathbf r(t)$ for all $t \in \mathbb{{R}}$ and some continuous scalar function $f(t)$. If $\mathbf r(0) = {vec(r0)}$ and $\mathbf v(0) = {vec(v0)}$, then for all $t \in \mathbb{{R}}$ the particle's trajectory must lie in which plane?",
        answer=opts[0],
        distractors=[
            (opts[1], "concept", r"This uses $\mathbf r(0)$ as the normal vector, but $\mathbf r(0)$ is parallel to the plane of motion, not perpendicular to it."),
            (opts[2], "concept", r"This uses $\mathbf v(0)$ as the normal vector, but $\mathbf v(0)$ is tangent to the trajectory and so parallel to the plane of motion."),
            (opts[3], "sign", r"The middle component of $\mathbf r(0) \times \mathbf v(0)$ was computed with the wrong sign."),
            (opts[4], "algebra", rf"This puts $\mathbf r(0)\cdot\mathbf v(0) = {rv}$ on the right-hand side of $\mathbf n\cdot\langle x, y, z\rangle$ (then rescales the equation); for the normal $\mathbf n = \mathbf r(0)\times\mathbf v(0)$ it must be $\mathbf n \cdot \mathbf r(0) = 0$."),
        ],
        solution=[
            r"Differentiate $\mathbf L(t) = \mathbf r(t) \times \mathbf v(t)$: $\mathbf L'(t) = \mathbf v\times\mathbf v + \mathbf r\times\mathbf a = \mathbf 0 + \mathbf r\times(f(t)\mathbf r) = \mathbf 0$.",
            rf"Hence $\mathbf r(t)\times\mathbf v(t) = \mathbf r(0)\times\mathbf v(0) = {vec(n)}$ is constant for all $t$.",
            rf"Since $\mathbf r(t)$ is always orthogonal to $\mathbf r(t)\times\mathbf v(t)$, we have ${vec(n)}\cdot\langle x, y, z\rangle = 0$, which simplifies to {opts[0]}.",
        ],
        idea=r"Under any central force $\mathbf a(t) = f(t)\mathbf r(t)$, the angular momentum $\mathbf r(t)\times\mathbf v(t)$ is conserved, confining the motion to the plane through the origin orthogonal to $\mathbf r(0)\times\mathbf v(0)$.",
        hints=[
            r"Differentiate the vector $\mathbf r(t) \times \mathbf v(t)$ using the cross-product rule.",
            r"Use the fact that $\mathbf r(t)$ is always perpendicular to $\mathbf r(t) \times \mathbf v(t)$.",
        ],
        check=check,
    )
