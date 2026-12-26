"""Question families for multivariable functions, limits, and continuity (Briggs 3e, 15.1-15.2)."""
import math
import mpmath as mp
import sympy as sp
from gen.core import Q, family, nz, tex

_X, _Y, _T = sp.symbols("x y t", real=True)


def _mp_float(val):
    return sp.Float(mp.nstr(val, 25), 25)


def _cf(n):
    """Integer coefficient in front of a symbol: 1 -> '', -1 -> '-'."""
    return {1: "", -1: "-"}.get(n, str(n))


def _solve_linear(mat, rhs):
    """Solve square linear system mat * w = rhs with partial pivoting; return None if singular."""
    n = len(rhs)
    a = [list(row) + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-13:
            return None
        a[col], a[piv] = a[piv], a[col]
        div = a[col][col]
        for j in range(col, n + 1):
            a[col][j] /= div
        for r in range(n):
            if r != col and a[r][col] != 0.0:
                fac = a[r][col]
                for j in range(col, n + 1):
                    a[r][j] -= fac * a[col][j]
    return [a[i][n] for i in range(n)]


def _classify_level_curve(f_num, c_val=2.0):
    """Independently classify f(x, y) = c_val by sampling curve points and fitting a conic."""
    pts = []

    def add_pt(px, py):
        if all(math.hypot(px - qx, py - qy) >= 0.22 for qx, qy in pts):
            pts.append((px, py))

    def eval_g(px, py):
        try:
            v = f_num(px, py) - c_val
            return v if math.isfinite(v) else None
        except (ValueError, ZeroDivisionError, OverflowError):
            return None

    coords = [-6.0 + 0.25 * i for i in range(49)]
    for y0 in coords:
        if len(pts) >= 14:
            break
        prev_v = eval_g(coords[0], y0)
        for i in range(1, len(coords)):
            cur_v = eval_g(coords[i], y0)
            if prev_v is not None and cur_v is not None:
                if prev_v == 0.0:
                    add_pt(coords[i - 1], y0)
                elif prev_v * cur_v < 0.0:
                    lo, hi, vlo = coords[i - 1], coords[i], prev_v
                    for _ in range(48):
                        mid = 0.5 * (lo + hi)
                        vm = eval_g(mid, y0)
                        if vm is None:
                            break
                        if vlo * vm <= 0.0:
                            hi = mid
                        else:
                            lo, vlo = mid, vm
                    add_pt(0.5 * (lo + hi), y0)
            prev_v = cur_v
    for x0 in coords:
        if len(pts) >= 18:
            break
        prev_v = eval_g(x0, coords[0])
        for i in range(1, len(coords)):
            cur_v = eval_g(x0, coords[i])
            if prev_v is not None and cur_v is not None:
                if prev_v == 0.0:
                    add_pt(x0, coords[i - 1])
                elif prev_v * cur_v < 0.0:
                    lo, hi, vlo = coords[i - 1], coords[i], prev_v
                    for _ in range(48):
                        mid = 0.5 * (lo + hi)
                        vm = eval_g(x0, mid)
                        if vm is None:
                            break
                        if vlo * vm <= 0.0:
                            hi = mid
                        else:
                            lo, vlo = mid, vm
                    add_pt(x0, 0.5 * (lo + hi))
            prev_v = cur_v

    if len(pts) < 6:
        raise ValueError(f"too few sampled points: {len(pts)}")

    # Test collinearity using the farthest pair of sampled points.
    p0, p1, best_d = pts[0], pts[1], -1.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            if d > best_d:
                best_d, p0, p1 = d, pts[i], pts[j]
    max_line_err = max(
        abs((p1[0] - p0[0]) * (p[1] - p0[1]) - (p1[1] - p0[1]) * (p[0] - p0[0])) / best_d
        for p in pts
    )
    if max_line_err < 1e-7:
        return "line"

    # Fit A*x^2 + B*x*y + C*y^2 + D*x + E*y + F = 0 by fixing A=1, C=1, or B=1.
    rows = [[px * px, px * py, py * py, px, py, 1.0] for px, py in pts]
    best_fit, best_err = None, float("inf")
    for fix_idx in (0, 2, 1):
        free = [j for j in range(6) if j != fix_idx]
        ata = [[0.0] * 5 for _ in range(5)]
        atb = [0.0] * 5
        for row in rows:
            target = -row[fix_idx]
            for r_i, j in enumerate(free):
                atb[r_i] += row[j] * target
                for c_i, k in enumerate(free):
                    ata[r_i][c_i] += row[j] * row[k]
        sol = _solve_linear(ata, atb)
        if sol is None:
            continue
        coeffs = [0.0] * 6
        coeffs[fix_idx] = 1.0
        for r_i, j in enumerate(free):
            coeffs[j] = sol[r_i]
        err = math.sqrt(sum((sum(coeffs[j] * row[j] for j in range(6))) ** 2 for row in rows) / len(rows))
        if err < best_err:
            best_err, best_fit = err, coeffs

    if best_fit is None or best_err > 1e-5:
        raise ValueError(f"conic fit failed with err={best_err}")
    A, B, C = best_fit[0], best_fit[1], best_fit[2]
    scale = max(abs(A), abs(B), abs(C))
    A, B, C = A / scale, B / scale, C / scale
    disc = B * B - 4.0 * A * C
    if abs(disc) < 1e-5:
        return "parabola"
    if disc > 0.0:
        return "hyperbola"
    if abs(A - C) < 1e-5 and abs(B) < 1e-5:
        return "circle"
    return "ellipse"


def _polar_limit_mp(f_mp, r_val=mp.mpf("1e-11"), thetas=(0.2, 1.1, 2.3, 3.7, 5.1)):
    """Evaluate a Cartesian function around a tiny circle in high precision and verify angular agreement."""
    with mp.workdps(40):
        r = mp.mpf(r_val)
        vals = [f_mp(r * mp.cos(mp.mpf(th)), r * mp.sin(mp.mpf(th))) for th in thetas]
        if max(vals) - min(vals) > mp.mpf("1e-7"):
            raise ValueError("limit appears path-dependent")
        return _mp_float(sum(vals) / len(vals))


@family("pd_functions.domain_log_root", ["domains-levels"], 1, "region", 75, "Domain with logarithm and radical")
def domain_log_root(rng):
    variant = rng.choice([0, 1])
    R = rng.choice([2, 3, 4, 5])
    k = rng.choice(list(range(-R + 1, R)))
    R2 = R * R
    rad_tex = tex(_Y - k)
    circ_tex = tex(R2 - _X**2 - _Y**2)

    if variant == 0:
        f_tex = rf"\ln({circ_tex}) + \sqrt{{{rad_tex}}}"
        opts = [
            rf"$\{{(x,y) : x^2 + y^2 < {R2} \text{{ and }} y \ge {k}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 \le {R2} \text{{ and }} y \ge {k}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 < {R2} \text{{ and }} y > {k}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 > {R2} \text{{ and }} y \ge {k}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 \le {R2} \text{{ and }} y \le {k}\}}$",
        ]
        preds = [
            lambda px, py: px * px + py * py < R2 and py >= k,
            lambda px, py: px * px + py * py <= R2 and py >= k,
            lambda px, py: px * px + py * py < R2 and py > k,
            lambda px, py: px * px + py * py > R2 and py >= k,
            lambda px, py: px * px + py * py <= R2 and py <= k,
        ]
        distractors = [
            (opts[1], "concept", r"The argument of a natural logarithm must be strictly positive, not zero."),
            (opts[2], "concept", rf"$\sqrt{{0}} = 0$ is defined and nothing is divided by this root, so the line $y = {k}$ is allowed."),
            (opts[3], "sign", rf"The inequality ${circ_tex} > 0$ was reversed to $x^2+y^2 > {R2}$."),
            (opts[4], "sign", r"Both the strict inequality for the logarithm and the sign for the square root were wrong."),
        ]
        sol = [
            rf"For $\ln({circ_tex})$ to be real, we need ${circ_tex} > 0$, so $x^2 + y^2 < {R2}$.",
            rf"For $\sqrt{{{rad_tex}}}$ to be real, we need ${rad_tex} \ge 0$, so $y \ge {k}$.",
            rf"Combining both conditions gives the domain {opts[0]}.",
        ]
        idea = r"Logarithms require strictly positive arguments, while a square root that is not in a denominator allows a zero radicand."

        def in_domain(px, py):
            try:
                v = math.log(R2 - px * px - py * py) + math.sqrt(py - k)
                return math.isfinite(v)
            except (ValueError, ZeroDivisionError):
                return False
    else:
        f_tex = rf"\dfrac{{\sqrt{{{circ_tex}}}}}{{\sqrt{{{rad_tex}}}}}"
        opts = [
            rf"$\{{(x,y) : x^2 + y^2 \le {R2} \text{{ and }} y > {k}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 \le {R2} \text{{ and }} y \ge {k}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 < {R2} \text{{ and }} y > {k}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 \ge {R2} \text{{ and }} y > {k}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 < {R2} \text{{ and }} y \ge {k}\}}$",
        ]
        preds = [
            lambda px, py: px * px + py * py <= R2 and py > k,
            lambda px, py: px * px + py * py <= R2 and py >= k,
            lambda px, py: px * px + py * py < R2 and py > k,
            lambda px, py: px * px + py * py >= R2 and py > k,
            lambda px, py: px * px + py * py < R2 and py >= k,
        ]
        distractors = [
            (opts[1], "concept", r"A square root in the denominator cannot be zero, so the inequality must be strict."),
            (opts[2], "concept", r"A square root in the numerator may equal zero, so the circle boundary is included."),
            (opts[3], "sign", rf"The inequality ${circ_tex} \ge 0$ was reversed when moving $x^2+y^2$."),
            (opts[4], "misread", r"The strict and non-strict boundary conditions were swapped between numerator and denominator."),
        ]
        sol = [
            rf"The numerator $\sqrt{{{circ_tex}}}$ requires ${circ_tex} \ge 0$, so $x^2 + y^2 \le {R2}$.",
            rf"The denominator $\sqrt{{{rad_tex}}}$ must be real and nonzero, so ${rad_tex} > 0$, giving $y > {k}$.",
            rf"Therefore the natural domain is {opts[0]}.",
        ]
        idea = r"A radical in the numerator requires a nonnegative radicand, whereas a radical in the denominator requires a strictly positive one."

        def in_domain(px, py):
            try:
                v = math.sqrt(R2 - px * px - py * py) / math.sqrt(py - k)
                return math.isfinite(v)
            except (ValueError, ZeroDivisionError):
                return False

    def check():
        test_pts = [
            (0.0, float(R)),
            (0.0, float(k)),
            (0.0, (R + k) / 2.0),
            (0.0, float(R + 1)),
            (0.0, (k - R) / 2.0),
            (float(R + 1), float(k - 1)),
        ]
        actual = [in_domain(px, py) for px, py in test_pts]
        return [all(pred(px, py) == act for (px, py), act in zip(test_pts, actual)) for pred in preds]

    return Q(
        stem=rf"Find the natural domain of $f(x,y) = {f_tex}$ in $\mathbb{{R}}^2$.",
        answer=opts[0],
        distractors=distractors,
        solution=sol,
        idea=idea,
        hints=[
            r"Write down the real-valued condition for each piece separately.",
            r"Check carefully whether the boundary where each inside expression equals $0$ is allowed.",
        ],
        check=check,
    )


@family("pd_functions.level_curve_radius", ["domains-levels", "pre-algebra"], 2, "compute", 90, "Radius of a circular level curve")
def level_curve_radius(rng):
    while True:
        a = nz(rng, -4, 4)
        b = nz(rng, -4, 4)
        r = rng.randint(2, 6)
        d = nz(rng, -6, 6)
        c = r * r + d - a * a - b * b
        if c == 0 or abs(c) > 25:
            continue
        if c - d <= 0 or a * a + b * b - d <= 0 or c + d + a * a + b * b <= 0:
            continue
        ans = sp.Integer(r)
        wrong = [
            sp.Integer(r * r),
            sp.sqrt(c - d),
            sp.sqrt(a * a + b * b - d),
            sp.sqrt(c + d + a * a + b * b),
        ]
        if len({round(float(w), 9) for w in [ans, *wrong]}) == 5:
            break

    f_expr = _X**2 + _Y**2 - 2 * a * _X - 2 * b * _Y + d
    y_center = sp.solve(sp.diff(f_expr, _Y), _Y)[0]
    x_roots = sp.solve(sp.Eq(f_expr.subs(_Y, y_center), c), _X)
    check_val = sp.Abs(x_roots[1] - x_roots[0]) / 2

    return Q(
        stem=rf"For $f(x,y) = {tex(f_expr)}$, the level curve $f(x,y) = {c}$ is a circle in the $xy$-plane. Find its radius.",
        answer=ans,
        distractors=[
            (wrong[0], "formula", r"This is the squared radius $r^2$ rather than the radius $r$."),
            (wrong[1], "algebra", rf"The constants ${a*a}$ and ${b*b}$ from completing the squares were not added to the right-hand side."),
            (wrong[2], "misread", rf"This finds the radius for the level curve $f(x,y)=0$ instead of $f(x,y)={c}$."),
            (wrong[3], "sign", rf"The constant term ${d}$ was moved to the right-hand side with the wrong sign."),
        ],
        solution=[
            rf"Set ${tex(f_expr)} = {c}$ and move the constant term to obtain ${tex(_X**2 - 2*a*_X + _Y**2 - 2*b*_Y)} = {c - d}$.",
            rf"Complete the square in $x$ and $y$: $({tex(_X - a)})^2 + ({tex(_Y - b)})^2 = {c - d} + {a*a} + {b*b} = {r*r}$.",
            rf"Thus the circle has center $({a}, {b})$ and radius $r = \sqrt{{{r*r}}} = {r}$.",
        ],
        idea=r"A level curve $f(x,y)=c$ is an implicit equation in $x$ and $y$; completing the square reveals its center and radius.",
        hints=[
            rf"Write out the equation $f(x,y) = {c}$ before rearranging.",
            r"Complete the square in both $x$ and $y$, adding the same constants to both sides.",
            r"Remember to take the square root of the right-hand side to get the radius.",
        ],
        check=check_val,
    )


@family("pd_functions.level_curve_identify", ["domains-levels", "cylinders-traces"], 2, "concept", 75, "Identify the family of level curves")
def level_curve_identify(rng):
    labels = {
        "circle": "Concentric circles",
        "ellipse": "Ellipses that are not circles",
        "hyperbola": "Hyperbolas",
        "parabola": "Parabolas",
        "line": "Parallel straight lines",
    }
    kind_key = rng.choice(["circle", "ellipse", "hyperbola", "parabola", "line"])

    if kind_key == "circle":
        a = rng.randint(1, 4)
        h = rng.randint(-2, 2)
        k = rng.randint(-2, 2)
        x_part = "x^2" if h == 0 else rf"({tex(_X - h)})^2"
        y_part = "y^2" if k == 0 else rf"({tex(_Y - k)})^2"
        a_s = "" if a == 1 else str(a)
        f_tex = rf"{a_s}{x_part} + {a_s}{y_part}"
        f_num = lambda px, py: a * (px - h) ** 2 + a * (py - k) ** 2
        rhs_c = "c" if a == 1 else rf"\frac{{c}}{{{a}}}"
        sol = [
            rf"Setting $f(x,y) = c$ with $c > 0$ gives ${x_part} + {y_part} = {rhs_c}$.",
            rf"Because the $x^2$ and $y^2$ terms have equal positive coefficients, the level curves are concentric circles centered at $({h}, {k})$.",
            labels["circle"],
        ]
    elif kind_key == "ellipse":
        while True:
            a, b = rng.randint(1, 4), rng.randint(1, 4)
            if a != b:
                break
        f_tex = tex(a * _X**2 + b * _Y**2)
        f_num = lambda px, py: a * px * px + b * py * py
        sol = [
            rf"Setting $f(x,y) = c$ with $c > 0$ gives $\frac{{{tex(a * _X**2)}}}{{c}} + \frac{{{tex(b * _Y**2)}}}{{c}} = 1$.",
            rf"Both squared terms are positive with unequal coefficients ${a} \ne {b}$, so the level curves are ellipses that are not circles.",
            labels["ellipse"],
        ]
    elif kind_key == "hyperbola":
        a, b = rng.randint(1, 4), rng.randint(1, 4)
        f_tex = tex(a * _X**2 - b * _Y**2)
        f_num = lambda px, py: a * px * px - b * py * py
        sol = [
            rf"Setting $f(x,y) = c$ with $c > 0$ gives $\frac{{{tex(a * _X**2)}}}{{c}} - \frac{{{tex(b * _Y**2)}}}{{c}} = 1$.",
            r"Because the $x^2$ and $y^2$ terms have opposite signs, the level curves are hyperbolas.",
            labels["hyperbola"],
        ]
    elif kind_key == "parabola":
        a = nz(rng, -4, 4)
        b = nz(rng, -4, 4)
        flip = rng.choice([False, True])
        c_term = ("+ c" if b == 1 else ("- c" if b == -1 else (rf"+ \frac{{c}}{{{b}}}" if b > 0 else rf"- \frac{{c}}{{{abs(b)}}}")))
        if not flip:
            f_tex = tex(a * _X**2 + b * _Y)
            f_num = lambda px, py: a * px * px + b * py
            sol = [
                rf"Setting ${f_tex} = c$ and solving for $y$ gives $y = {tex(sp.Rational(-a, b) * _X**2)} {c_term}$.",
                r"One variable is squared while the other is linear, so the level curves are parabolas.",
                labels["parabola"],
            ]
        else:
            f_tex = tex(b * _X + a * _Y**2)
            f_num = lambda px, py: b * px + a * py * py
            sol = [
                rf"Setting ${f_tex} = c$ and solving for $x$ gives $x = {tex(sp.Rational(-a, b) * _Y**2)} {c_term}$.",
                r"One variable is squared while the other is linear, so the level curves are parabolas.",
                labels["parabola"],
            ]
    else:
        a = nz(rng, -4, 4)
        b = nz(rng, -4, 4)
        f_tex = rf"e^{{{tex(a * _X + b * _Y)}}}"
        f_num = lambda px, py: math.exp(a * px + b * py)
        sol = [
            rf"Setting $e^{{{tex(a * _X + b * _Y)}}} = c$ with $c > 0$ and taking $\ln$ gives ${tex(a * _X + b * _Y)} = \ln c$.",
            rf"Every level curve is a line with fixed slope ${tex(sp.Rational(-a, b))}$, so they form parallel straight lines.",
            labels["line"],
        ]

    reasons = {
        "circle": r"Circles require equal positive coefficients on both $x^2$ and $y^2$.",
        "ellipse": r"Non-circular ellipses require positive, unequal coefficients on $x^2$ and $y^2$.",
        "hyperbola": r"Hyperbolas require $x^2$ and $y^2$ terms with opposite signs.",
        "parabola": r"Parabolas arise when one variable is quadratic and the other is linear.",
        "line": r"Parallel lines arise when $f(x,y)=c$ reduces to a linear equation $ax+by=C(c)$.",
    }
    ordered_keys = [kind_key] + [k for k in ["circle", "ellipse", "hyperbola", "parabola", "line"] if k != kind_key]
    distractors = [(labels[k], "concept", reasons[k]) for k in ordered_keys[1:]]

    def check():
        detected = _classify_level_curve(f_num, c_val=2.0)
        return [k == detected for k in ordered_keys]

    return Q(
        stem=rf"Which geometric family describes the level curves $f(x,y) = c$ of $f(x,y) = {f_tex}$ for $c > 0$?",
        answer=labels[kind_key],
        distractors=distractors,
        solution=sol,
        idea=r"Set $f(x,y)=c$ and simplify to standard conic or linear form to identify the level curves.",
        hints=[
            r"Write the equation $f(x,y) = c$ for a positive constant $c$.",
            r"Invert any outer exponential if present, then check the degrees and signs of $x$ and $y$.",
        ],
        check=check,
    )


@family("pd_functions.level_curve_parameter", ["domains-levels"], 3, "reverse", 105, "Parameter placing two points on one level curve")
def level_curve_parameter(rng):
    while True:
        a = rng.randint(1, 3)
        b = rng.randint(1, 3)
        x0, y0 = nz(rng, -4, 4), nz(rng, -4, 4)
        x1, y1 = nz(rng, -4, 4), nz(rng, -4, 4)
        denom = x0 * y0 - x1 * y1
        if denom == 0 or x0 * y0 + x1 * y1 == 0:
            continue
        num_val = a * (x1 * x1 - x0 * x0) + b * (y1 * y1 - y0 * y0)
        if num_val == 0 or num_val % denom != 0:
            continue
        k_val = num_val // denom
        if not (1 <= abs(k_val) <= 6):
            continue
        ans = sp.Integer(k_val)
        wrong = [
            sp.Integer(-k_val),
            sp.Rational(-(a * x0 * x0 + b * y0 * y0), x0 * y0),
            sp.Rational(num_val, x0 * y0 + x1 * y1),
            sp.Rational(a * (x1 - x0) ** 2 + b * (y1 - y0) ** 2, denom),
        ]
        if len({sp.nsimplify(w) for w in [ans, *wrong]}) == 5:
            break

    # Independent check by black-box linear root finding of g(k) = f_k(x0,y0) - f_k(x1,y1).
    def diff_at(kv):
        return (a * x0 * x0 + kv * x0 * y0 + b * y0 * y0) - (a * x1 * x1 + kv * x1 * y1 + b * y1 * y1)

    check_val = sp.Rational(-diff_at(0), diff_at(1) - diff_at(0))
    ax2 = tex(a * _X**2)
    by2 = tex(b * _Y**2)
    c0_const = a * x0 * x0 + b * y0 * y0
    c1_const = a * x1 * x1 + b * y1 * y1

    return Q(
        stem=(
            rf"Let $f(x,y) = {ax2} + k x y + {by2}$, where $k$ is a real constant. "
            rf"Find $k$ so that the points $({x0}, {y0})$ and $({x1}, {y1})$ lie on the same level curve of $f$."
        ),
        answer=ans,
        distractors=[
            (wrong[0], "sign", r"The subtraction order was reversed on one side of $f(x_0,y_0)=f(x_1,y_1)$."),
            (wrong[1], "concept", r"This sets $f(x_0,y_0)=0$ instead of equating $f(x_0,y_0)$ and $f(x_1,y_1)$."),
            (wrong[2], "algebra", r"The $k$-terms were added instead of subtracted when collecting like terms."),
            (wrong[3], "algebra", r"This used $(x_1-x_0)^2$ and $(y_1-y_0)^2$ instead of $x_1^2-x_0^2$ and $y_1^2-y_0^2$."),
        ],
        solution=[
            rf"Two points lie on the same level curve precisely when $f({x0},{y0}) = f({x1},{y1})$.",
            rf"Evaluating both sides gives ${c0_const} + ({x0 * y0})k = {c1_const} + ({x1 * y1})k$.",
            rf"Solving $({denom})k = {num_val}$ yields $k = {tex(ans)}$.",
        ],
        idea=r"Points belong to the same level curve $f(x,y)=c$ if and only if $f$ takes the same value at both points.",
        hints=[
            r"What equation relates $f(x_0, y_0)$ and $f(x_1, y_1)$ when both points share a level curve?",
            r"Substitute both points into $f(x,y)$ and solve the resulting linear equation for $k$.",
        ],
        check=check_val,
    )


@family("pd_functions.level_curves_punctured", ["domains-levels", "limits-2d"], 4, "multi-topic", 105, "Level curves approaching a missing point")
def level_curves_punctured(rng):
    variant = rng.choice([0, 1, 2])
    if variant == 0:
        a = rng.choice([-6, -4, -2, 2, 4, 6])
        c1, c2 = sp.Integer(0), sp.Integer(a // 2)
        f_tex = rf"\dfrac{{{tex(a * _X * _Y)}}}{{x^2 + y^2}}"
        num_fn = lambda px, py: a * px * py
        den_fn = lambda px, py: px * px + py * py
        p1 = lambda t: (t, 0.0)
        p2 = lambda t: (t, t)
        path_desc = r"$y=0$ ($x \ne 0$) and $y=x$ ($x \ne 0$)"
    elif variant == 1:
        while True:
            a, b = rng.randint(-5, 5), rng.randint(-5, 5)
            if a != b and (a + b) % 2 == 0 and a != 0 and b != 0:
                break
        c1, c2 = sp.Integer(a), sp.Integer(b)
        f_tex = rf"\dfrac{{{tex(a * _X**2 + b * _Y**2)}}}{{x^2 + y^2}}"
        num_fn = lambda px, py: a * px * px + b * py * py
        den_fn = lambda px, py: px * px + py * py
        p1 = lambda t: (t, 0.0)
        p2 = lambda t: (0.0, t)
        path_desc = r"$y=0$ ($x \ne 0$) and $x=0$ ($y \ne 0$)"
    else:
        while True:
            a, b = nz(rng, -4, 4), nz(rng, -4, 4)
            if a + b != 0:
                break
        c1, c2 = sp.Integer(a), sp.Integer(-b)
        f_tex = rf"\dfrac{{{tex(a * _X + b * _Y)}}}{{x - y}}"
        num_fn = lambda px, py: a * px + b * py
        den_fn = lambda px, py: px - py
        p1 = lambda t: (t, 0.0)
        p2 = lambda t: (0.0, t)
        path_desc = r"$y=0$ ($x \ne 0$) and $x=0$ ($y \ne 0$)"

    avg_tex = tex(sp.Rational(c1 + c2, 2))
    opts = [
        r"The two level curves do not intersect in $D$, because $f$ takes only one value at each point of $D$, and $\lim_{(x,y)\to(0,0)} f(x,y)$ does not exist.",
        r"The two level curves intersect at $(0,0)$, showing that distinct level curves of a function can meet in its domain.",
        rf"The two level curves do not intersect in $D$, and $\lim_{{(x,y)\to(0,0)}} f(x,y) = {avg_tex}$.",
        r"The two level curves coincide everywhere in $D$, because both equations yield lines through the origin.",
        rf"At least one of the level curves $f(x,y) = {tex(c1)}$ or $f(x,y) = {tex(c2)}$ is empty in $D$.",
    ]

    def check():
        origin_in_d = den_fn(0.0, 0.0) != 0.0
        ts = [1.0, 1e-2, 1e-4]
        v1 = [num_fn(*p1(t)) / den_fn(*p1(t)) for t in ts]
        v2 = [num_fn(*p2(t)) / den_fn(*p2(t)) for t in ts]
        nonempty1 = all(abs(v - float(c1)) < 1e-9 for v in v1)
        nonempty2 = all(abs(v - float(c2)) < 1e-9 for v in v2)
        coincide = abs(v1[0] - float(c2)) < 1e-9
        lim_exists = abs(v1[-1] - v2[-1]) < 1e-6
        return [
            (not origin_in_d) and (not lim_exists) and nonempty1 and nonempty2,
            origin_in_d,
            (not origin_in_d) and lim_exists,
            coincide,
            (not nonempty1) or (not nonempty2),
        ]

    return Q(
        stem=(
            rf"Let $f(x,y) = {f_tex}$ on its natural domain $D$. "
            rf"For $c_1 = {tex(c1)}$ and $c_2 = {tex(c2)}$, the level curves $f(x,y) = c_1$ and $f(x,y) = c_2$ "
            r"contain punctured lines pointing toward $(0,0)$. Which statement is true?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "concept", r"A function assigns one output per domain point, so distinct level curves can never intersect inside $D$."),
            (opts[2], "concept", r"Approaching $(0,0)$ along two level curves with different values $c_1 \ne c_2$ proves the limit does not exist."),
            (opts[3], "misread", r"Different level values $c_1 \ne c_2$ correspond to disjoint punctured lines with different slopes."),
            (opts[4], "algebra", rf"Both $c_1 = {tex(c1)}$ and $c_2 = {tex(c2)}$ are attained along punctured lines in $D$."),
        ],
        solution=[
            r"$f$ has exactly one value at each point of $D$, so level curves with different values cannot meet in $D$. The full lines would cross at $(0,0)$, but the denominator vanishes there, so $(0,0) \notin D$.",
            rf"Along the punctured paths {path_desc}, $f(x,y)$ stays constant at ${tex(c1)}$ and ${tex(c2)}$ respectively.",
            rf"Because ${tex(c1)} \ne {tex(c2)}$, two paths approaching $(0,0)$ give different limits, so $\lim_{{(x,y)\to(0,0)}} f(x,y)$ does not exist.",
            opts[0],
        ],
        idea=r"Distinct level curves never cross inside the domain; if they cluster at a missing boundary point, the limit there fails to exist.",
        hints=[
            r"Check whether $(0,0)$ belongs to the natural domain $D$ of $f$.",
            r"If a function is constant along two different curves approaching $(0,0)$ with different values, what happens to the limit?",
        ],
        check=check,
    )


@family("pd_functions.limit_algebraic", ["limits-2d", "pre-algebra"], 1, "compute", 75, "Two-variable limit by factoring or rationalizing")
def limit_algebraic(rng):
    variant = rng.choice([0, 1])
    if variant == 0:
        while True:
            p = rng.choice([-4, -3, 3, 4, 5])
            k = rng.choice([2, 3, 4])
            b = nz(rng, -4, 4)
            a = k * b
            ans = sp.Integer(2 * p * k * b)
            wrong = [
                sp.Integer(p * k * b),
                sp.Integer(2 * k * b),
                sp.Integer(p * (a + k * k * b)),
                sp.Integer(0),
            ]
            if len({ans, *wrong}) == 5:
                break
        num_tex = tex(p * _X**2 - p * k * k * _Y**2)
        den_tex = tex(_X - k * _Y)
        f_tex = rf"\dfrac{{{num_tex}}}{{{den_tex}}}"
        with mp.workdps(35):
            eps = mp.mpf("1e-12")
            xv, yv = mp.mpf(a) + eps, mp.mpf(b) + 2 * eps
            check_val = _mp_float((p * xv**2 - p * k * k * yv**2) / (xv - k * yv))
        distractors = [
            (wrong[0], "algebra", rf"After cancelling ${den_tex}$, the factor ${tex(_X + k*_Y)}$ approaches $2({a})$, not ${a}$."),
            (wrong[1], "calculation", rf"The common factor ${p}$ was omitted when factoring the numerator."),
            (wrong[2], "algebra", rf"The remaining factor was taken as $x + {k*k}y$; since ${k*k}y^2 = ({k}y)^2$, it is $x + {k}y$."),
            (wrong[3], "concept", r"An indeterminate $0/0$ expression does not automatically have limit $0$."),
        ]
        sol = [
            rf"Factor the numerator: ${num_tex} = {p}({den_tex})({tex(_X + k * _Y)})$.",
            rf"For points in the domain (${den_tex} \ne 0$), cancel ${den_tex}$ to obtain ${p}({tex(_X + k * _Y)})$.",
            rf"Taking $(x,y) \to ({a}, {b})$ gives ${p}({a} + {k}({b})) = {tex(ans)}$.",
        ]
        idea = r"When direct substitution gives $0/0$, factor and cancel the vanishing factor before evaluating the limit."
    else:
        while True:
            m = rng.choice([2, 3, 4, 5])
            a = rng.randint(1, m * m - 1)
            b = m * m - a
            c = nz(rng, -4, 4)
            ans = sp.Integer(2 * c * m)
            wrong = [
                sp.Integer(c * m),
                sp.Integer(c * (m * m + m)),
                sp.Rational(c, 2 * m),
                sp.Integer(0),
            ]
            if len({sp.nsimplify(w) for w in [ans, *wrong]}) == 5:
                break
        num_tex = tex(c * (_X + _Y - m * m)) if c != 1 else tex(_X + _Y - m * m)
        f_tex = rf"\dfrac{{{num_tex}}}{{\sqrt{{x + y}} - {m}}}"
        with mp.workdps(35):
            eps = mp.mpf("1e-12")
            xv, yv = mp.mpf(a) + eps, mp.mpf(b) + 2 * eps
            check_val = _mp_float(c * (xv + yv - m * m) / (mp.sqrt(xv + yv) - m))
        distractors = [
            (wrong[0], "algebra", rf"After rationalizing, $\sqrt{{x+y}} + {m}$ approaches ${m} + {m} = {2 * m}$, not ${m}$."),
            (wrong[1], "algebra", rf"In the factor $\sqrt{{x+y}} + {m}$, the sum $x+y = {m*m}$ was substituted instead of $\sqrt{{x+y}} = {m}$."),
            (wrong[2], "formula", r"The conjugate factor was placed in the denominator instead of the numerator."),
            (wrong[3], "concept", r"An indeterminate $0/0$ expression does not automatically have limit $0$."),
        ]
        c_str = "" if c == 1 else ("-" if c == -1 else str(c))
        sol = [
            rf"Rewrite $x + y - {m*m} = (\sqrt{{x + y}} - {m})(\sqrt{{x + y}} + {m})$ (or multiply numerator and denominator by $\sqrt{{x+y}} + {m}$).",
            rf"For points in the domain ($\sqrt{{x+y}} \ne {m}$), the quotient simplifies to ${c_str}(\sqrt{{x + y}} + {m})$.",
            rf"Taking $(x,y) \to ({a}, {b})$ gives ${c_str}(\sqrt{{{m*m}}} + {m}) = {tex(ans)}$.",
        ]
        idea = r"When a $0/0$ limit involves a difference of square roots, factor as a difference of squares or multiply by the conjugate."

    return Q(
        stem=rf"Evaluate $\lim_{{(x,y)\to({a},{b})}} {f_tex}$ (taking $(x,y)$ in the domain of the function).",
        answer=ans,
        distractors=distractors,
        solution=sol,
        idea=idea,
        hints=[
            r"Check that direct substitution gives the indeterminate form $0/0$.",
            r"Factor the numerator (or use a conjugate) to cancel the vanishing denominator.",
        ],
        check=check_val,
    )


@family("pd_functions.limit_parabolic_path", ["limits-2d"], 2, "compute", 90, "Limit along a parabolic path")
def limit_parabolic_path(rng):
    variant = rng.choice([0, 1])
    while True:
        a = nz(rng, -6, 6)
        b = rng.randint(1, 4)
        c = rng.randint(1, 4)
        m = rng.choice([-3, -2, 2, 3])
        if variant == 0:
            if b + c * m == 0:
                continue
            ans = sp.Rational(a * m, b + c * m * m)
            wrong = [
                sp.Integer(0),
                sp.Rational(a * m, b + c * m),
                sp.Rational(a, b + c * m * m),
                sp.Rational(a * m, b + c),
            ]
        else:
            if b * m + c == 0:
                continue
            ans = sp.Rational(a * m, b * m * m + c)
            wrong = [
                sp.Integer(0),
                sp.Rational(a * m, b * m + c),
                sp.Rational(a, b * m * m + c),
                sp.Rational(a * m, b + c),
            ]
        if len({sp.nsimplify(w) for w in [ans, *wrong]}) == 5:
            break

    if variant == 0:
        f_tex = rf"\dfrac{{{tex(a * _X**2 * _Y)}}}{{{tex(b * _X**4 + c * _Y**2)}}}"
        path_tex = rf"y = {tex(m * _X**2)}"
        nonz_tex = r"x \ne 0"
        sub_step = rf"Substitute ${path_tex}$: $f(x, {tex(m * _X**2)}) = \dfrac{{{tex(a * m * _X**4)}}}{{{tex(b * _X**4)} + {tex(c * m * m * _X**4)}}} = \dfrac{{{a * m}}}{{{b + c * m * m}}}$ for $x \ne 0$."
        with mp.workdps(35):
            t = mp.mpf("1e-7")
            xv, yv = t, m * t * t
            check_val = _mp_float((a * xv**2 * yv) / (b * xv**4 + c * yv**2))
        d_reasons = [
            rf"Although every straight line through $(0,0)$ gives limit $0$, the parabola ${path_tex}$ gives a nonzero limit.",
            rf"When substituting ${path_tex}$ into $y^2$, the coefficient ${m}$ must also be squared.",
            rf"The coefficient ${m}$ from substituting ${path_tex}$ into the numerator was omitted.",
            rf"The coefficient ${m}$ was omitted from the denominator, using $y=x^2$ there instead.",
        ]
    else:
        f_tex = rf"\dfrac{{{tex(a * _X * _Y**2)}}}{{{tex(b * _X**2 + c * _Y**4)}}}"
        path_tex = rf"x = {tex(m * _Y**2)}"
        nonz_tex = r"y \ne 0"
        sub_step = rf"Substitute ${path_tex}$: $f({tex(m * _Y**2)}, y) = \dfrac{{{tex(a * m * _Y**4)}}}{{{tex(b * m * m * _Y**4)} + {tex(c * _Y**4)}}} = \dfrac{{{a * m}}}{{{b * m * m + c}}}$ for $y \ne 0$."
        with mp.workdps(35):
            t = mp.mpf("1e-7")
            xv, yv = m * t * t, t
            check_val = _mp_float((a * xv * yv**2) / (b * xv**2 + c * yv**4))
        d_reasons = [
            rf"Although every straight line through $(0,0)$ gives limit $0$, the parabola ${path_tex}$ gives a nonzero limit.",
            rf"When substituting ${path_tex}$ into $x^2$, the coefficient ${m}$ must also be squared.",
            rf"The coefficient ${m}$ from substituting ${path_tex}$ into the numerator was omitted.",
            rf"The coefficient ${m}$ was omitted from the denominator, using $x=y^2$ there instead.",
        ]

    return Q(
        stem=rf"Let $f(x,y) = {f_tex}$. Find the limit of $f(x,y)$ as $(x,y) \to (0,0)$ along the parabola ${path_tex}$ (with ${nonz_tex}$).",
        answer=ans,
        distractors=[
            (wrong[0], "concept", d_reasons[0]),
            (wrong[1], "algebra", d_reasons[1]),
            (wrong[2], "algebra", d_reasons[2]),
            (wrong[3], "misread", d_reasons[3]),
        ],
        solution=[
            sub_step,
            rf"Since the ratio is constant along the punctured parabola, the path limit is ${tex(ans)}$.",
        ],
        idea=r"Restricting $f(x,y)$ to a curve $y=g(x)$ or $x=g(y)$ turns a two-variable approach into a single-variable limit.",
        hints=[
            rf"Replace the dependent variable using ${path_tex}$ throughout both numerator and denominator.",
            r"Factor out and cancel the common fourth power before taking the limit.",
        ],
        check=check_val,
    )


@family("pd_functions.limit_polar_squeeze", ["limits-2d", "pre-trig"], 3, "substitution", 105, "Two-variable limit via polar coordinates")
def limit_polar_squeeze(rng):
    variant = rng.choice([0, 1, 2])
    if variant == 0:
        while True:
            a = nz(rng, -5, 5)
            b = nz(rng, -4, 4)
            c = nz(rng, -4, 4)
            d = rng.randint(2, 5)
            ans = sp.Rational(a, d)
            wrong = [
                sp.Integer(0),
                sp.Rational(a + b + c, d),
                sp.Rational(a + b, d),
                sp.Integer(a),
            ]
            if len({sp.nsimplify(w) for w in [ans, *wrong]}) == 5:
                break
        num_tex = tex(a * _X**2 + a * _Y**2 + b * _X**3 + c * _Y**3)
        f_tex = rf"\dfrac{{{num_tex}}}{{{d}(x^2 + y^2)}}"
        f_mp = lambda px, py: (a * (px**2 + py**2) + b * px**3 + c * py**3) / (d * (px**2 + py**2))
        distractors = [
            (wrong[0], "concept", r"The degree-$2$ part does not vanish as $r\to 0^+$, so the limit is nonzero."),
            (wrong[1], "algebra", rf"The cubic terms carry an extra factor of $r$ and contribute $0$, not ${tex(sp.Rational(b + c, d))}$."),
            (wrong[2], "coordinates", rf"The cubic term ${tex(b * _X**3)}$ contributes $0$ as $r\to 0^+$ and does not add ${tex(sp.Rational(b, d))}$ to the limit."),
            (wrong[3], "calculation", rf"The denominator factor ${d}$ was dropped when simplifying."),
        ]
        c_trig = rf"{'+' if c > 0 else '-'} {_cf(abs(c))}\sin^3\theta"
        sol = [
            r"Substitute $x = r\cos\theta$, $y = r\sin\theta$ with $r > 0$: "
            rf"$f(r\cos\theta, r\sin\theta) = \dfrac{{{_cf(a)} r^2 + r^3({_cf(b)}\cos^3\theta {c_trig})}}{{{d} r^2}} = {tex(ans)} + \dfrac{{r}}{{{d}}}({_cf(b)}\cos^3\theta {c_trig})$.",
            rf"Since $|{_cf(b)}\cos^3\theta {c_trig}| \le {abs(b) + abs(c)}$, the remainder is bounded by $\dfrac{{{abs(b) + abs(c)}}}{{{d}}} r \to 0$ as $r \to 0^+$.",
            rf"By the Squeeze Theorem, the limit is ${tex(ans)}$.",
        ]
    elif variant == 1:
        while True:
            k = rng.randint(2, 5)
            p = rng.randint(2, 4)
            q = nz(rng, -4, 4)
            ans = sp.Rational(k, p)
            wrong = [
                sp.Integer(0),
                sp.Rational(1, p),
                sp.Rational(k, p) + q,
                sp.Integer(k),
            ]
            if len({sp.nsimplify(w) for w in [ans, *wrong]}) == 5:
                break
        q_term = tex(q * _X**2 * _Y)
        sign_str = "+" if q > 0 else "-"
        abs_q_term = tex(abs(q) * _X**2 * _Y)
        f_tex = rf"\dfrac{{\sin({k}(x^2 + y^2))}}{{{p}(x^2 + y^2)}} {sign_str} \dfrac{{{abs_q_term}}}{{x^2 + y^2}}"
        f_mp = lambda px, py: mp.sin(k * (px**2 + py**2)) / (p * (px**2 + py**2)) + (q * px**2 * py) / (px**2 + py**2)
        distractors = [
            (wrong[0], "concept", rf"Although the rational term approaches $0$, $\frac{{\sin({k}r^2)}}{{{p}r^2}}$ approaches ${tex(ans)}$, not $0$."),
            (wrong[1], "formula", rf"The inner factor ${k}$ in $\sin({k}r^2)$ was omitted when using $\lim_{{u\to 0}}\frac{{\sin u}}{{u}}=1$."),
            (wrong[2], "algebra", rf"The term $\frac{{{q_term}}}{{x^2+y^2}}$ is $O(r)$ in polar coordinates and approaches $0$, not ${q}$."),
            (wrong[3], "calculation", rf"The denominator factor ${p}$ was omitted from the final limit."),
        ]
        sol = [
            rf"In polar coordinates ($r^2 = x^2+y^2 > 0$), the expression becomes $\dfrac{{\sin({k}r^2)}}{{{p}r^2}} + ({q}) r\cos^2\theta\sin\theta$.",
            rf"As $r \to 0^+$, $\dfrac{{\sin({k}r^2)}}{{{p}r^2}} = \dfrac{{{k}}}{{{p}}}\cdot\dfrac{{\sin({k}r^2)}}{{{k}r^2}} \to {tex(ans)}$, while $|({q})r\cos^2\theta\sin\theta| \le {abs(q)} r \to 0$.",
            rf"By the Squeeze Theorem and sum law, the limit equals ${tex(ans)}$.",
        ]
    else:
        while True:
            a = nz(rng, -5, 5)
            k = rng.randint(2, 4)
            p = rng.randint(1, 4)
            ans = sp.Rational(a * k * k, 2 * p)
            wrong = [
                sp.Integer(0),
                sp.Rational(a * k * k, p),
                sp.Rational(a * k, 2 * p),
                sp.Rational(a, 2 * p),
            ]
            if len({sp.nsimplify(w) for w in [ans, *wrong]}) == 5:
                break
        a_str = "" if a == 1 else ("-" if a == -1 else str(a))
        p_str = "" if p == 1 else str(p)
        f_tex = rf"\dfrac{{{a_str}(1 - \cos({k}\sqrt{{x^2 + y^2}}))}}{{{p_str}(x^2 + y^2)}}"
        f_mp = lambda px, py: a * (1 - mp.cos(k * mp.hypot(px, py))) / (p * (px**2 + py**2))
        distractors = [
            (wrong[0], "concept", rf"Because $1 - \cos({k}r)$ behaves like $\frac{{1}}{{2}}({k}r)^2$, the $0/0$ ratio has a nonzero limit."),
            (wrong[1], "formula", r"The factor of $\frac{1}{2}$ in $\lim_{u\to 0}\frac{1-\cos u}{u^2}=\frac{1}{2}$ was forgotten."),
            (wrong[2], "algebra", rf"Matching $u^2 = ({k}r)^2$ requires multiplying by ${k}^2 = {k*k}$, not ${k}$."),
            (wrong[3], "formula", rf"The inner coefficient ${k}$ inside $\cos({k}r)$ was ignored."),
        ]
        sol = [
            rf"Set $r = \sqrt{{x^2+y^2}} > 0$. The function depends only on $r$: $\dfrac{{{a_str}(1 - \cos({k}r))}}{{{p_str}r^2}}$.",
            rf"Rewrite as $\dfrac{{{a}\cdot {k*k}}}{{{p}}} \cdot \dfrac{{1 - \cos({k}r)}}{{({k}r)^2}}$ and let $u = {k}r \to 0^+$.",
            rf"Using $\lim_{{u\to 0}}\dfrac{{1-\cos u}}{{u^2}} = \dfrac{{1}}{{2}}$, the limit is $\dfrac{{{a * k * k}}}{{{p}}}\cdot\dfrac{{1}}{{2}} = {tex(ans)}$.",
        ]

    check_val = _polar_limit_mp(f_mp)
    return Q(
        stem=rf"Evaluate $\lim_{{(x,y)\to(0,0)}} {f_tex}$ using polar coordinates.",
        answer=ans,
        distractors=distractors,
        solution=sol,
        idea=r"Polar coordinates reduce $(x,y)\to(0,0)$ to $r\to 0^+$, provided any $\theta$-dependent terms are squeezed uniformly to $0$.",
        hints=[
            r"Substitute $x = r\cos\theta$, $y = r\sin\theta$, and $x^2 + y^2 = r^2$.",
            [
                r"Bound any remaining trig expression by a constant independent of $\theta$ to apply the Squeeze Theorem.",
                r"Use $\lim_{u\to 0}\frac{\sin u}{u} = 1$ on the first term, and bound the $\theta$-dependent factor of the second term by a constant.",
                r"No $\theta$ remains, so this is a one-variable limit in $r$; recall $\lim_{u\to 0}\frac{1-\cos u}{u^2}$ or use L'Hôpital's Rule.",
            ][variant],
        ],
        check=check_val,
    )


@family("pd_functions.limit_find_error", ["limits-2d"], 4, "find-error", 105, "Find the flaw in a two-variable limit proof")
def limit_find_error(rng):
    scenario = rng.choice([0, 1, 2])
    a = nz(rng, -5, 5)
    b = rng.randint(1, 4)
    L = sp.Rational(a, b + 1)

    if scenario == 0:
        f_tex = rf"\dfrac{{{tex(a * _X**2 * _Y)}}}{{{tex(b * _X**4 + _Y**2)}}}"
        f_mp = lambda px, py: (a * px**2 * py) / (b * px**4 + py**2)
        b_s = "" if b == 1 else str(b)
        a_s = "" if a == 1 else ("-" if a == -1 else str(a))
        stem = (
            rf"A student tries to prove $\lim_{{(x,y)\to(0,0)}} {f_tex} = 0$ as follows: "
            r"Step 1: Along $x = 0$ ($y \ne 0$), $f(0,y) = 0 \to 0$. "
            rf"Step 2: Along every line $y = m x$ ($x \ne 0$), $f(x, mx) = \dfrac{{{a_s} m x}}{{{b_s} x^2 + m^2}} \to 0$ as $x \to 0$. "
            r"Step 3: Since every straight line through $(0,0)$ gives $0$, the limit is $0$. "
            r"Which statement best identifies the error?"
        )
        opts = [
            rf"Step 3 is invalid: testing all straight lines is not enough, and along $y = x^2$ the function approaches ${tex(L)} \ne 0$, so the limit does not exist.",
            rf"Step 2 has an algebra error: along $y = mx$, the limit is actually $\frac{{{a_s} m}}{{{b} + m^2}}$, which depends on $m$.",
            r"There is no error in the proof, and the two-variable limit truly equals $0$.",
            r"Step 1 is invalid because $f(0, y)$ is undefined along the entire $y$-axis $x = 0$.",
            rf"Step 3 gives the wrong value: the two-variable limit exists and equals ${tex(L)}$.",
        ]
        distractors = [
            (opts[1], "algebra", r"Along $y=mx$, the numerator has degree $3$ while the denominator has degree $2$, so Step 2 is correct."),
            (opts[2], "concept", r"A two-variable limit must agree along curved paths too, not only along straight lines."),
            (opts[3], "misread", r"For $x=0$ and $y\ne 0$, the denominator $y^2$ is positive and $f(0,y)=0$."),
            (opts[4], "concept", rf"Because $y=0$ gives $0$ while $y=x^2$ gives ${tex(L)} \ne 0$, the limit does not exist."),
        ]
        sol = [
            r"Steps 1 and 2 are algebraically correct: every straight line through $(0,0)$ yields a path limit of $0$.",
            rf"However, along the parabola $y = x^2$ ($x \ne 0$), $f(x, x^2) = \dfrac{{{a_s} x^4}}{{{b_s} x^4 + x^4}} = {tex(L)} \ne 0$.",
            r"Because two paths give different limits, the two-variable limit does not exist, so Step 3 is the flaw.",
        ]

        def check():
            with mp.workdps(30):
                e = mp.mpf("1e-8")
                v_lines = [f_mp(e, m * e) for m in (0, 1, 2)]
                lines_zero = all(abs(v) < mp.mpf("1e-6") for v in v_lines)
                yaxis_def = abs(f_mp(mp.mpf(0), e)) < mp.mpf("1e-12")
                v_parab = f_mp(e, e * e)
                parab_is_L = abs(v_parab - mp.mpf(a) / mp.mpf(b + 1)) < mp.mpf("1e-6")
                lim_exists = lines_zero and abs(v_parab) < mp.mpf("1e-6")
                return [
                    lines_zero and parab_is_L and (not lim_exists),
                    abs(v_lines[1] - mp.mpf(a) / mp.mpf(b + 1)) < mp.mpf("1e-6"),
                    lim_exists and lines_zero,
                    not yaxis_def,
                    lim_exists and parab_is_L,
                ]
    elif scenario == 1:
        f_tex = rf"\dfrac{{{tex(a * _X**2 * _Y)}}}{{{tex(_X**4 + b * _Y**2)}}}"
        f_mp = lambda px, py: (a * px**2 * py) / (px**4 + b * py**2)
        stem = (
            rf"A student tries to evaluate $\lim_{{(x,y)\to(0,0)}} {f_tex}$ using polar coordinates: "
            rf"Step 1: Substitute $x=r\cos\theta$, $y=r\sin\theta$ to get $\dfrac{{{_cf(a)} r \cos^2\theta \sin\theta}}{{r^2 \cos^4\theta + {_cf(b)}\sin^2\theta}}$. "
            r"Step 2: Hold $\theta$ fixed (with $\sin\theta \ne 0$) and let $r \to 0^+$ to obtain $0$. "
            r"Step 3: Conclude that the two-variable limit equals $0$. "
            r"Which statement best identifies the error?"
        )
        opts = [
            rf"Step 3 is invalid: holding $\theta$ fixed only tests straight rays; letting $\sin\theta \to 0$ with $r$ along $y=x^2$ gives ${tex(L)} \ne 0$, so the limit does not exist.",
            rf"Step 1 has an algebra error: $x^4 + {_cf(b)}y^2$ should simplify to $(1 + {b})r^2$.",
            r"There is no error: showing $\lim_{r\to 0^+} f(r\cos\theta, r\sin\theta) = 0$ for every fixed $\theta$ always proves the limit is $0$.",
            r"Step 1 is invalid because $f(x, 0)$ is undefined along the entire $x$-axis $y = 0$.",
            rf"Step 3 gives the wrong value: the two-variable limit exists and equals ${tex(L)}$.",
        ]
        distractors = [
            (opts[1], "coordinates", rf"Because $x^4 = r^4\cos^4\theta$ and $y^2 = r^2\sin^2\theta$ have different powers of $r$, they cannot combine into $(1 + {b})r^2$."),
            (opts[2], "concept", r"A polar limit proof requires a bound independent of $\theta$, not just a limit for each fixed $\theta$."),
            (opts[3], "misread", r"For $y=0$ and $x\ne 0$, the denominator $x^4$ is positive and $f(x,0)=0$."),
            (opts[4], "concept", rf"Because $y=0$ gives $0$ while $y=x^2$ gives ${tex(L)} \ne 0$, the limit does not exist."),
        ]
        sol = [
            r"Step 1 is correct, and for each fixed angle $\theta$ with $\sin\theta \ne 0$, letting $r \to 0^+$ does give $0$.",
            rf"However, $\theta$ can vary with $r$: along $y = x^2$ (where $\sin\theta \approx r$), $f(x, x^2) = \dfrac{{{_cf(a)} x^4}}{{x^4 + {_cf(b)} x^4}} = {tex(L)} \ne 0$.",
            r"Because the polar expression does not approach $0$ uniformly in $\theta$, the two-variable limit does not exist.",
        ]

        def check():
            with mp.workdps(30):
                e = mp.mpf("1e-8")
                v_rays = [f_mp(e * mp.cos(mp.mpf(th)), e * mp.sin(mp.mpf(th))) for th in (0.5, 1.0, 2.0)]
                rays_zero = all(abs(v) < mp.mpf("1e-6") for v in v_rays)
                v_parab = f_mp(e, e * e)
                parab_is_L = abs(v_parab - mp.mpf(a) / mp.mpf(1 + b)) < mp.mpf("1e-6")
                r_test, th_test = mp.mpf("0.5"), mp.mpf("0.7")
                wrong_polar_id = abs((r_test**4 * mp.cos(th_test)**4 + b * r_test**2 * mp.sin(th_test)**2) - (1 + b) * r_test**2) < mp.mpf("1e-6")
                xaxis_def = abs(f_mp(e, mp.mpf(0))) < mp.mpf("1e-12")
                lim_exists = rays_zero and abs(v_parab) < mp.mpf("1e-6")
                return [
                    rays_zero and parab_is_L and (not lim_exists),
                    wrong_polar_id,
                    lim_exists,
                    not xaxis_def,
                    lim_exists and parab_is_L,
                ]
    else:
        f_tex = rf"\dfrac{{{tex(a * _X * _Y)}}}{{{tex(_X**2 + b * _Y**2)}}}"
        stem = (
            rf"A student tries to prove $\lim_{{(x,y)\to(0,0)}} {f_tex} = 0$ as follows: "
            r"Step 1: Compute $\lim_{x\to 0}\left(\lim_{y\to 0} f(x,y)\right) = \lim_{x\to 0} 0 = 0$. "
            r"Step 2: Compute $\lim_{y\to 0}\left(\lim_{x\to 0} f(x,y)\right) = \lim_{y\to 0} 0 = 0$. "
            r"Step 3: Since both iterated limits equal $0$, conclude $\lim_{(x,y)\to(0,0)} f(x,y) = 0$. "
            r"Which statement best identifies the error?"
        )
        opts = [
            rf"Step 3 is invalid: equal iterated limits do not guarantee the two-variable limit exists; along $y = x$, $f(x,x) = {tex(L)} \ne 0$.",
            rf"Step 1 is wrong: $\lim_{{x\to 0}}(\lim_{{y\to 0}} f(x,y))$ actually equals ${tex(L)}$.",
            r"There is no error: when both iterated limits exist and agree, the two-variable limit always equals that common value.",
            r"Steps 1 and 2 actually give different values, so the iterated limits do not agree.",
            rf"Step 3 gives the wrong value: the two-variable limit exists and equals ${tex(L)}$.",
        ]
        distractors = [
            (opts[1], "calculation", r"For any fixed $x \ne 0$, letting $y \to 0$ gives $f(x,0) = 0$, so the iterated limit really is $0$."),
            (opts[2], "theorem", r"Equal iterated limits only test coordinate-axis approaches, not diagonal or curved paths."),
            (opts[3], "calculation", r"Both iterated limits evaluate to $0$, so they do agree with each other."),
            (opts[4], "concept", rf"Because $y=0$ gives $0$ while $y=x$ gives ${tex(L)} \ne 0$, no two-variable limit exists."),
        ]
        sol = [
            r"Both iterated limits in Steps 1 and 2 correctly equal $0$, because $f(x,0) = 0$ for $x \ne 0$ and $f(0,y) = 0$ for $y \ne 0$.",
            rf"Along the line $y = x$ ($x \ne 0$), however, $f(x,x) = \dfrac{{{_cf(a)} x^2}}{{x^2 + {_cf(b)} x^2}} = {tex(L)} \ne 0$.",
            r"Thus equal iterated limits do not imply the two-variable limit exists, making Step 3 invalid.",
        ]

        def check():
            xp, yp = sp.symbols("xp yp", positive=True)
            f_pos = (a * xp * yp) / (xp**2 + b * yp**2)
            iter_xy = sp.limit(sp.limit(f_pos, yp, 0), xp, 0)
            iter_yx = sp.limit(sp.limit(f_pos, xp, 0), yp, 0)
            diag = sp.limit(f_pos.subs(yp, xp), xp, 0)
            lim_exists = (iter_xy == iter_yx == diag)
            return [
                (iter_xy == 0) and (iter_yx == 0) and (diag == L) and (not lim_exists),
                iter_xy == L,
                lim_exists and (iter_xy == 0),
                iter_xy != iter_yx,
                lim_exists and (diag == L),
            ]

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=distractors,
        solution=sol,
        idea=r"Path tests along lines, fixed polar rays, or iterated limits can disprove a limit, never prove it without a uniform bound.",
        hints=[
            r"Check whether each individual calculation step is algebraically right before judging the final conclusion.",
            r"Test a curve that balances the powers of $x$ and $y$ in the denominator.",
        ],
        check=check,
    )


@family("pd_functions.limit_exists_classify", ["limits-2d"], 5, "counterexample", 120, "Distinguish existing and non-existing limits")
def limit_exists_classify(rng):
    ask_exists = rng.choice([True, False])
    fn_name = rng.choice(["f", "g", "h", "F"])
    a = rng.randint(1, 4)
    b = rng.randint(1, 4)
    c = rng.randint(1, 4)
    pick = rng.choice([0, 1])

    if ask_exists:
        if pick == 0:
            ans_tex = rf"${fn_name}(x,y) = \dfrac{{{tex(a * _X**2 * _Y**2)}}}{{{tex(b * _X**2 + c * _Y**2)}}}$"
            ans_fn = lambda px, py: (a * px**2 * py**2) / (b * px**2 + c * py**2)
            ans_sol = rf"For {ans_tex}, $0 \le \dfrac{{x^2}}{{{tex(b*_X**2+c*_Y**2)}}} \le \dfrac{{1}}{{{b}}}$, so $|{fn_name}(x,y)| \le \dfrac{{{a}}}{{{b}}} y^2 \to 0$."
        else:
            ans_tex = rf"${fn_name}(x,y) = \dfrac{{{tex(a * _X**3 + a * _Y**3)}}}{{{tex(b * _X**2 + c * _Y**2)}}}$"
            ans_fn = lambda px, py: (a * px**3 + a * py**3) / (b * px**2 + c * py**2)
            ans_sol = rf"For {ans_tex}, in polar coordinates $|{fn_name}| \le \dfrac{{2({a})}}{{\min({b},{c})}} r \to 0$ uniformly in $\theta$."

        d_specs = [
            (
                rf"${fn_name}(x,y) = \dfrac{{{tex(a * _X * _Y)}}}{{{tex(b * _X**2 + c * _Y**2)}}}$",
                lambda px, py: (a * px * py) / (b * px**2 + c * py**2),
                "concept",
                rf"Along $y = mx$, the limit is $\frac{{{a}m}}{{{b}+{c}m^2}}$, which depends on the slope $m$.",
            ),
            (
                rf"${fn_name}(x,y) = \dfrac{{{tex(a * _X**2 * _Y)}}}{{{tex(b * _X**4 + c * _Y**2)}}}$",
                lambda px, py: (a * px**2 * py) / (b * px**4 + c * py**2),
                "concept",
                rf"Along $y = 0$ the limit is $0$, while along $y = x^2$ it is $\frac{{{a}}}{{{b+c}}} \ne 0$.",
            ),
            (
                rf"${fn_name}(x,y) = \dfrac{{{tex(a * _X**2 * _Y**2)}}}{{{tex(b * _X**4 + c * _Y**4)}}}$",
                lambda px, py: (a * px**2 * py**2) / (b * px**4 + c * py**4),
                "algebra",
                rf"Both numerator and denominator have degree $4$; $y=0$ gives $0$ while $y=x$ gives $\frac{{{a}}}{{{b+c}}} \ne 0$.",
            ),
            (
                rf"${fn_name}(x,y) = \dfrac{{{tex(a * _X**3 * _Y)}}}{{{tex(b * _X**6 + c * _Y**2)}}}$",
                lambda px, py: (a * px**3 * py) / (b * px**6 + c * py**2),
                "concept",
                rf"Along $y = 0$ the limit is $0$, while along $y = x^3$ it is $\frac{{{a}}}{{{b+c}}} \ne 0$.",
            ),
        ]
        stem = rf"For which of the following functions does $\lim_{{(x,y)\to(0,0)}} {fn_name}(x,y)$ exist?"
        sol = [
            ans_sol,
            r"Each of the other four functions has a balanced numerator and denominator along $y=x$, $y=x^2$, or $y=x^3$, giving a nonzero path limit that disagrees with $y=0$.",
            rf"Therefore the limit exists only for {ans_tex}.",
        ]
    else:
        if pick == 0:
            ans_tex = rf"${fn_name}(x,y) = \dfrac{{{tex(a * _X**2 * _Y)}}}{{{tex(b * _X**4 + c * _Y**2)}}}$"
            ans_fn = lambda px, py: (a * px**2 * py) / (b * px**4 + c * py**2)
            ans_sol = rf"For {ans_tex}, approaching along $y=0$ gives $0$, whereas approaching along $y=x^2$ gives $\dfrac{{{a}}}{{{b+c}}} \ne 0$, so the limit fails to exist."
        else:
            ans_tex = rf"${fn_name}(x,y) = \dfrac{{{tex(a * _X**2 * _Y**2)}}}{{{tex(b * _X**4 + c * _Y**4)}}}$"
            ans_fn = lambda px, py: (a * px**2 * py**2) / (b * px**4 + c * py**4)
            ans_sol = rf"For {ans_tex}, approaching along $y=0$ gives $0$, whereas approaching along $y=x$ gives $\dfrac{{{a}}}{{{b+c}}} \ne 0$, so the limit fails to exist."

        d_specs = [
            (
                rf"${fn_name}(x,y) = \dfrac{{{tex(a * _X**2 * _Y)}}}{{{tex(b * _X**2 + c * _Y**2)}}}$",
                lambda px, py: (a * px**2 * py) / (b * px**2 + c * py**2),
                "concept",
                rf"Since $0 \le \frac{{x^2}}{{{tex(b*_X**2+c*_Y**2)}}} \le \frac{{1}}{{{b}}}$, this is squeezed to $0$ by $\frac{{{a}}}{{{b}}}|y|$.",
            ),
            (
                rf"${fn_name}(x,y) = \dfrac{{{tex(a * _X**2 * _Y**2)}}}{{{tex(b * _X**2 + c * _Y**2)}}}$",
                lambda px, py: (a * px**2 * py**2) / (b * px**2 + c * py**2),
                "concept",
                r"In polar coordinates this is $O(r^2)$ and approaches $0$ uniformly in $\theta$.",
            ),
            (
                rf"${fn_name}(x,y) = \dfrac{{{tex(a * _X**3)}}}{{{tex(b * _X**2 + c * _Y**2)}}}$",
                lambda px, py: (a * px**3) / (b * px**2 + c * py**2),
                "concept",
                rf"Since $0 \le \frac{{x^2}}{{{tex(b*_X**2+c*_Y**2)}}} \le \frac{{1}}{{{b}}}$, this is squeezed to $0$ by $\frac{{{a}}}{{{b}}}|x|$.",
            ),
            (
                rf"${fn_name}(x,y) = \dfrac{{{tex(a * _X**4 * _Y)}}}{{{tex(b * _X**4 + c * _Y**4)}}}$",
                lambda px, py: (a * px**4 * py) / (b * px**4 + c * py**4),
                "concept",
                rf"Since $0 \le \frac{{x^4}}{{{tex(b*_X**4+c*_Y**4)}}} \le \frac{{1}}{{{b}}}$, this is squeezed to $0$ by $\frac{{{a}}}{{{b}}}|y|$.",
            ),
        ]
        stem = rf"For which of the following functions does $\lim_{{(x,y)\to(0,0)}} {fn_name}(x,y)$ FAIL to exist?"
        sol = [
            ans_sol,
            r"In each of the other four functions, the numerator has strictly higher weighted degree than the denominator, so the Squeeze Theorem forces the limit to be $0$.",
            rf"Therefore the limit fails to exist only for {ans_tex}.",
        ]

    all_fns = [ans_fn] + [d[1] for d in d_specs]
    distractors = [(d[0], d[2], d[3]) for d in d_specs]

    def check():
        out = []
        with mp.workdps(40):
            e1, e2 = mp.mpf("1e-5"), mp.mpf("1e-6")
            thetas = [mp.mpf(t) for t in (0.3, 1.0, 2.1, 3.8)]
            pts1 = [(e1, mp.mpf(0)), (mp.mpf(0), e1), (e1, e1), (e1, 2 * e1), (e1, e1**2), (e1, e1**3), (e1**2, e1)] + [
                (e1 * mp.cos(th), e1 * mp.sin(th)) for th in thetas
            ]
            pts2 = [(e2, mp.mpf(0)), (mp.mpf(0), e2), (e2, e2), (e2, 2 * e2), (e2, e2**2), (e2, e2**3), (e2**2, e2)] + [
                (e2 * mp.cos(th), e2 * mp.sin(th)) for th in thetas
            ]
            for fn in all_fns:
                v1 = [fn(px, py) for px, py in pts1]
                v2 = [fn(px, py) for px, py in pts2]
                exists = (
                    (max(v1) - min(v1) < mp.mpf("1e-3"))
                    and (max(v2) - min(v2) < mp.mpf("1e-4"))
                    and (abs(v1[0] - v2[0]) < mp.mpf("1e-3"))
                )
                out.append(exists if ask_exists else (not exists))
        return out

    return Q(
        stem=stem,
        answer=ans_tex,
        distractors=distractors,
        solution=sol,
        idea=r"Compare the weighted degrees of numerator and denominator: balanced paths like $y=x^k$ break limits, while extra powers of $x$ or $y$ squeeze them to $0$.",
        hints=[
            r"Look for a curve $y = x$, $y = x^2$, or $y = x^3$ that makes both terms in the denominator have the same power of $x$.",
            r"If a fraction $x^{2m}/(bx^{2m}+cy^{2n})$ is bounded by $1/b$, see whether an extra vanishing factor remains.",
        ],
        check=check,
    )


@family("pd_functions.continuity_repair_value", ["continuity-2d", "limits-2d"], 2, "compute", 90, "Value making a piecewise function continuous")
def continuity_repair_value(rng):
    variant = rng.choice([0, 1])
    if variant == 0:
        while True:
            a = rng.randint(1, 4)
            k = rng.randint(2, 4)
            b = nz(rng, -5, 5)
            p = rng.randint(2, 4)
            if a * k + b == 0:
                continue
            ans = sp.Rational(a * k + b, p)
            wrong = [
                sp.Rational(a + b, p),
                sp.Rational(a * k, p),
                sp.Rational(b, p),
                sp.Integer(a * k + b),
            ]
            if len({sp.nsimplify(w) for w in [ans, *wrong]}) == 5:
                break
        a_str = "" if a == 1 else str(a)
        b_part = rf"{'+' if b > 0 else '-'} {_cf(abs(b))}(x^2 + y^2)"
        branch_tex = rf"\dfrac{{{a_str}\sin({k}(x^2 + y^2)) {b_part}}}{{{p}(x^2 + y^2)}}"
        f_mp = lambda px, py: (a * mp.sin(k * (px**2 + py**2)) + b * (px**2 + py**2)) / (p * (px**2 + py**2))
        distractors = [
            (wrong[0], "formula", rf"The inner factor ${k}$ in $\sin({k}(x^2+y^2))$ was omitted when taking the limit."),
            (wrong[1], "misread", rf"The term ${_cf(b)}(x^2+y^2)$ in the numerator was forgotten."),
            (wrong[2], "concept", rf"The term $\frac{{{a_str}\sin({k}r^2)}}{{{p}r^2}}$ approaches $\frac{{{a*k}}}{{{p}}}$, not $0$."),
            (wrong[3], "calculation", rf"The denominator factor ${p}$ was omitted."),
        ]
        sol = [
            r"For $f$ to be continuous at $(0,0)$, we need $c = \lim_{(x,y)\to(0,0)} f(x,y)$.",
            rf"Let $u = x^2 + y^2 \to 0^+$. Then $f(x,y) = \dfrac{{{a}}}{{{p}}}\cdot\dfrac{{\sin({k}u)}}{{u}} + \dfrac{{{b}}}{{{p}}}$.",
            rf"Using $\lim_{{u\to 0^+}}\dfrac{{\sin({k}u)}}{{u}} = {k}$, we get $c = \dfrac{{{a}({k}) + ({b})}}{{{p}}} = {tex(ans)}$.",
        ]
    else:
        while True:
            a = nz(rng, -4, 4)
            k = rng.randint(2, 4)
            b = nz(rng, -5, 5)
            p = rng.randint(2, 4)
            ans = sp.Rational(a * k, p)
            wrong = [
                sp.Rational(a * k + b, p),
                sp.Rational(a, p),
                sp.Integer(0),
                sp.Integer(a * k),
            ]
            if len({sp.nsimplify(w) for w in [ans, *wrong]}) == 5:
                break
        a_str = "" if a == 1 else ("-" if a == -1 else str(a))
        b_part = rf"+ {tex(b * _X**3)}" if b > 0 else rf"- {tex(abs(b) * _X**3)}"
        branch_tex = rf"\dfrac{{{a_str}(e^{{{k}(x^2 + y^2)}} - 1) {b_part}}}{{{p}(x^2 + y^2)}}"
        f_mp = lambda px, py: (a * mp.expm1(k * (px**2 + py**2)) + b * px**3) / (p * (px**2 + py**2))
        distractors = [
            (wrong[0], "algebra", rf"The cubic term ${tex(b * _X**3)}$ divided by ${p}(x^2+y^2)$ approaches $0$, not $\frac{{{b}}}{{{p}}}$."),
            (wrong[1], "formula", rf"The exponent factor ${k}$ from $\lim_{{u\to 0}}\frac{{e^{{{k}u}}-1}}{{u}} = {k}$ was omitted."),
            (wrong[2], "concept", r"An indeterminate $0/0$ ratio does not automatically approach $0$."),
            (wrong[3], "calculation", rf"The denominator factor ${p}$ was omitted."),
        ]
        sol = [
            r"Continuity at $(0,0)$ requires $c = \lim_{(x,y)\to(0,0)} f(x,y)$.",
            rf"Set $x = r\cos\theta$, $y = r\sin\theta$ ($r > 0$): $f(r\cos\theta, r\sin\theta) = \dfrac{{{a_str}(e^{{{k}r^2}} - 1)}}{{{p}r^2}} + \dfrac{{{b}}}{{{p}}} r\cos^3\theta$.",
            rf"As $r \to 0^+$, $\dfrac{{e^{{{k}r^2}} - 1}}{{r^2}} \to {k}$ and $\left|\dfrac{{{b}}}{{{p}}} r\cos^3\theta\right| \le \dfrac{{{abs(b)}}}{{{p}}} r \to 0$, so $c = {tex(ans)}$.",
        ]

    check_val = _polar_limit_mp(f_mp, thetas=(0.3, 1.2, 2.5, 4.1))
    return Q(
        stem=(
            rf"Let $f(x,y) = \begin{{cases}} {branch_tex}, & (x,y) \ne (0,0), \\ c, & (x,y) = (0,0). \end{{cases}}$ "
            r"Find the value of $c$ that makes $f$ continuous at $(0,0)$."
        ),
        answer=ans,
        distractors=distractors,
        solution=sol,
        idea=r"A piecewise function is continuous at a point $(a,b)$ precisely when its assigned value $f(a,b)$ equals $\lim_{(x,y)\to(a,b)} f(x,y)$.",
        hints=[
            r"Continuity at $(0,0)$ requires $c = \lim_{(x,y)\to(0,0)} f(x,y)$.",
            r"Split the fraction into two terms and convert to $r^2 = x^2 + y^2$ (or polar coordinates).",
        ],
        check=check_val,
    )


@family("pd_functions.continuity_set", ["continuity-2d", "domains-levels"], 1, "region", 75, "Largest set where a function is continuous")
def continuity_set(rng):
    template = rng.choice([0, 1, 2])
    if template == 0:
        a = nz(rng, -4, 4)
        b = nz(rng, -4, 4)
        R = rng.choice([2, 3, 4, 5])
        R2 = R * R
        num_expr = a * _X + b * _Y
        f_expr = num_expr / (_X**2 + _Y**2 - R2)
        f_tex = rf"\dfrac{{{tex(num_expr)}}}{{x^2 + y^2 - {R2}}}"
        opts = [
            rf"$\{{(x,y) : x^2 + y^2 \ne {R2}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 > {R2}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 \ne {R}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 < {R2}\}}$",
            rf"$\{{(x,y) : {tex(num_expr)} \ne 0\}}$",
        ]
        preds = [
            lambda px, py: sp.simplify(px**2 + py**2 - R2) != 0,
            lambda px, py: bool(sp.simplify(px**2 + py**2 - R2) > 0),
            lambda px, py: sp.simplify(px**2 + py**2 - R) != 0,
            lambda px, py: bool(sp.simplify(px**2 + py**2 - R2) < 0),
            lambda px, py: sp.simplify(a * px + b * py) != 0,
        ]
        test_pts = [
            (sp.Integer(0), sp.Integer(0)),
            (sp.Integer(R), sp.Integer(0)),
            (sp.Integer(R + 1), sp.Integer(0)),
            (sp.sqrt(R), sp.Integer(0)),
        ]
        distractors = [
            (opts[1], "concept", r"A rational function only requires a nonzero denominator, not a positive one."),
            (opts[2], "algebra", rf"The denominator $x^2+y^2-{R2}$ vanishes on $x^2+y^2={R2}$, not $x^2+y^2={R}$."),
            (opts[3], "sign", rf"Points outside the circle $x^2+y^2={R2}$ also have a nonzero denominator."),
            (opts[4], "misread", r"Continuity of a rational function fails where the denominator vanishes, not the numerator."),
        ]
        sol = [
            r"Because $f$ is a rational function, it is continuous at every point where its denominator is nonzero.",
            rf"Setting $x^2 + y^2 - {R2} \ne 0$ gives the continuity set {opts[0]}.",
        ]
        def eval_ok(px, py):
            try:
                v = complex(sp.N(f_expr.subs({_X: px, _Y: py}), 20))
                return abs(v.imag) < 1e-9 and math.isfinite(v.real)
            except (TypeError, ValueError, ZeroDivisionError):
                return False
    elif template == 1:
        m = rng.randint(1, 3)
        c = nz(rng, -3, 3)
        arg_expr = _Y - m * _X**2 - c
        rhs_expr = m * _X**2 + c
        wrong_rhs = m * _X**2 - c
        f_tex = rf"\ln({tex(arg_expr)})"
        opts = [
            rf"$\{{(x,y) : y > {tex(rhs_expr)}\}}$",
            rf"$\{{(x,y) : y \ge {tex(rhs_expr)}\}}$",
            rf"$\{{(x,y) : y \ne {tex(rhs_expr)}\}}$",
            rf"$\{{(x,y) : y < {tex(rhs_expr)}\}}$",
            rf"$\{{(x,y) : y > {tex(wrong_rhs)}\}}$",
        ]
        preds = [
            lambda px, py: py > m * px * px + c,
            lambda px, py: py >= m * px * px + c,
            lambda px, py: py != m * px * px + c,
            lambda px, py: py < m * px * px + c,
            lambda px, py: py > m * px * px - c,
        ]
        test_pts = [
            (0.0, float(abs(c) + 2)),
            (0.0, float(c)),
            (0.0, float(-abs(c) - 2)),
            (0.0, 0.0),
            (1.0, float(m + c + 1)),
        ]
        distractors = [
            (opts[1], "concept", r"The natural logarithm is undefined at $0$, so the boundary parabola must be excluded."),
            (opts[2], "concept", r"The natural logarithm requires a strictly positive input, not merely a nonzero one."),
            (opts[3], "sign", rf"The inequality ${tex(arg_expr)} > 0$ was reversed."),
            (opts[4], "sign", rf"The constant ${c}$ kept the wrong sign when moved to the right-hand side."),
        ]
        sol = [
            rf"The composition of $\ln u$ (continuous on $u > 0$) with the polynomial ${tex(arg_expr)}$ is continuous wherever ${tex(arg_expr)} > 0$.",
            rf"Solving for $y$ yields the continuity set {opts[0]}.",
        ]

        def eval_ok(px, py):
            try:
                return math.isfinite(math.log(py - m * px * px - c))
            except (ValueError, ZeroDivisionError):
                return False
    else:
        a = nz(rng, -3, 3)
        b = nz(rng, -3, 3)
        R = rng.choice([2, 3, 4, 5])
        R2 = R * R
        lin_expr = a * _X + b * _Y
        f_tex = rf"\dfrac{{\arctan({tex(lin_expr)})}}{{\sqrt{{x^2 + y^2 - {R2}}}}}"
        opts = [
            rf"$\{{(x,y) : x^2 + y^2 > {R2}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 \ge {R2}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 \ne {R2}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 < {R2}\}}$",
            rf"$\{{(x,y) : x^2 + y^2 > {R}\}}$",
        ]
        preds = [
            lambda px, py: px * px + py * py > R2,
            lambda px, py: px * px + py * py >= R2,
            lambda px, py: px * px + py * py != R2,
            lambda px, py: px * px + py * py < R2,
            lambda px, py: px * px + py * py > R,
        ]
        test_pts = [
            (0.0, 0.0),
            (float(R), 0.0),
            (float(R + 1), 0.0),
            (R - 0.5, 0.0),
        ]
        distractors = [
            (opts[1], "concept", rf"Because the square root is in the denominator, $x^2+y^2={R2}$ causes division by zero."),
            (opts[2], "concept", rf"For a real square root, $x^2+y^2-{R2}$ must be strictly positive, not merely nonzero."),
            (opts[3], "sign", rf"Inside the circle $x^2+y^2<{R2}$, the radicand $x^2+y^2-{R2}$ is negative."),
            (opts[4], "algebra", rf"The radicand vanishes on $x^2+y^2={R2}$, not on $x^2+y^2={R}$."),
        ]
        sol = [
            rf"The numerator $\arctan({tex(lin_expr)})$ is continuous on all of $\mathbb{{R}}^2$.",
            rf"The denominator $\sqrt{{x^2+y^2-{R2}}}$ is real, continuous, and nonzero precisely when $x^2 + y^2 > {R2}$.",
            rf"Thus $f$ is continuous on {opts[0]}.",
        ]

        def eval_ok(px, py):
            try:
                return math.isfinite(math.atan(a * px + b * py) / math.sqrt(px * px + py * py - R2))
            except (ValueError, ZeroDivisionError):
                return False

    def check():
        actual = [eval_ok(px, py) for px, py in test_pts]
        return [all(pred(px, py) == act for (px, py), act in zip(test_pts, actual)) for pred in preds]

    return Q(
        stem=rf"What is the largest subset of $\mathbb{{R}}^2$ on which $f(x,y) = {f_tex}$ is continuous?",
        answer=opts[0],
        distractors=distractors,
        solution=sol,
        idea=r"Sums, products, quotients, and compositions of elementary functions are continuous at every point in their natural domains.",
        hints=[
            r"Elementary functions and their compositions are continuous wherever they are defined.",
            r"Check for division by zero, nonpositive logarithm arguments, or negative radicands.",
        ],
        check=check,
    )


@family("pd_functions.continuity_repairable_or_not", ["continuity-2d", "limits-2d"], 3, "invalid-use", 90, "Can a discontinuity at the origin be repaired?")
def continuity_repairable_or_not(rng):
    repairable = rng.choice([False, True])
    if not repairable:
        while True:
            a = nz(rng, -5, 5)
            b = nz(rng, -5, 5)
            if a != b and a + b != 0:
                break
        avg = sp.Rational(a + b, 2)
        f_tex = rf"\dfrac{{{tex(a * _X**2 + b * _Y**2)}}}{{x^2 + y^2}}"
        g_mp = lambda px, py: (a * px**2 + b * py**2) / (px**2 + py**2)
        opts = [
            r"No value of $c$ makes $f$ continuous at $(0,0)$, because $\lim_{(x,y)\to(0,0)} f(x,y)$ does not exist.",
            rf"Yes, $c = {tex(a)}$ makes $f$ continuous at $(0,0)$.",
            rf"Yes, $c = {tex(b)}$ makes $f$ continuous at $(0,0)$.",
            rf"Yes, $c = {tex(avg)}$ makes $f$ continuous at $(0,0)$.",
            r"Yes, $c = 0$ makes $f$ continuous at $(0,0)$.",
        ]
        targets = [None, a, b, avg, sp.Integer(0)]
        distractors = [
            (opts[1], "concept", rf"This matches only the limit along the $x$-axis $y=0$, not along $x=0$ where the limit is ${b}$."),
            (opts[2], "concept", rf"This matches only the limit along the $y$-axis $x=0$, not along $y=0$ where the limit is ${a}$."),
            (opts[3], "concept", r"This is only the limit along the diagonal $y=x$, not a two-variable limit."),
            (opts[4], "concept", r"An indeterminate $0/0$ expression does not have limit $0$; here the limit fails to exist."),
        ]
        sol = [
            rf"Along the $x$-axis ($y=0, x\ne 0$), $f(x,0) = {a} \to {a}$.",
            rf"Along the $y$-axis ($x=0, y\ne 0$), $f(0,y) = {b} \to {b}$.",
            rf"Since ${a} \ne {b}$, $\lim_{{(x,y)\to(0,0)}} f(x,y)$ does not exist, so no choice of $c$ makes $f$ continuous at $(0,0)$.",
        ]
    else:
        while True:
            a = nz(rng, -5, 5)
            b = nz(rng, -5, 5)
            if b != a and b != -a:
                break
        f_tex = rf"\dfrac{{{tex(a * _X**2 + a * _Y**2 + b * _X**2 * _Y)}}}{{x^2 + y^2}}"
        g_mp = lambda px, py: (a * px**2 + a * py**2 + b * px**2 * py) / (px**2 + py**2)
        opts = [
            rf"Yes, $c = {tex(a)}$ makes $f$ continuous at $(0,0)$.",
            r"No value of $c$ makes $f$ continuous at $(0,0)$, because $\lim_{(x,y)\to(0,0)} f(x,y)$ does not exist.",
            rf"Yes, $c = {tex(a + b)}$ makes $f$ continuous at $(0,0)$.",
            rf"Yes, $c = {tex(2 * a)}$ makes $f$ continuous at $(0,0)$.",
            r"Yes, $c = 0$ makes $f$ continuous at $(0,0)$.",
        ]
        targets = [a, None, a + b, 2 * a, sp.Integer(0)]
        distractors = [
            (opts[1], "concept", rf"In polar coordinates $f(r\cos\theta,r\sin\theta) = {a} + ({b})r\cos^2\theta\sin\theta \to {a}$ uniformly, so the limit exists."),
            (opts[2], "algebra", rf"The cubic term ${tex(b*_X**2*_Y)}$ divided by $x^2+y^2$ approaches $0$, not ${b}$."),
            (opts[3], "algebra", rf"Factoring ${a}$ from ${tex(a*_X**2 + a*_Y**2)}$ leaves ${a}(x^2+y^2)/(x^2+y^2) = {a}$, not ${2*a}$."),
            (opts[4], "concept", rf"Only the cubic term vanishes; the quadratic part approaches ${a} \ne 0$."),
        ]
        sol = [
            rf"Rewrite for $(x,y) \ne (0,0)$: $f(x,y) = {a} + \dfrac{{{tex(b * _X**2 * _Y)}}}{{x^2 + y^2}}$.",
            rf"In polar coordinates, $\left|\dfrac{{{b}r^3\cos^2\theta\sin\theta}}{{r^2}}\right| \le {abs(b)} r \to 0$ uniformly in $\theta$, so $\lim_{{(x,y)\to(0,0)}} f(x,y) = {a}$.",
            rf"Setting $c = {a}$ makes $f$ continuous at $(0,0)$.",
        ]

    def check():
        with mp.workdps(35):
            r1, r2 = mp.mpf("1e-10"), mp.mpf("1e-9")
            thetas = [2 * mp.pi * k / 12 for k in range(12)]
            v1 = [g_mp(r1 * mp.cos(th), r1 * mp.sin(th)) for th in thetas]
            v2 = [g_mp(r2 * mp.cos(th), r2 * mp.sin(th)) for th in thetas]
            avg1, avg2 = sum(v1) / len(v1), sum(v2) / len(v2)
            exists = (max(v1) - min(v1) < mp.mpf("1e-6")) and (abs(avg1 - avg2) < mp.mpf("1e-6"))
            return [
                (not exists) if t is None else (exists and abs(avg1 - mp.mpf(float(t))) < mp.mpf("1e-6"))
                for t in targets
            ]

    return Q(
        stem=(
            rf"Let $f(x,y) = \begin{{cases}} {f_tex}, & (x,y) \ne (0,0), \\ c, & (x,y) = (0,0). \end{{cases}}$ "
            r"Can a real number $c$ be chosen to make $f$ continuous at $(0,0)$?"
        ),
        answer=opts[0],
        distractors=distractors,
        solution=sol,
        idea=r"A point discontinuity can be repaired by defining $f(0,0)=c$ if and only if the two-variable limit at $(0,0)$ exists.",
        hints=[
            r"First decide whether $\lim_{(x,y)\to(0,0)} f(x,y)$ exists at all.",
            r"Compare the limits along the $x$-axis and $y$-axis; if they agree, check polar coordinates for a uniform bound.",
        ],
        check=check,
    )


@family("pd_functions.continuity_two_params", ["continuity-2d", "limits-2d"], 4, "reverse", 120, "Two parameters making a function continuous")
def continuity_two_params(rng):
    while True:
        m = rng.randint(1, 4)
        n = rng.randint(2, 4)
        if m == n:
            continue
        q = nz(rng, -4, 4)
        p = nz(rng, -5, 5)
        k = q * m
        a_ans = q * n
        b_ans = q
        ans = sp.Tuple(sp.Integer(a_ans), sp.Integer(b_ans))
        wrong = [
            sp.Tuple(sp.Integer(k), sp.Integer(b_ans)),
            sp.Tuple(sp.Integer(a_ans), sp.Integer(b_ans + p)),
            sp.Tuple(sp.Rational(k * m, n), sp.Integer(b_ans)),
            sp.Tuple(sp.Integer(b_ans), sp.Integer(a_ans)),
        ]
        if len({ans, *wrong}) == 5:
            break

    cubic_choice = rng.choice([0, 1])
    cubic_expr = p * _X**3 if cubic_choice == 0 else p * _X**2 * _Y
    cubic_str = rf"+ {tex(cubic_expr)}" if p > 0 else rf"- {tex(-cubic_expr)}"
    kx2_tex = tex(k * _X**2)
    den_tex = tex(m * _X**2 + n * _Y**2)

    # Independent check: match leading polar ratio at oblique angles pi/6 and pi/3.
    a_s, b_s = sp.symbols("a_s b_s")
    sol_check = sp.solve(
        [sp.Eq((3 * k + a_s) / (3 * m + n), b_s), sp.Eq((k + 3 * a_s) / (m + 3 * n), b_s)],
        (a_s, b_s),
    )
    check_val = sp.Tuple(sol_check[a_s], sol_check[b_s])

    return Q(
        stem=(
            rf"Let $f(x,y) = \begin{{cases}} \dfrac{{{kx2_tex} + a y^2 {cubic_str}}}{{{den_tex}}}, & (x,y) \ne (0,0), \\ b, & (x,y) = (0,0). \end{{cases}}$ "
            r"Find the ordered pair $(a, b)$ of real constants that makes $f$ continuous at $(0,0)$."
        ),
        answer=ans,
        distractors=[
            (wrong[0], "concept", rf"This sets $a = {k}$ instead of matching the ratio $a/{n} = {k}/{m}$."),
            (wrong[1], "algebra", rf"The cubic term ${tex(cubic_expr)}$ vanishes faster than ${den_tex}$ and adds $0$, not ${p}$, to $b$."),
            (wrong[2], "algebra", rf"The ratio condition $a/{n} = {k}/{m}$ was inverted to $a/{m} = {k}/{n}$."),
            (wrong[3], "misread", r"The values of $a$ and $b$ were swapped in the ordered pair $(a,b)$."),
        ],
        solution=[
            rf"Along $y = 0$ ($x \ne 0$), $f(x,0) = \dfrac{{{kx2_tex} {cubic_str if cubic_choice == 0 else ''}}}{{{tex(m * _X**2)}}} \to \dfrac{{{k}}}{{{m}}} = {b_ans}$.",
            rf"Along $x = 0$ ($y \ne 0$), $f(0,y) = \dfrac{{a y^2}}{{{tex(n * _Y**2)}}} = \dfrac{{a}}{{{n}}}$. For the limit to exist, $\dfrac{{a}}{{{n}}} = {b_ans}$, so $a = {a_ans}$.",
            rf"With $a = {a_ans}$, $f(x,y) = {b_ans} + \dfrac{{{tex(cubic_expr)}}}{{{den_tex}}}$. Since ${den_tex} \ge {min(m, n)}(x^2+y^2)$, the remainder is $O(r) \to 0$ uniformly, giving $b = {b_ans}$ and $(a, b) = {tex(ans)}$.",
        ],
        idea=r"Matching path limits finds candidate parameter values, and a polar squeeze confirms that the full two-variable limit truly exists.",
        hints=[
            r"Evaluate the limit along $y=0$ and along $x=0$; for continuity, both must equal $b$.",
            r"After finding $a$, factor the quadratic part of the numerator and check that the cubic remainder goes to $0$.",
        ],
        check=check_val,
    )


@family("pd_functions.continuity_implications", ["continuity-2d", "limits-2d"], 5, "theorem-choice", 105, "Separate continuity and consequences of continuity")
def continuity_implications(rng):
    scenario = rng.choice([0, 1])
    x0 = rng.randint(-3, 3)
    y0 = rng.randint(-3, 3)
    pt = rf"({x0}, {y0})"
    u_tex = tex(_X - x0)
    v_tex = tex(_Y - y0)
    u_fac = "x" if x0 == 0 else rf"({u_tex})"
    v_fac = "y" if y0 == 0 else rf"({v_tex})"
    u_sq = "x^2" if x0 == 0 else rf"({u_tex})^2"
    v_sq = "y^2" if y0 == 0 else rf"({v_tex})^2"
    xt_tex = tex(x0 + _T)
    yt_tex = tex(y0 + _T)

    if scenario == 0:
        stem = (
            rf"Suppose $f:\mathbb{{R}}^2 \to \mathbb{{R}}$ is separately continuous: for every fixed $y$, $x \mapsto f(x,y)$ is continuous on $\mathbb{{R}}$, "
            rf"and for every fixed $x$, $y \mapsto f(x,y)$ is continuous on $\mathbb{{R}}$. Which statement about $f$ at ${pt}$ must be true?"
        )
        opts = [
            rf"Both $\lim_{{x\to {x0}}} f(x, {y0})$ and $\lim_{{y\to {y0}}} f({x0}, y)$ exist and equal $f{pt}$, though $f$ need not be continuous at ${pt}$.",
            rf"The function $f$ must be continuous at ${pt}$ as a function of two variables.",
            rf"The two-variable limit $\lim_{{(x,y)\to{pt}}} f(x,y)$ must exist, though it might differ from $f{pt}$.",
            rf"The diagonal restriction $g(t) = f({xt_tex}, {yt_tex})$ must be continuous at $t = 0$.",
            rf"The function $f$ must be bounded on every disk centered at ${pt}$.",
        ]
        distractors = [
            (opts[1], "concept", rf"Separate continuity does not imply two-variable continuity; consider $\frac{{{u_fac}{v_fac}}}{{{u_sq}+{v_sq}}}$ with value $0$ at ${pt}$."),
            (opts[2], "concept", r"Separate continuity does not even guarantee that the two-variable limit exists."),
            (opts[3], "concept", r"Separate continuity controls only horizontal and vertical lines, not diagonal paths."),
            (opts[4], "concept", rf"A separately continuous function can be unbounded near ${pt}$, such as $\frac{{{u_fac}{v_fac}}}{{({u_sq}+{v_sq})^2}}$ with value $0$ at ${pt}$."),
        ]
        sol = [
            rf"Fixing $y = {y0}$ gives a continuous one-variable function $x \mapsto f(x,{y0})$, so $\lim_{{x\to {x0}}} f(x,{y0}) = f{pt}$, and similarly $\lim_{{y\to {y0}}} f({x0},y) = f{pt}$.",
            rf"However, $f(x,y) = \dfrac{{{u_fac}{v_fac}}}{{{u_sq} + {v_sq}}}$ for $(x,y)\ne{pt}$ and $f{pt}=0$ is separately continuous yet has limit $\frac{{1}}{{2}} \ne 0$ along ${v_tex} = {u_tex}$.",
            opts[0],
        ]
        idea = r"Continuity in each variable separately guarantees horizontal and vertical limits match $f(x_0,y_0)$, but does not guarantee two-variable continuity."

        def check():
            f1 = lambda px, py: (px - x0) + (py - y0)
            f2 = lambda px, py: 0.0 if (px == x0 and py == y0) else ((px - x0) * (py - y0)) / ((px - x0) ** 2 + (py - y0) ** 2)
            f3 = lambda px, py: 0.0 if (px == x0 and py == y0) else ((px - x0) * (py - y0)) / (((px - x0) ** 2 + (py - y0) ** 2) ** 2)
            fns = [f1, f2, f3]
            e = 1e-6

            def axial_ok(fn):
                v0 = fn(x0, y0)
                return all(abs(fn(x0 + dx, y0 + dy) - v0) < 1e-4 for dx, dy in ((e, 0), (-e, 0), (0, e), (0, -e)))

            def diag_ok(fn):
                return abs(fn(x0 + e, y0 + e) - fn(x0, y0)) < 1e-4

            def lim2d_ok(fn):
                vals = [fn(x0 + dx, y0 + dy) for dx, dy in ((e, 0), (0, e), (e, e), (e, 2 * e))]
                return max(vals) - min(vals) < 1e-4

            def joint_ok(fn):
                return lim2d_ok(fn) and diag_ok(fn)

            def bounded_ok(fn):
                return max(abs(fn(x0 + r, y0 + r)) for r in (1e-1, 1e-2, 1e-3, 1e-4)) < 1e3

            return [
                all(axial_ok(fn) for fn in fns) and (not all(joint_ok(fn) for fn in fns)),
                all(joint_ok(fn) for fn in fns),
                all(lim2d_ok(fn) for fn in fns),
                all(diag_ok(fn) for fn in fns),
                all(bounded_ok(fn) for fn in fns),
            ]
    else:
        stem = rf"Suppose $f:\mathbb{{R}}^2 \to \mathbb{{R}}$ is continuous at ${pt}$. Which statement must be true?"
        opts = [
            rf"For every continuous curve $\mathbf{{r}}(t) = \langle x(t), y(t)\rangle$ with $\mathbf{{r}}(0) = {pt}$, $\lim_{{t\to 0}} f(x(t), y(t)) = f{pt}$.",
            rf"Both first-order partial derivatives $f_x{pt}$ and $f_y{pt}$ must exist.",
            rf"There must exist an open disk centered at ${pt}$ on which $f$ is continuous at every point.",
            rf"If $f{pt} = 0$, then $f(x,y) = 0$ along at least one straight line through ${pt}$.",
            rf"The reciprocal function $h(x,y) = \frac{{1}}{{f(x,y)}}$ must also be continuous at ${pt}$.",
        ]
        distractors = [
            (opts[1], "concept", rf"Continuity does not imply partial derivatives exist, as shown by $f(x,y) = \sqrt{{{u_sq}+{v_sq}}}$."),
            (opts[2], "concept", rf"Let $f(x,y) = {u_sq}+{v_sq}$ when $x$ is rational and $f(x,y) = -({u_sq}+{v_sq})$ when $x$ is irrational. This $f$ is continuous at ${pt}$ and at no other point."),
            (opts[3], "concept", rf"For instance, $f(x,y) = {u_sq} + {v_sq}$ is continuous and equals $0$ only at the single point ${pt}$."),
            (opts[4], "theorem", rf"Continuity of $1/f$ at ${pt}$ requires the extra assumption $f{pt} \ne 0$."),
        ]
        sol = [
            rf"Because $\mathbf{{r}}(t)$ is continuous at $t=0$ with $\mathbf{{r}}(0)={pt}$ and $f$ is continuous at ${pt}$, their composition $t \mapsto f(\mathbf{{r}}(t))$ is continuous at $t=0$.",
            rf"Counterexamples rule out the other claims: $\sqrt{{{u_sq}+{v_sq}}}$ has no partials at ${pt}$, and ${u_sq}+{v_sq}$ vanishes only at ${pt}$ (breaking both the zero-line and reciprocal claims). The function equal to ${u_sq}+{v_sq}$ for rational $x$ and $-({u_sq}+{v_sq})$ for irrational $x$ is continuous only at ${pt}$, which rules out the disk claim.",
            opts[0],
        ]
        idea = r"Continuity at a point forces agreement along every continuous curve through that point, but does not imply differentiability, nonzero value, or continuity nearby."

        def check():
            g1 = lambda px, py: math.hypot(px - x0, py - y0)
            g2 = lambda px, py: (px - x0) ** 2 + (py - y0) ** 2
            g3 = lambda px, py: ((px - x0) ** 2 + (py - y0) ** 2) * (1.0 if int(round((px - x0) * 1e6)) % 2 == 0 else -1.0)
            gs = [g1, g2, g3]
            h = 1e-6

            def curves_ok(fn):
                v0 = fn(x0, y0)
                return all(abs(fn(x0 + dx, y0 + dy) - v0) < 1e-4 for dx, dy in ((h, h), (h, h * h), (h * h, -h)))

            def partials_ok(fn):
                v0 = fn(x0, y0)
                r_diff = (fn(x0 + h, y0) - v0) / h
                l_diff = (fn(x0 - h, y0) - v0) / (-h)
                return abs(r_diff - l_diff) < 1e-3

            def disk_cont_ok(fn):
                return any(abs(fn(x0 + r + h, y0) - fn(x0 + r, y0)) < 0.1 * r * r for r in (0.1, 0.01))

            def zero_line_ok(fn):
                if fn(x0, y0) != 0.0:
                    return True
                return any(abs(fn(x0 + 0.1 * math.cos(2 * math.pi * k / 16), y0 + 0.1 * math.sin(2 * math.pi * k / 16))) < 1e-6 for k in range(16))

            def recip_ok(fn):
                return fn(x0, y0) != 0.0

            return [
                all(curves_ok(g) for g in gs),
                all(partials_ok(g) for g in gs),
                all(disk_cont_ok(g) for g in gs),
                all(zero_line_ok(g) for g in gs),
                all(recip_ok(g) for g in gs),
            ]

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=distractors,
        solution=sol,
        idea=idea,
        hints=[
            r"Test each candidate conclusion against standard counterexamples like $\frac{uv}{u^2+v^2}$, $\sqrt{u^2+v^2}$, or $u^2+v^2$.",
            r"Check whether every hypothesis needed for a theorem (such as a nonzero denominator) is actually stated.",
        ],
        check=check,
    )
