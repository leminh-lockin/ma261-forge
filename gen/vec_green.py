"""Question families for Green's theorem: circulation form, flux form and area (Briggs 17.4)."""
import mpmath
import sympy as sp
from scipy.integrate import quad
from gen.core import Q, family, nz, tex, vec

x, y, t = sp.symbols("x y t", real=True)
PI = sp.pi


# ---------------------------------------------------------------------------
# Helpers. The checks integrate directly along the curve, so they never use Green's theorem.
# ---------------------------------------------------------------------------
def _line(F, pieces, flux=False):
    """Numeric integral of F.T ds (or F.n ds, n to the right of the direction of travel) along the pieces."""
    total = 0.0
    for px, py, t0, t1 in pieces:
        f, g = (sp.sympify(c).subs({x: px, y: py}, simultaneous=True) for c in F)
        dx, dy = sp.diff(px, t), sp.diff(py, t)
        fn = sp.lambdify(t, f * dy - g * dx if flux else f * dx + g * dy, "math")
        total += quad(fn, float(t0), float(t1), epsabs=1e-10, epsrel=1e-10, limit=200)[0]
    return total


def _poly(*pts):
    """Closed polygon through the points in the given order."""
    return [(sp.sympify(p[0] + (q[0] - p[0]) * t), sp.sympify(p[1] + (q[1] - p[1]) * t), 0, 1)
            for p, q in zip(pts, pts[1:] + pts[:1])]


def _ellipse(a, b, h=0, k=0):
    """Counterclockwise ellipse with centre (h, k) and semi-axes a, b."""
    return [(h + a * sp.cos(t), k + b * sp.sin(t), 0, 2 * PI)]


def _distinct(vals):
    nums = [float(sp.N(v)) for v in vals]
    return all(abs(p - q) > 1e-6 for i, p in enumerate(nums) for q in nums[:i])


def _curl(F):
    return sp.expand(sp.diff(F[1], x) - sp.diff(F[0], y))


def _div(F):
    return sp.expand(sp.diff(F[0], x) + sp.diff(F[1], y))


def _form(f, g):
    """LaTeX for f dx + g dy with one-term coefficients."""
    s = tex(g)
    return tex(f) + r"\,dx" + (s if s.startswith("-") else "+" + s) + r"\,dy"


def _signed(e):
    """LaTeX for a term that follows another term."""
    s = tex(e)
    return s if s.startswith("-") else "+" + s


# ---------------------------------------------------------------------------
# 1. circulation, constant integrand
# ---------------------------------------------------------------------------
@family("vec_green.constant_curl", ["greens-circulation"], 1, "compute", 75, "Circulation when the integrand is constant")
def constant_curl(rng):
    while True:
        a, b, p, q = nz(rng, -4, 4), nz(rng, -4, 5), nz(rng, -3, 3), nz(rng, -3, 3)
        shape = rng.choice(["rect", "tri", "circle"])
        if shape == "rect":
            m, n = rng.randint(2, 5), rng.randint(2, 5)
            area, per = sp.Integer(m * n), sp.Integer(2 * (m + n))
            where = rf"the boundary of the rectangle $0\le x\le {m}$, $0\le y\le {n}$"
            curve = _poly((0, 0), (m, 0), (m, n), (0, n))
            atext = rf"${m}\cdot {n}={area}$"
        elif shape == "tri":
            m, n, h = rng.choice([(3, 4, 5), (4, 3, 5), (6, 8, 10), (8, 6, 10)])
            area, per = sp.Integer(m * n // 2), sp.Integer(m + n + h)
            where = rf"the triangle with vertices $(0,0)$, $({m},0)$ and $(0,{n})$"
            curve = _poly((0, 0), (m, 0), (0, n))
            atext = rf"$\tfrac12\cdot {m}\cdot {n}={area}$"
        else:
            r = rng.randint(1, 5)
            area, per = PI * r**2, 2 * PI * r
            where = rf"the circle $x^2+y^2={r * r}$"
            curve = _ellipse(r, r)
            atext = rf"$\pi\cdot {r}^2={tex(area)}$"
        F = (p * x**2 + a * y, b * x + q * y**3)
        ans = (b - a) * area
        wrong = [(a + b) * area, (a - b) * area, (b - a) * per, sp.Integer(0)]
        if a != b and _distinct([ans, *wrong]):
            break
    return Q(
        stem=rf"Let $\mathbf F={vec(F)}$ and let $C$ be {where}, oriented counterclockwise. Find $\oint_C\mathbf F\cdot d\mathbf r$.",
        answer=ans,
        distractors=[(wrong[0], "formula", r"This integrates $g_x+f_y$; the circulation form has a minus sign: $g_x-f_y$."),
                     (wrong[1], "sign", r"This integrates $f_y-g_x$, which has the wrong order."),
                     (wrong[2], "concept", r"This multiplies by the length of $C$; the double integral of a constant needs the area of $R$."),
                     (wrong[3], "concept", r"A closed curve gives zero for every conservative field, but here $g_x\ne f_y$.")],
        solution=[rf"With $f={tex(F[0])}$ and $g={tex(F[1])}$: $g_x={b}$ and $f_y={a}$, so $g_x-f_y={b - a}$.",
                  rf"The integrand is constant, so the integral is ${b - a}$ times the area of $R$. The area is {atext}.",
                  rf"$\oint_C\mathbf F\cdot d\mathbf r={tex(ans)}$."],
        idea=r"When $g_x-f_y$ is a constant, the circulation is that constant times the enclosed area.",
        hints=[r"The field is smooth and $C$ is closed. Which double integral replaces the line integral?",
               r"Compute $g_x-f_y$ first. What is special about it here?"],
        check=lambda: _line(F, curve))


# ---------------------------------------------------------------------------
# 2. circulation, clockwise curve
# ---------------------------------------------------------------------------
@family("vec_green.clockwise", ["greens-circulation"], 2, "sign-orientation", 150, "Clockwise boundary of a region between two curves")
def clockwise(rng):
    while True:
        a, b, p = nz(rng, -4, 4), nz(rng, -3, 4), nz(rng, -3, 3)
        c = rng.randint(1, 3)
        F = (a * x * y + p * y, b * x**2)

        def dbl(e):
            return sp.integrate(sp.integrate(e, (y, x**2, c * x)), (x, 0, c))
        k = _curl(F)
        pos = dbl(k)
        ans = -pos
        wrong = [pos, -dbl(2 * b * x + a * x + p), -dbl(_div(F)), -dbl(2 * b * x)]
        if ans and _distinct([ans, *wrong]):
            break
    line = "x" if c == 1 else f"{c}x"
    inner = sp.expand(sp.integrate(k, (y, x**2, c * x)))
    # Clockwise: up along the line, then back along the parabola.
    curve = [(t, c * t, 0, c), (c - t, (c - t)**2, 0, c)]
    return Q(
        stem=(rf"Let $C$ be the boundary of the region $R$ between $y=x^2$ and $y={line}$, for $0\le x\le {c}$, "
              rf"traversed once in the clockwise direction. Find $\oint_C {_mixed(F)}$."),
        answer=ans,
        distractors=[(wrong[0], "orientation", "This is the counterclockwise value; a clockwise curve changes the sign."),
                     (wrong[1], "formula", r"This uses $g_x+f_y$ in place of $g_x-f_y$."),
                     (wrong[2], "theorem", r"This uses $f_x+g_y$, the integrand of the flux form."),
                     (wrong[3], "calculation", r"The term $f_y$ was left out of the integrand.")],
        solution=[rf"$f={tex(F[0])}$ and $g={tex(F[1])}$, so $g_x-f_y={tex(k)}$.",
                  rf"For the counterclockwise boundary: $\int_0^{{{c}}}\int_{{x^2}}^{{{line}}}\left({tex(k)}\right)dy\,dx=\int_0^{{{c}}}\left({tex(inner)}\right)dx={tex(pos)}$.",
                  rf"$C$ is clockwise, so the sign changes: the integral is ${tex(ans)}$."],
        idea="Green's theorem assumes that the region is on the left as you travel. For a clockwise curve, multiply by $-1$.",
        hints=[r"Write the double integral of $g_x-f_y$ over $R$ with $x$ as the outer variable.",
               "Which orientation does Green's theorem assume? Compare it with the one given."],
        check=lambda: _line(F, curve))


def _mixed(F):
    return rf"\left({tex(F[0])}\right)dx{_signed(F[1])}\,dy"


# ---------------------------------------------------------------------------
# 3. area by a line integral
# ---------------------------------------------------------------------------
@family("vec_green.loop_area", ["greens-flux"], 3, "compute", 180, "Area inside a parametric loop")
def loop_area(rng):
    while True:
        p, q, k = rng.randint(1, 5), rng.randint(1, 5), rng.choice([1, 1, 2])
        X, Yc = sp.expand(p * (k**2 - t**2)), sp.expand(q * (k**2 * t - t**3))
        ans = sp.integrate(sp.expand(X * sp.diff(Yc, t)), (t, -k, k))
        wrong = [2 * ans, ans / 2, -ans, sp.integrate(X, (t, -k, k))]
        if _distinct([ans, *wrong]):
            break
    dY = sp.diff(Yc, t)

    def check():
        # Area as a Cartesian integral: the loop is symmetric about the x-axis with t = sqrt(k^2 - x/p) on the top half.
        with mpmath.workdps(20):
            return float(2 * mpmath.quad(lambda s: q * mpmath.sqrt(k**2 - s / p) * s / p, [0, p * k**2]))
    return Q(
        stem=(rf"The curve $\mathbf r(t)={vec((X, Yc))}$, $-{k}\le t\le {k}$, is a simple closed loop traversed counterclockwise. "
              r"Use a line integral to find the area that it encloses."),
        answer=ans,
        distractors=[(wrong[0], "formula", r"This is $\oint_C x\,dy-y\,dx$ without the factor $\tfrac12$."),
                     (wrong[1], "formula", r"The factor $\tfrac12$ belongs with $x\,dy-y\,dx$, not with $x\,dy$ alone."),
                     (wrong[2], "sign", r"This is $\oint_C y\,dx$; the area is $-\oint_C y\,dx$."),
                     (wrong[3], "calculation", r"This integrates $x\,dt$; the factor $y'(t)$ in $dy=y'(t)\,dt$ is missing.")],
        solution=[r"By Green's theorem, area $=\oint_C x\,dy$ for a counterclockwise curve.",
                  rf"$dy=\left({tex(dY)}\right)dt$, so area $=\int_{{-{k}}}^{{{k}}}\left({tex(X)}\right)\left({tex(dY)}\right)dt=\int_{{-{k}}}^{{{k}}}\left({tex(sp.expand(X * dY))}\right)dt$.",
                  rf"The integrand is even. The area is ${tex(ans)}$."],
        idea=r"Any field with $g_x-f_y=1$ turns a line integral into an area: $\oint_C x\,dy=-\oint_C y\,dx=\tfrac12\oint_C(x\,dy-y\,dx)$.",
        hints=[r"Find $f$ and $g$ with $g_x-f_y=1$, so that the double integral is the area.",
               r"Try $\oint_C x\,dy$ and write everything in terms of $t$."],
        check=check)


# ---------------------------------------------------------------------------
# 4. region with a hole
# ---------------------------------------------------------------------------
@family("vec_green.annulus", ["greens-circulation", "polar-integrals"], 3, "region", 150, "Circulation on the full boundary of an annulus")
def annulus(rng):
    while True:
        k, m = nz(rng, -3, 4), nz(rng, -4, 4)
        a, b = rng.choice([(1, 2), (1, 3), (2, 3), (2, 4), (1, 4)])
        F = (m * x - k * y**3, k * x**3 + m * y)
        c = sp.Rational(3 * k, 2) * PI
        ans = c * (b**4 - a**4)
        wrong = [c * (b**4 + a**4), c * b**4, 2 * k * PI * (b**3 - a**3), 3 * k * b**2 * PI * (b**2 - a**2)]
        if _distinct([ans, *wrong]):
            break
    inner = [(a * sp.cos(t), -a * sp.sin(t), 0, 2 * PI)]
    return Q(
        stem=(rf"Let $R$ be the region ${a * a}\le x^2+y^2\le {b * b}$. Let $C$ be its whole boundary: the outer circle counterclockwise "
              rf"and the inner circle clockwise. For $\mathbf F={vec(F)}$, find $\oint_C\mathbf F\cdot d\mathbf r$ (the sum over both circles)."),
        answer=ans,
        distractors=[(wrong[0], "orientation", "This adds the inner circle as if it were counterclockwise; the hole must be subtracted."),
                     (wrong[1], "region", "This integrates over the full disk and ignores the hole."),
                     (wrong[2], "coordinates", r"The factor $r$ in $dA=r\,dr\,d\theta$ is missing."),
                     (wrong[3], "concept", rf"This replaces $x^2+y^2$ by ${b * b}$ in all of $R$; that is true only on the outer circle.")],
        solution=[rf"$g_x-f_y={tex(3 * k * x**2)}{_signed(3 * k * y**2)}={3 * k}r^2$ in polar coordinates.",
                  r"With this orientation $R$ is always on the left, so Green's theorem applies to $R$.",
                  rf"$\int_0^{{2\pi}}\int_{{{a}}}^{{{b}}}\left({3 * k}r^2\right)r\,dr\,d\theta=2\pi\cdot\left({3 * k}\right)\cdot\frac{{{b}^4-{a}^4}}{{4}}={tex(ans)}$."],
        idea="For a region with a hole, the outer curve goes counterclockwise and the inner curve clockwise. Then the region is on the left everywhere.",
        hints=["As you walk along each circle, is the region on your left?", r"Integrate $g_x-f_y$ over $R$ in polar coordinates."],
        check=lambda: _line(F, _ellipse(b, b)) + _line(F, inner))


# ---------------------------------------------------------------------------
# 5. closing an open curve
# ---------------------------------------------------------------------------
@family("vec_green.close_the_curve", ["greens-circulation", "work-integrals"], 4, "multi-topic", 210, "Close an open curve, then subtract the segment")
def close_the_curve(rng):
    while True:
        a, b, p, r = nz(rng, -4, 4), nz(rng, -4, 5), nz(rng, -2, 2), rng.randint(1, 3)
        if a != b:
            break
    h = rng.choice([sp.cos(y**2), sp.exp(y**2), sp.sqrt(1 + y**4), sp.sin(y**2)])
    F = (3 * p * x**2 + a * y, b * x + h)
    D, S = (b - a) * PI * r**2 / 2, sp.Integer(2 * p * r**3)
    ans = D - S
    return Q(
        stem=(rf"Let $\mathbf F={vec(F)}$. Let $C$ be the upper half of the circle $x^2+y^2={r * r}$ from $({r},0)$ to $(-{r},0)$. "
              r"The curve $C$ is not closed. Find $\int_C\mathbf F\cdot d\mathbf r$."),
        answer=ans,
        distractors=[(D, "theorem", "This is the integral around the closed curve; the part along the segment was not removed."),
                     (D + S, "sign", "The segment integral was added; it must be subtracted from the closed-curve integral."),
                     (-D - S, "orientation", "The closed curve was treated as clockwise, but this path is counterclockwise."),
                     (2 * D - S, "region", "This uses the area of the full disk; the enclosed region is only the half disk.")],
        solution=[rf"Close $C$ with the segment $L$ from $(-{r},0)$ to $({r},0)$. The closed curve is counterclockwise and bounds a half disk of area ${tex(PI * r**2 / 2)}$.",
                  rf"$g_x-f_y={b - a}$, so $\int_C\mathbf F\cdot d\mathbf r+\int_L\mathbf F\cdot d\mathbf r={tex(D)}$.",
                  rf"On $L$, $y=0$ and $dy=0$, so $\int_L\mathbf F\cdot d\mathbf r=\int_{{-{r}}}^{{{r}}}{tex(3 * p * x**2)}\,dx={S}$.",
                  rf"$\int_C\mathbf F\cdot d\mathbf r={tex(D)}-\left({S}\right)={tex(ans)}$."],
        idea="To use Green's theorem on an open curve, add an easy piece that closes it, then subtract the integral over that piece.",
        hints=["Which simple segment closes the curve? Choose its direction so that the loop has one orientation.",
               r"On the $x$-axis $dy=0$, so the difficult term disappears."],
        check=lambda: _line(F, [(r * sp.cos(t), r * sp.sin(t), 0, PI)]))


# ---------------------------------------------------------------------------
# 6. choose the integrand of the flux form
# ---------------------------------------------------------------------------
@family("vec_green.flux_integrand", ["greens-flux"], 1, "theorem-choice", 60, "Which double integral gives the outward flux?")
def flux_integrand(rng):
    m, n = rng.randint(1, 2), rng.randint(1, 3)
    box = _poly((0, 0), (m, 0), (m, n), (0, n))
    tri = _poly((0, 0), (m, 0), (0, n))

    def over(e, top):
        return float(sp.integrate(sp.integrate(e, (y, 0, top)), (x, 0, m)))

    def values(e):
        return over(e, n), over(e, n - sp.Rational(n, m) * x)
    while True:
        p, q, u, v = (nz(rng, -4, 4) for _ in range(4))
        F = rng.choice([(p * x**2 * y + u * y**2, q * x * y + v * x**2), (p * x**2 + u * x * y, q * y**2 + v * x),
                        (p * x * y + u * y, q * x**2 * y + v * y), (p * x**3 + u * y**2, q * x * y**2 + v * x)])
        fx, fy, gx, gy = sp.diff(F[0], x), sp.diff(F[0], y), sp.diff(F[1], x), sp.diff(F[1], y)
        ints = [sp.expand(e) for e in (fx + gy, gx - fy, fx - gy, gx + fy, -fx - gy)]
        vals = [values(e) for e in ints]
        if all(e != 0 for e in ints) and all(max(abs(a - b) for a, b in zip(vals[0], w)) > 1e-3 for w in vals[1:]) and len(set(ints)) == 5:
            break
    opts = [rf"$\iint_R\left({tex(e)}\right)dA$" for e in ints]

    def check():
        flux = _line(F, box, flux=True), _line(F, tri, flux=True)
        return [all(abs(a - b) < 1e-7 for a, b in zip(flux, w)) for w in vals]
    return Q(
        stem=(rf"Let $\mathbf F={vec(F)}$. Let $C$ be a simple closed curve, oriented counterclockwise, that encloses the region $R$, "
              r"and let $\mathbf n$ be the outward unit normal. Which double integral equals $\oint_C\mathbf F\cdot\mathbf n\,ds$ for every such $C$?"),
        answer=opts[0],
        distractors=[(opts[1], "theorem", r"This is $g_x-f_y$, which gives circulation, not flux."),
                     (opts[2], "sign", r"This is $f_x-g_y$; the two terms of the flux form are added."),
                     (opts[3], "formula", r"This is $g_x+f_y$, which mixes the variables: each component must be differentiated in its own direction."),
                     (opts[4], "orientation", r"This is $-(f_x+g_y)$, which gives the inward flux.")],
        solution=[r"The flux form of Green's theorem is $\oint_C\mathbf F\cdot\mathbf n\,ds=\iint_R(f_x+g_y)\,dA$.",
                  rf"$f_x={tex(fx)}$ and $g_y={tex(gy)}$.",
                  rf"The flux is {opts[0]}."],
        idea=r"Flux uses $f_x+g_y$ (expansion). Circulation uses $g_x-f_y$ (rotation).",
        hints=["Does flux measure expansion or rotation?", r"Differentiate $f$ in the $x$ direction and $g$ in the $y$ direction."],
        check=check)


# ---------------------------------------------------------------------------
# 7. outward flux through a triangle
# ---------------------------------------------------------------------------
@family("vec_green.flux_triangle", ["greens-flux"], 2, "compute", 150, "Outward flux across a triangle")
def flux_triangle(rng):
    while True:
        a, b = rng.randint(1, 4), rng.randint(1, 4)
        p, q, u, v = nz(rng, -3, 3), nz(rng, -4, 4), nz(rng, -3, 3), nz(rng, -3, 3)
        F = (p * x**2 + u * y**2, q * y + v * x**2)
        top = b - sp.Rational(b, a) * x

        def dbl(e, upper=top):
            return sp.integrate(sp.integrate(e, (y, 0, upper)), (x, 0, a))
        ans = dbl(_div(F))
        wrong = [dbl(_curl(F)), -ans, dbl(_div(F), sp.Integer(b)), dbl(2 * p * x - q)]
        if ans and _distinct([ans, *wrong]):
            break
    inner = sp.expand(sp.integrate(_div(F), (y, 0, top)))
    return Q(
        stem=(rf"Let $C$ be the triangle with vertices $(0,0)$, $({a},0)$ and $(0,{b})$, and let $\mathbf n$ be its outward unit normal. "
              rf"For $\mathbf F={vec(F)}$, find the outward flux $\oint_C\mathbf F\cdot\mathbf n\,ds$."),
        answer=ans,
        distractors=[(wrong[0], "theorem", r"This integrates $g_x-f_y$, which gives the counterclockwise circulation."),
                     (wrong[1], "orientation", "This is the inward flux; the outward normal gives the opposite sign."),
                     (wrong[2], "region", rf"This integrates over the rectangle $0\le x\le {a}$, $0\le y\le {b}$, not over the triangle."),
                     (wrong[3], "sign", r"This uses $f_x-g_y$; the flux form has a plus sign.")],
        solution=[rf"$f_x+g_y={tex(_div(F))}$.",
                  rf"The slanted side is $y={tex(top)}$, so the flux is $\int_0^{{{a}}}\int_0^{{{tex(top)}}}\left({tex(_div(F))}\right)dy\,dx$.",
                  rf"$=\int_0^{{{a}}}\left({tex(inner)}\right)dx={tex(ans)}$."],
        idea=r"One double integral of $f_x+g_y$ replaces three separate flux integrals along the sides.",
        hints=["Which form of Green's theorem has the normal vector in it?", "Find the equation of the slanted side to set the limits."],
        check=lambda: _line(F, _poly((0, 0), (a, 0), (0, b)), flux=True))


# ---------------------------------------------------------------------------
# 8. recover two coefficients from flux and circulation
# ---------------------------------------------------------------------------
@family("vec_green.recover_coefficients", ["greens-flux", "greens-circulation"], 3, "reverse", 150, "Find the field from its flux and circulation")
def recover_coefficients(rng):
    k, m = sp.symbols("k m", real=True)
    while True:
        k0, m0, b, d = rng.randint(-5, 5), rng.randint(-5, 5), nz(rng, -4, 4), nz(rng, -4, 4)
        s, r = rng.choice([(2, 1), (3, 1), (1, 2), (3, 2), (2, 3), (1, 3)])
        div, cur = k0 + d, m0 - b
        opts = [(k0, m0), (cur - d, div + b), (div, cur), (div + d, cur + b), (div - d, cur - b)]
        if div and cur and len(set(opts)) == 5:
            break
    area = PI * s * r
    flux, circ = div * area, cur * area
    F = (k * x + b * y, m * x + d * y)

    def check():
        # Both line integrals are linear in k and m, so evaluate them along the ellipse and solve.
        E = _ellipse(s, r)
        base = (b * y, d * y)
        k1 = (float(flux) - _line(base, E, flux=True)) / _line((x, sp.Integer(0)), E, flux=True)
        m1 = (float(circ) - _line(base, E)) / _line((sp.Integer(0), x), E)
        return sp.Tuple(k1, m1)
    ell = (r"x^2" if s == 1 else rf"\frac{{x^2}}{{{s * s}}}") + "+" + (r"y^2" if r == 1 else rf"\frac{{y^2}}{{{r * r}}}") + "=1"
    return Q(
        stem=(rf"Let $\mathbf F={vec(F)}$ with constants $k$ and $m$, and let $C$ be the ellipse ${ell}$, oriented counterclockwise. "
              rf"The outward flux of $\mathbf F$ across $C$ is ${tex(flux)}$ and the circulation of $\mathbf F$ on $C$ is ${tex(circ)}$. Find $(k,m)$."),
        answer=sp.Tuple(*opts[0]),
        distractors=[(sp.Tuple(*opts[1]), "theorem", "The two forms were exchanged: the circulation was used for expansion and the flux for rotation."),
                     (sp.Tuple(*opts[2]), "algebra", r"These are the values of $f_x+g_y$ and $g_x-f_y$, not of $k$ and $m$."),
                     (sp.Tuple(*opts[3]), "algebra", rf"In $f_x+g_y=k{_signed(d)}$ the constant was moved to the other side without changing its sign."),
                     (sp.Tuple(*opts[4]), "sign", r"This uses $g_x+f_y$ for the circulation; it should be $g_x-f_y$.")],
        solution=[rf"The ellipse encloses area $\pi\cdot {s}\cdot {r}={tex(area)}$.",
                  rf"Flux: $f_x+g_y=k{_signed(d)}$ is constant, so $k{_signed(d)}={div}$ and $k={k0}$.",
                  rf"Circulation: $g_x-f_y=m{_signed(-b)}$ is constant, so $m{_signed(-b)}={cur}$ and $m={m0}$.",
                  rf"$(k,m)=({k0},{m0})$."],
        idea="For a linear field both integrands are constants. Divide the flux or the circulation by the area to find them.",
        hints=[r"The ellipse $\frac{x^2}{a^2}+\frac{y^2}{b^2}=1$ encloses area $\pi ab$.", "Write one equation from each form of Green's theorem."],
        check=check)


# ---------------------------------------------------------------------------
# 9. flux and circulation signs for all curves
# ---------------------------------------------------------------------------
@family("vec_green.flux_circ_profile", ["greens-flux", "greens-circulation"], 4, "concept", 120, "Match a field to its flux and circulation")
def flux_circ_profile(rng):
    words = {1: "positive", 0: "zero", -1: "negative"}
    every = [(d, c) for d in (-1, 0, 1) for c in (-1, 0, 1)]
    td, tc = target = rng.choice([s for s in every if s != (0, 0)])
    profiles = [target, (-td, -tc)]
    if (tc, td) not in profiles:
        profiles.append((tc, td))
    rest = [s for s in every if s not in profiles]
    profiles += rng.sample(rest, 5 - len(profiles))
    while True:
        fields = []
        for d, c in profiles:
            D, K = d * rng.randint(1, 4), c * rng.randint(1, 4)
            al, be, s = nz(rng, -3, 3), nz(rng, -3, 3), rng.choice([-1, 1])
            fields.append((s * (x**2 - y**2) + al * x + be * y, -2 * s * x * y + (K + be) * x + (D - al) * y))
        if len(set(fields)) == 5:
            break
    opts = [rf"$\mathbf F={vec(F)}$" for F in fields]

    def check():
        curves = [_ellipse(1, 1), _ellipse(2, 1, 1, -2), _poly((0, 0), (3, 1), (1, 2)), _poly((-2, -1), (1, -1), (1, 1), (-2, 1))]

        def sign(v):
            return 0 if abs(v) < 1e-8 else (1 if v > 0 else -1)
        return [all(sign(_line(F, c, flux=True)) == td and sign(_line(F, c)) == tc for c in curves) for F in fields]

    def fact(i):
        return rf"Here $f_x+g_y={tex(_div(fields[i]))}$ and $g_x-f_y={tex(_curl(fields[i]))}$"

    def wrong(i):
        d, c = profiles[i]
        result = f", so the flux is {words[d]} and the circulation is {words[c]}"
        if (d, c) == (-td, -tc):
            return opts[i], "sign", fact(i) + result + ". This has the wrong sign."
        if (d, c) == (tc, td):
            return opts[i], "theorem", fact(i) + result + ". The two forms were exchanged."
        return opts[i], "concept", fact(i) + result + "."
    return Q(
        stem=(r"Consider every simple closed curve $C$ in the plane, oriented counterclockwise, with outward normal $\mathbf n$. "
              rf"For which field is the outward flux $\oint_C\mathbf F\cdot\mathbf n\,ds$ {words[td]} and the circulation "
              rf"$\oint_C\mathbf F\cdot d\mathbf r$ {words[tc]} for all such $C$?"),
        answer=opts[0],
        distractors=[wrong(i) for i in range(1, 5)],
        solution=[rf"For each field here, $f_x+g_y$ and $g_x-f_y$ are constants, so by Green's theorem we need $f_x+g_y$ to be {words[td]} and $g_x-f_y$ to be {words[tc]}.",
                  fact(0) + ".",
                  rf"The field is {opts[0]}."],
        idea=r"The sign of $f_x+g_y$ controls outward flux. The sign of $g_x-f_y$ controls counterclockwise circulation.",
        hints=["Change each condition on line integrals to a condition on partial derivatives.", r"Compute $f_x+g_y$ and $g_x-f_y$ for each field."],
        check=check)


# ---------------------------------------------------------------------------
# 10. singular point: does the theorem apply?
# ---------------------------------------------------------------------------
@family("vec_green.singular_point", ["greens-circulation"], 4, "invalid-use", 120, "Vortex field: is the origin inside the curve?")
def singular_point(rng):
    inside = rng.random() < 0.65
    k = nz(rng, -4, 5)
    while True:
        h, c, r = rng.randint(-4, 4), rng.randint(-4, 4), rng.randint(1, 5)
        d2 = h * h + c * c
        if d2 and (d2 < r * r - 1 if inside else d2 > r * r + 1):
            break
    F = (-k * y / (x**2 + y**2), k * x / (x**2 + y**2))
    val = 2 * PI * k
    z = r"$\oint_C\mathbf F\cdot d\mathbf r="
    hole = rf"{z}{tex(val)}$; $\mathbf F$ is undefined at a point of $R$, although $g_x-f_y=0$ elsewhere in $R$."
    zero = rf"{z}0$, because $\mathbf F$ is smooth on all of $R$ and $g_x-f_y=0$ there."
    neg = rf"{z}{tex(-val)}$; $\mathbf F$ is undefined at a point of $R$, although $g_x-f_y=0$ elsewhere in $R$."
    ignore = rf"{z}0$, because $g_x-f_y=0$ in $R$ except at one point where $\mathbf F$ is undefined, and one point does not matter."
    curl = rf"{z}{tex(val)}$, because $\mathbf F$ is smooth on all of $R$ and $g_x-f_y$ is not zero there."
    # Claims of each option: (value, singular point in R, integrand zero where defined)
    claims = {hole: (val, True, True), zero: (0, False, True), neg: (-val, True, True), ignore: (0, True, True), curl: (val, False, False)}
    if inside:
        ans = hole
        ds = [(zero, "theorem", r"The origin is in $R$ and $\mathbf F$ is undefined there, so Green's theorem cannot be used on $R$."),
              (neg, "sign", "The sign is wrong: compare the direction of the field with the direction of travel."),
              (ignore, "theorem", "One bad point does matter: the theorem needs continuous partial derivatives on the whole region."),
              (curl, "calculation", r"The quotient rule gives $g_x-f_y=0$ away from the origin, and the origin is in $R$.")]
    else:
        ans = zero
        ds = [(hole, "region", r"The origin is outside this circle, so $\mathbf F$ is defined at every point of $R$."),
              (neg, "region", r"The origin is outside this circle, so it does not contribute to the integral."),
              (ignore, "region", r"The value is right but the reason is false: $R$ does not contain the origin."),
              (curl, "calculation", r"The quotient rule gives $g_x-f_y=0$ at every point of $R$.")]
    opts = [ans, *[d[0] for d in ds]]

    def check():
        value = _line(F, _ellipse(r, r, h, c))
        singular = (0 - h)**2 + (0 - c)**2 <= r * r
        eps = 1e-5
        f, g = (sp.lambdify((x, y), e, "math") for e in F)
        flat = all(abs((g(a + eps, b) - g(a - eps, b) - f(a, b + eps) + f(a, b - eps)) / (2 * eps)) < 1e-4
                   for a, b in ((h + 0.31 * r, c + 0.23 * r), (h - 0.41 * r, c + 0.37 * r), (h + 0.17 * r, c - 0.53 * r)))
        return [abs(value - float(claims[o][0])) < 1e-7 and claims[o][1] == singular and claims[o][2] == flat for o in opts]
    X, Yy = (tex((x - h)**2) if h else "x^2"), (tex((y - c)**2) if c else "y^2")
    dist = rf"The centre $({h},{c})$ is at distance ${tex(sp.sqrt(d2))}$ from the origin, and the radius is ${r}$"
    if inside:
        sol = [dist + ", so the origin is inside $C$.",
               r"$g_x-f_y=0$ away from the origin, but $\mathbf F$ is undefined at the origin. Green's theorem does not apply to $R$.",
               r"Remove a small disk about the origin. On the remaining region the theorem applies, so $C$ has the same circulation as a small counterclockwise circle $x^2+y^2=a^2$.",
               rf"On that circle $\mathbf F\cdot\mathbf T=\frac{{{k}}}{{a}}$, so the circulation is $\frac{{{k}}}{{a}}\cdot 2\pi a={tex(val)}$."]
    else:
        sol = [dist + ", so the origin is outside $C$.",
               r"$\mathbf F$ is smooth on $R$, and the quotient rule gives $g_x-f_y=0$ there.",
               "Green's theorem applies and the circulation is $0$."]
    return Q(
        stem=(rf"Let $\mathbf F=\langle f,g\rangle=\frac{{{k}}}{{x^2+y^2}}\langle -y,x\rangle$. Let $C$ be the circle ${X}+{Yy}={r * r}$, "
              r"oriented counterclockwise, and let $R$ be the closed disk that it bounds. Which statement is correct?"),
        answer=ans, distractors=ds, solution=sol,
        idea="Before you use Green's theorem, check that the field is smooth on the whole region, not only on the curve.",
        hints=[r"Where is $\mathbf F$ undefined?", "Compare the distance from the origin to the centre with the radius."],
        check=check)


# ---------------------------------------------------------------------------
# 11. find the first wrong step in a flux computation
# ---------------------------------------------------------------------------
@family("vec_green.find_wrong_step", ["greens-flux", "greens-circulation"], 3, "find-error", 150, "Find the first wrong step in a flux computation")
def find_wrong_step(rng):
    bad = rng.randint(1, 5)  # 5 means that there is no error
    while True:
        m, n = rng.randint(1, 4), rng.randint(1, 4)
        p, q, u, v = (nz(rng, -3, 3) for _ in range(4))
        if m == n or p == q or u == v:
            continue
        F = (p * x**2 + u * y, q * y**2 + v * x)
        E = _curl(F) if bad == 1 else _div(F)
        xt, yt = (n, m) if bad == 2 else (m, n)
        I = sp.expand(sp.integrate(E, (y, 0, yt)))
        if bad == 3:
            I = 2 * p * yt * x + 2 * q * yt**2
        V = sp.integrate(I, (x, 0, xt))
        if bad == 4:
            V = sp.Integer(2 * p * yt * xt**2 + q * yt**2 * xt)
        good = p * n * m**2 + q * n**2 * m
        if good and (bad == 5 or V != good):
            break
    lines = [rf"Flux $=\iint_R\left({tex(E)}\right)dA$",
             rf"$=\int_0^{{{xt}}}\int_0^{{{yt}}}\left({tex(E)}\right)dy\,dx$",
             rf"$=\int_0^{{{xt}}}\left({tex(I)}\right)dx$",
             rf"$={tex(V)}$"]
    names = [f"Step {i} is the first wrong step." for i in range(1, 5)] + ["All four steps are correct."]
    why = {1: r"Step 1 uses $g_x-f_y$, the circulation integrand. Outward flux needs $f_x+g_y$.",
           2: rf"Step 2 exchanges the limits: on $R$, $x$ goes from $0$ to ${m}$ and $y$ goes from $0$ to ${n}$.",
           3: rf"Step 3 integrates ${tex(2 * q * y)}$ incorrectly: its antiderivative in $y$ is ${tex(q * y**2)}$.",
           4: rf"Step 4 integrates ${tex(2 * p * n * x)}$ incorrectly: its antiderivative in $x$ is ${tex(p * n * x**2)}$.",
           5: r"Each line equals the one before it, and the first line is the flux form of Green's theorem."}
    fine = {1: r"Step 1 is correct: the flux form uses $f_x+g_y$, and that is the integrand shown.",
            2: r"Step 2 is correct: it describes the same rectangle with $y$ as the inner variable.",
            3: r"Step 3 follows correctly from Step 2: the inner integral is with respect to $y$.",
            4: r"Step 4 follows correctly from Step 3: the last integral is evaluated without a mistake."}
    late = {2: "Step 2 only sets limits, and they are right. The mistake comes earlier.",
            3: "Step 3 follows correctly from Step 2. The mistake comes earlier.",
            4: "Step 4 follows correctly from Step 3. The mistake comes earlier."}
    cat = {1: "theorem", 2: "region", 3: "calculation", 4: "calculation", 5: "misread"}
    ds = []
    for i in range(1, 6):
        if i != bad:
            reason = "One of the steps contains a mistake. Test each line against the line before it." if i == 5 else late[i] if i > bad else fine[i]
            ds.append((names[i - 1], cat[i], reason))
    order = [bad, *[i for i in range(1, 6) if i != bad]]

    def check():
        flux = _line(F, _poly((0, 0), (m, 0), (m, n), (0, n)), flux=True)
        on_R = float(sp.integrate(sp.integrate(E, (x, 0, m)), (y, 0, n)))
        iterated = float(sp.integrate(sp.integrate(E, (x, 0, xt)), (y, 0, yt)))
        single = quad(sp.lambdify(x, I, "math"), 0, xt)[0]
        chain = [flux, on_R, iterated, single, float(V)]
        wrong = [i for i in range(1, 5) if abs(chain[i] - chain[i - 1]) > 1e-7]
        first = wrong[0] if wrong else 5
        return [i == first for i in order]
    correct = rf"The correct flux is $\int_0^{{{m}}}\int_0^{{{n}}}\left({tex(_div(F))}\right)dy\,dx={good}$."
    return Q(
        stem=(rf"A student computes the outward flux of $\mathbf F={vec(F)}$ across the boundary of the rectangle $R$: "
              rf"$0\le x\le {m}$, $0\le y\le {n}$." + "\n\n" + "\n\n".join(f"Step {i}: {s}" for i, s in enumerate(lines, 1))
              + "\n\nWhich statement about this work is true?"),
        answer=names[bad - 1], distractors=ds,
        solution=[rf"For this field $f_x+g_y={tex(_div(F))}$ and $g_x-f_y={tex(_curl(F))}$.", why[bad], correct, names[bad - 1]],
        idea=r"Check the integrand first (flux: $f_x+g_y$), then the limits, then each integration.",
        hints=["Decide which form of Green's theorem the question needs.", "Check that each line equals the line before it."],
        check=check)


# ---------------------------------------------------------------------------
# 12. transfer circulation from an inner curve to an outer curve
# ---------------------------------------------------------------------------
@family("vec_green.inner_to_outer", ["greens-circulation"], 4, "missing-info", 150, "Circulation on an outer curve from an inner curve")
def inner_to_outer(rng):
    while True:
        a, L, c, j = rng.randint(1, 2), rng.randint(2, 5), nz(rng, -4, 4), nz(rng, -6, 6)
        K = j * PI
        A1, A2 = sp.Integer(4 * L * L), PI * a**2
        ans = sp.expand(K + c * (A1 - A2))
        wrong = [sp.expand(w) for w in (c * (A1 - A2), c * (A1 - A2) - K, K + c * A1, K + c * (A1 + A2))]
        if L > a and _distinct([ans, *wrong]):
            break

    def check():
        # One explicit field with the stated properties, integrated around the square.
        s = (K - c * PI * a**2) / (2 * PI)
        G = (-sp.Rational(c, 2) * y - s * y / (x**2 + y**2), sp.Rational(c, 2) * x + s * x / (x**2 + y**2))
        if abs(_line(G, _ellipse(a, a)) - float(K)) > 1e-8:
            raise ValueError("test field does not match the stem")
        return _line(G, _poly((L, -L), (L, L), (-L, L), (-L, -L)))
    return Q(
        stem=(rf"A field $\mathbf F=\langle f,g\rangle$ has continuous partial derivatives everywhere except at the origin, and $g_x-f_y={c}$ at every other point. "
              rf"On the circle $C_1$: $x^2+y^2={a * a}$, oriented counterclockwise, $\oint_{{C_1}}\mathbf F\cdot d\mathbf r={tex(K)}$. "
              rf"Let $C_2$ be the square with vertices $(\pm {L},\pm {L})$, also oriented counterclockwise. Find $\oint_{{C_2}}\mathbf F\cdot d\mathbf r$."),
        answer=ans,
        distractors=[(wrong[0], "theorem", r"This is the double integral between the curves; the circulation on $C_1$ was not added."),
                     (wrong[1], "orientation", r"The circulation on $C_1$ was subtracted; it moves to the other side with a plus sign."),
                     (wrong[2], "region", "This uses the area of the full square; the region between the curves does not include the disk."),
                     (wrong[3], "region", "The area of the disk was added; it must be removed from the area of the square.")],
        solution=[r"Let $R$ be the region between the curves. $\mathbf F$ is smooth on $R$, and the inner boundary must be clockwise.",
                  r"So $\oint_{C_2}\mathbf F\cdot d\mathbf r-\oint_{C_1}\mathbf F\cdot d\mathbf r=\iint_R(g_x-f_y)\,dA$.",
                  rf"The area of $R$ is ${A1}-{tex(A2)}$, so the double integral is ${c}\left({A1}-{tex(A2)}\right)$.",
                  rf"$\oint_{{C_2}}\mathbf F\cdot d\mathbf r={tex(K)}{_signed(c * A1)}{_signed(-c * A2)}={tex(ans)}$."],
        idea="If a field is bad at a point, use the region between two curves. The difference of the two circulations is the double integral between them.",
        hints=["Green's theorem fails on the full square. On which region is the field smooth?",
               "Write the theorem for the region between the curves, with the inner curve clockwise."],
        check=check)


# ---------------------------------------------------------------------------
# 13. zero on one curve does not give a zero integrand
# ---------------------------------------------------------------------------
@family("vec_green.zero_on_one_curve", ["greens-circulation", "greens-flux"], 5, "counterexample", 120, "Zero on one circle, but not a zero integrand")
def zero_on_one_curve(rng):
    r, flux = rng.randint(1, 3), rng.random() < 0.5
    k = [nz(rng, -5, 5) for _ in range(5)]
    O = sp.Integer(0)
    good = rng.choice([(O, k[0] * x**2), (k[0] * y**2, O), (k[0] * x * y, O), (O, k[0] * x * y)])
    fields = [good, (k[1] * x, k[2] * y), (k[3] * y, k[3] * x), (-k[4] * y, k[4] * x), rng.choice([(O, k[1] * x**3), (k[1] * y**3, O)])]
    if flux:  # the outward flux of <g, -f> equals the circulation of <f, g>
        fields = [(g, -f) for f, g in fields]
    opts = [rf"$\mathbf F={vec(F)}$" for F in fields]
    name = r"f_x+g_y" if flux else r"g_x-f_y"
    integral = r"\oint_C\mathbf F\cdot\mathbf n\,ds" if flux else r"\oint_C\mathbf F\cdot d\mathbf r"
    word = "outward flux" if flux else "circulation"
    op = _div if flux else _curl

    def check():
        out = []
        for F in fields:
            zero = abs(_line(F, _ellipse(r, r), flux=flux)) < 1e-8
            # The integrand is not zero if the integral around some small square inside C is not zero.
            e = 0.1 * r
            local = [_line(F, _poly((a, b), (a + e, b), (a + e, b + e), (a, b + e)), flux=flux) for a, b in ((0.3 * r, 0.4 * r), (-0.5 * r, 0.2 * r))]
            out.append(zero and any(abs(w) > 1e-8 for w in local))
        return out
    return Q(
        stem=(rf"Let $C$ be the circle $x^2+y^2={r * r}$, oriented counterclockwise" + (r", with outward unit normal $\mathbf n$" if flux else "") + ". "
              rf'A student claims: "If ${integral}=0$ on this circle, then ${name}=0$ at every point inside $C$." Which field $\mathbf F=\langle f,g\rangle$ shows that the claim is false?'),
        answer=opts[0],
        distractors=[(opts[1], "concept", rf"Here ${name}=0$ everywhere, so this field agrees with the claim."),
                     (opts[2], "concept", rf"Here ${name}=0$ everywhere because the two terms cancel, so this field agrees with the claim."),
                     (opts[3], "misread", rf"Here ${name}$ is a nonzero constant, so the {word} is not zero and the claim says nothing."),
                     (opts[4], "calculation", rf"Here ${name}={tex(op(fields[4]))}$ does not change sign and is zero only along one axis, so the {word} is not zero.")],
        solution=[rf"A counterexample needs ${integral}=0$ but ${name}$ not zero at some point inside $C$.",
                  rf"For {opts[0]}, ${name}={tex(op(good if not flux else fields[0]))}$, which is not identically zero.",
                  "This function is odd in one variable and the disk is symmetric, so its positive and negative parts cancel in the double integral.",
                  rf"The {word} is $0$, so {opts[0]} is a counterexample."],
        idea="A zero integral over one region can come from cancellation. A continuous integrand is forced to be zero only when its integral is zero over every region.",
        hints=[rf"Change the line integral to a double integral of ${name}$ over the disk.", "Look for an integrand that is positive on one half of the disk and negative on the other half."],
        check=check)


# ---------------------------------------------------------------------------
# 14. which line integral is the area
# ---------------------------------------------------------------------------
@family("vec_green.area_form", ["greens-flux"], 2, "equivalent", 75, "Which line integral equals the area?")
def area_form(rng):
    while True:
        N, a = sp.Integer(rng.randint(1, 8)), sp.Integer(nz(rng, -6, 6))
        pairs = [(a, a + N), (a, N - a), (a + N, a), (a, a), (-N, N)]
        if len(set(pairs)) == 5 and all(p and q for p, q in pairs):
            break
    times = "the area" if N == 1 else f"${N}$ times the area"
    opts = [rf"$\oint_C {_form(p * y, q * x)}$" for p, q in pairs]

    def check():
        shapes = [(_ellipse(2, 1, 1, 3), 2 * float(PI)), (_poly((0, 0), (4, 0), (1, 3)), 6.0), (_poly((1, 1), (3, 1), (3, 4), (1, 4)), 6.0)]
        return [all(abs(_line((p * y, q * x), c) - int(N) * area) < 1e-7 for c, area in shapes) for p, q in pairs]
    return Q(
        stem=(r"Let $C$ be any simple closed curve, oriented counterclockwise, that encloses a region $R$. "
              rf"Which line integral equals {times} of $R$ for every such $C$?"),
        answer=opts[0],
        distractors=[(opts[1], "sign", rf"Here $g_x+f_y={N}$, but Green's theorem needs $g_x-f_y={N}$."),
                     (opts[2], "orientation", rf"Here $g_x-f_y={-N}$, so this gives the negative of the required value."),
                     (opts[3], "concept", r"Here $g_x-f_y=0$, so this integral is zero on every closed curve."),
                     (opts[4], "formula", rf"Here $g_x-f_y={2 * N}$, so this gives twice the required value; the factor $\tfrac12$ is missing.")],
        solution=[r"For $\oint_C f\,dx+g\,dy$, Green's theorem gives $\iint_R(g_x-f_y)\,dA$. A constant integrand gives that constant times the area.",
                  rf"We need $g_x-f_y={N}$. For $f={tex(a * y)}$ and $g={tex((a + N) * x)}$: $g_x-f_y={a + N}-\left({a}\right)={N}$.",
                  rf"The answer is {opts[0]}."],
        idea=r"Every field with $g_x-f_y=1$ gives an area formula. A constant value $g_x-f_y=N$ gives $N$ times the area.",
        hints=["Write each line integral as a double integral.", "What is the double integral of a constant over $R$?"],
        check=check)


# ---------------------------------------------------------------------------
# 15. a path that crosses itself
# ---------------------------------------------------------------------------
@family("vec_green.two_loops", ["greens-circulation"], 5, "unfamiliar", 180, "A closed path with two loops in opposite directions")
def two_loops(rng):
    while True:
        p, q, s, w = (rng.randint(1, 5) for _ in range(4))
        a, b, c = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -3, 3)
        A1, A2, k = sp.Rational(p * q, 2), sp.Rational(s * w, 2), b - a
        F = (c * x**2 + a * y, b * x + c * y)
        ans = k * (A1 - A2)
        wrong = [k * (A1 + A2), k * (A2 - A1), k * A1, (a + b) * (A1 - A2)]
        if k and A1 != A2 and _distinct([ans, *wrong]):
            break
    path = [(0, 0), (p, 0), (p, q), (0, 0), (-s, 0), (-s, w)]
    return Q(
        stem=(rf"A closed path $C$ is made of line segments: $(0,0)\to({p},0)\to({p},{q})\to(0,0)\to(-{s},0)\to(-{s},{w})\to(0,0)$. "
              rf"For $\mathbf F={vec(F)}$, find $\oint_C\mathbf F\cdot d\mathbf r$."),
        answer=ans,
        distractors=[(wrong[0], "orientation", "This adds both areas, but the two loops have opposite orientations."),
                     (wrong[1], "orientation", "Both orientations are reversed: the right loop is the counterclockwise one."),
                     (wrong[2], "region", "This counts only the right triangle; the left triangle also contributes."),
                     (wrong[3], "formula", r"This uses $g_x+f_y$ in place of $g_x-f_y$.")],
        solution=[r"The path visits $(0,0)$ in the middle, so split it into two simple closed triangles.",
                  rf"The right triangle is counterclockwise with area ${tex(A1)}$. The left triangle is clockwise with area ${tex(A2)}$.",
                  rf"$g_x-f_y={b}-\left({a}\right)={k}$, so the right loop gives ${tex(k * A1)}$ and the left loop gives ${tex(-k * A2)}$.",
                  rf"The total is ${tex(ans)}$."],
        idea="Green's theorem needs a simple curve. Split a path that meets itself into simple loops and give each loop its own sign.",
        hints=["Sketch the path. Where does it pass through a point that it already visited?", "Find the orientation of each triangle separately."],
        check=lambda: _line(F, _poly(*path)))
