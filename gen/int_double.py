"""Double integrals, averages, regions, and volumes (Briggs, Sections 16.1–16.2).

Computational answers use exact arithmetic; independent checks use quadrature.
Setup questions test each candidate against moments of the stated region.
"""

import sympy as sp
from scipy.integrate import quad

from gen.core import Q, family, tex


x, y = sp.symbols("x y", real=True)


def _distinct(values):
    return len({sp.simplify(v) for v in values}) == 5


def _close(a, b):
    return abs(float(a) - float(b)) < 1e-8 * max(1, abs(float(b)))


def _integral(f, outer, lo, hi, inner, bottom, top):
    """Numerically integrate the actual integrand, not its antiderivative."""
    fun = sp.lambdify((outer, inner), f, "math")
    low = sp.lambdify(outer, bottom, "math")
    high = sp.lambdify(outer, top, "math")
    return quad(
        lambda t: quad(lambda s: fun(t, s), low(t), high(t),
                       epsabs=1e-9, epsrel=1e-10)[0],
        float(lo), float(hi), epsabs=1e-9, epsrel=1e-10,
    )[0]


def _value_check(f, bounds, candidates, divisor=1):
    def check():
        actual = _integral(f, *bounds) / float(divisor)
        return [_close(candidate, actual) for candidate in candidates]
    return check


def _moment_check(original, candidates):
    """A correct setup has the original limits; moments refute the other four.

    Constant area alone would miss reflected or displaced regions.
    """
    def check():
        moments = (sp.Integer(1), x, y, x * y)
        target = [_integral(f, *original) for f in moments]
        return [all(_close(_integral(f, *bounds), actual)
                    for f, actual in zip(moments, target))
                for bounds in candidates]
    return check


def _equations(label, values):
    return [rf"${label}={tex(value)}$" for value in values]


@family("int_double.rectangle_product", ["double-rect"], 1, "compute", 90,
        "Separate a product over a rectangle")
def rectangle_product(rng):
    while True:
        a, b = rng.randint(2, 5), rng.randint(2, 5)
        c, d = rng.randint(1, 4), rng.randint(1, 4)
        ix, iy = sp.Rational(a * a, 2) + c * a, sp.Rational(b * b, 2) + d * b
        answer = ix * iy
        wrong = [answer / (a * b), ix + iy, sp.Rational(a * a * b * b, 4), 2 * answer]
        if _distinct([answer, *wrong]):
            break
    f = (x + c) * (y + d)
    return Q(
        stem=rf"Let $R=[0,{a}]\times[0,{b}]$. Evaluate $\iint_R {tex(f)}\,dA$.",
        answer=answer,
        distractors=[(wrong[0], "formula", "This divides by the area and gives the average instead of the integral."),
                     (wrong[1], "algebra", "This adds the two one-variable integrals instead of multiplying them."),
                     (wrong[2], "misread", "This drops both constant shifts and integrates only the product of the coordinates."),
                     (wrong[3], "formula", "This adds the results from both integration orders and counts the same integral twice.")],
        solution=[r"The region is a rectangle and the integrand is a product of separate functions.",
                  rf"The one-variable integrals are ${tex(ix)}$ and ${tex(iy)}$.",
                  rf"Their product gives $\iint_R {tex(f)}\,dA={tex(answer)}$."],
        idea="A product of separate functions can be integrated as a product over a rectangle.",
        hints=["Check whether the integrand separates into a function of each variable.",
               "Integrate each factor on its own interval."],
        check=_integral(f, y, 0, b, x, 0, a))


@family("int_double.odd_symmetry", ["double-rect"], 2, "concept", 75,
        "Cancel only the odd part")
def odd_symmetry(rng):
    while True:
        a, b, c, k = rng.randint(1, 4), rng.randint(2, 4), rng.randint(1, 3), rng.randint(1, 4)
        power = rng.choice([1, 3, 5])
        answer = sp.Rational(4 * k * a * b**3, 3)
        values = [answer, sp.Integer(0), answer / 4,
                  sp.Rational(4 * k * a**3 * b, 3), 3 * answer]
        if _distinct(values):
            break
    f = x**power * (y + c)**2 + k * y**2
    options = _equations("I", values)
    return Q(
        stem=rf"Let $R=[-{a},{a}]\times[-{b},{b}]$ and $I=\iint_R\left({tex(f)}\right)\,dA$. Which value follows from symmetry and a one-variable integral?",
        answer=options[0],
        distractors=[(options[1], "concept", "This treats the entire integrand as odd even though its squared-coordinate term is even."),
                     (options[2], "region", "This integrates the surviving term over only the first quadrant."),
                     (options[3], "coordinates", "This interchanges the coordinate bounds for the surviving squared-coordinate term."),
                     (options[4], "formula", "This uses the maximum of the surviving term times the area instead of its integral.")],
        solution=[rf"The term ${tex(x**power * (y + c)**2)}$ is odd in $x$, so its integral is zero.",
                  rf"Thus $I=({2*a})\int_{{-{b}}}^{{{b}}} {tex(k * y**2)}\,dy={tex(answer)}$."],
        idea="Symmetry cancels the part that is odd in a coordinate with symmetric bounds.",
        hints=["Hold the second coordinate fixed and reflect the first coordinate.",
               "Decide which term survives that reflection."],
        check=_value_check(f, (x, -a, a, y, -b, b), values))


@family("int_double.missing_cross_term", ["double-rect", "pre-algebra"], 2,
        "find-error", 90, "Repair a missing cross term")
def missing_cross_term(rng):
    while True:
        a, b, k = rng.randint(2, 5), rng.randint(2, 5), rng.randint(2, 7)
        answer = sp.Rational(k * a**2 * b**2, 2)
        wrong = [sp.Integer(0),
                 sp.Rational(k * a**2 * b**2, 4),
                 sp.Rational(2 * k * a**3 * b**3, 9),
                 sp.Integer(k * a * b * (a + b))]
        if _distinct([answer, *wrong]):
            break
    f, g = (x + k * y)**2, x**2 + k**2 * y**2
    return Q(
        stem=rf"On $R=[0,{a}]\times[0,{b}]$, to evaluate $\iint_R {tex(f)}\,dA$, a student replaces the integrand by $g(x,y)={tex(g)}$ and computes $\iint_R g(x,y)\,dA$ instead. What value must be added to the student's integral to obtain $\iint_R {tex(f)}\,dA$?",
        answer=answer,
        distractors=[(wrong[0], "algebra", "This assumes the square of a sum equals the sum of the squares, so no correction is needed."),
                     (wrong[1], "algebra", "This includes only one cross term instead of two before integrating over the rectangle."),
                     (wrong[2], "algebra", "This squares both coordinate factors in the cross term before integrating over the rectangle."),
                     (wrong[3], "algebra", "This replaces the product of coordinates in the cross term with their sum before integrating over the rectangle.")],
        solution=[rf"Expand the integrand: ${tex(f)}={tex(sp.expand(f))}$, so the omitted cross term is ${tex(2 * k * x * y)}$.",
                  rf"By linearity, the missing integral is $\iint_R {tex(2 * k * x * y)}\,dA={2 * k} \cdot \left(\int_0^{{{a}}}x\,dx\right)\left(\int_0^{{{b}}}y\,dy\right)={2 * k} \cdot {tex(sp.Rational(a**2, 2))} \cdot {tex(sp.Rational(b**2, 2))}={tex(answer)}$."],
        idea="Expand a square before using linearity; omitting the cross term changes the double integral by the integral of that term.",
        hints=["Expand the squared integrand and compare it with the student's integrand.",
               "Integrate the missing term over the rectangle using linearity."],
        check=_integral(f, y, 0, b, x, 0, a) - _integral(g, y, 0, b, x, 0, a))


@family("int_double.rectangle_average", ["average-value", "double-rect"], 2,
        "compute", 105, "Average of a nonconstant density")
def rectangle_average(rng):
    while True:
        a, b, c, d = (rng.randint(2, 5) for _ in range(4))
        answer = sp.Rational(c * a*a, 3) + sp.Rational(d * b, 2)
        total = a * b * answer
        wrong = [total, total / (a + b), sp.Rational(c * a*a, 4) + sp.Rational(d * b, 2),
                 sp.Integer(c * a*a + d * b)]
        if _distinct([answer, *wrong]):
            break
    f = c * x**2 + d * y
    inner = b * c * x**2 + sp.Rational(d * b * b, 2)
    return Q(
        stem=rf"Find the average value of $f(x,y)={tex(f)}$ on $R=[0,{a}]\times[0,{b}]$ with respect to area.",
        answer=answer,
        distractors=[(wrong[0], "formula", "This gives the total integral without dividing by the area."),
                     (wrong[1], "formula", "This divides by the sum of the side lengths instead of the area."),
                     (wrong[2], "theorem", "This uses the value at the center even though the function is quadratic."),
                     (wrong[3], "concept", "This uses the maximum corner value instead of the average.")],
        solution=[rf"The area of $R$ is ${a}\cdot{b}={a*b}$.",
                  rf"Compute the double integral: $\iint_R \left({tex(f)}\right)\,dA=\int_0^{{{a}}}\int_0^{{{b}}}\left({tex(f)}\right)\,dy\,dx=\int_0^{{{a}}}\left({tex(inner)}\right)\,dx={tex(total)}$.",
                  rf"Therefore $f_{{\mathrm{{avg}}}}=\frac{{1}}{{{a*b}}}\iint_R f\,dA={tex(answer)}$."],
        idea="Average value is total integral divided by area, not generally the value at the center.",
        hints=["Find the area before computing the integral.",
               "Divide the integral by that area."],
        check=_integral(f, y, 0, b, x, 0, a) / _integral(sp.Integer(1), y, 0, b, x, 0, a))


@family("int_double.patch_average", ["average-value"], 3, "compute", 90,
        "Weight patch averages by their areas")
def patch_average(rng):
    while True:
        m, n = rng.randint(2, 6), rng.randint(2, 6)
        p, q = rng.randint(1, 8), rng.randint(1, 8)
        answer = sp.Rational(m * p + n * q, m + n)
        wrong = [sp.Rational(p + q, 2), sp.Integer(m*p + n*q),
                 sp.Rational(m*p + n*q, m*n), sp.Integer(q)]
        if m != n and p != q and _distinct([answer, *wrong]):
            break
    return Q(
        stem=rf"A region $R$ is the union of two patches with disjoint interiors and a shared boundary of area zero. Their areas are ${m}$ and ${n}$, and the average values of an integrable function $f$ on the two patches are ${p}$ and ${q}$, respectively. Find the average value of $f$ on $R$.",
        answer=answer,
        distractors=[(wrong[0], "concept", "This weights the two patch averages equally despite their unequal areas."),
                     (wrong[1], "formula", "This finds the total integral but does not divide by the total area."),
                     (wrong[2], "formula", "This multiplies the two patch areas instead of adding them in the denominator."),
                     (wrong[3], "misread", "This uses only the average on the second patch.")],
        solution=[rf"Multiplying each patch's average by its area gives the two patch integrals ${m}\cdot{p}={m*p}$ and ${n}\cdot{q}={n*q}$.",
                  rf"The average on their union is $\frac{{{m*p+n*q}}}{{{m+n}}}={tex(answer)}$."],
        idea="Averages on unequal patches must be weighted by patch area.",
        hints=["Recover each patch's integral from its average and area.",
               "Both integrals and areas add across the two patches."],
        # Replace each patch by a unit-height strip with the same area and
        # constant mean, then independently integrate this representative.
        check=quad(lambda t: p if t < m else q, 0, m+n, points=[m])[0]
              / quad(lambda t: 1, 0, m+n)[0])


@family("int_double.affine_centroid", ["average-value", "double-general"], 3,
        "theorem-choice", 90, "Average an affine function on a triangle")
def affine_centroid(rng):
    while True:
        a, b, c, d, e = (rng.randint(1, 6) for _ in range(5))
        f = c * x + d * y + e
        points = [sp.Tuple(sp.Rational(a, 3), sp.Rational(b, 3)),
                  sp.Tuple(sp.Rational(a, 2), sp.Rational(b, 2)),
                  sp.Tuple(a, 0), sp.Tuple(0, 0),
                  sp.Tuple(sp.Rational(a, 4), sp.Rational(b, 4))]
        values = [f.subs({x: pt[0], y: pt[1]}) for pt in points]
        if _distinct(values):
            break
    options = [rf"$f_{{\mathrm{{avg}}}}=f\left({tex(pt[0])},{tex(pt[1])}\right)$" for pt in points]
    bounds = (x, 0, a, y, 0, b * (1 - x / a))

    def check():
        actual = _integral(f, *bounds) / _integral(sp.Integer(1), *bounds)
        return [_close(value, actual) for value in values]

    return Q(
        stem=rf"Let $R$ be the filled triangle with vertices $(0,0)$, $({a},0)$ and $(0,{b})$, and let $f(x,y)={tex(f)}$. Which evaluation gives the area average of $f$ on $R$?",
        answer=options[0],
        distractors=[(options[1], "region", "This uses the center of the bounding rectangle instead of the triangle's centroid."),
                     (options[2], "concept", "This uses one vertex instead of averaging over the region."),
                     (options[3], "concept", "This keeps only the constant term and discards the coordinate contributions."),
                     (options[4], "formula", "This divides the sums of vertex coordinates by four instead of three.")],
        solution=[rf"The triangle's centroid is $\left({tex(points[0][0])},{tex(points[0][1])}\right)$.",
                  r"For an affine function, averaging the function equals evaluating it at the area centroid.",
                  options[0]],
        idea="An affine function has its area average at the area centroid.",
        hints=["Use linearity of the average for the constant and coordinate terms.",
               "The average coordinates describe the centroid of the filled region."],
        check=check)


@family("int_double.triangle_moment", ["double-general"], 2, "compute", 120,
        "Integrate a mixed term over a triangle")
def triangle_moment(rng):
    while True:
        a, b, k = rng.randint(2, 5), rng.randint(2, 5), rng.randint(2, 5)
        answer = sp.Rational(k * a*a * b*b, 24)
        wrong = [6 * answer, 3 * answer, answer / k, 2 * answer]
        if _distinct([answer, *wrong]):
            break
    f = k * x * y
    return Q(
        stem=rf"Let $R=\{{(x,y):x\geq0,\ y\geq0,\ x/{a}+y/{b}\leq1\}}$. Evaluate $\iint_R {tex(f)}\,dA$.",
        answer=answer,
        distractors=[(wrong[0], "region", "This integrates over the entire bounding rectangle."),
                     (wrong[1], "concept", "This takes half the rectangle's integral even though the integrand is not constant."),
                     (wrong[2], "misread", "This omits the coefficient of the mixed-coordinate term."),
                     (wrong[3], "calculation", "This omits the factor of one half when integrating the inner linear term.")],
        solution=[rf"Use $0\leq x\leq {a}$ and $0\leq y\leq {b}(1-x/{a})$.",
                  rf"The inner integral gives $\frac{{{k*b*b}}}{{2}}x(1-x/{a})^2$.",
                  rf"Expanding and integrating from $0$ to ${a}$ gives ${tex(answer)}$."],
        idea="A slanted edge makes one integration limit depend on the other coordinate.",
        hints=["Solve the slanted boundary equation for the inner coordinate.",
               "Integrate the inner linear term before expanding the remaining polynomial."],
        check=_integral(f, y, 0, b, x, 0, a * (1 - y / b)))


@family("int_double.parabolic_strip", ["double-general"], 3, "compute", 120,
        "Integrate between a parabola and a line")
def parabolic_strip(rng):
    while True:
        s, k = rng.randint(2, 5), rng.randint(1, 5)
        h = s*s
        answer = sp.Rational(2 * k * s**5, 5)
        wrong = [sp.Rational(k * s**5, 2),
                 sp.Rational(k, 2) * (s**5 - sp.Rational(s**3, 3)),
                 -answer, sp.Rational(2 * k * s**5, 3)]
        if _distinct([answer, *wrong]):
            break
    return Q(
        stem=rf"Let $R=\{{(x,y):0\leq x\leq {s},\ x^2\leq y\leq {h}\}}$. Evaluate $\iint_R {tex(k * y)}\,dA$.",
        answer=answer,
        distractors=[(wrong[0], "region", "This replaces the parabolic lower boundary by the horizontal axis."),
                     (wrong[1], "calculation", "This substitutes the lower bound into the squared term without squaring that bound."),
                     (wrong[2], "orientation", "This subtracts the upper-bound contribution from the lower-bound contribution."),
                     (wrong[3], "concept", "This multiplies the area by the maximum integrand value instead of integrating.")],
        solution=[rf"Integrating in $y$ gives $\frac{{{k}}}{{2}}({h*h}-x^4)$.",
                  rf"Then $\frac{{{k}}}{{2}}\int_0^{{{s}}}({h*h}-x^4)\,dx={tex(answer)}$."],
        idea="Substitute the entire boundary expression into the inner antiderivative.",
        hints=["Integrate with respect to the coordinate that has variable bounds.",
               "Square the lower bound when evaluating the inner antiderivative."],
        check=_integral(k*y, y, 0, h, x, 0, sp.sqrt(y)))


@family("int_double.reverse_parabola", ["order-reversal", "double-general"], 3,
        "order-change", 120, "Reverse the order below a parabola")
def reverse_parabola(rng):
    while True:
        a, k = rng.randint(2, 5), rng.randint(1, 4)
        root, ceiling = sp.sqrt(y / k), k*a*a
        bounds = [(y, 0, ceiling, x, root, a),
                  (y, 0, ceiling, x, 0, root),
                  (y, 0, k*a, x, root, a),
                  (y, 0, ceiling, x, y / (k*a), a),
                  (y, 0, ceiling, x, a, root)]
        options = [rf"$\int_0^{{{upper}}}\int_{{{tex(low)}}}^{{{tex(high)}}} f(x,y)\,dx\,dy$"
                   for _, _, upper, _, low, high in bounds]
        if len(set(options)) == 5:
            break
    return Q(
        stem=rf"Let $f$ be any continuous real function on $[0,{a}]\times[0,{ceiling}]$. Reverse the order of $\int_0^{{{a}}}\int_0^{{{tex(k * x**2)}}} f(x,y)\,dy\,dx$, preserving the region and the value for every such $f$.",
        answer=options[0],
        distractors=[(options[1], "region", "This takes the part to the left of the parabola instead of the part to its right."),
                     (options[2], "region", "This forgets to square the endpoint when finding the outer upper bound."),
                     (options[3], "region", "This replaces the curved boundary by the straight line joining its endpoints."),
                     (options[4], "orientation", "This reverses the inner limits and changes the sign of the integral.")],
        solution=[rf"The full vertical range is $0\leq y\leq {ceiling}$.",
                  rf"At fixed $y$, the original inequality $y\leq {tex(k * x**2)}$ with $x\geq0$ gives ${tex(root)}\leq x\leq {a}$.",
                  options[0]],
        idea="Reverse the order by describing the same points with slices in the other direction.",
        hints=["Find the largest value of the second coordinate in the original region.",
               "A horizontal slice starts on the parabola and ends on the right vertical boundary."],
        check=_moment_check((x, 0, a, y, 0, k*x*x), bounds))


@family("int_double.triangle_setup", ["double-general"], 1, "region", 75,
        "Set up vertical slices of a triangle")
def triangle_setup(rng):
    while True:
        a, b = rng.randint(2, 7), rng.randint(2, 7)
        edge = b * (1 - x / a)
        bounds = [(x, 0, a, y, 0, edge),
                  (x, 0, a, y, 0, b * (1 + x / a)),
                  (x, 0, a, y, 0, b*x/a),
                  (x, 0, a, y, 0, sp.Integer(b)),
                  (x, 0, a, y, edge, 0)]
        options = [rf"$\int_0^{{{a}}}\int_{{{tex(low)}}}^{{{tex(high)}}} f(x,y)\,dy\,dx$"
                   for _, _, _, _, low, high in bounds]
        if len(set(options)) == 5:
            break
    return Q(
        stem=rf"Let $R$ be the filled triangle with vertices $(0,0)$, $({a},0)$ and $(0,{b})$. Assume $f$ is continuous on $[0,{a}]\times[0,{2*b}]$. Which integral equals $\iint_R f\,dA$ for every such $f$, using $dy\,dx$?",
        answer=options[0],
        distractors=[(options[1], "sign", "This gives the slanted edge a positive slope instead of a negative slope."),
                     (options[2], "region", "This uses the rising diagonal and selects a different triangle."),
                     (options[3], "region", "This integrates over the bounding rectangle instead of the triangle."),
                     (options[4], "orientation", "This reverses the inner limits and produces the negative of the requested integral.")],
        solution=[rf"The slanted edge through $({a},0)$ and $(0,{b})$ is $y={tex(edge)}$.",
                  rf"Vertical slices have $0\leq y\leq {tex(edge)}$ and $0\leq x\leq {a}$.",
                  options[0]],
        idea="Inner limits describe a slice; outer limits describe the range of slices.",
        hints=["Find the equation of the edge joining the two nonzero intercepts.",
               "Follow a vertical segment from the lower edge to the upper edge."],
        check=_moment_check((y, 0, b, x, 0, a * (1 - y/b)), bounds))


@family("int_double.plane_tetrahedron", ["volume-between", "double-general"], 3,
        "compute", 120, "Volume under a plane in the first octant")
def plane_tetrahedron(rng):
    while True:
        a, b, h = (rng.randint(2, 6) for _ in range(3))
        answer = sp.Rational(a*b*h, 6)
        wrong = [3*answer, 6*answer, 2*answer, -answer]
        if _distinct([answer, *wrong]):
            break
    top = h * (1 - x/a - y/b)
    return Q(
        stem=rf"Find the ordinary geometric volume of the solid in the first octant bounded by the coordinate planes and $x/{a}+y/{b}+z/{h}=1$.",
        answer=answer,
        distractors=[(wrong[0], "concept", "This multiplies the triangular base area by the maximum height."),
                     (wrong[1], "region", "This uses the full box determined by the three intercepts."),
                     (wrong[2], "formula", "This applies the pyramid factor to the bounding rectangle instead of the triangular base."),
                     (wrong[3], "orientation", "This subtracts the top surface from the bottom surface.")],
        solution=[rf"In the $xy$-plane ($z=0$), the shadow is the triangle $R$ with $0\leq x\leq {a}$ and $0\leq y\leq {tex(b * (1 - x / a))}$, of area $\frac{{{a*b}}}{{2}}$.",
                  rf"Solving the plane for $z$ gives $z={tex(top)}$, so $V=\int_0^{{{a}}}\int_0^{{{tex(b * (1 - x / a))}}}\left({tex(top)}\right)\,dy\,dx$.",
                  rf"Evaluating the integral (or using the pyramid volume $\frac13\cdot\frac{{{a*b}}}{{2}}\cdot {h}$) gives $V={tex(answer)}$."],
        idea="A plane above a triangular shadow forms a tetrahedron; a height integral gives the same volume.",
        hints=["Find the shadow of the solid on the $xy$-plane.",
               "Use either a pyramid formula or the integral of the plane's height."],
        check=_integral(top, x, 0, a, y, 0, b*(1-x/a)))


@family("int_double.paraboloid_lens", ["volume-between", "polar-integrals"], 4,
        "multi-topic", 150, "Volume between opposing paraboloids")
def paraboloid_lens(rng):
    while True:
        s, c = rng.randint(2, 4), rng.randint(1, 6)
        h = c + 2*s*s
        answer = sp.pi * s**4
        wrong = [2*answer, sp.Rational(3, 2)*answer, sp.pi*s*s, -answer]
        if _distinct([answer, *wrong]):
            break
    top, bottom = h-x*x-y*y, c+x*x+y*y
    return Q(
        stem=rf"Find the ordinary geometric volume of the bounded solid between $z={tex(top)}$ (upper surface) and $z={tex(bottom)}$ (lower surface). The shadow consists of all points where the upper surface is at least the lower surface.",
        answer=answer,
        distractors=[(wrong[0], "concept", "This uses the maximum gap as a constant height over the disk."),
                     (wrong[1], "misread", "This drops the quadratic terms of the lower surface while keeping the original shadow."),
                     (wrong[2], "formula", "This gives the area of the shadow without integrating the height."),
                     (wrong[3], "orientation", "This integrates lower surface minus upper surface.")],
        solution=[rf"Equality of the surfaces gives $x^2+y^2={s*s}$, so the shadow is the disk of radius ${s}$.",
                  rf"The gap is ${2*s*s}-2r^2$ in polar coordinates, with $dA=r\,dr\,d\theta$.",
                  rf"Thus $V=\int_0^{{2\pi}}\int_0^{{{s}}}({2*s*s}-2r^2)r\,dr\,d\theta={tex(answer)}$."],
        idea="Find the intersection first, then integrate upper minus lower over the resulting shadow.",
        hints=["Set the two surface heights equal to find the shadow's boundary.",
               "The height depends only on distance from the origin."],
        # Cartesian quadrature independently checks the polar calculation.
        check=_integral(top-bottom, x, -s, s, y, -sp.sqrt(s*s-x*x), sp.sqrt(s*s-x*x)))


@family("int_double.crossing_surfaces", ["volume-between"], 4,
        "sign-orientation", 120, "Split where the upper surface changes")
def crossing_surfaces(rng):
    while True:
        c, b = rng.randint(1, 5), rng.randint(2, 5)
        a = rng.choice([3, 4, 5]) * c
        # Exact fingerprints ensure the five displayed volume expressions differ.
        values = [sp.Rational(b, 2)*(c*c+(a-c)**2),
                  sp.Rational(b, 2)*a*(a-2*c),
                  -sp.Rational(b, 2)*a*(a-2*c),
                  sp.Rational(b, 2)*a*(a+2*c), sp.Rational(b*c*c, 2)]
        options = [rf"${b}\int_0^{{{c}}}({c}-x)\,dx+{b}\int_{{{c}}}^{{{a}}}(x-{c})\,dx$",
                   rf"${b}\int_0^{{{a}}}(x-{c})\,dx$",
                   rf"${b}\int_0^{{{a}}}({c}-x)\,dx$",
                   rf"${b}\int_0^{{{a}}}(x+{c})\,dx$",
                   rf"${b}\int_0^{{{c}}}({c}-x)\,dx$"]
        if _distinct(values) and len(set(options)) == 5:
            break

    def check():
        actual = quad(lambda u: quad(lambda v: max(u, c) - min(u, c), 0, b)[0],
                      0, a, points=[c])[0]
        evaluated = [
            b * quad(lambda t: c - t, 0, c)[0] + b * quad(lambda t: t - c, c, a)[0],
            b * quad(lambda t: t - c, 0, a)[0],
            b * quad(lambda t: c - t, 0, a)[0],
            b * quad(lambda t: t + c, 0, a)[0],
            b * quad(lambda t: c - t, 0, c)[0],
        ]
        return [_close(val, actual) for val in evaluated]

    return Q(
        stem=rf"Over every point of $R=[0,{a}]\times[0,{b}]$, a solid contains all heights between $z=x$ and $z={c}$. Which expression gives its ordinary geometric volume?",
        answer=options[0],
        distractors=[(options[1], "orientation", "This assumes the sloped plane is above the horizontal plane on the entire rectangle."),
                     (options[2], "orientation", "This assumes the horizontal plane is above the sloped plane on the entire rectangle."),
                     (options[3], "formula", "This adds the surface heights instead of taking their nonnegative difference."),
                     (options[4], "region", "This includes only the part where the horizontal plane is uppermost.")],
        solution=[rf"The surfaces cross at $x={c}$, so their order changes inside the rectangle.",
                  rf"The height is ${c}-x$ on the left and $x-{c}$ on the right; integration in $y$ supplies a factor of ${b}$.",
                  options[0]],
        idea="Geometric volume uses a nonnegative height and may require splitting the shadow.",
        hints=["Locate the line where the two surfaces have equal height.",
               "Check which surface is higher on each side of that line."],
        check=check)


@family("int_double.scaled_volume", ["volume-between"], 5, "unfamiliar", 150,
        "Transfer volume under separate spatial scalings")
def scaled_volume(rng):
    while True:
        a, b, h = (rng.randint(2, 5) for _ in range(3))
        c = rng.randint(1, 7)
        factors = [sp.Integer(a*b*h), sp.Integer(a*b), sp.Integer(h),
                   sp.Integer((a+b)*h), sp.Rational(a*b, h)]
        if _distinct(factors):
            break
    options = [rf"$V_{{\mathrm{{new}}}}={tex(factor)}V$" for factor in factors]

    def check():
        # Test each asserted universal law on two explicit solids.  Compute
        # both volumes directly, without using a scale-factor formula.
        X, Y = sp.symbols("X Y", real=True)
        examples = [(1+x*x+2*y, x+y), (3+x*y+y*y, x*x)]
        ratios = []
        for gap, lower in examples:
            upper = lower + gap
            transformed_top = h*upper.subs({x: X/a, y: Y/b}) + c
            transformed_bottom = h*lower.subs({x: X/a, y: Y/b}) + c
            before = _integral(upper-lower, x, 0, 1, y, 0, 1)
            after = _integral(transformed_top-transformed_bottom, X, 0, a, Y, 0, b)
            ratios.append(after/before)
        return [all(_close(factor, ratio) for ratio in ratios) for factor in factors]

    return Q(
        stem=rf"Let $D$ be a compact planar region with positive area. Continuous surfaces $u(x,y)\geq\ell(x,y)$ enclose volume $V>0$ over $D$. Set $D'=\{{({a}x,{b}y):(x,y)\in D\}}$. Over $D'$ with coordinates $(X,Y)$, use upper surface $z={h}u(X/{a},Y/{b})+{c}$ and lower surface $z={h}\ell(X/{a},Y/{b})+{c}$. Which relation must hold for the new geometric volume $V_{{\mathrm{{new}}}}$?",
        answer=options[0],
        distractors=[(options[1], "formula", "This includes horizontal area scaling but omits the vertical scaling."),
                     (options[2], "formula", "This scales the height but leaves the shadow's area unchanged."),
                     (options[3], "formula", "This adds the horizontal scale factors instead of multiplying them."),
                     (options[4], "formula", "This divides by the vertical scale factor instead of multiplying by it.")],
        solution=[rf"The common vertical translation ${c}$ cancels from upper minus lower, and every height is multiplied by ${h}$.",
                  rf"Each small base rectangle has its side lengths multiplied by ${a}$ and ${b}$, so its area is multiplied by ${a*b}$.",
                  options[0]],
        idea="Horizontal scaling multiplies base area; vertical scaling multiplies height; common vertical translation preserves the gap.",
        hints=["Subtract the transformed surfaces before considering the domain.",
               "Track the two side lengths of a small rectangle in the shadow."],
        check=check)
