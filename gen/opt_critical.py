"""Critical points and optimization (Briggs 3e, section 15.7).

Checks use root counting, changes of coordinates, boundary parametrizations,
or geometric inequalities independently of the worked solutions.  Conceptual
checks retain the mathematical meaning of every displayed option.
"""

import sympy as sp

from gen.core import Q, family, nz, tex


x, y, t = sp.symbols("x y t", real=True)


def _distinct(options):
    return len(set(options)) == 5


def _wrong(values, reasons):
    return [(value, category, reason)
            for value, (category, reason) in zip(values, reasons)]


def _rectangle_candidates(f, left, right, bottom, top):
    """Enumerate corners, stationary edge points, and interior critical points."""
    points = {(sp.sympify(a), sp.sympify(b))
              for a in (left, right) for b in (bottom, top)}
    for a in (left, right):
        for b in sp.solve(sp.diff(f.subs(x, a), y), y):
            if b.is_real and bottom <= b <= top:
                points.add((sp.sympify(a), b))
    for b in (bottom, top):
        for a in sp.solve(sp.diff(f.subs(y, b), x), x):
            if a.is_real and left <= a <= right:
                points.add((a, sp.sympify(b)))
    for point in sp.solve([sp.diff(f, x), sp.diff(f, y)], (x, y), dict=True):
        a, b = point[x], point[y]
        if a.is_real and b.is_real and left <= a <= right and bottom <= b <= top:
            points.add((a, b))
    return {point: f.subs({x: point[0], y: point[1]}) for point in points}


@family("opt_critical.count_grid", ["critical-points"], 2, "compute", 120,
        "Count all combinations of stationary coordinates")
def count_grid(rng):
    while True:
        a, b = [rng.randint(-3, 3) for _ in range(2)]
        p, q = [rng.randint(1, 3) for _ in range(2)]
        u, v = x-a, y-b
        f = u**4/4-p**2*u**2/2+v**4/4-q**2*v**2/2
        answer = sp.Integer(9)
        wrong = list(map(sp.Integer, [4, 6, 3, 1]))
        if _distinct([answer, *wrong]):
            break
    # Sturm root counts do not solve or factor the gradient equations.
    check = sp.Integer(sp.Poly(sp.diff(f, x), x).count_roots(-sp.oo, sp.oo)
                       * sp.Poly(sp.diff(f, y), y).count_roots(-sp.oo, sp.oo))
    return Q(
        stem=rf"Let $f(x,y)={tex(f)}$ on $\mathbb R^2$. How many critical points does $f$ have?",
        answer=answer,
        distractors=_wrong(wrong, [
            ("algebra", "This cancels both linear factors and loses the stationary coordinate at each center."),
            ("concept", "This adds the numbers of coordinate choices instead of forming all pairs."),
            ("concept", "This pairs only matching coordinate choices instead of every possible combination."),
            ("algebra", "This keeps only the two central coordinate values and discards the other roots.")]),
        solution=[rf"$f_x={tex(sp.factor(sp.diff(f, x)))}$ and $f_y={tex(sp.factor(sp.diff(f, y)))}$.",
                  rf"Thus $x\in\{{{a-p},{a},{a+p}\}}$ and $y\in\{{{b-q},{b},{b+q}\}}$.",
                  r"Every combination works, so there are $3\cdot3=9$ critical points."],
        idea="Solve both gradient equations without cancelling factors, then form all coordinate pairs.",
        hints=["Factor each partial derivative completely.", "Each allowed x value can be paired with each allowed y value."],
        check=check)


@family("opt_critical.critical_locus", ["critical-points"], 3, "equivalent", 120,
        "A whole set of critical points")
def critical_locus(rng):
    while True:
        a, b = [nz(rng, -3, 3) for _ in range(2)]
        c = rng.randint(1, 4)
        u, v = x-a, y-b
        f = c*u**2*v**2
        equations = [u*v, u**2+v**2, u, v, u*v-1]
        options = [rf"${tex(e)}=0$" for e in equations]
        if _distinct(options):
            break

    def check():
        # Compare each proposed locus with the actual gradient on witnesses
        # on both lines, at their intersection, and away from both lines.
        derivatives = [sp.diff(f, z) for z in (x, y)]
        probes = [{x: a+i, y: b+j} for i in (-2, -1, 0, 1, 2)
                  for j in (-2, -1, 0, 1, 2)]
        truth = [all(d.subs(pt) == 0 for d in derivatives) for pt in probes]
        return [all(bool(e.subs(pt) == 0) == target
                    for pt, target in zip(probes, truth)) for e in equations]

    return Q(
        stem=rf"Let $f(x,y)={tex(f)}$ on $\mathbb R^2$. Which equation describes exactly all its critical points?",
        answer=options[0],
        distractors=_wrong(options[1:], [
            ("concept", "This requires both centered coordinates to vanish, retaining only the intersection."),
            ("algebra", "This loses the horizontal line of critical points."),
            ("algebra", "This loses the vertical line of critical points."),
            ("algebra", "This replaces a zero product by a product equal to one.")]),
        solution=[rf"The gradient equations are ${tex(sp.diff(f, x))}=0$ and ${tex(sp.diff(f, y))}=0$.",
                  rf"Both hold whenever $x={a}$ or $y={b}$, and cannot hold if both centered coordinates are nonzero.",
                  options[0]],
        idea="A gradient can vanish on curves; critical points need not be isolated.",
        hints=["Check a point on each of the two lines through the center.", "Distinguish a union of lines from their intersection."],
        check=check)


@family("opt_critical.nondifferentiable_minimum", ["critical-points"], 1, "theorem-choice", 75,
        "An extremum without a gradient")
def nondifferentiable_minimum(rng):
    while True:
        a, b = [rng.randint(-3, 3) for _ in range(2)]
        c, d = [rng.randint(1, 4) for _ in range(2)]
        f = c*sp.Abs(x-a)+d*(y-b)**2
        # Each option encodes its local type and its claim about the gradient.
        claims = [("minimum", "undefined"), ("minimum", "zero"), ("maximum", "undefined"),
                  ("saddle", "undefined"), ("not_critical", "undefined")]
        options = [
            "It is a strict local minimum, and the gradient does not exist.",
            "It is a strict local minimum, and the gradient is zero.",
            "It is a strict local maximum, and the gradient does not exist.",
            "It is a saddle point, and the gradient does not exist.",
            "It is not a critical point, and the gradient does not exist."]
        if _distinct(options):
            break

    def check():
        quotient = (f.subs({x: a+t, y: b})-f.subs({x: a, y: b}))/t
        right = sp.limit(quotient, t, 0, dir="+")
        left = sp.limit(quotient, t, 0, dir="-")
        gradient_exists = right == left
        vertical = sp.diff(f, y).subs({x: a, y: b})
        gradient_claims = {"undefined": not gradient_exists,
                           "zero": gradient_exists and right == 0 and vertical == 0,
                           "nonzero": gradient_exists and (right != 0 or vertical != 0)}
        # Exact nearby witnesses distinguish every offered local type;
        # the nonnegative summands certify the minimum beyond the witnesses.
        gaps = [f.subs({x: a+i*h, y: b+j*h})-f.subs({x: a, y: b})
                for h in (sp.Rational(1, 2), sp.Rational(1, 4))
                for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        positive, negative = any(g > 0 for g in gaps), any(g < 0 for g in gaps)
        critical = (not gradient_exists) or (right == 0 and vertical == 0)
        properties = {"minimum": all(g > 0 for g in gaps),
                      "maximum": all(g < 0 for g in gaps),
                      "saddle": positive and negative,
                      "not_critical": not critical}
        return [bool(properties[kind] and gradient_claims[gradient]) for kind, gradient in claims]

    return Q(
        stem=rf"For $f(x,y)={tex(f)}$ on $\mathbb R^2$, which statement is true at $P=({a},{b})$? Use the definition of critical point that includes points where a partial derivative fails to exist.",
        answer=options[0],
        distractors=_wrong(options[1:], [
            ("theorem", "This applies the zero-gradient conclusion without checking differentiability."),
            ("sign", "This reverses the sign of the change away from the center."),
            ("concept", "This mistakes a sharp corner for a saddle even though the function never decreases from the center."),
            ("concept", "This assumes that a missing gradient excludes a point from the critical-point definition.")]),
        solution=[rf"Both terms are nonnegative, and their sum is zero only at $({a},{b})$.",
                  rf"The one-sided slopes in the $x$ direction are $-{c}$ and ${c}$, so $f_x(P)$ does not exist.",
                  options[0]],
        idea="An interior extremum can occur where a partial derivative does not exist.",
        hints=["Compare the value at the center with values elsewhere.", "Check the slopes on the two sides of the absolute value."],
        check=check)


@family("opt_critical.parameter_threshold", ["second-derivative-test"], 3, "reverse", 120,
        "Recover a parameter threshold for a strict minimum")
def parameter_threshold(rng):
    k = sp.Symbol("k", real=True)
    while True:
        b = rng.randint(2, 5)
        a, c = [rng.randint(-2, 2) for _ in range(2)]
        u, v = x-a, y-c
        f = u**2+2*b*u*v+k*v**2
        answer = sp.Integer(b*b)
        wrong = list(map(sp.Integer, [b, 2*b*b, -b*b, 0]))
        if _distinct([answer, *wrong]):
            break
    # Complete the square via a shear; the leftover coefficient changes sign.
    reduced = sp.Poly(sp.expand(f.subs({x: a+t-b*y, y: c+y}, simultaneous=True)), t, y)
    check = sp.solve(reduced.coeff_monomial(y**2), k)[0]
    return Q(
        stem=rf"Let $k\in\mathbb R$ and $f(x,y)={tex(f)}$ on $\mathbb R^2$. The point $({a},{c})$ is a strict local minimum exactly when $k>K$. Find $K$.",
        answer=answer,
        distractors=_wrong(wrong, [
            ("formula", "This replaces the squared coupling coefficient by the coupling coefficient itself in the threshold."),
            ("formula", "This keeps an extra factor of two after simplifying the discriminant inequality."),
            ("sign", "This uses a plus sign instead of a minus sign before the squared mixed partial."),
            ("concept", "This checks only the signs of the pure second partials and ignores the mixed term.")]),
        solution=[rf"At the stated critical point, $f_{{xx}}=2$, $f_{{xy}}={2*b}$, and $f_{{yy}}=2k$.",
                  rf"Thus $D=4k-{4*b*b}$, which is positive exactly when $k>{b*b}$.",
                  rf"At equality the function is a square with an entire line of zeros; below equality $D<0$. Therefore $K={b*b}$."],
        idea="Positive pure second partials alone do not ensure a minimum when a mixed term is present.",
        hints=["Compute the mixed partial as well as the pure partials.", "Check what happens at the equality case before claiming an exact threshold."],
        check=check)


@family("opt_critical.classify_quadratic", ["second-derivative-test"], 2, "concept", 90,
        "Classify a coupled quadratic")
def classify_quadratic(rng):
    names = {
        "min": "A strict local minimum.", "max": "A strict local maximum.",
        "saddle": "A saddle point.", "flat": "A local extremum that is not strict.",
        "regular": "A point that is not critical."}
    reasons = {
        "min": ("sign", "This asserts upward curvature in every direction although at least one direction decreases."),
        "max": ("sign", "This asserts downward curvature in every direction although at least one direction increases."),
        "saddle": ("formula", "This treats the mixed term alone as evidence of a saddle instead of evaluating the discriminant."),
        "flat": ("concept", "This incorrectly assumes that a nonzero mixed term creates a flat direction."),
        "regular": ("concept", "This overlooks that both first partial derivatives vanish at the stated point.")}
    while True:
        a, b = [rng.randint(-3, 3) for _ in range(2)]
        s, r = [nz(rng, -3, 3) for _ in range(2)]
        m = nz(rng, -2, 2)
        f = sp.expand(s*(x-a+m*(y-b))**2+r*(y-b)**2)
        key = "saddle" if s*r < 0 else ("min" if s > 0 else "max")
        keys = [key, *[v for v in names if v != key]]
        options = [names[v] for v in keys]
        if s*r and _distinct(options):
            break

    def check():
        # An invertible shear diagonalizes the actual function, without D.
        u, v = sp.symbols("u v", real=True)
        diagonal = sp.Poly(sp.expand(f.subs({x: a+u-m*v, y: b+v}, simultaneous=True)), u, v)
        coefficients = [diagonal.coeff_monomial(u**2), diagonal.coeff_monomial(v**2)]
        critical = all(sp.diff(f, z).subs({x: a, y: b}) == 0 for z in (x, y))
        lo, hi = min(coefficients), max(coefficients)
        properties = {"min": critical and lo > 0, "max": critical and hi < 0,
                      "saddle": critical and lo < 0 < hi,
                      "flat": critical and lo*hi == 0 and (lo >= 0 or hi <= 0),
                      "regular": not critical}
        return [bool(properties[v]) for v in keys]

    h = sp.hessian(f, (x, y))
    return Q(
        stem=rf"Let $f(x,y)={tex(f)}$ on $\mathbb R^2$. Classify $({a},{b})$.",
        answer=options[0],
        distractors=_wrong(options[1:], [reasons[v] for v in keys[1:]]),
        solution=[rf"Both first partials vanish at $({a},{b})$.",
                  rf"$f_{{xx}}={tex(h[0, 0])}$, $f_{{yy}}={tex(h[1, 1])}$, and $f_{{xy}}={tex(h[0, 1])}$, so $D=f_{{xx}}f_{{yy}}-f_{{xy}}^2={tex(h.det())}$.",
                  options[0]],
        idea="Use the sign of D first; when D is positive, use the sign of the pure second partial.",
        hints=["Verify that the point is critical.", r"Compute $D=f_{xx}f_{yy}-f_{xy}^2$, then apply the second derivative test."],
        check=check)


@family("opt_critical.zero_discriminant", ["second-derivative-test"], 4, "counterexample", 150,
        "A strict minimum despite a zero discriminant")
def zero_discriminant(rng):
    while True:
        a, b = [rng.randint(-3, 3) for _ in range(2)]
        c, d = [rng.randint(1, 4) for _ in range(2)]
        u, v = x-a, y-b
        functions = [c*u**4+d*v**4, c*u**4-d*v**4, -c*u**4-d*v**4,
                     c*u**4, c*u**2+d*v**2]
        options = [rf"$f(x,y)={tex(f)}$" for f in functions]
        if _distinct(options):
            break

    def check():
        results = []
        for f in functions:
            h = sp.hessian(f, (x, y)).subs({x: a, y: b})
            # Independently minimize the homogeneous function on the unit
            # circle, using t = cos(theta)^2, rather than inspecting summands.
            poly = sp.Poly(sp.expand(f.subs({x: x+a, y: y+b}, simultaneous=True)), x, y)
            angular = sum(coefficient*t**(i//2)*(1-t)**(j//2)
                          for (i, j), coefficient in poly.terms())
            candidates = [sp.Integer(0), sp.Integer(1)]
            candidates.extend(root for root in sp.solve(sp.diff(angular, t), t)
                              if root.is_real and 0 <= root <= 1)
            circle_minimum = min(angular.subs(t, value) for value in candidates)
            critical = all(sp.diff(f, z).subs({x: a, y: b}) == 0 for z in (x, y))
            results.append(bool(critical and h.rank() < 2 and circle_minimum > 0))
        return results

    return Q(
        stem=rf"Each proposed function has domain $\mathbb R^2$. Which has a strict local minimum at $P=({a},{b})$ and also has $D(P)=f_{{xx}}(P)f_{{yy}}(P)-f_{{xy}}(P)^2=0$?",
        answer=options[0],
        distractors=_wrong(options[1:], [
            ("sign", "This ignores the negative fourth-power term, which makes one coordinate direction decrease."),
            ("sign", "This confuses a strict maximum with a strict minimum."),
            ("concept", "This overlooks the entire line of equal function values, so the minimum is not strict."),
            ("misread", "This is a strict minimum but has positive discriminant rather than zero discriminant.")]),
        solution=[r"For a sum of fourth powers centered at $P$, all second partials vanish at $P$, so $D(P)=0$.",
                  r"With both coefficients positive, the value at $P$ is zero and every other point has a positive value.",
                  options[0]],
        idea="A zero discriminant is inconclusive; it does not rule out a strict minimum.",
        hints=["The chosen function must satisfy both conditions.", "Check the sign away from the center, including along each coordinate line."],
        check=check)


@family("opt_critical.curved_saddle_path", ["second-derivative-test", "critical-points"], 5, "unfamiliar", 180,
        "A saddle hidden from the coordinate lines")
def curved_saddle_path(rng):
    while True:
        a, b = [rng.randint(-2, 2) for _ in range(2)]
        c = rng.randint(2, 4)
        d = rng.choice([1, 2, 3])
        u, v = x-a, y-b
        f = (v-c*u**2)**2-d*u**4
        slopes = [c, 0, 2*c, -c, 3*c]
        options = [rf"$y={tex(b+m*u**2)}$" for m in slopes]
        if c*c > d and _distinct(options):
            break

    def check():
        horizontal = sp.Poly(sp.expand(f.subs({x: a+t, y: b})), t)
        positive_path = horizontal.LC() > 0 and horizontal.degree() % 2 == 0
        results = []
        for m in slopes:
            restriction = sp.Poly(sp.expand(f.subs({x: a+t, y: b+m*t**2}, simultaneous=True)), t)
            # The lowest nonzero term controls the sign near t=0.
            power, coefficient = min(restriction.terms(), key=lambda item: item[0][0])
            results.append(bool(positive_path and power[0] > 0 and power[0] % 2 == 0 and coefficient < 0))
        return results

    return Q(
        stem=rf"Let $f(x,y)={tex(f)}$ on $\mathbb R^2$. At $P=({a},{b})$, the gradient and $D$ are zero. The value increases from $f(P)=0$ along both coordinate lines through $P$. Which path through $P$ has $f<0$ for every $x\ne {a}$ sufficiently near ${a}$, proving that $P$ is a saddle point?",
        answer=options[0],
        distractors=_wrong(options[1:], [
            ("concept", "This checks only the horizontal coordinate line, which has positive values away from the center."),
            ("algebra", "This doubles the coefficient needed to cancel the squared term."),
            ("sign", "This reverses the sign of the curve needed to cancel the squared term."),
            ("algebra", "This triples the coefficient and leaves a positive fourth-power contribution.")]),
        solution=[rf"On $y={tex(b+c*u**2)}$, the squared term vanishes and $f={tex(-d*u**4)}<0$ away from $P$.",
                  r"There are also positive values arbitrarily close along the coordinate lines, so the point is a saddle.",
                  options[0]],
        idea="Positive values along two lines do not prove a local minimum; a curved path can reveal negative values.",
        hints=["Try to make the squared term vanish.", "Compare that curve with a coordinate line through the same point."],
        check=check)


@family("opt_critical.disk_extrema", ["absolute-extrema"], 3, "region", 150,
        "Linear extrema on a disk")
def disk_extrema(rng):
    while True:
        a, b = rng.choice([(3, 4), (4, 3)])
        a *= rng.choice([-1, 1])
        b *= rng.choice([-1, 1])
        radius, c = rng.randint(1, 4), nz(rng, -4, 4)
        f = a*x+b*y+c
        answer = sp.Tuple(c-5*radius, c+5*radius)
        wrong = [sp.Tuple(c-25*radius, c+25*radius),
                 sp.Tuple(c+5*radius, c-5*radius),
                 sp.Tuple(c, c+5*radius),
                 sp.Tuple(c-4*radius, c+4*radius)]
        if _distinct([answer, *wrong]):
            break
    # Independent boundary calculus using the rational circle parametrization.
    boundary = f.subs({x: radius*(1-t**2)/(1+t**2),
                       y: 2*radius*t/(1+t**2)}, simultaneous=True)
    numerator = sp.together(sp.diff(boundary, t)).as_numer_denom()[0]
    values = [sp.simplify(boundary.subs(t, root)) for root in sp.solve(numerator, t)]
    values.append(f.subs({x: -radius, y: 0}))  # point omitted by the parametrization
    check = sp.Tuple(min(values), max(values))
    return Q(
        stem=rf"Find $(\text{{absolute minimum value}},\text{{absolute maximum value}})$ of $f(x,y)={tex(f)}$ on the closed disk $x^2+y^2\le {radius**2}$.",
        answer=answer,
        distractors=_wrong(wrong, [
            ("formula", "This uses the squared length of the coefficient vector instead of its length."),
            ("misread", "This reverses the requested minimum and maximum."),
            ("concept", "This assumes that the disk center minimizes a nonconstant linear function."),
            ("region", "This checks only the coordinate-axis endpoints of the disk.")]),
        solution=[rf"By Cauchy-Schwarz, $|{tex(a*x+b*y)}|\le\sqrt{{{a*a+b*b}}}\sqrt{{x^2+y^2}}\le {5*radius}$.",
                  rf"Equality occurs at $(x,y)=\pm {tex(sp.Rational(radius, 5))}({a},{b})$, both on the boundary.",
                  rf"Adding ${c}$ gives ${c-5*radius}\le f(x,y)\le {c+5*radius}$, so the requested pair is ${tex(answer)}$."],
        idea="A linear function on a disk reaches its extrema in the two directions parallel to its coefficient vector.",
        hints=["The gradient is nonzero, so the extrema lie on the boundary.", "Use a dot-product bound or parametrize the circle."],
        check=check)


@family("opt_critical.triangle_product", ["absolute-extrema"], 3, "compute", 150,
        "An edge maximum missed by checking vertices")
def triangle_product(rng):
    while True:
        a, b = [rng.randint(2, 8) for _ in range(2)]
        answer = sp.Rational(a*b, 4)
        wrong = [sp.Integer(a*b), sp.Rational(a*b, 2), sp.Integer(0), sp.Rational((a+b)**2, 16)]
        if a != b and _distinct([answer, *wrong]):
            break
    # Lagrange multipliers on the sloping edge, rather than substitution.
    lam = sp.Symbol("lambda", real=True)
    candidates = sp.solve([y-lam/a, x-lam/b, x/a+y/b-1], (x, y, lam), dict=True)
    values = [sp.Integer(0), *[point[x]*point[y] for point in candidates]]
    check = max(values)
    return Q(
        stem=rf"Find the absolute maximum value of $f(x,y)=xy$ on the closed triangle $x\ge0$, $y\ge0$, $\frac{{x}}{{{a}}}+\frac{{y}}{{{b}}}\le1$.",
        answer=answer,
        distractors=_wrong(wrong, [
            ("region", "This uses the corner of the bounding rectangle, which is outside the triangle."),
            ("misread", "This reports the area of the triangle instead of the maximum of the function."),
            ("region", "This checks only the vertices and misses the interior of the sloping edge."),
            ("region", "This replaces the unequal intercepts by their average and optimizes on a different triangle.")]),
        solution=[r"The two coordinate edges have value zero, and the gradient has no zero in the triangle's interior.",
                  rf"On the sloping edge, $y={b}(1-x/{a})$, so $f={tex(b*x-sp.Rational(b,a)*x**2)}$ for $0\le x\le {a}$.",
                  rf"This concave quadratic peaks at $x={tex(sp.Rational(a,2))}$, $y={tex(sp.Rational(b,2))}$, giving the maximum ${tex(answer)}$."],
        idea="A boundary edge can contain an extremum even when every vertex has the same value.",
        hints=["Check the two coordinate edges first.", "Write y in terms of x on the sloping edge and optimize one variable."],
        check=check)


@family("opt_critical.rectangle_outside_center", ["absolute-extrema"], 3, "region", 150,
        "Discard an unconstrained minimum outside a rectangle")
def rectangle_outside_center(rng):
    while True:
        width, height = rng.randint(2, 5), rng.randint(3, 6)
        p, q = width+rng.randint(1, 3), rng.randint(1, height-1)
        k, c = rng.randint(1, 3), rng.randint(1, 5)
        f = (x-p)**2+k*(y-q)**2+c
        low = sp.Integer((p-width)**2+c)
        high = sp.Integer(p*p+k*max(q*q, (height-q)**2)+c)
        answer = sp.Tuple(low, high)
        wrong = [sp.Tuple(c, high),
                 sp.Tuple(low+k*min(q*q, (height-q)**2), high),
                 sp.Tuple(low-c, high-c), sp.Tuple(high, low)]
        if 2*q != height and _distinct([answer, *wrong]):
            break
    values = _rectangle_candidates(f, 0, width, 0, height).values()
    check = sp.Tuple(min(values), max(values))
    far_y = 0 if q > height - q else height
    return Q(
        stem=rf"Find $(\text{{absolute minimum value}},\text{{absolute maximum value}})$ of $f(x,y)={tex(f)}$ on $0\le x\le {width}$, $0\le y\le {height}$.",
        answer=answer,
        distractors=_wrong(wrong, [
            ("region", "This keeps the unconstrained minimum even though its x coordinate is outside the rectangle."),
            ("region", "This checks only corners and misses the minimizing point inside an edge."),
            ("algebra", "This drops the constant term from both extremal function values."),
            ("misread", "This reverses the requested order of the two values.")]),
        solution=[rf"The unconstrained minimum $({p},{q})$ has $x={p}>{width}$, so it lies outside the rectangle; on $[0,{width}]$, $(x-{p})^2$ ranges from ${(p-width)**2}$ (at $x={width}$) to ${p*p}$ (at $x=0$).",
                  rf"On $[0,{height}]$, ${tex(k*(y-q)**2)}$ ranges from $0$ (at $y={q}$) to ${k*max(q*q, (height-q)**2)}$ (at $y={far_y}$).",
                  rf"Adding these independently attained bounds and the constant ${c}$ gives ${tex(answer)}$."],
        idea="An unconstrained stationary point matters only if it belongs to the region; edge interiors must also be checked.",
        hints=["Locate the center of the quadratic relative to the rectangle.", "Find the nearest and farthest allowed coordinate in each direction."],
        check=check)


@family("opt_critical.missing_boundary", ["absolute-extrema"], 2, "find-error", 100,
        "Repair an interior-only extrema argument")
def missing_boundary(rng):
    while True:
        a, b = [rng.randint(-3, 3) for _ in range(2)]
        width, height, k = [rng.randint(1, 3) for _ in range(3)]
        c = rng.randint(1, 6)
        f = c-(x-a)**2-k*(y-b)**2
        corners = {(sp.Integer(a+i*width), sp.Integer(b+j*height))
                   for i in (-1, 1) for j in (-1, 1)}
        center = {(sp.Integer(a), sp.Integer(b))}
        midpoints = {(sp.Integer(a-width), sp.Integer(b)), (sp.Integer(a+width), sp.Integer(b)),
                     (sp.Integer(a), sp.Integer(b-height)), (sp.Integer(a), sp.Integer(b+height))}
        options = ["The absolute minimum occurs exactly at the four corners.",
                   "The absolute minimum occurs exactly at the center.",
                   "The absolute minimum occurs exactly at the four edge midpoints.",
                   "The absolute minimum occurs exactly at every boundary point.",
                   "The absolute minimum is not attained anywhere in the region."]
        if width > 0 and height > 0 and _distinct(options):
            break

    def check():
        values = _rectangle_candidates(f, a-width, a+width, b-height, b+height)
        minimum = min(values.values())
        locations = {point for point, value in values.items() if value == minimum}
        # Constant edge restrictions would be necessary for the entire-boundary claim.
        edge_derivatives = [sp.diff(f.subs(x, a-width), y), sp.diff(f.subs(x, a+width), y),
                            sp.diff(f.subs(y, b-height), x), sp.diff(f.subs(y, b+height), x)]
        claims = [locations == corners, locations == center, locations == midpoints,
                  all(e == 0 for e in edge_derivatives) and all(values[p] == minimum for p in corners),
                  not locations]
        return [bool(claim) for claim in claims]

    return Q(
        stem=rf"On the closed rectangle ${a-width}\le x\le {a+width}$, ${b-height}\le y\le {b+height}$, let $f(x,y)={tex(f)}$. A student finds the only interior critical point $({a},{b})$ and claims it gives both absolute extrema. Which statement correctly identifies the absolute minimum?",
        answer=options[0],
        distractors=_wrong(options[1:], [
            ("sign", "This mistakes the center's maximum for a minimum."),
            ("region", "This maximizes only one of the two squared displacements at a time."),
            ("concept", "This assumes that all points on a rectangle's boundary are equally far from its center."),
            ("theorem", "This overlooks that a continuous function attains its extrema on a closed bounded rectangle.")]),
        solution=[rf"On the rectangle, $|{tex(x-a)}|\le {width}$ and $|{tex(y-b)}|\le {height}$, and minimizing $f$ requires making both subtracted squared terms as large as possible.",
                  rf"Both reach their maximum simultaneously precisely when $|{tex(x-a)}|={width}$ and $|{tex(y-b)}|={height}$, i.e., at the four corners.",
                  options[0]],
        idea="Interior critical points alone do not determine absolute extrema on a closed region.",
        hints=["Is the center a maximum or a minimum?", "Find where both squared displacements are largest."],
        check=check)


@family("opt_critical.closest_plane_distance", ["applied-optimization", "line-plane-relations"], 3, "compute", 150,
        "Distance from a point to a plane")
def closest_plane_distance(rng):
    z = sp.Symbol("z", real=True)
    while True:
        a, b, c = rng.choice([(1, 2, 2), (2, 1, 2), (2, 2, 1)])
        p, q, r = [rng.randint(-3, 3) for _ in range(3)]
        distance = rng.randint(2, 5)
        d = a*p+b*q+c*r+3*distance
        answer = sp.Integer(distance)
        wrong = [sp.Integer(distance**2), sp.Integer(3*distance),
                 sp.Rational(distance, 3), sp.Integer(-distance)]
        if _distinct([answer, *wrong]):
            break
    # Eliminate z and minimize the squared distance in two free coordinates.
    height = (sp.Integer(d)-a*x-b*y)/c
    objective = (x-p)**2+(y-q)**2+(height-r)**2
    critical = sp.solve([sp.diff(objective, x), sp.diff(objective, y)], (x, y), dict=True)[0]
    check = sp.sqrt(sp.simplify(objective.subs(critical)))
    return Q(
        stem=rf"In Euclidean space, find the shortest distance from $P=({p},{q},{r})$ to the entire plane ${tex(a*x+b*y+c*z)}={d}$.",
        answer=answer,
        distractors=_wrong(wrong, [
            ("misread", "This reports the minimized squared distance instead of the distance."),
            ("formula", "This omits division by the length of the plane's normal vector."),
            ("formula", "This divides by the squared length of the normal instead of its length."),
            ("sign", "This omits the absolute value in the distance formula, keeping the negative signed distance.")]),
        solution=[rf"A normal is $\mathbf n=\langle {a},{b},{c}\rangle$, with length $3$.",
                  rf"The magnitude of the normal component from $P$ to the plane is $\frac{{|{a*p+b*q+c*r}-({d})|}}{{3}}={distance}$.",
                  rf"The shortest distance is ${distance}$."],
        idea="The shortest segment to a plane is perpendicular to it; a distance is the square root of a squared distance.",
        hints=["Read a normal vector from the plane equation.", "Alternatively, eliminate one coordinate and minimize the squared distance."],
        check=check)


@family("opt_critical.open_box", ["applied-optimization"], 4, "multi-topic", 240,
        "Maximum-volume box without a lid")
def open_box(rng):
    while True:
        a = rng.randint(1, 5)
        area = 12*a*a
        answer = sp.Tuple(2*a, 2*a, a)
        closed = sp.sqrt(2)*a
        reversed_side = 2*a/sp.sqrt(3)
        wrong = [sp.Tuple(closed, closed, closed),
                 sp.Tuple(reversed_side, reversed_side, 2*reversed_side),
                 sp.Tuple(2*a, 2*a, sp.Rational(a, 2)), sp.Tuple(2*a, 2*a, 2*a)]
        if _distinct([answer, *wrong]):
            break
    # AM--GM on the three positive material contributions gives a global
    # volume bound, with equality iff xy = 2xh = 2yh = area/3.
    bx, by, h = sp.symbols("b_x b_y h", positive=True)
    equality = sp.solve([bx*by-sp.Rational(area, 3), 2*bx*h-sp.Rational(area, 3),
                         2*by*h-sp.Rational(area, 3)], (bx, by, h), dict=True)[0]
    check = sp.Tuple(equality[bx], equality[by], equality[h])
    return Q(
        stem=rf"An open-top rectangular box has positive base lengths $x,y$ and height $h$, all in meters. Its base and four sides use exactly ${area}\ \mathrm{{m}}^2$ of material, with no overlap or waste: $xy+2xh+2yh={area}$. Which ordered triple $(x,y,h)$ maximizes its volume?",
        answer=answer,
        distractors=_wrong(wrong, [
            ("misread", "This solves the closed-box problem by charging material for a lid."),
            ("formula", "This reverses the optimal relation between the height and the square base side while satisfying the area constraint."),
            ("formula", "This counts every side panel twice and therefore halves the height."),
            ("concept", "This assumes a cube after finding the optimal base size, ignoring that the top is open.")]),
        solution=[rf"Eliminate $h$: $V(x,y)=\frac{{xy({area}-xy)}}{{2(x+y)}}$, with $x,y>0$ and $xy<{area}$.",
                  rf"The equations $V_x=V_y=0$ reduce to $x^2+2xy={area}$ and $y^2+2xy={area}$, so $x=y$ and $3x^2={area}$.",
                  r"Volume tends to zero at degenerating boxes and as a base length tends to infinity, so the sole interior critical point gives the global maximum.",
                  rf"The maximizing dimensions are $(x,y,h)={tex(answer)}$ meters."],
        idea="Use the material constraint to eliminate height before optimizing; an open box need not be a cube.",
        hints=["Express the height using the material constraint.", "Subtract the two stationary equations to compare the base lengths.", "Recover the height only after finding the base."],
        check=check)


@family("opt_critical.distance_objective", ["applied-optimization"], 1, "equivalent", 75,
        "Choose an objective that preserves closest points")
def distance_objective(rng):
    distance = sp.Symbol("d", nonnegative=True)
    while True:
        a, c = rng.randint(1, 5), rng.randint(1, 4)
        objectives = [c*distance**2, -c*distance**2, c/(1+distance**2),
                      c*(distance-a)**2, c*(distance**2-a*a)**2]
        options = [rf"$g(d)={tex(g)}$" for g in objectives]
        if _distinct(options):
            break

    def check():
        # Exact distance pairs test the order-preservation claim for each
        # option, including a decreasing interval in every distractor.
        probes = [sp.Integer(0), sp.Rational(a, 2), sp.Integer(a), sp.Integer(2*a), sp.Integer(3*a)]
        return [all(g.subs(distance, right) > g.subs(distance, left)
                    for left, right in zip(probes, probes[1:])) for g in objectives]

    return Q(
        stem=rf"A robot moves in $\mathbb R^2$ toward the target $({a},{c})$. Let $d\ge0$ be its Euclidean distance to that target. Which objective is strictly increasing on the entire interval $[0,\infty)$, so minimizing it always preserves exactly the closest points?",
        answer=options[0],
        distractors=_wrong(options[1:], [
            ("sign", "This reverses the order of distances and favors farther points."),
            ("concept", "This decreases as distance increases, so minimization favors farther points."),
            ("concept", "This favors a specified positive distance rather than the smallest distance."),
            ("concept", "This minimizes deviation from a positive squared distance instead of minimizing distance itself.")]),
        solution=[rf"For $0\le d_1<d_2$, ${c}(d_2^2-d_1^2)={c}(d_2-d_1)(d_2+d_1)>0$." if c > 1
                  else r"For $0\le d_1<d_2$, $d_2^2-d_1^2=(d_2-d_1)(d_2+d_1)>0$.",
                  r"Thus multiplying squared distance by a positive constant preserves every distance comparison.",
                  options[0]],
        idea="A strictly increasing transformation preserves minimizers; a decreasing or shifted objective can change them.",
        hints=["Compare the objective at zero with its value at a small positive distance.", "The claim must hold for every nonnegative distance, not just large ones."],
        check=check)
