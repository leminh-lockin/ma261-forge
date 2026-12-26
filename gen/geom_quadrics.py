"""Cylinders, quadric surfaces, and real level surfaces (Briggs notation)."""

import sympy as sp

from gen.core import Q, family, tex, vec


X = sp.symbols("x y z", real=True)
T = sp.Symbol("t", real=True)


def _distinct(values):
    """All builders reject coincident distractors before constructing a Q."""
    if all(isinstance(v, str) for v in values):
        return len(set(values)) == 5
    return all(
        sp.simplify(a - b) != 0
        if not isinstance(a, sp.Tuple) else a != b
        for i, a in enumerate(values) for b in values[:i]
    )


def _distractors(values, explanations):
    return [(v, category, reason) for v, (category, reason) in zip(values, explanations)]


def _real_roots(expr, variable):
    return [r for r in sp.solve(expr, variable) if r.is_real is True]


@family("geom_quadrics.circular_trace", ["cylinders-traces"], 2,
        "compute", 90, "Radius of a horizontal trace")
def circular_trace(rng):
    x, y, z = X
    while True:
        radius, offset, hyp = rng.choice([(3, 4, 5), (4, 3, 5), (5, 12, 13), (12, 5, 13)])
        scale = rng.choice([1, 2])
        radius, offset, hyp = [scale * n for n in (radius, offset, hyp)]
        weight = rng.choice([1, 2, 3])
        h = rng.choice([-3, -2, -1, 1, 2, 3])
        height = h + sp.Rational(offset, weight)
        answer = sp.Integer(radius)
        wrong = [sp.Integer(radius**2), sp.Integer(hyp),
                 sp.sqrt(hyp**2 + offset**2), sp.Integer(hyp - offset)]
        if _distinct([answer, *wrong]):
            break
    lhs = x*x + y*y + weight**2 * (z - h)**2
    # Independently intersect the trace with its x-axis and measure its diameter.
    intercepts = _real_roots(lhs.subs({y: 0, z: height}) - hyp**2, x)
    check = (max(intercepts) - min(intercepts)) / 2
    return Q(
        stem=rf"In real three-dimensional space, find the radius of the circular trace of "
             rf"${tex(lhs)}={hyp**2}$ in the horizontal plane $z={tex(height)}$.",
        answer=answer,
        distractors=_distractors(wrong, [
            ("algebra", "This reports the squared radius instead of the radius."),
            ("misread", "This uses the equatorial radius and ignores the specified plane."),
            ("sign", "This adds the fixed-coordinate contribution instead of subtracting it."),
            ("algebra", "This takes a difference of lengths instead of a difference of squares.")]),
        solution=[rf"Substitute $z={tex(height)}$ to obtain $x^2+y^2={hyp**2}-{offset**2}$.",
                  rf"Thus $x^2+y^2={radius**2}$, so the radius is ${radius}$."],
        idea="A trace fixes one coordinate; the radius is the square root of the remaining constant.",
        hints=["Substitute the plane equation first.", r"Compare the result with $x^2+y^2=r^2$."],
        check=check)


@family("geom_quadrics.cylinder_direction", ["cylinders-traces"], 1,
        "concept", 60, "Direction of a cylinder")
def cylinder_direction(rng):
    while True:
        missing = rng.randrange(3)
        used = [i for i in range(3) if i != missing]
        a, b = rng.sample([1, 2, 3, 4], 2)
        h, k = rng.randint(-3, 3), rng.randint(-3, 3)
        rhs = rng.randint(2, 9)
        expr = a*(X[used[0]] - h)**2 + b*(X[used[1]] - k)**2 - rhs
        axes = [sp.Tuple(*(int(i == j) for i in range(3))) for j in range(3)]
        directions = [axes[missing], axes[used[0]], axes[used[1]],
                      sp.Tuple(1, 1, 1), sp.Tuple(*(2 if i == missing else 1 for i in range(3)))]
        options = [rf"Parallel to ${vec(d)}$." for d in directions]
        if _distinct(options):
            break

    def check():
        # Test translation invariance of the original equation for every direction.
        return [sp.Poly(sp.expand(expr.subs(
            {v: v + T*d[i] for i, v in enumerate(X)}, simultaneous=True) - expr), *X, T).is_zero
                for d in directions]

    return Q(
        stem=rf"The surface ${tex(expr + rhs)}={rhs}$ lies in real three-dimensional space. "
             r"Which direction is parallel to its straight-line rulings?",
        answer=options[0],
        distractors=_distractors(options[1:], [
            ("coordinates", "This chooses an axis whose coordinate is constrained by the equation."),
            ("coordinates", "This chooses the other constrained axis rather than the missing coordinate."),
            ("concept", "Moving equally in all coordinates changes the constrained coordinates and leaves the cylinder."),
            ("concept", "A direction with transverse components does not stay on this cylinder.")]),
        solution=[rf"The equation does not involve ${tex(X[missing])}$.",
                  "That coordinate can vary freely while the other two stay fixed.", options[0]],
        idea="A missing coordinate makes a cylinder extend parallel to that coordinate axis.",
        hints=["Find the coordinate that is absent.", "Hold both constrained coordinates fixed."],
        check=check)


@family("geom_quadrics.impossible_trace", ["cylinders-traces"], 3,
        "counterexample", 100, "An impossible paraboloid trace")
def impossible_trace(rng):
    x, y, z = X
    k_sym = sp.Symbol("k", real=True)
    while True:
        a, b = rng.sample([1, 2, 3], 2)
        h = rng.randint(-4, 4)
        s = rng.randint(1, 4)
        specs = [
            (z, h + s, "a hyperbola"),
            (z, h, "one point"),
            (z, h - s, "empty"),
            (z, h + 2*s, "an ellipse"),
            (x, s, "a parabola"),
        ]
        options = [rf"The trace in ${tex(var)}={val}$ is {label}." for var, val, label in specs]
        if _distinct(options):
            break
    residual = (x/a)**2 + (y/b)**2 + h - z

    def check():
        results = []
        for var, val, label in specs:
            other = [v for v in X if v != var]
            trace = residual.subs(var, val)
            hess = sp.hessian(trace, other)
            eigenvalues = list(hess.eigenvals().keys())
            rank = hess.rank()
            stationary = sp.solve([sp.diff(trace, v) for v in other], other)
            if rank == 2 and stationary:
                minimum = trace.subs(stationary)
                positive = all(v > 0 for v in eigenvalues)
            else:
                minimum = None
                positive = False
            predicates = {
                "a hyperbola": rank == 2 and any(v < 0 for v in eigenvalues) and any(v > 0 for v in eigenvalues) and minimum != 0,
                "one point": positive and minimum == 0,
                "empty": positive and minimum > 0,
                "an ellipse": positive and minimum < 0,
                "a parabola": rank == 1 and sp.Poly(trace, *other).total_degree() == 2 and not stationary,
            }
            results.append(not bool(predicates[label]))
        return results

    return Q(
        stem=rf"For the real surface $z={tex(residual + z)}$, which proposed trace "
             r"in a plane parallel to a coordinate plane is impossible?",
        answer=options[0],
        distractors=_distractors(options[1:], [
            ("concept", "This overlooks the single vertex at the minimum height."),
            ("sign", "This assumes a real trace exists below the minimum height."),
            ("concept", "This forgets that every horizontal slice above the vertex gives an ellipse."),
            ("concept", "Fixing $x$ leaves $z$ linear and $y$ squared, which gives a parabola.")]),
        solution=[rf"At $z=k$, the trace satisfies ${tex((x/a)**2 + (y/b)**2)}={tex(k_sym - h)}$.",
                  rf"Horizontal traces are empty for $k<{h}$, one point at $k={h}$, and ellipses for $k>{h}$, while fixing $x={s}$ leaves $z$ quadratic in $y$ (a parabola).",
                  options[0]],
        idea="Horizontal slices of an elliptic paraboloid are ellipses, a point, or empty (never hyperbolas), and vertical slices are parabolas.",
        hints=["Fix $z=k$, move the constant to the other side, and inspect the signs of the squared terms.",
               "For a vertical slice $x=c$, see how $z$ depends on $y$."],
        check=check)


@family("geom_quadrics.oblique_section_area", ["cylinders-traces"], 4,
        "multi-topic", 150, "Area of an oblique cylinder section")
def oblique_section_area(rng):
    while True:
        r, slope, h = rng.randint(2, 4), rng.randint(1, 3), rng.randint(-3, 3)
        stretch = sp.sqrt(1+slope*slope)
        answer = sp.pi*r*r*stretch
        wrong = [sp.pi*r*r, sp.pi*r*r*(1+slope*slope),
                 2*sp.pi*r*stretch, sp.pi*r*stretch]
        if _distinct([answer, *wrong]):
            break
    # Independently integrate the surface area element of (rho cos t, rho sin t, slope*rho cos t + h).
    rho = sp.Symbol("rho", positive=True)
    theta = sp.Symbol("theta", real=True)
    surface = sp.Matrix([rho*sp.cos(theta), rho*sp.sin(theta), slope*rho*sp.cos(theta) + h])
    cross = sp.trigsimp(surface.diff(rho).cross(surface.diff(theta)))
    jacobian = sp.sqrt(sp.factor(cross.dot(cross)))
    check = sp.integrate(jacobian, (rho, 0, r), (theta, 0, 2*sp.pi))
    return Q(
        stem=rf"The plane $z={tex(slope*X[0]+h)}$ cuts the solid cylinder $x^2+y^2\leq {r*r}$ "
             r"in real three-dimensional space. Find the area of this planar region, measured in the plane.",
        answer=answer,
        distractors=_distractors(wrong, [
            ("coordinates", "This gives the area of the projection onto the horizontal plane."),
            ("formula", "This uses the squared length stretch instead of the length stretch."),
            ("formula", r"This uses the circle circumference $2\pi r$ instead of the disk area $\pi r^2$ before scaling by the tilt factor."),
            ("formula", "This omits one radius factor from the ellipse area.")]),
        solution=[rf"Along $x=0$ (parallel to the $y$-axis), $y\in[-{r},{r}]$ and $z={h}$, giving semiaxis $b={r}$.",
                  rf"In the perpendicular direction along $y=0$, $x\in[-{r},{r}]$ and $\Delta z={slope}\,\Delta x$, giving semiaxis $a={tex(r*stretch)}$.",
                  rf"The ellipse area is $\pi ab={tex(answer)}$."],
        idea="A tilted plane stretches one diameter of a circular projection into an ellipse axis.",
        hints=["Find the section's semiaxis parallel to the y-axis.",
               "Use the distance formula along the plane for the perpendicular semiaxis."],
        check=check)


@family("geom_quadrics.completed_square_center", ["quadrics"], 2,
        "compute", 100, "Center from an expanded equation")
def completed_square_center(rng):
    while True:
        center = sp.Tuple(*(rng.choice([-3, -2, -1, 1, 2, 3]) for _ in X))
        weights = rng.sample([1, 2, 3, 4], 3)
        radius2 = rng.randint(4, 12)
        poly = sp.expand(sum(w*(v-c)**2 for v, c, w in zip(X, center, weights)) - radius2)
        wrong = [sp.Tuple(*(-c for c in center)), sp.Tuple(*(2*c for c in center)),
                 sp.Tuple(*(w*c for w, c in zip(weights, center))), sp.Tuple(*(c/2 for c in center))]
        if _distinct([center, *wrong]):
            break
    # The center is the unique stationary point of the defining quadratic.
    stationary = sp.solve([sp.diff(poly, v) for v in X], X)
    check = sp.Tuple(*(stationary[v] for v in X))
    return Q(
        stem=rf"Find the center $(x_0,y_0,z_0)$ of the real ellipsoid ${tex(poly)}=0$ "
             r"in the usual Cartesian coordinates.",
        answer=center,
        distractors=_distractors(wrong, [
            ("sign", "This reverses the signs of all three translations."),
            ("algebra", "This forgets to halve the normalized linear coefficients."),
            ("algebra", "This halves the linear coefficients without dividing by the quadratic coefficients."),
            ("algebra", "This halves the correct translations a second time.")]),
        solution=[rf"Completing the three squares gives ${tex(sum(w*(v-c)**2 for v,c,w in zip(X,center,weights)))}={radius2}$.",
                  rf"The center is ${tex(center)}$."],
        idea="In a centered quadric, each squared coordinate measures displacement from the center.",
        hints=["Group the quadratic and linear terms in each coordinate.",
               "Factor out each quadratic coefficient before completing its square."],
        check=check)


@family("geom_quadrics.shifted_classification", ["quadrics"], 3,
        "concept", 120, "Classify a translated quadric")
def shifted_classification(rng):
    while True:
        axis = rng.randrange(3)
        center = [rng.randint(-2, 2) for _ in X]
        lengths = [rng.randint(1, 3) for _ in X]
        rhs = rng.choice([-1, 1])
        signs = [-1 if i == axis else 1 for i in range(3)]
        poly = sp.expand(sum(s*(v-c)**2/a**2 for v,c,a,s in zip(X,center,lengths,signs)) - rhs)
        axis_name = tex(X[axis])
        descriptors = ["one", "two", "ellipsoid", "cone", "paraboloid"]
        correct = "one" if rhs == 1 else "two"
        descriptors.remove(correct)
        descriptors.insert(0, correct)
        labels = {
            "one": rf"A hyperboloid of one sheet with axis parallel to the ${axis_name}$-axis.",
            "two": rf"A hyperboloid of two sheets with axis parallel to the ${axis_name}$-axis.",
            "ellipsoid": "An ellipsoid with axes parallel to the coordinate axes.",
            "cone": rf"An elliptic cone with axis parallel to the ${axis_name}$-axis.",
            "paraboloid": rf"An elliptic paraboloid with axis parallel to the ${axis_name}$-axis.",
        }
        options = [labels[d] for d in descriptors]
        if any(center) and _distinct(options):
            break

    def check():
        # Geometric intercept test, independently locating the center by derivatives.
        stationary = sp.solve([sp.diff(poly, v) for v in X], X)
        counts = []
        for v in X:
            line = poly.subs({u: stationary[u] for u in X if u != v})
            counts.append(len(_real_roots(line, v)))
        hess = sp.hessian(poly, X)
        rank = hess.rank()
        eigs = list(hess.eigenvals().keys())
        transverse = [i for i in range(3) if i != axis]
        predicates = {
            "one": rank == 3 and counts[axis] == 0 and all(counts[i] == 2 for i in transverse),
            "two": rank == 3 and counts[axis] == 2 and all(counts[i] == 0 for i in transverse),
            "ellipsoid": rank == 3 and all(n == 2 for n in counts),
            "cone": rank == 3 and poly.subs(stationary) == 0 and any(v < 0 for v in eigs) and any(v > 0 for v in eigs),
            "paraboloid": rank == 2 and not stationary,
        }
        return [bool(predicates[d]) for d in descriptors]

    reasons = {
        "one": ("sign", "This counts the signs of the squared terms before making the right-hand side positive."),
        "two": ("sign", "This confuses the normalized sign pattern for one sheet with that for two sheets."),
        "ellipsoid": ("concept", "This ignores the opposite signs among the squared coordinate terms."),
        "cone": ("algebra", "This discards the nonzero constant remaining after completing the squares."),
        "paraboloid": ("concept", "This treats a full-rank quadratic as though one coordinate occurred only linearly."),
    }
    centered = sum(s*(v-c)**2/a**2 for v,c,a,s in zip(X,center,lengths,signs))
    norm_step = (
        rf"Multiplying by $-1$ gives ${tex(-centered)}=1$, which has one positive and two negative squared terms."
        if rhs == -1 else
        "With right-hand side $1$, there are two positive squared terms and one negative squared term."
    )
    return Q(
        stem=rf"Classify the real surface ${tex(poly)}=0$ and identify its axis when applicable. "
             r"Use the usual Cartesian coordinates.",
        answer=options[0],
        distractors=_distractors(options[1:], [reasons[d] for d in descriptors[1:]]),
        solution=[rf"Complete the squares to obtain ${tex(centered)}={rhs}$.",
                  norm_step,
                  options[0]],
        idea="Translate first, normalize the constant, and then count positive squared terms.",
        hints=["Complete all three squares.", "Make the right-hand side positive before naming the surface."],
        check=check)


@family("geom_quadrics.parameter_cylinder", ["quadrics"], 4,
        "reverse", 140, "Parameter at which a quadric becomes a cylinder")
def parameter_cylinder(rng):
    x, y, z = X
    lam = sp.Symbol("lambda", real=True)
    while True:
        k = rng.choice([-4, -3, -2, 2, 3, 4])
        rhs = rng.choice([1, 4, 9])
        answer = sp.Integer(k*k)
        wrong = list(map(sp.Integer, [k, 2*k, -k*k, k*k+1]))
        if _distinct([answer, *wrong]):
            break
    poly = x*x + 2*k*x*y + lam*y*y + z*z - rhs
    # A cylinder has a null direction in the quadratic form; use the Hessian.
    singular_values = sp.solve(sp.det(sp.hessian(poly, X)), lam)
    check = singular_values[0]
    return Q(
        stem=rf"For real $\lambda$, consider ${tex(poly+rhs)}={rhs}$ in real three-dimensional space. "
             r"For which unique value of $\lambda$ is this surface an elliptic cylinder with an infinite straight axis?",
        answer=answer,
        distractors=_distractors(wrong, [
            ("algebra", "This uses the half cross-term coefficient without squaring it."),
            ("algebra", "This uses the entire cross-term coefficient as the needed square coefficient."),
            ("sign", "This gives the compensating square term the wrong sign."),
            ("concept", "This leaves a positive square in every independent direction, producing an ellipsoid.")]),
        solution=[rf"Rewrite the equation as $({tex(x+k*y)})^2+(\lambda-{k*k})y^2+z^2={rhs}$.",
                  rf"A free direction occurs exactly when the coefficient of $y^2$ vanishes: $\lambda={k*k}$.",
                  rf"Then $({tex(x+k*y)})^2+z^2={rhs}$ is an elliptic cylinder, so the answer is ${k*k}$."],
        idea="A cylinder appears when a quadratic form loses one constrained direction.",
        hints=["Complete the square involving x and y.", "Find the parameter that removes the remaining y-square term."],
        check=check)


@family("geom_quadrics.rotated_long_axis", ["quadrics"], 5,
        "unfamiliar", 160, "Longest semiaxis of a rotated ellipsoid")
def rotated_long_axis(rng):
    x, y, z = X
    while True:
        a = rng.randint(3, 5)
        b = rng.randint(1, 2)
        c = rng.randint(1, 2)
        sign = rng.choice([-1, 1])
        expr = (x+sign*y)**2/(4*a*a) + (x-sign*y)**2/(4*b*b) + z*z/c**2
        answer = a*sp.sqrt(2)
        wrong = [sp.Integer(2*a), sp.Integer(a), b*sp.sqrt(2), sp.Integer(c)]
        if _distinct([answer, *wrong]):
            break
    # Eigenvalues of the quadratic-form matrix determine principal radii independently.
    matrix = sp.hessian(expr, X) / 2
    check = 1/sp.sqrt(min(matrix.eigenvals()))
    major_comb = tex(x + sign*y)
    z_term = "z^2" if c == 1 else rf"\frac{{z^2}}{{{c*c}}}"
    return Q(
        stem=rf"The real ellipsoid ${tex(expr)}=1$ uses the usual Euclidean distance in Cartesian coordinates. "
             r"Find the length of its longest semiaxis.",
        answer=answer,
        distractors=_distractors(wrong, [
            ("coordinates", rf"This treats the unnormalized expression ${major_comb}$ as a unit-distance coordinate."),
            ("coordinates", rf"This divides the denominator scale by $2$ instead of $\sqrt{{2}}$ when normalizing ${major_comb}$."),
            ("misread", "This reports the shorter semiaxis in the xy-plane."),
            ("misread", "This reports the vertical semiaxis rather than the longest one.")]),
        solution=[rf"Set $u=({major_comb})/\sqrt{{2}}$ and $v=({tex(x-sign*y)})/\sqrt{{2}}$; these are orthonormal coordinates.",
                  rf"Since ${major_comb}=\sqrt{{2}}\,u$ and ${tex(x-sign*y)}=\sqrt{{2}}\,v$, the equation becomes $\frac{{u^2}}{{{2*a*a}}}+\frac{{v^2}}{{{2*b*b}}}+{z_term}=1$.",
                  rf"The semiaxis lengths are ${tex(a*sp.sqrt(2))}$, ${tex(b*sp.sqrt(2))}$, and ${c}$, so the longest is ${tex(answer)}$."],
        idea="Reading semiaxis lengths requires orthonormal coordinates, not arbitrary linear combinations.",
        hints=["Find the length of the coefficient vector for each linear combination of $x$ and $y$.",
               "Normalize those directions to orthonormal coordinates before reading the denominators."],
        check=check)


@family("geom_quadrics.level_through_point", ["level-surfaces"], 1,
        "compute", 70, "Level surface through a point")
def level_through_point(rng):
    x, y, z = X
    while True:
        a, b, c = (rng.randint(1, 3) for _ in range(3))
        d = rng.choice([-3, -2, -1, 1, 2, 3])
        p, q, r = (rng.choice([-2, -1, 1, 2]) for _ in range(3))
        expr = a*x*x + b*y*y - c*z*z + d
        answer = sp.Integer(a*p*p + b*q*q - c*r*r + d)
        wrong = list(map(sp.Integer, [a*p*p+b*q*q+c*r*r+d,
                                     a*p+b*q-c*r+d, int(answer)-d, -int(answer)]))
        if answer and _distinct([answer, *wrong]):
            break
    # Recover the value by integrating the derivative along the segment from 0 to P.
    path = expr.subs({x: T*p, y: T*q, z: T*r})
    check = expr.subs(dict.fromkeys(X, 0)) + sp.integrate(sp.diff(path, T), (T, 0, 1))
    return Q(
        stem=rf"Let $f(x,y,z)={tex(expr)}$ on $\mathbb{{R}}^3$. Find the level value $k$ "
             rf"whose level surface $f(x,y,z)=k$ contains $P{tex(sp.Tuple(p,q,r))}$.",
        answer=answer,
        distractors=_distractors(wrong, [
            ("sign", "This changes the negative squared term into a positive one."),
            ("algebra", "This substitutes coordinates without squaring them."),
            ("misread", "This drops the constant term of the function."),
            ("sign", "This reverses the sign of the entire level value.")]),
        solution=[rf"The required level is $k=f({p},{q},{r})$.",
                  rf"Substitution gives $k={a}({p})^2+{b}({q})^2-{c}({r})^2+({d})={tex(answer)}$."],
        idea="A point lies on exactly the level whose value equals the function at that point.",
        hints=["A level surface is obtained by setting the function equal to a constant.",
               "Evaluate the function at the given point, including its constant term."],
        check=check)


@family("geom_quadrics.logarithmic_levels", ["level-surfaces"], 3,
        "region", 120, "Which logarithmic levels exist?")
def logarithmic_levels(rng):
    x, y, z = X
    while True:
        radius = rng.randint(2, 5)
        h = rng.randint(-3, 3)
        upper = sp.log(radius**2)
        intervals = [sp.Interval(-sp.oo, upper), sp.Interval.open(-sp.oo, upper),
                     sp.Interval(upper, sp.oo), sp.S.Reals, sp.Interval(0, upper)]
        options = [rf"$k\in {tex(i)}$".replace(r"\log", r"\ln") for i in intervals]
        if _distinct(options):
            break
    inside = radius**2 - (x-h)**2 - y*y - z*z
    x_sq = "x^2" if h == 0 else rf"({tex(x-h)})^2"

    def check():
        # Every attainable level has a witness on the line (h+t,0,0).
        # Probe every interval cell and endpoint on which these candidate sets differ.
        probes = [-1, sp.Integer(0), upper/2, upper, upper+1]
        truth = []
        for level in probes:
            roots = _real_roots(radius**2 - T*T - sp.exp(level), T)
            truth.append(any(bool(radius**2 - r*r > 0) for r in roots))
        return [all(bool(interval.contains(level)) == exists
                    for level, exists in zip(probes, truth)) for interval in intervals]

    return Q(
        stem=rf"Let $f(x,y,z)=\ln\!\left({tex(inside)}\right)$ on its real domain "
             rf"${x_sq}+y^2+z^2<{radius**2}$. For which real $k$ is the level set "
             r"$f(x,y,z)=k$ nonempty? Count a single point as nonempty.",
        answer=options[0],
        distractors=_distractors(options[1:], [
            ("region", "This wrongly excludes the level attained at the center of the domain."),
            ("sign", "This reverses the upper bound imposed by nonnegative squared distance."),
            ("concept", "This overlooks the maximum possible logarithm argument."),
            ("concept", "This assumes logarithms of positive numbers cannot be negative.")]),
        solution=[rf"Exponentiating gives ${x_sq}+y^2+z^2={radius**2}-e^k$.",
                  rf"Since $e^k>0$, we automatically have ${radius**2}-e^k<{radius**2}$ (inside the domain), and nonnegativity requires $e^k\leq {radius**2}$; equality gives the center.",
                  options[0]],
        idea="The real domain and nonnegative squared radius determine which levels exist.",
        hints=["Exponentiate the level equation.", "A squared distance can equal zero but cannot be negative."],
        check=check)


@family("geom_quadrics.radical_level_equation", ["level-surfaces"], 2,
        "equivalent", 90, "Convert a radical level into a quadric")
def radical_level_equation(rng):
    while True:
        weights = rng.sample([1, 2, 3, 4], 3)
        d, k = rng.randint(2, 3), rng.randint(4, 7)
        quadratic = sum(w*v*v for w, v in zip(weights, X))
        constants = [k*k-d, k-d, k*k+d, k*k, k-d*d]
        options = [rf"${tex(quadratic)}={value}$" for value in constants]
        if _distinct(options) and all(c != 0 for c in constants):
            break

    def check():
        # Test actual values of the original radical on each candidate's axial intercepts.
        # All candidates use the identical positive-definite form, so one intercept
        # determines the function value everywhere on that candidate surface.
        results = []
        for constant in constants:
            roots = _real_roots(weights[0]*T*T - constant, T)
            results.append(bool(roots) and all(
                sp.sqrt(weights[0]*root*root+d) == k for root in roots))
        return results

    return Q(
        stem=rf"Let $f(x,y,z)=\sqrt{{{tex(quadratic+d)}}}$, using the nonnegative square root, "
             rf"on $\mathbb{{R}}^3$. Which equation describes exactly the level surface $f(x,y,z)={k}$?",
        answer=options[0],
        distractors=_distractors(options[1:], [
            ("algebra", "This removes the square root without squaring the level value."),
            ("sign", "This adds the constant after squaring instead of subtracting it."),
            ("misread", "This ignores the constant inside the radical."),
            ("algebra", "This squares the constant term instead of the level value.")]),
        solution=[rf"Since ${k}>0$, squaring the level equation is reversible.",
                  rf"The radicand must equal ${k*k}$, so subtract ${d}$.", options[0]],
        idea="Square the entire level value, then isolate the quadratic form.",
        hints=["Check the sign of the given level before squaring.",
               "Keep the constant inside the radicand until after squaring."],
        check=check)


@family("geom_quadrics.ruled_level_line", ["level-surfaces", "quadrics"], 5,
        "invalid-use", 180, "A whole line on a curved level surface")
def ruled_level_line(rng):
    x, y, z = X
    while True:
        a, b, c = (rng.randint(1, 3) for _ in range(3))
        h, j, k = (rng.randint(-2, 2) for _ in range(3))
        sign = rng.choice([-1, 1])
        expr = (x-h)**2/a**2 + (y-j)**2/b**2 - (z-k)**2/c**2
        lines = [sp.Tuple(h+sign*a, j+b*T, k+c*T),
                 sp.Tuple(h+sign*a+a*T, j+b*T, k+c*T),
                 sp.Tuple(h+sign*a, j+b*T, k+2*c*T),
                 sp.Tuple(h+sign*a, j+2*b*T, k+c*T),
                 sp.Tuple(h+sign*a, j+b*T, k)]
        options = [rf"$(x,y,z)={tex(line)},\quad t\in\mathbb{{R}}$" for line in lines]
        if _distinct(options):
            break

    def check():
        # A quadratic restricted to a line has degree at most two, so three
        # distinct sample parameters establish its constant value identically.
        return [all(sp.simplify(expr.subs(dict(zip(X, line.subs(T, sample))))) == 1
                    for sample in (-1, 0, 1)) for line in lines]

    return Q(
        stem=rf"Let $f(x,y,z)={tex(expr)}$ on $\mathbb{{R}}^3$. A student claims that a curved "
             r"level surface cannot contain an entire straight line. Which parameterization lies wholly on "
             r"$f(x,y,z)=1$ and disproves the claim? Use the full real parameter range shown.",
        answer=options[0],
        distractors=_distractors(options[1:], [
            ("concept", "This assumes that passing through the surface at one parameter value puts the whole line on it."),
            ("coordinates", "This doubles the negative-square velocity and destroys cancellation."),
            ("coordinates", "This doubles the positive-square velocity and destroys cancellation."),
            ("concept", "This varies a positive square without a matching negative square to cancel it.")]),
        solution=[rf"Fix $x={h+sign*a}$, so the first squared term is 1.",
                  rf"Choosing $y={tex(j+b*T)}$ and $z={tex(k+c*T)}$ gives equal squared terms $t^2-t^2=0$.",
                  options[0]],
        idea="Some curved quadrics contain straight lines because positive and negative squared terms cancel.",
        hints=["A line must satisfy the level equation for every real parameter.",
               "Keep one positive squared term constant and cancel the other two."],
        check=check)
