"""Unfamiliar presentations of lines, planes and quadrics."""
import itertools

import sympy as sp
from gen.core import Q, family, nz, tex, vec

X, Y, Z = sp.symbols("x y z")
VARS = (X, Y, Z)


def _distinct(vals):
    fs = [float(sp.N(v)) for v in vals]
    return all(abs(fs[i] - fs[j]) > 1e-9 for i in range(len(fs)) for j in range(i))


def _pt(p):
    return "(" + ", ".join(tex(c) for c in p) + ")"


def _lin(n):
    return tex(n[0] * X + n[1] * Y + n[2] * Z)


def _plane(n, d):
    return rf"${_lin(n)} = {tex(d)}$"


def _rand_vec(rng, lo=-3, hi=3):
    return sp.Matrix([rng.randint(lo, hi) for _ in range(3)])


def _norm(v):
    return sp.sqrt(v.dot(v))


@family("muse_geometry.line_as_two_planes_distance", ["line-plane-relations", "planes", "cross-product"], 4,
        "unfamiliar", 180, "Distance to a line given as two planes")
def line_as_two_planes_distance(rng):
    while True:
        A = _rand_vec(rng, -2, 2)
        d = sp.Matrix([nz(rng, -2, 2) for _ in range(3)])
        normals = []
        while len(normals) < 2:
            n = _rand_vec(rng, -3, 3)
            if n.dot(d) == 0 and any(n) and all(n.cross(m).dot(n.cross(m)) for m in normals):
                normals.append(n)
        n1, n2 = normals
        P = _rand_vec(rng)
        w = P - A
        ans = _norm(w.cross(d)) / _norm(d)
        wrong = [abs(n1.dot(w)) / _norm(n1), abs(n2.dot(w)) / _norm(n2), _norm(w),
                 abs(w.dot(d)) / _norm(d)]
        if ans and all(wrong) and _distinct([ans, *wrong]):
            break
    direction = n1.cross(n2)
    d = d / sp.igcd(*d)  # print the shortest integer direction
    t = w.dot(d) / d.dot(d)  # projection foot: independent of the cross-product formula
    foot = A + t * d
    check = _norm(P - foot)
    return Q(
        stem=(rf"A line $L$ is the intersection of the planes {_plane(n1, n1.dot(A))} and "
              rf"{_plane(n2, n2.dot(A))}. Find the distance from $P{_pt(P)}$ to $L$."),
        answer=ans,
        distractors=[(wrong[0], "concept", "This is the distance to the first plane, not to the line where the planes meet."),
                     (wrong[1], "concept", "This is the distance to the second plane, not to the line where the planes meet."),
                     (wrong[2], "misread", rf"This is the distance to the particular point $A{_pt(A)}$ of the line, not the shortest distance."),
                     (wrong[3], "formula", "This is the component along the line; the distance is the component perpendicular to it.")],
        solution=[rf"The direction of $L$ is perpendicular to both normals: ${vec(n1)}\times{vec(n2)}={vec(direction)}$, parallel to ${vec(d)}$.",
                  rf"Setting $x={tex(A[0])}$ in both plane equations and solving for $y$ and $z$ gives the point $A{_pt(A)}$ on $L$.",
                  rf"Then $\overrightarrow{{AP}}={vec(w)}$ and $\overrightarrow{{AP}}\times{vec(d)}={vec(w.cross(d))}$.",
                  rf"Distance $=\dfrac{{\lVert\overrightarrow{{AP}}\times{vec(d)}\rVert}}{{\lVert{vec(d)}\rVert}}={tex(ans)}$."],
        idea="A line given as two planes has direction given by the cross product of the two normals. The distance from a point to the line is the perpendicular component of the displacement.",
        hints=["What vector is perpendicular to both plane normals, and why does it point along the line?",
               "Find one point on the line, then split the displacement to $P$ into parts along and across the line."],
        check=check)


@family("muse_geometry.plane_through_line_and_point", ["planes", "line-plane-relations", "cross-product"], 4,
        "unfamiliar", 180, "Plane through a line and a point")
def plane_through_line_and_point(rng):
    while True:
        A = _rand_vec(rng, -2, 2)
        d = sp.Matrix([nz(rng, -2, 2) for _ in range(3)])
        P = _rand_vec(rng)
        n = d.cross(P - A)
        if not any(n) or n.dot(A) == 0:
            continue
        ans = abs(n.dot(A)) / _norm(n)
        wrong = [_norm(A.cross(d)) / _norm(d), _norm(A), abs(d.dot(A)) / _norm(d),
                 abs(n.dot(A)) / sum(abs(c) for c in n)]
        if all(wrong) and _distinct([ans, *wrong]):
            break
    # Independent check: least-squares point of the plane nearest the origin, with no normal vector.
    M = sp.Matrix.hstack(d, P - A)
    check = _norm(A - M * (M.T * M).LUsolve(M.T * A))
    return Q(
        stem=(rf"A plane contains the line $\mathbf{{r}} = {vec(A)} + t{vec(d)}$ and the point $P{_pt(P)}$, "
              rf"which is not on the line. Find the distance from the origin to this plane."),
        answer=ans,
        distractors=[(wrong[0], "concept", "This is the distance from the origin to the line, which is larger than the distance to a plane through it."),
                     (wrong[1], "misread", "This is the distance from the origin to the point of the line at $t=0$, not the shortest distance to the plane."),
                     (wrong[2], "formula", "This treats the line direction as if it were the plane normal, but the direction lies in the plane."),
                     (wrong[3], "calculation", "The absolute values of the normal's components were added instead of taking its length.")],
        solution=[rf"A second direction in the plane is $\overrightarrow{{AP}}={vec(P - A)}$, so a normal is ${vec(d)}\times{vec(P - A)}={vec(n)}$.",
                  rf"The plane is ${_lin(n)} = {tex(n.dot(A))}$.",
                  rf"Distance from the origin $=\dfrac{{|{tex(n.dot(A))}|}}{{\lVert{vec(n)}\rVert}}={tex(ans)}$."],
        idea="A line plus a point off it determine a plane: cross the line direction with the displacement to the point to get a normal.",
        hints=["The plane contains two directions: the line direction and one more. Which one?",
               "Cross those two directions to get a normal, then use the point-normal form."],
        check=check)


@family("muse_geometry.symmetric_line_meets_plane", ["line-plane-relations", "planes"], 3,
        "unfamiliar", 150, "Symmetric equations with a constant coordinate")
def symmetric_line_meets_plane(rng):
    names = ("x", "y", "z")
    while True:
        c, i, j = rng.sample(range(3), 3)
        a = rng.randint(-3, 3)
        base = [0, 0, 0]
        base[c] = a
        base[i] = rng.randint(-3, 3)
        base[j] = rng.randint(-3, 3)
        m, nn = nz(rng, -3, 3), nz(rng, -3, 3)
        t0 = nz(rng, -3, 3)
        hit = list(base)
        hit[i] += m * t0
        hit[j] += nn * t0
        alpha = sp.Matrix([nz(rng, -2, 2) for _ in range(3)])
        if alpha[i] * m + alpha[j] * nn == 0:
            continue
        delta = alpha.dot(sp.Matrix(hit))
        ans = sp.Integer(hit[i])
        wrong = [sp.Integer(base[i]), sp.Integer(base[i] - m * t0), sp.Integer(hit[j]), sp.Integer(a)]
        if _distinct([ans, *wrong]):
            break
    # Independent check: solve the three defining equations as a linear system.
    sol = sp.solve([VARS[c] - a, nn * (VARS[i] - base[i]) - m * (VARS[j] - base[j]),
                    alpha[0] * X + alpha[1] * Y + alpha[2] * Z - delta], (X, Y, Z), dict=True)[0]
    check = sol[VARS[i]]
    coef = alpha[i] * m + alpha[j] * nn
    return Q(
        stem=(rf"A line is given by ${names[c]} = {a}$ and "
              rf"$\dfrac{{{tex(VARS[i] - base[i])}}}{{{m}}} = \dfrac{{{tex(VARS[j] - base[j])}}}{{{nn}}}$. "
              rf"It meets the plane {_plane(alpha, delta)} at one point. "
              rf"What is the ${names[i]}$-coordinate of that point?"),
        answer=ans,
        distractors=[(wrong[0], "misread", "This is the coordinate where the parameter is zero, before moving to the plane."),
                     (wrong[1], "sign", "The parameter was solved with the wrong sign and then substituted back."),
                     (wrong[2], "coordinates", "This is the other varying coordinate of the intersection point, not the one asked for."),
                     (wrong[3], "coordinates", "This is the constant coordinate of the line, which never changes along it.")],
        solution=[rf"Call the common value of the two fractions $t$. Then ${names[c]}={a}$, "
                  rf"${names[i]}={tex(base[i] + m * sp.Symbol('t'))}$ and ${names[j]}={tex(base[j] + nn * sp.Symbol('t'))}$.",
                  rf"Substituting into the plane gives ${tex(coef * sp.Symbol('t'))} = {tex(coef * t0)}$, so $t={t0}$ and the point is ${_pt(hit)}$.",
                  rf"The ${names[i]}$-coordinate is ${tex(ans)}$."],
        idea="In symmetric equations a lone constant coordinate means the direction has a zero component there. Naming the common fraction $t$ recovers the parametric form.",
        hints=["Give the common value of the fractions a name, $t$, and write each coordinate in terms of it.",
               "Substitute that parametric point into the plane equation and solve for $t$."],
        check=check)


@family("muse_geometry.quadric_trace", ["cylinders-traces", "quadrics"], 2, "concept", 120, "Trace of a quadric surface")
def quadric_trace(rng):
    kinds = ["An ellipse.", "A hyperbola.", "A parabola.", "A single point.", "The empty set."]
    needs = {"An ellipse.": "An ellipse needs two squared terms of the same sign whose sum equals a positive number.",
             "A hyperbola.": "A hyperbola needs two squared terms of opposite signs.",
             "A parabola.": "A parabola needs one variable squared and the other only to the first power.",
             "A single point.": "A single point needs a sum of two squares equal to zero.",
             "The empty set.": "An empty trace needs an equation with no real solutions, such as a sum of squares equal to a negative number."}
    while True:
        a, b, c = rng.sample([1, 2, 3, 4], 3)
        scenario = rng.randint(0, 6)
        sub = rng.randint(0, 2)
        k = nz(rng, 1, 3)
        if scenario == 0:
            F, rhs, var, val = X**2/a**2 + Y**2/b**2 - Z**2/c**2, 1, Z, k
        elif scenario == 1:
            F, rhs, var, val = X**2/a**2 + Y**2/b**2 - Z**2/c**2, 1, X, a + rng.randint(1, 2)
        elif scenario == 2:
            F, rhs, var, val = X**2/a**2 + Y**2/b**2 - Z**2/c**2, -1, Z, (0 if sub == 0 else 2 * c)
        elif scenario == 3:
            F, rhs = Z - X**2/a**2 - Y**2/b**2, 0
            var, val = [(Z, abs(k)), (Z, -abs(k)), (X, k)][sub]
        elif scenario == 4:
            F, rhs = Z - X**2/a**2 + Y**2/b**2, 0
            var, val = [(Z, k), (X, k), (Y, k)][sub]
        elif scenario == 5:
            F, rhs = X**2/a**2 + Y**2/b**2 - Z**2/c**2, 0
            var, val = [(Z, 0), (Z, k), (X, k)][sub]
        else:
            F, rhs, var, val = X**2/a**2 + Y**2/b**2 + Z**2/c**2, 1, Z, (0 if sub == 0 else c + rng.randint(1, 2))
        others = [v for v in VARS if v != var]
        trace = sp.expand(F.subs(var, val) - rhs)
        poly = sp.Poly(trace, *others)
        A = poly.coeff_monomial(others[0]**2)
        B = poly.coeff_monomial(others[1]**2)
        D = poly.coeff_monomial(others[0])
        E = poly.coeff_monomial(others[1])
        const = poly.coeff_monomial(1)

        def classify(A=A, B=B, D=D, E=E, const=const):
            if A and B:
                R = -(const - D**2 / (4 * A) - E**2 / (4 * B))
                if A * B < 0:
                    return "A hyperbola." if R else "Two lines."
                if R / A > 0:
                    return "An ellipse."
                return "A single point." if R == 0 else "The empty set."
            if (A and E) or (B and D):
                return "A parabola."
            return "Something else."

        answer = classify()
        if answer in kinds:
            break
    ordered = [answer] + [t for t in kinds if t != answer]
    varname = str(var)

    def check():
        # Classify by the invariants of the conic's matrix instead of by comparing signs and constants.
        u, v = others
        g = F.subs(var, val) - rhs
        origin = {u: 0, v: 0}
        gu, gv = (sp.diff(g, p).subs(origin) / 2 for p in (u, v))
        guv = sp.diff(g, u, v) / 2
        M = sp.Matrix([[sp.diff(g, u, 2) / 2, guv, gu], [guv, sp.diff(g, v, 2) / 2, gv], [gu, gv, g.subs(origin)]])
        d2, d3 = M[:2, :2].det(), M.det()
        size = d3 * (M[0, 0] + M[1, 1])
        truth = {"An ellipse.": bool(d2 > 0 and size < 0),
                 "A hyperbola.": bool(d2 < 0 and d3 != 0),
                 "A parabola.": bool(d2 == 0 and d3 != 0),
                 "A single point.": bool(d2 > 0 and d3 == 0),
                 "The empty set.": bool(d2 > 0 and size > 0)}
        return [truth[o] for o in ordered]

    reasons = {"An ellipse.": "both squared terms have the same sign and their sum equals a positive number",
               "A hyperbola.": "the squared terms have opposite signs and the constant is not zero",
               "A parabola.": "one variable appears squared and the other only to the first power",
               "A single point.": "a sum of squares equals zero, which forces both remaining coordinates to be zero",
               "The empty set.": "a sum of squares would have to equal a negative number"}
    flip = -1 if (A or B) < 0 else 1  # print the trace with a positive leading square and the constant on the right
    return Q(
        stem=(rf"The surface ${tex(F)} = {tex(rhs)}$ is sliced by the plane ${varname} = {val}$. "
              rf"Which best describes the trace (the intersection of the surface with that plane)?"),
        answer=answer,
        distractors=[(t, "concept", f"{needs[t]} Here {reasons[answer]}.") for t in ordered[1:]],
        solution=[rf"Substituting ${varname} = {val}$ gives ${tex(sp.expand(flip * (trace - const)))} = {tex(-flip * const)}$ in the remaining two variables.",
                  rf"In this equation {reasons[answer]}, so the trace is {answer[0].lower() + answer[1:]}"],
        idea="A trace is found by substituting the slicing plane into the surface equation and reading the resulting conic: signs of the squared terms and the right-hand side decide its type.",
        hints=["Substitute the slicing value into the surface equation before naming anything.",
               "Look at the signs of the squared terms and at what the sum of squares must equal."],
        check=check)


@family("muse_geometry.sphere_linear_max", ["spheres-space", "dot-product"], 5, "multi-topic", 210,
        "Maximum of a linear function on a sphere")
def sphere_linear_max(rng):
    while True:
        C = _rand_vec(rng, -2, 2)
        r = rng.randint(2, 4)
        w = list(rng.choice(list(itertools.permutations([1, 2, 2]))))
        w = sp.Matrix([s * v for s, v in zip([rng.choice([-1, 1]) for _ in range(3)], w)])
        cw = C.dot(w)
        ans = cw + 3 * r
        wrong = [cw, 3 * r, cw - 3 * r, cw + r]
        if cw and _distinct([ans, *wrong]):
            break
    expr = X**2 + Y**2 + Z**2 - 2 * C[0] * X - 2 * C[1] * Y - 2 * C[2] * Z
    rhs = r**2 - C.dot(C)
    # Independent check: Lagrange multipliers for the constrained maximum.
    lam = sp.Symbol("lam")
    sols = sp.solve([w[0] - 2 * lam * (X - C[0]), w[1] - 2 * lam * (Y - C[1]),
                     w[2] - 2 * lam * (Z - C[2]),
                     (X - C[0])**2 + (Y - C[1])**2 + (Z - C[2])**2 - r**2],
                    (X, Y, Z, lam), dict=True)
    check = max(sp.simplify(w[0] * s[X] + w[1] * s[Y] + w[2] * s[Z]) for s in sols)
    return Q(
        stem=(rf"Points $(x,y,z)$ satisfy ${tex(expr)} = {tex(rhs)}$. "
              rf"What is the maximum possible value of ${_lin(w)}$?"),
        answer=sp.Integer(ans),
        distractors=[(sp.Integer(wrong[0]), "concept", "This is the value at the center, but points on the sphere can do better."),
                     (sp.Integer(wrong[1]), "algebra", "This treats the sphere as if it were centered at the origin, dropping the contribution of its center."),
                     (sp.Integer(wrong[2]), "sign", "This is the minimum value, attained in the opposite direction."),
                     (sp.Integer(wrong[3]), "formula", "The radius was added directly instead of being scaled by the length of the coefficient vector.")],
        solution=[rf"Completing the square gives ${tex((X - C[0])**2)}+{tex((Y - C[1])**2)}+{tex((Z - C[2])**2)}={r**2}$: a sphere with center ${_pt(C)}$ and radius ${r}$.",
                  rf"Write the objective as ${vec(w)}\cdot\mathbf{{p}} = {vec(w)}\cdot{vec(C)} + {vec(w)}\cdot(\mathbf{{p}}-{vec(C)})$, where $\mathbf{{p}}$ is a point of the sphere.",
                  rf"By Cauchy-Schwarz the last term is at most $\lVert{vec(w)}\rVert\cdot{r}=3\cdot{r}$, with equality in the direction of ${vec(w)}$.",
                  rf"The maximum is ${tex(cw)}+{3*r}={tex(ans)}$."],
        idea="Completing the square reveals a sphere. A linear function on a sphere is maximized by going from the center in the direction of its coefficient vector, gaining radius times that vector's length.",
        hints=["Complete the square in each variable: what surface is this, and where is its center?",
               "Split the objective into a center part plus a part depending on the displacement from the center."],
        check=check)


@family("muse_geometry.parametric_plane_distance", ["planes", "line-plane-relations", "cross-product"], 3, "unfamiliar", 150,
        "Distance to a parametrically given plane")
def parametric_plane_distance(rng):
    while True:
        P = _rand_vec(rng, -2, 2)
        u, v = _rand_vec(rng, -2, 2), _rand_vec(rng, -2, 2)
        n = u.cross(v)
        Qp = _rand_vec(rng)
        w = Qp - P
        if not any(n) or n.dot(w) == 0:
            continue
        ans = abs(n.dot(w)) / _norm(n)
        proj_sq = w.dot(w) - ans**2
        wrong = [_norm(w), abs(w.dot(u)) / _norm(u), abs(w.dot(v)) / _norm(v), sp.sqrt(proj_sq)]
        if all(x for x in wrong) and _distinct([ans, *wrong]):
            break
    # Independent check: least-squares projection onto the spanning directions (Gram system).
    gram = sp.Matrix([[u.dot(u), u.dot(v)], [u.dot(v), v.dot(v)]])
    coeffs = gram.LUsolve(sp.Matrix([u.dot(w), v.dot(w)]))
    residual = w - coeffs[0] * u - coeffs[1] * v
    check = _norm(residual)
    return Q(
        stem=(rf"A plane consists of all points ${vec(P)} + s{vec(u)} + t{vec(v)}$ for real $s$ and $t$. "
              rf"Find the distance from $Q{_pt(Qp)}$ to this plane."),
        answer=ans,
        distractors=[(wrong[0], "misread", "This is the distance to the base point of the parametrization, not the shortest distance."),
                     (wrong[1], "formula", "This uses one spanning direction as if it were the normal to the plane."),
                     (wrong[2], "formula", "This uses the other spanning direction as if it were the normal to the plane."),
                     (wrong[3], "concept", "This is the length of the shadow of the displacement inside the plane, not the part sticking out of it.")],
        solution=[rf"A normal is ${vec(u)}\times{vec(v)}={vec(n)}$.",
                  rf"With $\overrightarrow{{PQ}}={vec(w)}$, the distance is the normal component: "
                  rf"$\dfrac{{|{vec(n)}\cdot{vec(w)}|}}{{\lVert{vec(n)}\rVert}}={tex(ans)}$."],
        idea="Two spanning directions of a plane cross to give its normal. Distance to the plane is the component of the displacement along that normal.",
        hints=["The two given directions lie in the plane; what operation produces a vector perpendicular to both?",
               "Only the component of the displacement perpendicular to the plane contributes to the distance."],
        check=check)


@family("muse_geometry.line_plane_angle_sin", ["line-plane-relations", "dot-product"], 3, "sign-orientation", 120,
        "Sine of the angle between a line and a plane")
def line_plane_angle_sin(rng):
    while True:
        d = sp.Matrix([nz(rng, -2, 2) for _ in range(3)])
        n = sp.Matrix([nz(rng, -2, 2) for _ in range(3)])
        dot = d.dot(n)
        if dot >= 0 or not any(d.cross(n)):
            continue
        ans = abs(dot) / (_norm(d) * _norm(n))
        wrong = [sp.sqrt(1 - ans**2), dot / (_norm(d) * _norm(n)), ans**2,
                 abs(dot) / n.dot(n)]
        if float(sp.N(wrong[3])) < 1 and _distinct([ans, *wrong]):
            break
    A, P0 = _rand_vec(rng, -2, 2), _rand_vec(rng, -2, 2)
    # Independent check: length of the normal component of d, divided by the length of d.
    normal_part = sp.Rational(dot, n.dot(n)) * n
    check = _norm(normal_part) / _norm(d)
    return Q(
        stem=(rf"A line is $\mathbf{{r}} = {vec(A)} + t{vec(d)}$ and a plane is {_plane(n, n.dot(P0))}. "
              rf"Let $\theta$ be the acute angle between the line and the plane. Find $\sin\theta$."),
        answer=ans,
        distractors=[(wrong[0], "concept", "This is the sine of the angle with the normal, which is the complement of the angle with the plane."),
                     (wrong[1], "sign", "The absolute value was dropped; the sine of an acute angle cannot be negative."),
                     (wrong[2], "calculation", "This is the square of the answer; a square root was lost along the way."),
                     (wrong[3], "formula", "The dot product was divided by the squared length of the normal instead of by both lengths.")],
        solution=[rf"The line direction is ${vec(d)}$ and a plane normal is ${vec(n)}$, with dot product ${dot}$.",
                  rf"The angle with the plane is the complement of the angle with the normal, so "
                  rf"$\sin\theta=\dfrac{{|{vec(d)}\cdot{vec(n)}|}}{{\lVert{vec(d)}\rVert\lVert{vec(n)}\rVert}}={tex(ans)}$."],
        idea="The angle between a line and a plane is the complement of the angle between the line and the plane's normal, which turns cosine into sine.",
        hints=["The dot product with the normal gives information about the angle with the normal, not with the plane.",
               "How are the angle with the plane and the angle with its normal related?"],
        check=check)


@family("muse_geometry.reflection_across_plane", ["planes", "projection"], 4, "unfamiliar", 180,
        "Reflection of a point across a plane")
def reflection_across_plane(rng):
    while True:
        n = sp.Matrix([s * v for s, v in zip([rng.choice([-1, 1]) for _ in range(3)],
                                             rng.choice(list(itertools.permutations([1, 2, 2]))))])
        F = _rand_vec(rng, -2, 2)
        k = nz(rng, -2, 2)
        P = F + k * n
        R = F - k * n
        ans = sum(R)
        wrong = [sum(P), sum(F), sum(P + 2 * k * n)]
        # fourth distractor: reflect across the parallel plane through the origin
        R0 = P - 2 * sp.Rational(n.dot(P), n.dot(n)) * n
        wrong.append(sum(R0))
        if _distinct([ans, *wrong]):
            break
    # Independent check: solve for R from the midpoint and parallelism conditions.
    rx, ry, rz = sp.symbols("rx ry rz")
    Rv = sp.Matrix([rx, ry, rz])
    cross_eqs = (Rv - P).cross(n)
    sol = sp.solve([n.dot(P + Rv) / 2 - n.dot(F), cross_eqs[0], cross_eqs[1]], (rx, ry, rz), dict=True)[0]
    check = sol[rx] + sol[ry] + sol[rz]
    c0 = n.dot(F)
    minus_c0 = f"-({c0})" if c0 < 0 else f"-{c0}"
    return Q(
        stem=(rf"The point $P{_pt(P)}$ is reflected across the plane {_plane(n, n.dot(F))}. "
              rf"What is the sum of the coordinates of the reflected point?"),
        answer=sp.Integer(ans),
        distractors=[(sp.Integer(wrong[0]), "misread", "This is the coordinate sum of the original point; the reflection moves it."),
                     (sp.Integer(wrong[1]), "concept", "This is the coordinate sum of the foot of the perpendicular, which is only halfway to the reflection."),
                     (sp.Integer(wrong[2]), "sign", "The perpendicular step was taken in the wrong direction, away from the plane."),
                     (wrong[3], "formula", "This reflects across the parallel plane through the origin, ignoring the constant term.")],
        solution=[rf"A normal is $\mathbf{{n}}={vec(n)}$, with $\lVert\mathbf{{n}}\rVert^2={n.dot(n)}$. At $P$ the left side of the plane equation equals ${n.dot(P)}$.",
                  rf"The foot of the perpendicular from $P$ is "
                  rf"${_pt(P)}-\dfrac{{{n.dot(P)}{minus_c0}}}{{{n.dot(n)}}}{vec(n)}={_pt(F)}$, which lies in the plane.",
                  rf"The reflection is the same step again: $2{_pt(F)}-{_pt(P)}={_pt(R)}$.",
                  rf"The coordinate sum is ${tex(ans)}$."],
        idea="Reflection across a plane goes through the foot of the perpendicular: step from the point to the plane along the normal, then take the same step again.",
        hints=["First find the closest point of the plane to $P$; it is the midpoint of the segment to the reflection.",
               "Move from $P$ along the normal by the signed distance to the plane, twice."],
        check=check)


@family("muse_geometry.skew_lines_distance", ["line-plane-relations", "cross-product"], 4, "multi-topic", 210,
        "Distance between skew lines in mixed forms")
def skew_lines_distance(rng):
    while True:
        A, B = _rand_vec(rng, -2, 2), _rand_vec(rng, -2, 2)
        d = sp.Matrix([nz(rng, -2, 2) for _ in range(3)])
        e = sp.Matrix([nz(rng, -2, 2) for _ in range(3)])
        n = d.cross(e)
        w = B - A
        triple = w.dot(n)
        if not any(n) or triple == 0:
            continue
        ans = abs(triple) / _norm(n)
        wrong = [_norm(w), _norm(w.cross(d)) / _norm(d), _norm(w.cross(e)) / _norm(e),
                 abs(triple) / (_norm(d) * _norm(e))]
        if all(x for x in wrong) and _distinct([ans, *wrong]):
            break
    # Independent check: solve for the closest pair of points.
    s, t = sp.symbols("s t")
    gap = (A + s * d) - (B + t * e)
    sol = sp.solve([gap.dot(d), gap.dot(e)], (s, t), dict=True)[0]
    check = _norm(gap.subs(sol))
    sym_eqs = " = ".join(rf"\dfrac{{{tex(VARS[i] - B[i])}}}{{{e[i]}}}" for i in range(3))
    return Q(
        stem=(rf"One line is $\mathbf{{r}} = {vec(A)} + t{vec(d)}$. Another line is given by ${sym_eqs}$. "
              rf"The lines are skew. Find the shortest distance between them."),
        answer=ans,
        distractors=[(wrong[0], "misread", "This is the distance between the two base points, not between the closest points."),
                     (wrong[1], "concept", rf"This is the distance from the base point ${_pt(B)}$ of the second line to the first line, which is not the shortest gap."),
                     (wrong[2], "concept", rf"This is the distance from the base point ${_pt(A)}$ of the first line to the second line, which is not the shortest gap."),
                     (wrong[3], "formula", "The triple product was divided by the product of the direction lengths instead of by the length of their cross product.")],
        solution=[rf"The directions are ${vec(d)}$ and ${vec(e)}$ (read from the denominators), with common normal ${vec(d)}\times{vec(e)}={vec(n)}$.",
                  rf"Take the base points $A{_pt(A)}$ and $B{_pt(B)}$. With $\overrightarrow{{AB}}={vec(w)}$, the shortest distance is the component of $\overrightarrow{{AB}}$ along the common normal: "
                  rf"$\dfrac{{|{vec(w)}\cdot{vec(n)}|}}{{\lVert{vec(n)}\rVert}}={tex(ans)}$."],
        idea="For skew lines the shortest segment is perpendicular to both directions, so the distance is the component of the displacement between base points along the cross product of the directions.",
        hints=["Read the second direction from the denominators of the symmetric equations.",
               "The shortest connector is parallel to the cross product of the two directions; project onto it."],
        check=check)


@family("muse_geometry.ellipsoid_tangent_plane_distance", ["tangent-planes", "line-plane-relations"], 4, "multi-topic", 210,
        "Distance from the origin to a tangent plane of an ellipsoid")
def ellipsoid_tangent_plane_distance(rng):
    while True:
        a, b, c = [rng.choice([3, 6]) for _ in range(3)]
        fracs = list(rng.choice(list(itertools.permutations(
            [sp.Rational(1, 3), sp.Rational(2, 3), sp.Rational(2, 3)]))))
        signs = [rng.choice([-1, 1]) for _ in range(3)]
        P = sp.Matrix([signs[i] * fracs[i] * [a, b, c][i] for i in range(3)])
        n = sp.Matrix([P[0] / a**2, P[1] / b**2, P[2] / c**2])
        ans = 1 / _norm(n)
        wrong = [_norm(P), 1 / sum(abs(v) for v in n), sp.Integer(min(a, b, c)),
                 sp.Rational(a + b + c, 3)]
        if _distinct([ans, *wrong]):
            break
    # Independent check: the tangent plane supports the ellipsoid, so its distance from the origin is the
    # maximum of m.r over the ellipsoid (m the unit normal), which is |(a m1, b m2, c m3)|.
    m = n / _norm(n)
    check = sp.sqrt((a * m[0])**2 + (b * m[1])**2 + (c * m[2])**2)
    F = X**2 / a**2 + Y**2 / b**2 + Z**2 / c**2
    return Q(
        stem=(rf"The ellipsoid ${tex(F)} = 1$ has a tangent plane at $P{_pt(P)}$. "
              rf"Find the distance from the origin to that tangent plane."),
        answer=ans,
        distractors=[(wrong[0], "concept", "This is the distance to the point of tangency, as if the normal pointed at the origin like a sphere."),
                     (wrong[1], "calculation", "The absolute values of the normal's components were added instead of taking its length."),
                     (wrong[2], "misread", "This is the smallest semi-axis, which is not the distance to a tangent plane at a general point."),
                     (wrong[3], "formula", "This averages the semi-axes, which has no reason to give the tangent plane distance.")],
        solution=[rf"The gradient of ${tex(F)}$ at $P$ is $2{vec(n)}$, which is parallel to ${vec(n)}$, so the tangent plane is ${_lin(n)} = 1$ "
                  rf"(the right side is ${tex(n.dot(P))}$ by substituting $P$).",
                  rf"Its distance from the origin is $\dfrac{{1}}{{\lVert{vec(n)}\rVert}}={tex(ans)}$."],
        idea="For a level surface the gradient is normal to the tangent plane. For an ellipsoid the tangent plane at a point has a clean equation, and its distance from the origin is read off from the normal's length.",
        hints=["The gradient of the left-hand side at $P$ is perpendicular to the tangent plane.",
               "Write the tangent plane in the form normal dot point equals a constant, then use the distance formula."],
        check=check)


@family("muse_geometry.projection_onto_plane", ["projection", "planes"], 3, "compute", 120,
        "Length of the projection of a vector onto a plane")
def projection_onto_plane(rng):
    while True:
        v = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
        n = sp.Matrix([nz(rng, -2, 2) for _ in range(3)])
        if v.dot(n) == 0 or not any(v.cross(n)):
            continue
        normal_len = abs(v.dot(n)) / _norm(n)
        ans = sp.sqrt(v.dot(v) - normal_len**2)
        wrong = [normal_len, _norm(v), _norm(v) - normal_len, abs(v.dot(n)) / _norm(v)]
        if all(x for x in wrong) and _distinct([ans, *wrong]):
            break
    d0 = nz(rng, -4, 4)
    # Independent check: components along an orthonormal basis of the plane's direction.
    axis = sp.Matrix([1, 0, 0]) if n.cross(sp.Matrix([1, 0, 0])).dot(n.cross(sp.Matrix([1, 0, 0]))) else sp.Matrix([0, 1, 0])
    e1 = n.cross(axis)
    e1 = e1 / _norm(e1)
    e2 = (n / _norm(n)).cross(e1)
    check = sp.sqrt(v.dot(e1)**2 + v.dot(e2)**2)
    return Q(
        stem=(rf"Find the length of the orthogonal projection of the vector $\mathbf{{v}} = {vec(v)}$ onto the plane "
              rf"{_plane(n, d0)}, that is, the length of the component of $\mathbf{{v}}$ parallel to the plane."),
        answer=ans,
        distractors=[(wrong[0], "concept", "This is the component perpendicular to the plane, the part that is removed by the projection."),
                     (wrong[1], "misread", "This is the length of the original vector; projection onto a plane shortens it."),
                     (wrong[2], "formula", "Lengths do not subtract like this; the components form a right triangle, so squares subtract."),
                     (wrong[3], "formula", "This divides by the length of the vector instead of the length of the normal.")],
        solution=[rf"A normal is ${vec(n)}$. The perpendicular component of $\mathbf{{v}}$ has length "
                  rf"$\dfrac{{|{vec(v)}\cdot{vec(n)}|}}{{\lVert{vec(n)}\rVert}}={tex(normal_len)}$.",
                  rf"The projection, the perpendicular part and $\mathbf{{v}}$ form a right triangle, so the projection has length "
                  rf"$\sqrt{{\lVert\mathbf{{v}}\rVert^2-{tex(normal_len**2)}}}={tex(ans)}$."],
        idea="Projecting onto a plane removes the normal component. The remaining length comes from Pythagoras, not from subtracting lengths.",
        hints=["Split the vector into a part parallel to the plane and a part along the normal.",
               "The two parts are perpendicular, so their squared lengths add to the squared length of the vector."],
        check=check)


@family("muse_geometry.parallelogram_from_diagonals", ["cross-product"], 3, "reverse", 120,
        "Area of a parallelogram from its diagonals")
def parallelogram_from_diagonals(rng):
    while True:
        p = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
        q = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
        cross_len = _norm(p.cross(q))
        if not cross_len or p.dot(q) == 0:
            continue
        ans = cross_len / 2
        wrong = [cross_len, _norm(p) * _norm(q) / 2, abs(p.dot(q)) / 2, cross_len / 4]
        if _distinct([ans, *wrong]):
            break
    # Independent check: recover the sides from the diagonals and cross those.
    u, v = (p + q) / 2, (p - q) / 2
    check = _norm(u.cross(v))
    return Q(
        stem=(rf"The diagonals of a parallelogram are represented by the vectors ${vec(p)}$ and ${vec(q)}$. "
              rf"Find the area of the parallelogram."),
        answer=ans,
        distractors=[(wrong[0], "formula", "The factor of one half that comes from recovering the sides was forgotten."),
                     (wrong[1], "concept", "Half the product of the diagonal lengths is the area only when the diagonals are perpendicular, and these are not."),
                     (wrong[2], "concept", "This is half the size of the dot product of the diagonals, which measures alignment rather than area."),
                     (wrong[3], "calculation", "The area was halved twice: once for the sides and once more by mistake.")],
        solution=[rf"If the sides are $\mathbf{{u}}$ and $\mathbf{{v}}$, the diagonals are $\mathbf{{u}}+\mathbf{{v}}={vec(p)}$ and $\mathbf{{u}}-\mathbf{{v}}={vec(q)}$.",
                  r"Since $\mathbf{u}\times\mathbf{u}=\mathbf{v}\times\mathbf{v}=\mathbf{0}$ and $\mathbf{v}\times\mathbf{u}=-\mathbf{u}\times\mathbf{v}$, "
                  r"expanding gives $(\mathbf{u}+\mathbf{v})\times(\mathbf{u}-\mathbf{v})=-2\,\mathbf{u}\times\mathbf{v}$.",
                  rf"The cross product of the diagonals is ${vec(p.cross(q))}$.",
                  rf"Then $\mathbf{{u}}\times\mathbf{{v}}=-\tfrac12{vec(p)}\times{vec(q)}$, so the area is "
                  rf"$\tfrac12\lVert{vec(p)}\times{vec(q)}\rVert={tex(ans)}$."],
        idea="Diagonals are the sum and difference of the sides. Crossing them gives twice the cross product of the sides, so the area is half the length of the diagonals' cross product.",
        hints=["Write the diagonals in terms of the two side vectors.",
               "Cross the diagonal expressions and simplify using the rules for cross products."],
        check=check)


@family("muse_geometry.line_plane_relation", ["line-plane-relations", "planes"], 2, "concept", 90,
        "How a line sits relative to a plane")
def line_plane_relation(rng):
    options = ["The line lies in the plane.",
               "The line is parallel to the plane and does not meet it.",
               "The line meets the plane at exactly one point and is not perpendicular to it.",
               "The line is perpendicular to the plane.",
               "The line meets the plane at exactly two points."]
    why = ["A line in the plane needs its direction perpendicular to the normal and a point of it in the plane.",
           "Parallel and disjoint needs the direction perpendicular to the normal but the base point outside the plane.",
           "This needs a direction that is neither perpendicular nor parallel to the normal vector.",
           "Perpendicular to the plane means the direction is parallel to the normal vector.",
           "Substituting a line into a plane gives a linear equation in the parameter, which cannot have exactly two solutions."]
    scenario = rng.randint(0, 3)  # drawn once: rejected draws below must not make the first two cases rare
    while True:
        n = sp.Matrix([nz(rng, -2, 2) for _ in range(3)])
        A = _rand_vec(rng, -2, 2)
        if scenario in (0, 1):
            d = _rand_vec(rng, -3, 3)
            if not any(d) or d.dot(n) != 0:
                continue
            const = n.dot(A) if scenario == 0 else n.dot(A) + nz(rng, -3, 3)
        elif scenario == 2:
            d = sp.Matrix([nz(rng, -2, 2) for _ in range(3)])
            if d.dot(n) == 0 or not any(d.cross(n)):
                continue
            const = rng.randint(-4, 4)
        else:
            d = nz(rng, -2, 2) * n
            const = rng.randint(-4, 4)
        break
    ordered = [options[scenario]] + [o for i, o in enumerate(options) if i != scenario]
    why_by_option = dict(zip(options, why))
    conclusion = ["The dot product is zero and the base point satisfies the plane equation, so every point of the line does.",
                  "The dot product is zero and the base point does not satisfy the plane equation, so no point of the line does.",
                  "The dot product is not zero, so there is exactly one meeting point. The direction is not a multiple of the normal, so the line is not perpendicular to the plane.",
                  "The direction is a multiple of the normal, so the line meets the plane at a right angle."][scenario]

    def check():
        # Test each description from the two deciding quantities: d.n and whether A is in the plane.
        dn = d.dot(n)
        a_in = n.dot(A) == const
        # Solutions of (n.A - const) + t (d.n) = 0: none, one, or all t.
        if dn != 0:
            n_solutions = 1
        else:
            n_solutions = "all" if a_in else 0
        truth = {options[0]: n_solutions == "all",
                 options[1]: n_solutions == 0,
                 options[2]: n_solutions == 1 and bool(any(d.cross(n))),
                 options[3]: not any(d.cross(n)),
                 options[4]: n_solutions == 2}
        return [truth[o] for o in ordered]

    return Q(
        stem=(rf"A line is $\mathbf{{r}} = {vec(A)} + t{vec(d)}$ and a plane is {_plane(n, const)}. "
              rf"Which statement describes how the line sits relative to the plane?"),
        answer=ordered[0],
        distractors=[(o, "concept", why_by_option[o]) for o in ordered[1:]],
        solution=[rf"The direction dotted with the normal ${vec(n)}$ is ${vec(d)}\cdot{vec(n)}={tex(d.dot(n))}$, "
                  rf"and substituting the base point into the plane's left side gives ${tex(n.dot(A))}$ versus the constant ${tex(const)}$.",
                  f"{conclusion} Answer: {ordered[0]}"],
        idea="Two numbers decide a line-plane relation: the direction dotted with the normal, and whether a point of the line lies in the plane. Perpendicular to the plane is the extra case where the direction is parallel to the normal.",
        hints=["Dot the line direction with the plane normal: what does zero versus nonzero tell you?",
               "If the dot product is zero, test whether the base point satisfies the plane equation. If it is not zero, compare the direction with the normal."],
        check=check)
