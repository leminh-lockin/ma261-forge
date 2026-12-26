"""Space geometry families with independent geometric or algebraic checks."""

import mpmath as mp
import sympy as sp

from gen.core import Q, family, nz, tex, vec


def _tuple(v):
    return sp.Tuple(*v)


def _distinct(options):
    """Canonicalize the small exact numbers and tuples used in this module."""
    def key(value):
        if isinstance(value, str):
            return "".join(value.split())
        if isinstance(value, (sp.Tuple, sp.MatrixBase)):
            return sp.Tuple(*(sp.simplify(x) for x in value))
        return sp.simplify(value)

    return len({key(o) for o in options}) == 5


@family("geom_vectors.unit_displacement", ["vector-ops"], 1, "compute", 75,
        "Unit vector from one point toward another")
def unit_displacement(rng):
    while True:
        base = list(rng.choice([(1, 2, 2), (2, 3, 6)]))
        rng.shuffle(base)
        d = sp.Matrix([rng.choice([-1, 1]) * x for x in base]) * rng.randint(1, 2)
        p = sp.Matrix([rng.randint(-3, 3) for _ in range(3)])
        q = p + d
        length = sp.sqrt(d.dot(d))
        answer = _tuple(d / length)
        wrong = [_tuple(-d / length), _tuple(d), _tuple(d / length**2),
                 _tuple(d / sum(abs(x) for x in d))]
        if _distinct([answer, *wrong]):
            break

    def check():
        # Solve the defining unit-length and parallelism equations, without
        # using the length or normalized vector computed by the solution.
        x, y, z = sp.symbols("x y z", real=True)
        displacement = q - p
        roots = sp.solve([x*x + y*y + z*z - 1,
                          displacement[0]*y - displacement[1]*x,
                          displacement[0]*z - displacement[2]*x], (x, y, z))
        return next(sp.Tuple(*root) for root in roots
                    if sp.Matrix(root).dot(displacement) > 0)

    return Q(
        stem=rf"In $\mathbb R^3$, let $P={tex(_tuple(p))}$ and $Q={tex(_tuple(q))}$. Find the unit vector directed from $P$ toward $Q$.",
        answer=answer,
        distractors=[(wrong[0], "orientation", "This points from Q toward P instead of from P toward Q."),
                     (wrong[1], "concept", "This is the displacement before it is scaled to length one."),
                     (wrong[2], "formula", "This divides by the squared length instead of the length."),
                     (wrong[3], "formula", "This uses the sum of absolute coordinates instead of Euclidean length.")],
        solution=[rf"The displacement is $\overrightarrow{{PQ}}={vec(d)}$ and its length is ${tex(length)}$.",
                  rf"Divide by this positive length: the unit vector is ${vec(answer)}$."],
        idea="Subtract the initial point from the terminal point, then divide by the displacement's length.",
        hints=["First find the directed displacement.", "Scale it by a positive number so that its length becomes one."],
        check=check)


@family("geom_vectors.triangle_equality", ["vector-ops"], 2, "theorem-choice", 90,
        "When the triangle inequality is an equality")
def triangle_equality(rng):
    while True:
        u = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
        k = rng.choice([-4, -3, -2, 2, 3, 4])
        v = k*u
        # Each candidate is a set of real parameter values.
        relations = ([">=", ">", "<=", "all", "zero"] if k > 0
                     else ["<=", "<", ">=", "all", "zero"])
        displays = {">=": r"$t\geq 0$", ">": r"$t>0$", "<=": r"$t\leq 0$",
                    "<": r"$t<0$", "all": r"$t\in\mathbb R$", "zero": r"$t=0$"}
        options = [displays[r] for r in relations]
        if _distinct(options):
            break

    def check():
        predicates = {">=": lambda t: t >= 0, ">": lambda t: t > 0,
                      "<=": lambda t: t <= 0, "<": lambda t: t < 0,
                      "all": lambda t: True, "zero": lambda t: t == 0}
        # Include cancellation, both signs, and the endpoint excluded by
        # strict inequalities. Evaluate actual lengths, not the equality rule.
        samples = [sp.Integer(-3), sp.Integer(-1), -sp.Rational(1, abs(k)),
                   sp.Integer(0), sp.Rational(1, abs(k)), sp.Integer(1), sp.Integer(3)]
        actual = []
        for t in samples:
            a, b = u + t*v, t*v
            actual.append(sp.simplify(sp.sqrt(a.dot(a)) - sp.sqrt(u.dot(u))
                                      - sp.sqrt(b.dot(b))) == 0)
        return [all(bool(predicates[r](t)) == truth for t, truth in zip(samples, actual))
                for r in relations]

    return Q(
        stem=rf"Let $\mathbf u={vec(u)}$, $\mathbf v={vec(v)}$, and $t\in\mathbb R$. Which condition describes exactly all $t$ for which $\|\mathbf u+t\mathbf v\|=\|\mathbf u\|+\|t\mathbf v\|$?",
        answer=options[0],
        distractors=[(options[1], "concept", "This forgets that a zero summand also gives equality."),
                     (options[2], "orientation", "This reverses the sign of t, making the nonzero summands point in opposite directions."),
                     (options[3], "theorem", "Parallel vectors give equality only when the nonzero summands point the same way."),
                     (options[4], "concept", "This overlooks equality for nonzero summands pointing the same way.")],
        solution=[rf"Here $\mathbf v=({k})\mathbf u$, so the two nonzero summands $\mathbf u$ and $t\mathbf v=({k}t)\mathbf u$ point the same way exactly when $({k})t>0$, i.e., {options[1]}.",
                  r"Equality also holds when the second summand is zero ($t=0$).",
                  rf"Combining both cases gives {options[0]}."],
        idea="Equality in the triangle inequality requires the nonzero summands to have the same direction; a zero summand is allowed.",
        hints=["Decide when the two summands point the same way.", r"Check $t=0$ separately."],
        check=check)


@family("geom_vectors.dot_cross_constraints", ["cross-product", "dot-product"],
        5, "unfamiliar", 180, "Recover a vector from a dot product and a cross product")
def dot_cross_constraints(rng):
    while True:
        u = sp.Matrix([rng.choice([-1, 1]) for _ in range(3)])
        w = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
        b, c, n = u.cross(w), u.dot(w), u.dot(u)
        if not c or b.is_zero_matrix:
            continue
        answer = _tuple((c*u + b.cross(u))/n)
        wrong = [_tuple((c*u + u.cross(b))/n), _tuple(c*u + b.cross(u)),
                 _tuple(c*u/n), _tuple(b.cross(u)/n)]
        if _distinct([answer, *wrong]):
            break

    def check():
        # Treat the original constraints as four scalar linear equations.
        a1, a2, a3 = u
        matrix = sp.Matrix([[0, -a3, a2], [a3, 0, -a1], [-a2, a1, 0], list(u)])
        rhs = sp.Matrix([*b, c])
        return _tuple(matrix.gauss_jordan_solve(rhs)[0])

    return Q(
        stem=rf"In a right-handed Cartesian system, $\mathbf u={vec(u)}$. Find the unique vector $\mathbf w\in\mathbb R^3$ satisfying $\mathbf u\times\mathbf w={vec(b)}$ and $\mathbf u\cdot\mathbf w={c}$.",
        answer=answer,
        distractors=[(wrong[0], "orientation", "This reverses the cross product needed to recover the perpendicular component."),
                     (wrong[1], "formula", "This omits division by the squared length of u."),
                     (wrong[2], "concept", "This keeps only the component parallel to u and ignores the cross constraint."),
                     (wrong[3], "concept", "This keeps only the perpendicular component and ignores the nonzero dot constraint.")],
        solution=[r"Write $\mathbf b=\mathbf u\times\mathbf w$ and $c=\mathbf u\cdot\mathbf w$. The triple-product identity gives $\mathbf b\times\mathbf u=(\mathbf u\times\mathbf w)\times\mathbf u=\|\mathbf u\|^2\mathbf w-c\mathbf u$.",
                  rf"Since $\|\mathbf u\|^2={n}>0$, solving for $\mathbf w$ gives $\mathbf w=(c\mathbf u+\mathbf b\times\mathbf u)/{n}$.",
                  rf"With $c\mathbf u={vec(c*u)}$ and $\mathbf b\times\mathbf u={vec(b.cross(u))}$, we get $\mathbf w={vec(answer)}$; substituting back satisfies both constraints."],
        idea="The dot constraint fixes the parallel component, while the cross constraint fixes the perpendicular component.",
        hints=["Separate the unknown vector into parallel and perpendicular components.", r"Cross $\mathbf u\times\mathbf w$ on the right with $\mathbf u$ and use the vector triple-product identity."],
        check=check)


@family("geom_vectors.sphere_radius", ["spheres-space"], 2, "compute", 90,
        "Read a sphere by completing squares")
def sphere_radius(rng):
    x, y, z = sp.symbols("x y z", real=True)
    while True:
        center = [nz(rng, -2, 2) for _ in range(3)]
        radius = sp.Integer(rng.randint(4, 6))
        c2 = sum(a*a for a in center)
        polynomial = sp.expand(sum((s-a)**2 for s, a in zip((x, y, z), center)) - radius**2)
        wrong = [radius**2, sp.sqrt(radius**2 + c2), sp.sqrt(radius**2 - c2), 2*radius]
        if radius**2 > c2 and _distinct([radius, *wrong]):
            break

    def check():
        # Find the stationary point of the original quadratic, then measure
        # the diameter between its two intersections with a line through it.
        stationary = sp.solve([sp.diff(polynomial, s) for s in (x, y, z)], (x, y, z))
        endpoints = sp.solve(polynomial.subs({y: stationary[y], z: stationary[z]}), x)
        return abs(endpoints[1] - endpoints[0])/2

    return Q(
        stem=rf"In $\mathbb R^3$, the equation ${tex(polynomial)}=0$ describes a sphere. What is its radius?",
        answer=radius,
        distractors=[(wrong[0], "formula", "This reports the radius squared instead of taking its square root."),
                     (wrong[1], "algebra", "This adds the completing-square constants a second time."),
                     (wrong[2], "algebra", "This moves the constant term to the right side and takes its square root without adding the completing-square constants."),
                     (wrong[3], "misread", "This reports the diameter instead of the radius.")],
        solution=[rf"Move the constant term to the right side to get ${radius**2 - c2}$, then add ${center[0]**2}+{center[1]**2}+{center[2]**2}={c2}$ to complete all three squares: ${tex(sum((s-a)**2 for s, a in zip((x, y, z), center)))}={radius**2}$.",
                  rf"The radius is the positive square root, ${radius}$."],
        idea="After completing squares, the right side is the radius squared.",
        hints=["Group the linear term with the square of the same coordinate.", "Account for each constant added when completing a square."],
        check=check)


@family("geom_vectors.sphere_slice", ["spheres-space"], 3, "region", 105,
        "A plane cuts the surface of a sphere")
def sphere_slice(rng):
    x, y, z = sp.symbols("x y z", real=True)
    while True:
        a, b, c = [nz(rng, -3, 3) for _ in range(3)]
        radius = sp.Integer(rng.randint(2, 5))
        offset = sp.Integer(rng.randint(1, int(radius)-1))
        plane = a + rng.choice([-1, 1])*offset
        rho2 = radius**2 - offset**2
        radial = (y-b)**2 + (z-c)**2
        # Every option is a condition on the same plane, not a solid in space.
        rules = [("eq", rho2), ("le", rho2), ("eq", radius**2),
                 ("eq", radius**2 + offset**2), ("eq", (radius-offset)**2)]
        symbols = {"eq": "=", "le": r"\leq"}
        options = [rf"${tex(radial)} {symbols[op]} {tex(bound)}$"
                   for op, bound in rules]
        if _distinct(options):
            break

    def check():
        # Sample the center, interiors, and every proposed boundary. Membership
        # in the original sphere is evaluated directly at 3D points.
        offsets = {sp.Integer(0)}
        for _, bound in rules:
            offsets.update([sp.sqrt(bound), -sp.sqrt(bound), sp.sqrt(bound)/2])
        results = []
        for op, bound in rules:
            matches = []
            for shift in offsets:
                point = (plane, b + shift, c)
                on_sphere = sp.simplify(sum((p-q)**2 for p, q in zip(point, (a, b, c))) - radius**2) == 0
                value = sp.simplify(radial.subs({y: point[1], z: point[2]}))
                claimed = value == bound if op == "eq" else bool(value <= bound)
                matches.append(claimed == on_sphere)
            results.append(all(matches))
        return results

    sphere = (x-a)**2 + radial
    return Q(
        stem=rf"Consider the surface ${tex(sphere)}={radius**2}$ in $\mathbb R^3$. Within the plane $x={plane}$, which condition describes exactly its intersection with that plane?",
        answer=options[0],
        distractors=[(options[1], "region", "This includes the filled disk inside the circle, which is not on the sphere's surface."),
                     (options[2], "coordinates", "This uses the sphere's radius as if the plane passed through its center."),
                     (options[3], "algebra", "This adds the squared offset instead of subtracting it."),
                     (options[4], "formula", "This subtracts lengths directly instead of applying the Pythagorean relation.")],
        solution=[rf"In this plane, $(x-({a}))^2={offset**2}$. Substitution gives ${tex(radial)}={radius**2}-{offset**2}$.",
                  rf"The intersection is a circle, described by {options[0]}."],
        idea="A plane cutting a sphere's surface gives a boundary circle, not a filled disk; the offset reduces the squared radius.",
        hints=["Substitute the plane's fixed coordinate into the sphere equation.", "Keep track of whether the original set is a surface or a solid."],
        check=check)


@family("geom_vectors.vector_projection", ["projection"], 2, "compute", 105,
        "Project onto a nonunit vector")
def vector_projection(rng):
    while True:
        a, b = rng.choice([(3, 4), (4, 3), (-3, 4), (3, -4)])
        u = sp.Matrix([a, b, 0])
        k, m = nz(rng, -2, 2), nz(rng, -2, 2)
        v = k*u + m*sp.Matrix([-b, a, 0])
        dot = u.dot(v)
        projection = dot/u.dot(u)*u
        answer = _tuple(projection)
        wrong = [_tuple(dot/sp.sqrt(u.dot(u))*u), _tuple(dot/v.dot(v)*v),
                 _tuple(v-projection), _tuple(-projection)]
        if _distinct([answer, *wrong]):
            break

    def check():
        # The closest point on the line minimizes a quadratic distance.
        t = sp.Symbol("t", real=True)
        distance_squared = sum((v[i]-t*u[i])**2 for i in range(3))
        minimizer = sp.solve(sp.diff(distance_squared, t), t)[0]
        assert sp.diff(distance_squared, t, 2) > 0
        return _tuple(minimizer*u)

    return Q(
        stem=rf"Let $\mathbf u={vec(u)}$ and $\mathbf v={vec(v)}$ in $\mathbb R^3$. Find the vector projection $\operatorname{{proj}}_{{\mathbf u}}\mathbf v$.",
        answer=answer,
        distractors=[(wrong[0], "formula", "This divides by the length instead of the squared length before multiplying by u."),
                     (wrong[1], "misread", "This projects u onto v instead of projecting v onto u."),
                     (wrong[2], "concept", "This returns the perpendicular remainder instead of the parallel projection."),
                     (wrong[3], "sign", "This reverses the sign of the projection coefficient.")],
        solution=[rf"Here $\mathbf v\cdot\mathbf u={dot}$ and $\mathbf u\cdot\mathbf u={u.dot(u)}$.",
                  rf"Therefore $\operatorname{{proj}}_{{\mathbf u}}\mathbf v=\dfrac{{\mathbf v\cdot\mathbf u}}{{\mathbf u\cdot\mathbf u}}\mathbf u={vec(answer)}$."],
        idea="Vector projection uses the squared length of the target vector in the denominator.",
        hints=["Identify which vector supplies the target line.", "The answer is a scalar multiple of the target vector, with a perpendicular remainder."],
        check=check)


@family("geom_vectors.reverse_projection_axis", ["projection"], 3, "concept", 105,
        "Reverse the projection axis")
def reverse_projection_axis(rng):
    while True:
        u = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
        v = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
        k = rng.randint(2, 5)
        if not u.dot(v) or u.cross(v).is_zero_matrix:
            continue
        # The entries multiply p and c, respectively; displays use exactly
        # these coefficients, so the checker tests the displayed claims.
        coefficients = [(sp.Integer(1), sp.Integer(-1)), (-1, -1), (1, 1),
                        (-k, -k), (sp.Rational(1, k), -sp.Rational(1, k))]
        def scaled(coefficient, symbol):
            if coefficient == 1:
                return symbol
            if coefficient == -1:
                return "-" + symbol
            return tex(coefficient) + symbol
        p_symbol = r"\mathbf p"
        options = [rf"$\operatorname{{proj}}_{{\mathbf a}}\mathbf v={scaled(p, p_symbol)},\quad\operatorname{{comp}}_{{\mathbf a}}\mathbf v={scaled(c, 'c')}$"
                   for p, c in coefficients]
        if _distinct(options):
            break

    def check():
        t = sp.Symbol("t", real=True)
        def closest_data(axis):
            objective = sum((v[i]-t*axis[i])**2 for i in range(3))
            parameter = sp.solve(sp.diff(objective, t), t)[0]
            # Signed distance along the axis, recovered from the minimizing
            # parameter, instead of applying the scalar-component formula.
            return parameter*axis, parameter*sp.sqrt(sum(x*x for x in axis))
        p, c = closest_data(u)
        new_p, new_c = closest_data(-k*u)
        return [all(sp.simplify(x) == 0 for x in new_p-alpha*p)
                and sp.simplify(new_c-beta*c) == 0 for alpha, beta in coefficients]

    return Q(
        stem=rf"In $\mathbb R^3$, let $\mathbf u={vec(u)}$, $\mathbf v={vec(v)}$, $\mathbf p=\operatorname{{proj}}_{{\mathbf u}}\mathbf v$, and $c=\operatorname{{comp}}_{{\mathbf u}}\mathbf v$, where $\operatorname{{comp}}$ is the signed scalar component. For the new target $\mathbf a=-{k}\mathbf u$, which pair of equations is correct?",
        answer=options[0],
        distractors=[(options[1], "orientation", "This reverses the projection vector even though the target line is unchanged."),
                     (options[2], "orientation", "This assumes the scalar component depends only on the line and misses the reversal of direction."),
                     (options[3], "formula", "This incorrectly scales both outputs by the multiplier of the target vector."),
                     (options[4], "formula", "This retains an inverse scale factor that cancels when the target direction is normalized.")],
        solution=[r"The vectors $\mathbf u$ and $\mathbf a$ span the same line, so their vector projections are the same.",
                  r"Their unit directions are opposite, so the signed scalar component changes sign but not magnitude.",
                  rf"The correct equations are {options[0]}."],
        idea="A vector projection depends on a line; a signed scalar component also depends on the orientation along that line.",
        hints=["Does multiplying the target by a negative number change the line it spans?", "Compare the two target unit vectors."],
        check=check)


@family("geom_vectors.work_broken_path", ["projection", "dot-product"], 4, "multi-topic", 135,
        "Work by a constant force along two segments")
def work_broken_path(rng):
    while True:
        p, q, r = [sp.Matrix([rng.randint(-3, 3) for _ in range(3)]) for _ in range(3)]
        force = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
        first, second = q-p, r-q
        displacement = r-p
        w1, w2 = force.dot(first), force.dot(second)
        answer = force.dot(displacement)
        if w1*w2 >= 0 or answer == 0 or first.cross(second).is_zero_matrix:
            continue
        wrong = [abs(w1) + abs(w2), w1,
                 sp.sqrt(force.dot(force)*displacement.dot(displacement)), -answer]
        if _distinct([answer, *wrong]):
            break

    def check():
        # Integrate force against the velocity on each segment. This uses
        # local motion along both legs, not the endpoint work formula.
        with mp.workdps(30):
            total = mp.mpf("0")
            for start, finish in ((p, q), (q, r)):
                def power(t):
                    result = mp.mpf("0")
                    for i in range(3):
                        position = lambda s, i=i: int(start[i]) + s*int(finish[i]-start[i])
                        result += int(force[i])*mp.diff(position, t)
                    return result
                total += mp.quad(power, [0, 1])
            return sp.Float(str(total), 25)

    return Q(
        stem=rf"A constant force $\mathbf F={vec(force)}$ newtons acts as an object travels along the straight segments $P\to Q\to R$, where $P={tex(_tuple(p))}$, $Q={tex(_tuple(q))}$, and $R={tex(_tuple(r))}$ have coordinates in meters. What is the total work done by this force, in joules?",
        answer=answer,
        distractors=[(wrong[0], "sign", "This takes the absolute work on each leg and turns negative work into positive work."),
                     (wrong[1], "misread", "This counts only the first segment of the motion."),
                     (wrong[2], "formula", "This multiplies magnitudes and omits the angle between force and net displacement."),
                     (wrong[3], "orientation", "This uses the displacement from the final point back to the initial point.")],
        solution=[r"For a constant force, the two segment contributions combine as $\mathbf F\cdot(Q-P)+\mathbf F\cdot(R-Q)=\mathbf F\cdot(R-P)$.",
                  rf"The net displacement is ${vec(displacement)}$ meters, so the total work is ${tex(answer)}$ joules."],
        idea="Work by a constant force depends on net displacement, and a segment can contribute negative work.",
        hints=["Work on each straight segment is force dotted with directed displacement.", "Add the contributions with their signs, or combine the two displacements first."],
        check=check)


@family("geom_vectors.torque_vector", ["cross-product"], 3, "compute", 120,
        "Torque about the origin")
def torque_vector(rng):
    while True:
        position = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
        force = sp.Matrix([nz(rng, -3, 3) for _ in range(3)])
        torque = position.cross(force)
        if any(x == 0 for x in torque):
            continue
        answer = _tuple(torque)
        wrong = [_tuple(-torque), sp.Tuple(torque[0], -torque[1], torque[2]),
                 sp.Tuple(*(position[i]*force[i] for i in range(3))),
                 _tuple(torque/sp.sqrt(position.dot(position)))]
        if _distinct([answer, *wrong]):
            break

    def check():
        # Virtual work: each torque component is F dot (d r / d theta)
        # for a positive rotation about that axis. No cross product is used.
        theta = sp.Symbol("theta", real=True)
        c, s = sp.cos(theta), sp.sin(theta)
        rotations = [sp.Matrix([[1, 0, 0], [0, c, -s], [0, s, c]]),
                     sp.Matrix([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
                     sp.Matrix([[c, -s, 0], [s, c, 0], [0, 0, 1]])]
        return sp.Tuple(*(sp.diff(force.dot(rotation*position), theta).subs(theta, 0)
                          for rotation in rotations))

    return Q(
        stem=rf"Use a right-handed Cartesian system and the standard right-hand rule for torque. A force $\mathbf F={vec(force)}$ newtons is applied at position $\mathbf r={vec(position)}$ meters relative to the origin. Find the torque vector about the origin, in newton-meters.",
        answer=answer,
        distractors=[(wrong[0], "orientation", "This computes force crossed with position, reversing the required order."),
                     (wrong[1], "sign", "This forgets the negative cofactor sign in the middle component."),
                     (wrong[2], "formula", "This multiplies corresponding coordinates instead of computing a cross product."),
                     (wrong[3], "concept", "This replaces the position vector by a unit direction and loses the lever-arm length.")],
        solution=[r"The torque about the origin is $\boldsymbol\tau=\mathbf r\times\mathbf F$.",
                  rf"Expand the determinant in the order position, force to get $\boldsymbol\tau={vec(answer)}$ newton-meters."],
        idea="Torque is position crossed with force; the order determines its orientation.",
        hints=["The position vector must start at the point about which torque is measured.", "Expand position crossed with force, keeping the middle cofactor sign."],
        check=check)


@family("geom_vectors.nested_cross_identity", ["cross-product", "dot-product"], 4,
        "equivalent", 120, "Recognize a nested cross-product identity")
def nested_cross_identity(rng):
    while True:
        k = rng.choice([-5, -4, -3, -2, 2, 3, 4, 5])
        left_form = rng.choice(["inner", "outer"])
        left = (rf"\mathbf u\times(\mathbf v\times({k}\mathbf u))" if left_form == "inner"
                else rf"({k}\mathbf u)\times(\mathbf v\times\mathbf u)")
        right_sides = [rf"({k})\bigl(\|\mathbf u\|^2\mathbf v-(\mathbf u\cdot\mathbf v)\mathbf u\bigr)",
                       rf"({k})\bigl((\mathbf u\cdot\mathbf v)\mathbf u-\|\mathbf u\|^2\mathbf v\bigr)",
                       rf"({k})\bigl(\|\mathbf u\|^2\mathbf v+(\mathbf u\cdot\mathbf v)\mathbf u\bigr)",
                       rf"({k})\bigl(\|\mathbf v\|^2\mathbf u-(\mathbf u\cdot\mathbf v)\mathbf v\bigr)",
                       r"\mathbf 0"]
        options = [rf"${left}={rhs}$" for rhs in right_sides]
        # Nonparallel, nonorthogonal examples expose sign and factor mistakes.
        examples = []
        while len(examples) < 4:
            u = sp.Matrix([nz(rng, -2, 2) for _ in range(3)])
            v = sp.Matrix([nz(rng, -2, 2) for _ in range(3)])
            if u.dot(v) and not u.cross(v).is_zero_matrix:
                examples.append((u, v))
        if _distinct(options):
            break

    def check():
        # Directly evaluate the nested products on concrete pairs, including
        # zero and parallel cases. Each candidate right-hand side is tested.
        pairs = examples + [(sp.zeros(3, 1), sp.Matrix([1, 2, 3])),
                            (sp.Matrix([1, 2, 0]), sp.Matrix([-2, -4, 0]))]
        comparisons = []
        for u, v in pairs:
            actual = u.cross(v.cross(k*u)) if left_form == "inner" else (k*u).cross(v.cross(u))
            candidates = [k*(u.dot(u)*v-u.dot(v)*u), k*(u.dot(v)*u-u.dot(u)*v),
                          k*(u.dot(u)*v+u.dot(v)*u), k*(v.dot(v)*u-u.dot(v)*v),
                          sp.zeros(3, 1)]
            comparisons.append([candidate == actual for candidate in candidates])
        return [all(row[i] for row in comparisons) for i in range(5)]

    return Q(
        stem=r"Let $\mathbf u,\mathbf v$ be arbitrary vectors in $\mathbb R^3$ with the standard right-handed cross product; either vector may be zero. Which identity holds for every such pair? " + rf"Use the displayed grouping in ${left}$.",
        answer=options[0],
        distractors=[(options[1], "orientation", "This reverses the inner cross product and changes the overall sign."),
                     (options[2], "sign", "This replaces the subtraction in the vector triple-product identity by addition."),
                     (options[3], "misread", "This interchanges u and v in the repeated-vector identity."),
                     (options[4], "theorem", "This swaps the inner factors, then incorrectly reassociates to form u crossed with itself.")],
        solution=[r"Use $\mathbf a\times(\mathbf b\times\mathbf c)=(\mathbf a\cdot\mathbf c)\mathbf b-(\mathbf a\cdot\mathbf b)\mathbf c$ with the displayed grouping.",
                  rf"Pull out the scalar factor ${k}$. The identity is {options[0]}."],
        idea="The cross product is not associative; the vector triple-product identity must respect the parentheses.",
        hints=["Keep the inner cross product grouped as written.", "Apply the vector triple-product identity and use the repeated vector's squared length."],
        check=check)


@family("geom_vectors.sheared_area", ["cross-product"], 4, "multi-topic", 135,
        "Area after mixing two edge vectors")
def sheared_area(rng):
    while True:
        area = sp.Integer(rng.randint(2, 6))
        k, m, n = [nz(rng, -3, 3) for _ in range(3)]
        determinant = n-k*m
        if determinant == 0:
            continue
        answer = abs(determinant)*area
        wrong = [abs(n+k*m)*area, abs(n)*area, determinant**2*area,
                 abs(determinant)*area/2]
        if all(w > 0 for w in wrong) and _distinct([answer, *wrong]):
            break

    def check():
        # Realize the given area in a plane and use the shoelace formula
        # on the new parallelogram, rather than expanding cross products.
        u, v = sp.Matrix([area, 0]), sp.Matrix([0, 1])
        edge1, edge2 = u+k*v, m*u+n*v
        vertices = [sp.zeros(2, 1), edge1, edge1+edge2, edge2]
        twice_area = sum(vertices[i][0]*vertices[(i+1) % 4][1]
                         - vertices[i][1]*vertices[(i+1) % 4][0] for i in range(4))
        return abs(twice_area)/2

    return Q(
        stem=rf"Nonparallel vectors $\mathbf u,\mathbf v\in\mathbb R^3$ span a parallelogram of area ${area}$. What is the area of the parallelogram with edges $\mathbf a=\mathbf u+({k})\mathbf v$ and $\mathbf b=({m})\mathbf u+({n})\mathbf v$?",
        answer=answer,
        distractors=[(wrong[0], "orientation", "This treats v crossed with u as u crossed with v instead of reversing its sign."),
                     (wrong[1], "algebra", "This drops the mixed contribution from the v term in the first edge and the u term in the second."),
                     (wrong[2], "formula", "This squares the area scale factor instead of taking its absolute value."),
                     (wrong[3], "misread", "This applies the extra factor of one half for a triangle to a parallelogram.")],
        solution=[rf"Bilinearity and $\mathbf v\times\mathbf u=-\mathbf u\times\mathbf v$ give $\mathbf a\times\mathbf b=({n}-({k})({m}))(\mathbf u\times\mathbf v)=({determinant})(\mathbf u\times\mathbf v)$.",
                  rf"Take the magnitude: the area is $|{determinant}|\cdot {area}={tex(answer)}$."],
        idea="Mixing two spanning vectors scales area by the absolute determinant of their two coefficient pairs.",
        hints=["Expand the cross product of the two new edges.", "Self-cross products vanish, and reversing the order changes the sign."],
        check=check)


@family("geom_vectors.orthogonal_parameter", ["dot-product"], 2, "reverse", 90,
        "Choose a parameter to make vectors perpendicular")
def orthogonal_parameter(rng):
    t = sp.Symbol("t", real=True)
    while True:
        a = rng.choice([2, 3, -2, -3])
        b, c, d = [nz(rng, -4, 4) for _ in range(3)]
        u, v = sp.Matrix([a, b, 0]), sp.Matrix([t, c, d])
        answer = -sp.Rational(b*c, a)
        wrong = [-answer, -sp.Rational(a*c, b), sp.Integer(-b*c), -sp.Rational(b+c, a)]
        if _distinct([answer, *wrong]):
            break

    def check():
        # Orthogonality is equivalent to the Pythagorean distance identity.
        distance_squared = sum((u[i]-v[i])**2 for i in range(3))
        separate_squares = sum(s*s for s in u) + sum(s*s for s in v)
        return sp.solve(sp.expand(distance_squared - separate_squares), t)[0]

    return Q(
        stem=rf"For which real value of $t$ are $\mathbf u={vec(u)}$ and $\mathbf v={vec(v)}$ perpendicular in $\mathbb R^3$?",
        answer=answer,
        distractors=[(wrong[0], "sign", "This loses the minus sign when moving the constant product across the equation."),
                     (wrong[1], "coordinates", "This interchanges the first two coordinates of u before taking the dot product."),
                     (wrong[2], "algebra", "This forgets to divide by the coefficient of t."),
                     (wrong[3], "formula", "This adds the second coordinates instead of multiplying them.")],
        solution=[rf"Both vectors are nonzero, so perpendicularity is equivalent to $\mathbf u\cdot\mathbf v=({a})t+({b})({c})=0$.",
                  rf"Solving gives $t={tex(answer)}$."],
        idea="Nonzero vectors are perpendicular exactly when their dot product is zero.",
        hints=["Write the dot product coordinate by coordinate.", "Set this scalar equal to zero and solve for the parameter."],
        check=check)


@family("geom_vectors.dot_sign_from_lengths", ["dot-product"], 1, "sign-orientation", 75,
        "Infer the sign of a dot product from lengths")
def dot_sign_from_lengths(rng):
    while True:
        a, b = rng.randint(2, 6), rng.randint(2, 6)
        length = rng.randint(abs(a-b)+1, a+b-1)
        delta = length**2 - a*a - b*b
        true_sign = sp.sign(delta)
        sign_order = [true_sign, *[s for s in (-1, 0, 1) if s != true_sign]]
        labels = {-1: "The dot product is strictly negative.",
                  0: "The dot product is zero.",
                  1: "The dot product is strictly positive."}
        options = [labels[s] for s in sign_order] + [
            "The sign of the dot product cannot be determined from these lengths.",
            "No pair of real vectors has these three lengths."]
        if _distinct(options):
            break

    if true_sign == 0:
        sign_mistakes = {
            -1: ("formula", "This compares lengths without squaring and misreads a sum shorter than the sum of the lengths as a negative dot product."),
            1: ("concept", "This sees that the sum is longer than each individual vector and assumes the vectors must point at an acute angle."),
        }
    else:
        sign_mistakes = {
            -true_sign: ("sign", "This uses a minus sign in expanding the squared sum, as in the difference formula, reversing the sign of the dot product."),
            0: ("concept", "This treats the vectors as perpendicular, which would require the sum's squared length to equal the sum of the two squared lengths."),
        }

    def check():
        # Rotate u onto the x-axis. Intersect two circles to construct every
        # possible planar representative, rather than using polarization.
        h, k = sp.symbols("h k", real=True)
        roots = sp.solve([h*h + k*k - b*b, (a+h)**2 + k*k - length**2], (h, k))
        signs = {sp.sign(sp.Matrix([a, 0]).dot(sp.Matrix(root))) for root in roots
                 if all(s.is_real for s in root)}
        tests = [lambda s=s: bool(signs) and signs == {s} for s in sign_order]
        tests.extend([lambda: len(signs) > 1, lambda: not signs])
        return [test() for test in tests]

    return Q(
        stem=rf"Vectors $\mathbf u,\mathbf v\in\mathbb R^3$ satisfy $\|\mathbf u\|={a}$, $\|\mathbf v\|={b}$, and $\|\mathbf u+\mathbf v\|={length}$. Which conclusion is correct?",
        answer=options[0],
        distractors=[(options[1], *sign_mistakes[sign_order[1]]),
                     (options[2], *sign_mistakes[sign_order[2]]),
                     (options[3], "concept", "This treats the angle as missing independent information and overlooks the given sum length."),
                     (options[4], "theorem", "This incorrectly requires equality in a triangle inequality instead of allowing a noncollinear pair.")],
        solution=[r"Expand $\|\mathbf u+\mathbf v\|^2=\|\mathbf u\|^2+\|\mathbf v\|^2+2\mathbf u\cdot\mathbf v$.",
                  rf"Thus $2\mathbf u\cdot\mathbf v={length**2}-{a*a}-{b*b}={delta}$. {options[0]}"],
        idea="Comparing squared lengths determines whether two vectors reinforce, cancel, or are perpendicular.",
        hints=["Square all three given lengths.", "Expand the squared length of the vector sum."],
        check=check)
