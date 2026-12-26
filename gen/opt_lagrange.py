"""Question families for Lagrange multipliers (Purdue MA 26100, Briggs 3rd ed. Section 15.8)."""
import sympy as sp
from gen.core import Q, family, nz, tex, vec


def _same_num(a, b):
    if isinstance(a, (tuple, sp.Tuple)):
        return isinstance(b, (tuple, sp.Tuple)) and len(a) == len(b) and all(_same_num(x, y) for x, y in zip(a, b))
    if isinstance(b, (tuple, sp.Tuple)):
        return False
    va, vb = complex(sp.N(sp.sympify(a), 25)), complex(sp.N(sp.sympify(b), 25))
    return abs(va - vb) <= 1e-7 * max(1.0, abs(va), abs(vb))


def _all_distinct(vals):
    return all(not _same_num(vals[i], vals[j]) for i in range(len(vals)) for j in range(i))


def _lin_kx_by(b, y_sym):
    if b > 0:
        return rf"kx + {tex(b * y_sym)}"
    return rf"kx - {tex((-b) * y_sym)}"


@family("opt_lagrange.linear_on_ellipse", ["lagrange", "gradient"], 2, "compute", 105,
        "Extreme value of a linear function on an ellipse")
def linear_on_ellipse(rng):
    x, y = sp.symbols("x y", real=True)
    triples = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (6, 8, 10), (9, 12, 15), (12, 16, 20)]
    while True:
        u, v, w = rng.choice(triples)
        if rng.random() < 0.5:
            u, v = v, u
        a_cands = [d for d in range(2, 7) if u % d == 0]
        b_cands = [d for d in range(2, 7) if v % d == 0]
        if not a_cands or not b_cands:
            continue
        a, b = rng.choice(a_cands), rng.choice(b_cands)
        if a == b:
            continue
        p = rng.choice((-1, 1)) * (u // a)
        q = rng.choice((-1, 1)) * (v // b)
        mode = rng.choice(["maximum", "minimum"])
        sgn = 1 if mode == "maximum" else -1
        ans = sp.Integer(sgn * w)
        d1 = sp.Integer(sgn * (u + v))
        d2 = sp.Integer(sgn * max(u, v))
        d3 = sp.Integer(-sgn * w)
        d4 = sp.Integer(sgn * w**2)
        if _all_distinct([ans, d1, d2, d3, d4]):
            break

    f_expr = p * x + q * y
    g_expr = x**2 / sp.Integer(a**2) + y**2 / sp.Integer(b**2)

    # Independent check: 1D substitution y = +/- b*sqrt(1 - x^2/a^2)
    t = sp.Symbol("t", real=True)
    cands = [f_expr.subs({x: a, y: 0}), f_expr.subs({x: -a, y: 0})]
    for sy in (1, -1):
        h = p * t + q * sy * b * sp.sqrt(1 - t**2 / sp.Integer(a**2))
        for root in sp.solve(sp.diff(h, t), t):
            rc = complex(sp.N(root, 20))
            if abs(rc.imag) < 1e-9 and abs(rc.real) <= a + 1e-9:
                cands.append(sp.simplify(h.subs(t, root)))
    chk = (max if mode == "maximum" else min)(cands, key=lambda val: float(sp.N(val, 20)))

    return Q(
        stem=rf"Find the absolute {mode} value of $f(x,y) = {tex(f_expr)}$ subject to the ellipse constraint ${tex(g_expr)} = 1$.",
        answer=ans,
        distractors=[
            (d1, "region", "Evaluated $f$ at a corner of the bounding rectangle instead of a point on the ellipse."),
            (d2, "concept", "Checked only the four axis vertices of the ellipse."),
            (d3, "sign", "Found the opposite extreme value on the ellipse."),
            (d4, "calculation", rf"Reported ${a**2 * p**2 + b**2 * q**2}$, the number under the square root in $2\lambda = \pm\sqrt{{{w**2}}}$, as the size of the extreme value."),
        ],
        solution=[
            rf"Set $\nabla f = \lambda \nabla g$: ${p} = \lambda \frac{{2x}}{{{a**2}}}$ and ${q} = \lambda \frac{{2y}}{{{b**2}}}$, so $x = \frac{{{a**2 * p}}}{{2\lambda}}$ and $y = \frac{{{b**2 * q}}}{{2\lambda}}$.",
            rf"Substitute into the ellipse constraint: $\frac{{{a**2 * p**2 + b**2 * q**2}}}{{4\lambda^2}} = 1$, giving $2\lambda = \pm\sqrt{{{w**2}}} = \pm {w}$.",
            rf"Then $f(x,y) = {tex(f_expr)} = \frac{{{w**2}}}{{2\lambda}} = \pm {w}$. The absolute {mode} value is ${tex(ans)}$.",
        ],
        idea=r"Express $x$ and $y$ in terms of $\lambda$ from $\nabla f = \lambda \nabla g$, then substitute into the ellipse equation to find $\lambda$ cleanly.",
        hints=[
            r"Write $\nabla f = \lambda \nabla g$ and solve each component equation for $x$ and $y$ in terms of $\lambda$.",
            r"Substitute $x(\lambda)$ and $y(\lambda)$ into the ellipse equation to solve for $2\lambda$.",
        ],
        check=chk,
    )


@family("opt_lagrange.linear_on_sphere", ["lagrange", "spheres-space", "gradient"], 2, "compute", 120,
        "Point of constrained extremum on a sphere")
def linear_on_sphere(rng):
    x, y, z = sp.symbols("x y z", real=True)
    quads = [(1, 2, 2, 3), (2, 3, 6, 7), (1, 4, 8, 9), (4, 4, 7, 9), (2, 6, 9, 11), (3, 4, 12, 13)]
    while True:
        a0, b0, c0, L = rng.choice(quads)
        comps = [a0, b0, c0]
        rng.shuffle(comps)
        a, b, c = [rng.choice((-1, 1)) * v for v in comps]
        R = rng.choice([2, 3, 4, 5, 6])
        mode = rng.choice(["maximum", "minimum"])
        sgn = 1 if mode == "maximum" else -1
        ans = sp.Tuple(sp.Rational(sgn * R * a, L), sp.Rational(sgn * R * b, L), sp.Rational(sgn * R * c, L))
        d1 = sp.Tuple(-ans[0], -ans[1], -ans[2])
        d2 = sp.Tuple(sp.Rational(sgn * R**2 * a, L), sp.Rational(sgn * R**2 * b, L), sp.Rational(sgn * R**2 * c, L))
        d3 = sp.Tuple(sp.Rational(sgn * R * a, L**2), sp.Rational(sgn * R * b, L**2), sp.Rational(sgn * R * c, L**2))
        d4 = sp.Tuple(sp.Integer(sgn * a), sp.Integer(sgn * b), sp.Integer(sgn * c))
        if _all_distinct([ans, d1, d2, d3, d4]):
            break

    f_expr = a * x + b * y + c * z

    # Independent check: eliminate z = +/- sqrt(R^2 - x^2 - y^2) and use unconstrained 2D calculus
    pts = []
    for sz in (1, -1):
        z_expr = sz * sp.sqrt(sp.Integer(R**2) - x**2 - y**2)
        F = a * x + b * y + c * z_expr
        Fx, Fy = sp.diff(F, x), sp.diff(F, y)
        y_of_x = sp.solve(sp.simplify(b * Fx - a * Fy), y)[0]
        for xv in sp.solve(sp.simplify(Fx.subs(y, y_of_x)), x):
            xc = complex(sp.N(xv, 20))
            if abs(xc.imag) < 1e-9:
                yv = sp.simplify(y_of_x.subs(x, xv))
                zv = sp.simplify(z_expr.subs({x: xv, y: yv}))
                pts.append(sp.Tuple(sp.simplify(xv), yv, zv))
    chk = (max if mode == "maximum" else min)(pts, key=lambda P: float(sp.N(a * P[0] + b * P[1] + c * P[2], 20)))

    return Q(
        stem=rf"Find the point $(x,y,z)$ on the sphere $x^2 + y^2 + z^2 = {R**2}$ where $f(x,y,z) = {tex(f_expr)}$ attains its absolute {mode} value.",
        answer=ans,
        distractors=[
            (d1, "sign", "This point gives the opposite extreme value on the sphere."),
            (d2, "calculation", "Used $R^2$ instead of the radius $R$ when scaling the point onto the sphere."),
            (d3, "calculation", rf"Divided by $\lVert\nabla f\rVert^2 = {L**2}$ instead of $\lVert\nabla f\rVert = {L}$ when scaling the gradient."),
            (d4, "algebra", rf"Used {'the gradient' if mode == 'maximum' else 'the negative of the gradient'} itself as the point, without scaling it to length ${R}$."),
        ],
        solution=[
            rf"The Lagrange condition $\nabla f = \lambda \nabla g$ gives ${vec([a, b, c])} = 2\lambda {vec([x, y, z])}$, so $(x,y,z) = \frac{{1}}{{2\lambda}}({a},{b},{c})$.",
            rf"Substituting into $x^2 + y^2 + z^2 = {R**2}$ gives $\frac{{{L**2}}}{{4\lambda^2}} = {R**2}$, so $2\lambda = \pm \frac{{{L}}}{{{R}}}$.",
            rf"Choosing the sign that {'maximizes' if mode == 'maximum' else 'minimizes'} $f(x,y,z) = \frac{{{L**2}}}{{2\lambda}}$ gives the point ${tex(ans)}$.",
        ],
        idea="For a linear function on a sphere centered at the origin, the extrema occur where the position vector is parallel or antiparallel to the constant gradient.",
        hints=[
            r"Write $\nabla f = \lambda \nabla g$ to express $x, y, z$ as multiples of $1/(2\lambda)$.",
            rf"Plug $x, y, z$ into $x^2 + y^2 + z^2 = {R**2}$ and check which sign of $\lambda$ gives the requested extremum.",
        ],
        check=chk,
    )


@family("opt_lagrange.product_constraint_3d", ["lagrange", "applied-optimization"], 3, "compute", 135,
        "Minimum of a weighted sum with a product constraint")
def product_constraint_3d(rng):
    x, y, z = sp.symbols("x y z", positive=True)
    triples = [(1, 2, 4, 2), (1, 3, 9, 3), (2, 4, 8, 4), (3, 6, 12, 6), (1, 1, 8, 2), (4, 6, 9, 6)]
    while True:
        p0, q0, r0, m = rng.choice(triples)
        coeffs = [p0, q0, r0]
        rng.shuffle(coeffs)
        p, q, r = coeffs
        k = rng.choice([2, 3, 4, 6])
        if (p**2 + q**2 + r**2) * k % m != 0:
            continue
        V = k**3
        t = m * k
        ans = sp.Integer(3 * t)
        d1 = sp.Integer((p + q + r) * k)
        d2 = sp.Integer(t)
        d3 = sp.Integer((p**2 + q**2 + r**2) * k // m)
        d4 = sp.Integer(2 * t)
        if _all_distinct([ans, d1, d2, d3, d4]):
            break

    f_expr = p * x + q * y + r * z

    # Independent check: eliminate z = V/(x*y) and solve unconstrained 2D critical point
    F = p * x + q * y + r * sp.Integer(V) / (x * y)
    sols = sp.solve([sp.diff(F, x), sp.diff(F, y)], (x, y), dict=True)
    pos_sols = [
        s for s in sols
        if all(abs(complex(sp.N(val, 20)).imag) < 1e-9 and complex(sp.N(val, 20)).real > 0 for val in s.values())
    ]
    chk = sp.simplify(F.subs(pos_sols[0]))

    return Q(
        stem=rf"Find the absolute minimum value of $f(x,y,z) = {tex(f_expr)}$ subject to the constraint $xyz = {V}$ for $x > 0$, $y > 0$, $z > 0$.",
        answer=ans,
        distractors=[
            (d1, "concept", rf"Assumed $x = y = z = {k}$ despite the unequal coefficients in $f$."),
            (d2, "calculation", "Reported the value of a single term instead of summing all three terms."),
            (d3, "algebra", rf"Eliminated $\lambda$ with $x/{p} = y/{q} = z/{r}$ instead of ${tex(p * x)} = {tex(q * y)} = {tex(r * z)}$."),
            (d4, "calculation", "Summed only two of the three equal terms in the final evaluation."),
        ],
        solution=[
            rf"From $\nabla f = \lambda \nabla(xyz)$, we get ${p} = \lambda yz$, ${q} = \lambda xz$, and ${r} = \lambda xy$.",
            rf"Multiplying by $x, y, z$ respectively gives ${tex(p * x)} = {tex(q * y)} = {tex(r * z)} = \lambda xyz = {V}\lambda$.",
            rf"Let $T = {tex(p * x)}$. Then $T^3 = ({tex(p * x)})({tex(q * y)})({tex(r * z)}) = {p * q * r} \cdot {V} = {t}^3$, so $T = {t}$.",
            rf"This is the only candidate. It is a minimum because on $xyz = {V}$ some variable must grow without bound whenever another approaches $0$, so $f \to \infty$ far out along the constraint. The minimum value is $f = 3T = {tex(ans)}$.",
        ],
        idea=r"With a product constraint $xyz = V$, multiply the three Lagrange equations by $x, y, z$ so that $\lambda xyz$ appears in each equation.",
        hints=[
            r"Write the three equations of $\nabla f = \lambda \nabla(xyz)$.",
            r"Multiply the first equation by $x$, the second by $y$, and the third by $z$ to make the right-hand sides identical.",
            rf"Express $x, y, z$ in terms of the common value $T = {tex(p * x)} = {tex(q * y)} = {tex(r * z)}$ and plug into $xyz = {V}$.",
        ],
        check=chk,
    )


@family("opt_lagrange.divide_by_variable_error", ["lagrange", "critical-points"], 3, "find-error", 100,
        "Missing candidates from dividing by a variable")
def divide_by_variable_error(rng):
    x, y, lam = sp.symbols("x y lam", real=True)
    R = rng.choice([4, 5, 6, 7])
    c = rng.choice([k for k in range(1, min(4, R))])
    sgn_c = rng.choice((-1, 1))
    c_val = sgn_c * c
    var_sq = rng.choice(["y", "x"])
    if var_sq == "y":
        f_expr = 2 * c_val * x + y**2
        v, v_name, u_name = y, "y", "x"
        eq1 = rf"{2 * c_val} = 2\lambda x"
        eq2 = r"2y = 2\lambda y"
        eq_v, eq_u = eq2, eq1
    else:
        f_expr = x**2 + 2 * c_val * y
        v, v_name, u_name = x, "x", "y"
        eq1 = r"2x = 2\lambda x"
        eq2 = rf"{2 * c_val} = 2\lambda y"
        eq_v, eq_u = eq1, eq2
    g_expr = x**2 + y**2 - sp.Integer(R**2)

    opts = [
        rf"In Step 2, dividing by $2{v_name}$ assumed ${v_name} \neq 0$ and dropped the ${v_name} = 0$ candidates, including the absolute minimum.",
        r"In Step 1, the Lagrange condition should be $\nabla g = \lambda \nabla f$ instead of $\nabla f = \lambda \nabla g$.",
        rf"Lagrange multipliers do not apply because the circle $x^2 + y^2 = {R**2}$ is not closed and bounded.",
        r"In Step 2, dividing out the variable missed a second multiplier value $\lambda = -1$.",
        rf"In Step 1, the constant ${R**2}$ on the right side of the constraint should have contributed a nonzero term to $\nabla g$.",
    ]

    def check():
        fx, fy = sp.diff(f_expr, x), sp.diff(f_expr, y)
        gx, gy = sp.diff(g_expr, x), sp.diff(g_expr, y)
        sols = sp.solve([fx - lam * gx, fy - lam * gy, g_expr], (x, y, lam), dict=True)
        real_sols = [s for s in sols if all(abs(complex(sp.N(val, 20)).imag) < 1e-9 for val in s.values())]
        v_zero = [float(sp.N(f_expr.subs(s), 20)) for s in real_sols if abs(float(sp.N(s[v], 20))) < 1e-9]
        v_nz = [float(sp.N(f_expr.subs(s), 20)) for s in real_sols if abs(float(sp.N(s[v], 20))) >= 1e-9]
        opt0 = bool(v_zero) and bool(v_nz) and (min(v_zero) < min(v_nz) - 1e-9)
        opt1 = not (min(v_zero + v_nz) <= -2 * c * R + 1e-9 and max(v_zero + v_nz) >= R**2 + c**2 - 1e-9)
        opt2 = any(abs(float(sp.N(s[x]**2 + s[y]**2, 20)) - R**2) > 1e-6 for s in real_sols)
        v_eq = (fy - lam * gy) if var_sq == "y" else (fx - lam * gx)
        opt3 = sp.simplify(v_eq.subs({lam: -1, v: 1})) == 0
        opt4 = (sp.diff(sp.Integer(R**2), x) != 0) or (sp.diff(sp.Integer(R**2), y) != 0)
        return [opt0, opt1, opt2, opt3, opt4]

    return Q(
        stem=(
            rf"A student tries to find the absolute extrema of $f(x,y) = {tex(f_expr)}$ on the circle $x^2 + y^2 = {R**2}$:"
            "\n"
            rf"- Step 1: Set $\nabla f = \lambda \nabla g$, giving ${eq1}$ and ${eq2}$."
            "\n"
            rf"- Step 2: Divide ${eq_v}$ by $2{v_name}$ to get $\lambda = 1$."
            "\n"
            rf"- Step 3: Plug $\lambda = 1$ into ${eq_u}$ to get ${u_name} = {c_val}$ and ${v_name} = \pm\sqrt{{{R**2 - c**2}}}$."
            "\n"
            rf"- Step 4: Both points give $f = {R**2 + c**2}$, so conclude there are no other candidates."
            "\n\nWhat is the error in this solution?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "formula", r"$\nabla f = \lambda \nabla g$ is the standard Lagrange condition when $\nabla g \neq \mathbf{0}$."),
            (opts[2], "theorem", "A circle in the plane is both closed and bounded, so the Extreme Value Theorem guarantees extrema."),
            (opts[3], "algebra", rf"For $2{v_name} = 2\lambda {v_name}$ with ${v_name} \neq 0$, the only value of $\lambda$ is $\lambda = 1$, not $-1$."),
            (opts[4], "calculation", "The partial derivatives of a constant are always zero."),
        ],
        solution=[
            rf"Factor ${eq_v}$ as $2{v_name}(1 - \lambda) = 0$ instead of dividing by $2{v_name}$.",
            rf"This gives two cases: $\lambda = 1$ (which yields the maximum ${R**2 + c**2}$) and ${v_name} = 0$ (which gives ${u_name} = \pm {R}$).",
            rf"Evaluating at ${v_name} = 0$, ${u_name} = {-sgn_c * R}$ gives the absolute minimum ${-2 * c * R}$, which the student lost by dividing by $2{v_name}$.",
            opts[0],
        ],
        idea="Never divide a Lagrange equation by a variable that could be zero; always move all terms to one side and factor.",
        hints=[
            rf"Check whether ${v_name} = 0$ is allowed by the circle equation $x^2 + y^2 = {R**2}$.",
            rf"Rewrite ${eq_v}$ as $2{v_name}(1 - \lambda) = 0$ and compare both branches.",
        ],
        check=check,
    )


@family("opt_lagrange.candidate_count", ["lagrange", "critical-points"], 3, "compute", 120,
        "Number of Lagrange candidate points")
def candidate_count(rng):
    x, y = sp.symbols("x y", real=True)
    kind_idx = rng.choice([0, 1, 2, 3])
    if kind_idx == 0:
        R = rng.choice([2, 3, 4])
        c = rng.choice((-1, 1)) * rng.choice([R + 1, R + 2, R + 3])
        f_expr = 2 * c * x + y**2
        ag, bg, Cg = 1, 1, R**2
        ans = sp.Integer(2)
        distractors = [
            (sp.Integer(4), "algebra", rf"Kept the $\lambda = 1$ branch without noticing $y^2 = {R**2 - c**2} < 0$ has no real solutions."),
            (sp.Integer(0), "algebra", r"Divided $2y = 2\lambda y$ by $2y$ and dropped the $y = 0$ candidates."),
            (sp.Integer(1), "sign", rf"Kept only one sign from $x^2 = {R**2}$ when $y = 0$."),
            (sp.Integer(3), "algebra", rf"Counted a point with $x = {c}$ even though it cannot lie on the circle."),
        ]
        sol = [
            rf"$\nabla f = \lambda \nabla g$ gives ${2 * c} = 2\lambda x$ and $2y = 2\lambda y$, so $y(1 - \lambda) = 0$.",
            rf"Case $y = 0$: $x^2 = {R**2}$ gives $({R}, 0)$ and $({-R}, 0)$, which is $2$ real points.",
            rf"Case $\lambda = 1$: $x = {c}$, so $y^2 = {R**2} - {c**2} = {R**2 - c**2} < 0$, yielding no real points. Total: $2$ candidate points.",
        ]
    elif kind_idx == 1:
        R = rng.choice([3, 4, 5, 6])
        c = rng.choice((-1, 1)) * rng.choice(list(range(1, R)))
        f_expr = 2 * c * x + y**2
        ag, bg, Cg = 1, 1, R**2
        ans = sp.Integer(4)
        distractors = [
            (sp.Integer(2), "algebra", r"Divided $2y = 2\lambda y$ by $2y$ and missed the two $y = 0$ candidates."),
            (sp.Integer(3), "sign", r"Dropped one of the $\pm$ roots when solving for $x$ or $y$."),
            (sp.Integer(1), "sign", "Divided by $y$ and kept only the positive square root."),
            (sp.Integer(6), "algebra", rf"Allowed $x = \pm {abs(c)}$ in the $\lambda = 1$ branch instead of only $x = {c}$."),
        ]
        sol = [
            rf"$\nabla f = \lambda \nabla g$ gives ${2 * c} = 2\lambda x$ and $2y = 2\lambda y$, so $y(1 - \lambda) = 0$.",
            rf"Case $y = 0$: $x = \pm {R}$ gives $2$ points $({R},0)$ and $({-R},0)$.",
            rf"Case $\lambda = 1$: $x = {c}$ and $y = \pm\sqrt{{{R**2 - c**2}}}$ gives $2$ more distinct real points. Total: $4$ candidate points.",
        ]
    elif kind_idx == 2:
        a = rng.choice([1, 2, 3, 4])
        C = rng.choice([3, 6, 9, 12])
        f_expr = x**2 * y
        ag, bg, Cg = 1, a, C
        ans = sp.Integer(6)
        distractors = [
            (sp.Integer(4), "algebra", r"Divided $2xy = 2\lambda x$ by $2x$ and missed the two $x = 0$ candidates."),
            (sp.Integer(2), "sign", "Kept only the points with no negative coordinate, one from each branch."),
            (sp.Integer(8), "algebra", "Added two extra $y = 0$ points, even though $y = 0$ forces $x^2 = 0$, not on the constraint."),
            (sp.Integer(3), "sign", "Kept only the positive value of $y$ in each branch."),
        ]
        sol = [
            rf"$\nabla f = \lambda \nabla g$ gives $2xy = 2\lambda x$ and $x^2 = {2 * a}\lambda y$, so $x(y - \lambda) = 0$.",
            rf"Case $x = 0$: ${tex(a * y**2)} = {C}$ gives $2$ real points $(0, \pm\sqrt{{{tex(sp.Rational(C, a))}}})$.",
            rf"Case $\lambda = y$: $x^2 = {2 * a}y^2$, so ${3 * a}y^2 = {C}$, giving $2$ values of $y$ and $2$ values of $x$ for each ($4$ points). Total: $6$ candidate points.",
        ]
    else:
        a = rng.choice([1, 2, 3])
        b = rng.choice([1, 2, 3, 4])
        C = rng.choice([4, 6, 8, 12])
        f_expr = x**2 * y**2
        ag, bg, Cg = a, b, C
        ans = sp.Integer(8)
        lam_s = sp.Symbol("lambda")
        distractors = [
            (sp.Integer(4), "algebra", "Divided by both $x$ and $y$, losing all four axis candidates."),
            (sp.Integer(6), "algebra", "Included the $x = 0$ branch but forgot the $y = 0$ branch."),
            (sp.Integer(3), "sign", "Kept only the points with no negative coordinate, one from each of the three branches."),
            (sp.Integer(5), "region", "Added only $(0,0)$ to the four points with $x, y \\neq 0$, although $(0,0)$ does not satisfy the constraint."),
        ]
        sol = [
            rf"$\nabla f = \lambda \nabla g$ gives $2x({tex(y**2 - a * lam_s)}) = 0$ and $2y({tex(x**2 - b * lam_s)}) = 0$.",
            rf"The axis cases $x = 0$ and $y = 0$ (both with $\lambda = 0$) yield $2 + 2 = 4$ points on ${tex(a * x**2 + b * y**2)} = {C}$.",
            rf"If $x \neq 0$ and $y \neq 0$, then $y^2 = {tex(a * lam_s)}$ and $x^2 = {tex(b * lam_s)}$, so ${tex(a * x**2)} = {tex(b * y**2)} = {tex(sp.Rational(C, 2))}$, yielding $4$ quadrant points. Total: $8$ candidate points.",
        ]

    g_lhs = ag * x**2 + bg * y**2

    # Independent check: parametrize ellipse x = A*cos t, y = B*sin t and count stationary points of f(r(t))
    u, v = sp.symbols("u v", real=True)
    A_r, B_r = sp.sqrt(sp.Rational(Cg, ag)), sp.sqrt(sp.Rational(Cg, bg))
    fx_uv = sp.diff(f_expr, x).subs({x: A_r * u, y: B_r * v})
    fy_uv = sp.diff(f_expr, y).subs({x: A_r * u, y: B_r * v})
    dt_eq = sp.expand(-A_r * v * fx_uv + B_r * u * fy_uv)
    sols = sp.solve([dt_eq, u**2 + v**2 - 1], (u, v), dict=True)
    pts = []
    for s in sols:
        cu, cv = complex(sp.N(s[u], 20)), complex(sp.N(s[v], 20))
        if abs(cu.imag) < 1e-8 and abs(cv.imag) < 1e-8:
            if all(abs(cu.real - pu) > 1e-5 or abs(cv.real - pv) > 1e-5 for pu, pv in pts):
                pts.append((cu.real, cv.real))
    chk = sp.Integer(len(pts))

    return Q(
        stem=rf"Let $f(x,y) = {tex(f_expr)}$ and $g(x,y) = {tex(g_lhs)}$. How many distinct real points $(x,y)$ on the curve $g(x,y) = {Cg}$ satisfy $\nabla f = \lambda \nabla g$ for some real number $\lambda$?",
        answer=ans,
        distractors=distractors,
        solution=sol,
        idea="Factor every Lagrange equation instead of canceling variables, and check that every branch yields real points on the constraint.",
        hints=[
            r"Write $\nabla f = \lambda \nabla g$ and factor out any common variable from each equation.",
            "Track every branch separately and count all sign combinations that give real coordinates on the constraint.",
        ],
        check=chk,
    )


@family("opt_lagrange.geometric_tangency", ["lagrange", "gradient", "domains-levels"], 1, "concept", 65,
        "Geometric meaning of Lagrange multipliers")
def geometric_tangency(rng):
    x, y = sp.symbols("x y", real=True)
    a, b = nz(rng, -5, 5), nz(rng, -5, 5)
    c_val = a**2 + b**2
    if rng.random() < 0.5:
        f_expr = a * x + b * y
        g_expr = x**2 + y**2
        mode = "maximum"
    else:
        f_expr = x**2 + y**2
        g_expr = a * x + b * y
        mode = "minimum"

    opts = [
        rf"The level curve of $f$ through $P_0$ is tangent to the constraint curve $g(x,y) = {c_val}$, so $\nabla f(P_0)$ and $\nabla g(P_0)$ are parallel.",
        rf"The level curve of $f$ through $P_0$ crosses the constraint curve $g(x,y) = {c_val}$ orthogonally, so $\nabla f(P_0) \cdot \nabla g(P_0) = 0$.",
        r"The gradient $\nabla f(P_0)$ must be the zero vector $\mathbf{0}$.",
        rf"The gradient $\nabla f(P_0)$ is tangent to the constraint curve $g(x,y) = {c_val}$ at $P_0$.",
        r"The two gradients must be identical in both magnitude and direction: $\nabla f(P_0) = \nabla g(P_0)$.",
    ]

    def check():
        gf = sp.Matrix([sp.diff(f_expr, x), sp.diff(f_expr, y)]).subs({x: a, y: b})
        gg = sp.Matrix([sp.diff(g_expr, x), sp.diff(g_expr, y)]).subs({x: a, y: b})
        Tf = sp.Matrix([-gf[1], gf[0]])
        Tg = sp.Matrix([-gg[1], gg[0]])
        parallel_grads = (gf[0] * gg[1] - gf[1] * gg[0] == 0)
        parallel_tans = (Tf[0] * Tg[1] - Tf[1] * Tg[0] == 0)
        return [
            parallel_grads and parallel_tans,
            gf.dot(gg) == 0,
            gf == sp.Matrix([0, 0]),
            (gf[0] * Tg[1] - gf[1] * Tg[0] == 0),
            gf == gg,
        ]

    return Q(
        stem=rf"Consider finding the constrained {mode} of $f(x,y) = {tex(f_expr)}$ subject to $g(x,y) = {tex(g_expr)} = {c_val}$. The constrained {mode} occurs at $P_0 = ({a}, {b})$. Which geometric statement is true at $P_0$?",
        answer=opts[0],
        distractors=[
            (opts[1], "concept", "If the level curve crossed the constraint, moving along the constraint would both increase and decrease $f$."),
            (opts[2], "concept", r"$\nabla f = \mathbf{0}$ is required for unconstrained extrema, not constrained extrema."),
            (opts[3], "concept", "The gradient of $f$ is perpendicular to the level curve of $f$, and that curve shares its tangent line with the constraint at $P_0$."),
            (opts[4], "formula", r"The gradients must be scalar multiples $\nabla f = \lambda \nabla g$, not necessarily equal with $\lambda = 1$."),
        ],
        solution=[
            rf"Compute $\nabla f({a},{b}) = {vec([sp.diff(f_expr, x).subs({x: a, y: b}), sp.diff(f_expr, y).subs({x: a, y: b})])}$ and $\nabla g({a},{b}) = {vec([sp.diff(g_expr, x).subs({x: a, y: b}), sp.diff(g_expr, y).subs({x: a, y: b})])}$.",
            "These gradients are nonzero scalar multiples of each other, and each gradient is normal to its level curve.",
            opts[0],
        ],
        idea=r"At a smooth constrained extremum, the level set of $f$ is tangent to the constraint set, which forces their normals $\nabla f$ and $\nabla g$ to be parallel.",
        hints=[
            r"Recall how $\nabla f(P_0)$ is oriented relative to the level curve of $f$ through $P_0$.",
            "If a level curve of $f$ crossed the constraint curve transversely at $P_0$, could $P_0$ be an extremum?",
        ],
        check=check,
    )


@family("opt_lagrange.min_no_max", ["lagrange", "absolute-extrema"], 2, "concept", 80,
        "Existence of constrained extrema on unbounded sets")
def min_no_max(rng):
    x, y, t = sp.symbols("x y t", real=True)
    case = rng.choice([0, 1, 2, 3, 4])
    if case == 0:
        a, b = nz(rng, -4, 4), nz(rng, -4, 4)
        c = rng.randint(1, 9)
        f_expr = x**2 + y**2
        stem = rf"Consider $f(x,y) = {tex(f_expr)}$ restricted to the line ${tex(a * x + b * y)} = {c}$ over all real $(x,y)$. Which statement is true?"
        h = t**2 + ((c - a * t) / sp.Integer(b)) ** 2
        compact = False
        domain_kind = "R"
        correct_key = "min"
        sol_mid = rf"The line is unbounded, and $f(x,y) = x^2 + y^2$ is the squared distance from the origin: it reaches a positive minimum at the closest point, but grows to $+\infty$ along the line."
    elif case == 1:
        a, b = rng.randint(1, 5), rng.randint(1, 5)
        k = rng.choice([1, 2, 3, 4, 6, 8, 9])
        f_expr = a * x + b * y
        stem = rf"Consider $f(x,y) = {tex(f_expr)}$ restricted to the curve $xy = {k}$ in the first quadrant ($x > 0$, $y > 0$). Which statement is true?"
        h = a * t + b * sp.Integer(k) / t
        compact = False
        domain_kind = "pos"
        correct_key = "min"
        sol_mid = rf"On $xy = {k}$ with $x, y > 0$, substituting $y = {k}/x$ gives $f = {tex(a * x)} + {b * k}/x \to +\infty$ as $x \to 0^+$ or $x \to +\infty$, while a single minimum occurs at $x = \sqrt{{{tex(sp.Rational(b * k, a))}}}$."
    elif case == 2:
        a, b = nz(rng, -4, 4), nz(rng, -4, 4)
        c = rng.randint(1, 9)
        d = rng.choice([5, 10, 12, 16, 20])
        f_expr = d - x**2 - y**2
        stem = rf"Consider $f(x,y) = {tex(f_expr)}$ restricted to the line ${tex(a * x + b * y)} = {c}$ over all real $(x,y)$. Which statement is true?"
        h = d - t**2 - ((c - a * t) / sp.Integer(b)) ** 2
        compact = False
        domain_kind = "R"
        correct_key = "max"
        sol_mid = rf"Because $x^2 + y^2$ has a minimum on the line and grows to $+\infty$, $f(x,y) = {d} - (x^2 + y^2)$ has an absolute maximum at the closest point to the origin and decreases to $-\infty$."
    elif case == 3:
        a, b = nz(rng, -4, 4), nz(rng, -4, 4)
        p, q = rng.randint(1, 4), rng.randint(1, 4)
        r = rng.choice([4, 6, 9, 12])
        f_expr = a * x + b * y
        stem = rf"Consider $f(x,y) = {tex(f_expr)}$ restricted to the {'circle' if p == q else 'ellipse'} ${tex(p * x**2 + q * y**2)} = {r}$ over all real $(x,y)$. Which statement is true?"
        h = a * sp.sqrt(sp.Rational(r, p)) * sp.cos(t) + b * sp.sqrt(sp.Rational(r, q)) * sp.sin(t)
        compact = True
        domain_kind = "compact"
        correct_key = "both"
        sol_mid = "The constraint curve is closed and bounded, and $f$ is continuous and nonconstant on it, so by the Extreme Value Theorem $f$ attains both an absolute maximum and an absolute minimum."
    else:
        a, b = rng.randint(1, 5), rng.randint(1, 5)
        k = rng.choice([1, 2, 3, 4, 6, 8])
        f_expr = a * x - b * y
        stem = rf"Consider $f(x,y) = {tex(f_expr)}$ restricted to the curve $xy = {k}$ in the first quadrant ($x > 0$, $y > 0$). Which statement is true?"
        h = a * t - b * sp.Integer(k) / t
        compact = False
        domain_kind = "pos"
        correct_key = "neither"
        sol_mid = rf"Substituting $y = {k}/x$ gives $f = {tex(a * x)} - {b * k}/x$, which tends to $+\infty$ as $x \to +\infty$ and to $-\infty$ as $x \to 0^+$."

    statements = {
        "min": ("$f$ has an absolute minimum on the constraint, but no absolute maximum.",
                "region", "Following $f$ along the constraint in both directions shows that it takes arbitrarily large negative values, so it has no minimum."),
        "max": ("$f$ has an absolute maximum on the constraint, but no absolute minimum.",
                "region", "Following $f$ along the constraint in both directions shows that it takes arbitrarily large positive values, so it has no maximum."),
        "both": ("$f$ has both an absolute maximum and an absolute minimum on the constraint.",
                 "theorem", "The Extreme Value Theorem requires a closed and bounded constraint; an unbounded constraint may lack a max or min."),
        "neither": ("$f$ has neither an absolute maximum nor an absolute minimum on the constraint.",
                    "concept", "$f$ is unbounded on one side only; on the other side the Lagrange candidate gives an extreme value that is attained."),
        "const": ("$f$ is constant on the constraint, so every point achieves both the maximum and minimum.",
                  "concept", "Testing two different points on the constraint gives two different values of $f$."),
    }

    if compact:
        why = "The constraint is closed and bounded and $f$ is continuous, so the Extreme Value Theorem guarantees both a maximum and a minimum."
        for k_name in ("min", "max", "neither"):
            statements[k_name] = (statements[k_name][0], "theorem", why)

    order = [correct_key] + [k_name for k_name in ("min", "max", "both", "neither", "const") if k_name != correct_key]
    ans = statements[order[0]][0]
    distractors = [(statements[k_name][0], statements[k_name][1], statements[k_name][2]) for k_name in order[1:]]

    def check():
        is_const = sp.simplify(sp.diff(h, t)) == 0
        if compact:
            has_min = not is_const
            has_max = not is_const
        elif domain_kind == "R":
            l_pos = sp.limit(h, t, sp.oo)
            l_neg = sp.limit(h, t, -sp.oo)
            has_max = (not is_const) and (l_pos != sp.oo) and (l_neg != sp.oo)
            has_min = (not is_const) and (l_pos != -sp.oo) and (l_neg != -sp.oo)
        else:
            l_pos = sp.limit(h, t, sp.oo)
            l_zero = sp.limit(h, t, 0, "+")
            has_max = (not is_const) and (l_pos != sp.oo) and (l_zero != sp.oo)
            has_min = (not is_const) and (l_pos != -sp.oo) and (l_zero != -sp.oo)
        pred = {
            "min": has_min and not has_max,
            "max": has_max and not has_min,
            "both": has_min and has_max,
            "neither": (not has_min) and (not has_max) and (not is_const),
            "const": is_const,
        }
        return [pred[k_name] for k_name in order]

    return Q(
        stem=stem,
        answer=ans,
        distractors=distractors,
        solution=[sol_mid, ans],
        idea="Lagrange multipliers locate candidate points, but you must check whether the constraint is bounded or inspect end behavior to know if a max or min exists.",
        hints=[
            "First check whether the constraint curve is closed and bounded or unbounded.",
            "If the constraint is unbounded, see what happens to $f(x,y)$ as $(x,y)$ moves far out along the curve.",
        ],
        check=check,
    )


@family("opt_lagrange.reverse_parameter", ["lagrange", "gradient"], 3, "reverse", 105,
        "Find a parameter from a constrained extremum")
def reverse_parameter(rng):
    x, y, k_sym = sp.symbols("x y k", real=True)
    while True:
        p, q = rng.choice([1, 2, 3, 4]), rng.choice([1, 2, 3, 4])
        if p == q:
            continue
        x0, y0 = nz(rng, -3, 3), nz(rng, -3, 3)
        b = rng.choice([-6, -4, -3, -2, -1, 1, 2, 3, 4, 6])
        if (b * p * x0) % (q * y0) != 0:
            continue
        k_val = sp.Integer((b * p * x0) // (q * y0))
        if k_val == 0:
            continue
        d1 = -sp.Rational(b * q * y0, p * x0)
        d2 = sp.Rational(b * x0, y0)
        d3 = sp.Rational(b * q * y0, p * x0)
        d4 = -k_val
        if _all_distinct([k_val, d1, d2, d3, d4]):
            break

    C = p * x0**2 + q * y0**2
    mode = "maximum" if b * y0 > 0 else "minimum"
    f_tex = _lin_kx_by(b, y)

    # Independent check: match slopes of level curve and ellipse via implicit differentiation
    dydx_g = sp.idiff(p * x**2 + q * y**2 - C, y, x).subs({x: x0, y: y0})
    dydx_f = sp.idiff(k_sym * x + b * y, y, x)
    chk = sp.solve(sp.Eq(dydx_f, dydx_g), k_sym)[0]

    return Q(
        stem=rf"The function $f(x,y) = {f_tex}$ attains its constrained {mode} on the ellipse ${tex(p * x**2 + q * y**2)} = {C}$ at the point $({x0}, {y0})$. Find the constant $k$.",
        answer=k_val,
        distractors=[
            (d1, "concept", r"Set $\nabla f \cdot \nabla g = 0$ (orthogonal gradients) instead of $\nabla f = \lambda \nabla g$ (parallel gradients)."),
            (d2, "calculation", r"Omitted the coefficients of $x^2$ and $y^2$ when computing $\nabla g$."),
            (d3, "algebra", r"Inverted the ratio in $f_x / g_x = f_y / g_y$ when eliminating $\lambda$."),
            (d4, "sign", r"Introduced a sign error when solving $\nabla f = \lambda \nabla g$ for $k$."),
        ],
        solution=[
            rf"At $({x0}, {y0})$, $\nabla f = {vec([k_sym, b])}$ and $\nabla g = \langle {2 * p}x, {2 * q}y \rangle = {vec([2 * p * x0, 2 * q * y0])}$.",
            rf"From $\nabla f = \lambda \nabla g$, the $y$-component gives ${b} = {2 * q * y0}\lambda$, so $\lambda = {tex(sp.Rational(b, 2 * q * y0))}$.",
            rf"Substituting into the $x$-component gives $k = ({2 * p * x0})\lambda = {tex(k_val)}$.",
        ],
        idea=r"When the constrained extremum point is given, plug it directly into $\nabla f = \lambda \nabla g$ to find $\lambda$ from the known component, then solve for the unknown parameter.",
        hints=[
            rf"Compute $\nabla f$ and $\nabla g$ at the given point $({x0}, {y0})$.",
            r"Use the $y$-component of $\nabla f = \lambda \nabla g$ to solve for $\lambda$ first.",
        ],
        check=chk,
    )


@family("opt_lagrange.invalid_singular_constraint", ["lagrange", "gradient"], 4, "invalid-use", 110,
        "When the constraint gradient vanishes")
def invalid_singular_constraint(rng):
    x, y, lam = sp.symbols("x y lam", real=True)
    x0 = rng.randint(-3, 3)
    k = rng.choice([1, 2, 3, 4])
    a_mag = rng.choice([1, 2, 3, 4])
    c_mag = rng.choice([1, 2, 3])
    mode = rng.choice(["minimum", "maximum"])
    sgn = 1 if mode == "minimum" else -1
    a, c = sgn * a_mag, sgn * c_mag

    f_expr = a * x + c * y**2
    g_expr = y**2 - k * (x - x0) ** 3

    opts = [
        rf"$f$ attains its absolute {mode} at $({x0}, 0)$, a point the Lagrange equations miss because $\nabla g({x0}, 0) = \mathbf{{0}}$ there.",
        rf"$f$ has no absolute {mode} on the constraint, because every constrained extremum must solve $\nabla f = \lambda \nabla g$.",
        rf"$f$ attains its absolute {mode} at $({x0}, 0)$ with $\lambda = 0$, because $\nabla f({x0}, 0) = \mathbf{{0}}$.",
        rf"Lagrange multipliers fail only because $f(x,y)$ is not differentiable at $({x0}, 0)$.",
        rf"The constraint curve has no real points near $({x0}, 0)$, so the problem has no feasible points.",
    ]

    def check():
        fx, fy = sp.diff(f_expr, x), sp.diff(f_expr, y)
        gx, gy = sp.diff(g_expr, x), sp.diff(g_expr, y)
        sols = sp.solve([fx - lam * gx, fy - lam * gy, g_expr], (x, y, lam), dict=True)
        real_sols = [s for s in sols if all(abs(complex(sp.N(val, 20)).imag) < 1e-9 for val in s.values())]
        t = sp.Symbol("t", real=True)
        h = sp.expand(f_expr.subs({x: x0 + t**2, y: sp.sqrt(k) * t**3}))
        diff_h = sgn * (h - h.subs(t, 0))
        attains = (diff_h.subs(t, 0) == 0) and all(float(sp.N(diff_h.subs(t, tv), 20)) > 0 for tv in (-2, -0.5, 0.5, 2)) and (sp.limit(diff_h, t, sp.oo) == sp.oo)
        grad_g_zero = (gx.subs({x: x0, y: 0}) == 0) and (gy.subs({x: x0, y: 0}) == 0)
        grad_f_zero = (fx.subs({x: x0, y: 0}) == 0) and (fy.subs({x: x0, y: 0}) == 0)
        on_curve = (g_expr.subs({x: x0, y: 0}) == 0)
        f_smooth = f_expr.is_polynomial(x, y)
        return [
            attains and grad_g_zero and (len(real_sols) == 0),
            not attains,
            grad_f_zero,
            not f_smooth,
            not on_curve,
        ]

    return Q(
        stem=rf"Consider finding the absolute {mode} of $f(x,y) = {tex(f_expr)}$ subject to the constraint $g(x,y) = {tex(g_expr)} = 0$. Solving $\nabla f = \lambda \nabla g$ with $g(x,y) = 0$ yields no real solutions. What is the correct conclusion?",
        answer=opts[0],
        distractors=[
            (opts[1], "theorem", r"Lagrange's theorem only applies at points where $\nabla g \neq \mathbf{0}$; singular points must be checked separately."),
            (opts[2], "calculation", rf"Here $\nabla f({x0}, 0) = \langle {a}, 0 \rangle \neq \mathbf{{0}}$, so $\lambda = 0$ does not solve $\nabla f = \lambda \nabla g$."),
            (opts[3], "concept", "The objective $f$ is a polynomial, so it is smooth everywhere; the singularity is in the constraint curve."),
            (opts[4], "region", rf"The point $({x0}, 0)$ and $(x, y) = ({tex(x0 + sp.Symbol('t')**2)}, {tex(sp.sqrt(k) * sp.Symbol('t')**3)})$ for every real $t$ all lie on the constraint curve."),
        ],
        solution=[
            rf"From $y^2 = {tex(k * (x - x0) ** 3)} \ge 0$, every point on the constraint satisfies $x \ge {x0}$ and $y^2 \ge 0$.",
            rf"Because ${a}$ and ${c}$ are both {'positive' if sgn > 0 else 'negative'}, $f(x,y) = {tex(f_expr)}$ attains its unique absolute {mode} at $({x0}, 0)$.",
            rf"At $({x0}, 0)$, $\nabla g({x0}, 0) = \langle 0, 0 \rangle$ while $\nabla f({x0}, 0) = \langle {a}, 0 \rangle$, so $\nabla f = \lambda \nabla g$ fails there.",
            opts[0],
        ],
        idea=r"Lagrange multipliers require $\nabla g \neq \mathbf{0}$ at the extremum. Any point on the constraint where $\nabla g = \mathbf{0}$ must be tested separately.",
        hints=[
            rf"What values of $x$ are possible on $y^2 = {tex(k * (x - x0) ** 3)}$?",
            rf"Evaluate both $\nabla f$ and $\nabla g$ at the cusp point $({x0}, 0)$.",
        ],
        check=check,
    )


@family("opt_lagrange.closed_disk_multitopic", ["lagrange", "absolute-extrema", "critical-points"], 4, "multi-topic", 150,
        "Absolute extrema on a closed disk using Lagrange multipliers")
def closed_disk_multitopic(rng):
    x, y = sp.symbols("x y", real=True)
    while True:
        p0, q0, L = rng.choice([(3, 4, 5), (4, 3, 5), (6, 8, 10), (8, 6, 10)])
        p = rng.choice((-1, 1)) * p0
        q = rng.choice((-1, 1)) * q0
        R = rng.choice([L + 1, L + 2, L + 3, L + 4])
        d = nz(rng, -6, 6)
        s = rng.choice((-1, 1))
        if s == 1:
            M = R**2 + 2 * R * L + d
            m = d - L**2
            ans = sp.Integer(M + m)
            d1 = sp.Integer(2 * R**2 + 2 * d)
            d2 = sp.Integer((R**2 - 2 * R * L + d) + m)
            d3 = sp.Integer(M + d)
            d4 = sp.Integer((R**2 + 2 * R * (abs(p) + abs(q)) + d) + m)
        else:
            M = d + L**2
            m = d - R**2 - 2 * R * L
            ans = sp.Integer(M + m)
            d1 = sp.Integer(-2 * R**2 + 2 * d)
            d2 = sp.Integer(M + (d - R**2 + 2 * R * L))
            d3 = sp.Integer(d + m)
            d4 = sp.Integer(M + (d - R**2 - 2 * R * (abs(p) + abs(q))))
        if _all_distinct([ans, d1, d2, d3, d4]):
            break

    f_expr = sp.expand(s * (x**2 + y**2 - 2 * p * x - 2 * q * y) + d)

    # Independent check: complete the square and use Euclidean distance on the disk
    dist_c = sp.sqrt(sp.Integer(p**2 + q**2))
    ext_vals = [s * (0 - dist_c**2) + d, s * ((R + dist_c) ** 2 - dist_c**2) + d]
    chk = sp.simplify(max(ext_vals) + min(ext_vals))

    return Q(
        stem=rf"Find the sum $M + m$ of the absolute maximum $M$ and the absolute minimum $m$ of $f(x,y) = {tex(f_expr)}$ on the closed disk $x^2 + y^2 \le {R**2}$.",
        answer=ans,
        distractors=[
            (d1, "region", "Used only the Lagrange candidates on the boundary circle and forgot the interior critical point."),
            (d2, "sign", "Picked the closer boundary candidate instead of the farther one."),
            (d3, "concept", "Evaluated $f$ at the origin $(0,0)$ instead of at the interior critical point."),
            (d4, "calculation", rf"Used $|{p}| + |{q}|$ instead of $\sqrt{{{p**2} + {q**2}}}$ for the norm of the center vector on the boundary."),
        ],
        solution=[
            rf"Interior: $\nabla f = \mathbf{{0}}$ gives $(x,y) = ({p}, {q})$. Since ${p**2} + {q**2} = {L**2} < {R**2}$, it lies inside the disk with $f({p},{q}) = {d - s * L**2}$.",
            rf"Boundary $x^2 + y^2 = {R**2}$: $\nabla f = \lambda \nabla g$ forces $(x,y) = \pm\frac{{{R}}}{{{L}}}({p},{q})$, giving boundary values ${d + s * (R**2 - 2 * R * L)}$ and ${d + s * (R**2 + 2 * R * L)}$.",
            rf"Comparing all three values gives $M = {M}$ and $m = {m}$, so $M + m = {tex(ans)}$.",
        ],
        idea="On a closed disk, combine unconstrained interior critical points with Lagrange multiplier candidates on the boundary circle.",
        hints=[
            rf"First solve $\nabla f = \mathbf{{0}}$ and check whether the critical point satisfies $x^2 + y^2 < {R**2}$.",
            rf"Next use Lagrange multipliers on the boundary circle $x^2 + y^2 = {R**2}$, then compare all candidate values.",
        ],
        check=chk,
    )


@family("opt_lagrange.box_in_ellipsoid", ["lagrange", "applied-optimization"], 3, "compute", 130,
        "Largest rectangular box inscribed in an ellipsoid")
def box_in_ellipsoid(rng):
    u, v = sp.symbols("u v", positive=True)
    while True:
        a, b, c = rng.randint(1, 6), rng.randint(1, 6), rng.randint(1, 6)
        if len({a, b, c}) < 2:
            continue
        full_box = rng.choice([True, False])
        mult = 8 if full_box else 1
        ans = sp.Rational(mult, 9) * a * b * c * sp.sqrt(3)
        if full_box:
            d1 = sp.Rational(1, 9) * a * b * c * sp.sqrt(3)
            d2 = sp.Rational(8, 27) * a * b * c
            d3 = sp.Rational(8, 3) * a * b * c
            d4 = sp.Rational(4, 9) * a * b * c * sp.sqrt(3)
            distractors = [
                (d1, "misread", "Computed only the first-octant volume $xyz$ instead of the full symmetric box $8xyz$."),
                (d2, "calculation", rf"Used $x/{a} = y/{b} = z/{c} = 1/3$ instead of taking the square root $1/\sqrt{{3}}$."),
                (d3, "calculation", r"Divided by $3$ once instead of dividing each of the three dimensions by $\sqrt{3}$."),
                (d4, "misread", "Used $4xyz$ instead of $8xyz$ for the volume of a box symmetric across all three coordinate planes."),
            ]
            stem = rf"Find the maximum volume of a rectangular box with faces parallel to the coordinate planes inscribed in the ellipsoid $\frac{{x^2}}{{{a**2}}} + \frac{{y^2}}{{{b**2}}} + \frac{{z^2}}{{{c**2}}} = 1$."
            vol_str = "8xyz"
        else:
            d1 = sp.Rational(8, 9) * a * b * c * sp.sqrt(3)
            d2 = sp.Rational(1, 27) * a * b * c
            d3 = sp.Rational(1, 3) * a * b * c
            d4 = sp.Integer(a * b * c)
            distractors = [
                (d1, "misread", "Multiplied by $8$ as if the box extended across all eight octants."),
                (d2, "calculation", rf"Used $x/{a} = y/{b} = z/{c} = 1/3$ instead of taking the square root $1/\sqrt{{3}}$."),
                (d3, "calculation", r"Divided by $3$ once instead of dividing each of the three dimensions by $\sqrt{3}$."),
                (d4, "region", rf"Used the box ${a} \times {b} \times {c}$, whose corner $({a},{b},{c})$ lies outside the ellipsoid."),
            ]
            stem = rf"Find the maximum volume of a rectangular box in the first octant with three faces in the coordinate planes and one vertex $(x,y,z)$ ($x,y,z > 0$) on the ellipsoid $\frac{{x^2}}{{{a**2}}} + \frac{{y^2}}{{{b**2}}} + \frac{{z^2}}{{{c**2}}} = 1$."
            vol_str = "xyz"
        if _all_distinct([ans, d1, d2, d3, d4]):
            break

    # Independent check: substitute u = x^2/a^2, v = y^2/b^2, w = 1 - u - v and maximize u*v*(1 - u - v)
    P = u * v * (1 - u - v)
    sols = sp.solve([sp.diff(P, u), sp.diff(P, v)], (u, v), dict=True)
    interior = [
        s for s in sols
        if float(sp.N(s[u], 15)) > 0 and float(sp.N(s[v], 15)) > 0 and float(sp.N(1 - s[u] - s[v], 15)) > 0
    ]
    chk = sp.simplify(mult * a * b * c * sp.sqrt(P.subs(interior[0])))

    return Q(
        stem=stem,
        answer=ans,
        distractors=distractors,
        solution=[
            rf"Maximize $V(x,y,z) = {vol_str}$ ($x,y,z > 0$) subject to $g(x,y,z) = \frac{{x^2}}{{{a**2}}} + \frac{{y^2}}{{{b**2}}} + \frac{{z^2}}{{{c**2}}} = 1$.",
            rf"Multiplying the components of $\nabla V = \lambda \nabla g$ by $x, y, z$ gives $V = 2\lambda\frac{{x^2}}{{{a**2}}} = 2\lambda\frac{{y^2}}{{{b**2}}} = 2\lambda\frac{{z^2}}{{{c**2}}}$. Since $V > 0$, $\lambda \neq 0$, so $\frac{{x^2}}{{{a**2}}} = \frac{{y^2}}{{{b**2}}} = \frac{{z^2}}{{{c**2}}}$.",
            rf"Since these three equal terms sum to $1$, each equals $\frac{{1}}{{3}}$, so $x = \frac{{{a}}}{{\sqrt{{3}}}}$, $y = \frac{{{b}}}{{\sqrt{{3}}}}$, $z = \frac{{{c}}}{{\sqrt{{3}}}}$.",
            rf"Hence $V_{{\max}} = {vol_str} = \frac{{{mult * a * b * c}}}{{3\sqrt{{3}}}} = {tex(ans)}$.",
        ],
        idea="For a product objective on an ellipsoid, multiply each Lagrange equation by its variable to see that the three quadratic terms in the ellipsoid are equal.",
        hints=[
            rf"Write the box volume in terms of the first-octant vertex $(x,y,z)$: $V = {vol_str}$.",
            r"Multiply the three equations of $\nabla V = \lambda \nabla g$ by $x, y, z$ respectively to relate $x^2/a^2$, $y^2/b^2$, and $z^2/c^2$.",
        ],
        check=chk,
    )


@family("opt_lagrange.equivalent_scaling", ["lagrange", "gradient"], 2, "equivalent", 75,
        "Effect of rescaling the constraint or objective")
def equivalent_scaling(rng):
    x, y, lam = sp.symbols("x y lam", real=True)
    p0, q0, L = rng.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17), (6, 8, 10)])
    if rng.random() < 0.5:
        p0, q0 = q0, p0
    p, q = rng.choice((-1, 1)) * p0, rng.choice((-1, 1)) * q0
    R = rng.choice([2, 3, 4, 5])
    f_expr = p * x + q * y
    g_expr = x**2 + y**2 - sp.Integer(R**2)
    mode = rng.choice(["scale_g", "scale_f"])

    if mode == "scale_g":
        k = rng.choice([2, 3, 4, 5])
        F_expr = f_expr
        G_expr = k * g_expr
        stem = (
            rf"Maximizing $f(x,y) = {tex(f_expr)}$ subject to $g(x,y) = x^2 + y^2 = {R**2}$ gives a unique maximizer $P_0$ with Lagrange multiplier $\lambda_0$. "
            rf"If we keep $f$ unchanged and rewrite the constraint as $G(x,y) = {k}x^2 + {k}y^2 = {k * R**2}$, what happens to the maximizer and multiplier?"
        )
        opts = [
            rf"The maximizer $P_0$ is unchanged, and the multiplier becomes $\lambda_0 / {k}$.",
            rf"The maximizer $P_0$ is unchanged, and the multiplier becomes ${k}\lambda_0$.",
            r"Both the maximizer $P_0$ and the multiplier $\lambda_0$ are unchanged.",
            rf"The maximizer becomes ${k}P_0$, and the multiplier $\lambda_0$ is unchanged.",
            rf"The maximizer becomes $P_0 / {k}$, and the multiplier becomes ${k}\lambda_0$.",
        ]
        distractors = [
            (opts[1], "algebra", rf"Since $\nabla G = {k}\nabla g$, keeping $\nabla f = \lambda_{{\text{{new}}}}\nabla G$ requires dividing $\lambda_0$ by ${k}$, not multiplying."),
            (opts[2], "concept", r"Rescaling $g$ leaves the constraint curve unchanged, but it scales $\nabla g$ and therefore changes $\lambda$."),
            (opts[3], "algebra", rf"The equation ${k}x^2 + {k}y^2 = {k * R**2}$ is the exact same circle $x^2 + y^2 = {R**2}$."),
            (opts[4], "algebra", "Dividing both sides of the constraint equation by a nonzero constant does not change the feasible points."),
        ]
        sol = [
            rf"Dividing ${k}x^2 + {k}y^2 = {k * R**2}$ by ${k}$ gives the exact same circle, so the maximizer $P_0$ does not move.",
            rf"Since $\nabla G = {k}\nabla g$, the equation $\nabla f = \lambda_{{\text{{new}}}}\nabla G = ({k}\lambda_{{\text{{new}}}})\nabla g$ forces $\lambda_{{\text{{new}}}} = \lambda_0 / {k}$.",
            opts[0],
        ]
    else:
        m = rng.choice([2, 3, 4, 5])
        d = rng.randint(1, 9)
        F_expr = m * f_expr + d
        G_expr = g_expr
        stem = (
            rf"Maximizing $f(x,y) = {tex(f_expr)}$ subject to $g(x,y) = x^2 + y^2 = {R**2}$ gives a unique maximizer $P_0$ with Lagrange multiplier $\lambda_0$. "
            rf"If we keep the constraint unchanged and replace $f$ with $F(x,y) = {m}f(x,y) + {d}$, what happens to the maximizer and multiplier?"
        )
        opts = [
            rf"The maximizer $P_0$ is unchanged, and the multiplier becomes ${m}\lambda_0$.",
            rf"The maximizer $P_0$ is unchanged, and the multiplier becomes $\lambda_0 / {m}$.",
            rf"The maximizer $P_0$ is unchanged, and the multiplier becomes ${m}\lambda_0 + {d}$.",
            r"Both the maximizer $P_0$ and the multiplier $\lambda_0$ are unchanged.",
            rf"The maximizer becomes ${m}P_0$, and the multiplier becomes ${m}\lambda_0$.",
        ]
        distractors = [
            (opts[1], "algebra", rf"Since $\nabla F = {m}\nabla f$, we must multiply $\lambda_0$ by ${m}$, not divide by ${m}$."),
            (opts[2], "concept", rf"The additive constant $+{d}$ disappears upon taking the gradient $\nabla F$."),
            (opts[3], "concept", r"Scaling $f$ scales $\nabla f$, which scales $\lambda$ in $\nabla F = \lambda \nabla g$."),
            (opts[4], "algebra", rf"The point ${m}P_0$ does not even lie on the circle $x^2 + y^2 = {R**2}$."),
        ]
        sol = [
            rf"Since ${m} > 0$, multiplying $f$ by ${m}$ and adding ${d}$ preserves the ordering of all values, so $P_0$ is unchanged.",
            rf"Taking gradients gives $\nabla F = {m}\nabla f = ({m}\lambda_0)\nabla g$, so the new multiplier is ${m}\lambda_0$.",
            opts[0],
        ]

    def check():
        def solve_max(obj, con):
            sols = sp.solve([
                sp.diff(obj, x) - lam * sp.diff(con, x),
                sp.diff(obj, y) - lam * sp.diff(con, y),
                con,
            ], (x, y, lam), dict=True)
            best = max(sols, key=lambda s: float(sp.N(obj.subs(s), 20)))
            return sp.Matrix([sp.simplify(best[x]), sp.simplify(best[y])]), sp.simplify(best[lam])

        P0, lam0 = solve_max(f_expr, g_expr)
        Pn, lamn = solve_max(F_expr, G_expr)
        if mode == "scale_g":
            return [
                Pn == P0 and sp.simplify(lamn - lam0 / k) == 0,
                Pn == P0 and sp.simplify(lamn - k * lam0) == 0,
                Pn == P0 and sp.simplify(lamn - lam0) == 0,
                Pn == k * P0 and sp.simplify(lamn - lam0) == 0,
                Pn == P0 / k and sp.simplify(lamn - k * lam0) == 0,
            ]
        return [
            Pn == P0 and sp.simplify(lamn - m * lam0) == 0,
            Pn == P0 and sp.simplify(lamn - lam0 / m) == 0,
            Pn == P0 and sp.simplify(lamn - (m * lam0 + d)) == 0,
            Pn == P0 and sp.simplify(lamn - lam0) == 0,
            Pn == m * P0 and sp.simplify(lamn - m * lam0) == 0,
        ]

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=distractors,
        solution=sol,
        idea=r"The Lagrange multiplier $\lambda$ scales like the ratio of $\nabla f$ to $\nabla g$: scaling $f$ by $m$ scales $\lambda$ by $m$, whereas scaling $g$ by $k$ divides $\lambda$ by $k$.",
        hints=[
            "Check first whether the feasible set and the order of objective values change at all.",
            r"Substitute the new gradients into $\nabla F = \lambda_{\text{new}} \nabla G$ and compare with $\nabla f = \lambda_0 \nabla g$.",
        ],
        check=check,
    )


@family("opt_lagrange.missing_info_sign_lambda", ["lagrange", "gradient"], 4, "missing-info", 85,
        "Whether the sign of lambda classifies a candidate")
def missing_info_sign_lambda(rng):
    x, y, t = sp.symbols("x y t", real=True)
    pts = [(-3, 4), (3, 4), (4, -3), (-4, -3), (2, 1), (-2, 3), (1, -3), (3, 2), (-1, 2), (2, -3)]
    a, b = rng.choice(pts)
    lam0 = rng.choice([-3, -2, -1, 1, 2, 3])
    v0 = rng.randint(-5, 9)
    R2 = a**2 + b**2
    fx0, fy0 = 2 * lam0 * a, 2 * lam0 * b
    lam_tex = {1: "", -1: "-"}.get(lam0, rf"{lam0}\,")

    opts = [
        "Not enough information: $P_0$ could be a constrained local maximum, a constrained local minimum, or neither.",
        rf"$P_0$ must be a constrained local {'maximum' if lam0 > 0 else 'minimum'}, because $\lambda = {lam0}$ is {'positive' if lam0 > 0 else 'negative'}.",
        rf"$P_0$ must be a constrained local {'minimum' if lam0 > 0 else 'maximum'}, because $\nabla f(P_0)$ points {'out of' if lam0 > 0 else 'into'} the circle.",
        r"$P_0$ must be a constrained local extremum (either a maximum or a minimum), because $\lambda \neq 0$ rules out a saddle.",
        r"$P_0$ cannot be a constrained local extremum, because $\nabla f(P_0) \neq \mathbf{0}$.",
    ]

    def check():
        lin = v0 + 2 * lam0 * (a * (x - a) + b * (y - b))
        tan_sq = (b * x - a * y) ** 2
        K = abs(lam0) + 1
        f_min = lin + K * tan_sq
        f_max = lin - K * tan_sq
        f_inf = lin + sp.Rational(lam0, R2) * tan_sq + (b * x - a * y) ** 3

        def classify(fe):
            if fe.subs({x: a, y: b}) != v0:
                return "bad"
            if sp.diff(fe, x).subs({x: a, y: b}) != fx0 or sp.diff(fe, y).subs({x: a, y: b}) != fy0:
                return "bad"
            xt = a * sp.cos(t) - b * sp.sin(t)
            yt = b * sp.cos(t) + a * sp.sin(t)
            h = fe.subs({x: xt, y: yt})
            d1 = sp.simplify(sp.diff(h, t).subs(t, 0))
            d2 = sp.simplify(sp.diff(h, t, 2).subs(t, 0))
            d3 = sp.simplify(sp.diff(h, t, 3).subs(t, 0))
            if d1 != 0:
                return "bad"
            if d2 > 0:
                return "min"
            if d2 < 0:
                return "max"
            if d3 != 0:
                return "neither"
            return "bad"

        types = {classify(f_min), classify(f_max), classify(f_inf)}
        return [
            types == {"min", "max", "neither"},
            types == ({"max"} if lam0 > 0 else {"min"}),
            types == ({"min"} if lam0 > 0 else {"max"}),
            "neither" not in types,
            ("min" not in types) and ("max" not in types),
        ]

    return Q(
        stem=rf"A smooth function $f(x,y)$ is restricted to the circle $g(x,y) = x^2 + y^2 = {R2}$. At $P_0 = ({a}, {b})$, you are given only that $f(P_0) = {v0}$ and $\nabla f(P_0) = \langle {fx0}, {fy0} \rangle$, which satisfies $\nabla f(P_0) = {lam_tex}\nabla g(P_0)$. What can be concluded about $P_0$ on this circle?",
        answer=opts[0],
        distractors=[
            (opts[1], "concept", r"The sign of $\lambda$ only tells how $f$ changes perpendicular to the circle, not along the circle."),
            (opts[2], "concept", r"The direction of $\nabla f(P_0)$ normal to the circle does not determine curvature of $f$ along the circle."),
            (opts[3], "theorem", r"$\nabla f = \lambda \nabla g$ is only a first-order necessary condition; a candidate can be a constrained inflection point."),
            (opts[4], "concept", r"At a constrained extremum, $\nabla f$ need not be zero; it only needs to be parallel to $\nabla g$."),
        ],
        solution=[
            rf"The equation $\nabla f(P_0) = {lam_tex}\nabla g(P_0)$ is only a first-order necessary condition showing that the directional derivative of $f$ tangent to the circle is $0$.",
            rf"Let $w = {tex(b * x - a * y)}$, which is $0$ at $P_0$ and changes sign there along the circle. The function $h(x,y) = {v0} {'+' if lam0 > 0 else '-'} {'' if abs(lam0) == 1 else abs(lam0)}(x^2 + y^2 - {R2})$ has the given value and gradient at $P_0$ and is constant on the circle.",
            r"Since $w^2$ and $w^3$ have zero value and zero gradient at $P_0$, the functions $h + w^2$, $h - w^2$ and $h + w^3$ all fit the given data. On the circle they have a local minimum, a local maximum, and neither at $P_0$.",
            opts[0],
        ],
        idea=r"The value and sign of $\lambda$ at a single point do not classify a constrained candidate as a maximum, minimum, or neither; you must compare values or use second-order information along the constraint.",
        hints=[
            r"Does knowing $\nabla f(P_0)$ tell you the second derivative of $f$ as you walk along the circle?",
            rf"Notice that $({tex(b * x - a * y)})^2$ and its gradient both vanish at $({a}, {b})$, yet it is positive everywhere else on the circle near $P_0$.",
        ],
        check=check,
    )


@family("opt_lagrange.sensitivity_multiplier", ["lagrange", "chain-rule"], 5, "unfamiliar", 135,
        "Rate of change of optimal value with respect to the constraint")
def sensitivity_multiplier(rng):
    c_sym = sp.Symbol("c", positive=True)
    if rng.random() < 0.5:
        triples = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (6, 8, 10), (9, 12, 15), (7, 24, 25)]
        while True:
            p0, q0, L = rng.choice(triples)
            if rng.random() < 0.5:
                p0, q0 = q0, p0
            p, q = rng.choice((-1, 1)) * p0, rng.choice((-1, 1)) * q0
            R = rng.choice([2, 3, 4, 5])
            ans = sp.Rational(L, 2 * R)
            d1 = sp.Rational(L, R)
            d2 = sp.Integer(L * R)
            d3 = sp.Rational(L, 2 * R**2)
            d4 = sp.Rational(2 * R, L)
            if _all_distinct([ans, d1, d2, d3, d4]):
                break
        x, y = sp.symbols("x y", real=True)
        f_expr = p * x + q * y
        stem = rf"Let $M(c)$ be the absolute maximum value of $f(x,y) = {tex(f_expr)}$ subject to the constraint $x^2 + y^2 = c$ (for $c > 0$). Find the exact rate of change $M'({R**2})$."
        distractors = [
            (d1, "formula", r"Dropped the factor of $\frac{1}{2}$ in $\frac{d}{dc}\sqrt{c}$ (or the factor of $2$ in $\nabla(x^2+y^2)$)."),
            (d2, "misread", rf"Reported the maximum value $M({R**2})$ itself instead of the derivative $M'({R**2})$."),
            (d3, "calculation", rf"Divided by $c_0 = {R**2}$ instead of $\sqrt{{c_0}} = {R}$."),
            (d4, "formula", r"Inverted $\nabla f = \lambda \nabla g$ and computed $1/\lambda$ instead of $\lambda$."),
        ]
        sol = [
            rf"At the maximizer on $x^2 + y^2 = c$, $\nabla f = \lambda \nabla g$ gives $({p}, {q}) = 2\lambda(x,y)$, so $4\lambda^2 c = {L**2}$. At the maximum $\lambda > 0$, so $\lambda = \frac{{{L}}}{{2\sqrt{{c}}}}$.",
            rf"By the chain rule along the curve of maximizers, $M'(c) = \nabla f \cdot \mathbf{{r}}'(c) = \lambda \nabla g \cdot \mathbf{{r}}'(c) = \lambda$, because $g(\mathbf{{r}}(c)) = c$ has derivative $1$.",
            rf"Evaluating at $c = {R**2}$ gives $M'({R**2}) = \frac{{{L}}}{{2 \cdot {R}}} = {tex(ans)}$.",
        ]
        # Independent check: Cauchy-Schwarz gives M(c) = sqrt((p^2+q^2)*c), differentiate directly
        chk = sp.diff(sp.sqrt(sp.Integer(p**2 + q**2) * c_sym), c_sym).subs(c_sym, R**2)
    else:
        triples = [(3, 4, 5), (5, 12, 13), (6, 8, 10)]
        while True:
            a0, b0, L = rng.choice(triples)
            if rng.random() < 0.5:
                a0, b0 = b0, a0
            a, b = rng.choice((-1, 1)) * a0, rng.choice((-1, 1)) * b0
            c0 = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10])
            ans = sp.Rational(2 * c0, L**2)
            d1 = sp.Rational(c0, L**2)
            d2 = sp.Rational(c0**2, L**2)
            d3 = sp.Rational(2 * c0, L)
            d4 = sp.Rational(L**2, 2 * c0)
            if _all_distinct([ans, d1, d2, d3, d4]):
                break
        x, y = sp.symbols("x y", real=True)
        g_expr = a * x + b * y
        stem = rf"Let $m(c)$ be the absolute minimum value of $f(x,y) = x^2 + y^2$ subject to the constraint ${tex(g_expr)} = c$ (for $c > 0$). Find the exact rate of change $m'({c0})$."
        distractors = [
            (d1, "formula", r"Dropped the factor of $2$ when differentiating $c^2$ (or in $\nabla(x^2+y^2)$)."),
            (d2, "misread", rf"Reported the minimum value $m({c0})$ itself instead of the derivative $m'({c0})$."),
            (d3, "calculation", rf"Divided by $\sqrt{{{a**2}+{b**2}}} = {L}$ instead of ${a**2}+{b**2} = {L**2}$."),
            (d4, "formula", r"Inverted $\nabla f = \lambda \nabla g$ and computed $1/\lambda$ instead of $\lambda$."),
        ]
        sol = [
            rf"From $\nabla f = \lambda \nabla g$, $2x = {a}\lambda$ and $2y = {b}\lambda$, so $x = \frac{{{a}\lambda}}{{2}}$ and $y = \frac{{{b}\lambda}}{{2}}$.",
            rf"Substituting into ${tex(g_expr)} = c$ gives $\frac{{{L**2}}}{{2}}\lambda = c$, so $\lambda = \frac{{2c}}{{{L**2}}}$.",
            r"By the chain rule along the curve of minimizers $\mathbf{r}(c)$, $m'(c) = \nabla f \cdot \mathbf{r}'(c) = \lambda \nabla g \cdot \mathbf{r}'(c) = \lambda$, because $g(\mathbf{r}(c)) = c$ has derivative $1$.",
            rf"Evaluating at $c = {c0}$ gives $m'({c0}) = {tex(ans)}$.",
        ]
        # Independent check: squared distance from origin to line ax + by = c is c^2 / (a^2 + b^2)
        chk = sp.diff(c_sym**2 / sp.Integer(a**2 + b**2), c_sym).subs(c_sym, c0)

    return Q(
        stem=stem,
        answer=ans,
        distractors=distractors,
        solution=sol,
        idea=r"The Lagrange multiplier $\lambda$ equals the rate of change of the optimal value with respect to the constraint constant $c$.",
        hints=[
            r"Either find the optimal value explicitly as a function of $c$ and differentiate, or use the chain rule to relate the derivative to $\lambda$.",
            r"Along the smooth curve of optimizers $\mathbf{r}(c)$, $\frac{d}{dc}f(\mathbf{r}(c)) = \nabla f \cdot \mathbf{r}'(c) = \lambda \nabla g \cdot \mathbf{r}'(c) = \lambda$.",
        ],
        check=chk,
    )


@family("opt_lagrange.two_constraints_3d", ["lagrange", "planes", "gradient"], 5, "compute", 160,
        "Extrema with two constraints in space")
def two_constraints_3d(rng):
    x, y, z, u, v = sp.symbols("x y z u v", real=True)
    triples = [(3, 4, 5), (4, 3, 5), (5, 12, 13), (12, 5, 13), (6, 8, 10), (8, 6, 10)]
    while True:
        A0, B0, L = rng.choice(triples)
        A, B = rng.choice((-1, 1)) * A0, rng.choice((-1, 1)) * B0
        c = rng.choice([-2, -1, 1, 2])
        p, q = rng.choice([-2, -1, 1, 2]), rng.choice([-2, -1, 1, 2])
        d = rng.choice([-4, -3, -2, -1, 1, 2, 3, 4])
        R = rng.choice([2, 3, 4])
        a, b = A + c * p, B + c * q
        if a == 0 or b == 0:
            continue
        mode = rng.choice(["maximum", "minimum"])
        sgn = 1 if mode == "maximum" else -1
        ans = sp.Integer(c * d + sgn * R * L)
        d1 = sp.Integer(sgn * R * L)
        d2 = sp.Integer(c * d - sgn * R * L)
        d3 = sp.Integer(c * d + sgn * R**2 * L)
        d4 = sp.Integer(c * d + sgn * R * (abs(A) + abs(B)))
        if _all_distinct([ans, d1, d2, d3, d4]):
            break

    f_expr = a * x + b * y + c * z
    plane_lhs = p * x + q * y + z

    # Independent check: parametrize intersection curve x = R*cos t, y = R*sin t, z = d - p*x - q*y
    F_uv = sp.expand(f_expr.subs({x: R * u, y: R * v, z: d - p * R * u - q * R * v}))
    dt_eq = sp.expand(-v * sp.diff(F_uv, u) + u * sp.diff(F_uv, v))
    sols = sp.solve([dt_eq, u**2 + v**2 - 1], (u, v), dict=True)
    vals = [sp.simplify(F_uv.subs(s)) for s in sols]
    chk = (max if mode == "maximum" else min)(vals, key=lambda val: float(sp.N(val, 20)))

    lam_s, mu_s = sp.symbols("lambda mu")
    return Q(
        stem=rf"Find the absolute {mode} value of $f(x,y,z) = {tex(f_expr)}$ on the curve of intersection of the cylinder $x^2 + y^2 = {R**2}$ and the plane ${tex(plane_lhs)} = {d}$.",
        answer=ans,
        distractors=[
            (d1, "misread", rf"Dropped the constant term ${c * d}$ coming from substituting $z = {tex(d - p * x - q * y)}$."),
            (d2, "sign", "Found the opposite extreme value on the intersection ellipse."),
            (d3, "calculation", rf"Used ${R**2}$ instead of the cylinder radius ${R}$."),
            (d4, "region", rf"Allowed $|x| = {R}$ and $|y| = {R}$ simultaneously instead of staying on $x^2 + y^2 = {R**2}$."),
        ],
        solution=[
            rf"With $g(x,y,z) = x^2 + y^2 = {R**2}$ and $h(x,y,z) = {tex(plane_lhs)} = {d}$, the condition $\nabla f = \lambda \nabla g + \mu \nabla h$ gives ${a} = {tex(2 * lam_s * x + p * mu_s)}$, ${b} = {tex(2 * lam_s * y + q * mu_s)}$, and ${c} = \mu$.",
            rf"Substituting $\mu = {c}$ yields $2\lambda x = {A}$ and $2\lambda y = {B}$, so $x = \frac{{{A}}}{{2\lambda}}$ and $y = \frac{{{B}}}{{2\lambda}}$.",
            rf"From $x^2 + y^2 = {R**2}$, we get $\frac{{{L**2}}}{{4\lambda^2}} = {R**2}$, so $2\lambda = \pm\frac{{{L}}}{{{R}}}$ and $(x,y) = \pm\frac{{{R}}}{{{L}}}({A},{B})$.",
            rf"Using $z = {tex(d - p * x - q * y)}$, we get $f = {tex(c * d + A * x + B * y)} = {c * d} \pm {R * L}$. The absolute {mode} value is ${tex(ans)}$.",
        ],
        idea=r"With two constraints $g = c_1$ and $h = c_2$, solve $\nabla f = \lambda \nabla g + \mu \nabla h$ together with both constraint equations.",
        hints=[
            rf"Set up $\nabla f = \lambda \nabla g + \mu \nabla h$ for $g = x^2 + y^2$ and $h = {tex(plane_lhs)}$.",
            r"The $z$-component gives $\mu$ immediately; substitute it into the $x$- and $y$-components to express $x$ and $y$ in terms of $\lambda$.",
            rf"Use $x^2 + y^2 = {R**2}$ to solve for $2\lambda$, then substitute $z = {tex(d - p * x - q * y)}$ into $f$.",
        ],
        check=chk,
    )
