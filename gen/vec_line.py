"""Question families for vector fields, scalar line integrals, work, circulation, and flux (Briggs 17.1-17.2)."""
import math
import mpmath
import sympy as sp
from gen.core import Q, family, nz, tex, vec


def _quad(fn, a, b):
    """Deterministic numerical integral with mpmath."""
    with mpmath.workdps(20):
        return float(mpmath.quad(fn, [a, b]))


def _same_1d(e1, e2, var):
    """Check equality of two 1D sympy expressions at several positive points."""
    diff = e1 - e2
    for val in (sp.Rational(1, 2), sp.Integer(1), sp.Rational(3, 2), sp.Integer(2)):
        if abs(complex(diff.subs(var, val).evalf())) > 1e-9:
            return False
    return True


def _par(n):
    """Integer to print after an operator, in parentheses when negative."""
    return f"({n})" if n < 0 else str(n)


def _distinct_scalars(vals):
    return len({sp.nsimplify(v) for v in vals}) == len(vals)


def _distinct_tuples(vals):
    return len({tuple(sp.nsimplify(c) for c in v) for v in vals}) == len(vals)


# ---------------------------------------------------------------------------
# 1. vector-fields | Level 1 | compute | Computational
# ---------------------------------------------------------------------------
@family("vec_line.grad_field_eval", ["vector-fields", "gradient"], 1, "compute", 75,
        "Evaluate a gradient vector field at a point")
def grad_field_eval(rng):
    x, y, z = sp.symbols("x y z", real=True)
    while True:
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        x0, y0, z0 = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
        phi = a * x**2 * y + b * y**2 * z + c * x * z
        Fx = 2 * a * x0 * y0 + c * z0
        Fy = a * x0**2 + 2 * b * y0 * z0
        Fz = b * y0**2 + c * x0
        ans = sp.Tuple(Fx, Fy, Fz)
        d1 = sp.Tuple(a * x0 * y0 + c * z0, a * x0**2 + b * y0 * z0, b * y0**2 + c * x0)
        d2 = sp.Tuple(-Fx, -Fy, -Fz)
        d3 = sp.Tuple(Fy, Fx, Fz)
        d4 = sp.Tuple(Fx + b * y0**2 * z0, Fy + c * x0 * z0, Fz + a * x0**2 * y0)
        if any((Fx, Fy, Fz)) and _distinct_tuples([ans, d1, d2, d3, d4]):
            break

    # Independent check: central differences are exact for degree <= 2 in each variable.
    def phi_val(xv, yv, zv):
        return a * xv**2 * yv + b * yv**2 * zv + c * xv * zv

    h = sp.Rational(1, 5)
    check_val = sp.Tuple(
        (phi_val(x0 + h, y0, z0) - phi_val(x0 - h, y0, z0)) / (2 * h),
        (phi_val(x0, y0 + h, z0) - phi_val(x0, y0 - h, z0)) / (2 * h),
        (phi_val(x0, y0, z0 + h) - phi_val(x0, y0, z0 - h)) / (2 * h),
    )

    grad_sym = [sp.diff(phi, x), sp.diff(phi, y), sp.diff(phi, z)]
    return Q(
        stem=(rf"Let $\mathbf F = \nabla\varphi$ be the gradient vector field of "
              rf"$\varphi(x,y,z) = {tex(phi)}$. "
              rf"Evaluate $\mathbf F({x0},{y0},{z0})$ as an ordered triple $(F_1, F_2, F_3)$."),
        answer=ans,
        distractors=[
            (d1, "calculation", r"The factor of $2$ from the power rule was dropped when differentiating the squared terms."),
            (d2, "sign", r"This gives $-\nabla\varphi(P)$, the opposite of the gradient vector field."),
            (d3, "coordinates", r"The first two partial derivatives $\varphi_x$ and $\varphi_y$ were swapped."),
            (d4, "concept", r"In each partial derivative, the term that does not contain the variable was kept unchanged instead of becoming $0$."),
        ],
        solution=[
            rf"Compute the three partial derivatives: $\nabla\varphi(x,y,z) = {vec(grad_sym)}$.",
            rf"Substitute $(x,y,z)=({x0},{y0},{z0})$: $\varphi_x={Fx}$, $\varphi_y={Fy}$, $\varphi_z={Fz}$.",
            rf"Hence $\mathbf F({x0},{y0},{z0}) = {tex(ans)}$.",
        ],
        idea=r"The gradient field $\mathbf F = \nabla\varphi$ attaches the vector $\langle \varphi_x, \varphi_y, \varphi_z \rangle$ to each point.",
        hints=[
            r"Differentiate $\varphi$ with respect to $x$, $y$, and $z$ separately, holding the other two variables fixed.",
            r"Evaluate each partial derivative at the given point before forming the triple.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 2. vector-fields | Level 2 | concept | Conceptual
# ---------------------------------------------------------------------------
@family("vec_line.match_field_description", ["vector-fields"], 2, "concept", 75,
        "Match a planar vector field to a geometric description")
def match_field_description(rng):
    scenario = rng.randrange(6)
    k = rng.choice([2, 3, 4, 5])
    pts_nonzero = [(1.0, 0.0), (0.0, 2.0), (-1.5, 2.0), (2.0, -1.5), (-2.0, -3.0), (3.0, 4.0)]
    pts_shear = [(1.0, 2.0), (-3.0, 1.5), (2.0, -2.5), (-1.0, -3.0), (2.5, 0.0), (-1.5, 0.0)]

    if scenario == 0:
        stem = (rf"Which planar vector field on $\mathbb R^2\setminus\{{(0,0)\}}$ points radially outward "
                rf"from the origin everywhere and has constant magnitude ${k}$?")
        cands = [
            (rf"$\mathbf F(x,y)=\frac{{{k}}}{{\sqrt{{x^2+y^2}}}}\langle x,y\rangle$",
             lambda x, y: (k * x / math.hypot(x, y), k * y / math.hypot(x, y)), None, None),
            (rf"$\mathbf F(x,y)={k}\langle x,y\rangle$",
             lambda x, y: (k * x, k * y), "concept",
             r"This field points radially outward, but its magnitude grows linearly with distance instead of staying constant."),
            (rf"$\mathbf F(x,y)=\frac{{{k}}}{{x^2+y^2}}\langle x,y\rangle$",
             lambda x, y: (k * x / (x * x + y * y), k * y / (x * x + y * y)), "formula",
             r"Dividing by $x^2+y^2$ instead of $\sqrt{x^2+y^2}$ makes the magnitude decay like $1/\sqrt{x^2+y^2}$ instead of staying constant."),
            (rf"$\mathbf F(x,y)=\frac{{-{k}}}{{\sqrt{{x^2+y^2}}}}\langle x,y\rangle$",
             lambda x, y: (-k * x / math.hypot(x, y), -k * y / math.hypot(x, y)), "sign",
             r"The negative sign makes the field point radially inward toward the origin."),
            (rf"$\mathbf F(x,y)=\frac{{{k}}}{{\sqrt{{x^2+y^2}}}}\langle -y,x\rangle$",
             lambda x, y: (-k * y / math.hypot(x, y), k * x / math.hypot(x, y)), "coordinates",
             r"Swapping the components with a minus sign produces counterclockwise circular flow, not radial flow."),
        ]

        def pred(fn):
            for x, y in pts_nonzero:
                fx, fy = fn(x, y)
                if x * fx + y * fy <= 1e-6 or abs(x * fy - y * fx) > 1e-6 or abs(math.hypot(fx, fy) - k) > 1e-6:
                    return False
            return True

        sol = [
            r"The unit radial outward vector at $(x,y)\ne(0,0)$ is $\frac{1}{\sqrt{x^2+y^2}}\langle x,y\rangle$.",
            rf"Multiplying by ${k}$ gives constant magnitude ${k}$: {cands[0][0]}.",
        ]
    elif scenario == 1:
        stem = (rf"Which planar vector field on $\mathbb R^2$ points radially inward toward the origin "
                rf"at every nonzero point and has magnitude ${k}\sqrt{{x^2+y^2}}$?")
        cands = [
            (rf"$\mathbf F(x,y)=\langle -{k}x, -{k}y\rangle$",
             lambda x, y: (-k * x, -k * y), None, None),
            (rf"$\mathbf F(x,y)=\langle {k}x, {k}y\rangle$",
             lambda x, y: (k * x, k * y), "sign",
             r"Positive signs make the vectors point radially outward away from the origin."),
            (rf"$\mathbf F(x,y)=\frac{{-{k}}}{{\sqrt{{x^2+y^2}}}}\langle x,y\rangle$",
             lambda x, y: (-k * x / math.hypot(x, y), -k * y / math.hypot(x, y)), "formula",
             r"Dividing by $\sqrt{x^2+y^2}$ normalizes the magnitude to a constant instead of growing with distance."),
            (rf"$\mathbf F(x,y)=\langle -{k}y, {k}x\rangle$",
             lambda x, y: (-k * y, k * x), "coordinates",
             r"This field is tangent to origin-centered circles rather than pointing toward the origin."),
            (rf"$\mathbf F(x,y)=\langle -{k}x^2, -{k}y^2\rangle$",
             lambda x, y: (-k * x * x, -k * y * y), "concept",
             r"Squaring the coordinates makes both components at most $0$ at every point, so at $(-1,0)$, for example, the field points away from the origin."),
        ]

        def pred(fn):
            for x, y in pts_nonzero:
                fx, fy = fn(x, y)
                r = math.hypot(x, y)
                if x * fx + y * fy >= -1e-6 or abs(x * fy - y * fx) > 1e-6 or abs(math.hypot(fx, fy) - k * r) > 1e-6:
                    return False
            return True

        sol = [
            r"Radial inward vectors are negative scalar multiples of the position vector $\langle x,y\rangle$.",
            rf"Since $\lVert\langle -x,-y\rangle\rVert=\sqrt{{x^2+y^2}}$, scaling by ${k}$ gives {cands[0][0]}.",
        ]
    elif scenario == 2:
        stem = (rf"Which planar vector field on $\mathbb R^2$ is tangent to every origin-centered circle, "
                rf"points counterclockwise, and has magnitude ${k}\sqrt{{x^2+y^2}}$?")
        cands = [
            (rf"$\mathbf F(x,y)=\langle -{k}y, {k}x\rangle$",
             lambda x, y: (-k * y, k * x), None, None),
            (rf"$\mathbf F(x,y)=\langle {k}y, -{k}x\rangle$",
             lambda x, y: (k * y, -k * x), "orientation",
             r"This field is tangent to origin-centered circles, but it points clockwise rather than counterclockwise."),
            (rf"$\mathbf F(x,y)=\langle {k}x, {k}y\rangle$",
             lambda x, y: (k * x, k * y), "concept",
             r"This field points radially outward rather than tangent to circles."),
            (rf"$\mathbf F(x,y)=\frac{{{k}}}{{\sqrt{{x^2+y^2}}}}\langle -y, x\rangle$",
             lambda x, y: (-k * y / math.hypot(x, y), k * x / math.hypot(x, y)), "formula",
             r"Dividing by distance makes the magnitude constant instead of proportional to $\sqrt{x^2+y^2}$."),
            (rf"$\mathbf F(x,y)=\langle {k}y, {k}x\rangle$",
             lambda x, y: (k * y, k * x), "sign",
             r"Without a minus sign on one component, the vector is orthogonal to $\langle x,y\rangle$ only on the coordinate axes."),
        ]

        def pred(fn):
            for x, y in pts_nonzero:
                fx, fy = fn(x, y)
                r = math.hypot(x, y)
                if abs(x * fx + y * fy) > 1e-6 or x * fy - y * fx <= 1e-6 or abs(math.hypot(fx, fy) - k * r) > 1e-6:
                    return False
            return True

        sol = [
            r"At $(x,y)=(1,0)$ a counterclockwise tangent points upward, along $\langle 0,1\rangle$, matching $\langle -y,x\rangle$.",
            rf"Since $\lVert\langle -y,x\rangle\rVert=\sqrt{{x^2+y^2}}$, scaling by ${k}$ gives {cands[0][0]}.",
        ]
    elif scenario == 3:
        stem = (rf"Which planar vector field on $\mathbb R^2\setminus\{{(0,0)\}}$ is tangent to every origin-centered circle, "
                rf"points clockwise, and has constant magnitude ${k}$?")
        cands = [
            (rf"$\mathbf F(x,y)=\frac{{{k}}}{{\sqrt{{x^2+y^2}}}}\langle y,-x\rangle$",
             lambda x, y: (k * y / math.hypot(x, y), -k * x / math.hypot(x, y)), None, None),
            (rf"$\mathbf F(x,y)=\frac{{{k}}}{{\sqrt{{x^2+y^2}}}}\langle -y,x\rangle$",
             lambda x, y: (-k * y / math.hypot(x, y), k * x / math.hypot(x, y)), "orientation",
             r"This has constant magnitude and is tangent to circles, but it rotates counterclockwise."),
            (rf"$\mathbf F(x,y)=\langle {k}y, -{k}x\rangle$",
             lambda x, y: (k * y, -k * x), "formula",
             r"Omitting the denominator $\sqrt{x^2+y^2}$ makes the length grow with distance instead of staying constant."),
            (rf"$\mathbf F(x,y)=\frac{{{k}}}{{x^2+y^2}}\langle y,-x\rangle$",
             lambda x, y: (k * y / (x * x + y * y), -k * x / (x * x + y * y)), "formula",
             r"Dividing by $x^2+y^2$ gives magnitude proportional to $1/\sqrt{x^2+y^2}$, not a constant."),
            (rf"$\mathbf F(x,y)=\frac{{{k}}}{{\sqrt{{x^2+y^2}}}}\langle x,-y\rangle$",
             lambda x, y: (k * x / math.hypot(x, y), -k * y / math.hypot(x, y)), "coordinates",
             r"Keeping $x$ first and $-y$ second is not orthogonal to $\langle x,y\rangle$ on the axes."),
        ]

        def pred(fn):
            for x, y in pts_nonzero:
                fx, fy = fn(x, y)
                if abs(x * fx + y * fy) > 1e-6 or x * fy - y * fx >= -1e-6 or abs(math.hypot(fx, fy) - k) > 1e-6:
                    return False
            return True

        sol = [
            r"At $(1,0)$ a clockwise tangent points downward, along $\langle 0,-1\rangle$, matching $\langle y,-x\rangle$.",
            rf"Normalizing by $\sqrt{{x^2+y^2}}$ and multiplying by ${k}$ yields {cands[0][0]}.",
        ]
    elif scenario == 4:
        stem = (rf"Which planar vector field on $\mathbb R^2\setminus\{{(0,0)\}}$ points radially outward "
                rf"from the origin and has inverse-square magnitude $\frac{{{k}}}{{x^2+y^2}}$?")
        cands = [
            (rf"$\mathbf F(x,y)=\frac{{{k}}}{{(x^2+y^2)^{{3/2}}}}\langle x,y\rangle$",
             lambda x, y: (k * x / math.hypot(x, y)**3, k * y / math.hypot(x, y)**3), None, None),
            (rf"$\mathbf F(x,y)=\frac{{{k}}}{{x^2+y^2}}\langle x,y\rangle$",
             lambda x, y: (k * x / (x * x + y * y), k * y / (x * x + y * y)), "formula",
             rf"Because $\langle x,y\rangle$ already has length $r=\sqrt{{x^2+y^2}}$, dividing by $r^2$ gives magnitude ${k}/r$ instead of ${k}/r^2$."),
            (rf"$\mathbf F(x,y)=\frac{{{k}}}{{\sqrt{{x^2+y^2}}}}\langle x,y\rangle$",
             lambda x, y: (k * x / math.hypot(x, y), k * y / math.hypot(x, y)), "formula",
             r"Dividing by $\sqrt{x^2+y^2}$ gives constant magnitude instead of inverse-square decay."),
            (rf"$\mathbf F(x,y)=\frac{{-{k}}}{{(x^2+y^2)^{{3/2}}}}\langle x,y\rangle$",
             lambda x, y: (-k * x / math.hypot(x, y)**3, -k * y / math.hypot(x, y)**3), "sign",
             r"The minus sign makes the field point radially inward rather than outward."),
            (rf"$\mathbf F(x,y)=\frac{{{k}}}{{(x^2+y^2)^2}}\langle x,y\rangle$",
             lambda x, y: (k * x / (x * x + y * y)**2, k * y / (x * x + y * y)**2), "algebra",
             rf"With $r=\sqrt{{x^2+y^2}}$, dividing by $r^4$ gives magnitude ${k}/r^3$ because $\langle x,y\rangle$ contributes one factor of $r$."),
        ]

        def pred(fn):
            for x, y in pts_nonzero:
                fx, fy = fn(x, y)
                r2 = x * x + y * y
                if x * fx + y * fy <= 1e-6 or abs(x * fy - y * fx) > 1e-6 or abs(math.hypot(fx, fy) - k / r2) > 1e-6:
                    return False
            return True

        sol = [
            rf"With $r=\sqrt{{x^2+y^2}}$, write the field as magnitude times unit radial vector: $\frac{{{k}}}{{r^2}}\cdot\frac{{\langle x,y\rangle}}{{r}} = \frac{{{k}}}{{r^3}}\langle x,y\rangle$.",
            rf"Since $r^3=(x^2+y^2)^{{3/2}}$, this is {cands[0][0]}.",
        ]
    else:
        stem = (rf"Which planar vector field on $\mathbb R^2$ is everywhere horizontal, vanishes on the $x$-axis, "
                rf"points right for $y>0$, points left for $y<0$, and has magnitude ${k}|y|$?")
        cands = [
            (rf"$\mathbf F(x,y)=\langle {k}y, 0\rangle$",
             lambda x, y: (k * y, 0.0), None, None),
            (rf"$\mathbf F(x,y)=\langle {k}x, 0\rangle$",
             lambda x, y: (k * x, 0.0), "coordinates",
             r"This field vanishes on the $y$-axis and changes sign across $x=0$ rather than across the $x$-axis."),
            (rf"$\mathbf F(x,y)=\langle 0, {k}y\rangle$",
             lambda x, y: (0.0, k * y), "coordinates",
             r"Placing the nonzero component second makes the field vertical instead of horizontal."),
            (rf"$\mathbf F(x,y)=\langle -{k}y, 0\rangle$",
             lambda x, y: (-k * y, 0.0), "sign",
             r"The negative sign reverses the flow so it points left for $y>0$ and right for $y<0$."),
            (rf"$\mathbf F(x,y)=\langle {k}|y|, 0\rangle$",
             lambda x, y: (k * abs(y), 0.0), "concept",
             r"Using $|y|$ makes the vectors point right in both the upper and lower half-planes."),
        ]

        def pred(fn):
            for x, y in pts_shear:
                fx, fy = fn(x, y)
                if abs(fy) > 1e-6 or abs(abs(fx) - k * abs(y)) > 1e-6:
                    return False
                if y > 0 and fx <= 1e-6:
                    return False
                if y < 0 and fx >= -1e-6:
                    return False
                if y == 0 and abs(fx) > 1e-6:
                    return False
            return True

        sol = [
            r"Every vector is horizontal, so the second component must be $0$.",
            rf"The first component must change sign with $y$ and have absolute value ${k}|y|$, giving {cands[0][0]}.",
        ]

    def check():
        return [pred(c[1]) for c in cands]

    return Q(
        stem=stem,
        answer=cands[0][0],
        distractors=[(c[0], c[2], c[3]) for c in cands[1:]],
        solution=sol,
        idea="Test a few sample points and compute the magnitude of a vector field separately from its direction.",
        hints=[
            "Check the direction of each candidate at two or three simple test points such as $(1,0)$, $(0,1)$, and $(0,-1)$.",
            r"Compute $\lVert\mathbf F(x,y)\rVert$ explicitly and compare how it depends on distance $r=\sqrt{x^2+y^2}$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 3. vector-fields | Level 3 | multi-topic | Conceptual
# ---------------------------------------------------------------------------
@family("vec_line.level_curve_gradient", ["vector-fields", "gradient", "domains-levels"], 3, "multi-topic", 90,
        "Vector field orthogonal to a family of level curves")
def level_curve_gradient(rng):
    x, y = sp.symbols("x y", real=True)
    kind_curve = rng.randrange(3)

    if kind_curve == 0:
        a = rng.choice([1, 2, 3, 4])
        b = rng.choice([k for k in [1, 2, 3, 4] if k != a])
        phi = a * x**2 + b * y**2
        desc = rf"ellipses ${tex(phi)} = c$ ($c>0$)"
        cands = [
            ((a * x, b * y), None, None),
            ((-b * y, a * x), "concept", r"This field is tangent to every ellipse in the family rather than orthogonal to it."),
            ((b * x, a * y), "coordinates", rf"Swapping the coefficients ${a}$ and ${b}$ breaks orthogonality wherever $xy\ne 0$."),
            ((-a * x, -b * y), "sign", r"This field is orthogonal to the ellipses, but it points toward decreasing values of $c$."),
            ((x, y), "concept", r"The radial field $\langle x,y\rangle$ is orthogonal to circles, not ellipses with unequal axes."),
        ]
    elif kind_curve == 1:
        a = rng.choice([1, 2, 3, 4])
        b = rng.choice([k for k in [1, 2, 3, 4] if k != a])
        phi = a * x**2 - b * y**2
        desc = rf"hyperbolas ${tex(phi)} = c$ ($c\ne 0$)"
        cands = [
            ((a * x, -b * y), None, None),
            ((b * y, a * x), "concept", r"This field is tangent to the hyperbolas rather than orthogonal to them."),
            ((a * x, b * y), "sign", r"Omitting the minus sign in the second component breaks orthogonality to the hyperbolas."),
            ((-a * x, b * y), "sign", r"This field is orthogonal to the hyperbolas, but it points toward decreasing $c$."),
            ((b * x, -a * y), "coordinates", r"Swapping the coefficients breaks orthogonality wherever $xy\ne 0$."),
        ]
    else:
        a = rng.choice([1, 2, 3, 4, 5])
        phi = y - a * x**2
        desc = rf"parabolas ${tex(phi)} = c$"
        cands = [
            ((-2 * a * x, sp.Integer(1)), None, None),
            ((sp.Integer(1), 2 * a * x), "concept", rf"This vector is tangent to each parabola ${tex(phi)}=c$, not orthogonal to it."),
            ((2 * a * x, sp.Integer(1)), "sign", rf"Dropping the minus sign on ${tex(-2 * a * x)}$ breaks orthogonality whenever $x\ne 0$."),
            ((2 * a * x, sp.Integer(-1)), "sign", r"This field is orthogonal to the parabolas, but it points toward decreasing $c$."),
            ((-a * x, sp.Integer(1)), "calculation", r"The factor of $2$ from differentiating $x^2$ was omitted, breaking orthogonality."),
        ]

    opt_strs = [rf"$\mathbf F(x,y) = {vec(c[0])}$" for c in cands]
    phi_x, phi_y = sp.diff(phi, x), sp.diff(phi, y)
    test_pts = [(1, 1), (-1, 2), (2, -1), (-2, -1)]

    def check():
        res = []
        for (fx, fy), _, _ in cands:
            # Orthogonal to tangent <-phi_y, phi_x> identically AND positive dot with grad(phi).
            orth = sp.simplify(fx * (-phi_y) + fy * phi_x) == 0
            inc = all(float((fx * phi_x + fy * phi_y).subs({x: px, y: py})) > 1e-6 for px, py in test_pts)
            res.append(bool(orth and inc))
        return res

    return Q(
        stem=(rf"Consider the family of level curves $\varphi(x,y)=c$ given by the {desc}. "
              rf"Which vector field $\mathbf F(x,y)$ is orthogonal to every level curve (where $\nabla\varphi\ne\mathbf 0$) "
              rf"and points in the direction of increasing $c$?"),
        answer=opt_strs[0],
        distractors=[(opt_strs[i], cands[i][1], cands[i][2]) for i in range(1, 5)],
        solution=[
            rf"Write the curves as $\varphi(x,y)=c$ with $\varphi(x,y)={tex(phi)}$.",
            rf"The gradient $\nabla\varphi(x,y)={vec([phi_x, phi_y])}$ is orthogonal to every level curve and points toward increasing $c$.",
            (rf"So $\mathbf F=\nabla\varphi$ works: {opt_strs[0]}." if kind_curve == 2 else
             rf"Multiplying by a positive scalar does not change the direction, and $\frac12\nabla\varphi$ gives {opt_strs[0]}."),
        ],
        idea=r"The gradient field $\nabla\varphi$ is always orthogonal to the level curves $\varphi(x,y)=c$ and points toward increasing $c$.",
        hints=[
            r"Identify the scalar function $\varphi(x,y)$ whose level curves are $\varphi(x,y)=c$.",
            r"A field orthogonal to the level curves pointing toward larger $c$ must be a positive scalar multiple of $\nabla\varphi$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 4. scalar-line | Level 2 | compute | Computational
# ---------------------------------------------------------------------------
@family("vec_line.wire_mass_helix", ["scalar-line", "arc-length"], 2, "compute", 120,
        "Mass of a helical wire")
def wire_mass_helix(rng):
    x, y, z = sp.symbols("x y z", real=True)
    while True:
        R, b, v = rng.choice([(3, 4, 5), (4, 3, 5), (6, 8, 10), (8, 6, 10), (5, 12, 13), (12, 5, 13)])
        L = rng.choice([sp.pi, 2 * sp.pi])
        k1, k2 = rng.choice([1, 2, 3]), rng.choice([1, 2, 3])
        rho = k1 * (x**2 + y**2) + k2 * z
        ans = sp.expand(v * (k1 * R**2 * L + sp.Rational(1, 2) * k2 * b * L**2))
        d1 = sp.expand(ans / v)
        d2 = sp.expand(ans * R / v)
        d3 = sp.expand(ans * v)
        d4 = sp.expand(v * (k1 * R * L + sp.Rational(1, 2) * k2 * b * L**2))
        if _distinct_scalars([ans, d1, d2, d3, d4]):
            break

    L_mp = mpmath.pi if L == sp.pi else 2 * mpmath.pi
    check_val = sp.Float(_quad(
        lambda t: (k1 * ((R * mpmath.cos(t))**2 + (R * mpmath.sin(t))**2) + k2 * (b * t))
        * mpmath.sqrt((-R * mpmath.sin(t))**2 + (R * mpmath.cos(t))**2 + b**2),
        0.0, L_mp,
    ))

    return Q(
        stem=(rf"A thin wire has the shape of the helix $\mathbf r(t)=\langle {R}\cos t, {R}\sin t, {b}t\rangle$ "
              rf"for $0\le t\le {tex(L)}$, and its linear mass density is $\rho(x,y,z)={tex(rho)}$. "
              rf"Find the total mass $m = \int_C \rho\,ds$ of the wire."),
        answer=ans,
        distractors=[
            (d1, "formula", r"The speed factor $\lVert\mathbf r'(t)\rVert$ in $ds=\lVert\mathbf r'(t)\rVert\,dt$ was omitted."),
            (d2, "formula", r"The vertical derivative $z'(t)$ was left out of the arc-length element $ds$."),
            (d3, "calculation", r"The square root was dropped when computing the speed $\lVert\mathbf r'(t)\rVert$."),
            (d4, "algebra", rf"Along the helix, $x^2+y^2={R}^2={R**2}$, but the radius ${R}$ was used without squaring."),
        ],
        solution=[
            rf"Velocity is $\mathbf r'(t)=\langle -{R}\sin t, {R}\cos t, {b}\rangle$, so $\lVert\mathbf r'(t)\rVert=\sqrt{{{R}^2+{b}^2}}={v}$.",
            rf"On the helix, $x^2+y^2={R**2}$ and $z={b}t$, so $\rho(\mathbf r(t))={k1 * R**2}+{k2 * b}t$.",
            rf"Integrate: $m=\int_0^{{{tex(L)}}} ({k1 * R**2}+{k2 * b}t)\cdot {v}\,dt = {v}\left[{k1 * R**2}t+{tex(sp.Rational(k2 * b, 2) * sp.Symbol('t')**2)}\right]_0^{{{tex(L)}}} = {tex(ans)}$.",
        ],
        idea=r"The mass of a wire is the scalar line integral $m=\int_C \rho\,ds = \int_a^b \rho(\mathbf r(t))\lVert\mathbf r'(t)\rVert\,dt$.",
        hints=[
            r"Compute $\lVert\mathbf r'(t)\rVert$ first; on a circular helix the speed is constant.",
            r"Substitute $x=R\cos t$, $y=R\sin t$, and $z=bt$ into $\rho(x,y,z)$ and use $\cos^2 t + \sin^2 t = 1$.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 5. scalar-line | Level 3 | reverse | Computational
# ---------------------------------------------------------------------------
@family("vec_line.scalar_line_segment_reverse", ["scalar-line", "pre-integration"], 3, "reverse", 120,
        "Find an unknown constant from a scalar line integral")
def scalar_line_segment_reverse(rng):
    x, y = sp.symbols("x y", real=True)
    while True:
        dx, dy, L = rng.choice([(3, 4, 5), (4, 3, 5), (-3, 4, 5), (3, -4, 5), (6, 8, 10), (-6, 8, 10), (5, 12, 13)])
        x1, y1 = rng.randint(-2, 2), rng.randint(-2, 2)
        x2, y2 = x1 + dx, y1 + dy
        if x1 + x2 == 0 or y1 + y2 == 0 or x2 == 0:
            continue
        k = nz(rng, -4, 4)
        d = nz(rng, -3, 3)
        xbar = sp.Rational(x1 + x2, 2)
        ybar = sp.Rational(y1 + y2, 2)
        M = L * (k * xbar + d * ybar)
        if not M.is_integer or M == 0:
            continue
        ans = sp.Integer(k)
        d1 = (M - d * ybar) / xbar
        d2 = (sp.Rational(M, dx) - d * ybar) / xbar
        d3 = (sp.Rational(M, L) - d * y2) / x2
        d4 = (sp.Rational(M, L) + d * ybar) / xbar
        if _distinct_scalars([ans, d1, d2, d3, d4]):
            break

    # Independent check: integrate along reversed parametrization at k=0 and k=1, then solve linearly.
    speed = math.hypot(dx, dy)
    I0 = _quad(lambda u: (d * (y2 - dy * u)) * speed, 0.0, 1.0)
    I1 = _quad(lambda u: (1.0 * (x2 - dx * u) + d * (y2 - dy * u)) * speed, 0.0, 1.0)
    check_val = sp.Float((float(M) - I0) / (I1 - I0))

    d_term = f"+ {d}y" if d > 0 else f"- {-d}y"
    if d == 1:
        d_term = "+ y"
    elif d == -1:
        d_term = "- y"

    t = sp.Symbol("t", real=True)
    k_s = sp.Symbol("k", real=True)
    xt_s, yt_s = x1 + dx * t, y1 + dy * t
    return Q(
        stem=(rf"Let $C$ be the line segment from $A({x1},{y1})$ to $B({x2},{y2})$. "
              rf"Find the real constant $k$ such that $\int_C (kx {d_term})\,ds = {M}$."),
        answer=ans,
        distractors=[
            (d1, "formula", r"The segment length factor $ds=\lVert\mathbf r'(t)\rVert\,dt$ was omitted."),
            (d2, "concept", r"This replaces $ds$ with $dx$ instead of the arc-length element $\lVert\mathbf r'(t)\rVert\,dt$."),
            (d3, "calculation", r"The integrand was treated as constant, equal to its value at the endpoint $B$, instead of integrated from $t=0$ to $t=1$."),
            (d4, "sign", r"The $y$-contribution was added instead of subtracted when solving for $k$."),
        ],
        solution=[
            rf"Parametrize $C$ as $\mathbf r(t)={vec([xt_s, yt_s])}$ for $0\le t\le 1$, so $\lVert\mathbf r'(t)\rVert=\sqrt{{{dx**2}+{dy**2}}}={L}$.",
            rf"Integrate: $\int_0^1 \big(k({tex(xt_s)})+({tex(sp.expand(d * yt_s))})\big)\cdot {L}\,dt = {L}\left({tex(xbar * k_s + d * ybar)}\right)$.",
            rf"Setting this equal to ${M}$ gives ${tex(xbar * k_s)} = {tex(sp.Rational(M, L) - d * ybar)}$, so $k={ans}$.",
        ],
        idea=r"Along a straight segment from $A$ to $B$, $ds=L\,dt$ with $L=\lVert\vec{AB}\rVert$, and a linear function averages to its midpoint value.",
        hints=[
            r"Write $\mathbf r(t)=(1-t)A+tB$ for $0\le t\le 1$ and compute the constant speed $\lVert\mathbf r'(t)\rVert$.",
            r"Evaluate the integral in terms of $k$ first, then solve the resulting linear equation for $k$.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 6. scalar-line | Level 2 | sign-orientation | Conceptual
# ---------------------------------------------------------------------------
@family("vec_line.scalar_orientation_reparam", ["scalar-line"], 2, "sign-orientation", 75,
        "Effect of orientation and speed on a scalar line integral")
def scalar_orientation_reparam(rng):
    I_val, m = rng.choice([(6, 2), (6, 3), (8, 2), (8, 4), (10, 2), (12, 2), (12, 3), (12, 4),
                           (15, 3), (18, 2), (18, 3), (20, 4), (24, 3), (24, 4)])
    cname = rng.choice(["C", r"\Gamma"])
    fname = rng.choice(["f", "g", r"\rho"])

    vals = [I_val, -I_val, m * I_val, -m * I_val, I_val // m]
    opts = [
        rf"${I_val}$, because a scalar line integral is independent of both orientation and the speed of parametrization.",
        rf"$-{I_val}$, because reversing the orientation of the curve negates any line integral.",
        rf"${m * I_val}$, because moving ${m}$ times as fast multiplies $ds=\lVert\mathbf r'(t)\rVert\,dt$ by ${m}$.",
        rf"$-{m * I_val}$, because reversing direction changes the sign and moving ${m}$ times as fast multiplies the value by ${m}$.",
        rf"${I_val // m}$, because moving ${m}$ times as fast shrinks the parameter interval by a factor of ${m}$.",
    ]

    # Independent check: build an actual curve and scale a positive function to have integral I_val,
    # then numerically integrate the reversed m-times-faster parametrization.
    def check():
        base = _quad(lambda t: (1.0 + t + t * t) * mpmath.sqrt(1.0 + 4.0 * t * t), 0.0, 1.0)
        scale = I_val / base
        reparam = _quad(
            lambda u: scale * (1.0 + (1.0 - m * u) + (1.0 - m * u)**2)
            * mpmath.sqrt((-m)**2 + (-2.0 * m * (1.0 - m * u))**2),
            0.0, 1.0 / m,
        )
        return [abs(reparam - v) < 1e-6 for v in vals]

    return Q(
        stem=(rf"Suppose ${fname}$ is a continuous function on a smooth curve ${cname}$ parametrized once by "
              rf"$\mathbf r(t)$ for $a\le t\le b$, and $\int_{{{cname}}} {fname}\,ds = {I_val}$. "
              rf"A second parametrization traverses the same curve once in the opposite direction at ${m}$ times the speed, "
              rf"giving the reversed curve $-{cname}$. What is $\int_{{-{cname}}} {fname}\,ds$?"),
        answer=opts[0],
        distractors=[
            (opts[1], "orientation", r"Reversing orientation negates a vector line integral $\int_C \mathbf F\cdot d\mathbf r$, not a scalar line integral $\int_C f\,ds$."),
            (opts[2], "concept", rf"Multiplying the speed by ${m}$ also divides the length of the parameter interval by ${m}$, so the two factors cancel."),
            (opts[3], "orientation", r"Neither reversing direction nor changing speed alters a scalar line integral over a curve traversed once."),
            (opts[4], "concept", r"Shortening the parameter interval is exactly offset by the larger speed factor in $ds$."),
        ],
        solution=[
            rf"Let $\tilde{{\mathbf r}}(u)=\mathbf r(b-{m}u)$ for $0\le u\le \frac{{b-a}}{{{m}}}$. Then $\lVert\tilde{{\mathbf r}}'(u)\rVert = {m}\lVert\mathbf r'(b-{m}u)\rVert$.",
            rf"Substituting $t=b-{m}u$ gives $dt=-{m}\,du$, and swapping the limits from $b\to a$ to $a\to b$ removes the minus sign, recovering $\int_a^b {fname}(\mathbf r(t))\lVert\mathbf r'(t)\rVert\,dt = {I_val}$.",
            opts[0],
        ],
        idea=r"A scalar line integral $\int_C f\,ds$ depends only on the geometric curve and the function values, not on direction or speed.",
        hints=[
            r"Write the new parametrization as $\tilde{\mathbf r}(u)=\mathbf r(b-mu)$ and find its parameter interval.",
            r"Apply a $u$-substitution $t=b-mu$ to $\int \tilde f\,\lVert\tilde{\mathbf r}'(u)\rVert\,du$ and watch both the sign and the factor $m$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 7. scalar-line | Level 4 | multi-topic | Computational
# ---------------------------------------------------------------------------
@family("vec_line.scalar_circle_symmetry", ["scalar-line", "pre-trig"], 4, "multi-topic", 120,
        "Scalar line integral on a circle using symmetry")
def scalar_circle_symmetry(rng):
    x, y = sp.symbols("x y", real=True)
    R = rng.choice([3, 4, 5])
    a = rng.choice([1, 2, 3, 4])
    b = rng.choice([k for k in [1, 2, 3, 4] if k != a])
    c = nz(rng, -4, 4)
    odd_kind = rng.randrange(4)
    if odd_kind == 0:
        odd_expr = c * x * sp.cos(y)
        odd_fn = lambda xv, yv: c * xv * mpmath.cos(yv)
        sym_axis = r"$x\mapsto -x$"
    elif odd_kind == 1:
        odd_expr = c * y * sp.cos(x)
        odd_fn = lambda xv, yv: c * yv * mpmath.cos(xv)
        sym_axis = r"$y\mapsto -y$"
    elif odd_kind == 2:
        odd_expr = c * x / (1 + y**2)
        odd_fn = lambda xv, yv: c * xv / (1 + yv**2)
        sym_axis = r"$x\mapsto -x$"
    else:
        odd_expr = c * y / (1 + x**2)
        odd_fn = lambda xv, yv: c * yv / (1 + xv**2)
        sym_axis = r"$y\mapsto -y$"

    integrand = a * x**2 + b * y**2 + odd_expr
    ans = (a + b) * sp.pi * R**3
    d1 = 2 * ans
    d2 = sp.Rational(1, 2) * ans
    d3 = (a + b) * sp.pi * R**2
    d4 = (a + b) * sp.pi * R**4

    check_val = sp.Float(_quad(
        lambda t: (a * (R * mpmath.cos(t))**2 + b * (R * mpmath.sin(t))**2
                   + odd_fn(R * mpmath.cos(t), R * mpmath.sin(t))) * R,
        0.0, 2.0 * mpmath.pi,
    ))

    return Q(
        stem=(rf"Evaluate the scalar line integral $\int_C \left({tex(integrand)}\right)\,ds$, "
              rf"where $C$ is the circle $x^2+y^2={R**2}$."),
        answer=ans,
        distractors=[
            (d1, "calculation", r"The average of $\cos^2 t$ and $\sin^2 t$ over $[0,2\pi]$ is $1/2$, not $1$."),
            (d2, "formula", r"This uses $\pi R$ instead of the full circumference $2\pi R$ of the circle."),
            (d3, "formula", r"The arc-length factor $ds=R\,dt$ was omitted from the integral."),
            (d4, "concept", r"An extra factor of $R$ was included, as if the $r$ in the polar area element $r\,dr\,d\theta$ also belonged in $ds$."),
        ],
        solution=[
            rf"Under the reflection {sym_axis}, the circle $C$ and $ds$ are unchanged while ${tex(odd_expr)}$ changes sign, so $\int_C \left({tex(odd_expr)}\right)\,ds = 0$.",
            rf"By rotational symmetry, $\int_C x^2\,ds = \int_C y^2\,ds = \frac12 \int_C (x^2+y^2)\,ds = \frac12\cdot {R**2}\cdot 2\pi({R}) = {tex(sp.pi * R**3)}$.",
            rf"Therefore $\int_C \left({tex(integrand)}\right)\,ds = ({a}+{b})\cdot {tex(sp.pi * R**3)} = {tex(ans)}$.",
        ],
        idea=r"On a circle centered at the origin, odd terms integrate to $0$ and $\int_C x^2\,ds = \int_C y^2\,ds = \frac12 R^2(2\pi R)=\pi R^3$.",
        hints=[
            rf"Split the integral into three terms; do not look for an antiderivative of the term ${tex(odd_expr)}$.",
            rf"Use reflection across an axis for the term ${tex(odd_expr)}$, and use $x^2+y^2={R**2}$ with symmetry for the squared terms.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 8. work-integrals | Level 2 | compute | Computational
# ---------------------------------------------------------------------------
@family("vec_line.work_segment_3d", ["work-integrals", "lines-space"], 2, "compute", 120,
        "Work done by a 3D force field along a line segment")
def work_segment_3d(rng):
    x, y, z = sp.symbols("x y z", real=True)
    while True:
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        if a == b:
            continue
        x0, y0, z0 = rng.randint(-1, 1), rng.randint(-1, 1), rng.randint(-1, 1)
        v1, v2, v3 = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
        x1, y1, z1 = x0 + v1, y0 + v2, z0 + v3

        # Exact polynomial integrals over [0, 1]: int 1 = 1, int t = 1/2, int t^2 = 1/3.
        int_x = sp.Rational(x0 + x1, 2)
        int_y = sp.Rational(y0 + y1, 2)
        int_xy = x0 * y0 + sp.Rational(x0 * v2 + y0 * v1, 2) + sp.Rational(v1 * v2, 3)

        W = a * int_y * v1 + b * int_x * v2 + c * int_xy * v3
        if W == 0:
            continue
        d1 = -W
        d2 = a * y1 * v1 + b * x1 * v2 + c * x1 * y1 * v3
        d3 = a * y0 * v1 + b * x0 * v2 + c * x0 * y0 * v3
        d4 = a * int_y + b * int_x + c * int_xy
        if _distinct_scalars([W, d1, d2, d3, d4]):
            break

    # Independent check: nonlinear reparametrization t = u^2 on [0, 1].
    def integrand_u(u):
        t = u * u
        xt = x0 + v1 * t
        yt = y0 + v2 * t
        return (a * yt * v1 + b * xt * v2 + c * xt * yt * v3) * (2.0 * u)

    check_val = sp.Float(_quad(integrand_u, 0.0, 1.0))
    F_vec = [a * y, b * x, c * x * y]
    t = sp.Symbol("t", real=True)
    xt_s, yt_s, zt_s = x0 + v1 * t, y0 + v2 * t, z0 + v3 * t
    dot_expr = sp.expand(a * yt_s * v1 + b * xt_s * v2 + c * xt_s * yt_s * v3)

    return Q(
        stem=(rf"Find the work $W = \int_C \mathbf F\cdot d\mathbf r$ done by the force field "
              rf"$\mathbf F(x,y,z) = {vec(F_vec)}$ on a particle moving along the straight line segment $C$ "
              rf"from $A({x0},{y0},{z0})$ to $B({x1},{y1},{z1})$."),
        answer=W,
        distractors=[
            (d1, "orientation", r"The segment was oriented from $B$ to $A$, which reverses the sign of the work."),
            (d2, "concept", r"This treats the force as constant and equal to $\mathbf F(B)$ along the whole segment."),
            (d3, "concept", r"This treats the force as constant and equal to $\mathbf F(A)$ along the whole segment."),
            (d4, "formula", r"The components of $\mathbf F(\mathbf r(t))$ were summed instead of dotted with $\mathbf r'(t)$."),
        ],
        solution=[
            rf"Parametrize $C$ by $\mathbf r(t)={vec([xt_s, yt_s, zt_s])}$ for $0\le t\le 1$, so $\mathbf r'(t)={vec([v1, v2, v3])}$.",
            rf"Substitute into $\mathbf F$: $\mathbf F(\mathbf r(t)) = {vec([sp.expand(e) for e in (a * yt_s, b * xt_s, c * xt_s * yt_s)])}$. "
            rf"Then dot with $\mathbf r'(t)$: $\mathbf F(\mathbf r(t))\cdot\mathbf r'(t) = {tex(dot_expr)}$.",
            rf"Integrate from $t=0$ to $t=1$: $W = \int_0^1 ({tex(dot_expr)})\,dt = {tex(W)}$.",
        ],
        idea=r"Work along an oriented curve is $W=\int_C \mathbf F\cdot d\mathbf r = \int_a^b \mathbf F(\mathbf r(t))\cdot\mathbf r'(t)\,dt$.",
        hints=[
            r"Parametrize the segment as $\mathbf r(t)=A+t(B-A)$ for $0\le t\le 1$, with constant tangent vector $\mathbf r'(t)=B-A$.",
            r"Substitute $x(t), y(t), z(t)$ into $\mathbf F$ before taking the dot product with $\mathbf r'(t)$.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 9. work-integrals | Level 3 | compute | Computational
# ---------------------------------------------------------------------------
@family("vec_line.work_circle_trig", ["work-integrals", "pre-trig"], 3, "compute", 150,
        "Work along a circular arc in the plane")
def work_circle_trig(rng):
    x, y = sp.symbols("x y", real=True)
    while True:
        a, b = nz(rng, -4, 4), nz(rng, -4, 4)
        if a == b or a + b == 0:
            continue
        R = rng.choice([2, 3, 4])
        full = rng.choice([True, False])
        ccw = rng.choice([True, False])
        s = 1 if ccw else -1
        m = sp.Integer(1) if full else sp.Rational(1, 2)
        W = s * m * sp.pi * R**2 * (b - a)
        d1 = -W
        d2 = s * m * sp.pi * R**2 * (b + a)
        d3 = s * m * sp.pi * R * (b - a)
        d4 = 2 * W
        if _distinct_scalars([W, d1, d2, d3, d4]):
            break

    if full:
        th0, th1 = (0.0, 2.0 * mpmath.pi) if ccw else (2.0 * mpmath.pi, 0.0)
        orient_txt = "counterclockwise" if ccw else "clockwise"
        curve_txt = rf"the circle $x^2+y^2={R**2}$ traversed once in the {orient_txt} direction"
        param_step = (rf"Parametrize $C$ as $\mathbf r(t)=\langle {R}\cos t, {R}\sin t\rangle$ for $0\le t\le 2\pi$ "
                      + (r"(counterclockwise)." if ccw else r"(counterclockwise), then negate for clockwise orientation."))
        lim_tex = r"2\pi"
    else:
        th0, th1 = (0.0, mpmath.pi) if ccw else (mpmath.pi, 0.0)
        start_pt, end_pt = (rf"({R},0)", rf"(-{R},0)") if ccw else (rf"(-{R},0)", rf"({R},0)")
        curve_txt = rf"the upper semicircle $y=\sqrt{{{R**2}-x^2}}$ from ${start_pt}$ to ${end_pt}$"
        param_step = (rf"Parametrize the upper semicircle counterclockwise by $\mathbf r(t)=\langle {R}\cos t, {R}\sin t\rangle$ for $0\le t\le\pi$"
                      + (r"." if ccw else r", then negate because $C$ runs clockwise."))
        lim_tex = r"\pi"

    dth = th1 - th0
    check_val = sp.Float(_quad(
        lambda u: (a * (R * mpmath.sin(th0 + dth * u)) * (-R * mpmath.sin(th0 + dth * u) * dth)
                   + b * (R * mpmath.cos(th0 + dth * u)) * (R * mpmath.cos(th0 + dth * u) * dth)),
        0.0, 1.0,
    ))

    t = sp.Symbol("t", real=True)
    trig_part = (-a) * sp.sin(t)**2 + b * sp.cos(t)**2
    F_vec = [a * y, b * x]
    ccw_val = m * sp.pi * R**2 * (b - a)
    final_step = (rf"Over $[0,{lim_tex}]$, $\sin^2 t$ and $\cos^2 t$ each integrate to ${tex(m * sp.pi)}$. "
                  rf"This gives ${R**2}\cdot {tex(m * sp.pi)}\,({b}-{_par(a)}) = {tex(ccw_val)}$ counterclockwise"
                  + (rf", so $W={tex(W)}$." if ccw else rf", and negating for clockwise orientation gives $W={tex(W)}$."))

    return Q(
        stem=(rf"Evaluate the work integral $\int_C \mathbf F\cdot d\mathbf r$ for "
              rf"$\mathbf F(x,y)={vec(F_vec)}$, where $C$ is {curve_txt}."),
        answer=W,
        distractors=[
            (d1, "orientation", r"The opposite orientation of the arc was used, reversing the sign of the integral."),
            (d2, "sign", r"The minus sign in $x'(t)=-R\sin t$ was dropped when computing $\mathbf F(\mathbf r(t))\cdot\mathbf r'(t)$."),
            (d3, "algebra", r"One factor of the radius $R$ was omitted from $\mathbf F(\mathbf r(t))$ or $\mathbf r'(t)$."),
            (d4, "calculation", r"The factor of $1/2$ in the identities $\sin^2 t=\frac{1-\cos 2t}{2}$ and $\cos^2 t=\frac{1+\cos 2t}{2}$ was omitted."),
        ],
        solution=[
            param_step,
            rf"With $\mathbf r'(t)=\langle -{R}\sin t, {R}\cos t\rangle$, we have $\mathbf F(\mathbf r(t))\cdot\mathbf r'(t) = {R**2}\left({tex(trig_part)}\right)$.",
            final_step,
        ],
        idea=r"On a circle of radius $R$, both $\mathbf F(\mathbf r(t))$ and $\mathbf r'(t)$ contribute factors of $R$, and orientation sets the sign.",
        hints=[
            r"Use $\mathbf r(t)=\langle R\cos t, R\sin t\rangle$ for the counterclockwise arc and negate the result if the path runs clockwise.",
            r"Recall that over $[0,\pi]$ or $[0,2\pi]$, $\sin^2 t$ and $\cos^2 t$ each have average value $1/2$.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 10. work-integrals | Level 3 | find-error | Conceptual
# ---------------------------------------------------------------------------
@family("vec_line.work_find_error", ["work-integrals", "scalar-line"], 3, "find-error", 90,
        "Diagnose an error in a vector line integral calculation")
def work_find_error(rng):
    t = sp.Symbol("t", real=True, positive=True)
    x, y = sp.symbols("x y", real=True)
    a = rng.choice([2, 3, 4])
    c = rng.choice([2, 3, 4, 5])
    d = rng.choice([k for k in [2, 3, 4, 5] if k != c])
    err_type = rng.randrange(4)

    r_s = sp.Matrix([t, a * t**2])
    rp_s = sp.Matrix([1, 2 * a * t])
    F_true = sp.Matrix([c * r_s[1], d * r_s[0]])

    if err_type == 2:
        P_start, P_end = sp.Matrix([1, a]), sp.Matrix([0, 0])
        pts_txt = rf"from $(1,{a})$ to $(0,0)$"
    else:
        P_start, P_end = sp.Matrix([0, 0]), sp.Matrix([1, a])
        pts_txt = rf"from $(0,0)$ to $(1,{a})$"

    F_s = sp.Matrix([c * t, d * t]) if err_type == 1 else F_true

    if err_type == 0:
        integrand_s = (F_s[0] + F_s[1]) * sp.sqrt(rp_s.dot(rp_s))
        step4_txt = rf"Set up $\int_C \mathbf F\cdot d\mathbf r = \int_0^1 \left({tex(F_s[0] + F_s[1])}\right)\sqrt{{1+{4 * a**2}t^2}}\,dt$."
    elif err_type == 1:
        integrand_s = F_s.dot(rp_s)
        val_s = sp.integrate(integrand_s, (t, 0, 1))
        step4_txt = rf"Evaluate $\int_0^1 {vec(F_s)}\cdot {vec(rp_s)}\,dt = \int_0^1 ({tex(sp.expand(integrand_s))})\,dt = {tex(val_s)}$."
    elif err_type == 2:
        integrand_s = F_s.dot(rp_s)
        val_s = sp.integrate(integrand_s, (t, 0, 1))
        step4_txt = rf"Evaluate $\int_0^1 {vec(F_s)}\cdot {vec(rp_s)}\,dt = \int_0^1 ({tex(sp.expand(integrand_s))})\,dt = {tex(val_s)}$."
    else:
        integrand_s = F_s.dot(r_s)
        val_s = sp.integrate(integrand_s, (t, 0, 1))
        step4_txt = rf"Evaluate $\int_0^1 {vec(F_s)}\cdot {vec(r_s)}\,dt = \int_0^1 ({tex(sp.expand(integrand_s))})\,dt = {tex(val_s)}$."

    work_s = sp.expand(F_true.dot(rp_s))
    # Each reason says why the statement is false for the work shown; the reason of the correct option is never displayed.
    all_opts = [
        (r"Step 4 replaces $\mathbf F(\mathbf r(t))\cdot\mathbf r'(t)$ with a scalar arc-length integrand involving $\lVert\mathbf r'(t)\rVert$.",
         "concept", r"Step 4 takes a dot product of two vectors and contains no factor $\lVert\mathbf r'(t)\rVert$."),
        (r"Step 3 substitutes $y(t)$ incorrectly when evaluating $\mathbf F(\mathbf r(t))$.",
         "algebra", rf"Step 3 is correct: putting $x=t$ and $y={tex(r_s[1])}$ into $\mathbf F$ gives ${vec(F_true)}$."),
        (r"Step 1 traces the curve in the opposite direction to the given orientation, so the final sign is reversed.",
         "orientation", rf"Step 1 is correct: $\mathbf r(t)$ starts at $(0,0)$ when $t=0$ and ends at $(1,{a})$ when $t=1$, as required."),
        (r"Step 4 takes the dot product $\mathbf F(\mathbf r(t))\cdot\mathbf r(t)$ instead of $\mathbf F(\mathbf r(t))\cdot\mathbf r'(t)$.",
         "formula",
         r"Step 4 never uses the position vector $\mathbf r(t)$; its extra factor is the length $\lVert\mathbf r'(t)\rVert$." if err_type == 0 else
         rf"Step 4 dots with ${vec(rp_s)}$, which is $\mathbf r'(t)$, not $\mathbf r(t)$."),
        (r"Step 2 differentiates $\mathbf r(t)$ incorrectly.",
         "calculation", rf"Step 2 is correct: differentiating ${vec(r_s)}$ componentwise gives ${vec(rp_s)}$."),
    ]
    diagnosis = [
        rf"Steps 1 to 3 are correct. Step 4 should integrate $\mathbf F(\mathbf r(t))\cdot\mathbf r'(t)={tex(work_s)}$, but it adds the components of $\mathbf F(\mathbf r(t))$ and multiplies by $\lVert\mathbf r'(t)\rVert$.",
        rf"Steps 1 and 2 are correct. On $C$ we have $y={tex(r_s[1])}$, so $\mathbf F(\mathbf r(t))={vec(F_true)}$, but Step 3 has ${vec(F_s)}$.",
        rf"The parametrization has $\mathbf r(0)=\langle 0,0\rangle$ and $\mathbf r(1)=\langle 1,{a}\rangle$, but $C$ runs from $(1,{a})$ to $(0,0)$. Steps 2 to 4 are correct for the reversed curve.",
        rf"Steps 1 to 3 are correct. Step 4 should dot $\mathbf F(\mathbf r(t))$ with $\mathbf r'(t)={vec(rp_s)}$, but it uses $\mathbf r(t)={vec(r_s)}$.",
    ][err_type]

    ans_idx = err_type
    order = [ans_idx] + [i for i in range(5) if i != ans_idx]

    def check():
        preds = [
            _same_1d(integrand_s, (F_s[0] + F_s[1]) * sp.sqrt(rp_s.dot(rp_s)), t),
            F_s != F_true,
            (r_s.subs(t, 0) == P_end) and (r_s.subs(t, 1) == P_start),
            _same_1d(integrand_s, F_s.dot(r_s), t) and not _same_1d(integrand_s, F_s.dot(rp_s), t),
            rp_s != sp.diff(r_s, t),
        ]
        return [preds[i] for i in order]

    true_work = sp.integrate(F_true.dot(rp_s), (t, 0, 1)) * (-1 if err_type == 2 else 1)

    return Q(
        stem=(rf"A student evaluates $\int_C \mathbf F\cdot d\mathbf r$ for $\mathbf F(x,y)={vec([c * y, d * x])}$ "
              rf"along the parabola $y={a}x^2$ {pts_txt} using these four steps:"
              "\n"
              rf"- Step 1: Parametrize $C$ as $\mathbf r(t)={vec(r_s)}$ for $0\le t\le 1$."
              "\n"
              rf"- Step 2: Differentiate to get $\mathbf r'(t)={vec(rp_s)}$."
              "\n"
              rf"- Step 3: Substitute into the field to get $\mathbf F(\mathbf r(t))={vec(F_s)}$."
              "\n"
              rf"- Step 4: {step4_txt}"
              "\n"
              "Which statement accurately identifies the error in this work?"),
        answer=all_opts[ans_idx][0],
        distractors=[(all_opts[i][0], all_opts[i][1], all_opts[i][2]) for i in order[1:]],
        solution=[
            diagnosis,
            rf"The correct value is $\int_C \mathbf F\cdot d\mathbf r = {'-' if err_type == 2 else ''}\int_0^1 ({tex(work_s)})\,dt = {tex(true_work)}$.",
            all_opts[ans_idx][0],
        ],
        idea=r"A vector line integral requires matching the curve's orientation, substituting $\mathbf r(t)$ into $\mathbf F$, and dotting with $\mathbf r'(t)$.",
        hints=[
            r"Verify the start and end points of $\mathbf r(t)$ at $t=0$ and $t=1$ against the requested orientation.",
            rf"Check both the substitution $y={tex(r_s[1])}$ in $\mathbf F(\mathbf r(t))$ and the exact formula for $d\mathbf r=\mathbf r'(t)\,dt$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 11. work-integrals | Level 1 | sign-orientation | Conceptual
# ---------------------------------------------------------------------------
@family("vec_line.work_sign_and_reversal", ["work-integrals", "dot-product"], 1, "sign-orientation", 60,
        "Sign of work from the angle between force and tangent")
def work_sign_and_reversal(rng):
    scenario = rng.randrange(5)
    k = rng.choice([2, 3, 4, 5])
    R = rng.choice([2, 3, 4, 5])
    a_pt = rng.choice([1, 2])
    b_pt = a_pt + rng.choice([2, 3, 4])

    if scenario == 0:
        stem = (rf"A particle moves once counterclockwise around the circle $C: x^2+y^2={R**2}$ "
                rf"under the radial force field $\mathbf F(x,y)={k}\langle x,y\rangle$. "
                rf"What is true about the work $W=\int_C \mathbf F\cdot d\mathbf r$ and the effect of reversing $C$?")
        r_fn = lambda t: (R * mpmath.cos(t), R * mpmath.sin(t))
        rp_fn = lambda t: (-R * mpmath.sin(t), R * mpmath.cos(t))
        F_fn = lambda x, y: (k * x, k * y)
        t0, t1 = 0.0, 2.0 * mpmath.pi
        ans_idx = 2
        sol_reason = r"At every point on the circle, the radial vector $\langle x,y\rangle$ is orthogonal to the tangent $\mathbf T$, so $\mathbf F\cdot\mathbf T=0$."
    elif scenario == 1:
        stem = (rf"A particle moves once counterclockwise around the circle $C: x^2+y^2={R**2}$ "
                rf"under the rotational force field $\mathbf F(x,y)={k}\langle -y,x\rangle$. "
                rf"What is true about the work $W=\int_C \mathbf F\cdot d\mathbf r$ and the effect of reversing $C$?")
        r_fn = lambda t: (R * mpmath.cos(t), R * mpmath.sin(t))
        rp_fn = lambda t: (-R * mpmath.sin(t), R * mpmath.cos(t))
        F_fn = lambda x, y: (-k * y, k * x)
        t0, t1 = 0.0, 2.0 * mpmath.pi
        ans_idx = 0
        sol_reason = r"At every point on the circle, $\mathbf F$ points in the exact same counterclockwise direction as $\mathbf T$, so $\mathbf F\cdot\mathbf T>0$."
    elif scenario == 2:
        stem = (rf"A particle moves once clockwise around the circle $C: x^2+y^2={R**2}$ "
                rf"under the counterclockwise rotational force field $\mathbf F(x,y)={k}\langle -y,x\rangle$. "
                rf"What is true about the work $W=\int_C \mathbf F\cdot d\mathbf r$ and the effect of reversing $C$?")
        r_fn = lambda t: (R * mpmath.cos(-t), R * mpmath.sin(-t))
        rp_fn = lambda t: (R * mpmath.sin(-t), -R * mpmath.cos(-t))
        F_fn = lambda x, y: (-k * y, k * x)
        t0, t1 = 0.0, 2.0 * mpmath.pi
        ans_idx = 1
        sol_reason = r"The force points counterclockwise while the particle moves clockwise, so $\mathbf F\cdot\mathbf T<0$ everywhere on $C$."
    elif scenario == 3:
        stem = (rf"A particle moves along the straight segment $C$ from $({a_pt},0)$ to $({b_pt},0)$ "
                rf"under the inward radial force field $\mathbf F(x,y)=-{k}\langle x,y\rangle$. "
                rf"What is true about the work $W=\int_C \mathbf F\cdot d\mathbf r$ and the effect of reversing $C$?")
        dx = b_pt - a_pt
        r_fn = lambda t: (a_pt + dx * t, 0.0)
        rp_fn = lambda t: (dx, 0.0)
        F_fn = lambda x, y: (-k * x, -k * y)
        t0, t1 = 0.0, 1.0
        ans_idx = 1
        sol_reason = rf"On the positive $x$-axis the motion is rightward ($\mathbf T=\langle 1,0\rangle$) while $\mathbf F=\langle -{k}x,0\rangle$ points left, so $\mathbf F\cdot\mathbf T<0$."
    else:
        stem = (rf"A particle moves along the straight segment $C$ from $({b_pt},0)$ to $({a_pt},0)$ "
                rf"under the inward radial force field $\mathbf F(x,y)=-{k}\langle x,y\rangle$. "
                rf"What is true about the work $W=\int_C \mathbf F\cdot d\mathbf r$ and the effect of reversing $C$?")
        dx = a_pt - b_pt
        r_fn = lambda t: (b_pt + dx * t, 0.0)
        rp_fn = lambda t: (dx, 0.0)
        F_fn = lambda x, y: (-k * x, -k * y)
        t0, t1 = 0.0, 1.0
        ans_idx = 0
        sol_reason = r"Both the motion and the inward field point left along the positive $x$-axis, so $\mathbf F\cdot\mathbf T>0$ everywhere."

    all_opts = [
        (r"$W>0$, because $\mathbf F\cdot\mathbf T>0$ at every point of $C$, and reversing $C$ makes the work negative.",
         "sign", r"Work is positive only when the force has a positive component along the direction of motion."),
        (r"$W<0$, because $\mathbf F\cdot\mathbf T<0$ at every point of $C$, and reversing $C$ makes the work positive.",
         "sign", r"Work is negative only when the force opposes the direction of motion."),
        (r"$W=0$, because $\mathbf F$ is orthogonal to the unit tangent $\mathbf T$ at every point of $C$, and reversing $C$ still gives $0$.",
         "concept", r"Zero work everywhere requires $\mathbf F$ to be perpendicular to the tangent vector along $C$."),
        (r"$W>0$, because work integrates $\lVert\mathbf F\rVert\,ds$ and stays positive when $C$ is reversed.",
         "orientation", r"Work integrates $\mathbf F\cdot\mathbf T\,ds$, not $\lVert\mathbf F\rVert\,ds$, and reversing $C$ negates it."),
        (r"$W<0$, and reversing $C$ leaves the work unchanged, because a line integral does not depend on orientation.",
         "orientation", r"Reversing the orientation of a curve always multiplies $\int_C \mathbf F\cdot d\mathbf r$ by $-1$."),
    ]
    order = [ans_idx] + [i for i in range(5) if i != ans_idx]

    def check():
        def dot_fwd(t):
            x, y = r_fn(t)
            vx, vy = rp_fn(t)
            fx, fy = F_fn(x, y)
            return fx * vx + fy * vy

        def dot_rev(t):
            u = t0 + t1 - t
            x, y = r_fn(u)
            vx, vy = rp_fn(u)
            fx, fy = F_fn(x, y)
            return -(fx * vx + fy * vy)

        w_fwd = _quad(dot_fwd, t0, t1)
        w_rev = _quad(dot_rev, t0, t1)
        samples = [t0 + (t1 - t0) * j / 8.0 for j in range(1, 8)]
        tang_dots = []
        for ts in samples:
            x, y = r_fn(ts)
            vx, vy = rp_fn(ts)
            spd = float(mpmath.sqrt(vx * vx + vy * vy))
            fx, fy = F_fn(x, y)
            tang_dots.append(float((fx * vx + fy * vy) / spd))

        preds = [
            w_fwd > 1e-6 and all(d > 1e-6 for d in tang_dots) and w_rev < -1e-6,
            w_fwd < -1e-6 and all(d < -1e-6 for d in tang_dots) and w_rev > 1e-6,
            abs(w_fwd) < 1e-6 and all(abs(d) < 1e-6 for d in tang_dots) and abs(w_rev) < 1e-6,
            w_fwd > 1e-6 and w_rev > 1e-6,
            w_fwd < -1e-6 and w_rev < -1e-6,
        ]
        return [preds[i] for i in order]

    return Q(
        stem=stem,
        answer=all_opts[ans_idx][0],
        distractors=[(all_opts[i][0], all_opts[i][1], all_opts[i][2]) for i in order[1:]],
        solution=[
            sol_reason,
            r"Since reversing $C$ negates $\mathbf T$, we have $\int_{-C}\mathbf F\cdot d\mathbf r = -\int_C \mathbf F\cdot d\mathbf r$.",
            all_opts[ans_idx][0],
        ],
        idea=r"Work is the integral of the tangential component $\mathbf F\cdot\mathbf T$, and reversing the path always negates it.",
        hints=[
            r"Compare the direction of $\mathbf F$ with the unit tangent vector $\mathbf T$ along the path.",
            r"Recall how $\int_{-C}\mathbf F\cdot d\mathbf r$ relates to $\int_C \mathbf F\cdot d\mathbf r$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 12. circulation-flux | Level 3 | compute | Computational
# ---------------------------------------------------------------------------
@family("vec_line.circ_vs_flux_circle", ["circulation-flux", "work-integrals"], 3, "compute", 150,
        "Circulation and outward flux of a field across a circle")
def circ_vs_flux_circle(rng):
    x, y = sp.symbols("x y", real=True)
    while True:
        a, b, c, d = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -4, 4)
        R = rng.choice([2, 3, 4])
        if c == b or a + d == 0 or abs(c - b) == abs(a + d):
            continue
        circ = sp.pi * R**2 * (c - b)
        flux = sp.pi * R**2 * (a + d)
        ans = sp.Tuple(circ, flux)
        d1 = sp.Tuple(flux, circ)
        d2 = sp.Tuple(circ, -flux)
        d3 = sp.Tuple(sp.pi * R**2 * (c + b), sp.pi * R**2 * (a - d))
        d4 = sp.Tuple(sp.pi * R * (c - b), sp.pi * R * (a + d))
        if _distinct_tuples([ans, d1, d2, d3, d4]):
            break

    def circ_int(t):
        xt, yt = R * mpmath.cos(t), R * mpmath.sin(t)
        return (a * xt + b * yt) * (-R * mpmath.sin(t)) + (c * xt + d * yt) * (R * mpmath.cos(t))

    def flux_int(t):
        xt, yt = R * mpmath.cos(t), R * mpmath.sin(t)
        return (a * xt + b * yt) * (R * mpmath.cos(t)) + (c * xt + d * yt) * (R * mpmath.sin(t))

    check_val = sp.Tuple(
        sp.Float(_quad(circ_int, 0.0, 2.0 * mpmath.pi)),
        sp.Float(_quad(flux_int, 0.0, 2.0 * mpmath.pi)),
    )
    t = sp.Symbol("t", real=True)
    circ_trig = (-b) * sp.sin(t)**2 + c * sp.cos(t)**2 + (d - a) * sp.sin(t) * sp.cos(t)
    flux_trig = a * sp.cos(t)**2 + d * sp.sin(t)**2 + (b + c) * sp.sin(t) * sp.cos(t)
    F_vec = [a * x + b * y, c * x + d * y]

    return Q(
        stem=(rf"Let $\mathbf F(x,y)={vec(F_vec)}$ and let $C$ be the circle $x^2+y^2={R**2}$ oriented "
              rf"counterclockwise with outward unit normal $\mathbf n$. "
              rf"Find the ordered pair $(\text{{circulation}},\,\text{{outward flux}})$ given by "
              rf"$\left(\oint_C \mathbf F\cdot\mathbf T\,ds,\;\oint_C \mathbf F\cdot\mathbf n\,ds\right)$."),
        answer=ans,
        distractors=[
            (d1, "concept", r"Circulation and flux were swapped: circulation uses $\mathbf F\cdot\mathbf T\,ds$ while flux uses $\mathbf F\cdot\mathbf n\,ds$."),
            (d2, "orientation", r"The inward normal was used instead of the outward normal, negating the flux."),
            (d3, "sign", r"The minus sign in $dx=-R\sin t\,dt$ was dropped in the circulation, and $f\,dy+g\,dx$ was used instead of $f\,dy-g\,dx$ for the flux."),
            (d4, "algebra", r"One factor of the radius $R$ was dropped when substituting $\mathbf r(t)$ and its derivative."),
        ],
        solution=[
            rf"Parametrize $C$ by $\mathbf r(t)=\langle {R}\cos t, {R}\sin t\rangle$ for $0\le t\le 2\pi$, so $\mathbf T\,ds=\langle -{R}\sin t,{R}\cos t\rangle\,dt$ and $\mathbf n\,ds=\langle {R}\cos t,{R}\sin t\rangle\,dt$.",
            r"Over $[0,2\pi]$, $\sin^2 t$ and $\cos^2 t$ each integrate to $\pi$, and $\sin t\cos t$ integrates to $0$.",
            rf"Circulation: $\int_0^{{2\pi}} {R**2}\left({tex(circ_trig)}\right)\,dt = {R**2}\pi({c}-{_par(b)}) = {tex(circ)}$.",
            rf"Outward flux: $\int_0^{{2\pi}} {R**2}\left({tex(flux_trig)}\right)\,dt = {R**2}\pi({a}+{_par(d)}) = {tex(flux)}$.",
            rf"Thus the ordered pair is ${tex(ans)}$.",
        ],
        idea=r"Around a counterclockwise circle, $\mathbf T\,ds=\langle -R\sin t,R\cos t\rangle\,dt$ measures circulation while $\mathbf n\,ds=\langle R\cos t,R\sin t\rangle\,dt$ measures outward flux.",
        hints=[
            r"Write $\mathbf r(t)=\langle R\cos t, R\sin t\rangle$ and note that $\mathbf n=\langle\cos t,\sin t\rangle$ points radially outward.",
            r"Over $[0,2\pi]$, $\int_0^{2\pi}\sin t\cos t\,dt=0$ and $\int_0^{2\pi}\sin^2 t\,dt=\int_0^{2\pi}\cos^2 t\,dt=\pi$.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 13. circulation-flux | Level 2 | compute | Computational
# ---------------------------------------------------------------------------
@family("vec_line.flux_across_segment", ["circulation-flux"], 2, "compute", 120,
        "Flux of a planar vector field across a line segment")
def flux_across_segment(rng):
    x, y = sp.symbols("x y", real=True)
    while True:
        a, b = nz(rng, -3, 3), nz(rng, -3, 3)
        x1 = rng.choice([1, 2, 3])
        y0 = rng.randint(-2, 2)
        y1 = rng.choice([k for k in range(-2, 3) if k != y0])
        dy = y1 - y0
        int_y = y0 + sp.Rational(1, 2) * dy
        int_x2 = sp.Rational(1, 3) * x1**2

        flux = a * int_y * dy - b * int_x2 * x1
        if flux == 0:
            continue
        d1 = -flux
        d2 = a * int_y * x1 + b * int_x2 * dy
        d3 = a * int_y * dy + b * int_x2 * x1
        d4 = b * int_x2 * dy - a * int_y * x1
        if _distinct_scalars([flux, d1, d2, d3, d4]):
            break

    # Independent check: geometric definition int (F . n) ds using explicit unit normal n.
    L = math.hypot(x1, dy)
    nx, ny = dy / L, -x1 / L
    check_val = sp.Float(_quad(
        lambda t: (a * (y0 + dy * t) * nx + b * (x1 * t)**2 * ny) * L,
        0.0, 1.0,
    ))

    F_vec = [a * y, b * x**2]
    t = sp.Symbol("t", real=True)
    integrand_t = sp.expand(a * (y0 + dy * t) * dy - b * (x1 * t)**2 * x1)

    return Q(
        stem=(rf"Compute the flux $\int_C \mathbf F\cdot\mathbf n\,ds$ of $\mathbf F(x,y)={vec(F_vec)}$ "
              rf"across the line segment $C$ from $A(0,{y0})$ to $B({x1},{y1})$, where $\mathbf n$ is the unit normal "
              rf"pointing to the right of the direction from $A$ to $B$ (so $\mathbf n$ has negative $y$-component)."),
        answer=flux,
        distractors=[
            (d1, "orientation", r"The unit normal pointing to the left of the segment was used, flipping the sign of the flux."),
            (d2, "concept", r"This computes the tangential work integral $\int_C (f\,dx+g\,dy)$ instead of the flux integral $\int_C (f\,dy-g\,dx)$."),
            (d3, "formula", r"The minus sign in the flux form $\int_C (f\,dy-g\,dx)$ was replaced by a plus sign."),
            (d4, "formula", r"The components $f$ and $g$ were swapped in the flux formula, computing $\int_C (g\,dy-f\,dx)$."),
        ],
        solution=[
            rf"Parametrize $C$ as $\mathbf r(t)={vec([x1 * t, y0 + dy * t])}$ for $0\le t\le 1$, so $x'(t)={x1}$ and $y'(t)={dy}$.",
            rf"The right-hand normal satisfies $\mathbf n\,ds=\langle y'(t),-x'(t)\rangle\,dt = \langle {dy},-{x1}\rangle\,dt$, giving $\mathbf F\cdot\mathbf n\,ds = ({tex(integrand_t)})\,dt$.",
            rf"Integrate from $t=0$ to $t=1$: $\int_0^1 ({tex(integrand_t)})\,dt = {tex(flux)}$.",
        ],
        idea=r"For a plane curve with right-hand unit normal $\mathbf n$, the flux is $\int_C \mathbf F\cdot\mathbf n\,ds = \int_a^b (f(\mathbf r)y'-g(\mathbf r)x')\,dt$.",
        hints=[
            r"Parametrize the segment by $\mathbf r(t)=A+t(B-A)$ for $0\le t\le 1$.",
            r"Use $\mathbf n\,ds=\langle y'(t),-x'(t)\rangle\,dt$, which points to the right of $\mathbf r'(t)$ and has negative $y$-component when $x'(t)>0$.",
        ],
        check=check_val,
    )


# ---------------------------------------------------------------------------
# 14. circulation-flux | Level 3 | equivalent | Conceptual
# ---------------------------------------------------------------------------
@family("vec_line.equiv_flux_form", ["circulation-flux", "work-integrals"], 3, "equivalent", 90,
        "Equivalent work integral for a planar flux integral")
def equiv_flux_form(rng):
    x, y = sp.symbols("x y", real=True)
    mode = rng.choice([0, 1])  # 0: flux(F) = circ(G); 1: circ(F) = flux(G)
    tmpl = rng.randrange(4)

    def make_field(a, b, c):
        if tmpl == 0:
            return a * x**2 + b * y, c * x * y
        if tmpl == 1:
            return a * y**2 - b * x, c * x**2 + y
        if tmpl == 2:
            return a * x * y + b, c * y**2 - x
        return a * x**2 * y, b * x + c * y**2

    curves = [
        (lambda t: (1.0 + 2.0 * mpmath.cos(t), -1.0 + mpmath.sin(t)),
         lambda t: (-2.0 * mpmath.sin(t), mpmath.cos(t))),
        (lambda t: (-2.0 + mpmath.cos(t), 1.0 + 2.0 * mpmath.sin(t)),
         lambda t: (-mpmath.sin(t), 2.0 * mpmath.cos(t))),
    ]

    while True:
        a, b, c = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -4, 4)
        f_expr, g_expr = make_field(a, b, c)
        if mode == 0:
            cands = [
                ((-g_expr, f_expr), None, None),
                ((g_expr, -f_expr), "orientation", r"This gives $\oint_C (g\,dx-f\,dy)$, which is the inward flux (the negative of outward flux)."),
                ((g_expr, f_expr), "sign", r"Swapping the components without a minus sign produces $\oint_C (g\,dx+f\,dy)$ instead of $\oint_C (-g\,dx+f\,dy)$."),
                ((f_expr, -g_expr), "formula", r"This gives $\oint_C (f\,dx-g\,dy)$ instead of matching $f\,dy-g\,dx$."),
                ((-f_expr, -g_expr), "concept", r"Negating $\mathbf F$ reverses its circulation rather than converting circulation into outward flux."),
            ]
        else:
            cands = [
                ((g_expr, -f_expr), None, None),
                ((-g_expr, f_expr), "orientation", r"This gives outward flux $\oint_C (-g\,dy-f\,dx)$, the negative of the circulation of $\mathbf F$."),
                ((g_expr, f_expr), "sign", r"This gives outward flux $\oint_C (g\,dy-f\,dx)$ instead of $\oint_C (f\,dx+g\,dy)$."),
                ((-f_expr, g_expr), "formula", r"This gives outward flux $\oint_C (-f\,dy-g\,dx)$, pairing $f$ with $dy$ and $g$ with $dx$."),
                ((f_expr, -g_expr), "formula", r"This gives outward flux $\oint_C (f\,dy+g\,dx)$, swapping the differentials relative to $\mathbf F\cdot d\mathbf r$."),
            ]

        opt_strs = [rf"$\mathbf G(x,y)={vec(u[0])}$" for u in cands]
        if len(set(opt_strs)) != 5:
            continue

        # Fast symbolic check that the target differential density differs from all 4 distractors.
        f_fn = sp.lambdify((x, y), f_expr, "mpmath")
        g_fn = sp.lambdify((x, y), g_expr, "mpmath")
        cand_fns = [(sp.lambdify((x, y), u[0][0], "mpmath"), sp.lambdify((x, y), u[0][1], "mpmath")) for u in cands]

        def eval_check():
            targets = []
            for r_c, rp_c in curves:
                if mode == 0:
                    val = _quad(lambda t: f_fn(*r_c(t)) * rp_c(t)[1] - g_fn(*r_c(t)) * rp_c(t)[0], 0.0, 2.0 * mpmath.pi)
                else:
                    val = _quad(lambda t: f_fn(*r_c(t)) * rp_c(t)[0] + g_fn(*r_c(t)) * rp_c(t)[1], 0.0, 2.0 * mpmath.pi)
                targets.append(val)
            res = []
            for gf1, gf2 in cand_fns:
                ok = True
                for idx, (r_c, rp_c) in enumerate(curves):
                    if mode == 0:
                        val = _quad(lambda t: gf1(*r_c(t)) * rp_c(t)[0] + gf2(*r_c(t)) * rp_c(t)[1], 0.0, 2.0 * mpmath.pi)
                    else:
                        val = _quad(lambda t: gf1(*r_c(t)) * rp_c(t)[1] - gf2(*r_c(t)) * rp_c(t)[0], 0.0, 2.0 * mpmath.pi)
                    if abs(val - targets[idx]) > 1e-5 * max(1.0, abs(targets[idx])):
                        ok = False
                        break
                res.append(ok)
            return res

        if eval_check() == [True, False, False, False, False]:
            break

    if mode == 0:
        stem = (rf"Let $\mathbf F(x,y)=\langle f,g\rangle={vec([f_expr, g_expr])}$. "
                rf"Which vector field $\mathbf G(x,y)$ satisfies $\oint_C \mathbf F\cdot\mathbf n\,ds = \oint_C \mathbf G\cdot d\mathbf r$ "
                rf"for every smooth simple closed curve $C$ in the plane, oriented counterclockwise with outward unit normal $\mathbf n$?")
        sol = [
            rf"Write the outward flux in differential form: $\oint_C \mathbf F\cdot\mathbf n\,ds = \oint_C (f\,dy - g\,dx) = \oint_C \big((-g)\,dx + f\,dy\big)$.",
            rf"Compare with $\oint_C \mathbf G\cdot d\mathbf r = \oint_C (G_1\,dx + G_2\,dy)$. The integrals agree on every $C$ if the coefficients of $dx$ and $dy$ match, so take $\mathbf G=\langle -g, f\rangle$.",
            rf"Substituting $f={tex(f_expr)}$ and $g={tex(g_expr)}$ gives {opt_strs[0]}.",
        ]
    else:
        stem = (rf"Let $\mathbf F(x,y)=\langle f,g\rangle={vec([f_expr, g_expr])}$. "
                rf"Which vector field $\mathbf G(x,y)$ satisfies $\oint_C \mathbf F\cdot d\mathbf r = \oint_C \mathbf G\cdot\mathbf n\,ds$ "
                rf"for every smooth simple closed curve $C$ in the plane, oriented counterclockwise with outward unit normal $\mathbf n$?")
        sol = [
            rf"Write both integrals in differential form: $\oint_C \mathbf F\cdot d\mathbf r = \oint_C (f\,dx + g\,dy)$ and $\oint_C \mathbf G\cdot\mathbf n\,ds = \oint_C (G_1\,dy - G_2\,dx)$.",
            r"The integrals agree on every $C$ if the coefficients of $dx$ and $dy$ match: $-G_2 = f$ and $G_1 = g$. So take $\mathbf G=\langle g, -f\rangle$.",
            rf"Substituting $f={tex(f_expr)}$ and $g={tex(g_expr)}$ gives {opt_strs[0]}.",
        ]

    return Q(
        stem=stem,
        answer=opt_strs[0],
        distractors=[(opt_strs[i], cands[i][1], cands[i][2]) for i in range(1, 5)],
        solution=sol,
        idea=r"In the plane, rotating a field by $90^\circ$ converts between tangential circulation $\oint_C (f\,dx+g\,dy)$ and outward flux $\oint_C (f\,dy-g\,dx)$.",
        hints=[
            r"Express both $\oint_C \mathbf F\cdot\mathbf n\,ds$ and $\oint_C \mathbf G\cdot d\mathbf r$ in terms of $dx$ and $dy$.",
            r"Match the coefficient of $dx$ and the coefficient of $dy$ on both sides, watching the minus sign in $f\,dy-g\,dx$.",
        ],
        check=eval_check,
    )


# ---------------------------------------------------------------------------
# 15. circulation-flux | Level 4 | unfamiliar | Conceptual
# ---------------------------------------------------------------------------
@family("vec_line.radial_circ_flux_transfer", ["circulation-flux", "vector-fields", "work-integrals"], 4, "unfamiliar", 120,
        "Circulation and flux of a power-law field on circles of radius R")
def radial_circ_flux_transfer(rng):
    subcase = rng.randrange(6)
    k = rng.choice([2, 3, 4, 5])
    two_k = 2 * k
    radii = [1.0, 2.0, 3.0]

    # subcase: (is_radial, power_p)
    # 0: radial p=1, 1: rot p=1, 2: radial p=1/2, 3: rot p=1/2, 4: radial p=3/2, 5: rot p=3/2
    is_radial = (subcase % 2 == 0)
    p_code = subcase // 2  # 0 -> p=1, 1 -> p=1/2, 2 -> p=3/2

    if p_code == 0:
        denom_tex = r"x^2+y^2"
        denom_R_tex = r"R^2"
        p_val = 1.0
        nz_tex = rf"{two_k}\pi"
        nz_note = " (independent of $R$)"
        nz_fn = lambda R: two_k * math.pi
        wrong_r1_tex, wrong_r1_fn = rf"\frac{{{two_k}\pi}}{{R}}", (lambda R: two_k * math.pi / R)
        wrong_r2_tex, wrong_r2_fn = rf"{two_k}\pi R", (lambda R: two_k * math.pi * R)
        r1_reason = rf"The circumference $2\pi R$ multiplies the field strength ${k}/R$, cancelling $R$."
        r2_reason = rf"Since $\lVert\langle x,y\rangle\rVert=R$ on $C_R$, dividing by $R^2$ leaves strength ${k}/R$, not ${k}$."
    elif p_code == 1:
        denom_tex = r"\sqrt{x^2+y^2}"
        denom_R_tex = r"R"
        p_val = 0.5
        nz_tex = rf"{two_k}\pi R"
        nz_note = ""
        nz_fn = lambda R: two_k * math.pi * R
        wrong_r1_tex, wrong_r1_fn = rf"{two_k}\pi", (lambda R: two_k * math.pi)
        wrong_r2_tex, wrong_r2_fn = rf"{two_k}\pi R^2", (lambda R: two_k * math.pi * R * R)
        r1_reason = rf"The field has constant magnitude ${k}$, so integrating around circumference $2\pi R$ grows proportionally to $R$."
        r2_reason = r"Dividing by $\sqrt{x^2+y^2}=R$ cancels the length $R$ of the numerator vector, so only one factor of $R$ comes from $ds$."
    else:
        denom_tex = r"(x^2+y^2)^{3/2}"
        denom_R_tex = r"R^3"
        p_val = 1.5
        nz_tex = rf"\frac{{{two_k}\pi}}{{R}}"
        nz_note = ""
        nz_fn = lambda R: two_k * math.pi / R
        wrong_r1_tex, wrong_r1_fn = rf"{two_k}\pi", (lambda R: two_k * math.pi)
        wrong_r2_tex, wrong_r2_fn = rf"\frac{{{two_k}\pi}}{{R^2}}", (lambda R: two_k * math.pi / (R * R))
        r1_reason = rf"In the plane the circumference is $2\pi R$, so an inverse-square field ${k}/R^2$ integrates to ${two_k}\pi/R$, not a constant."
        r2_reason = rf"Multiplying the magnitude ${k}/R^2$ by circumference $2\pi R$ cancels one factor of $R$."

    vec_tex = r"\langle x,y\rangle" if is_radial else r"\langle -y,x\rangle"
    F_tex = rf"\mathbf F(x,y) = \frac{{{k}}}{{{denom_tex}}}{vec_tex}"

    if is_radial:
        F_fn = lambda x, y: (k * x / (x * x + y * y)**p_val, k * y / (x * x + y * y)**p_val)
        cands = [
            (rf"Circulation is $0$ for all $R>0$, and outward flux is ${nz_tex}${nz_note}.",
             (lambda R: 0.0), nz_fn, None, None),
            (rf"Circulation is ${nz_tex}${nz_note}, and outward flux is $0$ for all $R>0$.",
             nz_fn, (lambda R: 0.0), "concept",
             r"A radial field is orthogonal to the tangent $\mathbf T$ and parallel to $\mathbf n$, so circulation vanishes and flux is nonzero."),
            (rf"Circulation is $0$ for all $R>0$, and outward flux is ${wrong_r1_tex}$.",
             (lambda R: 0.0), wrong_r1_fn, "formula", r1_reason),
            (rf"Circulation is $0$ for all $R>0$, and outward flux is ${wrong_r2_tex}$.",
             (lambda R: 0.0), wrong_r2_fn, "algebra", r2_reason),
            (rf"Both circulation and outward flux equal ${nz_tex}$ for all $R>0$.",
             nz_fn, nz_fn, "concept",
             r"Because $\mathbf F$ is orthogonal to $\mathbf T$ everywhere on $C_R$, the circulation must be $0$."),
        ]
        sol = [
            rf"On $C_R$, $\mathbf F$ is parallel to the outward unit normal $\mathbf n=\frac{{1}}{{R}}\langle x,y\rangle$ and orthogonal to $\mathbf T$, so circulation is $0$.",
            rf"The magnitude on $C_R$ is $\lVert\mathbf F\rVert = \frac{{{k}R}}{{{denom_R_tex}}}$, so outward flux is $\lVert\mathbf F\rVert\cdot 2\pi R = {nz_tex}$.",
            cands[0][0],
        ]
    else:
        F_fn = lambda x, y: (-k * y / (x * x + y * y)**p_val, k * x / (x * x + y * y)**p_val)
        cands = [
            (rf"Circulation is ${nz_tex}${nz_note}, and outward flux is $0$ for all $R>0$.",
             nz_fn, (lambda R: 0.0), None, None),
            (rf"Circulation is $0$ for all $R>0$, and outward flux is ${nz_tex}${nz_note}.",
             (lambda R: 0.0), nz_fn, "concept",
             r"This field is tangent to $C_R$ and orthogonal to $\mathbf n$, so outward flux vanishes and circulation is nonzero."),
            (rf"Circulation is ${wrong_r1_tex}$, and outward flux is $0$ for all $R>0$.",
             wrong_r1_fn, (lambda R: 0.0), "formula", r1_reason),
            (rf"Circulation is ${wrong_r2_tex}$, and outward flux is $0$ for all $R>0$.",
             wrong_r2_fn, (lambda R: 0.0), "algebra", r2_reason),
            (rf"Both circulation and outward flux equal ${nz_tex}$ for all $R>0$.",
             nz_fn, nz_fn, "concept",
             r"Because $\mathbf F$ is orthogonal to the outward normal $\mathbf n$ everywhere on $C_R$, the flux must be $0$."),
        ]
        sol = [
            rf"On $C_R$, $\mathbf F$ points along the counterclockwise unit tangent $\mathbf T=\frac{{1}}{{R}}\langle -y,x\rangle$ and is orthogonal to $\mathbf n$, so outward flux is $0$.",
            rf"The magnitude on $C_R$ is $\lVert\mathbf F\rVert = \frac{{{k}R}}{{{denom_R_tex}}}$, so circulation is $\lVert\mathbf F\rVert\cdot 2\pi R = {nz_tex}$.",
            cands[0][0],
        ]

    def check():
        num_pairs = []
        for R in radii:
            c_val = _quad(
                lambda t: F_fn(R * mpmath.cos(t), R * mpmath.sin(t))[0] * (-R * mpmath.sin(t))
                + F_fn(R * mpmath.cos(t), R * mpmath.sin(t))[1] * (R * mpmath.cos(t)),
                0.0, 2.0 * mpmath.pi,
            )
            f_val = _quad(
                lambda t: F_fn(R * mpmath.cos(t), R * mpmath.sin(t))[0] * (R * mpmath.cos(t))
                + F_fn(R * mpmath.cos(t), R * mpmath.sin(t))[1] * (R * mpmath.sin(t)),
                0.0, 2.0 * mpmath.pi,
            )
            num_pairs.append((c_val, f_val))
        res = []
        for _, c_fn, fl_fn, _, _ in cands:
            ok = all(abs(c_fn(R) - cv) < 1e-5 and abs(fl_fn(R) - fv) < 1e-5 for R, (cv, fv) in zip(radii, num_pairs))
            res.append(ok)
        return res

    return Q(
        stem=(rf"Let ${F_tex}$ on $\mathbb R^2\setminus\{{(0,0)\}}$. For any radius $R>0$, let $C_R$ be the circle "
              rf"$x^2+y^2=R^2$ oriented counterclockwise with outward unit normal $\mathbf n$. "
              rf"Which statement correctly describes the circulation $\oint_{{C_R}}\mathbf F\cdot\mathbf T\,ds$ "
              rf"and outward flux $\oint_{{C_R}}\mathbf F\cdot\mathbf n\,ds$ as functions of $R$?"),
        answer=cands[0][0],
        distractors=[(c[0], c[3], c[4]) for c in cands[1:]],
        solution=sol,
        idea=r"On an origin-centered circle $C_R$, radial fields have zero circulation and tangential fields have zero flux; the nonzero integral equals $\lVert\mathbf F\rVert\cdot 2\pi R$.",
        hints=[
            r"Determine whether $\mathbf F$ is everywhere parallel to the unit tangent $\mathbf T$ or to the outward unit normal $\mathbf n$ on $C_R$.",
            r"Compute the constant magnitude $\lVert\mathbf F\rVert$ on $x^2+y^2=R^2$ (remembering that $\langle x,y\rangle$ and $\langle -y,x\rangle$ have length $R$) and multiply by $2\pi R$.",
        ],
        check=check,
    )
