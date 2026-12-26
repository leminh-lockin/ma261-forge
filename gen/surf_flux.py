"""Question families for surface flux integrals (Purdue MA 26100, Briggs 3rd ed. 17.6)."""
import math
from functools import wraps
import sympy as sp
from gen.core import Q, family, nz, tex, vec


def _distinct_options(build):
    """Regenerate parameters if any of the five displayed choices coincide."""
    @wraps(build)
    def guarded(rng):
        while True:
            q = build(rng)
            options = [q.answer, *(d[0] for d in q.distractors)]
            if all(isinstance(o, str) for o in options):
                keys = ["".join(o.split()) for o in options]
            else:
                # All numerical choices here are exact rational multiples of pi
                # or rational numbers, so expansion gives canonical expressions.
                keys = [sp.expand(o) for o in options]
            if len(set(keys)) == 5:
                return q
    return guarded


def _gl_quad2d(fn, u0, u1, v0, v1):
    """SciPy tensor quadrature, including variable inner bounds.

    The checker receives the field and parametrization, not the answer formula.
    Twenty-four nodes resolve the low-degree polynomials and trigonometric
    factors in these families; finite-difference tangents supply the geometry.
    """
    import numpy as np
    from scipy.integrate import fixed_quad

    def outer(us):
        values = []
        for u in us:
            a = v0(u) if callable(v0) else v0
            b = v1(u) if callable(v1) else v1
            value, _ = fixed_quad(
                lambda vs: np.array([fn(float(u), float(v)) for v in vs]),
                a, b, n=24,
            )
            values.append(value)
        return np.array(values)

    return float(fixed_quad(outer, u0, u1, n=24)[0])


def _num_surface_flux(F_fn, r_fn, u0, u1, v0, v1, sign=1):
    """Independently compute flux via numerical tangent cross product and 2D quadrature."""
    h = 1e-5
    inv2h = 0.5 / h

    def integrand(u, v):
        x, y, z = r_fn(u, v)
        fx, fy, fz = F_fn(x, y, z)
        xp, yp, zp = r_fn(u + h, v)
        xm, ym, zm = r_fn(u - h, v)
        rux, ruy, ruz = (xp - xm) * inv2h, (yp - ym) * inv2h, (zp - zm) * inv2h
        xp, yp, zp = r_fn(u, v + h)
        xm, ym, zm = r_fn(u, v - h)
        rvx, rvy, rvz = (xp - xm) * inv2h, (yp - ym) * inv2h, (zp - zm) * inv2h
        nx = ruy * rvz - ruz * rvy
        ny = ruz * rvx - rux * rvz
        nz_ = rux * rvy - ruy * rvx
        return sign * (fx * nx + fy * ny + fz * nz_)

    return _gl_quad2d(integrand, u0, u1, v0, v1)


def _fmt_radial(c, p):
    """Format c * <x, y, z> / ||r||^p in clean Briggs LaTeX."""
    x, y, z = sp.symbols("x y z")
    if p == 0:
        return vec([c * x, c * y, c * z])
    sign_str = "-" if c < 0 else ""
    ac = abs(c)
    num = ("" if ac == 1 else str(ac)) + r"\langle x, y, z \rangle"
    if p == 1:
        den = r"\sqrt{x^2 + y^2 + z^2}"
    elif p == 2:
        den = r"x^2 + y^2 + z^2"
    else:
        den = rf"(x^2 + y^2 + z^2)^{{{p}/2}}"
    return rf"{sign_str}\frac{{{num}}}{{{den}}}"


# ---------------------------------------------------------------------------
# 1. Level 1 | sign-orientation | conceptual
# ---------------------------------------------------------------------------
@family("surf_flux.up_down_normal", ["surface-flux"], 1, "sign-orientation", 60,
        "Upward versus downward normal vector for a graph")
@_distinct_options
def up_down_normal(rng):
    x, y = sp.symbols("x y", real=True)
    while True:
        tpl = rng.choice(["plane", "paraboloid", "mixed", "saddle"])
        a, b = nz(rng, -4, 4), nz(rng, -4, 4)
        c = rng.randint(-5, 5)
        if tpl == "plane":
            g = a * x + b * y + c
        elif tpl == "paraboloid":
            g = a * x**2 + b * y**2 + c
        elif tpl == "mixed":
            g = a * x**2 + b * y + c
        else:
            g = a * x * y + b * x + c
        gx, gy = sp.diff(g, x), sp.diff(g, y)
        s = rng.choice([1, -1])
        N_ans = sp.Matrix([-s * gx, -s * gy, s])
        N_d1 = -N_ans
        N_d2 = sp.Matrix([s * gx, s * gy, s])
        N_d3 = sp.Matrix([-s * gy, -s * gx, s])
        N_d4 = sp.Matrix([-s * gx, s * gy, s])
        cands = [N_ans, N_d1, N_d2, N_d3, N_d4]
        opts = [rf"${vec(v)}$" for v in cands]
        if (sp.simplify(gx) != 0 and sp.simplify(gy) != 0
                and sp.simplify(gx - gy) != 0 and sp.simplify(gx + gy) != 0
                and len(set(opts)) == 5):
            break

    orient = "upward" if s == 1 else "downward"
    tx = sp.Matrix([1, 0, gx])
    ty = sp.Matrix([0, 1, gy])

    def check():
        out = []
        for N in cands:
            orth = (sp.simplify(N.dot(tx)) == 0) and (sp.simplify(N.dot(ty)) == 0)
            mag_ok = sp.simplify(N.dot(N) - (1 + gx**2 + gy**2)) == 0
            dir_ok = (N[2] > 0) if s == 1 else (N[2] < 0)
            out.append(bool(orth and mag_ok and dir_ok))
        return out

    return Q(
        stem=(rf"Let $S$ be the surface $z = {tex(g)}$ over $R = [-1, 1] \times [-1, 1]$ in the $xy$-plane, "
              rf"oriented with {orient} unit normal $\mathbf n$. "
              rf"When rewriting the flux integral $\iint_S \mathbf F \cdot \mathbf n\,dS = "
              rf"\iint_R \mathbf F \cdot \mathbf N\,dA$, which vector $\mathbf N$ should be used?"),
        answer=opts[0],
        distractors=[
            (opts[1], "orientation", "This normal vector points in the opposite vertical direction from the required orientation."),
            (opts[2], "sign", "This uses the wrong signs on the horizontal components of the normal vector."),
            (opts[3], "formula", "This swaps the partial derivatives $z_x$ and $z_y$ in the normal vector."),
            (opts[4], "sign", "This uses the wrong sign on the $y$-component of the normal vector."),
        ],
        solution=[
            rf"Compute the partial derivatives $z_x = {tex(gx)}$ and $z_y = {tex(gy)}$.",
            r"For $z = g(x, y)$, the upward normal element is $\mathbf N_{\text{up}} = \langle -z_x, -z_y, 1 \rangle$ and the downward normal element is $\mathbf N_{\text{down}} = \langle z_x, z_y, -1 \rangle$.",
            rf"Since $S$ is oriented {orient}, $\mathbf N = {vec(N_ans)}$.",
        ],
        idea=r"For a graph $z = g(x, y)$, $\mathbf n\,dS = \pm\langle -z_x, -z_y, 1 \rangle\,dA$, where the sign of the $z$-component matches the upward or downward orientation.",
        hints=[
            r"Find $z_x$ and $z_y$ first, then build a vector perpendicular to the tangent vectors $\langle 1, 0, z_x \rangle$ and $\langle 0, 1, z_y \rangle$.",
            rf"Check the sign of the third component so that the normal points {orient}.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 2. Level 1 | compute | computational
# ---------------------------------------------------------------------------
@family("surf_flux.const_field_plane", ["surface-flux"], 1, "compute", 75,
        "Flux of a constant field through a tilted plane")
@_distinct_options
def const_field_plane(rng):
    x, y = sp.symbols("x y")
    while True:
        a, b = nz(rng, -3, 3), nz(rng, -3, 3)
        c = rng.randint(-4, 4)
        f0, g0, h0 = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -4, 4)
        x0 = rng.randint(0, 2)
        y0 = rng.randint(0, 2)
        dx = rng.randint(2, 4)
        dy = rng.randint(2, 4)
        x1, y1 = x0 + dx, y0 + dy
        s = rng.choice([1, -1])
        area_R = sp.Integer(dx * dy)
        dot_val = sp.Integer(s * (-a * f0 - b * g0 + h0))
        ans = dot_val * area_R
        wrong = [
            -ans,
            sp.Integer(s * (a * f0 + b * g0 + h0)) * area_R,
            sp.Integer(s * h0) * area_R,
            dot_val,
        ]
        if ans != 0 and len({sp.expand(w) for w in [ans, *wrong]}) == 5:
            break

    orient = "upward" if s == 1 else "downward"
    plane_expr = a * x + b * y + c

    def check():
        return _num_surface_flux(
            lambda px, py, pz: (float(f0), float(g0), float(h0)),
            lambda u, v: (u, v, a * u + b * v + c),
            float(x0), float(x1), float(y0), float(y1),
            sign=s,
        )

    return Q(
        stem=(rf"Compute the flux $\iint_S \mathbf F \cdot \mathbf n\,dS$ of the constant vector field "
              rf"$\mathbf F = {vec([f0, g0, h0])}$ across the portion $S$ of the plane $z = {tex(plane_expr)}$ "
              rf"above the rectangle $R = [{x0}, {x1}] \times [{y0}, {y1}]$, oriented {orient}."),
        answer=ans,
        distractors=[
            (wrong[0], "orientation", "This uses the opposite vertical orientation for the normal vector."),
            (wrong[1], "sign",
             r"This uses $\langle z_x, z_y, 1 \rangle$ instead of $\langle -z_x, -z_y, 1 \rangle$ for the upward normal."
             if s == 1 else
             r"This uses $\langle -z_x, -z_y, -1 \rangle$ instead of $\langle z_x, z_y, -1 \rangle$ for the downward normal."),
            (wrong[2], "concept", r"This integrates only the $z$-component of $\mathbf F$, ignoring the tilt of the plane."),
            (wrong[3], "region", r"This computes the integrand $\mathbf F \cdot \mathbf N$ without multiplying by the area of the rectangle $R$."),
        ],
        solution=[
            rf"For $z = {tex(plane_expr)}$, we have $z_x = {a}$ and $z_y = {b}$, so the {orient} normal vector element is $\mathbf N = {vec([-s * a, -s * b, s])}$.",
            rf"The dot product is constant: $\mathbf F \cdot \mathbf N = {tex(dot_val)}$.",
            rf"Multiplying by the area of $R$, which is $({x1}-{x0})({y1}-{y0}) = {tex(area_R)}$, gives flux $= {tex(dot_val)} \cdot {tex(area_R)} = {tex(ans)}$.",
        ],
        idea=r"When both $\mathbf F$ and the normal $\mathbf N$ are constant on a planar piece above $R$, the flux is simply $(\mathbf F \cdot \mathbf N)\,\text{Area}(R)$.",
        hints=[
            rf"Find the {orient} normal element $\mathbf N = \pm\langle -z_x, -z_y, 1 \rangle$ for the plane.",
            r"Since $\mathbf F \cdot \mathbf N$ is constant, pull it outside the double integral over $R$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 3. Level 2 | compute | computational
# ---------------------------------------------------------------------------
@family("surf_flux.plane_triangle", ["surface-flux"], 2, "compute", 120,
        "Flux through a first-octant plane triangle")
@_distinct_options
def plane_triangle(rng):
    x, y, z = sp.symbols("x y z")
    while True:
        a, b, c = rng.randint(1, 4), rng.randint(1, 4), rng.randint(1, 4)
        if a == b == c == 1:
            continue
        k1, k2, k3 = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        k0 = rng.randint(-2, 2)
        s = rng.choice([1, -1])
        ans = s * (sp.Rational(a * b * c, 6) * (k1 + k2 + k3) + sp.Rational(a * b, 2) * k0)
        d_orient = -ans
        d_sign = s * (sp.Rational(a * b * c, 6) * (k3 - k1 - k2) + sp.Rational(a * b, 2) * k0)
        d_rect = s * (sp.Rational(a * b * c, 2) * (k1 + k2) + sp.Integer(a * b) * k0)
        d_flat = s * (sp.Rational(a * b * c, 6) * k3 + sp.Rational(a * b, 2) * k0)
        wrong = [d_orient, d_sign, d_rect, d_flat]
        if ans != 0 and len({sp.expand(w) for w in [ans, *wrong]}) == 5:
            break

    g = math.gcd(math.gcd(b * c, a * c), math.gcd(a * b, a * b * c))
    A, B, C, D = (b * c) // g, (a * c) // g, (a * b) // g, (a * b * c) // g
    orient = "upward" if s == 1 else "downward"
    F_expr = [k1 * x, k2 * y, k3 * z + k0]
    zx, zy = -sp.Rational(c, a), -sp.Rational(c, b)
    N_vec = [-s * zx, -s * zy, sp.Integer(s)]
    z_sub = sp.Rational(c) * (1 - x / sp.Integer(a) - y / sp.Integer(b))
    integrand = sp.expand(F_expr[0] * N_vec[0] + F_expr[1] * N_vec[1] + (k3 * z_sub + k0) * N_vec[2])

    def check():
        return _num_surface_flux(
            lambda px, py, pz: (k1 * px, k2 * py, k3 * pz + k0),
            lambda u, v: (u, v, c * (1.0 - u / a - v / b)),
            0.0, float(a), 0.0, lambda u: b * (1.0 - u / a),
            sign=s,
        )

    return Q(
        stem=(rf"Evaluate the flux $\iint_S \mathbf F \cdot \mathbf n\,dS$ of "
              rf"$\mathbf F = {vec(F_expr)}$ across the portion $S$ of the plane "
              rf"${tex(A * x + B * y + C * z)} = {D}$ in the first octant ($x \ge 0, y \ge 0, z \ge 0$), "
              rf"oriented {orient}."),
        answer=ans,
        distractors=[
            (wrong[0], "orientation", "This uses the opposite vertical orientation for the normal vector."),
            (wrong[1], "sign",
             r"This uses $\langle z_x, z_y, 1 \rangle$ instead of $\langle -z_x, -z_y, 1 \rangle$ for the upward normal."
             if s == 1 else
             r"This uses $\langle -z_x, -z_y, -1 \rangle$ instead of $\langle z_x, z_y, -1 \rangle$ for the downward normal."),
            (wrong[2], "region", rf"This integrates over the full rectangle $[0, {a}] \times [0, {b}]$ instead of the first-octant triangle."),
            (wrong[3], "concept", r"This uses the vertical vector $\langle 0, 0, \pm 1 \rangle$ and ignores the horizontal components of the normal."),
        ],
        solution=[
            rf"Solve the plane equation for $z$: $z = {tex(sp.expand(z_sub))}$, with projection triangle $T: 0 \le x \le {a},\; 0 \le y \le {tex(sp.expand(b * (1 - x / sp.Integer(a))))}$.",
            rf"The {orient} normal element is $\mathbf N = {vec(N_vec)}$, giving $\mathbf F \cdot \mathbf N = {tex(integrand)}$ on $S$.",
            rf"Integrating over the triangle $T$ yields $\int_0^{{{a}}} \int_0^{{{tex(sp.expand(b * (1 - x / sp.Integer(a))))}}} ({tex(integrand)})\,dy\,dx = {tex(ans)}$.",
        ],
        idea=r"Rewrite the plane as $z = g(x, y)$, substitute $z$ into $\mathbf F$, and integrate $\mathbf F \cdot \mathbf N$ over the triangular shadow in the $xy$-plane.",
        hints=[
            r"Solve the plane equation for $z$ and find its $x$- and $y$-intercepts to determine the shadow triangle $T$.",
            r"Substitute $z(x, y)$ into the third component of $\mathbf F$ before integrating over $T$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 4. Level 2 | compute | computational
# ---------------------------------------------------------------------------
@family("surf_flux.paraboloid_polar", ["surface-flux"], 2, "compute", 120,
        "Flux through a circular paraboloid in polar coordinates")
@_distinct_options
def paraboloid_polar(rng):
    x, y, z, r = sp.symbols("x y z r")
    while True:
        sigma = rng.choice([-1, 1])  # -1: z = k(R^2 - r^2), +1: z = k r^2
        R = rng.randint(1, 3)
        k = rng.randint(1, 2)
        p = nz(rng, -3, 3)
        q = nz(rng, -3, 3)
        m = rng.randint(-3, 3)
        s = rng.choice([1, -1])
        H = k * R**2
        z_r = H - k * r**2 if sigma == -1 else k * r**2
        # Upward normal: <-2*sigma*k*x, -2*sigma*k*y, 1>
        # F . N_up = -2*sigma*k*p*r^2 + q*z_r + m
        dot_r = sp.expand(s * (-2 * sigma * k * p * r**2 + q * z_r + m))
        ans = sp.simplify(2 * sp.pi * sp.integrate(dot_r * r, (r, 0, R)))
        d_orient = -ans
        d_nor = sp.simplify(2 * sp.pi * sp.integrate(dot_r, (r, 0, R)))
        dot_wrong_sign = sp.expand(s * (2 * sigma * k * p * r**2 + q * z_r + m))
        d_sign = sp.simplify(2 * sp.pi * sp.integrate(dot_wrong_sign * r, (r, 0, R)))
        d_flat = sp.simplify(2 * sp.pi * sp.integrate(s * (q * z_r + m) * r, (r, 0, R)))
        wrong = [d_orient, d_nor, d_sign, d_flat]
        if ans != 0 and len({sp.expand(w) for w in [ans, *wrong]}) == 5:
            break

    orient = "upward" if s == 1 else "downward"
    surf_eq = H - k * (x**2 + y**2) if sigma == -1 else k * (x**2 + y**2)
    bound_desc = r"above the plane $z = 0$" if sigma == -1 else rf"below the plane $z = {H}$"
    F_expr = [p * x, p * y, q * z + m]
    N_expr = [-2 * s * sigma * k * x, -2 * s * sigma * k * y, sp.Integer(s)]

    def check():
        return _num_surface_flux(
            lambda px, py, pz: (p * px, p * py, q * pz + m),
            lambda rv, th: (rv * math.cos(th), rv * math.sin(th),
                            (H - k * rv * rv) if sigma == -1 else (k * rv * rv)),
            0.0, float(R), 0.0, 2.0 * math.pi,
            sign=s,
        )

    return Q(
        stem=(rf"Compute the flux $\iint_S \mathbf F \cdot \mathbf n\,dS$ of "
              rf"$\mathbf F = {vec(F_expr)}$ across the paraboloid $S$: $z = {tex(surf_eq)}$ "
              rf"{bound_desc}, oriented {orient}."),
        answer=ans,
        distractors=[
            (wrong[0], "orientation", "This uses the opposite vertical orientation for the normal vector."),
            (wrong[1], "coordinates", "This forgets the Jacobian factor $r$ when switching the double integral to polar coordinates."),
            (wrong[2], "sign", "This uses the wrong signs on the $x$- and $y$-components of the normal vector."),
            (wrong[3], "concept", r"This drops the horizontal components of the normal vector and integrates only the $z$-component of $\mathbf F$."),
        ],
        solution=[
            rf"The shadow of $S$ in the $xy$-plane is the disk $x^2 + y^2 \le {R**2}$ of radius $R = {R}$.",
            rf"With $z = {tex(surf_eq)}$, the {orient} normal element is $\mathbf N = {vec(N_expr)}$.",
            rf"In polar coordinates ($x^2 + y^2 = r^2$), $\mathbf F \cdot \mathbf N = {tex(dot_r)}$.",
            rf"Integrating gives $\int_0^{{2\pi}} \int_0^{{{R}}} ({tex(dot_r)})\,r\,dr\,d\theta = {tex(ans)}$.",
        ],
        idea=r"Circular paraboloids project onto disks, so substituting $z$ and switching to polar coordinates ($dA = r\,dr\,d\theta$) makes the flux integral elementary.",
        hints=[
            r"Find the boundary circle in the $xy$-plane to determine the radius $R$ of the shadow disk.",
            rf"Compute $\mathbf F \cdot \mathbf N$ using the {orient} normal, substitute $z$, and switch to polar coordinates with $dA = r\,dr\,d\theta$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 5. Level 2 | compute | computational
# ---------------------------------------------------------------------------
@family("surf_flux.radial_sphere", ["surface-flux"], 2, "compute", 90,
        "Flux of a radial field through a sphere")
@_distinct_options
def radial_sphere(rng):
    while True:
        p = rng.choice([0, 1, 2, 3])
        R = rng.randint(2, 5)
        c = nz(rng, -4, 4)
        s = rng.choice([1, -1])
        ans = 4 * s * c * sp.Integer(R)**(3 - p) * sp.pi
        wrong = [
            -ans,
            ans * R,
            ans / 2,
            ans / 4,
        ]
        if len({sp.expand(w) for w in [ans, *wrong]}) == 5:
            break

    orient = "outward" if s == 1 else "inward"
    F_str = _fmt_radial(c, p)
    dot_const = sp.Integer(s * c) * sp.Integer(R)**(1 - p)

    def check():
        def F_fn(px, py, pz):
            rho = math.sqrt(px * px + py * py + pz * pz)
            fac = c / (rho**p)
            return (fac * px, fac * py, fac * pz)

        return _num_surface_flux(
            F_fn,
            lambda ph, th: (R * math.sin(ph) * math.cos(th),
                            R * math.sin(ph) * math.sin(th),
                            R * math.cos(ph)),
            0.0, math.pi, 0.0, 2.0 * math.pi,
            sign=s,
        )

    return Q(
        stem=(rf"Compute the flux $\iint_S \mathbf F \cdot \mathbf n\,dS$ of the radial field "
              rf"$\mathbf F(x, y, z) = {F_str}$ across the sphere $S$: $x^2 + y^2 + z^2 = {R**2}$, "
              rf"oriented {orient}" + (r"; the field is defined for $x^2 + y^2 + z^2 > 0$." if p > 0 else ".")),
        answer=ans,
        distractors=[
            (wrong[0], "orientation", "This uses the opposite orientation (inward instead of outward, or vice versa)."),
            (wrong[1], "formula", r"This dots $\mathbf F$ with $\mathbf r$ instead of the unit normal $\pm\mathbf r / R$."),
            (wrong[2], "formula", r"This uses $2\pi R^2$ instead of the full sphere surface area $4\pi R^2$."),
            (wrong[3], "formula", r"This uses the disk area $\pi R^2$ instead of the sphere surface area $4\pi R^2$."),
        ],
        solution=[
            rf"On the sphere $\|\mathbf r\| = {R}$, the {orient} unit normal is $\mathbf n = {'+' if s == 1 else '-'}\frac{{\mathbf r}}{{{R}}}$."
            if s == -1 else rf"On the sphere $\|\mathbf r\| = {R}$, the outward unit normal is $\mathbf n = \frac{{\mathbf r}}{{{R}}}$.",
            rf"Since $\mathbf r \cdot \mathbf r = {R**2}$ on $S$, we get the constant dot product $\mathbf F \cdot \mathbf n = {tex(dot_const)}$.",
            rf"Multiplying by the sphere's surface area $4\pi({R})^2 = {4 * R**2}\pi$ gives flux $= {tex(dot_const)} \cdot {4 * R**2}\pi = {tex(ans)}$.",
        ],
        idea=r"On a centered sphere of radius $R$, a radial field has constant normal component $\mathbf F \cdot \mathbf n$, so the flux is $(\mathbf F \cdot \mathbf n)\cdot 4\pi R^2$.",
        hints=[
            rf"Write the {orient} unit normal vector $\mathbf n$ on the sphere of radius $R = {R}$ in terms of $\mathbf r = \langle x, y, z \rangle$.",
            r"Simplify $\mathbf F \cdot \mathbf n$ using $x^2 + y^2 + z^2 = R^2$, then multiply by the surface area of the sphere.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 6. Level 2 | concept | conceptual
# ---------------------------------------------------------------------------
@family("surf_flux.zero_by_symmetry", ["surface-flux"], 2, "concept", 75,
        "Recognizing zero flux by symmetry or tangency")
@_distinct_options
def zero_by_symmetry(rng):
    x, y, z = sp.symbols("x y z")
    while True:
        surf_type = rng.choice(["sphere", "cylinder", "hemisphere", "paraboloid"])
        R = rng.randint(1, 5)
        H = rng.randint(1, 4)
        s_or = rng.choice([1, -1])
        a, b, c = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -4, 4)

        if surf_type == "sphere":
            orient_w = "outward" if s_or == 1 else "inward"
            surf_desc = rf"the sphere $S$: $x^2 + y^2 + z^2 = {R**2}$, oriented {orient_w}"
            r_fn = lambda ph, th: (R * math.sin(ph) * math.cos(th),
                                   R * math.sin(ph) * math.sin(th),
                                   R * math.cos(ph))
            bounds = (0.0, math.pi, 0.0, 2.0 * math.pi, s_or)
            good_pool = [
                ([-a * y, a * x, sp.Integer(0)],
                 lambda px, py, pz: (-a * py, a * px, 0.0),
                 rf"$\mathbf F \cdot \mathbf r = ({tex(-a * y)})x + ({tex(a * x)})y = 0$ everywhere on $S$, so $\mathbf F \cdot \mathbf n = 0$ and the field is tangent to the sphere."),
                ([a * z, b * x, c * y],
                 lambda px, py, pz: (a * pz, b * px, c * py),
                 rf"Each term of $\mathbf F \cdot \mathbf n = \pm\frac{{{tex(a * x * z + b * x * y + c * y * z)}}}{{{R}}}$ is odd in one of the coordinates over the symmetric sphere, so the integral vanishes."),
                ([sp.Integer(a), sp.Integer(b), sp.Integer(c)],
                 lambda px, py, pz: (float(a), float(b), float(c)),
                 r"A constant field enters one hemisphere and exits the opposite hemisphere equally, so the net flux through the sphere is $0$."),
            ]
            bad_pool = [
                ([a * x, sp.Integer(0), sp.Integer(0)],
                 lambda px, py, pz: (a * px, 0.0, 0.0),
                 rf"Here $\mathbf F \cdot \mathbf n$ is a nonzero multiple of $x^2$, which never changes sign on $S$."),
                ([sp.Integer(0), b * y, c * z],
                 lambda px, py, pz: (0.0, b * py, c * pz),
                 rf"Integrating $({tex(b * y**2 + c * z**2)})/{R}$ over the sphere gives a nonzero multiple of ${b + c}$."),
                ([a * x**3, sp.Integer(0), sp.Integer(0)],
                 lambda px, py, pz: (a * px**3, 0.0, 0.0),
                 rf"Here $\mathbf F \cdot \mathbf n$ is a nonzero multiple of $x^4$, which is even and never changes sign on $S$."),
                ([a * x, b * y, c * z],
                 lambda px, py, pz: (a * px, b * py, c * pz),
                 rf"This field has constant nonzero divergence ${a + b + c}$, so its flux through the sphere is nonzero."),
            ]
        elif surf_type == "cylinder":
            orient_w = "outward" if s_or == 1 else "inward"
            surf_desc = rf"the lateral cylinder $S$: $x^2 + y^2 = {R**2}$, ${-H} \le z \le {H}$, oriented {orient_w}"
            r_fn = lambda th, zv: (R * math.cos(th), R * math.sin(th), zv)
            bounds = (0.0, 2.0 * math.pi, float(-H), float(H), s_or)
            good_pool = [
                ([sp.Integer(0), sp.Integer(0), a * z**2 + b],
                 lambda px, py, pz: (0.0, 0.0, a * pz * pz + b),
                 r"The field is purely vertical while the cylinder normal is horizontal, so $\mathbf F \cdot \mathbf n = 0$ everywhere."),
                ([-a * y, a * x, b * z],
                 lambda px, py, pz: (-a * py, a * px, b * pz),
                 r"The horizontal part swirls tangent to the cylinder, giving $\mathbf F \cdot \mathbf n = 0$ everywhere on $S$."),
                ([a * x * z, b * y * z, sp.Integer(c)],
                 lambda px, py, pz: (a * px * pz, b * py * pz, float(c)),
                 rf"$\mathbf F \cdot \mathbf n$ is an odd function of $z$ over the symmetric interval $[-{H}, {H}]$, so its flux is $0$."),
            ]
            bad_pool = [
                ([a * x, sp.Integer(0), sp.Integer(0)],
                 lambda px, py, pz: (a * px, 0.0, 0.0),
                 r"Here $\mathbf F \cdot \mathbf n$ is a nonzero multiple of $x^2$, which never changes sign on the cylinder."),
                ([a * x, b * y, c * z],
                 lambda px, py, pz: (a * px, b * py, c * pz),
                 rf"Integrating $({tex(a * x**2 + b * y**2)})/{R}$ over the cylinder gives a nonzero multiple of ${a + b}$."),
                ([a * x * z**2, sp.Integer(0), sp.Integer(b)],
                 lambda px, py, pz: (a * px * pz * pz, 0.0, float(b)),
                 r"Since $x^2 z^2 \ge 0$ is even in $z$, the flux through the cylinder is nonzero."),
                ([sp.Integer(0), b * y, sp.Integer(c)],
                 lambda px, py, pz: (0.0, b * py, float(c)),
                 r"Here $\mathbf F \cdot \mathbf n$ is a nonzero multiple of $y^2$, which has constant sign on the cylinder."),
            ]
        elif surf_type == "hemisphere":
            orient_w = "upward" if s_or == 1 else "downward"
            surf_desc = rf"the upper hemisphere $S$: $z = \sqrt{{{R**2} - x^2 - y^2}}$, oriented {orient_w}"
            r_fn = lambda ph, th: (R * math.sin(ph) * math.cos(th),
                                   R * math.sin(ph) * math.sin(th),
                                   R * math.cos(ph))
            bounds = (0.0, math.pi / 2.0, 0.0, 2.0 * math.pi, s_or)
            good_pool = [
                ([-a * y, a * x, sp.Integer(0)],
                 lambda px, py, pz: (-a * py, a * px, 0.0),
                 r"$\mathbf F \cdot \mathbf n = 0$ everywhere on the hemisphere because the field is purely tangential."),
                ([sp.Integer(a), sp.Integer(b), sp.Integer(0)],
                 lambda px, py, pz: (float(a), float(b), 0.0),
                 rf"$\mathbf F \cdot \mathbf n = \pm\frac{{{tex(a * x + b * y)}}}{{{R}}}$ is odd in $(x, y)$ over the symmetric hemisphere, so the flux cancels to $0$."),
                ([a * z, b * z, c * x],
                 lambda px, py, pz: (a * pz, b * pz, c * px),
                 rf"$\mathbf F \cdot \mathbf n = \pm\frac{{{tex((a + c) * x * z + b * y * z)}}}{{{R}}}$ is odd in $(x, y)$, so its integral over the hemisphere is $0$."),
            ]
            bad_pool = [
                ([sp.Integer(0), sp.Integer(0), sp.Integer(c)],
                 lambda px, py, pz: (0.0, 0.0, float(c)),
                 rf"The hemisphere is open, and this constant vertical field gives nonzero flux ${tex(s_or * c * R**2 * sp.pi)}$."),
                ([sp.Integer(0), sp.Integer(0), c * z],
                 lambda px, py, pz: (0.0, 0.0, c * pz),
                 r"Here $\mathbf F \cdot \mathbf n$ is a nonzero multiple of $z^2$, which has constant sign on the upper hemisphere."),
                ([a * x, b * y, sp.Integer(0)],
                 lambda px, py, pz: (a * px, b * py, 0.0),
                 rf"Integrating $({tex(a * x**2 + b * y**2)})/{R}$ over the hemisphere gives a nonzero multiple of ${a + b}$."),
                ([a * x, b * y, c * z],
                 lambda px, py, pz: (a * px, b * py, c * pz),
                 rf"Integrating $({tex(a * x**2 + b * y**2 + c * z**2)})/{R}$ over the hemisphere gives a nonzero multiple of ${a + b + c}$."),
            ]
        else:
            orient_w = "upward" if s_or == 1 else "downward"
            surf_desc = rf"the paraboloid $S$: $z = {R**2} - x^2 - y^2$ above $z = 0$, oriented {orient_w}"
            r_fn = lambda rv, th: (rv * math.cos(th), rv * math.sin(th), R**2 - rv * rv)
            bounds = (0.0, float(R), 0.0, 2.0 * math.pi, s_or)
            good_pool = [
                ([-a * y, a * x, sp.Integer(0)],
                 lambda px, py, pz: (-a * py, a * px, 0.0),
                 r"With $\mathbf N = \pm\langle 2x, 2y, 1 \rangle$, $\mathbf F \cdot \mathbf N = 0$ identically."),
                ([sp.Integer(a), sp.Integer(b), c * x],
                 lambda px, py, pz: (float(a), float(b), c * px),
                 rf"With $\mathbf N = \pm\langle 2x, 2y, 1 \rangle$, $\mathbf F \cdot \mathbf N = \pm({tex((2 * a + c) * x + 2 * b * y)})$ is odd over the centered disk, so the flux is $0$."),
                ([a * y, b * x, c * y],
                 lambda px, py, pz: (a * py, b * px, c * py),
                 rf"With $\mathbf N = \pm\langle 2x, 2y, 1 \rangle$, $\mathbf F \cdot \mathbf N = \pm({tex(2 * (a + b) * x * y + c * y)})$ integrates to $0$ over the centered disk."),
            ]
            bad_pool = [
                ([sp.Integer(0), sp.Integer(0), sp.Integer(c)],
                 lambda px, py, pz: (0.0, 0.0, float(c)),
                 rf"Here $\mathbf F \cdot \mathbf N = {s_or * c}$, giving nonzero flux ${tex(s_or * c * R**2 * sp.pi)}$."),
                ([a * x, b * y, sp.Integer(0)],
                 lambda px, py, pz: (a * px, b * py, 0.0),
                 rf"Here $\mathbf F \cdot \mathbf N = \pm({tex(2 * a * x**2 + 2 * b * y**2)})$, whose integral over the disk is a nonzero multiple of ${a + b}$."),
                ([sp.Integer(0), sp.Integer(0), c * z],
                 lambda px, py, pz: (0.0, 0.0, c * pz),
                 r"Since $z \ge 0$ on $S$, $\mathbf F \cdot \mathbf N$ does not change sign and gives nonzero flux."),
                ([a * x, sp.Integer(0), sp.Integer(c)],
                 lambda px, py, pz: (a * px, 0.0, float(c)),
                 rf"Here $\mathbf F \cdot \mathbf N = \pm({tex(2 * a * x**2 + c)})$, which integrates to a nonzero value over the disk."),
            ]

        chosen = rng.choice(good_pool)
        all_items = [chosen, *bad_pool]
        opts = [rf"${vec(it[0])}$" for it in all_items]
        u0, u1, v0, v1, sg = bounds
        fluxes = [_num_surface_flux(it[1], r_fn, u0, u1, v0, v1, sign=sg) for it in all_items]
        if (abs(fluxes[0]) < 1e-6 and all(abs(fl) > 1e-2 for fl in fluxes[1:])
                and len(set(opts)) == 5):
            break

    fns = [it[1] for it in all_items]

    def check():
        u0, u1, v0, v1, sg = bounds
        return [abs(_num_surface_flux(fn, r_fn, u0, u1, v0, v1, sign=sg)) < 1e-6 for fn in fns]

    return Q(
        stem=(rf"Let $S$ be {surf_desc}. For which vector field $\mathbf F$ is the flux "
              rf"$\iint_S \mathbf F \cdot \mathbf n\,dS$ equal to $0$?"),
        answer=opts[0],
        distractors=[(opts[i + 1], "concept", bad_pool[i][2]) for i in range(4)],
        solution=[
            r"Test each field by computing the normal component $\mathbf F \cdot \mathbf n$ (or $\mathbf F \cdot \mathbf N$) on $S$ and checking for tangency or odd symmetry.",
            chosen[2],
            rf"Therefore the field with zero flux is $\mathbf F = {vec(chosen[0])}$.",
        ],
        idea=r"Flux vanishes without full computation whenever $\mathbf F \cdot \mathbf n = 0$ on $S$ or $\mathbf F \cdot \mathbf n$ is odd over a symmetric surface.",
        hints=[
            r"Write the normal direction on $S$ and compute $\mathbf F \cdot \mathbf n$ (or $\mathbf F \cdot \mathbf N$) for each candidate.",
            r"Look for a field whose normal component is identically zero or changes sign under a symmetry of $S$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 7. Level 3 | compute | computational
# ---------------------------------------------------------------------------
@family("surf_flux.cylinder_lateral", ["surface-flux"], 3, "compute", 120,
        "Flux through a lateral cylindrical surface")
@_distinct_options
def cylinder_lateral(rng):
    x, y, z = sp.symbols("x y z")
    while True:
        mode = rng.choice(["full", "octant"])
        R = rng.randint(2, 6)
        H = rng.randint(2, 4)
        a, b, d = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        s = rng.choice([1, -1])
        if mode == "full":
            # F = <a*x*z, b*y, d*z>, full cylinder 0 <= theta <= 2*pi, 0 <= z <= H
            ans = s * sp.pi * R**2 * (sp.Rational(a * H**2, 2) + b * H)
            wrong = [
                -ans,
                ans / R,
                2 * ans,
                s * sp.pi * R**2 * (a * H**2 + b * H),
            ]
        else:
            # F = <a*z, b, d*z>, first-octant cylinder 0 <= theta <= pi/2, 0 <= z <= H
            ans = s * R * (sp.Rational(a * H**2, 2) + b * H)
            wrong = [
                -ans,
                ans / R,
                s * R * (a * H**2 + b * H),
                s * sp.Integer(2 * b * R * H),
            ]
        if ans != 0 and len({sp.expand(w) for w in [ans, *wrong]}) == 5:
            break

    orient = "outward (away from the $z$-axis)" if s == 1 else "inward (toward the $z$-axis)"
    if mode == "full":
        F_expr = [a * x * z, b * y, d * z]
        surf_desc = rf"the lateral surface of the cylinder $x^2 + y^2 = {R**2}$, $0 \le z \le {H}$"
        th_max = 2.0 * math.pi
        F_fn = lambda px, py, pz: (a * px * pz, b * py, d * pz)
        dist_info = [
            (wrong[0], "orientation", "This uses the opposite orientation (inward instead of outward, or vice versa)."),
            (wrong[1], "coordinates", r"This omits the factor $R$ from the cylindrical area element $dS = R\,d\theta\,dz$."),
            (wrong[2], "algebra", r"This integrates $\cos^2\theta$ and $\sin^2\theta$ over $[0, 2\pi]$ as $2\pi$ instead of $\pi$."),
            (wrong[3], "calculation", r"This omits the factor $\frac12$ when integrating $z$ from $0$ to $H$."),
        ]
        th_s = sp.Symbol("theta")
        dot_full_tex = tex(s * R**2 * (a * z * sp.cos(th_s)**2 + b * sp.sin(th_s)**2))
        sol = [
            rf"Parametrize $S$ by $\mathbf r(\theta, z) = \langle {R}\cos\theta, {R}\sin\theta, z \rangle$ for $0 \le \theta \le 2\pi$, $0 \le z \le {H}$.",
            rf"The {orient} normal element is $\mathbf N = {'-' if s == -1 else ''}\langle {R}\cos\theta, {R}\sin\theta, 0 \rangle$.",
            rf"Thus $\mathbf F \cdot \mathbf N = {dot_full_tex}$ (the $z$-component of $\mathbf F$ dots to $0$).",
            rf"Integrating over $\theta \in [0, 2\pi]$ and $z \in [0, {H}]$ gives ${tex(ans)}$.",
        ]
    else:
        F_expr = [a * z, sp.Integer(b), d * z]
        surf_desc = rf"the first-octant portion ($x \ge 0, y \ge 0$) of the cylinder $x^2 + y^2 = {R**2}$, $0 \le z \le {H}$"
        th_max = math.pi / 2.0
        F_fn = lambda px, py, pz: (a * pz, float(b), d * pz)
        dist_info = [
            (wrong[0], "orientation", "This uses the opposite orientation (inward instead of outward, or vice versa)."),
            (wrong[1], "coordinates", r"This omits the factor $R$ from the cylindrical area element $dS = R\,d\theta\,dz$."),
            (wrong[2], "calculation", r"This omits the factor $\frac12$ when integrating $z$ from $0$ to $H$."),
            (wrong[3], "region", r"This integrates $\theta$ over $[0, \pi]$ (half-cylinder) instead of $[0, \pi/2]$ (first octant)."),
        ]
        th_s = sp.Symbol("theta")
        dot_oct_tex = tex(s * R * (a * z * sp.cos(th_s) + b * sp.sin(th_s)))
        sol = [
            rf"Parametrize $S$ by $\mathbf r(\theta, z) = \langle {R}\cos\theta, {R}\sin\theta, z \rangle$ for $0 \le \theta \le \pi/2$, $0 \le z \le {H}$.",
            rf"The {orient} normal element is $\mathbf N = {'-' if s == -1 else ''}\langle {R}\cos\theta, {R}\sin\theta, 0 \rangle$.",
            rf"Thus $\mathbf F \cdot \mathbf N = {dot_oct_tex}$.",
            rf"Integrating over $\theta \in [0, \pi/2]$ (where $\int \cos\theta = \int \sin\theta = 1$) and $z \in [0, {H}]$ gives ${tex(ans)}$.",
        ]

    def check():
        return _num_surface_flux(
            F_fn,
            lambda th, zv: (R * math.cos(th), R * math.sin(th), zv),
            0.0, th_max, 0.0, float(H),
            sign=s,
        )

    return Q(
        stem=(rf"Compute the flux $\iint_S \mathbf F \cdot \mathbf n\,dS$ of "
              rf"$\mathbf F = {vec(F_expr)}$ across {surf_desc}, oriented {orient}."),
        answer=ans,
        distractors=dist_info,
        solution=sol,
        idea=r"On a circular cylinder of radius $R$, the outward normal element is $\mathbf t_\theta \times \mathbf t_z = \langle R\cos\theta, R\sin\theta, 0 \rangle$, so the $z$-component of $\mathbf F$ does not contribute.",
        hints=[
            r"Parametrize the cylinder with $(\theta, z)$ and compute $\mathbf t_\theta \times \mathbf t_z$.",
            rf"Check the direction of $\mathbf t_\theta \times \mathbf t_z$ at a point like $({R}, 0, 0)$ to match the {orient} orientation.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 8. Level 3 | compute | computational
# ---------------------------------------------------------------------------
@family("surf_flux.cone_flux", ["surface-flux"], 3, "compute", 150,
        "Flux through a circular cone")
@_distinct_options
def cone_flux(rng):
    x, y, z = sp.symbols("x y z")
    while True:
        k = rng.randint(1, 2)
        R = rng.randint(2, 3)
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        m = rng.randint(-3, 3)
        s = rng.choice([1, -1])  # +1 upward/inward, -1 downward/outward
        H = k * R
        ans = s * (sp.Rational(k * R**3, 3) * (2 * c - a - b) + sp.Integer(m * R**2)) * sp.pi
        d_orient = -ans
        d_sign = s * (sp.Rational(k * R**3, 3) * (2 * c + a + b) + sp.Integer(m * R**2)) * sp.pi
        d_nor = s * (sp.Rational(k * R**2, 2) * (2 * c - a - b) + sp.Integer(2 * m * R)) * sp.pi
        d_flat = s * (sp.Rational(2 * k * R**3 * c, 3) + sp.Integer(m * R**2)) * sp.pi
        wrong = [d_orient, d_sign, d_nor, d_flat]
        if ans != 0 and len({sp.expand(w) for w in [ans, *wrong]}) == 5:
            break

    orient = "upward (inward toward the $z$-axis)" if s == 1 else "downward (outward away from the $z$-axis)"
    F_expr = [a * x, b * y, c * z + m]
    cone_rhs = rf"\sqrt{{x^2 + y^2}}" if k == 1 else rf"{k}\sqrt{{x^2 + y^2}}"

    def check():
        return _num_surface_flux(
            lambda px, py, pz: (a * px, b * py, c * pz + m),
            lambda rv, th: (rv * math.cos(th), rv * math.sin(th), k * rv),
            0.0, float(R), 0.0, 2.0 * math.pi,
            sign=s,
        )

    r_s, th_s = sp.symbols("r theta")
    dot_cone_tex = tex(s * ((c - a * sp.cos(th_s)**2 - b * sp.sin(th_s)**2) * k * r_s**2 + m * r_s))

    return Q(
        stem=(rf"Compute the flux $\iint_S \mathbf F \cdot \mathbf n\,dS$ of "
              rf"$\mathbf F = {vec(F_expr)}$ across the cone $S$: $z = {cone_rhs}$ "
              rf"for $0 \le z \le {H}$ (with no top cap), oriented {orient} everywhere except the vertex."),
        answer=ans,
        distractors=[
            (wrong[0], "orientation", "This uses the opposite orientation (note that on this cone, outward points downward while inward points upward)."),
            (wrong[1], "sign", "This uses the wrong signs on the horizontal components of the normal vector."),
            (wrong[2], "coordinates", r"This omits a factor of $r$ when setting up the radial integral on the cone."),
            (wrong[3], "concept", r"This drops the horizontal components of the normal vector and integrates only the $z$-component of $\mathbf F$."),
        ],
        solution=[
            rf"Parametrize $S$ by $\mathbf r(r, \theta) = \langle r\cos\theta, r\sin\theta, {tex(k * r_s)} \rangle$ for $0 \le r \le {R}$, $0 \le \theta \le 2\pi$.",
            (rf"Then $\mathbf t_r \times \mathbf t_\theta = \langle -{tex(k * r_s)}\cos\theta, -{tex(k * r_s)}\sin\theta, r \rangle$, which already points upward (inward)."
             if s == 1 else
             rf"Then $\mathbf t_r \times \mathbf t_\theta = \langle -{tex(k * r_s)}\cos\theta, -{tex(k * r_s)}\sin\theta, r \rangle$, which points upward (inward); negate it for the downward (outward) normal."),
            rf"On $S$, $\mathbf F \cdot \mathbf N = {dot_cone_tex}$.",
            rf"Integrating over $\theta \in [0, 2\pi]$ and $r \in [0, {R}]$ yields ${tex(ans)}$.",
        ],
        idea=r"Parametrizing a cone $z = kr$ with $(r, \theta)$ avoids the square root in $z_x, z_y$ and directly gives $\mathbf t_r \times \mathbf t_\theta = \langle -kr\cos\theta, -kr\sin\theta, r \rangle$.",
        hints=[
            r"Parametrize the cone using polar coordinates $(r, \theta)$ with $z = kr$ and $0 \le r \le R$.",
            rf"Compute $\mathbf t_r \times \mathbf t_\theta$ and check the sign of its $z$-component against the {orient} orientation.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 9. Level 3 | find-error | conceptual
# ---------------------------------------------------------------------------
@family("surf_flux.find_error_setup", ["surface-flux"], 3, "find-error", 90,
        "Spotting the error in a surface flux setup")
@_distinct_options
def find_error_setup(rng):
    x, y, z, r = sp.symbols("x y z r")
    bug_defs = [
        ("orientation", "Step 1 uses the opposite vertical orientation from the one requested."),
        ("formula", r"Step 3 multiplies by an extra $\sqrt{1 + z_x^2 + z_y^2}$ factor, which already cancelled in $\mathbf n\,dS$."),
        ("sign", "Step 1 keeps the correct vertical component but reverses both horizontal components."),
        ("formula", r"Step 2 sets $z = 0$ instead of substituting the surface equation $z = g(x, y)$ into $\mathbf F$."),
        ("coordinates", "Step 3 omits the polar Jacobian factor $r$ when converting $dA$ to polar coordinates."),
    ]
    while True:
        bug = rng.randint(0, 4)
        R = rng.randint(2, 3)
        k = rng.randint(1, 2)
        p, q, m = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        s = rng.choice([1, -1])
        H = k * R**2

        def _val_for_bug(b_idx):
            # Returns numerical integral value produced by bug b_idx (-1 means true flux)
            if b_idx == -1:
                fn = lambda rv, th: s * (2 * k * p * rv * rv + q * (H - k * rv * rv) + m) * rv
            elif b_idx == 0:
                fn = lambda rv, th: -s * (2 * k * p * rv * rv + q * (H - k * rv * rv) + m) * rv
            elif b_idx == 1:
                fn = lambda rv, th: s * (2 * k * p * rv * rv + q * (H - k * rv * rv) + m) * math.sqrt(1.0 + 4.0 * k * k * rv * rv) * rv
            elif b_idx == 2:
                fn = lambda rv, th: s * (-2 * k * p * rv * rv + q * (H - k * rv * rv) + m) * rv
            elif b_idx == 3:
                fn = lambda rv, th: s * (2 * k * p * rv * rv + m) * rv
            else:
                fn = lambda rv, th: s * (2 * k * p * rv * rv + q * (H - k * rv * rv) + m)
            return _gl_quad2d(fn, 0.0, float(R), 0.0, 2.0 * math.pi)

        vals = [_val_for_bug(i) for i in range(5)]
        true_val = _val_for_bug(-1)
        all6 = [true_val, *vals]
        distinct = all(abs(all6[i] - all6[j]) > 1e-2 for i in range(6) for j in range(i))
        if distinct:
            break

    orient = "upward" if s == 1 else "downward"
    surf_eq = H - k * (x**2 + y**2)
    F_expr = [p * x, p * y, q * z + m]

    # Build the student's displayed 3 steps matching the planted bug
    if bug == 0:
        N_stu = [-2 * s * k * x, -2 * s * k * y, sp.Integer(-s)]
    elif bug == 2:
        N_stu = [-2 * s * k * x, -2 * s * k * y, sp.Integer(s)]
    else:
        N_stu = [2 * s * k * x, 2 * s * k * y, sp.Integer(s)]

    if bug == 3:
        dot_xy = sp.expand(p * x * N_stu[0] + p * y * N_stu[1] + m * N_stu[2])
    else:
        dot_xy = sp.expand(p * x * N_stu[0] + p * y * N_stu[1] + (q * surf_eq + m) * N_stu[2])
    dot_r = sp.expand(dot_xy.subs({x: r, y: 0}))

    if bug == 1:
        step3 = rf"\int_0^{{2\pi}} \int_0^{{{R}}} \left({tex(dot_r)}\right)\sqrt{{1 + {4 * k**2}r^2}}\,r\,dr\,d\theta"
    elif bug == 4:
        step3 = rf"\int_0^{{2\pi}} \int_0^{{{R}}} \left({tex(dot_r)}\right)\,dr\,d\theta"
    else:
        step3 = rf"\int_0^{{2\pi}} \int_0^{{{R}}} \left({tex(dot_r)}\right)\,r\,dr\,d\theta"

    order = [bug] + [i for i in range(5) if i != bug]
    opts = [bug_defs[i][1] for i in order]
    dist_reasons = {
        0: r"The third component of $\mathbf N$ in Step 1 already matches the requested orientation.",
        1: "Step 3 does not include an extraneous surface-area square root factor.",
        2: r"This diagnosis requires a correct vertical component and two reversed horizontal components, which Step 1 does not have.",
        3: r"Step 2 correctly substitutes $z = g(x, y)$ into the $z$-component of $\mathbf F$.",
        4: r"Step 3 properly includes the polar Jacobian factor $r$ in $dA = r\,dr\,d\theta$.",
    }

    # Build numerical evaluator for the student's actual Step 3 integrand
    dot_r_fn = sp.lambdify(r, dot_r, "math")

    def check():
        if bug == 1:
            stu_fn = lambda rv, th: dot_r_fn(rv) * math.sqrt(1.0 + 4.0 * k * k * rv * rv) * rv
        elif bug == 4:
            stu_fn = lambda rv, th: dot_r_fn(rv)
        else:
            stu_fn = lambda rv, th: dot_r_fn(rv) * rv
        stu_val = _gl_quad2d(stu_fn, 0.0, float(R), 0.0, 2.0 * math.pi)
        # Independently check true flux via 3D surface parametrization
        true_flux = _num_surface_flux(
            lambda px, py, pz: (p * px, p * py, q * pz + m),
            lambda rv, th: (rv * math.cos(th), rv * math.sin(th), H - k * rv * rv),
            0.0, float(R), 0.0, 2.0 * math.pi,
            sign=s,
        )
        # Test every error model against the displayed integral and the independent flux.
        return [abs(stu_val - true_flux) > 1e-6
                and abs(stu_val - _val_for_bug(i)) < 1e-6 for i in order]

    return Q(
        stem=(rf"A student sets up the flux $\iint_S \mathbf F \cdot \mathbf n\,dS$ of "
              rf"$\mathbf F = {vec(F_expr)}$ across the paraboloid $S$: $z = {tex(surf_eq)}$ above $z = 0$, "
              rf"oriented {orient}, as follows:"
              "\n" rf"- Step 1: Take $\mathbf N = {vec(N_stu)}$."
              "\n" rf"- Step 2: Compute $\mathbf F \cdot \mathbf N = {tex(dot_xy)}$ on $S$."
              f"\n- Step 3: Set up the polar integral ${step3}$."
              "\n\nWhich single error makes the student's setup incorrect?"),
        answer=opts[0],
        distractors=[(opts[j + 1], bug_defs[order[j + 1]][0], dist_reasons[order[j + 1]]) for j in range(4)],
        solution=[
            rf"For $z = {tex(surf_eq)}$, $z_x = {-2 * k}x$ and $z_y = {-2 * k}y$, so the {orient} normal is $\mathbf N = {vec([2 * s * k * x, 2 * s * k * y, sp.Integer(s)])}$.",
            rf"Substituting $z = {tex(surf_eq)}$ gives $\mathbf F \cdot \mathbf N$ over the disk $r \le {R}$ with $dA = r\,dr\,d\theta$ and no extra $\sqrt{{1 + z_x^2 + z_y^2}}$ factor.",
            rf"Comparing with the student's work identifies the mistake: {opts[0]}",
        ],
        idea=r"In a graph flux integral $\iint_R \mathbf F \cdot \mathbf N\,dA$, check four things: orientation sign, signs of $-z_x$ and $-z_y$, substituting $z = g(x, y)$, and using $dA = r\,dr\,d\theta$ without any extra $\sqrt{1+z_x^2+z_y^2}$.",
        hints=[
            r"Verify Step 1 first: does $\mathbf N$ equal $\pm\langle -z_x, -z_y, 1 \rangle$ with the correct sign for the requested orientation?",
            r"Next verify that $z$ was substituted in Step 2 and that Step 3 uses $r\,dr\,d\theta$ without multiplying by $\sqrt{1 + z_x^2 + z_y^2}$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 10. Level 3 | reverse | computational
# ---------------------------------------------------------------------------
@family("surf_flux.reverse_param", ["surface-flux"], 3, "reverse", 120,
        "Finding a field constant from a given flux")
@_distinct_options
def reverse_param(rng):
    x, y, z, c_sym = sp.symbols("x y z c")
    while True:
        variant = rng.choice(["paraboloid", "cylinder"])
        s = rng.choice([1, -1])
        c_true = nz(rng, -4, 4)
        if variant == "paraboloid":
            R = rng.randint(2, 3)
            b = nz(rng, -4, 4)
            m = nz(rng, -3, 3)
            # S: z = R^2 - x^2 - y^2, z >= 0, F = <c x, c y, b z + m>
            # Phi(c) = s * pi * (R^2 * m + R^4 * (c + b/2))
            phi0 = s * sp.pi * (R**2 * m + R**4 * (c_true + sp.Rational(b, 2)))
            d_orient = -c_true - b - sp.Rational(2 * m, R**2)
            d_sign = -c_true
            d_noz = c_true + sp.Rational(b, 2)
            # Forgetting polar r: 2*pi * int_0^R s*(2*c*r^2 + b*(R^2 - r^2) + m) dr
            # = 2*pi*s*(2/3*c*R^3 + 2/3*b*R^3 + m*R) = phi0
            d_nor = sp.simplify((s * phi0 / (2 * sp.pi) - sp.Rational(2, 3) * b * R**3 - m * R) / (sp.Rational(2, 3) * R**3))
            wrong = [d_orient, d_sign, d_noz, d_nor]
        else:
            R = rng.randint(2, 3)
            H = rng.randint(2, 4)
            b = nz(rng, -4, 4)
            d = nz(rng, -3, 3)
            # S: x^2 + y^2 = R^2, 0 <= z <= H, F = <c x, b y, d z>
            # Phi(c) = s * pi * R^2 * H * (c + b)
            phi0 = s * sp.pi * R**2 * H * (c_true + b)
            d_orient = -c_true - 2 * b
            d_noR = R * (c_true + b) - b
            d_2pi = sp.Rational(c_true + b, 2) - b
            d_nob = c_true + b
            wrong = [d_orient, d_noR, d_2pi, d_nob]
        ans = sp.Integer(c_true)
        if phi0 != 0 and len({sp.expand(w) for w in [ans, *wrong]}) == 5:
            break

    if variant == "paraboloid":
        orient = "upward" if s == 1 else "downward"
        F_expr = [c_sym * x, c_sym * y, b * z + m]
        stem = (rf"Let $S$ be the paraboloid $z = {R**2} - x^2 - y^2$ above $z = 0$, oriented {orient}, "
                rf"and let $\mathbf F = {vec(F_expr)}$, where $c$ is a constant. "
                rf"If $\iint_S \mathbf F \cdot \mathbf n\,dS = {tex(phi0)}$, find the value of $c$.")
        dist = [
            (wrong[0], "orientation", "This solves the equation using the opposite vertical orientation."),
            (wrong[1], "sign",
             r"This uses $\langle -2x, -2y, 1 \rangle$ instead of $\langle 2x, 2y, 1 \rangle$ for the upward normal."
             if s == 1 else
             r"This uses $\langle 2x, 2y, -1 \rangle$ instead of $\langle -2x, -2y, -1 \rangle$ for the downward normal."),
            (wrong[2], "formula", rf"This treats $z = 0$ instead of substituting $z = {R**2} - x^2 - y^2$ into the $z$-component of $\mathbf F$."),
            (wrong[3], "coordinates", "This forgets the polar Jacobian factor $r$ when integrating over the disk."),
        ]
        r_s = sp.Symbol("r")
        dot_p_tex = tex(s * ((2 * c_sym - b) * r_s**2 + (b * R**2 + m)))
        sol = [
            rf"With {orient} normal $\mathbf N = {vec([2 * s * x, 2 * s * y, sp.Integer(s)])}$, on $S$ we have $\mathbf F \cdot \mathbf N = {dot_p_tex}$.",
            rf"Integrating in polar coordinates over $0 \le r \le {R}$, $0 \le \theta \le 2\pi$ gives $\Phi(c) = {tex(s * sp.pi * (R**2 * m + R**4 * (c_sym + sp.Rational(b, 2))))}$.",
            rf"Setting $\Phi(c) = {tex(phi0)}$ and solving yields $c = {tex(ans)}$.",
        ]

        def check():
            def flux_at(cv):
                return _num_surface_flux(
                    lambda px, py, pz: (cv * px, cv * py, b * pz + m),
                    lambda rv, th: (rv * math.cos(th), rv * math.sin(th), R**2 - rv * rv),
                    0.0, float(R), 0.0, 2.0 * math.pi,
                    sign=s,
                )
            f0, f1 = flux_at(0.0), flux_at(1.0)
            return (float(sp.N(phi0)) - f0) / (f1 - f0)
    else:
        orient = "outward" if s == 1 else "inward"
        F_expr = [c_sym * x, b * y, d * z]
        stem = (rf"Let $S$ be the lateral cylinder $x^2 + y^2 = {R**2}$, $0 \le z \le {H}$, oriented {orient}, "
                rf"and let $\mathbf F = {vec(F_expr)}$, where $c$ is a constant. "
                rf"If $\iint_S \mathbf F \cdot \mathbf n\,dS = {tex(phi0)}$, find the value of $c$.")
        dist = [
            (wrong[0], "orientation", "This solves the equation using the opposite orientation (inward instead of outward, or vice versa)."),
            (wrong[1], "coordinates", r"This omits a factor of $R$ from the cylindrical area element $dS = R\,d\theta\,dz$."),
            (wrong[2], "algebra", r"This integrates $\cos^2\theta$ and $\sin^2\theta$ over $[0, 2\pi]$ as $2\pi$ instead of $\pi$."),
            (wrong[3], "calculation", r"This ignores the contribution of the $y$-component of $\mathbf F$."),
        ]
        th_s = sp.Symbol("theta")
        dot_c_tex = tex(s * R**2 * (c_sym * sp.cos(th_s)**2 + b * sp.sin(th_s)**2))
        sol = [
            rf"Parametrize $S$ by $\mathbf r(\theta, z) = \langle {R}\cos\theta, {R}\sin\theta, z \rangle$; the {orient} normal element is $\mathbf N = {'-' if s == -1 else ''}\langle {R}\cos\theta, {R}\sin\theta, 0 \rangle$.",
            rf"Then $\Phi(c) = \int_0^{{{H}}} \int_0^{{2\pi}} ({dot_c_tex})\,d\theta\,dz = {tex(s * sp.pi * R**2 * H * (c_sym + b))}$.",
            rf"Setting $\Phi(c) = {tex(phi0)}$ gives ${tex(c_sym + b)} = {c_true + b}$, so $c = {tex(ans)}$.",
        ]

        def check():
            def flux_at(cv):
                return _num_surface_flux(
                    lambda px, py, pz: (cv * px, b * py, d * pz),
                    lambda th, zv: (R * math.cos(th), R * math.sin(th), zv),
                    0.0, 2.0 * math.pi, 0.0, float(H),
                    sign=s,
                )
            f0, f1 = flux_at(0.0), flux_at(1.0)
            return (float(sp.N(phi0)) - f0) / (f1 - f0)

    return Q(
        stem=stem,
        answer=ans,
        distractors=dist,
        solution=sol,
        idea="Express the flux as a linear function of the unknown parameter $c$, then solve the resulting algebraic equation.",
        hints=[
            "Set up and evaluate the flux integral in terms of the unknown constant $c$.",
            "Equate your expression to the given flux value and solve for $c$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 11. Level 4 | equivalent | conceptual
# ---------------------------------------------------------------------------
@family("surf_flux.equivalent_setup", ["surface-flux"], 4, "equivalent", 120,
        "Equivalent double integral for a surface $y = g(x, z)$ or $x = g(y, z)$")
@_distinct_options
def equivalent_setup(rng):
    x, y, z = sp.symbols("x y z")
    while True:
        axis = rng.choice(["y", "x"])
        a, b = nz(rng, -3, 3), nz(rng, -3, 3)
        p1, p2, p3 = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        L, H = rng.randint(1, 3), rng.randint(1, 3)
        s = rng.choice([1, -1])

        if axis == "y":
            g = a * x**2 + b * z
            gx, gz = sp.diff(g, x), sp.diff(g, z)
            F_expr = [sp.Integer(p1), p2 * y, p3 * x]
            # True normal for s*(+y): s * <-gx, 1, -gz>
            N0 = [-s * gx, sp.Integer(s), -s * gz]
            N1 = [s * gx, sp.Integer(-s), s * gz]          # opposite orientation
            N2 = [s * gx, sp.Integer(s), s * gz]           # wrong signs on partials
            N3 = [-s * gz, sp.Integer(s), -s * gx]         # swapped gx and gz
            N4 = [-s * gx, sp.Integer(s), s * gz]          # wrong sign on gz only
            F_sub = [p1, p2 * g, p3 * x]
            u_sym, v_sym = x, z
            d_str = r"dx\,dz"
            # r(u, v) = (u, a*u^2 + b*v, v) => r_u x r_v = (2au, -1, b), points in -y!
            r_fn = lambda u, v: (u, a * u * u + b * v, v)
            F_fn = lambda px, py, pz: (float(p1), p2 * py, p3 * px)
            flux_sign = -s
        else:
            g = a * y**2 + b * z
            gy, gz = sp.diff(g, y), sp.diff(g, z)
            F_expr = [p1 * x, sp.Integer(p2), p3 * y]
            # True normal for s*(+x): s * <1, -gy, -gz>
            N0 = [sp.Integer(s), -s * gy, -s * gz]
            N1 = [sp.Integer(-s), s * gy, s * gz]          # opposite orientation
            N2 = [sp.Integer(s), s * gy, s * gz]           # wrong signs on partials
            N3 = [sp.Integer(s), -s * gz, -s * gy]         # swapped gy and gz
            N4 = [sp.Integer(s), -s * gy, s * gz]          # wrong sign on gz only
            F_sub = [p1 * g, p2, p3 * y]
            u_sym, v_sym = y, z
            d_str = r"dy\,dz"
            # r(u, v) = (a*u^2 + b*v, u, v) => r_u x r_v = (1, -2au, -b), points in +x!
            r_fn = lambda u, v: (a * u * u + b * v, u, v)
            F_fn = lambda px, py, pz: (p1 * px, float(p2), p3 * py)
            flux_sign = s

        exprs = [sp.expand(sum(F_sub[k] * Nk[k] for k in range(3))) for Nk in (N0, N1, N2, N3, N4)]
        fns = [sp.lambdify((u_sym, v_sym), ex, "math") for ex in exprs]
        vals = [_gl_quad2d(fn, 0.0, float(L), 0.0, float(H)) for fn in fns]
        opts = [rf"$\int_0^{{{H}}} \int_0^{{{L}}} \left({tex(ex)}\right)\,{d_str}$" for ex in exprs]
        if (all(abs(vals[i] - vals[j]) > 1e-2 for i in range(5) for j in range(i))
                and len(set(opts)) == 5):
            break

    dir_word = ("positive" if s == 1 else "negative") + f" ${axis}$-direction"
    if axis == "y":
        surf_str = rf"$y = {tex(g)}$ for $0 \le x \le {L}$, $0 \le z \le {H}$"
        norm_rule = r"For $y = g(x, z)$, the normal in the positive $y$-direction is $\mathbf N = \langle -g_x, 1, -g_z \rangle$."
    else:
        surf_str = rf"$x = {tex(g)}$ for $0 \le y \le {L}$, $0 \le z \le {H}$"
        norm_rule = r"For $x = g(y, z)$, the normal in the positive $x$-direction is $\mathbf N = \langle 1, -g_y, -g_z \rangle$."

    def check():
        true_flux = _num_surface_flux(F_fn, r_fn, 0.0, float(L), 0.0, float(H), sign=flux_sign)
        return [abs(_gl_quad2d(fn, 0.0, float(L), 0.0, float(H)) - true_flux) < 1e-6 for fn in fns]

    return Q(
        stem=(rf"Let $S$ be the surface {surf_str}, oriented with unit normal $\mathbf n$ pointing "
              rf"in the {dir_word}, and let $\mathbf F = {vec(F_expr)}$. "
              rf"Which double integral equals the flux $\iint_S \mathbf F \cdot \mathbf n\,dS$?"),
        answer=opts[0],
        distractors=[
            (opts[1], "orientation", f"This uses the opposite orientation along the ${axis}$-axis."),
            (opts[2], "sign", "This uses the wrong signs on the partial-derivative components of the normal vector."),
            (opts[3], "formula", "This places the two partial derivatives in the wrong components of the normal vector."),
            (opts[4], "sign", "This reverses the sign of the $z$-component of the normal vector."),
        ],
        solution=[
            norm_rule,
            rf"Adjusting for the {dir_word} gives $\mathbf N = {vec(N0)}$.",
            rf"Substituting ${axis} = {tex(g)}$ into $\mathbf F$ yields $\mathbf F \cdot \mathbf N = {tex(exprs[0])}$, so the flux equals {opts[0]}.",
        ],
        idea=r"For a graph $y = g(x, z)$ or $x = g(y, z)$, put $\pm 1$ in the dependent variable's component and put the negated partials in the other two slots.",
        hints=[
            rf"Rewrite the surface as ${axis} - g = 0$ and take its gradient to get a normal vector with $\pm 1$ in the ${axis}$-component.",
            rf"Match the sign of the ${axis}$-component to the {dir_word}, substitute ${axis} = {tex(g)}$ into $\mathbf F$, and take $\mathbf F \cdot \mathbf N$.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 12. Level 4 | multi-topic | computational
# ---------------------------------------------------------------------------
@family("surf_flux.hemisphere_cap_open", ["surface-flux"], 4, "multi-topic", 150,
        "Flux of a nonlinear field through an open hemisphere")
@_distinct_options
def hemisphere_cap_open(rng):
    x, y, z = sp.symbols("x y z")
    while True:
        sigma = rng.choice([1, -1])  # +1 upper (z >= 0), -1 lower (z <= 0)
        s = rng.choice([1, -1])      # +1 outward, -1 inward
        R = rng.randint(2, 3)
        a = nz(rng, -3, 3)
        c = nz(rng, -3, 3)
        d = nz(rng, -3, 3)
        # F = <a x, a y, c z^2 + d>
        # Outward flux: (4/3)*pi*a*R^3 + sigma*(1/2)*pi*c*R^4 + sigma*pi*d*R^2
        term_xy = sp.Rational(4 * a * R**3, 3) * sp.pi
        term_z2 = sigma * sp.Rational(c * R**4, 2) * sp.pi
        term_d = sigma * sp.Integer(d * R**2) * sp.pi
        ans = sp.simplify(s * (term_xy + term_z2 + term_d))
        wrong = [
            -ans,
            sp.simplify(s * (term_xy + term_z2)),
            sp.simplify(ans / R),
            sp.simplify(s * (term_xy - term_z2 - term_d)),
        ]
        if ans != 0 and len({sp.expand(w) for w in [ans, *wrong]}) == 5:
            break

    hemi = "upper" if sigma == 1 else "lower"
    z_cond = r"z \ge 0" if sigma == 1 else r"z \le 0"
    orient = "outward (away from the origin)" if s == 1 else "inward (toward the origin)"
    ph0, ph1 = (0.0, math.pi / 2.0) if sigma == 1 else (math.pi / 2.0, math.pi)
    ph_bounds_tex = r"0 \le \varphi \le \pi/2" if sigma == 1 else r"\pi/2 \le \varphi \le \pi"
    F_expr = [a * x, a * y, c * z**2 + d]

    def check():
        return _num_surface_flux(
            lambda px, py, pz: (a * px, a * py, c * pz * pz + d),
            lambda ph, th: (R * math.sin(ph) * math.cos(th),
                            R * math.sin(ph) * math.sin(th),
                            R * math.cos(ph)),
            ph0, ph1, 0.0, 2.0 * math.pi,
            sign=s,
        )

    ph_s = sp.Symbol("varphi")
    dot_sph_tex = tex(s * (a * R**3 * sp.sin(ph_s)**3
                           + c * R**4 * sp.cos(ph_s)**3 * sp.sin(ph_s)
                           + d * R**2 * sp.cos(ph_s) * sp.sin(ph_s)))

    return Q(
        stem=(rf"Compute the flux $\iint_S \mathbf F \cdot \mathbf n\,dS$ of "
              rf"$\mathbf F = {vec(F_expr)}$ across the {hemi} hemisphere $S$: "
              rf"$x^2 + y^2 + z^2 = {R**2}$, ${z_cond}$, oriented {orient}."),
        answer=ans,
        distractors=[
            (wrong[0], "orientation", "This uses the opposite normal orientation on the hemisphere."),
            (wrong[1], "region", "This omits the contribution of the constant $z$-term (equivalent to forgetting the missing flat disk cap)."),
            (wrong[2], "coordinates", r"This uses $R\sin\varphi$ instead of $R^2\sin\varphi$ in the spherical area element."),
            (wrong[3], "region", r"This integrates $\varphi$ over the opposite hemisphere, flipping the sign of the $z$-terms."),
        ],
        solution=[
            rf"Use spherical coordinates with $\rho = {R}$, ${ph_bounds_tex}$, and $0 \le \theta \le 2\pi$. The {orient} normal element is $\mathbf N = {'-' if s == -1 else ''}{R**2}\sin\varphi\langle \sin\varphi\cos\theta, \sin\varphi\sin\theta, \cos\varphi \rangle$.",
            rf"Dotting with $\mathbf F$ gives $\mathbf F \cdot \mathbf N = {dot_sph_tex}$.",
            rf"Using $\int \sin^3\varphi\,d\varphi = \frac23$, $\int \cos^3\varphi\sin\varphi\,d\varphi = {tex(sp.Rational(sigma, 4))}$, and $\int \cos\varphi\sin\varphi\,d\varphi = {tex(sp.Rational(sigma, 2))}$ over ${ph_bounds_tex}$ and multiplying by $2\pi$ gives ${tex(ans)}$.",
        ],
        idea=r"On a sphere of radius $R$, spherical parametrization turns $\mathbf F \cdot \mathbf N\,d\varphi\,d\theta$ into elementary powers of $\sin\varphi$ and $\cos\varphi$.",
        hints=[
            rf"Parametrize the {hemi} hemisphere with spherical angles $(\varphi, \theta)$ over ${ph_bounds_tex}$ and $0 \le \theta \le 2\pi$.",
            r"Compute $\mathbf F \cdot (\mathbf t_\varphi \times \mathbf t_\theta)$ (flipping the sign if oriented inward) and integrate term by term.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 13. Level 4 | missing-info | conceptual
# ---------------------------------------------------------------------------
@family("surf_flux.missing_orientation", ["surface-flux"], 4, "missing-info", 90,
        "Determining whether omitted data prevents finding the flux")
@_distinct_options
def missing_orientation(rng):
    x, y, z = sp.symbols("x y z")
    OPT_ZERO = "Enough information is given: the flux is uniquely determined and equals $0$."
    OPT_NONZERO = "Enough information is given: the flux is uniquely determined and nonzero."
    OPT_ORIENT = "Not enough information: only the magnitude is determined, because the orientation of $S$ is missing."
    OPT_SIZE = "Not enough information: the magnitude of the flux depends on the unspecified positive dimension of $S$."
    OPT_UNDEF = r"The flux integral is undefined because $\mathbf F$ has a singularity on $S$."

    scenario = rng.choice(["orient_needed", "orient_zero", "radius_indep", "radius_needed", "height_needed"])
    R = rng.randint(2, 6)
    H = rng.randint(2, 4)
    a, b, c = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -4, 4)
    while a + b == 0 or 2 * a + b == 0 or a + b + c == 0:
        a, b, c = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -4, 4)

    if scenario == "orient_needed":
        stem = (rf"A problem asks for $\iint_S \mathbf F \cdot \mathbf n\,dS$ where "
                rf"$\mathbf F = {vec([a * x, a * y, b * z])}$ and $S$ is the sphere "
                rf"$x^2 + y^2 + z^2 = {R**2}$, but the problem forgets to state whether $S$ is oriented outward or inward. "
                rf"Which statement is correct?")
        ans_opt = OPT_ORIENT
        F_fn = lambda px, py, pz: (a * px, a * py, b * pz)
        make_r = lambda d: (lambda ph, th: (d * math.sin(ph) * math.cos(th),
                                            d * math.sin(ph) * math.sin(th),
                                            d * math.cos(ph)), 0.0, math.pi, 0.0, 2.0 * math.pi)
        orient_given, orient_sign, dim_vals = False, 1, [float(R)]
        sol = [
            rf"Here $\nabla \cdot \mathbf F = {2 * a + b} \ne 0$, so the outward flux through the sphere is ${tex(sp.Rational(4, 3) * (2 * a + b) * R**3 * sp.pi)} \ne 0$.",
            "Reversing the orientation negates this nonzero flux, so the sign cannot be determined without an orientation.",
            ans_opt,
        ]
    elif scenario == "orient_zero":
        sub = rng.choice(["sphere", "cylinder"])
        if sub == "sphere":
            stem = (rf"A problem asks for $\iint_S \mathbf F \cdot \mathbf n\,dS$ where "
                    rf"$\mathbf F = {vec([-a * y, a * x, sp.Integer(0)])}$ and $S$ is the sphere "
                    rf"$x^2 + y^2 + z^2 = {R**2}$, but the problem forgets to state whether $S$ is oriented outward or inward. "
                    rf"Which statement is correct?")
            make_r = lambda d: (lambda ph, th: (d * math.sin(ph) * math.cos(th),
                                                d * math.sin(ph) * math.sin(th),
                                                d * math.cos(ph)), 0.0, math.pi, 0.0, 2.0 * math.pi)
            dim_vals = [float(R)]
            sol_step = r"At every point of the sphere, $\mathbf F \cdot \mathbf r = -axy + axy = 0$, so $\mathbf F$ is tangent to $S$."
        else:
            stem = (rf"A problem asks for $\iint_S \mathbf F \cdot \mathbf n\,dS$ where "
                    rf"$\mathbf F = {vec([-a * y, a * x, sp.Integer(0)])}$ and $S$ is the lateral cylinder "
                    rf"$x^2 + y^2 = {R**2}$, $0 \le z \le {H}$, but the problem forgets to state whether $S$ is oriented outward or inward. "
                    rf"Which statement is correct?")
            make_r = lambda d: (lambda th, zv: (d * math.cos(th), d * math.sin(th), zv),
                                0.0, 2.0 * math.pi, 0.0, float(H))
            dim_vals = [float(R)]
            sol_step = r"At every point of the cylinder, $\mathbf F$ is perpendicular to the radial normal $\langle x, y, 0 \rangle$, so $\mathbf F \cdot \mathbf n = 0$."
        ans_opt = OPT_ZERO
        F_fn = lambda px, py, pz: (-a * py, a * px, 0.0)
        orient_given, orient_sign = False, 1
        sol = [
            sol_step,
            r"Therefore $\iint_S \mathbf F \cdot \mathbf n\,dS = 0$ for both orientations, so the missing orientation does not affect the answer.",
            ans_opt,
        ]
    elif scenario == "radius_indep":
        F_str = _fmt_radial(c, 3)
        stem = (rf"A problem asks for $\iint_S \mathbf F \cdot \mathbf n\,dS$ where "
                rf"$\mathbf F(x, y, z) = {F_str}$ and $S$ is the outward-oriented sphere "
                rf"$x^2 + y^2 + z^2 = R^2$ of unspecified positive radius $R > 0$. "
                rf"Which statement is correct?")
        ans_opt = OPT_NONZERO

        def F_fn(px, py, pz):
            rho = math.sqrt(px * px + py * py + pz * pz)
            fac = c / (rho**3)
            return (fac * px, fac * py, fac * pz)

        make_r = lambda d: (lambda ph, th: (d * math.sin(ph) * math.cos(th),
                                            d * math.sin(ph) * math.sin(th),
                                            d * math.cos(ph)), 0.0, math.pi, 0.0, 2.0 * math.pi)
        orient_given, orient_sign, dim_vals = True, 1, [1.0, 2.0]
        sol = [
            rf"On the sphere $\|\mathbf r\| = R > 0$, $\mathbf F$ is smooth everywhere and $\mathbf F \cdot \mathbf n = \frac{{{c}}}{{R^2}}$.",
            rf"Multiplying by the sphere's area $4\pi R^2$ gives flux $= 4\pi({c}) = {4 * c}\pi \ne 0$, which does not depend on $R$.",
            ans_opt,
        ]
    elif scenario == "radius_needed":
        p_exp = rng.choice([0, 1, 2])
        F_str = _fmt_radial(c, p_exp)
        stem = (rf"A problem asks for $\iint_S \mathbf F \cdot \mathbf n\,dS$ where "
                rf"$\mathbf F(x, y, z) = {F_str}$ and $S$ is the outward-oriented sphere "
                rf"$x^2 + y^2 + z^2 = R^2$ of unspecified positive radius $R > 0$. "
                rf"Which statement is correct?")
        ans_opt = OPT_SIZE

        def F_fn(px, py, pz):
            rho = math.sqrt(px * px + py * py + pz * pz)
            fac = c / (rho**p_exp)
            return (fac * px, fac * py, fac * pz)

        make_r = lambda d: (lambda ph, th: (d * math.sin(ph) * math.cos(th),
                                            d * math.sin(ph) * math.sin(th),
                                            d * math.cos(ph)), 0.0, math.pi, 0.0, 2.0 * math.pi)
        orient_given, orient_sign, dim_vals = True, 1, [1.0, 2.0]
        sol = [
            rf"On the sphere $\|\mathbf r\| = R > 0$, the outward flux is ${tex(4 * c * sp.pi * sp.Symbol('R')**(3 - p_exp))}$.",
            rf"Because the exponent $3 - {p_exp} = {3 - p_exp} \ne 0$, the flux magnitude changes with $R$.",
            ans_opt,
        ]
    else:
        stem = (rf"A problem asks for $\iint_S \mathbf F \cdot \mathbf n\,dS$ where "
                rf"$\mathbf F = {vec([a * x, b * y, c * z])}$ and $S$ is the outward-oriented lateral cylinder "
                rf"$x^2 + y^2 = {R**2}$, $0 \le z \le H$, of unspecified positive height $H > 0$. "
                rf"Which statement is correct?")
        ans_opt = OPT_SIZE
        F_fn = lambda px, py, pz: (a * px, b * py, c * pz)
        make_r = lambda d: (lambda th, zv: (R * math.cos(th), R * math.sin(th), zv),
                            0.0, 2.0 * math.pi, 0.0, d)
        orient_given, orient_sign, dim_vals = True, 1, [1.0, 2.0]
        sol = [
            rf"On the lateral cylinder, the outward flux equals $\pi({a + b})({R**2}) H = {(a + b) * R**2}\pi H$.",
            rf"Since ${(a + b) * R**2} \ne 0$, the magnitude of the flux is proportional to the missing height $H$.",
            ans_opt,
        ]

    all_opts = [OPT_ZERO, OPT_NONZERO, OPT_ORIENT, OPT_SIZE, OPT_UNDEF]
    opts = [ans_opt] + [o for o in all_opts if o != ans_opt]
    reasons = {
        OPT_ZERO: ("concept", "The flux is not zero across the allowed choices of the missing data."),
        OPT_NONZERO: ("concept", "The flux is either zero or changes depending on the omitted specification."),
        OPT_ORIENT: ("orientation", "Either the orientation is already specified, or the flux is $0$ for both orientations."),
        OPT_SIZE: ("region", "Either all geometric dimensions are specified, or the missing dimension cancels out of the flux."),
        OPT_UNDEF: ("concept", "The vector field is smooth and finite at every point of the surface $S$."),
    }

    def check():
        signs = [orient_sign] if orient_given else [1, -1]
        has_sing = False
        vals_by_dim = []
        for d in dim_vals:
            r_fn, u0, u1, v0, v1 = make_r(d)
            for tu in (0.15, 0.5, 0.85):
                for tv in (0.15, 0.5, 0.85):
                    u = u0 + tu * (u1 - u0)
                    v = v0 + tv * (v1 - v0)
                    try:
                        fx, fy, fz = F_fn(*r_fn(u, v))
                        if not all(math.isfinite(val) for val in (fx, fy, fz)):
                            has_sing = True
                    except ZeroDivisionError:
                        has_sing = True
            if not has_sing:
                vals_by_dim.append([_num_surface_flux(F_fn, r_fn, u0, u1, v0, v1, sign=sg) for sg in signs])
        if has_sing:
            truth = {OPT_ZERO: False, OPT_NONZERO: False, OPT_ORIENT: False, OPT_SIZE: False, OPT_UNDEF: True}
        else:
            all_vals = [v for row in vals_by_dim for v in row]
            all_zero = all(abs(v) < 1e-6 for v in all_vals)
            all_same = all(abs(v - all_vals[0]) < 1e-6 for v in all_vals)
            size_varies = (len(vals_by_dim) > 1) and (abs(abs(vals_by_dim[0][0]) - abs(vals_by_dim[1][0])) > 1e-4)
            orient_only = (not orient_given) and (not size_varies) and (not all_zero) and (max(all_vals) - min(all_vals) > 1e-4)
            truth = {
                OPT_ZERO: all_zero,
                OPT_NONZERO: (not all_zero) and all_same,
                OPT_ORIENT: orient_only,
                OPT_SIZE: size_varies,
                OPT_UNDEF: False,
            }
        return [truth[o] for o in opts]

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(o, reasons[o][0], reasons[o][1]) for o in opts[1:]],
        solution=sol,
        idea="Compute the flux symbolically in terms of any missing parameter or orientation sign to see whether it cancels out or remains undetermined.",
        hints=[
            r"Try evaluating $\mathbf F \cdot \mathbf n$ on $S$ while keeping any unspecified parameter or orientation sign as a symbol.",
            "Check whether the resulting flux is $0$, independent of the missing parameter, or genuinely dependent on it.",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 14. Level 5 | unfamiliar | computational
# ---------------------------------------------------------------------------
@family("surf_flux.dome_constant_flux", ["surface-flux"], 5, "unfamiliar", 180,
        "Flux of a constant field through a bumpy dome with flat boundary")
@_distinct_options
def dome_constant_flux(rng):
    x, y = sp.symbols("x y")
    while True:
        variant = rng.choice(["disk", "rect"])
        f0, g0, h0 = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -4, 4)
        s = rng.choice([1, -1])
        if variant == "disk":
            R = rng.randint(2, 6)
            a, b = nz(rng, -2, 2), rng.randint(1, 3)
            ans = sp.Integer(s * h0 * R**2) * sp.pi
            wrong = [
                -ans,
                sp.Integer(s * (f0 + g0 + h0) * R**2) * sp.pi,
                2 * ans,
                sp.Integer(0),
            ]
        else:
            L, W = rng.randint(2, 4), rng.randint(2, 4)
            k = rng.randint(1, 3)
            ans = sp.Integer(s * h0 * L * W)
            wrong = [
                -ans,
                sp.Integer(s * (f0 + g0 + h0) * L * W),
                2 * ans,
                sp.Integer(0),
            ]
        if len({sp.expand(w) for w in [ans, *wrong]}) == 5:
            break

    orient = "upward" if s == 1 else "downward"
    if variant == "disk":
        bump = 1 + a * x + b * y**2
        surf_str = rf"$z = ({R**2} - x^2 - y^2)({tex(bump)})$ over the disk $D$: $x^2 + y^2 \le {R**2}$"
        base_desc = rf"the disk $D$ of radius ${R}$ has area $\pi({R})^2 = {R**2}\pi$"
        dist = [
            (wrong[0], "orientation", "This uses the opposite vertical orientation for the normal vector."),
            (wrong[1], "concept", r"This adds all three components of $\mathbf F$ instead of recognizing that the horizontal terms integrate to $0$."),
            (wrong[2], "formula", r"This multiplies by $2\pi R^2$ instead of the flat base disk area $\pi R^2$."),
            (wrong[3], "theorem", r"This assumes the flux is $0$ because $\nabla \cdot \mathbf F = 0$, forgetting that $S$ is an open surface."),
        ]

        def check():
            return _num_surface_flux(
                lambda px, py, pz: (float(f0), float(g0), float(h0)),
                lambda rv, th: (rv * math.cos(th), rv * math.sin(th),
                                (R**2 - rv * rv) * (1.0 + a * rv * math.cos(th) + b * rv * rv * math.sin(th)**2)),
                0.0, float(R), 0.0, 2.0 * math.pi,
                sign=s,
            )
    else:
        k_str = "" if k == 1 else str(k)
        surf_str = rf"$z = {k_str}x({L} - x)y({W} - y)$ over the rectangle $D = [0, {L}] \times [0, {W}]$"
        base_desc = rf"the rectangle $D$ has area ${L} \cdot {W} = {L * W}$"
        dist = [
            (wrong[0], "orientation", "This uses the opposite vertical orientation for the normal vector."),
            (wrong[1], "concept", r"This adds all three components of $\mathbf F$ instead of recognizing that the horizontal terms integrate to $0$."),
            (wrong[2], "region", "This doubles the area of the base rectangle $D$."),
            (wrong[3], "theorem", r"This assumes the flux is $0$ because $\nabla \cdot \mathbf F = 0$, forgetting that $S$ is an open surface."),
        ]

        def check():
            return _num_surface_flux(
                lambda px, py, pz: (float(f0), float(g0), float(h0)),
                lambda u, v: (u, v, k * u * (L - u) * v * (W - v)),
                0.0, float(L), 0.0, float(W),
                sign=s,
            )

    zx_s, zy_s = sp.symbols("z_x z_y")
    integrand_dome = sp.expand(s * (-f0 * zx_s - g0 * zy_s + h0))

    return Q(
        stem=(rf"Compute the flux $\iint_S \mathbf F \cdot \mathbf n\,dS$ of the constant vector field "
              rf"$\mathbf F = {vec([f0, g0, h0])}$ across the surface $S$: {surf_str}, oriented {orient}."),
        answer=ans,
        distractors=dist,
        solution=[
            rf"Write the flux over $D$ as $\iint_D ({tex(integrand_dome)})\,dA$.",
            r"Because $z = 0$ everywhere along the boundary $\partial D$, the Fundamental Theorem of Calculus (or Green's theorem) gives $\iint_D z_x\,dA = 0$ and $\iint_D z_y\,dA = 0$.",
            rf"Only the constant term survives: since {base_desc}, the flux is ${s * h0} \cdot \text{{Area}}(D) = {tex(ans)}$.",
        ],
        idea="When a graph $z = g(x, y)$ vanishes on the boundary of $D$, the flux of a constant vector field through it depends only on $h_0$ and the base area of $D$.",
        hints=[
            r"Write $\iint_S \mathbf F \cdot \mathbf n\,dS = \pm\iint_D (-f_0 z_x - g_0 z_y + h_0)\,dA$ without expanding $z_x$ and $z_y$.",
            r"Check the value of $z$ on the boundary of $D$: what are $\iint_D z_x\,dA$ and $\iint_D z_y\,dA$?",
        ],
        check=check,
    )


# ---------------------------------------------------------------------------
# 15. Level 5 | counterexample | conceptual
# ---------------------------------------------------------------------------
@family("surf_flux.counterexample_flux", ["surface-flux"], 5, "counterexample", 120,
        "Counterexamples to false claims about surface flux")
@_distinct_options
def counterexample_flux(rng):
    x, y, z = sp.symbols("x y z")
    claim_type = rng.choice(["zero_implies_tangent", "div_zero_open", "const_mag_sphere"])
    R = rng.randint(2, 6)

    if claim_type == "zero_implies_tangent":
        a = nz(rng, -4, 4)
        good_choice = rng.choice([
            ([sp.Integer(a), sp.Integer(0), sp.Integer(0)], lambda px, py, pz: (float(a), 0.0, 0.0)),
            ([sp.Integer(0), sp.Integer(a), sp.Integer(0)], lambda px, py, pz: (0.0, float(a), 0.0)),
            ([sp.Integer(0), sp.Integer(0), sp.Integer(a)], lambda px, py, pz: (0.0, 0.0, float(a))),
            ([a * z, sp.Integer(0), sp.Integer(0)], lambda px, py, pz: (a * pz, 0.0, 0.0)),
        ])
        items = [
            good_choice,
            ([-a * y, a * x, sp.Integer(0)], lambda px, py, pz: (-a * py, a * px, 0.0)),
            ([a * x, a * y, a * z], lambda px, py, pz: (a * px, a * py, a * pz)),
            ([sp.Integer(0), -a * z, a * y], lambda px, py, pz: (0.0, -a * pz, a * py)),
            ([a * x, sp.Integer(0), sp.Integer(0)], lambda px, py, pz: (a * px, 0.0, 0.0)),
        ]
        opts = [rf"$\mathbf F = {vec(it[0])}$" for it in items]
        r_sph = lambda ph, th: (R * math.sin(ph) * math.cos(th),
                                R * math.sin(ph) * math.sin(th),
                                R * math.cos(ph))
        sample_pts = [r_sph(ph, th) for ph in (0.3, 1.0, 1.5, 2.2) for th in (0.2, 1.1, 2.3, 3.8, 5.1)]

        def check():
            out = []
            for _, fn in items:
                fl = _num_surface_flux(fn, r_sph, 0.0, math.pi, 0.0, 2.0 * math.pi, sign=1)
                max_dot = max(abs(fn(px, py, pz)[0] * px + fn(px, py, pz)[1] * py + fn(px, py, pz)[2] * pz) / R
                              for px, py, pz in sample_pts)
                out.append(bool(abs(fl) < 1e-6 and max_dot > 1e-3))
            return out

        return Q(
            stem=(rf"Consider the false claim: *If a smooth vector field $\mathbf F$ has zero flux "
                  rf"$\iint_S \mathbf F \cdot \mathbf n\,dS = 0$ through the outward-oriented sphere "
                  rf"$S$: $x^2 + y^2 + z^2 = {R**2}$, then $\mathbf F \cdot \mathbf n = 0$ at every point of $S$.* "
                  rf"Which vector field is a counterexample to this claim?"),
            answer=opts[0],
            distractors=[
                (opts[1], "concept", r"Here $\mathbf F \cdot \mathbf n = 0$ everywhere on $S$, so both the hypothesis and the conclusion hold."),
                (opts[2], "concept", rf"Here the flux is ${tex(4 * a * R**3 * sp.pi)} \ne 0$, so this field does not satisfy the hypothesis."),
                (opts[3], "concept", r"Here $\mathbf F \cdot \mathbf n = 0$ everywhere on $S$, so it does not contradict the conclusion."),
                (opts[4], "concept", rf"Here the flux is ${tex(sp.Rational(4 * a * R**3, 3) * sp.pi)} \ne 0$, so this field does not satisfy the hypothesis."),
            ],
            solution=[
                r"A counterexample must have total flux $0$ through $S$ while having $\mathbf F \cdot \mathbf n \ne 0$ at some points of $S$.",
                rf"For {opts[0]}, positive flux on one side of the sphere cancels negative flux on the opposite side, so the total flux is $0$, yet $\mathbf F \cdot \mathbf n$ is not identically $0$.",
                rf"Therefore {opts[0]} is the counterexample.",
            ],
            idea="Zero total flux only means positive and negative normal flow cancel over the whole surface, not that the normal component vanishes at every point.",
            hints=[
                r"A counterexample must satisfy the hypothesis ($\iint_S \mathbf F \cdot \mathbf n\,dS = 0$) and violate the conclusion ($\mathbf F \cdot \mathbf n \not\equiv 0$ on $S$).",
                "Eliminate fields whose flux is nonzero and fields that are tangent to the sphere everywhere.",
            ],
            check=check,
        )

    elif claim_type == "div_zero_open":
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        while a + b + c == 0:
            a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        surf_choice = rng.choice(["disk", "hemisphere"])
        if surf_choice == "disk":
            surf_desc = rf"the upward-oriented disk $S$: $x^2 + y^2 \le {R**2}$, $z = 0$"
            r_fn = lambda rv, th: (rv * math.cos(th), rv * math.sin(th), 0.0)
            bounds = (0.0, float(R), 0.0, 2.0 * math.pi)
        else:
            surf_desc = rf"the upward-oriented upper hemisphere $S$: $z = \sqrt{{{R**2} - x^2 - y^2}}$"
            r_fn = lambda ph, th: (R * math.sin(ph) * math.cos(th),
                                   R * math.sin(ph) * math.sin(th),
                                   R * math.cos(ph))
            bounds = (0.0, math.pi / 2.0, 0.0, 2.0 * math.pi)

        items = [
            ([a * y, b * x, sp.Integer(c)], lambda px, py, pz: (a * py, b * px, float(c))),
            ([a * x, b * y, c * z], lambda px, py, pz: (a * px, b * py, c * pz)),
            ([-a * y, a * x, sp.Integer(0)], lambda px, py, pz: (-a * py, a * px, 0.0)),
            ([sp.Integer(a), sp.Integer(b), sp.Integer(0)], lambda px, py, pz: (float(a), float(b), 0.0)),
            ([sp.Integer(0), sp.Integer(0), c * z], lambda px, py, pz: (0.0, 0.0, c * pz)),
        ]
        opts = [rf"$\mathbf F = {vec(it[0])}$" for it in items]

        def check():
            u0, u1, v0, v1 = bounds
            out = []
            for sym_vec, fn in items:
                div_expr = sp.simplify(sp.diff(sym_vec[0], x) + sp.diff(sym_vec[1], y) + sp.diff(sym_vec[2], z))
                fl = _num_surface_flux(fn, r_fn, u0, u1, v0, v1, sign=1)
                out.append(bool(div_expr == 0 and abs(fl) > 1e-4))
            return out

        return Q(
            stem=(rf"Consider the false claim: *If a smooth vector field $\mathbf F$ satisfies "
                  rf"$\nabla \cdot \mathbf F = 0$ everywhere in space, then $\iint_S \mathbf F \cdot \mathbf n\,dS = 0$ "
                  rf"for every oriented surface $S$.* Let $S$ be {surf_desc}. "
                  rf"Which vector field is a counterexample on $S$?"),
            answer=opts[0],
            distractors=[
                (opts[1], "theorem", rf"Here $\nabla \cdot \mathbf F = {a + b + c} \ne 0$, so this field does not satisfy the hypothesis."),
                (opts[2], "concept", r"Here $\nabla \cdot \mathbf F = 0$, and the flux through $S$ is also $0$, so it is not a counterexample."),
                (opts[3], "concept", r"Here $\nabla \cdot \mathbf F = 0$, and by symmetry the flux through $S$ is also $0$."),
                (opts[4], "theorem", rf"Here $\nabla \cdot \mathbf F = {c} \ne 0$, so this field fails the hypothesis."),
            ],
            solution=[
                r"A counterexample must satisfy $\nabla \cdot \mathbf F = 0$ everywhere while having nonzero flux through the open surface $S$.",
                rf"For {opts[0]}, $\nabla \cdot \mathbf F = 0 + 0 + 0 = 0$, while its upward flux through $S$ is ${tex(c * R**2 * sp.pi)} \ne 0$.",
                rf"Therefore {opts[0]} is the counterexample.",
            ],
            idea=r"Zero divergence forces zero flux only across closed surfaces (by the Divergence Theorem); an open surface can still have nonzero flux.",
            hints=[
                r"First compute $\nabla \cdot \mathbf F = f_x + g_y + h_z$ for each option and discard any field with nonzero divergence.",
                r"Among the divergence-free fields, find the one with nonzero upward flux across $S$.",
            ],
            check=check,
        )

    else:
        c = rng.randint(1, 4)
        axis_vec = rng.choice([
            ([sp.Integer(c), sp.Integer(0), sp.Integer(0)], lambda px, py, pz: (float(c), 0.0, 0.0)),
            ([sp.Integer(0), sp.Integer(c), sp.Integer(0)], lambda px, py, pz: (0.0, float(c), 0.0)),
            ([sp.Integer(0), sp.Integer(0), sp.Integer(c)], lambda px, py, pz: (0.0, 0.0, float(c))),
        ])
        q_ratio = sp.Rational(c, R)
        items = [
            axis_vec,
            ([q_ratio * x, q_ratio * y, q_ratio * z],
             lambda px, py, pz: (c * px / R, c * py / R, c * pz / R)),
            ([c * x, c * y, c * z],
             lambda px, py, pz: (c * px, c * py, c * pz)),
            ([c * x, sp.Integer(0), sp.Integer(0)],
             lambda px, py, pz: (c * px, 0.0, 0.0)),
            ([-q_ratio * y, q_ratio * x, sp.Integer(0)],
             lambda px, py, pz: (-c * py / R, c * px / R, 0.0)),
        ]
        opts = [rf"$\mathbf F = {vec(it[0])}$" for it in items]
        r_sph = lambda ph, th: (R * math.sin(ph) * math.cos(th),
                                R * math.sin(ph) * math.sin(th),
                                R * math.cos(ph))
        sample_pts = [(0.0, 0.0, float(R)), (float(R), 0.0, 0.0), (0.0, float(R), 0.0),
                      r_sph(0.7, 0.5), r_sph(1.9, 2.4)]
        target_flux = 4.0 * math.pi * c * R * R

        def check():
            out = []
            for _, fn in items:
                const_mag = all(abs(math.sqrt(sum(v * v for v in fn(*pt))) - c) < 1e-6 for pt in sample_pts)
                fl = _num_surface_flux(fn, r_sph, 0.0, math.pi, 0.0, 2.0 * math.pi, sign=1)
                out.append(bool(const_mag and abs(fl - target_flux) > 1e-3))
            return out

        return Q(
            stem=(rf"Consider the false claim: *If a smooth vector field $\mathbf F$ has constant magnitude "
                  rf"$\|\mathbf F\| = {c}$ at every point of the outward-oriented sphere "
                  rf"$S$: $x^2 + y^2 + z^2 = {R**2}$, then $\iint_S \mathbf F \cdot \mathbf n\,dS = {4 * c * R**2}\pi$.* "
                  rf"Which vector field is a counterexample on $S$?"),
            answer=opts[0],
            distractors=[
                (opts[1], "concept", rf"Here $\|\mathbf F\| = {c}$ on $S$ and $\mathbf F$ points radially outward, so the flux actually equals ${4 * c * R**2}\pi$."),
                (opts[2], "concept", rf"Here $\|\mathbf F\| = {c * R} \ne {c}$ on the sphere of radius ${R}$, so the hypothesis fails."),
                (opts[3], "concept", rf"Here $\|\mathbf F\| = {tex(c * sp.Abs(x))}$ varies across the sphere, so the hypothesis fails."),
                (opts[4], "concept", rf"Here $\|\mathbf F\|$ vanishes at the poles $(0, 0, \pm {R})$, so it does not have constant magnitude on $S$."),
            ],
            solution=[
                rf"A counterexample must have $\|\mathbf F\| = {c}$ everywhere on $S$ while having flux different from ${4 * c * R**2}\pi$.",
                rf"For the constant field {opts[0]}, $\|\mathbf F\| = {c}$ at every point of $S$, yet its outward flux through the sphere is $0 \ne {4 * c * R**2}\pi$.",
                rf"Therefore {opts[0]} is the counterexample.",
            ],
            idea=r"Flux depends on the normal component $\mathbf F \cdot \mathbf n$, not just the magnitude $\|\mathbf F\|$; constant magnitude gives $\|\mathbf F\|\,\text{Area}(S)$ only when $\mathbf F$ is parallel to $\mathbf n$ everywhere.",
            hints=[
                rf"Check which candidate fields actually satisfy $\|\mathbf F\| = {c}$ at every point of the sphere $x^2 + y^2 + z^2 = {R**2}$ (including the poles).",
                r"Among fields with constant magnitude on $S$, pick one that is not aligned with the outward unit normal everywhere.",
            ],
            check=check,
        )
