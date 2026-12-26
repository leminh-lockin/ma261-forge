"""Question families for the Divergence Theorem, open/singular surfaces, and theorem selection (Briggs 3e, 17.3-17.8)."""
import math
import sympy as sp
from gen.core import Q, family, nz, tex, vec

_X, _Y, _Z, _R, _RHO = sp.symbols("x y z r rho", real=True)


def _gl_nodes_weights(n):
    """Compute n-point Gauss-Legendre nodes and weights on [-1, 1]."""
    nodes, weights = [], []
    m = (n + 1) // 2
    for i in range(1, m + 1):
        z = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(12):
            p1, p2 = 1.0, 0.0
            for j in range(1, n + 1):
                p3, p2 = p2, p1
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j
            pp = n * (z * p1 - p2) / (z * z - 1.0)
            dz = p1 / pp
            z -= dz
            if abs(dz) < 1e-15:
                break
        w = 2.0 / ((1.0 - z * z) * pp * pp)
        nodes.append(-z)
        weights.append(w)
        if i != n + 1 - i:
            nodes.append(z)
            weights.append(w)
    pairs = sorted(zip(nodes, weights))
    return [p[0] for p in pairs], [p[1] for p in pairs]


_GL_X, _GL_W = _gl_nodes_weights(16)


def _quad1d(f, a, b, panels=1):
    total = 0.0
    h = (b - a) / panels
    for p in range(panels):
        mid = a + (p + 0.5) * h
        half = 0.5 * h
        s = 0.0
        for x, w in zip(_GL_X, _GL_W):
            s += w * f(mid + half * x)
        total += half * s
    return total


def _quad2d(f, a, b, c, d, pu=1, pv=1):
    total = 0.0
    hu = (b - a) / pu
    hv = (d - c) / pv
    for i in range(pu):
        mid_u = a + (i + 0.5) * hu
        half_u = 0.5 * hu
        for j in range(pv):
            mid_v = c + (j + 0.5) * hv
            half_v = 0.5 * hv
            s = 0.0
            for xu, wu in zip(_GL_X, _GL_W):
                u = mid_u + half_u * xu
                su = 0.0
                for xv, wv in zip(_GL_X, _GL_W):
                    su += wv * f(u, mid_v + half_v * xv)
                s += wu * su
            total += half_u * half_v * s
    return total


def _co(k):
    """Integer coefficient placed before a symbol: 1 -> '', -1 -> '-'."""
    return {1: "", -1: "-"}.get(k, str(k))


def _close(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _all_distinct(vals):
    if len(vals) != 5:
        return False
    fvals = [float(sp.N(sp.sympify(v), 20)) for v in vals]
    for i in range(5):
        for j in range(i):
            if abs(fvals[i] - fvals[j]) <= 1e-6 * max(1.0, abs(fvals[i]), abs(fvals[j])):
                return False
    return True


def _flux_box(F, x0, x1, y0, y1, z0, z1, skip=None, sign=1):
    """Direct surface flux integral over the faces of [x0,x1]x[y0,y1]x[z0,z1]."""
    total = 0.0
    if skip != "x1":
        total += _quad2d(lambda y, z: F(x1, y, z)[0], y0, y1, z0, z1)
    if skip != "x0":
        total -= _quad2d(lambda y, z: F(x0, y, z)[0], y0, y1, z0, z1)
    if skip != "y1":
        total += _quad2d(lambda x, z: F(x, y1, z)[1], x0, x1, z0, z1)
    if skip != "y0":
        total -= _quad2d(lambda x, z: F(x, y0, z)[1], x0, x1, z0, z1)
    if skip != "z1":
        total += _quad2d(lambda x, y: F(x, y, z1)[2], x0, x1, y0, y1)
    if skip != "z0":
        total -= _quad2d(lambda x, y: F(x, y, z0)[2], x0, x1, y0, y1)
    return sign * total


def _flux_sphere(F, R, center=(0.0, 0.0, 0.0), sign=1, phi_min=0.0, phi_max=math.pi, panels=2):
    """Direct surface flux integral over a sphere or spherical zone."""
    cx, cy, cz = center
    r2 = float(R * R)

    def integrand(phi, theta):
        sp_ = math.sin(phi)
        cp_ = math.cos(phi)
        ct_ = math.cos(theta)
        st_ = math.sin(theta)
        nx, ny, nz_ = sp_ * ct_, sp_ * st_, cp_
        fx, fy, fz = F(cx + R * nx, cy + R * ny, cz + R * nz_)
        return (fx * nx + fy * ny + fz * nz_) * r2 * sp_

    return sign * _quad2d(integrand, phi_min, phi_max, 0.0, 2.0 * math.pi, pu=panels, pv=panels)


def _flux_disk_z(F, R, z0, sign=1, panels=1):
    """Direct surface flux integral over the disk x^2+y^2 <= R^2 in z = z0."""
    def integrand(r, theta):
        return F(r * math.cos(theta), r * math.sin(theta), z0)[2] * r

    return sign * _quad2d(integrand, 0.0, float(R), 0.0, 2.0 * math.pi, pu=panels, pv=panels)


def _flux_cyl_side(F, R, z0, z1, sign=1, panels=1):
    """Direct surface flux integral over the lateral cylinder x^2+y^2 = R^2, z0 <= z <= z1."""
    Rf = float(R)

    def integrand(z, theta):
        ct, st = math.cos(theta), math.sin(theta)
        fx, fy, _ = F(Rf * ct, Rf * st, z)
        return (fx * ct + fy * st) * Rf

    return sign * _quad2d(integrand, float(z0), float(z1), 0.0, 2.0 * math.pi, pu=panels, pv=panels)


def _flux_paraboloid(F, R, downward_open=True, sign=1, panels=1):
    """Direct surface flux over z = R^2 - r^2 (upward) or z = r^2 (downward) for r <= R."""
    R2 = float(R * R)

    def integrand(r, theta):
        ct, st = math.cos(theta), math.sin(theta)
        x, y = r * ct, r * st
        if downward_open:
            z = R2 - r * r
            fx, fy, fz = F(x, y, z)
            return (fx * 2.0 * x + fy * 2.0 * y + fz) * r
        z = r * r
        fx, fy, fz = F(x, y, z)
        return (fx * 2.0 * x + fy * 2.0 * y - fz) * r

    return sign * _quad2d(integrand, 0.0, float(R), 0.0, 2.0 * math.pi, pu=panels, pv=panels)


def _flux_cone_wall(F, R, k, sign=1, panels=1):
    """Direct surface flux over the cone z = k*r (0 <= r <= R), outward (downward) normal."""
    kf = float(k)

    def integrand(r, theta):
        ct, st = math.cos(theta), math.sin(theta)
        fx, fy, fz = F(r * ct, r * st, kf * r)
        return (fx * kf * ct + fy * kf * st - fz) * r

    return sign * _quad2d(integrand, 0.0, float(R), 0.0, 2.0 * math.pi, pu=panels, pv=panels)


def _cross_terms(rng):
    """Pick bounded divergence-free cross terms (g1(y,z), g2(x,z), g3(x,y)) with symbolic and numeric forms."""
    choices = [
        (sp.sin(_Y * _Z), sp.cos(_X * _Z), _X * _Y,
         lambda x, y, z: (math.sin(y * z), math.cos(x * z), x * y)),
        (sp.cos(_Y * _Z), _X * _Z, sp.sin(_X * _Y),
         lambda x, y, z: (math.cos(y * z), x * z, math.sin(x * y))),
        (_Y * _Z, sp.sin(_X * _Z), sp.cos(_X * _Y),
         lambda x, y, z: (y * z, math.sin(x * z), math.cos(x * y))),
    ]
    return rng.choice(choices)


# 1. Basic box flux (Level 1, divergence-theorem, compute)
@family("surf_divergence.box_flux", ["divergence-theorem", "divergence", "triple-integrals"],
        1, "compute", 90, "Outward flux through a rectangular box")
def box_flux(rng):
    while True:
        a, b, c = rng.randint(1, 3), rng.randint(1, 3), rng.randint(1, 3)
        p, q, r = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        if q + r == 0:
            continue
        g1, g2, g3, gnum = _cross_terms(rng)
        vol = a * b * c
        ans = sp.Integer(vol * (p * a + q + r))
        w0 = -ans
        w1 = sp.Rational(vol * (p * a + 2 * (q + r)), 2)
        w2 = sp.Integer(vol * (2 * p * a + q + r))
        w3 = sp.Integer(vol * (q + r))
        if ans != 0 and _all_distinct([ans, w0, w1, w2, w3]):
            break
    fx, fy, fz = p * _X**2 + g1, q * _Y + g2, r * _Z + g3
    F_num = lambda x, y, z: (p * x * x + gnum(x, y, z)[0],
                             q * y + gnum(x, y, z)[1],
                             r * z + gnum(x, y, z)[2])
    direct = _flux_box(F_num, 0.0, float(a), 0.0, float(b), 0.0, float(c), sign=1)
    div_expr = 2 * p * _X + q + r
    return Q(
        stem=(rf"Use the Divergence Theorem to find the outward flux of "
              rf"$\mathbf{{F}}(x,y,z)={vec([fx, fy, fz])}$ across the closed boundary $S$ of the box "
              rf"$D=[0,{a}]\times[0,{b}]\times[0,{c}]$, oriented outward."),
        answer=ans,
        distractors=[
            (w0, "orientation", "This negates the integral, which corresponds to an inward unit normal."),
            (w1, "calculation", rf"The factor of $2$ was dropped when differentiating ${tex(p * _X**2)}$ with respect to $x$."),
            (w2, "formula", rf"This treats $\nabla\cdot\mathbf{{F}}$ as constant and multiplies its corner value at $({a},{b},{c})$ by the volume."),
            (w3, "algebra", rf"This omits the ${tex(2 * p * _X)}$ term from the divergence."),
        ],
        solution=[
            rf"Compute the divergence: $\nabla\cdot\mathbf{{F}}={tex(div_expr)}$. The cross-variable terms differentiate to $0$.",
            rf"By the Divergence Theorem, $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS = \int_0^{{{c}}}\int_0^{{{b}}}\int_0^{{{a}}} ({tex(div_expr)})\,dx\,dy\,dz$.",
            rf"Integrating in $x$ gives $\left[{tex(p * _X**2 + (q + r) * _X)}\right]_0^{{{a}}} = {tex(p * a**2 + (q + r) * a)}$.",
            rf"The result does not depend on $y$ or $z$, so those integrals multiply it by ${b}\cdot {c} = {b * c}$, which gives the outward flux ${tex(ans)}$.",
        ],
        idea="The Divergence Theorem turns a six-face box flux integral into one triple integral of $\\nabla\\cdot\\mathbf{F}$, killing any term independent of its own component's variable.",
        hints=[
            r"Compute $\nabla\cdot\mathbf{F} = f_x + g_y + h_z$ first; notice how the cross-variable terms disappear.",
            r"Integrate $\nabla\cdot\mathbf{F}$ over $[0,a]\times[0,b]\times[0,c]$.",
        ],
        check=direct,
    )


# 2. Sphere flux with inward/outward orientation (Level 2, divergence-theorem, sign-orientation)
@family("surf_divergence.sphere_flux_orientation", ["divergence-theorem", "spherical", "surface-flux"],
        2, "sign-orientation", 110, "Inward or outward flux through a sphere")
def sphere_flux_orientation(rng):
    while True:
        R = rng.choice([1, 2, 3])
        c = nz(rng, -3, 3)
        k = nz(rng, -3, 3)
        d, e = nz(rng, -2, 2), nz(rng, -2, 2)
        inward = rng.choice([True, True, False])
        sgn = -1 if inward else 1
        phi_out = 4 * sp.pi * (sp.Rational(3 * c * R**5, 5) + k * R**3)
        ans = sp.simplify(sgn * phi_out)
        w0 = -ans
        w1 = sp.simplify(sgn * 4 * sp.pi * (c * R**3 + 3 * k * R))
        w2 = sp.simplify(sgn * (3 * c * R**2 + 3 * k) * sp.Rational(4, 3) * sp.pi * R**3)
        w3 = sp.simplify(sgn * 4 * sp.pi * (sp.Rational(c * R**5, 5) + sp.Rational(k * R**3, 3)))
        if ans != 0 and _all_distinct([ans, w0, w1, w2, w3]):
            break
    fx = c * _X**3 + k * _X + d * _Y * _Z
    fy = c * _Y**3 + k * _Y - d * _X * _Z
    fz = c * _Z**3 + k * _Z + e * _X * _Y
    F_num = lambda x, y, z: (c * x**3 + k * x + d * y * z,
                             c * y**3 + k * y - d * x * z,
                             c * z**3 + k * z + e * x * y)
    direct = _flux_sphere(F_num, R, sign=sgn, panels=2)
    orient_txt = "inward (pointing toward the origin)" if inward else "outward (pointing away from the origin)"
    sign_step = (rf"Because $S$ is oriented inward, negate the Divergence Theorem integral: "
                 rf"$\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS = -\iiint_D \nabla\cdot\mathbf{{F}}\,dV$.") if inward else (
                 r"Because $S$ is oriented outward, $\iint_S \mathbf{F}\cdot\mathbf{n}\,dS = \iiint_D \nabla\cdot\mathbf{F}\,dV$.")
    div_rho = 3 * c * _RHO**2 + 3 * k
    integrand_rho = 3 * c * _RHO**4 + 3 * k * _RHO**2
    return Q(
        stem=(rf"Find the flux $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS$ of "
              rf"$\mathbf{{F}}(x,y,z)={vec([fx, fy, fz])}$ across the closed sphere "
              rf"$S: x^2+y^2+z^2={R**2}$, oriented {orient_txt}."),
        answer=ans,
        distractors=[
            (w0, "orientation", "This uses the opposite normal orientation on the sphere."),
            (w1, "coordinates", r"This omits the spherical Jacobian factor $\rho^2$ from $dV=\rho^2\sin\varphi\,d\rho\,d\varphi\,d\theta$."),
            (w2, "formula", r"This treats $\nabla\cdot\mathbf{F}$ as constant and multiplies its value on the sphere $\rho=R$ by the ball's volume."),
            (w3, "calculation", rf"This drops the common factor of $3$ in $\nabla\cdot\mathbf{{F}}={tex(div_rho)}$."),
        ],
        solution=[
            rf"Compute the divergence: $\nabla\cdot\mathbf{{F}} = {tex(3 * c * (_X**2 + _Y**2 + _Z**2) + 3 * k)} = {tex(div_rho)}$.",
            sign_step,
            rf"Here $D$ is the enclosed ball. In spherical coordinates on $0\le\rho\le {R}$, $\iiint_D ({tex(div_rho)})\,dV = 4\pi\int_0^{{{R}}} ({tex(integrand_rho)})\,d\rho = {tex(phi_out)}$.",
            rf"Applying the orientation sign gives the flux ${tex(ans)}$.",
        ],
        idea="The Divergence Theorem gives the outward flux. For an inward-oriented closed surface, negate the triple integral of divergence.",
        hints=[
            r"Check whether the stated unit normal points outward or inward before writing the sign of the Divergence Theorem.",
            r"Compute $\nabla\cdot\mathbf{F}$ and rewrite $x^2+y^2+z^2$ as $\rho^2$ in spherical coordinates.",
            r"Do not forget the volume element $dV = \rho^2\sin\varphi\,d\rho\,d\varphi\,d\theta$.",
        ],
        check=direct,
    )


# 3. Closed cylinder flux (Level 2, divergence-theorem, compute)
@family("surf_divergence.cylinder_flux", ["divergence-theorem", "cylindrical", "triple-integrals"],
        2, "compute", 115, "Outward flux through a closed cylinder")
def cylinder_flux(rng):
    while True:
        R = rng.choice([1, 2, 3])
        H = rng.choice([1, 2, 3, 4])
        a, b = nz(rng, -3, 3), nz(rng, -3, 3)
        p, q, s = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
        ans = sp.simplify(sp.pi * R**2 * H * (sp.Rational(3, 2) * a * R**2 + b * H))
        w0 = sp.simplify(2 * sp.pi * (a * H * R**3 + b * H**2 * R))
        w1 = sp.simplify(sp.pi * R**2 * H * (sp.Rational(3, 2) * a * R**2 + sp.Rational(b * H, 2)))
        w2 = -ans
        w3 = sp.simplify(sp.pi * R**2 * H * sp.Rational(3, 2) * a * R**2)
        if ans != 0 and _all_distinct([ans, w0, w1, w2, w3]):
            break
    fx = a * _X**3 + p * _Y * _Z
    fy = a * _Y**3 + q * _X * _Z
    fz = b * _Z**2 + s * _X * _Y
    F_num = lambda x, y, z: (a * x**3 + p * y * z, a * y**3 + q * x * z, b * z**2 + s * x * y)
    direct = (_flux_cyl_side(F_num, R, 0.0, float(H), 1)
              + _flux_disk_z(F_num, R, float(H), 1)
              + _flux_disk_z(F_num, R, 0.0, -1))
    div_cyl = 3 * a * _R**2 + 2 * b * _Z
    after_z = 3 * a * H * _R**3 + b * H**2 * _R
    return Q(
        stem=(rf"Find the outward flux of $\mathbf{{F}}(x,y,z)={vec([fx, fy, fz])}$ across the complete boundary $S$ "
              rf"of the solid cylinder $D: x^2+y^2\le {R**2},\ 0\le z\le {H}$ (including the lateral wall, top disk, and bottom disk), oriented outward."),
        answer=ans,
        distractors=[
            (w0, "coordinates", r"This omits the cylindrical Jacobian factor $r$ in $dV=r\,dz\,dr\,d\theta$."),
            (w1, "calculation", rf"The factor of $2$ was dropped when differentiating ${tex(b * _Z**2)}$ with respect to $z$."),
            (w2, "orientation", "This negates the outward flux, giving the inward flux instead."),
            (w3, "region", "This computes only the lateral-wall contribution and drops the flux across the top disk."),
        ],
        solution=[
            rf"Compute $\nabla\cdot\mathbf{{F}} = {tex(3 * a * (_X**2 + _Y**2) + 2 * b * _Z)} = {tex(div_cyl)}$.",
            rf"By the Divergence Theorem in cylindrical coordinates, $\Phi = \int_0^{{2\pi}}\int_0^{{{R}}}\int_0^{{{H}}} ({tex(div_cyl)})\,r\,dz\,dr\,d\theta$.",
            rf"Integrating in $z$ gives $\int_0^{{{H}}} ({tex(div_cyl * _R)})\,dz = {tex(after_z)}$.",
            rf"Integrating $r$ from $0$ to ${R}$ and multiplying by $2\pi$ yields ${tex(ans)}$.",
        ],
        idea="A closed cylinder including its top and bottom disks satisfies the Divergence Theorem, and cylindrical coordinates turn the triple integral into simple powers of $r$ and $z$.",
        hints=[
            r"Verify that $S$ is closed, then compute $\nabla\cdot\mathbf{F}$ in cylindrical coordinates.",
            r"Include the factor $r$ in $dV = r\,dz\,dr\,d\theta$ and integrate $0\le z\le H$, $0\le r\le R$, $0\le\theta\le 2\pi$.",
        ],
        check=direct,
    )


# 4. Closed cone flux (Level 3, divergence-theorem, compute)
@family("surf_divergence.cone_flux", ["divergence-theorem", "cylindrical", "triple-integrals"],
        3, "compute", 140, "Outward flux through a closed cone")
def cone_flux(rng):
    while True:
        k = rng.choice([1, 2])
        R = rng.choice([1, 2, 3])
        H = k * R
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        m = a + b
        if m == 0:
            continue
        p, q, s = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
        ans = sp.simplify(sp.pi * k * R**3 * (sp.Rational(m, 3) + sp.Rational(c * k * R, 2)))
        w0 = sp.simplify(sp.pi * k * R**3 * (sp.Rational(2 * m, 3) + sp.Rational(c * k * R, 2)))
        w1 = sp.simplify(2 * sp.pi * (sp.Rational(m * k * R**2, 2) + sp.Rational(2 * c * k**2 * R**3, 3)))
        w2 = sp.simplify(sp.pi * k * R**3 * (sp.Rational(m, 3) + sp.Rational(c * k * R, 4)))
        w3 = -ans
        if ans != 0 and _all_distinct([ans, w0, w1, w2, w3]):
            break
    fx = a * _X + p * _Y * _Z
    fy = b * _Y + q * _X * _Z
    fz = c * _Z**2 + s * _X * _Y
    F_num = lambda x, y, z: (a * x + p * y * z, b * y + q * x * z, c * z**2 + s * x * y)
    direct = _flux_cone_wall(F_num, R, k, 1) + _flux_disk_z(F_num, R, float(H), 1)
    cone_eq = r"\sqrt{x^2+y^2}" if k == 1 else rf"{k}\sqrt{{x^2+y^2}}"
    kr_tex = "r" if k == 1 else f"{k}r"
    div_cone = m + 2 * c * _Z
    z_done = sp.expand(m * (H - k * _R) + c * (H**2 - (k * _R)**2))
    return Q(
        stem=(rf"Find the outward flux of $\mathbf{{F}}(x,y,z)={vec([fx, fy, fz])}$ across the closed surface $S$ "
              rf"bounding the solid cone $D$ lying above the cone $z={cone_eq}$ and below the plane $z={H}$, oriented outward."),
        answer=ans,
        distractors=[
            (w0, "region", rf"This integrates $0\le z\le {kr_tex}$ (outside the cone) instead of ${kr_tex}\le z\le {H}$ (inside the cone)."),
            (w1, "coordinates", r"This omits the cylindrical Jacobian factor $r$ from $dV=r\,dz\,dr\,d\theta$."),
            (w2, "calculation", rf"The factor of $2$ was dropped when differentiating ${tex(c * _Z**2)}$ with respect to $z$."),
            (w3, "orientation", "This negates the Divergence Theorem integral, giving inward flux."),
        ],
        solution=[
            rf"Compute $\nabla\cdot\mathbf{{F}} = {tex(div_cone)}$.",
            rf"The cone $z={kr_tex}$ meets $z={H}$ on the circle $r={R}$, so $D$ is $0\le\theta\le 2\pi$, $0\le r\le {R}$, ${kr_tex}\le z\le {H}$.",
            rf"Integrating in $z$ first gives $\int_{{{kr_tex}}}^{{{H}}} ({tex(div_cone)})\,dz = {tex(z_done)}$.",
            rf"Multiplying by $r$, integrating $r$ from $0$ to ${R}$, and multiplying by $2\pi$ yields ${tex(ans)}$.",
        ],
        idea="For a solid cone bounded above by a horizontal plane, the $z$-limits run from the cone up to the plane while the shadow is a disk of radius $R$.",
        hints=[
            r"Find the radius $R$ where the cone meets the plane $z=H$.",
            r"In cylindrical coordinates, the solid inside the cone has $kr \le z \le H$, not $0 \le z \le kr$.",
        ],
        check=direct,
    )


# 5. Reverse problem: find field parameter from given flux (Level 3, divergence-theorem, reverse)
@family("surf_divergence.reverse_param", ["divergence-theorem", "cylindrical", "triple-integrals"],
        3, "reverse", 145, "Find a field constant from a given outward flux")
def reverse_param(rng):
    while True:
        R = rng.choice([1, 2, 3])
        k_true = nz(rng, -5, 5)
        m = nz(rng, -4, 4)
        c = nz(rng, -3, 3)
        p, q = nz(rng, -2, 2), nz(rng, -2, 2)
        phi = sp.simplify(sp.pi * (sp.Rational((k_true + m) * R**4, 2) + sp.Rational(c * R**6, 3)))
        if phi == 0:
            continue
        ans = sp.Integer(k_true)
        w0 = sp.simplify((-phi / sp.pi - sp.Rational(c * R**6, 3)) * 2 / R**4 - m)
        w1 = sp.simplify((phi / sp.pi - sp.Rational(c * R**6, 6)) * 2 / R**4 - m)
        w2 = sp.Integer(k_true + m)
        w3 = sp.simplify((phi / sp.pi - sp.Rational(c * R**6, 3)) / R**4 - m)
        if _all_distinct([ans, w0, w1, w2, w3]):
            break
    ksym = sp.Symbol("k")
    fx = ksym * _X + p * _Y * _Z
    fy = m * _Y - p * _X * _Z
    fz = c * _Z**2 + q * _X * _Y

    def flux_direct(k_val):
        Fn = lambda x, y, z: (k_val * x + p * y * z, m * y - p * x * z, c * z * z + q * x * y)
        return _flux_paraboloid(Fn, R, downward_open=True, sign=1) + _flux_disk_z(Fn, R, 0.0, sign=-1)

    f0, f1 = flux_direct(0.0), flux_direct(1.0)
    k_check = (float(sp.N(phi)) - f0) / (f1 - f0)
    return Q(
        stem=(rf"Let $D$ be the closed solid bounded below by $z=0$ and above by the paraboloid $z={R**2}-x^2-y^2$, "
              rf"and let $S$ be its complete boundary oriented outward. The vector field "
              rf"$\mathbf{{F}}(x,y,z)={vec([fx, fy, fz])}$ has outward flux $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS = {tex(phi)}$ "
              rf"for a real constant $k$. Find $k$."),
        answer=ans,
        distractors=[
            (w0, "orientation", "This negates the given outward flux before solving for $k$."),
            (w1, "calculation", rf"The factor of $2$ was missed when differentiating ${tex(c * _Z**2)}$ with respect to $z$."),
            (w2, "algebra", rf"This forgets to subtract ${m}$, the contribution of the $y$-component to the divergence, when isolating $k$."),
            (w3, "region", rf"For the constant part of the divergence, this uses the volume ${tex(R**4 * sp.pi)}$ of the enclosing cylinder instead of the volume ${tex(sp.Rational(R**4, 2) * sp.pi)}$ under the paraboloid."),
        ],
        solution=[
            rf"Compute the divergence: $\nabla\cdot\mathbf{{F}} = {tex(ksym + m + 2 * c * _Z)}$.",
            rf"In cylindrical coordinates ($0\le r\le {R}$, $0\le z\le {R**2}-r^2$), "
            rf"$\iiint_D \nabla\cdot\mathbf{{F}}\,dV = 2\pi\int_0^{{{R}}}\left[({tex(ksym + m)})({R**2}-r^2)+({c})({R**2}-r^2)^2\right]r\,dr$.",
            rf"Substituting $u={R**2}-r^2$ gives $\pi\left[\frac{{({tex(ksym + m)})({R**4})}}{{2}} + \frac{{({c})({R**6})}}{{3}}\right] = {tex(phi)}$.",
            rf"Solving for $k$ yields $k = {tex(ans)}$.",
        ],
        idea="When an unknown constant appears linearly in $\\nabla\\cdot\\mathbf{F}$, evaluate the Divergence Theorem triple integral in terms of that constant and solve the resulting linear equation.",
        hints=[
            r"Compute $\nabla\cdot\mathbf{F}$ keeping $k$ symbolic, and set up the triple integral in cylindrical coordinates.",
            r"After integrating in $z$, the substitution $u = R^2 - r^2$ simplifies the $r$-integral.",
        ],
        check=k_check,
    )


# 6. Conceptual: constant divergence & volume dependence (Level 2, divergence-theorem, concept)
@family("surf_divergence.constant_div_concept", ["divergence-theorem", "divergence"],
        2, "concept", 75, "Interpreting constant divergence on arbitrary closed surfaces")
def constant_div_concept(rng):
    while True:
        p, q, r = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -4, 4)
        c = p + q + r
        if abs(c) >= 2:
            break
    g1, g2, g3, gnum = _cross_terms(rng)
    inward = rng.choice([True, False])
    sgn = -1 if inward else 1
    S_name, D_name = rng.choice([("S", "D"), (r"\Sigma", "E")])
    fx, fy, fz = p * _X + g1, q * _Y + g2, r * _Z + g3
    F_num = lambda x, y, z: (p * x + gnum(x, y, z)[0], q * y + gnum(x, y, z)[1], r * z + gnum(x, y, z)[2])
    val = sgn * c
    neg_val = -val
    ow = "inward" if inward else "outward"
    opts = [
        rf"The {ow} flux $\iint_{{{S_name}}}\mathbf{{F}}\cdot\mathbf{{n}}\,dS$ equals ${tex(val)}V$, regardless of the shape or position of ${S_name}$.",
        rf"The {ow} flux $\iint_{{{S_name}}}\mathbf{{F}}\cdot\mathbf{{n}}\,dS$ equals ${tex(val)}A$, where $A$ is the surface area of ${S_name}$.",
        rf"The {ow} flux $\iint_{{{S_name}}}\mathbf{{F}}\cdot\mathbf{{n}}\,dS$ is always $0$ because ${S_name}$ is a closed surface.",
        rf"Translating ${S_name}$ to a new center changes the {ow} flux because the components of $\mathbf{{F}}$ vary with $(x,y,z)$.",
        rf"The {ow} flux $\iint_{{{S_name}}}\mathbf{{F}}\cdot\mathbf{{n}}\,dS$ equals ${tex(neg_val)}V$, regardless of the shape or position of ${S_name}$.",
    ]

    def check():
        # Three test boxes: B1 and B2 are congruent translated copies (V=2, A=10); B3 has V=2, A=12
        phi1 = _flux_box(F_num, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, sign=sgn)
        phi2 = _flux_box(F_num, 1.0, 2.0, 2.0, 3.0, -1.0, 1.0, sign=sgn)
        phi3 = _flux_box(F_num, 0.0, 2.0, 0.0, 2.0, 0.0, 0.5, sign=sgn)
        V1, A1 = 2.0, 10.0
        V3, A3 = 2.0, 12.0
        return [
            _close(phi1, val * V1) and _close(phi2, val * V1) and _close(phi3, val * V3),
            _close(phi1, val * A1) and _close(phi3, val * A3),
            _close(phi1, 0.0) and _close(phi3, 0.0),
            not _close(phi1, phi2),
            _close(phi1, neg_val * V1) and _close(phi3, neg_val * V3),
        ]

    orient_note = "inward normal negates the Divergence Theorem" if inward else "outward normal matches the Divergence Theorem"
    return Q(
        stem=(rf"Let $\mathbf{{F}}(x,y,z)={vec([fx, fy, fz])}$. Let ${S_name}$ be any closed, piecewise-smooth surface "
              rf"bounding a solid region ${D_name}$ of volume $V$, oriented with its {ow} unit normal $\mathbf{{n}}$. "
              rf"Which statement must be true?"),
        answer=opts[0],
        distractors=[
            (opts[1], "concept", "The Divergence Theorem integrates divergence over the enclosed volume $V$, not the surface area $A$."),
            (opts[2], "theorem", "Closed-surface flux vanishes only when the triple integral of divergence is zero, not for every closed surface."),
            (opts[3], "concept", "Because $\\nabla\\cdot\\mathbf{F}$ is constant throughout $\\mathbb{R}^3$, shifting the solid does not change its integral."),
            (opts[4], "orientation", rf"This has the wrong sign: the {orient_note}."),
        ],
        solution=[
            rf"Since $\mathbf{{F}}$ is smooth everywhere on $\mathbb{{R}}^3$, compute $\nabla\cdot\mathbf{{F}} = {p}+({q})+({r}) = {c}$, a constant.",
            rf"By the Divergence Theorem (with a {'minus' if inward else 'plus'} sign for the {ow} normal), "
            rf"$\iint_{{{S_name}}}\mathbf{{F}}\cdot\mathbf{{n}}\,dS = {_co(sgn)}\iiint_{{{D_name}}} ({c})\,dV = {tex(val)}V$.",
            opts[0],
        ],
        idea="When $\\nabla\\cdot\\mathbf{F}$ is a constant $c$ everywhere, outward flux across any closed surface equals $c$ times the enclosed volume, independent of shape or location.",
        hints=[
            r"Compute $\nabla\cdot\mathbf{F}$ first. Does it depend on $x$, $y$, or $z$?",
            r"Apply the Divergence Theorem with the stated orientation and factor the constant out of the triple integral.",
        ],
        check=check,
    )


# 7. Open paraboloid closed with a cap (Level 3, divergence-open, compute)
@family("surf_divergence.cap_paraboloid", ["divergence-open", "divergence-theorem", "cylindrical"],
        3, "compute", 150, "Flux through an open paraboloid by closing with a cap")
def cap_paraboloid(rng):
    while True:
        downward_open = rng.choice([True, False])
        R = rng.choice([1, 2, 3])
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        m = a + b + c
        if m == 0:
            continue
        d, e = nz(rng, -3, 3), nz(rng, -3, 3)
        p, q = nz(rng, -2, 2), nz(rng, -2, 2)
        div_int = sp.Rational(m * R**4, 2) * sp.pi
        if downward_open:
            cap_flux = -sp.pi * R**2 * (sp.Rational(d * R**2, 2) + e)
        else:
            cap_flux = sp.pi * R**2 * (c * R**2 + sp.Rational(d * R**2, 2) + e)
        ans = sp.simplify(div_int - cap_flux)
        w0 = sp.simplify(div_int)
        w1 = sp.simplify(div_int + cap_flux)
        w2 = -ans
        w3 = sp.simplify(2 * div_int - cap_flux)
        if cap_flux != 0 and ans != 0 and _all_distinct([ans, w0, w1, w2, w3]):
            break
    fx = a * _X + p * _Y**2 * _Z
    fy = b * _Y + q * _X**2 * _Z
    fz = c * _Z + d * (_X**2 + _Y**2) + e
    F_num = lambda x, y, z: (a * x + p * y * y * z, b * y + q * x * x * z, c * z + d * (x * x + y * y) + e)
    direct = _flux_paraboloid(F_num, R, downward_open=downward_open, sign=1, panels=2)
    if downward_open:
        surf_desc = rf"the open paraboloid $S: z={R**2}-x^2-y^2$ for $z\ge 0$, oriented upward (outward from the enclosed solid)"
        cap_desc = rf"the bottom disk $S_{{\text{{cap}}}}: x^2+y^2\le {R**2},\ z=0$ with outward normal $\mathbf{{n}}_{{\text{{cap}}}}=\langle 0,0,-1\rangle$"
        cap_step = rf"On $z=0$, $\mathbf{{F}}\cdot\langle 0,0,-1\rangle = {tex(-(d * _R**2 + e))}$, so $\Phi_{{\text{{cap}}}} = 2\pi\int_0^{{{R}}} ({tex(-(d * _R**2 + e))})\,r\,dr = {tex(cap_flux)}$."
    else:
        surf_desc = rf"the open paraboloid $S: z=x^2+y^2$ for $z\le {R**2}$, oriented downward (outward from the enclosed solid)"
        cap_desc = rf"the top disk $S_{{\text{{cap}}}}: x^2+y^2\le {R**2},\ z={R**2}$ with outward normal $\mathbf{{n}}_{{\text{{cap}}}}=\langle 0,0,1\rangle$"
        cap_step = rf"On $z={R**2}$, $\mathbf{{F}}\cdot\langle 0,0,1\rangle = {tex(d * _R**2 + c * R**2 + e)}$, so $\Phi_{{\text{{cap}}}} = 2\pi\int_0^{{{R}}} ({tex(d * _R**2 + c * R**2 + e)})\,r\,dr = {tex(cap_flux)}$."
    return Q(
        stem=(rf"Find the flux $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS$ of "
              rf"$\mathbf{{F}}(x,y,z)={vec([fx, fy, fz])}$ across {surf_desc}."),
        answer=ans,
        distractors=[
            (w0, "theorem", "This applies the Divergence Theorem to the open paraboloid without subtracting the closing cap."),
            (w1, "orientation", "This uses the wrong normal direction on the closing cap, adding its flux instead of subtracting it."),
            (w2, "sign", "This reverses the orientation of the surface $S$."),
            (w3, "region", rf"This uses the volume ${tex(R**4 * sp.pi)}$ of the enclosing cylinder instead of the volume ${tex(sp.Rational(R**4, 2) * sp.pi)}$ of the solid paraboloid."),
        ],
        solution=[
            rf"Close $S$ using {cap_desc}. Together $S\cup S_{{\text{{cap}}}}$ bounds a solid $D$ of volume $2\pi\int_0^{{{R}}} ({R**2}-r^2)\,r\,dr = {tex(sp.Rational(R**4, 2) * sp.pi)}$.",
            rf"Compute $\nabla\cdot\mathbf{{F}} = {a}+({b})+({c}) = {m}$, so $\iiint_D \nabla\cdot\mathbf{{F}}\,dV = {tex(div_int)}$.",
            cap_step,
            rf"Subtracting the cap flux gives $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS = {tex(div_int)} - ({tex(cap_flux)}) = {tex(ans)}$.",
        ],
        idea="To use the Divergence Theorem on an open surface, add a flat cap oriented outward from the enclosed solid, compute the triple integral, and subtract the cap flux.",
        hints=[
            r"$S$ is not closed, so add the horizontal disk that closes it and orient that disk outward from the solid $D$.",
            r"Use $\iint_S = \iiint_D \nabla\cdot\mathbf{F}\,dV - \iint_{S_{\text{cap}}}$, paying close attention to the sign of $\mathbf{n}_{\text{cap}}$.",
        ],
        check=direct,
    )


# 8. Open box (5 faces) with divergence-free field (Level 2, divergence-open, equivalent)
@family("surf_divergence.open_box_missing_face", ["divergence-open", "divergence-theorem"],
        2, "equivalent", 110, "Flux through five faces of a box via a divergence-free field")
def open_box_missing_face(rng):
    while True:
        a, b, c = rng.randint(1, 3), rng.randint(1, 3), rng.randint(1, 3)
        missing = rng.choice(["z1", "z0", "x1", "y1"])
        d, w = nz(rng, -3, 3), nz(rng, -3, 3)
        if missing in ("z1", "z0"):
            p, q = nz(rng, -3, 3), nz(rng, -3, 3)
            r = -(p + q)
            if r == 0:
                continue
            fx, fy, fz = p * _X + sp.sin(_Y * _Z), q * _Y + sp.cos(_X * _Z), r * _Z + d * _X * _Y + w
            F_num = lambda x, y, z: (p * x + math.sin(y * z), q * y + math.cos(x * z), r * z + d * x * y + w)
            if missing == "z1":
                face_desc = rf"the top face $z={c}$"
                cap_n = r"\langle 0,0,1\rangle"
                cap_flux = a * b * (r * c + w) + sp.Rational(d * a**2 * b**2, 4)
                wrong_bilin = -(a * b * (r * c + w) + sp.Rational(d * a**2 * b**2, 2))
                wrong_drop = -(a * b * (r * c) + sp.Rational(d * a**2 * b**2, 4))
            else:
                face_desc = r"the bottom face $z=0$"
                cap_n = r"\langle 0,0,-1\rangle"
                cap_flux = -(a * b * w + sp.Rational(d * a**2 * b**2, 4))
                wrong_bilin = a * b * w + sp.Rational(d * a**2 * b**2, 2)
                wrong_drop = sp.Rational(d * a**2 * b**2, 4)
        elif missing == "x1":
            q, r = nz(rng, -3, 3), nz(rng, -3, 3)
            p = -(q + r)
            if p == 0:
                continue
            fx, fy, fz = p * _X + d * _Y * _Z + w, q * _Y + sp.sin(_X * _Z), r * _Z + sp.cos(_X * _Y)
            F_num = lambda x, y, z: (p * x + d * y * z + w, q * y + math.sin(x * z), r * z + math.cos(x * y))
            face_desc = rf"the face $x={a}$"
            cap_n = r"\langle 1,0,0\rangle"
            cap_flux = b * c * (p * a + w) + sp.Rational(d * b**2 * c**2, 4)
            wrong_bilin = -(b * c * (p * a + w) + sp.Rational(d * b**2 * c**2, 2))
            wrong_drop = -(b * c * (p * a) + sp.Rational(d * b**2 * c**2, 4))
        else:
            p, r = nz(rng, -3, 3), nz(rng, -3, 3)
            q = -(p + r)
            if q == 0:
                continue
            fx, fy, fz = p * _X + sp.cos(_Y * _Z), q * _Y + d * _X * _Z + w, r * _Z + sp.sin(_X * _Y)
            F_num = lambda x, y, z: (p * x + math.cos(y * z), q * y + d * x * z + w, r * z + math.sin(x * y))
            face_desc = rf"the face $y={b}$"
            cap_n = r"\langle 0,1,0\rangle"
            cap_flux = a * c * (q * b + w) + sp.Rational(d * a**2 * c**2, 4)
            wrong_bilin = -(a * c * (q * b + w) + sp.Rational(d * a**2 * c**2, 2))
            wrong_drop = -(a * c * (q * b) + sp.Rational(d * a**2 * c**2, 4))
        ans = sp.simplify(-cap_flux)
        w0 = sp.simplify(cap_flux)
        w1 = sp.Integer(0)
        w2 = sp.simplify(wrong_bilin)
        w3 = sp.simplify(wrong_drop)
        if ans != 0 and _all_distinct([ans, w0, w1, w2, w3]):
            break
    direct = _flux_box(F_num, 0.0, float(a), 0.0, float(b), 0.0, float(c), skip=missing, sign=1)
    # F . n_cap on the missing face, and the double integral over that rectangle, for the worked solution
    face_val, (v1, m1), (v2, m2) = {
        "z1": (fz.subs(_Z, c), ("x", a), ("y", b)),
        "z0": (-fz.subs(_Z, 0), ("x", a), ("y", b)),
        "x1": (fx.subs(_X, a), ("y", b), ("z", c)),
        "y1": (fy.subs(_Y, b), ("x", a), ("z", c)),
    }[missing]
    face_int = rf"\int_0^{{{m2}}}\int_0^{{{m1}}} \left({tex(face_val)}\right)\,d{v1}\,d{v2}"
    return Q(
        stem=(rf"Let $S$ be the open surface consisting of the five faces of the box "
              rf"$D=[0,{a}]\times[0,{b}]\times[0,{c}]$ other than {face_desc}, oriented outward from $D$. "
              rf"Find the flux $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS$ of $\mathbf{{F}}(x,y,z)={vec([fx, fy, fz])}$."),
        answer=ans,
        distractors=[
            (w0, "orientation", "This gives the outward flux across the missing face instead of its negative."),
            (w1, "theorem", r"Although $\nabla\cdot\mathbf{F}=0$, $S$ is not closed, so the flux through $S$ need not be $0$."),
            (w2, "calculation", r"This uses $\frac{1}{2}$ instead of $\frac{1}{4}$ when integrating the product of two variables over the rectangle."),
            (w3, "algebra", rf"This drops the constant term ${w}$ when integrating across the missing face."),
        ],
        solution=[
            rf"Compute the divergence: $\nabla\cdot\mathbf{{F}} = {p}+({q})+({r}) = 0$.",
            rf"Close $S$ with the missing face $S_{{\text{{cap}}}}$ ({face_desc}), oriented outward with $\mathbf{{n}}_{{\text{{cap}}}}={cap_n}$.",
            rf"By the Divergence Theorem, $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS + \iint_{{S_{{\text{{cap}}}}}}\mathbf{{F}}\cdot\mathbf{{n}}_{{\text{{cap}}}}\,dS = \iiint_D 0\,dV = 0$.",
            rf"On the missing face, $\Phi_{{\text{{cap}}}}={face_int}={tex(cap_flux)}$, so $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS = -\Phi_{{\text{{cap}}}} = {tex(ans)}$.",
        ],
        idea="When $\\nabla\\cdot\\mathbf{F}=0$, the outward flux through five faces of a box equals minus the outward flux (equivalently, the inward flux) through the one missing face.",
        hints=[
            r"Compute $\nabla\cdot\mathbf{F}$ first; it simplifies dramatically.",
            r"Close the box with the single missing face oriented outward, so $\Phi_{5\text{ faces}} = -\Phi_{\text{missing face}}$.",
        ],
        check=direct,
    )


# 9. Inverse-square field with origin inside or outside (Level 4, divergence-open, multi-topic)
@family("surf_divergence.inverse_square_flux", ["divergence-open", "divergence-theorem"],
        4, "multi-topic", 150, "Outward flux of an inverse-square field plus a smooth field")
def inverse_square_flux(rng):
    while True:
        inside = rng.choice([True, False])
        if inside:
            R = rng.choice([3, 4])
            cx, cy, cz = rng.choice([(1, 0, 0), (0, -1, 0), (0, 0, 1), (1, -1, 0), (0, 1, 1)])
        else:
            R = rng.choice([1, 2])
            cx, cy, cz = rng.choice([(R + 2, 0, 0), (0, -(R + 2), 0), (0, 0, R + 2), (R + 2, 1, 0), (1, 0, -(R + 2))])
        k = nz(rng, -5, 5)
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        m = a + b + c
        if m == 0:
            continue
        smooth = sp.Rational(4 * m * R**3, 3) * sp.pi
        sing = 4 * sp.pi * k if inside else sp.Integer(0)
        ans = sp.simplify(sing + smooth)
        if inside:
            w0 = sp.simplify(smooth)
            w1 = sp.simplify(-4 * sp.pi * k + smooth)
            w2 = sp.simplify(4 * sp.pi * k * R**2 + smooth)
            w3 = sp.simplify(4 * sp.pi * k)
        else:
            w0 = sp.simplify(4 * sp.pi * k + smooth)
            w1 = sp.Integer(0)
            w2 = sp.simplify(-smooth)
            w3 = sp.simplify(4 * m * R**2 * sp.pi)
        if ans != 0 and _all_distinct([ans, w0, w1, w2, w3]):
            break

    def F_num(x, y, z):
        r2 = x * x + y * y + z * z
        r3 = r2 * math.sqrt(r2)
        return (k * x / r3 + a * x, k * y / r3 + b * y, k * z / r3 + c * z)

    direct = _flux_sphere(F_num, R, center=(float(cx), float(cy), float(cz)), sign=1, panels=3)
    sph_eq = tex((_X - cx)**2 + (_Y - cy)**2 + (_Z - cz)**2)
    lin_vec = vec([a * _X, b * _Y, c * _Z])
    d2 = cx**2 + cy**2 + cz**2
    if inside:
        distractors = [
            (w0, "theorem", "This ignores the singularity at the origin and sets the inverse-square flux to $0$."),
            (w1, "sign", rf"This subtracts the inverse-square flux ${tex(4 * sp.pi * k)}$ instead of adding it when cutting out a small sphere around the origin."),
            (w2, "formula", rf"This multiplies the inverse-square flux ${tex(4 * sp.pi * k)}$ by $R^2={R**2}$, but that flux is the same for every sphere enclosing the origin."),
            (w3, "misread", "This keeps only the inverse-square singularity flux and drops the linear part of the field."),
        ]
        sol = [
            rf"Check whether $(0,0,0)$ lies inside $S$: the squared distance from the origin to the center $({cx},{cy},{cz})$ is ${d2} < {R**2}$, so the origin is strictly inside $S$.",
            rf"Split $\mathbf{{F}} = \mathbf{{F}}_1 + \mathbf{{F}}_2$ with $\mathbf{{F}}_1 = \frac{{{_co(k)}\mathbf{{r}}}}{{\lVert\mathbf{{r}}\rVert^3}}$ and $\mathbf{{F}}_2 = {lin_vec}$.",
            rf"Since $\nabla\cdot\mathbf{{F}}_1 = 0$ away from the origin, its outward flux through $S$ equals its outward flux through a small sphere $\lVert\mathbf{{r}}\rVert=\varepsilon$. There $\mathbf{{F}}_1\cdot\mathbf{{n}} = \frac{{{k}}}{{\varepsilon^2}}$ and the area is $4\pi\varepsilon^2$, so the flux is $4\pi({k}) = {tex(4 * sp.pi * k)}$.",
            rf"For smooth $\mathbf{{F}}_2$, $\nabla\cdot\mathbf{{F}}_2 = {m}$, giving outward flux ${m}\cdot\frac{{4}}{{3}}\pi({R})^3 = {tex(smooth)}$. Adding both gives ${tex(ans)}$.",
        ]
    else:
        distractors = [
            (w0, "region", rf"This adds ${tex(4 * sp.pi * k)}$ even though the singularity $(0,0,0)$ lies outside the sphere $S$."),
            (w1, "theorem", "The vanishing divergence of the inverse-square term does not make the linear term's divergence zero."),
            (w2, "orientation", "This reverses the sign of the outward flux."),
            (w3, "formula", r"This multiplies the constant divergence by surface area $4\pi R^2$ instead of volume $\frac{4}{3}\pi R^3$."),
        ]
        sol = [
            rf"Check whether $(0,0,0)$ lies inside $S$: the squared distance from the origin to the center $({cx},{cy},{cz})$ is ${d2} > {R**2}$, so the origin is strictly outside $S$.",
            rf"Hence $\mathbf{{F}}$ is smooth everywhere on the closed ball $D$, and the Divergence Theorem applies directly.",
            rf"Since $\nabla\cdot\left(\frac{{{_co(k)}\mathbf{{r}}}}{{\lVert\mathbf{{r}}\rVert^3}}\right) = 0$ on $D$, we have $\nabla\cdot\mathbf{{F}} = {a}+({b})+({c}) = {m}$.",
            rf"Therefore $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS = {m}\cdot\frac{{4}}{{3}}\pi({R})^3 = {tex(ans)}$.",
        ]
    return Q(
        stem=(rf"Let $\mathbf{{r}}=\langle x,y,z\rangle$ and $\mathbf{{F}}(x,y,z)=\frac{{{_co(k)}\mathbf{{r}}}}{{\lVert\mathbf{{r}}\rVert^3}} + {lin_vec}$. "
              rf"Find the outward flux $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS$ across the closed sphere "
              rf"$S: {sph_eq}={R**2}$, oriented outward."),
        answer=ans,
        distractors=distractors,
        solution=sol,
        idea="The inverse-square field $k\\mathbf{r}/\\lVert\\mathbf{r}\\rVert^3$ has zero divergence away from the origin, contributing outward flux $4\\pi k$ if the origin is strictly inside $S$ and $0$ if it is strictly outside.",
        hints=[
            r"First plug $(0,0,0)$ into the sphere equation to determine whether the singularity lies inside or outside $S$.",
            r"Split $\mathbf{F}$ into the inverse-square field and the smooth linear field, and evaluate each flux separately.",
        ],
        check=direct,
    )


# 10. Conceptual: hollow shell between two nested closed surfaces (Level 4, divergence-open, concept)
@family("surf_divergence.hollow_shell_concept", ["divergence-open", "divergence-theorem"],
        4, "concept", 105, "Flux relation across inner and outer boundaries of a hollow region")
def hollow_shell_concept(rng):
    mode = rng.choice(["nonzero_div", "zero_div"])
    inner_inward = rng.choice([True, False])
    s1, s2, w_name = rng.choice([("S_1", "S_2", "W"), (r"\Sigma_1", r"\Sigma_2", "E")])
    if mode == "nonzero_div":
        c = nz(rng, -4, 4)
        orient_s1 = "inward (pointing toward the interior of the cavity)" if inner_inward else "outward (pointing away from the interior of the cavity)"
        if not inner_inward:
            opts = [
                rf"$\Phi_2 - \Phi_1 = {_co(c)}V$",
                rf"$\Phi_2 + \Phi_1 = {_co(c)}V$",
                rf"$\Phi_2 = {_co(c)}V$",
                rf"$\Phi_1 - \Phi_2 = {_co(c)}V$",
                r"$\Phi_2 - \Phi_1 = 0$",
            ]
            d_meta = [
                ("orientation", rf"On the inner boundary ${s1}$, the normal pointing outward from ${w_name}$ is opposite to ${s1}$'s outward normal."),
                ("theorem", rf"Because $\mathbf{{F}}$ may be singular inside ${s1}$, the Divergence Theorem cannot be applied across the cavity without subtracting $\Phi_1$."),
                ("sign", "This reverses the signs of both boundary pieces."),
                ("concept", rf"The divergence on ${w_name}$ is ${c}\neq 0$, so the triple integral over ${w_name}$ is ${_co(c)}V$, not $0$."),
            ]
            sol_eq = rf"\Phi_2 - \Phi_1 = {_co(c)}V"
        else:
            opts = [
                rf"$\Phi_2 + \Phi_1 = {_co(c)}V$",
                rf"$\Phi_2 - \Phi_1 = {_co(c)}V$",
                rf"$\Phi_2 = {_co(c)}V$",
                rf"$-(\Phi_2 + \Phi_1) = {_co(c)}V$",
                r"$\Phi_2 + \Phi_1 = 0$",
            ]
            d_meta = [
                ("orientation", rf"Since ${s1}$ is already oriented inward into the cavity, its normal points outward from ${w_name}$, so $\Phi_1$ is added."),
                ("theorem", rf"The inner boundary ${s1}$ must be included because $\mathbf{{F}}$ is not guaranteed to be smooth inside the cavity."),
                ("sign", "This reverses the signs of both boundary pieces."),
                ("concept", rf"The divergence on ${w_name}$ is ${c}\neq 0$, so the right-hand side is ${_co(c)}V$, not $0$."),
            ]
            sol_eq = rf"\Phi_2 + \Phi_1 = {_co(c)}V"

        def check():
            # Concrete singular test field F = 2 r/|r|^3 + (c/3) r on spherical shell 1 <= |r| <= 2
            def F_test(x, y, z):
                r2 = x * x + y * y + z * z
                r3 = r2 * math.sqrt(r2)
                return (2.0 * x / r3 + c * x / 3.0, 2.0 * y / r3 + c * y / 3.0, 2.0 * z / r3 + c * z / 3.0)
            p1 = _flux_sphere(F_test, 1.0, sign=(-1 if inner_inward else 1), panels=2)
            p2 = _flux_sphere(F_test, 2.0, sign=1, panels=2)
            V = 4.0 * math.pi / 3.0 * (8.0 - 1.0)
            if not inner_inward:
                return [_close(p2 - p1, c * V), _close(p2 + p1, c * V), _close(p2, c * V),
                        _close(p1 - p2, c * V), _close(p2 - p1, 0.0)]
            return [_close(p2 + p1, c * V), _close(p2 - p1, c * V), _close(p2, c * V),
                    _close(-(p2 + p1), c * V), _close(p2 + p1, 0.0)]

        stem = (rf"Let ${w_name}$ be a hollow solid region of volume $V$ bounded between an inner closed surface ${s1}$ "
                rf"and an outer closed surface ${s2}$. Suppose $\mathbf{{F}}$ is smooth on ${w_name}$ and its boundary with "
                rf"$\nabla\cdot\mathbf{{F}}={c}$ on ${w_name}$, while $\mathbf{{F}}$ may have a singularity inside ${s1}$. "
                rf"Let $\Phi_2 = \iint_{{{s2}}}\mathbf{{F}}\cdot\mathbf{{n}}_2\,dS$ with ${s2}$ oriented outward, and "
                rf"$\Phi_1 = \iint_{{{s1}}}\mathbf{{F}}\cdot\mathbf{{n}}_1\,dS$ with ${s1}$ oriented {orient_s1}. "
                rf"Which equation must hold?")
        sol = [
            rf"The boundary of ${w_name}$ oriented outward from ${w_name}$ consists of ${s2}$ (outward) and ${s1}$ oriented into the cavity.",
            rf"Comparing $\mathbf{{n}}_1$ with the outward normal of ${w_name}$ along ${s1}$ gives $\iiint_{{{w_name}}}\nabla\cdot\mathbf{{F}}\,dV = {sol_eq}$.",
            opts[0],
        ]
    else:
        r1, r2 = rng.choice([(1, 2), (1, 3), (2, 3), (2, 4), (1, 4), (3, 4)])
        orient_s1 = "inward (toward the origin)" if inner_inward else "outward (away from the origin)"
        area_ratio = sp.Rational(r2**2, r1**2)
        vol_ratio = sp.Rational(r2**3, r1**3)
        if not inner_inward:
            opts = [
                r"$\Phi_2 = \Phi_1$",
                r"$\Phi_2 = -\Phi_1$",
                r"$\Phi_2 = 0$",
                rf"$\Phi_2 = {tex(area_ratio)}\Phi_1$",
                rf"$\Phi_2 = {tex(vol_ratio)}\Phi_1$",
            ]
            d_meta = [
                ("orientation", "Because both spheres are oriented outward, $\\Phi_2 - \\Phi_1 = 0$, so $\\Phi_2 = \\Phi_1$, not $-\\Phi_1$."),
                ("theorem", "A singularity at the origin can produce nonzero flux through both spheres even though $\\nabla\\cdot\\mathbf{F}=0$ in the shell."),
                ("formula", "Flux of a divergence-free field across concentric spheres is conserved; it does not scale with surface area."),
                ("concept", "Flux across the outer sphere does not scale with the ratio of enclosed volumes."),
            ]
        else:
            opts = [
                r"$\Phi_2 = -\Phi_1$",
                r"$\Phi_2 = \Phi_1$",
                r"$\Phi_2 = 0$",
                rf"$\Phi_2 = -{tex(area_ratio)}\Phi_1$",
                rf"$\Phi_2 = -{tex(vol_ratio)}\Phi_1$",
            ]
            d_meta = [
                ("orientation", "Because the inner sphere is oriented inward while the outer is outward, $\\Phi_2 + \\Phi_1 = 0$, so $\\Phi_2 = -\\Phi_1$."),
                ("theorem", "A singularity at the origin can produce nonzero flux even though $\\nabla\\cdot\\mathbf{F}=0$ in the shell."),
                ("formula", "Flux of a divergence-free field across concentric spheres is independent of the radius."),
                ("concept", "Flux across the outer sphere does not scale with the ratio of enclosed volumes."),
            ]

        def check():
            def F_test(x, y, z):
                r2_ = x * x + y * y + z * z
                r3_ = r2_ * math.sqrt(r2_)
                return (2.0 * x / r3_, 2.0 * y / r3_, 2.0 * z / r3_)
            p1 = _flux_sphere(F_test, float(r1), sign=(-1 if inner_inward else 1), panels=2)
            p2 = _flux_sphere(F_test, float(r2), sign=1, panels=2)
            ar = float(r2**2) / float(r1**2)
            vr = float(r2**3) / float(r1**3)
            if not inner_inward:
                return [_close(p2, p1), _close(p2, -p1), _close(p2, 0.0), _close(p2, ar * p1), _close(p2, vr * p1)]
            return [_close(p2, -p1), _close(p2, p1), _close(p2, 0.0), _close(p2, -ar * p1), _close(p2, -vr * p1)]

        stem = (rf"Suppose $\mathbf{{F}}$ is smooth everywhere except at the origin $(0,0,0)$ and satisfies "
                rf"$\nabla\cdot\mathbf{{F}}=0$ for all $(x,y,z)\neq(0,0,0)$. Let ${s1}$ and ${s2}$ be the concentric "
                rf"spheres of radii $r_1={r1}$ and $r_2={r2}$ centered at the origin, with ${s2}$ oriented outward and "
                rf"${s1}$ oriented {orient_s1}. If the flux across ${s1}$ is $\Phi_1\neq 0$, what is the flux $\Phi_2$ across ${s2}$?")
        sol = [
            rf"Apply the Divergence Theorem to the hollow shell ${w_name}: {r1}\le\rho\le {r2}$, where $\mathbf{{F}}$ is smooth and $\nabla\cdot\mathbf{{F}}=0$.",
            rf"The outward boundary of ${w_name}$ is ${s2}$ (outward) plus ${s1}$ oriented toward the origin.",
            rf"Setting the net outward flux of ${w_name}$ to $0$ yields {opts[0]}.",
        ]
    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(opts[i + 1], d_meta[i][0], d_meta[i][1]) for i in range(4)],
        solution=sol,
        idea="On a hollow region bounded by inner and outer closed surfaces, the Divergence Theorem requires normals pointing outward from the hollow region—meaning inward toward the cavity on the inner surface.",
        hints=[
            r"Which way does the normal pointing outward from the hollow region point along the inner surface?",
            r"Apply the Divergence Theorem to the hollow region itself, where $\mathbf{F}$ has no singularities.",
        ],
        check=check,
    )


# 11. Invalid (or valid) use of the Divergence Theorem (Level 4, divergence-open, invalid-use)
@family("surf_divergence.invalid_use", ["divergence-open", "divergence-theorem", "theorem-selection"],
        4, "invalid-use", 95, "Checking whether the Divergence Theorem applies directly")
def invalid_use(rng):
    case = rng.choice(["origin_sing", "open_hemi", "axis_sing", "outside_sing_valid", "open_cyl"])
    R = rng.choice([1, 2, 3])
    H = rng.choice([2, 3, 4])
    k = nz(rng, -4, 4)
    a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
    while a + b + c == 0:
        c = nz(rng, -3, 3)
    d = nz(rng, -3, 3)

    if case == "origin_sing":
        stem = (rf"Can the Divergence Theorem $\iint_S\mathbf{{F}}\cdot\mathbf{{n}}\,dS = \iiint_D\nabla\cdot\mathbf{{F}}\,dV$ "
                rf"be applied directly to evaluate the outward flux of $\mathbf{{F}}(x,y,z)=\frac{{{_co(k)}\mathbf{{r}}}}{{\lVert\mathbf{{r}}\rVert^3}}$ "
                rf"(where $\mathbf{{r}}=\langle x,y,z\rangle$) across the closed sphere $S: x^2+y^2+z^2={R**2}$?")
        opts = [
            r"No; $\mathbf{F}$ has a singularity at $(0,0,0)$, which lies inside the enclosed ball $D$.",
            r"Yes; $S$ is closed and $\nabla\cdot\mathbf{F}=0$ away from the origin, so the outward flux is $0$.",
            r"No; a sphere is curved and therefore is not a closed surface.",
            r"No; the Divergence Theorem only applies to polynomial vector fields.",
            r"Yes; the Divergence Theorem applies directly and gives a nonzero triple integral.",
        ]
        d_meta = [
            ("theorem", "Vanishing divergence away from $(0,0,0)$ does not allow integrating across an interior singularity."),
            ("region", "A sphere is a smooth closed surface enclosing a ball."),
            ("concept", "The Divergence Theorem applies to any continuously differentiable field on $D$, not only polynomials."),
            ("calculation", "Away from $(0,0,0)$ the divergence is $0$, and the theorem still cannot be applied across $(0,0,0)$."),
        ]
        sol = [
            rf"The sphere $S$ is closed and bounds the ball $D: x^2+y^2+z^2\le {R**2}$, which contains $(0,0,0)$.",
            rf"Because $\mathbf{{F}}$ is undefined at $(0,0,0)\in D$, the smoothness hypothesis fails (indeed the actual flux is $4\pi({k})={tex(4 * k * sp.pi)}$, not $0$).",
            opts[0],
        ]

        def check():
            Fn = lambda x, y, z: (k * x / (x*x+y*y+z*z)**1.5, k * y / (x*x+y*y+z*z)**1.5, k * z / (x*x+y*y+z*z)**1.5)
            flux = _flux_sphere(Fn, float(R), sign=1, panels=2)
            r3 = (_X**2 + _Y**2 + _Z**2)**sp.Rational(3, 2)
            div_away = sp.simplify(sp.diff(k * _X / r3, _X) + sp.diff(k * _Y / r3, _Y) + sp.diff(k * _Z / r3, _Z))
            # Check sphere is closed via smooth linear and non-polynomial fields against their volume integrals
            f_lin = _flux_sphere(lambda x, y, z: (x, 0.0, 0.0), float(R), sign=1)
            f_sin = _flux_sphere(lambda x, y, z: (math.sin(0.2 * x), 0.0, 0.0), float(R), sign=1, panels=2)
            v_sin = _quad1d(lambda x: 0.2 * math.cos(0.2 * x) * math.pi * (R * R - x * x), -float(R), float(R), panels=2)
            return [
                (0 < R**2) and (not _close(flux, 0.0)) and (div_away == 0),
                _close(flux, 0.0),
                not _close(f_lin, 4.0 * math.pi * R**3 / 3.0),
                not _close(f_sin, v_sin),
                (div_away != 0) and _close(flux, 0.0),
            ]

    elif case == "open_hemi":
        fx, fy, fz = a * _X, b * _Y, c * _Z + d
        stem = (rf"Can the Divergence Theorem $\iint_S\mathbf{{F}}\cdot\mathbf{{n}}\,dS = \iiint_D\nabla\cdot\mathbf{{F}}\,dV$ "
                rf"be applied directly (without adding a cap) to evaluate the upward flux of $\mathbf{{F}}(x,y,z)={vec([fx, fy, fz])}$ "
                rf"across the upper hemisphere $S: z=\sqrt{{{R**2}-x^2-y^2}}$ (with $D$ the upper solid hemisphere)?")
        opts = [
            rf"No; $S$ is an open surface with boundary $x^2+y^2={R**2},\ z=0$, not a closed surface.",
            r"Yes; $\mathbf{F}$ is smooth everywhere, so the upward flux equals $\iiint_D \nabla\cdot\mathbf{F}\,dV$.",
            r"No; $\mathbf{F}$ fails to be differentiable along the equator $z=0$.",
            r"No; an upward unit normal can never match the outward orientation of a solid.",
            r"Yes; the missing bottom disk in $z=0$ always has flux $0$.",
        ]
        d_meta = [
            ("theorem", "Smoothness of $\\mathbf{F}$ is not enough; the surface $S$ must also be closed."),
            ("concept", "A linear vector field is smooth everywhere on $\\mathbb{R}^3$."),
            ("orientation", "On the upper hemisphere, the upward normal is the outward normal of the upper solid hemisphere."),
            ("calculation", rf"On $z=0$, $F_3={d}\neq 0$, so the missing base disk has nonzero flux."),
        ]
        sol = [
            rf"The upper hemisphere $S$ alone is an open surface missing its base disk $x^2+y^2\le {R**2},\ z=0$.",
            rf"On that missing base disk, $F_3(x,y,0)={d}\neq 0$, so the Divergence Theorem cannot be applied directly without subtracting the cap flux.",
            opts[0],
        ]

        def check():
            Fn = lambda x, y, z: (float(a * x), float(b * y), float(c * z + d))
            flux_s = _flux_sphere(Fn, float(R), sign=1, phi_min=0.0, phi_max=math.pi / 2.0, panels=2)
            flux_cap = _flux_disk_z(Fn, float(R), 0.0, sign=-1)
            div_int = (a + b + c) * 2.0 * math.pi * R**3 / 3.0
            # Check polynomial differentiability and upward normal = outward on upper hemi
            is_smooth = sp.diff(fx, _X).is_finite and sp.diff(fy, _Y).is_finite and sp.diff(fz, _Z).is_finite
            return [
                (not _close(flux_s, div_int)) and _close(flux_s + flux_cap, div_int),
                _close(flux_s, div_int),
                not bool(is_smooth),
                not _close(flux_s + flux_cap, div_int),
                _close(flux_cap, 0.0),
            ]

    elif case == "axis_sing":
        stem = (rf"Can the Divergence Theorem $\iint_S\mathbf{{F}}\cdot\mathbf{{n}}\,dS = \iiint_D\nabla\cdot\mathbf{{F}}\,dV$ "
                rf"be applied directly to evaluate the outward flux of "
                rf"$\mathbf{{F}}(x,y,z)=\frac{{{k}}}{{x^2+y^2}}\langle x,y,0\rangle$ across the complete boundary $S$ "
                rf"of the solid cylinder $D: x^2+y^2\le {R**2},\ 0\le z\le {H}$?")
        opts = [
            r"No; $\mathbf{F}$ is undefined along the $z$-axis $x=y=0$, which passes through the interior of $D$.",
            r"Yes; $\nabla\cdot\mathbf{F}=0$ away from the $z$-axis, so the Divergence Theorem gives flux $0$.",
            r"No; a closed cylinder with flat caps is only piecewise smooth, so the Divergence Theorem never applies to cylinders.",
            r"No; the complete boundary of a solid cylinder is an open surface.",
            r"Yes; the Divergence Theorem applies directly and gives a nonzero triple integral.",
        ]
        d_meta = [
            ("theorem", rf"The Divergence Theorem fails because the $z$-axis singularity lies inside $D$, and the true flux is ${tex(2 * k * H * sp.pi)}\neq 0$."),
            ("concept", "The Divergence Theorem explicitly allows closed piecewise-smooth surfaces like cylinders and boxes."),
            ("region", "Including the lateral wall, top disk, and bottom disk makes $S$ a closed surface."),
            ("calculation", "Away from $x=y=0$ the divergence is $0$, and the theorem cannot be applied across the singular axis."),
        ]
        sol = [
            r"The complete boundary $S$ is closed and piecewise smooth, enclosing the solid cylinder $D$.",
            rf"However, $\mathbf{{F}}$ blows up along the entire segment $x=y=0,\ 0\le z\le {H}$ inside $D$, so the Divergence Theorem does not apply. The actual outward flux is not $0$: on the wall $\mathbf{{F}}\cdot\mathbf{{n}}={tex(sp.Rational(k, R))}$ and the area is $2\pi({R})({H})$, while the caps contribute $0$, for a total of ${tex(2 * k * H * sp.pi)}$.",
            opts[0],
        ]

        def check():
            Fn = lambda x, y, z: (k * x / (x*x + y*y), k * y / (x*x + y*y), 0.0)
            flux = _flux_cyl_side(Fn, float(R), 0.0, float(H), sign=1)
            div_away = sp.simplify(sp.diff(k * _X / (_X**2 + _Y**2), _X) + sp.diff(k * _Y / (_X**2 + _Y**2), _Y))
            # Verify cylinder is closed piecewise smooth with smooth field <x,y,z>
            Gn = lambda x, y, z: (x, y, z)
            cyl_smooth = _flux_cyl_side(Gn, float(R), 0.0, float(H), 1) + _flux_disk_z(Gn, float(R), float(H), 1) + _flux_disk_z(Gn, float(R), 0.0, -1)
            vol3 = 3.0 * math.pi * R**2 * H
            return [
                (div_away == 0) and (not _close(flux, 0.0)),
                _close(flux, 0.0),
                not _close(cyl_smooth, vol3),
                not _close(cyl_smooth, vol3),
                (div_away != 0) and _close(flux, 0.0),
            ]

    elif case == "outside_sing_valid":
        s_shift = R + 3
        stem = (rf"Can the Divergence Theorem $\iint_S\mathbf{{F}}\cdot\mathbf{{n}}\,dS = \iiint_D\nabla\cdot\mathbf{{F}}\,dV$ "
                rf"be applied directly to evaluate the outward flux of "
                rf"$\mathbf{{F}}(x,y,z)=\frac{{{_co(k)}\langle x-{s_shift},y,z\rangle}}{{((x-{s_shift})^2+y^2+z^2)^{{3/2}}}}$ "
                rf"across the closed sphere $S: x^2+y^2+z^2={R**2}$, oriented outward?")
        opts = [
            rf"Yes; $S$ is closed and oriented outward, and the singularity $({s_shift},0,0)$ lies strictly outside the ball $D$.",
            r"No; because $\mathbf{F}$ has a singularity in $\mathbb{R}^3$, the Divergence Theorem fails on every closed surface.",
            rf"No; the singularity $({s_shift},0,0)$ lies inside the ball $x^2+y^2+z^2\le {R**2}$.",
            rf"No; the outward flux equals ${tex(4 * k * sp.pi)}$ regardless of where the singularity is located.",
            r"No; the Divergence Theorem cannot be used for rational or inverse-square vector fields.",
        ]
        d_meta = [
            ("theorem", "Only singularities inside or on the closed region $D$ break the Divergence Theorem."),
            ("region", rf"Since ${s_shift}^2 > {R**2}$, the point $({s_shift},0,0)$ is outside the ball."),
            ("concept", rf"An inverse-square singularity outside $S$ contributes $0$ net outward flux, not ${tex(4 * k * sp.pi)}$."),
            ("concept", "The theorem requires smoothness on $D$ and $S$, which holds here."),
        ]
        sol = [
            rf"The only singularity of $\mathbf{{F}}$ is at $({s_shift},0,0)$, where $x^2+y^2+z^2={s_shift**2}>{R**2}$, strictly outside the ball $D$.",
            r"Thus $\mathbf{F}$ is smooth throughout $D$ and on $S$, so the Divergence Theorem applies directly (giving flux $0$).",
            opts[0],
        ]

        def check():
            def Fn(x, y, z):
                dx = x - s_shift
                r2 = dx * dx + y * y + z * z
                r3 = r2 * math.sqrt(r2)
                return (k * dx / r3, k * y / r3, k * z / r3)
            flux = _flux_sphere(Fn, float(R), sign=1, panels=3)
            outside = (s_shift**2 > R**2)
            return [
                outside and _close(flux, 0.0),
                not _close(flux, 0.0),
                not outside,
                _close(flux, 4.0 * math.pi * k),
                not _close(flux, 0.0),
            ]

    else:  # open_cyl
        fx, fy, fz = a * _X, b * _Y, c * _Z
        stem = (rf"Can the Divergence Theorem $\iint_S\mathbf{{F}}\cdot\mathbf{{n}}\,dS = \iiint_D\nabla\cdot\mathbf{{F}}\,dV$ "
                rf"be applied directly (without adding caps) to evaluate the outward flux of $\mathbf{{F}}(x,y,z)={vec([fx, fy, fz])}$ "
                rf"across the lateral cylinder $S: x^2+y^2={R**2},\ 0\le z\le {H}$ (excluding the top and bottom disks)?")
        opts = [
            r"No; $S$ excludes the top and bottom disks, so it is not a closed surface.",
            r"Yes; $\mathbf{F}$ is smooth on the solid cylinder $D$, so the flux equals $\iiint_D \nabla\cdot\mathbf{F}\,dV$.",
            r"No; $\mathbf{F}$ is discontinuous along the $z$-axis.",
            rf"Yes; the top disk $z={H}$ and bottom disk $z=0$ both have zero flux because $z$ is constant on them.",
            r"No; the Divergence Theorem never applies to cylindrical surfaces.",
        ]
        d_meta = [
            ("theorem", "The Divergence Theorem requires a closed boundary; omitting the top disk changes the flux."),
            ("concept", "A linear vector field is smooth everywhere on $\\mathbb{R}^3$."),
            ("calculation", rf"On the top disk $z={H}$, $F_3={c * H}\neq 0$, so its flux is nonzero."),
            ("concept", "The Divergence Theorem applies to any closed cylinder once both caps are included."),
        ]
        sol = [
            rf"The lateral cylinder $S$ is open; its missing top disk $z={H}$ has nonzero outward flux $\pi({R})^2({c * H}) = {tex(c * H * R**2 * sp.pi)}$.",
            r"Hence the Divergence Theorem cannot be applied directly to $S$ without first closing it and subtracting the caps.",
            opts[0],
        ]

        def check():
            Fn = lambda x, y, z: (float(a * x), float(b * y), float(c * z))
            flux_side = _flux_cyl_side(Fn, float(R), 0.0, float(H), sign=1)
            flux_top = _flux_disk_z(Fn, float(R), float(H), sign=1)
            flux_bot = _flux_disk_z(Fn, float(R), 0.0, sign=-1)
            div_int = (a + b + c) * math.pi * R**2 * H
            is_smooth = sp.diff(fx, _X).is_finite and sp.diff(fy, _Y).is_finite and sp.diff(fz, _Z).is_finite
            return [
                (not _close(flux_side, div_int)) and _close(flux_side + flux_top + flux_bot, div_int),
                _close(flux_side, div_int),
                not bool(is_smooth),
                _close(flux_top, 0.0) and _close(flux_bot, 0.0),
                not _close(flux_side + flux_top + flux_bot, div_int),
            ]

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(opts[i + 1], d_meta[i][0], d_meta[i][1]) for i in range(4)],
        solution=sol,
        idea="The Divergence Theorem requires BOTH a closed, outward-oriented piecewise-smooth boundary AND a vector field with continuous first partials throughout the entire enclosed solid.",
        hints=[
            r"Check the two main hypotheses: Is $S$ completely closed, and is $\mathbf{F}$ smooth at every point of the enclosed solid $D$?",
            r"Be careful: a singularity outside $D$ does not violate the theorem, whereas an interior singularity or missing cap does.",
        ],
        check=check,
    )


# 12. Choosing the right vector calculus theorem (Level 3, theorem-selection, theorem-choice)
@family("surf_divergence.choose_theorem", ["theorem-selection", "divergence-theorem", "stokes", "greens-flux", "ftli"],
        3, "theorem-choice", 85, "Choosing the applicable vector calculus theorem")
def choose_theorem(rng):
    OPT_FTLI = "Fundamental Theorem for Line Integrals"
    OPT_GREEN = "Green's Theorem"
    OPT_STOKES = "Stokes' Theorem"
    OPT_DIV = "Divergence Theorem"
    OPT_DIRECT = "Direct evaluation (all four integral theorems fail to apply directly as stated)"
    ALL_OPTS = [OPT_FTLI, OPT_GREEN, OPT_STOKES, OPT_DIV, OPT_DIRECT]

    target = rng.choice(["ftli", "green", "stokes", "div", "direct"])
    a, b, c, d = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
    while a + b == 0 or a + b + c == 0:
        b = nz(rng, -3, 3)
        c = nz(rng, -3, 3)
    R = rng.choice([1, 2, 3])
    t1 = rng.choice([1, 2])

    if target == "ftli":
        F_sym = [2 * a * _X * _Y + b * _Z, a * _X**2 + c, b * _X + 2 * d * _Z]
        stem = (rf"Consider the line integral $\int_C \mathbf{{F}}\cdot d\mathbf{{r}}$, where "
                rf"$\mathbf{{F}}(x,y,z)={vec(F_sym)}$ and $C$ is the open curve "
                rf"$\mathbf{{r}}(t)=\langle t^2, t^3, t\rangle$ for $0\le t\le {t1}$. "
                rf"Which theorem applies directly (without modifying the domain) to evaluate this integral?")
        ans = OPT_FTLI
        meta = ("line_work", 3, False, False, True, F_sym)
        reasons = {
            OPT_GREEN: "Green's Theorem requires a closed curve in the plane, not an open 3D curve.",
            OPT_STOKES: "Stokes' Theorem requires a closed boundary curve, whereas $C$ is open.",
            OPT_DIV: "The Divergence Theorem applies to flux across a closed surface, not a line integral.",
            OPT_DIRECT: "Because $\\nabla\\times\\mathbf{F}=\\mathbf{0}$ on $\\mathbb{R}^3$, the field is conservative and FTLI applies directly.",
        }
        sol = [
            r"Compute $\nabla\times\mathbf{F} = \langle 0, 0, 0\rangle$ everywhere on $\mathbb{R}^3$, so $\mathbf{F}$ is conservative with a smooth potential.",
            r"Because $C$ is an open 3D curve and the integral is $\int_C \mathbf{F}\cdot d\mathbf{r}$, the Fundamental Theorem for Line Integrals applies directly.",
            ans,
        ]
    elif target == "green":
        F_sym = [a * _X + sp.cos(_Y**2), b * _Y + sp.sin(_X**2)]
        stem = (rf"Consider the 2D outward flux integral $\oint_C \mathbf{{F}}\cdot\mathbf{{n}}\,ds$, where "
                rf"$\mathbf{{F}}(x,y)={vec(F_sym)}$ and $C$ is the closed circle $x^2+y^2={R**2}$ in the $xy$-plane "
                rf"oriented counterclockwise. Which theorem applies directly to convert this integral to a double integral?")
        ans = OPT_GREEN
        meta = ("line_flux", 2, True, True, True, F_sym)
        reasons = {
            OPT_FTLI: "FTLI applies to tangential line integrals of conservative fields, not 2D outward flux.",
            OPT_STOKES: "Stokes' Theorem relates 3D circulation to flux of curl, not 2D planar outward flux.",
            OPT_DIV: "The 3D Divergence Theorem requires a closed surface in space, not a plane curve.",
            OPT_DIRECT: "The flux form of Green's Theorem applies directly to any smooth 2D field on a closed simple plane curve.",
        }
        sol = [
            r"The object $C$ is a simple closed curve in the $xy$-plane and $\mathbf{F}$ is a smooth 2D vector field inside $C$.",
            r"The flux form of Green's Theorem converts $\oint_C \mathbf{F}\cdot\mathbf{n}\,ds$ directly to $\iint_R (f_x+g_y)\,dA$.",
            ans,
        ]
    elif target == "stokes":
        sub = rng.choice(["surf_curl", "curve_3d"])
        if sub == "surf_curl":
            F_sym = [-a * _Y + _Z**2, b * _X + sp.sin(_Z), c * _X * _Y]
            stem = (rf"Consider the surface integral $\iint_S (\nabla\times\mathbf{{F}})\cdot\mathbf{{n}}\,dS$, where "
                    rf"$\mathbf{{F}}(x,y,z)={vec(F_sym)}$ and $S$ is the open paraboloid $z={R**2}-x^2-y^2$ ($z\ge 0$), "
                    rf"oriented upward. Which theorem applies directly to rewrite this integral using the boundary circle?")
            meta = ("surf_curl", 3, False, False, True, F_sym)
            reasons = {
                OPT_FTLI: "FTLI evaluates line integrals of conservative fields; this is a surface integral.",
                OPT_GREEN: "Green's Theorem needs a flat region in the $xy$-plane, but $S$ is a curved surface in space.",
                OPT_DIV: "The Divergence Theorem requires a closed surface, whereas $S$ is open.",
            }
            why = r"The integrand is the flux of $\nabla\times\mathbf{F}$ across an open surface $S$ whose boundary is a circle, and $\mathbf{F}$ is smooth on $\mathbb{R}^3$."
        else:
            k_tilt = nz(rng, -2, 2)
            h_tilt = rng.randint(2, 5)
            F_sym = [-a * _Y + _Z**2, b * _X, c * _Z]
            stem = (rf"Consider the circulation $\oint_C \mathbf{{F}}\cdot d\mathbf{{r}}$, where "
                    rf"$\mathbf{{F}}(x,y,z)={vec(F_sym)}$ and $C$ is the closed curve of intersection "
                    rf"of the cylinder $x^2+y^2={R**2}$ and the tilted plane $z={tex(k_tilt * _X + h_tilt)}$, "
                    rf"oriented counterclockwise viewed from above. Which theorem applies directly?")
            # fourth entry: C does not lie in the xy-plane (it does lie in the tilted plane)
            meta = ("line_work", 3, True, False, True, F_sym)
            reasons = {
                OPT_FTLI: "Here $\\nabla\\times\\mathbf{F}\\neq\\mathbf{0}$, so $\\mathbf{F}$ is not conservative.",
                OPT_GREEN: "Green's Theorem is for curves in the $xy$-plane, but $C$ lies in a tilted plane.",
                OPT_DIV: "The Divergence Theorem is for flux across a closed surface, not circulation along a curve.",
            }
            why = r"$C$ is a closed curve in space that bounds the elliptical piece of the tilted plane inside the cylinder, and $\mathbf{F}$ is smooth on $\mathbb{R}^3$ with nonzero curl."
        ans = OPT_STOKES
        reasons[OPT_DIRECT] = "All hypotheses of Stokes' Theorem hold directly."
        sol = [
            why,
            r"Stokes' Theorem directly relates $\oint_C \mathbf{F}\cdot d\mathbf{r}$ and $\iint_S (\nabla\times\mathbf{F})\cdot\mathbf{n}\,dS$.",
            ans,
        ]
    elif target == "div":
        F_sym = [a * _X + sp.sin(_Y * _Z), b * _Y + sp.cos(_X * _Z), c * _Z + _X**2 * _Y]
        stem = (rf"Consider the flux integral $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS$, where "
                rf"$\mathbf{{F}}(x,y,z)={vec(F_sym)}$ and $S$ is the closed sphere $x^2+y^2+z^2={R**2}$, "
                rf"oriented outward. Which theorem applies directly to convert this into a triple integral?")
        ans = OPT_DIV
        meta = ("surf_flux", 3, True, False, True, F_sym)
        reasons = {
            OPT_FTLI: "FTLI applies to line integrals of conservative fields, not closed-surface flux.",
            OPT_GREEN: "Green's Theorem is a 2D theorem for curves in the plane, not surfaces in space.",
            OPT_STOKES: "Here $\\nabla\\cdot\\mathbf{F}\\neq 0$ (so $\\mathbf{F}$ is not a curl) and $S$ is a closed surface with no boundary curve.",
            OPT_DIRECT: "Because $S$ is closed and $\\mathbf{F}$ is smooth everywhere, the Divergence Theorem applies directly.",
        }
        sol = [
            r"$S$ is a closed outward-oriented surface in $\mathbb{R}^3$ and $\mathbf{F}$ is smooth throughout the enclosed ball.",
            r"The Divergence Theorem converts $\iint_S \mathbf{F}\cdot\mathbf{n}\,dS$ directly into $\iiint_D \nabla\cdot\mathbf{F}\,dV$.",
            ans,
        ]
    else:  # direct
        F_sym = [a * _X, b * _Y, c * _Z + d]
        stem = (rf"Consider the flux integral $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS$, where "
                rf"$\mathbf{{F}}(x,y,z)={vec(F_sym)}$ and $S$ is the open upper hemisphere "
                rf"$z=\sqrt{{{R**2}-x^2-y^2}}$ (excluding the base disk $z=0$), oriented upward. "
                rf"Which theorem applies directly as stated (without adding a cap or modifying $S$)?")
        ans = OPT_DIRECT
        meta = ("surf_flux", 3, False, False, True, F_sym)
        reasons = {
            OPT_FTLI: "FTLI applies to line integrals, not surface flux integrals.",
            OPT_GREEN: "Green's Theorem applies to 2D closed plane curves, not 3D open surfaces.",
            OPT_STOKES: "Because $\\nabla\\cdot\\mathbf{F}\\neq 0$, $\\mathbf{F}$ cannot be written as $\\nabla\\times\\mathbf{G}$, so Stokes' Theorem does not apply.",
            OPT_DIV: "The Divergence Theorem requires a closed surface, whereas $S$ is open.",
        }
        sol = [
            r"This is a 3D surface flux integral, ruling out FTLI and Green's Theorem.",
            rf"$S$ is open, ruling out direct use of the Divergence Theorem, and $\nabla\cdot\mathbf{{F}}={a+b+c}\neq 0$, so $\mathbf{{F}}$ is not a curl, ruling out Stokes' Theorem.",
            ans,
        ]

    distractor_opts = [o for o in ALL_OPTS if o != ans]

    def check():
        kind, dim, is_closed, is_planar, smooth, Fs = meta
        if dim == 3:
            curl = [
                sp.simplify(sp.diff(Fs[2], _Y) - sp.diff(Fs[1], _Z)),
                sp.simplify(sp.diff(Fs[0], _Z) - sp.diff(Fs[2], _X)),
                sp.simplify(sp.diff(Fs[1], _X) - sp.diff(Fs[0], _Y)),
            ]
            is_cons = all(comp == 0 for comp in curl)
            div = sp.simplify(sp.diff(Fs[0], _X) + sp.diff(Fs[1], _Y) + sp.diff(Fs[2], _Z))
            is_div_free = (div == 0)
        else:
            is_cons = (sp.simplify(sp.diff(Fs[1], _X) - sp.diff(Fs[0], _Y)) == 0)
            is_div_free = (sp.simplify(sp.diff(Fs[0], _X) + sp.diff(Fs[1], _Y)) == 0)

        ok_ftli = (kind == "line_work") and is_cons and smooth
        ok_green = (kind in ("line_work", "line_flux")) and (dim == 2) and is_closed and smooth and (not is_cons or kind == "line_flux")
        ok_stokes = (
            ((kind == "line_work") and (dim == 3) and is_closed and (not is_planar) and (not is_cons) and smooth)
            or ((kind == "surf_curl") and (dim == 3) and (not is_closed) and smooth)
            or ((kind == "surf_flux") and (dim == 3) and (not is_closed) and is_div_free and smooth)
        )
        ok_div = (kind == "surf_flux") and (dim == 3) and is_closed and smooth
        ok_direct = not (ok_ftli or ok_green or ok_stokes or ok_div)
        pred = {OPT_FTLI: ok_ftli, OPT_GREEN: ok_green, OPT_STOKES: ok_stokes, OPT_DIV: ok_div, OPT_DIRECT: ok_direct}
        return [pred[o] for o in [ans, *distractor_opts]]

    return Q(
        stem=stem,
        answer=ans,
        distractors=[(o, "theorem", reasons[o]) for o in distractor_opts],
        solution=sol,
        idea="Match an integral to a theorem by checking three things: curve vs surface, open vs closed, and special field properties (conservative or divergence-free).",
        hints=[
            r"First ask whether the integral is over a curve or a surface, and whether it lives in $\mathbb{R}^2$ or $\mathbb{R}^3$.",
            r"Then check whether the domain is closed and whether $\nabla\times\mathbf{F}=\mathbf{0}$ or $\nabla\cdot\mathbf{F}=0$.",
        ],
        check=check,
    )


# 13. Computational theorem selection: identify theorem and evaluate (Level 4, theorem-selection, multi-topic)
@family("surf_divergence.select_and_evaluate", ["theorem-selection", "divergence-theorem", "stokes", "greens-circulation", "ftli"],
        4, "multi-topic", 160, "Choose the right theorem and evaluate the integral")
def select_and_evaluate(rng):
    mode = rng.choice(["ftli", "green", "stokes", "div"])
    if mode == "ftli":
        while True:
            a, b, c, d = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
            x1, y1, z1 = rng.choice([1, 2]), rng.choice([1, 2]), rng.choice([1, 2])
            ans = sp.Integer(a * x1**2 * y1 + b * x1 * z1 + c * y1 + d * z1**2)
            w0 = -ans
            w1 = sp.Integer(2 * a * x1**2 * y1 + 2 * b * x1 * z1 + c * y1 + d * z1**2)
            w2 = sp.Integer(a * x1**2 * y1 + c * y1 + d * z1**2)
            w3 = sp.Integer(2 * a * x1 * y1 + b * z1 + a * x1**2 + c + b * x1 + 2 * d * z1)
            if ans != 0 and _all_distinct([ans, w0, w1, w2, w3]):
                break
        F_sym = [2 * a * _X * _Y + b * _Z, a * _X**2 + c, b * _X + 2 * d * _Z]
        phi_sym = a * _X**2 * _Y + b * _X * _Z + c * _Y + d * _Z**2

        def line_integrand(t):
            x = x1 * t * t
            y = y1 * math.sin(0.5 * math.pi * t)
            z = z1 * t**3
            dx = 2.0 * x1 * t
            dy = y1 * 0.5 * math.pi * math.cos(0.5 * math.pi * t)
            dz = 3.0 * z1 * t * t
            return (2 * a * x * y + b * z) * dx + (a * x * x + c) * dy + (b * x + 2 * d * z) * dz

        direct = _quad1d(line_integrand, 0.0, 1.0, panels=2)
        return Q(
            stem=(rf"Evaluate $\int_C \mathbf{{F}}\cdot d\mathbf{{r}}$ using an appropriate vector calculus theorem, "
                  rf"where $\mathbf{{F}}(x,y,z)={vec(F_sym)}$ and $C$ is parametrized by "
                  rf"$\mathbf{{r}}(t)=\langle {_co(x1)}t^2,\ {_co(y1)}\sin(\frac{{\pi}}{{2}}t),\ {_co(z1)}t^3\rangle$ for $0\le t\le 1$."),
            answer=ans,
            distractors=[
                (w0, "orientation", r"This subtracts in the wrong order: $\varphi(\mathbf{r}(0))-\varphi(\mathbf{r}(1))$."),
                (w1, "formula", "This adds the three component antiderivatives directly, double-counting shared terms in the potential."),
                (w2, "algebra", rf"This omits the cross term ${tex(b * _X * _Z)}$ from the potential function."),
                (w3, "concept", "This sums the components of $\\mathbf{F}$ at the endpoint instead of evaluating a potential function."),
            ],
            solution=[
                r"Check $\nabla\times\mathbf{F}=\mathbf{0}$ on $\mathbb{R}^3$, so $\mathbf{F}$ is conservative and the Fundamental Theorem for Line Integrals applies.",
                rf"A potential function is $\varphi(x,y,z)={tex(phi_sym)}$.",
                rf"The curve starts at $\mathbf{{r}}(0)=(0,0,0)$ and ends at $\mathbf{{r}}(1)=({x1},{y1},{z1})$.",
                rf"Hence $\int_C \mathbf{{F}}\cdot d\mathbf{{r}} = \varphi({x1},{y1},{z1})-\varphi(0,0,0) = {tex(ans)}$.",
            ],
            idea="When an open line integral has a complicated path, check if $\\nabla\\times\\mathbf{F}=\\mathbf{0}$ so the Fundamental Theorem for Line Integrals replaces the path with endpoints.",
            hints=[
                r"Do not substitute $\mathbf{r}(t)$ directly; first test whether $\mathbf{F}$ is conservative.",
                r"Find $\varphi$ with $\nabla\varphi=\mathbf{F}$ and evaluate $\varphi(\mathbf{r}(1))-\varphi(\mathbf{r}(0))$.",
            ],
            check=direct,
        )

    if mode == "green":
        while True:
            a, b = nz(rng, -4, 4), nz(rng, -4, 4)
            R = rng.choice([1, 2, 3])
            if a + b == 0 or a == b:
                continue
            ans = sp.Integer((b + a) * R**2) * sp.pi
            w0 = sp.Integer((b - a) * R**2) * sp.pi
            w1 = -ans
            w2 = sp.Integer(2 * (b + a) * R) * sp.pi
            w3 = 2 * ans
            if _all_distinct([ans, w0, w1, w2, w3]):
                break
        F_sym = [-a * _Y + sp.cos(_X**2), b * _X + sp.sin(_Y**2)]

        def green_line(t):
            x, y = R * math.cos(t), R * math.sin(t)
            dx, dy = -R * math.sin(t), R * math.cos(t)
            return (-a * y + math.cos(x * x)) * dx + (b * x + math.sin(y * y)) * dy

        direct = _quad1d(green_line, 0.0, 2.0 * math.pi, panels=6)
        return Q(
            stem=(rf"Evaluate $\oint_C \mathbf{{F}}\cdot d\mathbf{{r}}$ using an appropriate theorem, where "
                  rf"$\mathbf{{F}}(x,y)={vec(F_sym)}$ and $C$ is the circle $x^2+y^2={R**2}$ oriented counterclockwise."),
            answer=ans,
            distractors=[
                (w0, "sign", r"This computes $g_x+f_y$ instead of $g_x-f_y$ in Green's Theorem."),
                (w1, "orientation", "This negates the integral, as if the circle were oriented clockwise."),
                (w2, "formula", r"This multiplies the constant curl by circumference $2\pi R$ instead of disk area $\pi R^2$."),
                (w3, "calculation", rf"This forgets the factor $\frac{{1}}{{2}}$ in $\int_0^{{{R}}} r\,dr$, which doubles the area of the disk."),
            ],
            solution=[
                r"Since $C$ is a closed counterclockwise plane curve and $\mathbf{F}$ is smooth inside, apply Green's Theorem.",
                rf"Compute $g_x - f_y = {b} - ({-a}) = {b + a}$; the nonlinear single-variable terms vanish.",
                rf"Integrating the constant ${b + a}$ over the disk of radius ${R}$ gives $({b + a})\pi({R})^2 = {tex(ans)}$.",
            ],
            idea="Green's Theorem turns a closed 2D circulation integral into a double integral of $g_x-f_y$, eliminating any $x$-only term in $f$ and $y$-only term in $g$.",
            hints=[
                r"Notice $C$ is a closed plane curve and $\mathbf{F}$ has terms like $\cos(x^2)$ that disappear under $g_x-f_y$.",
                r"Apply Green's Theorem on the disk of radius $R$.",
            ],
            check=direct,
        )

    if mode == "stokes":
        while True:
            a, b, c = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -2, 2)
            R = rng.choice([1, 2, 3])
            if a + b == 0 or a == b:
                continue
            ans = sp.Integer((a + b) * R**2) * sp.pi
            w0 = sp.Integer((b - a) * R**2) * sp.pi
            w1 = -ans
            w2 = sp.Rational((a + b) * R**4, 2) * sp.pi
            w3 = sp.Integer(2 * (a + b) * R) * sp.pi
            if _all_distinct([ans, w0, w1, w2, w3]):
                break
        F_sym = [-a * _Y + _Z**3, b * _X + sp.cos(_Z), c * _X * _Y * _Z]
        # Independent check: direct 2D surface flux of curl(F) across the paraboloid S
        curl_num = lambda x, y, z: (c * x * z + math.sin(z), 3.0 * z * z - c * y * z, float(b + a))
        direct = _flux_paraboloid(curl_num, R, downward_open=True, sign=1, panels=2)
        return Q(
            stem=(rf"Evaluate $\iint_S (\nabla\times\mathbf{{F}})\cdot\mathbf{{n}}\,dS$ using an appropriate theorem, "
                  rf"where $\mathbf{{F}}(x,y,z)={vec(F_sym)}$ and $S$ is the open paraboloid "
                  rf"$z={R**2}-x^2-y^2$ for $z\ge 0$, oriented upward."),
            answer=ans,
            distractors=[
                (w0, "sign", rf"This makes a sign error in the curl component $g_x-f_y={b}-({-a})$, computing $g_x+f_y={b - a}$ instead."),
                (w1, "orientation", "This traverses the boundary circle clockwise instead of counterclockwise viewed from above."),
                (w2, "theorem", "This multiplies by the paraboloid volume instead of integrating over the boundary disk or circle."),
                (w3, "formula", r"This uses $2\pi R$ instead of $\pi R^2$ when evaluating the boundary integral."),
            ],
            solution=[
                rf"By Stokes' Theorem, $\iint_S (\nabla\times\mathbf{{F}})\cdot\mathbf{{n}}\,dS = \oint_C \mathbf{{F}}\cdot d\mathbf{{r}}$, where $C$ is $x^2+y^2={R**2},\ z=0$ oriented counterclockwise viewed from above.",
                rf"On $z=0$, $\mathbf{{F}}(x,y,0)={vec([-a * _Y, b * _X + 1, 0])}$.",
                rf"Parametrizing $x={_co(R)}\cos t,\ y={_co(R)}\sin t$ (or swapping $S$ for the flat disk $z=0$ where $(\nabla\times\mathbf{{F}})\cdot\mathbf{{k}}={a + b}$) gives $({a + b})\pi({R})^2 = {tex(ans)}$.",
            ],
            idea="Stokes' Theorem lets you replace the flux of $\\nabla\\times\\mathbf{F}$ through a curved open surface by a line integral around its boundary (or flux through a flat disk with the same boundary).",
            hints=[
                r"Because the integrand is already a curl on an open surface, apply Stokes' Theorem.",
                r"Use the boundary circle $x^2+y^2=R^2$ in $z=0$, where $z=0$ kills the complicated terms.",
            ],
            check=direct,
        )

    # mode == "div"
    while True:
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        R = rng.choice([1, 2, 3])
        m = a + b + c
        if m == 0 or a + b == 0:
            continue
        ans = sp.Rational(4 * m * R**3, 3) * sp.pi
        w0 = -ans
        w1 = sp.Integer(4 * m * R**2) * sp.pi
        w2 = sp.Rational(2 * m * R**3, 3) * sp.pi
        w3 = sp.Rational(4 * (a + b) * R**3, 3) * sp.pi
        if _all_distinct([ans, w0, w1, w2, w3]):
            break
    F_sym = [a * _X + sp.sin(_Y * _Z), b * _Y + sp.cos(_X * _Z), c * _Z + _X**2 * _Y]
    F_num = lambda x, y, z: (a * x + math.sin(y * z), b * y + math.cos(x * z), c * z + x * x * y)
    direct = _flux_sphere(F_num, R, sign=1, panels=2)
    return Q(
        stem=(rf"Evaluate $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS$ using an appropriate theorem, where "
              rf"$\mathbf{{F}}(x,y,z)={vec(F_sym)}$ and $S$ is the closed sphere $x^2+y^2+z^2={R**2}$, oriented outward."),
        answer=ans,
        distractors=[
            (w0, "orientation", "This reverses the sign of the outward flux."),
            (w1, "formula", r"This multiplies the constant divergence by surface area $4\pi R^2$ instead of volume $\frac{4}{3}\pi R^3$."),
            (w2, "region", "This uses the volume of a hemisphere instead of the full ball."),
            (w3, "calculation", rf"This omits the $z$-component derivative ${c}$ when computing $\nabla\cdot\mathbf{{F}}$."),
        ],
        solution=[
            r"Since $S$ is a closed outward-oriented surface and $\mathbf{F}$ is smooth everywhere, apply the Divergence Theorem.",
            rf"Compute $\nabla\cdot\mathbf{{F}} = {a}+({b})+({c}) = {m}$.",
            rf"Multiply by the volume $\frac{{4}}{{3}}\pi({R})^3$ of the ball to get ${tex(ans)}$.",
        ],
        idea="For flux through a closed surface in $\\mathbb{R}^3$, the Divergence Theorem reduces the integral to a triple integral of $\\nabla\\cdot\\mathbf{F}$.",
        hints=[
            r"The domain is a closed sphere and the integral is a surface flux integral—which big theorem applies?",
            r"Compute $\nabla\cdot\mathbf{F}$ and multiply by the volume of the enclosed ball.",
        ],
        check=direct,
    )


# 14. Find the first error in a 4-step flux solution (Level 5, theorem-selection, find-error)
@family("surf_divergence.find_error_flux", ["theorem-selection", "divergence-open", "divergence-theorem"],
        5, "find-error", 120, "Find the first error in a student's flux calculation")
def find_error_flux(rng):
    scenario = rng.choice(["open_hemi", "origin_sing", "stokes_not_curl", "cap_orientation"])
    R = rng.choice([2, 3])
    a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
    while a + b + c == 0:
        c = nz(rng, -3, 3)
    m = a + b + c
    d = nz(rng, -3, 3)
    k = nz(rng, -4, 4)

    if scenario == "open_hemi":
        # Ensure direct flux != -claimed so distractor D3 is cleanly false
        while sp.Rational(2 * m * R**3, 3) + d * R**2 == -sp.Rational(2 * m * R**3, 3):
            d = nz(rng, -3, 3)
        fx, fy, fz = a * _X, b * _Y, c * _Z + d
        vol_h = sp.Rational(2 * R**3, 3) * sp.pi
        claimed = sp.simplify(m * vol_h)
        stem = "\n".join([
            rf"A student evaluates the upward flux of $\mathbf{{F}}={vec([fx, fy, fz])}$ across the open upper hemisphere $S: z=\sqrt{{{R**2}-x^2-y^2}}$ as follows:",
            rf"- **Step 1:** $\nabla\cdot\mathbf{{F}} = {m}$.",
            rf"- **Step 2:** By the Divergence Theorem, $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS = \iiint_D ({m})\,dV$, where $D$ is the upper solid hemisphere.",
            rf"- **Step 3:** $\operatorname{{Vol}}(D) = \frac{{2}}{{3}}\pi({R})^3 = {tex(vol_h)}$.",
            rf"- **Step 4:** Therefore $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS = {tex(claimed)}$.",
            "",
            "Which option correctly identifies the first mathematical error?",
        ])
        opts = [
            "Step 2: the Divergence Theorem does not apply directly because $S$ is open and the missing base disk has nonzero flux.",
            rf"Step 1: the divergence of $\mathbf{{F}}$ should include the constant ${d}$.",
            rf"Step 3: the volume of the upper hemisphere of radius ${R}$ is $\frac{{4}}{{3}}\pi({R})^3$, not $\frac{{2}}{{3}}\pi({R})^3$.",
            "Step 4: an upward normal on the upper hemisphere requires negating the volume integral.",
            "Every step is mathematically valid and yields the correct flux.",
        ]
        d_meta = [
            ("calculation", "The partial derivative of a constant with respect to $z$ is $0$."),
            ("formula", "The volume of a hemisphere is half the ball volume, $\\frac{2}{3}\\pi R^3$."),
            ("orientation", "Upward on the upper hemisphere already agrees with the outward normal."),
            ("theorem", rf"The base disk has nonzero outward flux ${tex(-d * R**2 * sp.pi)}$, so ignoring it gives the wrong value for $S$."),
        ]
        sol = [
            rf"Step 1 is correct ($\nabla\cdot\mathbf{{F}}={m}$), and Step 3 is correct ($\operatorname{{Vol}}(D)={tex(vol_h)}$).",
            rf"Step 2 is the first error: $S$ is not closed, and its missing base disk $z=0$ has nonzero outward flux ${tex(-d * R**2 * sp.pi)}$.",
            opts[0],
        ]

        def check():
            Fn = lambda x, y, z: (float(a * x), float(b * y), float(c * z + d))
            true_div = sp.diff(fx, _X) + sp.diff(fy, _Y) + sp.diff(fz, _Z)
            direct_s = _flux_sphere(Fn, float(R), sign=1, phi_min=0.0, phi_max=math.pi / 2.0, panels=2)
            cap_f = _flux_disk_z(Fn, float(R), 0.0, sign=-1)
            cl = float(sp.N(claimed))
            return [
                (not _close(direct_s, cl)) and (not _close(cap_f, 0.0)),
                true_div != m,
                _close(2.0 * math.pi * R**3 / 3.0, 4.0 * math.pi * R**3 / 3.0),
                _close(direct_s, -cl),
                _close(direct_s, cl),
            ]

    elif scenario == "origin_sing":
        stem = "\n".join([
            rf"A student evaluates the outward flux of $\mathbf{{F}}=\frac{{{_co(k)}\mathbf{{r}}}}{{\lVert\mathbf{{r}}\rVert^3}}$ (where $\mathbf{{r}}=\langle x,y,z\rangle$) across the closed sphere $S: x^2+y^2+z^2={R**2}$ as follows:",
            rf"- **Step 1:** $S$ is closed, oriented outward, and bounds the ball $D$ of radius ${R}$.",
            r"- **Step 2:** For $(x,y,z)\neq(0,0,0)$, $\nabla\cdot\mathbf{F} = 0$.",
            r"- **Step 3:** By the Divergence Theorem, $\iint_S \mathbf{F}\cdot\mathbf{n}\,dS = \iiint_D 0\,dV$.",
            r"- **Step 4:** Evaluating the triple integral yields $0$.",
            "",
            "Which option correctly identifies the first mathematical error?",
        ])
        opts = [
            r"Step 3: the Divergence Theorem fails on $D$ because $\mathbf{F}$ is undefined at $(0,0,0)$ inside $D$.",
            "Step 1: a sphere is not a closed surface because it has no flat faces.",
            r"Step 2: the divergence of $\mathbf{F}$ away from the origin is nonzero.",
            rf"Step 4: the triple integral of $0$ over a ball of radius ${R}$ equals $4\pi({R})^2$.",
            "Every step is mathematically valid and yields the correct flux.",
        ]
        d_meta = [
            ("region", "A sphere is a smooth closed surface bounding a ball."),
            ("calculation", "Away from the origin, direct differentiation confirms $\\nabla\\cdot(\\mathbf{r}/\\lVert\\mathbf{r}\\rVert^3)=0$."),
            ("algebra", "The triple integral of the zero function over any bounded region is $0$."),
            ("theorem", rf"The true outward flux is $4\pi({k})\neq 0$, not $0$."),
        ]
        sol = [
            "Steps 1 and 2 are both true: $S$ is closed and $\\nabla\\cdot\\mathbf{F}=0$ away from $(0,0,0)$.",
            "Step 3 is the first error because $(0,0,0)$ lies inside $D$ where $\\mathbf{F}$ is singular, so the Divergence Theorem cannot be applied directly.",
            opts[0],
        ]

        def check():
            Fn = lambda x, y, z: (k * x / (x*x+y*y+z*z)**1.5, k * y / (x*x+y*y+z*z)**1.5, k * z / (x*x+y*y+z*z)**1.5)
            direct_s = _flux_sphere(Fn, float(R), sign=1, panels=2)
            r3 = (_X**2 + _Y**2 + _Z**2)**sp.Rational(3, 2)
            div_away = sp.simplify(sp.diff(k * _X / r3, _X) + sp.diff(k * _Y / r3, _Y) + sp.diff(k * _Z / r3, _Z))
            f_test = _flux_sphere(lambda x, y, z: (x, 0.0, 0.0), float(R), sign=1)
            return [
                (0 < R**2) and (div_away == 0) and (not _close(direct_s, 0.0)),
                not _close(f_test, 4.0 * math.pi * R**3 / 3.0),
                div_away != 0,
                _close(0.0, 4.0 * math.pi * R**2),
                _close(direct_s, 0.0),
            ]

    elif scenario == "stokes_not_curl":
        fx, fy, fz = a * _X, b * _Y, c * _Z
        stem = "\n".join([
            rf"A student evaluates the upward flux of $\mathbf{{F}}={vec([fx, fy, fz])}$ across the open paraboloid $S_1: z={R**2}-x^2-y^2$ ($z\ge 0$) as follows:",
            rf"- **Step 1:** The boundary of $S_1$ is the circle $C: x^2+y^2={R**2},\ z=0$, oriented counterclockwise viewed from above.",
            rf"- **Step 2:** The flat disk $S_2: x^2+y^2\le {R**2},\ z=0$ oriented upward has the same oriented boundary $C$.",
            r"- **Step 3:** By Stokes' Theorem, $\iint_{S_1}\mathbf{F}\cdot\mathbf{n}\,dS = \iint_{S_2}\mathbf{F}\cdot\mathbf{n}\,dS$.",
            r"- **Step 4:** On $S_2$, $z=0$ gives $\mathbf{F}\cdot\mathbf{k}=0$, so the flux is $0$.",
            "",
            "Which option correctly identifies the first mathematical error?",
        ])
        opts = [
            r"Step 3: Stokes' Theorem permits surface swapping only for curl fields (which must satisfy $\nabla\cdot\mathbf{F}=0$), whereas here $\nabla\cdot\mathbf{F}\neq 0$.",
            "Step 1: an upward normal on $S_1$ induces a clockwise orientation on $C$ viewed from above.",
            rf"Step 2: the disk $x^2+y^2\le {R**2},\ z=0$ does not have $C$ as its boundary.",
            r"Step 4: on the disk $z=0$, the component $\mathbf{F}\cdot\mathbf{k}$ is nonzero.",
            "Every step is mathematically valid and yields the correct flux.",
        ]
        d_meta = [
            ("orientation", "By the right-hand rule, an upward normal induces a counterclockwise boundary viewed from above."),
            ("region", "The circle $x^2+y^2=R^2$ in $z=0$ is indeed the boundary of the disk $x^2+y^2\\le R^2$ in $z=0$."),
            ("calculation", rf"At $z=0$, $\mathbf{{F}}\cdot\mathbf{{k}} = {c}(0) = 0$."),
            ("theorem", rf"The flux through $S_2$ is $0$, so the true upward flux across $S_1$ is the triple integral of $\nabla\cdot\mathbf{{F}}={m}$ over the solid between $S_2$ and $S_1$, which is ${tex(sp.Rational(m * R**4, 2) * sp.pi)}\neq 0$."),
        ]
        sol = [
            "Steps 1 and 2 correctly describe the shared oriented boundary $C$ of $S_1$ and $S_2$.",
            rf"Step 3 is the first error: surface independence holds for $\nabla\times\mathbf{{G}}$, which is always divergence-free, while here $\nabla\cdot\mathbf{{F}}={m}\neq 0$.",
            opts[0],
        ]

        def check():
            Fn = lambda x, y, z: (float(a * x), float(b * y), float(c * z))
            phi_s1 = _flux_paraboloid(Fn, float(R), downward_open=True, sign=1)
            phi_s2 = _flux_disk_z(Fn, float(R), 0.0, sign=1)
            rhr = _flux_paraboloid(lambda x, y, z: (0.0, 0.0, 2.0), float(R), downward_open=True, sign=1)
            xb, yb = R * math.cos(0.7), R * math.sin(0.7)
            return [
                (m != 0) and (not _close(phi_s1, phi_s2)),
                _close(rhr, -2.0 * math.pi * R**2),
                not _close(float(R * R) - xb * xb - yb * yb, 0.0),
                not _close(phi_s2, 0.0),
                _close(phi_s1, phi_s2),
            ]

    else:  # cap_orientation
        fx, fy, fz = a * _X, b * _Y, c * _Z + d
        div_int = sp.Rational(m * R**4, 2) * sp.pi
        cap_wrong = d * R**2 * sp.pi
        claimed = sp.simplify(div_int - cap_wrong)
        stem = "\n".join([
            rf"A student evaluates the upward flux of $\mathbf{{F}}={vec([fx, fy, fz])}$ across the open paraboloid $S: z={R**2}-x^2-y^2$ ($z\ge 0$) as follows:",
            rf"- **Step 1:** Close $S$ with the bottom disk $S_{{\text{{cap}}}}: x^2+y^2\le {R**2},\ z=0$, bounding the solid $D$.",
            rf"- **Step 2:** Compute $\iiint_D \nabla\cdot\mathbf{{F}}\,dV = {m}\cdot\frac{{\pi({R})^4}}{{2}} = {tex(div_int)}$.",
            rf"- **Step 3:** Compute the flux out of $D$ through the cap using $\mathbf{{n}}_{{\text{{cap}}}}=\langle 0,0,1\rangle$: $\iint_{{S_{{\text{{cap}}}}}}\mathbf{{F}}\cdot\mathbf{{n}}_{{\text{{cap}}}}\,dS = {tex(cap_wrong)}$.",
            rf"- **Step 4:** Subtract the cap flux from the triple integral to get ${tex(claimed)}$.",
            "",
            "Which option correctly identifies the first mathematical error?",
        ])
        opts = [
            r"Step 3: to orient $S\cup S_{\text{cap}}$ outward from $D$, the bottom disk must use $\mathbf{n}_{\text{cap}}=\langle 0,0,-1\rangle$, not $\langle 0,0,1\rangle$.",
            rf"Step 1: the disk $x^2+y^2\le {R**2},\ z=0$ does not close the paraboloid $S$.",
            rf"Step 2: the volume of the solid paraboloid $D$ is $\pi({R})^4$, not $\frac{{\pi({R})^4}}{{2}}$.",
            "Step 4: once the cap is oriented outward from $D$, its flux must be added to the triple integral instead of subtracted.",
            "Every step is mathematically valid and yields the correct flux.",
        ]
        d_meta = [
            ("region", "The paraboloid meets $z=0$ on $x^2+y^2=R^2$, so that disk closes it completely."),
            ("calculation", "Integrating $R^2-r^2$ in polar coordinates gives volume $\\frac{\\pi R^4}{2}$, half the cylinder."),
            ("algebra", "By $\\Phi_S + \\Phi_{\\text{cap}} = \\iiint_D \\nabla\\cdot\\mathbf{F}\\,dV$, the outward cap flux is subtracted."),
            ("orientation", "Using the wrong normal on the cap flipped the sign of the cap contribution."),
        ]
        sol = [
            "Steps 1 and 2 are both correct.",
            "Step 3 is the first error: the outward normal to $D$ along the bottom face $z=0$ points downward, $\\langle 0,0,-1\\rangle$.",
            opts[0],
        ]

        def check():
            Fn = lambda x, y, z: (float(a * x), float(b * y), float(c * z + d))
            direct_s = _flux_paraboloid(Fn, float(R), downward_open=True, sign=1)
            cap_out = _flux_disk_z(Fn, float(R), 0.0, sign=-1)
            cap_up = _flux_disk_z(Fn, float(R), 0.0, sign=1)
            di = float(sp.N(div_int))
            vol_d = _flux_paraboloid(lambda x, y, z: (0.0, 0.0, z), float(R), True, 1) + _flux_disk_z(lambda x, y, z: (0.0, 0.0, z), float(R), 0.0, -1)
            return [
                _close(direct_s + cap_out, di) and (not _close(cap_out, cap_up)),
                not _close(direct_s + cap_out, di),
                _close(vol_d, math.pi * R**4),
                _close(direct_s, di + cap_out),
                _close(direct_s, di - cap_up),
            ]

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(opts[i + 1], d_meta[i][0], d_meta[i][1]) for i in range(4)],
        solution=sol,
        idea="Checking a flux proof means verifying every theorem hypothesis in order: closed vs open, smoothness inside the solid, curl vs general field, and outward normal on every boundary piece.",
        hints=[
            r"Verify each step's algebra and geometry in order, checking whether the cited theorem's hypotheses truly hold.",
            r"Watch carefully for open surfaces, interior singularities, non-curl fields in Stokes' Theorem, and cap normal signs.",
        ],
        check=check,
    )


# 15. Unfamiliar transfer: sphere with off-center cavity via Divergence Theorem + centroid symmetry (Level 5, divergence-theorem, unfamiliar)
@family("surf_divergence.cavity_symmetry_flux", ["divergence-theorem", "divergence-open", "mass-center"],
        5, "unfamiliar", 165, "Flux out of a sphere with an off-center spherical cavity")
def cavity_symmetry_flux(rng):
    while True:
        R1, R2, d_choices = rng.choice([
            (1, 3, [-1, 1]),
            (1, 4, [-2, -1, 1, 2]),
            (2, 5, [-2, -1, 1, 2]),
        ])
        d = rng.choice(d_choices)
        axis = rng.choice(["x", "y", "z"])
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        if b + c == 0:
            continue
        p, q, s = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
        ans = sp.Rational(4, 3) * sp.pi * ((b + c) * (R2**3 - R1**3) - 2 * a * d * R1**3)
        w0 = sp.Rational(4, 3) * sp.pi * ((b + c) * (R2**3 - R1**3))
        w1 = sp.Rational(4, 3) * sp.pi * ((b + c) * (R2**3 - R1**3) + 2 * a * d * R1**3)
        w2 = sp.Rational(4, 3) * sp.pi * ((b + c) * (R2**3 + R1**3) + 2 * a * d * R1**3)
        w3 = sp.Rational(4, 3) * sp.pi * ((b + c) * (R2**3 - R1**3) - a * d * R1**3)
        if ans != 0 and _all_distinct([ans, w0, w1, w2, w3]):
            break

    if axis == "x":
        fx, fy, fz = a * _X**2 + p * _Y * _Z, b * _Y + q * _X * _Z, c * _Z + s * _X * _Y
        F_num = lambda x, y, z: (a * x * x + p * y * z, b * y + q * x * z, c * z + s * x * y)
        center = (float(d), 0.0, 0.0)
        cav_eq = tex((_X - d)**2 + _Y**2 + _Z**2)
        div_tex = tex(2 * a * _X + b + c)
        sq_tex = tex(a * _X**2)
        coord_sym = "x"
        center_str = f"({d},0,0)"
    elif axis == "y":
        fx, fy, fz = b * _X + p * _Y * _Z, a * _Y**2 + q * _X * _Z, c * _Z + s * _X * _Y
        F_num = lambda x, y, z: (b * x + p * y * z, a * y * y + q * x * z, c * z + s * x * y)
        center = (0.0, float(d), 0.0)
        cav_eq = tex(_X**2 + (_Y - d)**2 + _Z**2)
        div_tex = tex(2 * a * _Y + b + c)
        sq_tex = tex(a * _Y**2)
        coord_sym = "y"
        center_str = f"(0,{d},0)"
    else:
        fx, fy, fz = b * _X + p * _Y * _Z, c * _Y + q * _X * _Z, a * _Z**2 + s * _X * _Y
        F_num = lambda x, y, z: (b * x + p * y * z, c * y + q * x * z, a * z * z + s * x * y)
        center = (0.0, 0.0, float(d))
        cav_eq = tex(_X**2 + _Y**2 + (_Z - d)**2)
        div_tex = tex(2 * a * _Z + b + c)
        sq_tex = tex(a * _Z**2)
        coord_sym = "z"
        center_str = f"(0,0,{d})"

    # Direct surface flux: outward on outer sphere + inward (toward cavity center) on inner sphere
    direct = (_flux_sphere(F_num, float(R2), center=(0.0, 0.0, 0.0), sign=1, panels=2)
              + _flux_sphere(F_num, float(R1), center=center, sign=-1, panels=2))
    return Q(
        stem=(rf"Let $W$ be the solid region inside the sphere $S_2: x^2+y^2+z^2={R2**2}$ and outside the smaller "
              rf"cavity sphere $S_1: {cav_eq}={R1**2}$ (which lies strictly inside $S_2$). Let $S=S_2\cup S_1$ be the "
              rf"complete boundary of $W$, oriented outward from $W$ (outward on $S_2$ and inward toward ${center_str}$ on $S_1$). "
              rf"Find $\iint_S \mathbf{{F}}\cdot\mathbf{{n}}\,dS$ for $\mathbf{{F}}(x,y,z)={vec([fx, fy, fz])}$."),
        answer=ans,
        distractors=[
            (w0, "concept", rf"Symmetry makes $\iiint {coord_sym}\,dV=0$ on the centered outer ball, but NOT on the off-center cavity."),
            (w1, "sign", rf"Because $W=B_2\setminus B_1$, the integral of ${tex(2 * a)}{coord_sym}$ over the cavity $B_1$ must be subtracted, not added."),
            (w2, "orientation", "This adds the integral over the cavity ball instead of subtracting it."),
            (w3, "calculation", rf"The factor of $2$ was dropped when differentiating ${sq_tex}$."),
        ],
        solution=[
            rf"Since $S$ is the complete outward boundary of $W=B_2\setminus B_1$ and $\mathbf{{F}}$ is smooth, the Divergence Theorem gives $\iint_S\mathbf{{F}}\cdot\mathbf{{n}}\,dS = \iiint_{{B_2}}\nabla\cdot\mathbf{{F}}\,dV - \iiint_{{B_1}}\nabla\cdot\mathbf{{F}}\,dV$.",
            rf"Compute $\nabla\cdot\mathbf{{F}} = {div_tex}$.",
            rf"On the centered ball $B_2$ of volume $V_2=\frac{{4}}{{3}}\pi({R2})^3$, the average value of ${coord_sym}$ is $0$, so $\iiint_{{B_2}}\nabla\cdot\mathbf{{F}}\,dV = ({b + c})V_2$.",
            rf"On the shifted ball $B_1$ centered at ${center_str}$ of volume $V_1=\frac{{4}}{{3}}\pi({R1})^3$, the average value of ${coord_sym}$ is ${d}$, so $\iiint_{{B_1}}\nabla\cdot\mathbf{{F}}\,dV = \left({b + c} + ({tex(2 * a * d)})\right)V_1$.",
            rf"Subtracting gives $\frac{{4}}{{3}}\pi\left[({b + c})({R2**3}-{R1**3}) - ({tex(2 * a * d)})({R1**3})\right] = {tex(ans)}$.",
        ],
        idea="The Divergence Theorem turns flux out of a solid with a cavity into a difference of two ball integrals, and the centroid (average coordinate) evaluates linear terms on an off-center ball instantly.",
        hints=[
            r"Apply the Divergence Theorem to $W = B_2 \setminus B_1$ by subtracting the integral over the inner ball from the integral over the outer ball.",
            r"Recall that for any ball $B$ centered at $(x_0,y_0,z_0)$, $\iiint_B x\,dV = x_0\operatorname{Vol}(B)$ (and similarly for $y$ and $z$).",
        ],
        check=direct,
    )
