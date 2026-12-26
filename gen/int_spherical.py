"""Triple integrals, spherical coordinates, and centre of mass (Briggs 3rd ed., Purdue MA 26100)."""
import math
import mpmath
import sympy as sp
from gen.core import Q, family, tex


def _num(e):
    v = complex(sp.N(sp.sympify(e), 25))
    if abs(v.imag) > 1e-9 or v != v or abs(v) == float("inf"):
        raise ValueError(f"not a finite real: {e}")
    return v.real


def _same_val(a, b):
    if isinstance(a, sp.Tuple) or isinstance(b, sp.Tuple):
        return (
            isinstance(a, sp.Tuple)
            and isinstance(b, sp.Tuple)
            and len(a) == len(b)
            and all(_same_val(x, y) for x, y in zip(a, b))
        )
    x, y = _num(a), _num(b)
    return abs(x - y) <= 1e-6 * max(1.0, abs(x), abs(y))


def _all_distinct(vals):
    return all(not _same_val(vals[i], vals[j]) for i in range(len(vals)) for j in range(i))


def _mp_float(val):
    return sp.Float(mpmath.nstr(val, 16))


# Why the angular factor is off by 2 in the full, upper-half and first-octant regions
_ANGLE_WHY = {
    "full": r"This stops $\varphi$ at $\frac{\pi}{2}$ instead of $\pi$, which covers only the upper half.",
    "hemi": r"This lets $\varphi$ run to $\pi$ instead of stopping at $\frac{\pi}{2}$, which adds the lower half.",
    "octant": r"This lets $\varphi$ run to $\pi$ instead of stopping at $\frac{\pi}{2}$, which adds the matching piece below the $xy$-plane.",
}


# 1. Level 1 | compute | spherical
@family("int_spherical.point_to_spherical", ["spherical", "pre-trig"], 1, "compute", 90, "Cartesian point to spherical coordinates")
def point_to_spherical(rng):
    phi_choices = [sp.pi / 6, sp.pi / 3, 2 * sp.pi / 3, 5 * sp.pi / 6]
    theta_for_half = [2 * sp.pi / 3, 3 * sp.pi / 4, 5 * sp.pi / 6, 7 * sp.pi / 6, 5 * sp.pi / 4, 4 * sp.pi / 3]
    theta_for_root3 = [2 * sp.pi / 3, 5 * sp.pi / 6, 7 * sp.pi / 6, 4 * sp.pi / 3]
    while True:
        rho = sp.Integer(rng.choice([2, 4, 6, 8]))
        phi = rng.choice(phi_choices)
        theta = rng.choice(theta_for_half if phi in (sp.pi / 6, 5 * sp.pi / 6) else theta_for_root3)
        if theta == phi:
            continue
        r = sp.simplify(rho * sp.sin(phi))
        x = sp.simplify(r * sp.cos(theta))
        y = sp.simplify(r * sp.sin(theta))
        z = sp.simplify(rho * sp.cos(phi))
        ans = sp.Tuple(rho, phi, theta)
        if phi < sp.pi / 2:
            phi_alt = sp.pi / 2 - phi
            phi_alt_cat = "coordinates"
            phi_alt_why = r"This measures $\varphi$ from the $xy$-plane instead of the positive $z$-axis."
        else:
            phi_alt = sp.pi - phi
            phi_alt_cat = "sign"
            phi_alt_why = r"This ignores that $z < 0$ and uses $\arccos(|z|/\rho)$ instead of an angle past $\pi/2$."
        theta_bad = sp.simplify(theta - sp.pi if theta >= sp.pi else theta + sp.pi)
        d1 = sp.Tuple(rho, phi_alt, theta)
        d2 = sp.Tuple(rho, theta, phi)
        d3 = sp.Tuple(r, phi, theta)
        d4 = sp.Tuple(rho, phi, theta_bad)
        if _all_distinct([ans, d1, d2, d3, d4]):
            break
    # Independent recomputation directly from Cartesian coordinates (x, y, z)
    rho_c = sp.sqrt(x**2 + y**2 + z**2)
    phi_c = sp.acos(sp.Matrix([x, y, z]).dot(sp.Matrix([0, 0, 1])) / rho_c)
    theta_c = sp.atan2(y, x)
    if float(sp.N(theta_c)) < 0:
        theta_c += 2 * sp.pi
    chk = sp.Tuple(rho_c, phi_c, theta_c)
    return Q(
        stem=(
            rf"Find the spherical coordinates $(\rho, \varphi, \theta)$ of the Cartesian point "
            rf"$P({tex(x)}, {tex(y)}, {tex(z)})$, using $\rho \ge 0$, $0 \le \varphi \le \pi$ "
            rf"(measured from the positive $z$-axis), and $0 \le \theta < 2\pi$."
        ),
        answer=ans,
        distractors=[
            (d1, phi_alt_cat, phi_alt_why),
            (d2, "coordinates", r"This swaps $\varphi$ and $\theta$, giving $(\rho, \theta, \varphi)$ instead of $(\rho, \varphi, \theta)$."),
            (d3, "coordinates", r"This uses the cylindrical radius $r = \sqrt{x^2+y^2}$ instead of the spherical radius $\rho$."),
            (d4, "coordinates", r"This uses $\arctan(y/x)$ without adjusting $\theta$ for the quadrant where $x < 0$."),
        ],
        solution=[
            rf"Distance from the origin: $\rho = \sqrt{{x^2+y^2+z^2}} = \sqrt{{({tex(x)})^2 + ({tex(y)})^2 + ({tex(z)})^2}} = {tex(rho)}$.",
            rf"Polar angle from the positive $z$-axis: $\cos\varphi = \frac{{z}}{{\rho}} = {tex(sp.simplify(z / rho))}$, so $\varphi = {tex(phi)}$.",
            rf"In the $xy$-plane, $x = {tex(x)} < 0$ and $y = {tex(y)}$, so the point lies in the {'second' if y > 0 else 'third'} quadrant. With $\tan\theta = \frac{{y}}{{x}} = {tex(sp.simplify(y / x))}$, this gives $\theta = {tex(theta)}$.",
            rf"The spherical coordinates are $(\rho, \varphi, \theta) = {tex(ans)}$.",
        ],
        idea=r"In Briggs notation $(\rho, \varphi, \theta)$, $\rho$ is the distance from the origin, $\varphi \in [0, \pi]$ is measured from the positive $z$-axis via $\cos\varphi = z/\rho$, and $\theta$ is the polar angle in the $xy$-plane.",
        hints=[
            r"First compute $\rho = \sqrt{x^2+y^2+z^2}$ and then solve $\cos\varphi = z/\rho$ with $0 \le \varphi \le \pi$.",
            r"Check the signs of $x$ and $y$ in the $xy$-plane before choosing $\theta \in [0, 2\pi)$.",
        ],
        check=chk,
    )


# 2. Level 1 | concept | spherical
@family("int_spherical.plane_z_equation", ["spherical", "planes"], 1, "concept", 75, "Horizontal plane z = c in spherical coordinates")
def plane_z_equation(rng):
    k = rng.randint(2, 8)
    sign = rng.choice([1, -1])
    c = sign * k
    if c > 0:
        opts = [
            rf"$\rho = {k}\sec\varphi$ for $0 \le \varphi < \frac{{\pi}}{{2}}$",
            rf"$\rho = {k}\csc\varphi$ for $0 < \varphi < \pi$",
            rf"$\rho = {k}\cos\varphi$ for $0 \le \varphi \le \frac{{\pi}}{{2}}$",
            rf"$\rho = {k}\sin\varphi$ for $0 \le \varphi \le \pi$",
            rf"$\rho = {k}\sec\varphi$ for $\frac{{\pi}}{{2}} < \varphi \le \pi$",
        ]
        reasons = [
            ("coordinates", rf"Using $\csc\varphi$ corresponds to $r = \rho\sin\varphi = {k}$, which is the vertical cylinder $x^2+y^2 = {k**2}$."),
            ("algebra", r"Multiplying by $\cos\varphi$ instead of dividing produces a sphere resting on the $xy$-plane, not a plane."),
            ("coordinates", r"This replaces $\cos\varphi$ with $\sin\varphi$ and multiplies instead of dividing."),
            ("region", r"For $\frac{\pi}{2} < \varphi \le \pi$, $\sec\varphi$ is negative, which violates $\rho \ge 0$."),
        ]
        sol = [
            rf"Substitute $z = \rho\cos\varphi$ into $z = {k}$ to obtain $\rho\cos\varphi = {k}$.",
            rf"Since $\rho \ge 0$ and ${k} > 0$, we need $\cos\varphi > 0$, which restricts $\varphi$ to $0 \le \varphi < \frac{{\pi}}{{2}}$.",
            rf"Dividing by $\cos\varphi$ gives {opts[0]}.",
        ]
        specs = [
            (lambda p: k / math.cos(p), 0.0, math.pi / 2),
            (lambda p: k / math.sin(p), 0.0, math.pi),
            (lambda p: k * math.cos(p), 0.0, math.pi / 2),
            (lambda p: k * math.sin(p), 0.0, math.pi),
            (lambda p: k / math.cos(p), math.pi / 2, math.pi),
        ]
    else:
        opts = [
            rf"$\rho = -{k}\sec\varphi$ for $\frac{{\pi}}{{2}} < \varphi \le \pi$",
            rf"$\rho = {k}\sec\varphi$ for $\frac{{\pi}}{{2}} < \varphi \le \pi$",
            rf"$\rho = -{k}\csc\varphi$ for $0 < \varphi < \pi$",
            rf"$\rho = -{k}\cos\varphi$ for $\frac{{\pi}}{{2}} \le \varphi \le \pi$",
            rf"$\rho = -{k}\sec\varphi$ for $0 \le \varphi < \frac{{\pi}}{{2}}$",
        ]
        reasons = [
            ("sign", rf"On $(\frac{{\pi}}{{2}}, \pi]$ we have $\sec\varphi < 0$, so $+{k}\sec\varphi$ gives negative values of $\rho$."),
            ("coordinates", r"This confuses $z = \rho\cos\varphi$ with $r = \rho\sin\varphi$ and yields negative $\rho$."),
            ("algebra", r"Multiplying by $\cos\varphi$ instead of dividing describes a sphere below the $xy$-plane, not a plane."),
            ("region", rf"On $[0, \frac{{\pi}}{{2}})$ we have $\sec\varphi > 0$, so $-{k}\sec\varphi < 0$ violates $\rho \ge 0$."),
        ]
        sol = [
            rf"Substitute $z = \rho\cos\varphi$ into $z = -{k}$ to obtain $\rho\cos\varphi = -{k}$.",
            rf"Because $\rho \ge 0$ and $-{k} < 0$, we must have $\cos\varphi < 0$, so $\frac{{\pi}}{{2}} < \varphi \le \pi$.",
            rf"Dividing by $\cos\varphi$ gives {opts[0]}.",
        ]
        specs = [
            (lambda p: -k / math.cos(p), math.pi / 2, math.pi),
            (lambda p: k / math.cos(p), math.pi / 2, math.pi),
            (lambda p: -k / math.sin(p), 0.0, math.pi),
            (lambda p: -k * math.cos(p), math.pi / 2, math.pi),
            (lambda p: -k / math.cos(p), 0.0, math.pi / 2),
        ]

    def check():
        out = []
        for fn, a, b in specs:
            phis = [a + (b - a) * t for t in (0.15, 0.3, 0.5, 0.7, 0.85)]
            ok = all(fn(p) > 0 and abs(fn(p) * math.cos(p) - c) < 1e-9 for p in phis)
            out.append(ok)
        return out

    return Q(
        stem=(
            rf"Which spherical equation (with $\rho \ge 0$ and $0 \le \varphi \le \pi$ measured from the positive $z$-axis) "
            rf"describes the horizontal plane $z = {c}$?"
        ),
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=sol,
        idea=r"Because $z = \rho\cos\varphi$, a horizontal plane $z = c$ becomes $\rho = c\sec\varphi$, with $\varphi$ restricted so that $\rho \ge 0$.",
        hints=[
            r"Express $z$ in spherical coordinates and solve for $\rho$.",
            r"Check the sign of $\cos\varphi$ so that $\rho$ remains non-negative.",
        ],
        check=check,
    )


# 3. Level 1 | concept | mass-center
@family("int_spherical.com_symmetry_concept", ["mass-center"], 1, "concept", 75, "Centre of mass from geometric and density symmetry")
def com_symmetry_concept(rng):
    solid_kind = rng.choice(["ball", "cube"])
    R = rng.choice([2, 3, 4])
    u, v, w = rng.choice([("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y")])
    s = rng.choice([1, -1])
    k = rng.choice([1, 2])
    m = rng.choice([1, 2])
    C = k * R + rng.randint(1, 4)

    xs, ys, zs = sp.symbols("x y z", real=True)
    sym_map = {"x": xs, "y": ys, "z": zs}
    delta = C + s * k * sym_map[u] + m * sym_map[v] ** 2
    ineq = ">" if s > 0 else "<"
    opp_ineq = "<" if s > 0 else ">"

    if solid_kind == "ball":
        solid_desc = rf"the solid ball $E = \{{(x,y,z) : x^2 + y^2 + z^2 \le {R**2}\}}$"
    else:
        solid_desc = rf"the solid cube $E = [-{R}, {R}] \times [-{R}, {R}] \times [-{R}, {R}]$"

    opts = [
        rf"$\bar{{{u}}} {ineq} 0$, while $\bar{{{v}}} = 0$ and $\bar{{{w}}} = 0$.",
        r"$\bar{x} = \bar{y} = \bar{z} = 0$, because the solid $E$ is symmetric about the origin.",
        rf"$\bar{{{u}}} {opp_ineq} 0$, while $\bar{{{v}}} = 0$ and $\bar{{{w}}} = 0$.",
        rf"$\bar{{{u}}} {ineq} 0$ and $\bar{{{v}}} > 0$, while $\bar{{{w}}} = 0$.",
        r"All three coordinates $\bar{x}$, $\bar{y}$, and $\bar{z}$ are nonzero because the density is not constant.",
    ]

    def check():
        if solid_kind == "cube":
            M = sp.integrate(delta, (xs, -R, R), (ys, -R, R), (zs, -R, R))
            cx = sp.integrate(xs * delta, (xs, -R, R), (ys, -R, R), (zs, -R, R)) / M
            cy = sp.integrate(ys * delta, (xs, -R, R), (ys, -R, R), (zs, -R, R)) / M
            cz = sp.integrate(zs * delta, (xs, -R, R), (ys, -R, R), (zs, -R, R)) / M
        else:
            rho, phi, th = sp.symbols("rho phi th", real=True, positive=True)
            subs = {
                xs: rho * sp.sin(phi) * sp.cos(th),
                ys: rho * sp.sin(phi) * sp.sin(th),
                zs: rho * sp.cos(phi),
            }
            jac = rho**2 * sp.sin(phi)
            d_sph = sp.expand(delta.subs(subs) * jac)
            M = sp.integrate(d_sph, (rho, 0, R), (phi, 0, sp.pi), (th, 0, 2 * sp.pi))
            cx = sp.integrate(sp.expand(subs[xs] * d_sph), (rho, 0, R), (phi, 0, sp.pi), (th, 0, 2 * sp.pi)) / M
            cy = sp.integrate(sp.expand(subs[ys] * d_sph), (rho, 0, R), (phi, 0, sp.pi), (th, 0, 2 * sp.pi)) / M
            cz = sp.integrate(sp.expand(subs[zs] * d_sph), (rho, 0, R), (phi, 0, sp.pi), (th, 0, 2 * sp.pi)) / M
        vals = {"x": cx, "y": cy, "z": cz}
        u_pos = vals[u] > 0 if s > 0 else vals[u] < 0
        u_opp = vals[u] < 0 if s > 0 else vals[u] > 0
        return [
            bool(u_pos and vals[v] == 0 and vals[w] == 0),
            bool(vals["x"] == 0 and vals["y"] == 0 and vals["z"] == 0),
            bool(u_opp and vals[v] == 0 and vals[w] == 0),
            bool(u_pos and vals[v] > 0 and vals[w] == 0),
            bool(vals["x"] != 0 and vals["y"] != 0 and vals["z"] != 0),
        ]

    return Q(
        stem=(
            rf"Consider {solid_desc} with positive density $\delta(x,y,z) = {tex(delta)}$. "
            rf"Which statement about its center of mass $(\bar{{x}}, \bar{{y}}, \bar{{z}})$ must be true?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "concept", r"Geometric symmetry of $E$ alone is not enough; the density $\delta$ must also be symmetric."),
            (opts[2], "sign", r"The center of mass shifts toward the side with larger density, not smaller density."),
            (opts[3], "concept", rf"Because ${v}^2$ is even in ${v}$, the density is still symmetric across ${v} = 0$, so $\bar{{{v}}} = 0$."),
            (opts[4], "concept", r"A non-constant density still produces zero center-of-mass coordinates along axes of symmetry."),
        ],
        solution=[
            rf"Both $E$ and $\delta(x,y,z) = {tex(delta)}$ are unchanged when ${v} \mapsto -{v}$ or ${w} \mapsto -{w}$, so the integrands ${v}\delta$ and ${w}\delta$ are odd and integrate to $0$, giving $\bar{{{v}}} = 0$ and $\bar{{{w}}} = 0$.",
            rf"Along the ${u}$-axis, $\delta$ is strictly greater where ${u} {ineq} 0$ than at the mirror point $-{u}$, so the mass is weighted toward ${u} {ineq} 0$.",
            rf"Therefore, {opts[0]}",
        ],
        idea=r"Symmetry forces a center-of-mass coordinate to be zero only when BOTH the solid and the density function are symmetric across that coordinate plane.",
        hints=[
            r"Check which coordinate sign flips leave BOTH the region $E$ and the formula for $\delta(x,y,z)$ unchanged.",
            rf"Compare the density at a point with ${u} > 0$ against the mirror point with $-{u}$ to determine the sign of $\bar{{{u}}}$.",
        ],
        check=check,
    )


# 4. Level 2 | region | spherical
@family("int_spherical.phi_cone_region", ["spherical", "quadrics"], 2, "region", 90, "Spherical bounds for cone-and-sphere solids")
def phi_cone_region(rng):
    cones = [
        (sp.pi / 6, sp.sqrt(3), r"\sqrt{3}\sqrt{x^2+y^2}"),
        (sp.pi / 3, 1 / sp.sqrt(3), r"\frac{1}{\sqrt{3}}\sqrt{x^2+y^2}"),
    ]
    phi0, m_expr, cone_tex = rng.choice(cones)
    phi_c = sp.pi / 2 - phi0
    R = rng.choice([2, 3, 4, 5])
    side = rng.choice(["above", "below"])
    sec_key, th_max, sec_text = rng.choice([
        ("full", 2 * sp.pi, ""),
        ("octant", sp.pi / 2, r" in the first octant ($x \ge 0$, $y \ge 0$, $z \ge 0$)"),
        ("ypos", sp.pi, r" with $y \ge 0$"),
    ])

    if side == "above":
        stem = (
            rf"Which spherical inequalities (with $\varphi$ measured from the positive $z$-axis) describe the solid "
            rf"inside the sphere $x^2+y^2+z^2 = {R**2}$ and above the cone $z = {cone_tex}${sec_text}?"
        )
        boxes = [
            (0, R, sp.Integer(0), phi0, sp.Integer(0), th_max),
            (0, R, sp.Integer(0), phi_c, sp.Integer(0), th_max),
            (0, R, phi0, sp.pi / 2, sp.Integer(0), th_max),
            (0, R, phi_c, sp.pi / 2, sp.Integer(0), th_max),
            (0, R**2, sp.Integer(0), phi0, sp.Integer(0), th_max),
        ]
        reasons = [
            ("coordinates", r"This measures the cone angle from the $xy$-plane instead of the positive $z$-axis."),
            ("region", r"These $\varphi$-bounds describe the region below the cone and above the $xy$-plane, not above the cone."),
            ("region", r"This both measures the cone angle from the $xy$-plane and takes the region below the cone."),
            ("formula", rf"The sphere $x^2+y^2+z^2 = {R**2}$ has radius $\rho = {R}$, not $\rho = {R**2}$."),
        ]
        sol_phi = rf"Because the region lies above the cone (closer to the positive $z$-axis), $0 \le \varphi \le {tex(phi0)}$."
    else:
        stem = (
            rf"Which spherical inequalities (with $\varphi$ measured from the positive $z$-axis) describe the solid "
            rf"inside the sphere $x^2+y^2+z^2 = {R**2}$, above the $xy$-plane ($z \ge 0$), and below the cone "
            rf"$z = {cone_tex}${sec_text}?"
        )
        boxes = [
            (0, R, phi0, sp.pi / 2, sp.Integer(0), th_max),
            (0, R, phi_c, sp.pi / 2, sp.Integer(0), th_max),
            (0, R, sp.Integer(0), phi0, sp.Integer(0), th_max),
            (0, R, sp.Integer(0), phi_c, sp.Integer(0), th_max),
            (0, R**2, phi0, sp.pi / 2, sp.Integer(0), th_max),
        ]
        reasons = [
            ("coordinates", r"This measures the cone angle from the $xy$-plane instead of the positive $z$-axis."),
            ("region", r"These $\varphi$-bounds describe the region above the cone, not below it."),
            ("region", r"This both takes the region above the cone and uses the complementary angle from the $xy$-plane."),
            ("formula", rf"The sphere $x^2+y^2+z^2 = {R**2}$ has radius $\rho = {R}$, not $\rho = {R**2}$."),
        ]
        sol_phi = rf"Because the region lies between the cone and the $xy$-plane ($\varphi = \frac{{\pi}}{{2}}$), ${tex(phi0)} \le \varphi \le \frac{{\pi}}{{2}}$."

    opts = [
        rf"$0 \le \rho \le {r2},\quad {tex(p1)} \le \varphi \le {tex(p2)},\quad 0 \le \theta \le {tex(t2)}$"
        for (_, r2, p1, p2, _, t2) in boxes
    ]

    def check():
        m_f = float(sp.N(m_expr))
        th_f = float(sp.N(th_max))
        with mpmath.workdps(18):
            r_int = mpmath.mpf(R) / mpmath.sqrt(1 + mpmath.mpf(m_f) ** 2)
            v_above = th_f * mpmath.quad(lambda r: r * (mpmath.sqrt(R**2 - r**2) - m_f * r), [0, r_int])
            v_hemi = mpmath.mpf(th_f) * R**3 / 3
            v_target = float(v_above if side == "above" else v_hemi - v_above)

        def in_solid(x, y, z):
            if x * x + y * y + z * z > R * R + 1e-9 or z < -1e-9:
                return False
            r_xy = math.hypot(x, y)
            if side == "above" and z < m_f * r_xy - 1e-9:
                return False
            if side == "below" and z > m_f * r_xy + 1e-9:
                return False
            if sec_key == "octant" and (x < -1e-9 or y < -1e-9):
                return False
            if sec_key == "ypos" and y < -1e-9:
                return False
            return True

        res = []
        for r1, r2, p1, p2, t1, t2 in boxes:
            p1f, p2f, t1f, t2f = float(sp.N(p1)), float(sp.N(p2)), float(sp.N(t1)), float(sp.N(t2))
            subset = True
            for ir in (0.2, 0.55, 0.9):
                rv = r1 + (r2 - r1) * ir
                for ip in (0.2, 0.5, 0.8):
                    pv = p1f + (p2f - p1f) * ip
                    for it in (0.2, 0.5, 0.8):
                        tv = t1f + (t2f - t1f) * it
                        x = rv * math.sin(pv) * math.cos(tv)
                        y = rv * math.sin(pv) * math.sin(tv)
                        z = rv * math.cos(pv)
                        if not in_solid(x, y, z):
                            subset = False
                            break
            v_box = (r2**3 - r1**3) / 3.0 * (math.cos(p1f) - math.cos(p2f)) * (t2f - t1f)
            res.append(subset and abs(v_box - v_target) < 1e-6 * v_target)
        return res

    return Q(
        stem=stem,
        answer=opts[0],
        distractors=[(opts[i + 1], reasons[i][0], reasons[i][1]) for i in range(4)],
        solution=[
            rf"The sphere $x^2+y^2+z^2 = {R**2}$ gives $0 \le \rho \le {R}$.",
            rf"On the cone $z = {cone_tex}$, $\rho\cos\varphi = {tex(m_expr)}\rho\sin\varphi$, so $\cot\varphi = {tex(m_expr)}$ and $\varphi = {tex(phi0)}$.",
            sol_phi,
            rf"Combining with $0 \le \theta \le {tex(th_max)}$ gives {opts[0]}.",
        ],
        idea=r"In spherical coordinates, a cone $z = m\sqrt{x^2+y^2}$ has constant angle $\varphi$ satisfying $\cot\varphi = m$ (equivalently $\tan\varphi = 1/m$), measured down from the positive $z$-axis.",
        hints=[
            r"Substitute $z = \rho\cos\varphi$ and $\sqrt{x^2+y^2} = \rho\sin\varphi$ into the cone equation to find $\tan\varphi$.",
            r"Remember that $\varphi = 0$ is the positive $z$-axis and $\varphi = \frac{\pi}{2}$ is the $xy$-plane.",
        ],
        check=check,
    )


# 5. Level 2 | compute | spherical
@family("int_spherical.ice_cream_cone_integral", ["spherical", "triple-integrals"], 2, "compute", 120, "Spherical integral over an ice-cream cone solid")
def ice_cream_cone_integral(rng):
    cones = [
        (sp.pi / 6, sp.sqrt(3), r"\sqrt{3}\sqrt{x^2+y^2}"),
        (sp.pi / 3, 1 / sp.sqrt(3), r"\frac{1}{\sqrt{3}}\sqrt{x^2+y^2}"),
    ]
    while True:
        phi0, m_expr, cone_tex = rng.choice(cones)
        phi_c = sp.pi / 2 - phi0
        R = sp.Integer(rng.choice([2, 3, 4]))
        c = sp.Integer(rng.choice([1, 2, 3]))
        sec_key, th_max, sec_text = rng.choice([
            ("full", 2 * sp.pi, ""),
            ("octant", sp.pi / 2, r" in the first octant ($x \ge 0$, $y \ge 0$, $z \ge 0$)"),
        ])
        kind_f = rng.choice(["rho", "rho2", "z"])
        coef_tex = "" if c == 1 else f"{c}"
        if kind_f == "rho":
            f_tex = rf"{coef_tex}\sqrt{{x^2+y^2+z^2}}"
            ans = sp.simplify(c * th_max * R**4 / 4 * (1 - sp.cos(phi0)))
            d1 = sp.simplify(c * th_max * R**3 / 3 * (1 - sp.cos(phi0)))
            d2 = sp.simplify(c * th_max * R**2 / 2 * (1 - sp.cos(phi0)))
            d3 = sp.simplify(c * th_max * R**4 / 4 * (1 - sp.cos(phi_c)))
            d4 = sp.simplify(c * th_max * R**4 / 4)
            sph_integrand_tex = rf"{coef_tex}\rho^3\sin\varphi"
            phi_step = rf"\int_0^{{{tex(phi0)}}}\sin\varphi\,d\varphi = 1 - \cos\left({tex(phi0)}\right) = {tex(sp.simplify(1 - sp.cos(phi0)))}"
            rho_step = rf"\int_0^{{{R}}} {coef_tex}\rho^3\,d\rho = {tex(sp.Rational(c * R**4, 4))}"
        elif kind_f == "rho2":
            f_tex = rf"{coef_tex}(x^2+y^2+z^2)"
            ans = sp.simplify(c * th_max * R**5 / 5 * (1 - sp.cos(phi0)))
            d1 = sp.simplify(c * th_max * R**4 / 4 * (1 - sp.cos(phi0)))
            d2 = sp.simplify(c * th_max * R**3 / 3 * (1 - sp.cos(phi0)))
            d3 = sp.simplify(c * th_max * R**5 / 5 * (1 - sp.cos(phi_c)))
            d4 = sp.simplify(c * th_max * R**5 / 5)
            sph_integrand_tex = rf"{coef_tex}\rho^4\sin\varphi"
            phi_step = rf"\int_0^{{{tex(phi0)}}}\sin\varphi\,d\varphi = 1 - \cos\left({tex(phi0)}\right) = {tex(sp.simplify(1 - sp.cos(phi0)))}"
            rho_step = rf"\int_0^{{{R}}} {coef_tex}\rho^4\,d\rho = {tex(sp.Rational(c * R**5, 5))}"
        else:
            f_tex = rf"{coef_tex}z"
            ans = sp.simplify(c * th_max * R**4 / 4 * sp.sin(phi0) ** 2 / 2)
            d1 = sp.simplify(c * th_max * R**3 / 3 * sp.sin(phi0) ** 2 / 2)
            d2 = sp.simplify(c * th_max * R**2 / 2 * sp.sin(phi0) ** 2 / 2)
            d3 = sp.simplify(c * th_max * R**4 / 4 * sp.sin(phi_c) ** 2 / 2)
            d4 = sp.simplify(c * th_max * R**4 / 4 * sp.Rational(1, 2))
            sph_integrand_tex = rf"{coef_tex}\rho^3\sin\varphi\cos\varphi"
            phi_step = rf"\int_0^{{{tex(phi0)}}}\sin\varphi\cos\varphi\,d\varphi = \frac{{1}}{{2}}\sin^2\left({tex(phi0)}\right) = {tex(sp.simplify(sp.sin(phi0)**2 / 2))}"
            rho_step = rf"\int_0^{{{R}}} {coef_tex}\rho^3\,d\rho = {tex(sp.Rational(c * R**4, 4))}"
        if _all_distinct([ans, d1, d2, d3, d4]):
            break

    # Independent check in cylindrical coordinates via smooth 2D quadrature
    with mpmath.workdps(18):
        m_f = mpmath.mpf(float(sp.N(m_expr)))
        R_f = mpmath.mpf(int(R))
        c_f = mpmath.mpf(int(c))
        th_f = mpmath.mpf(float(sp.N(th_max)))
        z_int = R_f / mpmath.sqrt(1 + 1 / m_f**2)

        def f_cyl(r2, z):
            if kind_f == "rho":
                return c_f * mpmath.sqrt(r2 + z * z)
            if kind_f == "rho2":
                return c_f * (r2 + z * z)
            return c_f * z

        part1 = mpmath.quad(lambda z, s: (z * z / (2 * m_f**2)) * f_cyl(s * z * z / m_f**2, z), [0, z_int], [0, 1])
        part2 = mpmath.quad(lambda z, s: 0.5 * (R_f**2 - z * z) * f_cyl(s * (R_f**2 - z * z), z), [z_int, R_f], [0, 1])
        chk = _mp_float(th_f * (part1 + part2))

    return Q(
        stem=(
            rf"Evaluate $\iiint_E {f_tex}\,dV$, where $E$ is the solid bounded below by the cone "
            rf"$z = {cone_tex}$ and above by the sphere $x^2+y^2+z^2 = {R**2}${sec_text}."
        ),
        answer=ans,
        distractors=[
            (d1, "formula", r"This uses $\rho\sin\varphi$ instead of $\rho^2\sin\varphi$ for the spherical volume element $dV$."),
            (d2, "formula", r"This omits the factor $\rho^2$ from the spherical volume element $dV = \rho^2\sin\varphi\,d\rho\,d\varphi\,d\theta$."),
            (d3, "coordinates", r"This measures the cone angle $\varphi$ from the $xy$-plane instead of the positive $z$-axis."),
            (d4, "region", r"This integrates $\varphi$ over the whole hemisphere $[0, \pi/2]$ instead of stopping at the cone."),
        ],
        solution=[
            rf"In spherical coordinates, $0 \le \rho \le {R}$, $0 \le \varphi \le {tex(phi0)}$, and $0 \le \theta \le {tex(th_max)}$.",
            rf"With $dV = \rho^2\sin\varphi\,d\rho\,d\varphi\,d\theta$, the integral separates as $\int_0^{{{tex(th_max)}}}d\theta \int_0^{{{tex(phi0)}}}\!\int_0^{{{R}}} {sph_integrand_tex}\,d\rho\,d\varphi$.",
            rf"Evaluating each factor gives $\theta$-factor ${tex(th_max)}$, ${rho_step}$, and ${phi_step}$.",
            rf"Multiplying the three factors gives ${tex(ans)}$.",
        ],
        idea=r"When the region is a spherical box (constant bounds on $\rho, \varphi, \theta$) and the integrand factors, the triple integral splits into a product of three single integrals.",
        hints=[
            r"Convert the cone $z = m\sqrt{x^2+y^2}$ to a constant $\varphi$ angle using $\cot\varphi = m$.",
            r"Include the full Jacobian $dV = \rho^2\sin\varphi\,d\rho\,d\varphi\,d\theta$ before separating the three integrals.",
        ],
        check=chk,
    )


# 6. Level 2 | compute | triple-integrals
@family("int_spherical.triple_tetrahedron", ["triple-integrals", "planes"], 2, "compute", 120, "Triple integral over a first-octant tetrahedron")
def triple_tetrahedron(rng):
    x, y, z = sp.symbols("x y z", real=True)
    while True:
        a, b, c = rng.sample([1, 2, 3, 4, 6], 3)
        k = rng.choice([1, 2, 3, 4])
        var = rng.choice(["x", "y", "z"])
        L = math.lcm(a, b, c)
        p, q, r = L // a, L // b, L // c
        if var == "x":
            f_expr = k * x
            ans = sp.Rational(k * a * a * b * c, 24)
            d_prism = sp.Rational(k * a * a * b * c, 6)
            d_other = sp.Rational(k * a * b * b * c, 24)
        elif var == "y":
            f_expr = k * y
            ans = sp.Rational(k * a * b * b * c, 24)
            d_prism = sp.Rational(k * a * b * b * c, 6)
            d_other = sp.Rational(k * a * b * c * c, 24)
        else:
            f_expr = k * z
            ans = sp.Rational(k * a * b * c * c, 24)
            d_prism = sp.Rational(k * a * b * c * c, 4)
            d_other = sp.Rational(k * a * a * b * c, 24)
        d_double = 2 * ans
        d_vol = sp.Rational(k * a * b * c, 6)
        if _all_distinct([ans, d_prism, d_other, d_double, d_vol]):
            break

    # Independent check: integrate in the order dx dy dz
    chk = sp.integrate(
        f_expr,
        (x, 0, a * (1 - y / sp.Integer(b) - z / sp.Integer(c))),
        (y, 0, b * (1 - z / sp.Integer(c))),
        (z, 0, c),
    )
    plane_tex = rf"{tex(p * x + q * y + r * z)} = {L}"
    z_top = sp.simplify(c * (1 - x / sp.Integer(a) - y / sp.Integer(b)))
    y_top = sp.simplify(b * (1 - x / sp.Integer(a)))
    # Results of the inner and middle integrations, shown in the solution
    s = 1 - x / sp.Integer(a)
    if var == "x":
        inner, middle = f_expr * z_top, sp.Rational(k * b * c, 2) * x * s**2
    elif var == "y":
        inner, middle = f_expr * z_top, sp.Rational(k * b * b * c, 6) * s**3
    else:
        inner, middle = sp.Rational(k, 2) * z_top**2, sp.Rational(k * b * c * c, 6) * s**3
    vol_tex = tex(sp.Rational(a * b * c, 6))
    vol_why = rf"the volume ${vol_tex}$ of $E$" if k == 1 else rf"${k}$ times the volume ${vol_tex}$ of $E$"
    return Q(
        stem=(
            rf"Evaluate $\iiint_E {tex(f_expr)}\,dV$, where $E$ is the tetrahedron in the first octant "
            rf"($x \ge 0$, $y \ge 0$, $z \ge 0$) bounded by the coordinate planes and the plane ${plane_tex}$."
        ),
        answer=ans,
        distractors=[
            (d_prism, "region", r"This holds $z$ between $0$ and the $z$-intercept instead of letting $z$ stop at the slanted plane."),
            (d_other, "region", r"This swaps two intercepts of the plane when setting up the bounds of integration."),
            (d_double, "calculation", r"This drops a factor of $\frac{1}{2}$ during the iterated polynomial integrations."),
            (d_vol, "formula", rf"This computes {vol_why} instead of integrating the variable ${var}$."),
        ],
        solution=[
            rf"The plane ${plane_tex}$ meets the axes at $x = {a}$, $y = {b}$, and $z = {c}$.",
            rf"Using the order $dz\,dy\,dx$, the bounds are $0 \le z \le {tex(z_top)}$, $0 \le y \le {tex(y_top)}$, and $0 \le x \le {a}$.",
            rf"The inner integral is $\int_0^{{{tex(z_top)}}} {tex(f_expr)}\,dz = {tex(inner)}$.",
            rf"Integrating this over $0 \le y \le {tex(y_top)}$ gives ${tex(middle)}$.",
            rf"The outer integral is $\int_0^{{{a}}} {tex(middle)}\,dx = {tex(ans)}$.",
        ],
        idea=r"For a tetrahedron bounded by $x/a + y/b + z/c = 1$ in the first octant, slice along $z$ up to the plane and project onto the $xy$-triangle bounded by $x/a + y/b = 1$.",
        hints=[
            r"Find the $x$-, $y$-, and $z$-intercepts of the plane, then solve the plane equation for $z$.",
            r"Set $z = 0$ in the plane equation to find the triangular shadow in the $xy$-plane.",
        ],
        check=chk,
    )


# 7. Level 2 | compute | mass-center
@family("int_spherical.variable_density_mass", ["mass-center", "spherical"], 2, "compute", 110, "Mass of a spherical shell with radial density")
def variable_density_mass(rng):
    while True:
        a, b = rng.choice([(1, 2), (1, 3), (2, 3), (1, 4), (2, 4), (3, 4)])
        reg_key, Omega, Omega_bad, th_span, half_fac, reg_desc = rng.choice([
            ("full", 4 * sp.pi, 2 * sp.pi, 2 * sp.pi, 2, "the spherical shell"),
            ("hemi", 2 * sp.pi, 4 * sp.pi, 2 * sp.pi, 1, r"the upper hemispherical shell ($z \ge 0$)"),
            ("octant", sp.pi / 2, sp.pi, sp.pi / 2, 1, r"the first-octant spherical shell ($x \ge 0$, $y \ge 0$, $z \ge 0$)"),
        ])
        p = rng.choice([-1, 1, 2])
        k = rng.choice([1, 2, 3, 4])
        coef_tex = "" if k == 1 else f"{k}"
        if p == -1:
            dens_tex = rf"\frac{{{k}}}{{\sqrt{{x^2+y^2+z^2}}}}"
            rho_pow_tex = rf"{coef_tex}\rho"
        elif p == 1:
            dens_tex = rf"{coef_tex}\sqrt{{x^2+y^2+z^2}}"
            rho_pow_tex = rf"{coef_tex}\rho^3"
        else:
            dens_tex = rf"{coef_tex}(x^2+y^2+z^2)" if k > 1 else r"x^2+y^2+z^2"
            rho_pow_tex = rf"{coef_tex}\rho^4"

        n = p + 3
        ans = sp.simplify(Omega * k * sp.Rational(b**n - a**n, n))
        d1 = sp.simplify(Omega * k * sp.Rational((b - a) ** n, n))
        d2 = sp.simplify(Omega * k * sp.Rational(b ** (n - 1) - a ** (n - 1), n - 1))
        d3 = sp.simplify(Omega * k * sp.Rational(b**n, n))
        d4 = sp.simplify(Omega_bad * k * sp.Rational(b**n - a**n, n))
        if _all_distinct([ans, d1, d2, d3, d4]):
            break

    # Independent check in cylindrical coordinates via smooth 2D quadrature
    with mpmath.workdps(18):
        af, bf, kf = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(k)
        th_f = mpmath.mpf(float(sp.N(th_span)))

        def dens_r2z(rho2):
            if p == -1:
                return kf / mpmath.sqrt(rho2)
            if p == 1:
                return kf * mpmath.sqrt(rho2)
            return kf * rho2

        q1 = mpmath.quad(
            lambda z, s: 0.5 * (bf**2 - af**2) * dens_r2z(af**2 + s * (bf**2 - af**2)),
            [0, af],
            [0, 1],
        )
        q2 = mpmath.quad(
            lambda z, s: 0.5 * (bf**2 - z * z) * dens_r2z(z * z + s * (bf**2 - z * z)),
            [af, bf],
            [0, 1],
        )
        chk = _mp_float(half_fac * th_f * (q1 + q2))

    phi_lim = r"\pi" if reg_key == "full" else r"\frac{\pi}{2}"
    th_lim = r"2\pi" if reg_key in ("full", "hemi") else r"\frac{\pi}{2}"
    return Q(
        stem=(
            rf"Find the total mass $M = \iiint_E \delta(x,y,z)\,dV$ of {reg_desc} "
            rf"${a**2} \le x^2+y^2+z^2 \le {b**2}$ with density $\delta(x,y,z) = {dens_tex}$."
        ),
        answer=ans,
        distractors=[
            (d1, "algebra", rf"This replaces ${b}^{{{n}}} - {a}^{{{n}}}$ with $({b} - {a})^{{{n}}}$ when evaluating the radial integral."),
            (d2, "formula", r"This uses $\rho\sin\varphi$ instead of $\rho^2\sin\varphi$ for the spherical volume element $dV$."),
            (d3, "region", rf"This integrates $\rho$ from $0$ to ${b}$ instead of from ${a}$ to ${b}$, ignoring the hollow inner cavity."),
            (d4, "coordinates", _ANGLE_WHY[reg_key]),
        ],
        solution=[
            rf"In spherical coordinates, ${a} \le \rho \le {b}$, $0 \le \varphi \le {phi_lim}$, and $0 \le \theta \le {th_lim}$.",
            rf"The integrand times $dV$ is $\delta(\rho)\rho^2\sin\varphi = {rho_pow_tex}\sin\varphi$.",
            rf"Integrating the angles gives $\int_0^{{{th_lim}}}d\theta \int_0^{{{phi_lim}}}\sin\varphi\,d\varphi = {tex(Omega)}$, and the radial integral is $\int_{{{a}}}^{{{b}}} {rho_pow_tex}\,d\rho = {tex(sp.Rational(k * (b**n - a**n), n))}$.",
            rf"Multiplying gives the total mass $M = {tex(ans)}$.",
        ],
        idea=r"When density depends only on distance $\rho$ from the origin, mass over a spherical shell equals the solid angle times $\int_a^b \delta(\rho)\rho^2\,d\rho$.",
        hints=[
            r"Convert the shell inequalities $a^2 \le x^2+y^2+z^2 \le b^2$ to bounds on $\rho$ (remember to take square roots).",
            r"Multiply $\delta(\rho)$ by the spherical volume element $\rho^2\sin\varphi\,d\rho\,d\varphi\,d\theta$.",
        ],
        check=chk,
    )


# 8. Level 3 | equivalent | spherical
@family("int_spherical.convert_to_spherical", ["spherical", "triple-integrals"], 3, "equivalent", 120, "Convert a Cartesian triple integral to spherical coordinates")
def convert_to_spherical(rng):
    rho, phi, th = sp.symbols("rho phi th", real=True, positive=True)

    def fmt_sph_int(t1, t2, p1, p2, r1, r2, integ_tex):
        return (
            rf"$\int_{{{tex(t1)}}}^{{{tex(t2)}}}\!\int_{{{tex(p1)}}}^{{{tex(p2)}}}\!\int_{{{tex(r1)}}}^{{{tex(r2)}}} "
            rf"{integ_tex}\,d\rho\,d\varphi\,d\theta$"
        )

    while True:
        reg = rng.choice(["octant_ball", "upper_hemi", "quarter_ball", "cone_octant"])
        f_key = rng.choice(["z", "r2z2", "rad", "xy2"])
        if reg == "cone_octant":
            a = rng.choice([1, 2, 3])
            R_sph = a * sp.sqrt(2)
            R2 = 2 * a * a
            th_max, ph_max = sp.pi / 2, sp.pi / 4
            ph_bad, th_bad = sp.pi / 2, 2 * sp.pi
            cart_lims = rf"\int_0^{{{a}}}\!\int_0^{{\sqrt{{{a*a}-x^2}}}}\!\int_{{\sqrt{{x^2+y^2}}}}^{{\sqrt{{{R2}-x^2-y^2}}}}"
            cyl_r_hi = a
            reg_note = rf"the first-octant region above the cone $z = \sqrt{{x^2+y^2}}$ and inside the sphere $x^2+y^2+z^2 = {R2}$"
        else:
            R = rng.choice([2, 3, 4])
            R_sph = sp.Integer(R)
            R2 = R * R
            ph_max, ph_bad = sp.pi / 2, sp.pi
            cyl_r_hi = R
            if reg == "octant_ball":
                th_max, th_bad = sp.pi / 2, 2 * sp.pi
                cart_lims = rf"\int_0^{{{R}}}\!\int_0^{{\sqrt{{{R2}-x^2}}}}\!\int_0^{{\sqrt{{{R2}-x^2-y^2}}}}"
                reg_note = rf"the first-octant portion of the ball $x^2+y^2+z^2 \le {R2}$"
            elif reg == "upper_hemi":
                th_max, th_bad = 2 * sp.pi, sp.pi
                cart_lims = rf"\int_{{-{R}}}^{{{R}}}\!\int_{{ -\sqrt{{{R2}-x^2}} }}^{{ \sqrt{{{R2}-x^2}} }}\!\int_0^{{\sqrt{{{R2}-x^2-y^2}}}}"
                reg_note = rf"the upper solid hemisphere $x^2+y^2+z^2 \le {R2}$, $z \ge 0$"
            else:
                th_max, th_bad = sp.pi, 2 * sp.pi
                cart_lims = rf"\int_{{-{R}}}^{{{R}}}\!\int_0^{{\sqrt{{{R2}-x^2}}}}\!\int_0^{{\sqrt{{{R2}-x^2-y^2}}}}"
                reg_note = rf"the quarter-ball $x^2+y^2+z^2 \le {R2}$ with $y \ge 0$ and $z \ge 0$"

        if f_key == "z":
            cart_f = r"z"
            sph_expr = rho**3 * sp.sin(phi) * sp.cos(phi)
            sph_tex = r"\rho^3\sin\varphi\cos\varphi"
            bad_jac_expr = rho**2 * sp.sin(phi) * sp.cos(phi)
            bad_jac_tex = r"\rho^2\sin\varphi\cos\varphi"
        elif f_key == "r2z2":
            cart_f = r"(x^2+y^2+z^2)"
            sph_expr = rho**4 * sp.sin(phi)
            sph_tex = r"\rho^4\sin\varphi"
            bad_jac_expr = rho**3 * sp.sin(phi)
            bad_jac_tex = r"\rho^3\sin\varphi"
        elif f_key == "rad":
            cart_f = r"\sqrt{x^2+y^2+z^2}"
            sph_expr = rho**3 * sp.sin(phi)
            sph_tex = r"\rho^3\sin\varphi"
            bad_jac_expr = rho**2 * sp.sin(phi)
            bad_jac_tex = r"\rho^2\sin\varphi"
        else:
            cart_f = r"(x^2+y^2)"
            sph_expr = rho**4 * sp.sin(phi) ** 3
            sph_tex = r"\rho^4\sin^3\varphi"
            bad_jac_expr = rho**3 * sp.sin(phi) ** 3
            bad_jac_tex = r"\rho^3\sin^3\varphi"

        cands = [
            (sp.Integer(0), th_max, sp.Integer(0), ph_max, sp.Integer(0), R_sph, sph_expr, sph_tex),
            (sp.Integer(0), th_max, sp.Integer(0), ph_max, sp.Integer(0), R_sph, bad_jac_expr, bad_jac_tex),
            (sp.Integer(0), th_max, sp.Integer(0), ph_bad, sp.Integer(0), R_sph, sph_expr, sph_tex),
            (sp.Integer(0), th_bad, sp.Integer(0), ph_max, sp.Integer(0), R_sph, sph_expr, sph_tex),
            (sp.Integer(0), th_max, sp.Integer(0), ph_max, sp.Integer(0), sp.Integer(R2), sph_expr, sph_tex),
        ]
        vals = [
            sp.simplify(sp.integrate(ex, (rho, r1, r2), (phi, p1, p2), (th, t1, t2)))
            for (t1, t2, p1, p2, r1, r2, ex, _) in cands
        ]
        if _all_distinct(vals):
            break

    opts = [fmt_sph_int(t1, t2, p1, p2, r1, r2, itex) for (t1, t2, p1, p2, r1, r2, _, itex) in cands]

    def check():
        # Independently evaluate the original Cartesian integral in cylindrical coordinates via smooth 2D quadrature
        with mpmath.workdps(18):
            th_f = mpmath.mpf(float(sp.N(th_max)))
            R2_f = mpmath.mpf(R2)

            def f_cyl_num(r2, z):
                if f_key == "z":
                    return z
                if f_key == "r2z2":
                    return r2 + z * z
                if f_key == "rad":
                    return mpmath.sqrt(r2 + z * z)
                return r2

            if reg == "cone_octant":
                af = mpmath.mpf(int(cyl_r_hi))
                r_top = mpmath.sqrt(R2_f)
                p1 = mpmath.quad(lambda z, s: 0.5 * z * z * f_cyl_num(s * z * z, z), [0, af], [0, 1])
                p2 = mpmath.quad(lambda z, s: 0.5 * (R2_f - z * z) * f_cyl_num(s * (R2_f - z * z), z), [af, r_top], [0, 1])
                v_cyl = float(th_f * (p1 + p2))
            else:
                Rf = mpmath.mpf(int(cyl_r_hi))
                v_cyl = float(
                    th_f * mpmath.quad(lambda z, s: 0.5 * (R2_f - z * z) * f_cyl_num(s * (R2_f - z * z), z), [0, Rf], [0, 1])
                )
        out = []
        for (t1, t2, p1, p2, r1, r2, ex, _) in cands:
            v_opt = float(sp.N(sp.integrate(ex, (rho, r1, r2), (phi, p1, p2), (th, t1, t2)), 20))
            out.append(abs(v_opt - v_cyl) <= 1e-6 * max(1.0, abs(v_cyl)))
        return out

    return Q(
        stem=(
            rf"Which spherical-coordinate iterated integral (with $\varphi$ measured from the positive $z$-axis) "
            rf"is equivalent to ${cart_lims} {cart_f}\,dz\,dy\,dx$?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "formula", r"This uses $\rho\sin\varphi$ instead of $\rho^2\sin\varphi$ for the spherical Jacobian $dV$."),
            (opts[2], "coordinates", rf"The $\varphi$ upper limit should be ${tex(ph_max)}$, not ${tex(ph_bad)}$, for this solid."),
            (opts[3], "region", rf"The $xy$-projection spans $0 \le \theta \le {tex(th_max)}$, not $0 \le \theta \le {tex(th_bad)}$."),
            (opts[4], "formula", rf"The sphere $x^2+y^2+z^2 = {R2}$ has radius $\rho = {tex(R_sph)}$, not $\rho = {R2}$."),
        ],
        solution=[
            rf"Reading the Cartesian limits shows the region is {reg_note}.",
            rf"In spherical coordinates, $0 \le \rho \le {tex(R_sph)}$, $0 \le \varphi \le {tex(ph_max)}$, and $0 \le \theta \le {tex(th_max)}$.",
            rf"Converting the integrand ${cart_f}$ and multiplying by $dV = \rho^2\sin\varphi\,d\rho\,d\varphi\,d\theta$ yields ${sph_tex}\,d\rho\,d\varphi\,d\theta$.",
            rf"Thus the equivalent integral is {opts[0]}.",
        ],
        idea=r"To convert a Cartesian triple integral to spherical coordinates, first identify the 3D solid from the limits, rewrite all bounds in $(\rho, \varphi, \theta)$, and multiply the converted integrand by $\rho^2\sin\varphi$.",
        hints=[
            r"Sketch the $xy$-shadow from the outer two integrals to find the range of $\theta$.",
            r"Use the $z$-limits to identify the bounding surfaces and find the limits for $\rho$ and $\varphi$, then include $\rho^2\sin\varphi$.",
        ],
        check=check,
    )


# 9. Level 3 | compute | spherical
@family("int_spherical.shifted_sphere_volume", ["spherical", "spheres-space"], 3, "compute", 135, "Volume inside a shifted sphere and above a cone")
def shifted_sphere_volume(rng):
    cones = [
        (sp.pi / 6, sp.sqrt(3), r"\sqrt{3}\sqrt{x^2+y^2}"),
        (sp.pi / 4, sp.Integer(1), r"\sqrt{x^2+y^2}"),
        (sp.pi / 3, 1 / sp.sqrt(3), r"\frac{1}{\sqrt{3}}\sqrt{x^2+y^2}"),
    ]
    while True:
        a = sp.Integer(rng.choice([1, 2, 3, 4]))
        phi0, m_expr, cone_tex = rng.choice(cones)
        sec_key, th_max, sec_text = rng.choice([
            ("full", 2 * sp.pi, ""),
            ("ypos", sp.pi, r" with $y \ge 0$"),
            ("octant", sp.pi / 2, r" in the first octant ($x \ge 0$, $y \ge 0$, $z \ge 0$)"),
        ])
        ans = sp.simplify(sp.Rational(2, 3) * th_max * a**3 * (1 - sp.cos(phi0) ** 4))
        d1 = sp.simplify(sp.Rational(2, 3) * th_max * a**3)
        d2 = sp.simplify(sp.Rational(2, 3) * th_max * a**3 * sp.cos(phi0) ** 4)
        d3 = sp.simplify(ans / 8)
        d4 = sp.simplify(4 * ans)
        if _all_distinct([ans, d1, d2, d3, d4]):
            break

    # Independent check: horizontal disk slicing in z (Calculus II)
    z = sp.Symbol("z", real=True, positive=True)
    z_int = sp.simplify(2 * a * sp.cos(phi0) ** 2)
    chk = sp.simplify(
        (th_max / 2)
        * (
            sp.integrate(z**2 * sp.tan(phi0) ** 2, (z, 0, z_int))
            + sp.integrate(2 * a * z - z**2, (z, z_int, 2 * a))
        )
    )
    return Q(
        stem=(
            rf"Find the volume of the solid lying inside the sphere $x^2+y^2+z^2 = {2 * a}z$ "
            rf"and above the cone $z = {cone_tex}${sec_text}."
        ),
        answer=ans,
        distractors=[
            (d1, "region", r"This ignores the cone and integrates $\varphi$ from $0$ to $\frac{\pi}{2}$, which also counts the part of the ball below the cone."),
            (d2, "region", r"This integrates $\varphi$ from the cone down to $\frac{\pi}{2}$ (below the cone instead of above it)."),
            (d3, "algebra", rf"This uses $\rho = {a}\cos\varphi$ instead of $\rho = {2 * a}\cos\varphi$ for the sphere $x^2+y^2+z^2 = {2 * a}z$."),
            (d4, "calculation", r"This forgets the factor $\frac{1}{4}$ when integrating $\int \cos^3\varphi\sin\varphi\,d\varphi = -\frac{1}{4}\cos^4\varphi$."),
        ],
        solution=[
            rf"The sphere $x^2+y^2+z^2 = {2 * a}z$ becomes $\rho^2 = {2 * a}\rho\cos\varphi$, so $0 \le \rho \le {2 * a}\cos\varphi$.",
            rf"The cone $z = {cone_tex}$ gives $\varphi = {tex(phi0)}$, so $0 \le \varphi \le {tex(phi0)}$ and $0 \le \theta \le {tex(th_max)}$.",
            rf"Integrating $\rho$ first: $V = \int_0^{{{tex(th_max)}}}\!\int_0^{{{tex(phi0)}}} \frac{{1}}{{3}}({2 * a}\cos\varphi)^3\sin\varphi\,d\varphi\,d\theta = {tex(sp.Rational(8, 3) * th_max * a**3)}\int_0^{{{tex(phi0)}}}\cos^3\varphi\sin\varphi\,d\varphi$.",
            rf"Using $u = \cos\varphi$ gives $V = {tex(sp.Rational(2, 3) * th_max * a**3)}\left(1 - \cos^4\left({tex(phi0)}\right)\right) = {tex(ans)}$.",
        ],
        idea=r"A sphere $x^2+y^2+z^2 = 2az$ tangent to the $xy$-plane has spherical equation $\rho = 2a\cos\varphi$ ($0 \le \varphi \le \frac{\pi}{2}$), turning $\int \rho^2\sin\varphi\,d\rho$ into a clean $u$-substitution in $\cos\varphi$.",
        hints=[
            r"Convert $x^2+y^2+z^2 = 2az$ to spherical coordinates to get the upper limit for $\rho$ in terms of $\varphi$.",
            r"After integrating $\rho^2\,d\rho$, use $u = \cos\varphi$ to integrate $\cos^3\varphi\sin\varphi$.",
        ],
        check=chk,
    )


# 10. Level 3 | find-error | triple-integrals
@family("int_spherical.triple_find_error", ["triple-integrals", "triple-order"], 3, "find-error", 105, "Diagnose a setup error in a triple integral")
def triple_find_error(rng):
    x, y, z = sp.symbols("x y z", real=True)
    solid_type = rng.choice(["tetra", "wedge"])
    err_type = rng.choice(["A", "B", "C", "D"])

    if solid_type == "tetra":
        a, b, c = rng.sample([2, 3, 4, 6], 3)
        L = math.lcm(a, b, c)
        p, q, r = L // a, L // b, L // c
        plane_tex = rf"{tex(p * x + q * y + r * z)} = {L}"
        solid_desc = (
            rf"the first-octant tetrahedron bounded by the coordinate planes and the plane ${plane_tex}$"
        )
        z_hi = sp.simplify(c * (1 - x / sp.Integer(a) - y / sp.Integer(b)))
        y_hi = sp.simplify(b * (1 - x / sp.Integer(a)))
        true_vol = sp.Rational(a * b * c, 6)
        test_pt = {x: sp.Rational(a, 4), y: sp.Rational(b, 4)}
        if err_type == "A":
            lims = ((x, sp.Integer(0), sp.simplify(a * (1 - y / sp.Integer(b)))), (y, sp.Integer(0), y_hi), (z, sp.Integer(0), z_hi))
        elif err_type == "B":
            lims = ((x, sp.Integer(0), sp.Integer(a)), (y, sp.Integer(0), sp.simplify(b * (1 - x / sp.Integer(a) - z / sp.Integer(c)))), (z, sp.Integer(0), z_hi))
        elif err_type == "C":
            lims = ((x, sp.Integer(0), sp.Integer(a)), (y, sp.Integer(0), y_hi), (z, z_hi, sp.Integer(0)))
        else:
            lims = ((x, sp.Integer(0), sp.Integer(a)), (y, sp.Integer(0), sp.Integer(b)), (z, sp.Integer(0), z_hi))
    else:
        R = rng.choice([2, 3, 4])
        c = rng.choice([1, 2, 3])
        solid_desc = (
            rf"the first-octant solid bounded by the parabolic cylinder $y = {R**2} - x^2$, "
            rf"the planes $z = {tex(c * x)}$, $z = 0$, $x = 0$, and $y = 0$"
        )
        z_hi = c * x
        y_hi = R**2 - x**2
        true_vol = sp.integrate(1, (z, 0, z_hi), (y, 0, y_hi), (x, 0, R))
        test_pt = {x: sp.Rational(R, 2), y: sp.Rational(R**2, 4)}
        if err_type == "A":
            lims = ((x, sp.Integer(0), sp.sqrt(R**2 - y)), (y, sp.Integer(0), y_hi), (z, sp.Integer(0), z_hi))
        elif err_type == "B":
            lims = ((x, sp.Integer(0), sp.Integer(R)), (y, sp.Integer(0), R**2 - x**2 - z), (z, sp.Integer(0), z_hi))
        elif err_type == "C":
            lims = ((x, sp.Integer(0), sp.Integer(R)), (y, sp.Integer(0), y_hi), (z, z_hi, sp.Integer(0)))
        else:
            lims = ((x, sp.Integer(0), sp.Integer(R)), (y, sp.Integer(0), sp.Integer(R**2)), (z, sp.Integer(0), z_hi))

    (u_v, u1, u2), (v_v, v1, v2), (w_v, w1, w2) = lims
    int_tex = (
        rf"\int_{{{tex(u1)}}}^{{{tex(u2)}}}\!\int_{{{tex(v1)}}}^{{{tex(v2)}}}\!\int_{{{tex(w1)}}}^{{{tex(w2)}}} "
        rf"f(x,y,z)\,dz\,dy\,dx"
    )

    x_hi = a if solid_type == "tetra" else R
    correct_tex = (
        rf"\int_0^{{{x_hi}}}\!\int_0^{{{tex(y_hi)}}}\!\int_0^{{{tex(z_hi)}}} "
        rf"f(x,y,z)\,dz\,dy\,dx"
    )

    statements = {
        "A": r"The outer $x$-limits depend on another variable, whereas outer limits of an iterated integral must be constants.",
        "B": r"The middle $y$-limits still contain the innermost variable $z$, which has already been integrated out.",
        "C": r"The inner $z$-limits are reversed, placing the upper bounding surface on the bottom and $0$ on top.",
        "D": r"The outer and middle limits integrate over a rectangle instead of the true $xy$-shadow of the solid.",
        "E": r"The setup is completely valid and equals $\iiint_E f(x,y,z)\,dV$ for every continuous function $f$.",
    }
    wrong_reasons = {
        "A": ("region", r"The outer $x$-limits in this integral are constants, so the error is not in the outer limits."),
        "B": ("region", r"The middle $y$-limits do not contain $z$ in this setup."),
        "C": ("orientation", r"The inner $z$-limits go from $0$ up to the top surface, so they are in the right order."),
        "D": ("region", r"The $xy$-shadow bounds are not simply a rectangle in this setup."),
        "E": ("concept", r"A triple integral with invalid variable dependencies, reversed limits, or the wrong shadow does not match $E$."),
    }

    order = [err_type] + [k for k in ("A", "B", "C", "D", "E") if k != err_type]

    def check():
        is_A = bool(u1.free_symbols | u2.free_symbols)
        is_B = w_v in (v1.free_symbols | v2.free_symbols)
        is_C = bool(float(sp.N((w1 - w2).subs(test_pt))) > 0)
        valid_deps = (not is_A) and (not is_B) and (v_v not in (v1.free_symbols | v2.free_symbols))
        if valid_deps and not is_C:
            stu_vol = sp.simplify(sp.integrate(1, (w_v, w1, w2), (v_v, v1, v2), (u_v, u1, u2)))
            is_D = bool(stu_vol != true_vol)
            is_E = bool(stu_vol == true_vol)
        else:
            is_D = False
            is_E = False
        flags = {"A": is_A, "B": is_B, "C": is_C, "D": is_D, "E": is_E}
        return [flags[k] for k in order]

    return Q(
        stem=(
            rf"A student writes ${int_tex}$ to represent $\iiint_E f(x,y,z)\,dV$, where $E$ is {solid_desc}. "
            rf"Which statement correctly diagnoses the student's setup?"
        ),
        answer=statements[err_type],
        distractors=[(statements[k], wrong_reasons[k][0], wrong_reasons[k][1]) for k in order[1:]],
        solution=[
            rf"In the order $dz\,dy\,dx$, the outer $x$-limits must be constants, the middle $y$-limits may depend only on $x$, and the inner $z$-limits must go from the lower surface to the upper surface over the true $xy$-shadow.",
            rf"For this solid, $0 \le z \le {tex(z_hi)}$, and the $xy$-shadow is $0 \le y \le {tex(y_hi)}$, $0 \le x \le {x_hi}$, so a correct setup is ${correct_tex}$.",
            rf"Comparing the student's limits with these shows the error. {statements[err_type]}",
        ],
        idea=r"In an iterated triple integral $\int\!\int\!\int f\,dz\,dy\,dx$, outer limits must be constants, middle limits may depend only on the outer variable, and the outer two integrals must trace the exact 2D shadow of the solid.",
        hints=[
            r"Check which variables are allowed to appear in the outer, middle, and inner limits of a $dz\,dy\,dx$ integral.",
            r"Verify both the order of the inner $z$-bounds (bottom to top) and whether the $x, y$ bounds match the $z=0$ shadow.",
        ],
        check=check,
    )


# 11. Level 3 | concept | triple-integrals
@family("int_spherical.triple_shadow_concept", ["triple-integrals", "cylinders-traces"], 3, "concept", 90, "Projecting a solid to find the 2D shadow")
def triple_shadow_concept(rng):
    u, v, w = rng.choice([("x", "y", "z"), ("x", "z", "y"), ("y", "z", "x")])
    a, b = rng.choice([(1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2)])
    R = rng.choice([2, 3, 4])
    H = (a + b) * R * R
    us = sp.Symbol(u)

    r2_a = sp.Rational(H, a)
    r2_b = sp.Rational(H, b)
    a_tex = "" if a == 1 else f"{a}"
    b_tex = "" if b == 1 else f"{b}"
    rhs1 = rf"{u}^2 + {v}^2" if a == 1 else rf"{a_tex}({u}^2 + {v}^2)"
    rhs2 = rf"{H} - {b_tex}({u}^2 + {v}^2)"
    s1_tex, s2_tex = rf"{w} = {rhs1}", rf"{w} = {rhs2}"
    side_plane = "".join(sorted(u + w))

    opts = [
        rf"The disk ${u}^2 + {v}^2 \le {R**2}$ in the ${u}{v}$-plane.",
        rf"The disk ${u}^2 + {v}^2 \le {tex(r2_a)}$ in the ${u}{v}$-plane.",
        rf"The disk ${u}^2 + {v}^2 \le {tex(r2_b)}$ in the ${u}{v}$-plane.",
        rf"The region in the ${side_plane}$-plane between ${w} = {tex(a * us**2)}$ and ${w} = {H} - {tex(b * us**2)}$.",
        rf"The disk ${u}^2 + {v}^2 \le {R}$ in the ${u}{v}$-plane.",
    ]

    def check():
        # True projection along w: points (u, v) where a(u^2+v^2) <= H - b(u^2+v^2)
        test_r2 = [
            0.5,
            R - 0.1,
            R + 0.1,
            R**2 - 0.1,
            R**2 + 0.1,
            float(r2_a) - 0.1,
            float(r2_b) - 0.1,
            max(float(r2_a), float(r2_b)) + 1.0,
        ]
        specs = [
            ((u, v), lambda r2: r2 <= R**2),
            ((u, v), lambda r2: r2 <= float(r2_a)),
            ((u, v), lambda r2: r2 <= float(r2_b)),
            ((u, w), lambda r2: r2 <= R**2),
            ((u, v), lambda r2: r2 <= R),
        ]
        return [
            plane == (u, v) and all(pred(r2) == (a * r2 <= H - b * r2) for r2 in test_r2)
            for plane, pred in specs
        ]

    return Q(
        stem=(
            rf"A solid $E$ is bounded by the two paraboloids ${s1_tex}$ and ${s2_tex}$. "
            rf"When setting up $\iiint_E f(x,y,z)\,dV$ with ${w}$ as the innermost variable of integration, "
            rf"what is the 2D region $D$ (shadow) over which the outer double integral is taken?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "region", rf"This sets ${w} = {H}$ in the first paraboloid instead of intersecting the two paraboloids."),
            (opts[2], "region", rf"This finds the ${w} = 0$ trace of the second paraboloid rather than where the two surfaces meet."),
            (opts[3], "region", rf"Integrating ${w}$ first requires projecting along the ${w}$-axis into the ${u}{v}$-plane, not a plane containing ${w}$."),
            (opts[4], "algebra", rf"Solving ${a + b}({u}^2+{v}^2) = {H}$ gives ${u}^2+{v}^2 = {R**2}$, not ${R}$."),
        ],
        solution=[
            rf"Because ${w}$ is integrated first, the outer double integral is taken over the projection of $E$ onto the ${u}{v}$-plane.",
            rf"The widest cross-section occurs where the two paraboloids intersect: ${rhs1} = {rhs2}$.",
            rf"Collecting terms gives ${a + b}({u}^2+{v}^2) = {H}$, so ${u}^2+{v}^2 = {R**2}$.",
            rf"Therefore, the shadow is the disk ${u}^2 + {v}^2 \le {R**2}$ in the ${u}{v}$-plane.",
        ],
        idea=r"When $w$ is the innermost variable of a triple integral, the outer 2D shadow lives in the plane of the other two variables and is bounded by the projection of the intersection curve of the bounding surfaces.",
        hints=[
            r"Eliminate the innermost variable by setting the two surface equations equal to each other.",
            r"Make sure the shadow lies in the coordinate plane perpendicular to the innermost variable.",
        ],
        check=check,
    )


# 12. Level 4 | compute | spherical
@family("int_spherical.plane_in_cone_spherical", ["spherical", "planes", "triple-integrals"], 4, "compute", 140, "Spherical integral bounded above by a plane z = h")
def plane_in_cone_spherical(rng):
    cones = [
        (sp.pi / 6, sp.sqrt(3), r"\sqrt{3}\sqrt{x^2+y^2}"),
        (sp.pi / 3, 1 / sp.sqrt(3), r"\frac{1}{\sqrt{3}}\sqrt{x^2+y^2}"),
    ]
    while True:
        phi0, m_expr, cone_tex = rng.choice(cones)
        phi_c = sp.pi / 2 - phi0
        h = sp.Integer(rng.choice([2, 3, 4]))
        c = sp.Integer(rng.choice([1, 2, 3]))
        sec_key, th_max, sec_text = rng.choice([
            ("full", 2 * sp.pi, ""),
            ("octant", sp.pi / 2, r" in the first octant ($x \ge 0$, $y \ge 0$, $z \ge 0$)"),
        ])
        ans = sp.simplify(c * th_max * sp.Rational(h**2, 2) * (sp.sec(phi0) - 1))
        d1 = sp.simplify(c * th_max * sp.Rational(h**2, 2) * (1 - sp.cos(phi0)))
        d2 = sp.simplify(c * th_max * sp.Rational(h**2, 2) * (sp.sec(phi_c) - 1))
        d3 = sp.simplify(c * th_max * sp.Rational(h**2, 6) * (1 - sp.cos(phi0) ** 3))
        d4 = sp.simplify(2 * ans)
        if _all_distinct([ans, d1, d2, d3, d4]):
            break

    # Independent check in cylindrical coordinates via smooth 2D quadrature
    with mpmath.workdps(18):
        tan_sq = mpmath.mpf(float(sp.N(sp.tan(phi0) ** 2)))
        hf, cf, thf = mpmath.mpf(int(h)), mpmath.mpf(int(c)), mpmath.mpf(float(sp.N(th_max)))
        val = thf * mpmath.quad(
            lambda z, s: cf * z * tan_sq / (2 * mpmath.sqrt(1 + s * tan_sq)),
            [0, hf],
            [0, 1],
        )
        chk = _mp_float(val)

    coef_tex = "" if c == 1 else f"{c}"
    half_ch2 = tex(sp.Rational(c * h**2, 2))
    return Q(
        stem=(
            rf"Evaluate $\iiint_E \frac{{{c}}}{{\sqrt{{x^2+y^2+z^2}}}}\,dV$, where $E$ is the solid "
            rf"bounded below by the cone $z = {cone_tex}$ and above by the horizontal plane $z = {h}${sec_text}."
        ),
        answer=ans,
        distractors=[
            (d1, "coordinates", rf"This uses $\rho = {h}$ instead of $\rho = {h}\sec\varphi$, treating the flat top $z = {h}$ as a sphere."),
            (d2, "coordinates", r"This measures the cone angle $\varphi$ from the $xy$-plane instead of the positive $z$-axis."),
            (d3, "algebra", rf"This writes $\rho = {h}\cos\varphi$ instead of $\rho = {h}\sec\varphi$ when converting $z = {h}$."),
            (d4, "calculation", r"This drops the factor $\frac{1}{2}$ when integrating $\int_0^{h\sec\varphi}\rho\,d\rho$."),
        ],
        solution=[
            rf"In spherical coordinates, the plane $z = {h}$ is $\rho\cos\varphi = {h}$, so $0 \le \rho \le {h}\sec\varphi$, while the cone gives $0 \le \varphi \le {tex(phi0)}$ and $0 \le \theta \le {tex(th_max)}$.",
            rf"The integrand times $dV$ simplifies to $\frac{{{c}}}{{\rho}}\cdot\rho^2\sin\varphi = {coef_tex}\rho\sin\varphi$.",
            rf"Integrating $\rho$ from $0$ to ${h}\sec\varphi$ gives ${half_ch2}\sec^2\varphi\sin\varphi = {half_ch2}\sec\varphi\tan\varphi$.",
            rf"Integrating $\varphi$ from $0$ to ${tex(phi0)}$ yields ${half_ch2}\left(\sec\left({tex(phi0)}\right) - 1\right)$, and multiplying by ${tex(th_max)}$ gives ${tex(ans)}$.",
        ],
        idea=r"In spherical coordinates, a flat horizontal cap $z = h$ becomes the variable upper limit $\rho = h\sec\varphi$, which turns $\int \rho\sin\varphi\,d\rho$ into a multiple of $\sec\varphi\tan\varphi$.",
        hints=[
            r"Convert the top plane $z = h$ to an upper bound on $\rho$ using $z = \rho\cos\varphi$.",
            r"Simplify $\frac{1}{\rho}\cdot\rho^2\sin\varphi$ before integrating with respect to $\rho$, and recall that $\frac{d}{d\varphi}(\sec\varphi) = \sec\varphi\tan\varphi$.",
        ],
        check=chk,
    )


# 13. Level 4 | multi-topic | mass-center
@family("int_spherical.hemisphere_centroid_z", ["mass-center", "spherical", "triple-integrals"], 4, "multi-topic", 150, "Centre of mass z-bar with variable density")
def hemisphere_centroid_z(rng):
    while True:
        solid = rng.choice(["hemi", "cone_sphere"])
        R = sp.Integer(rng.choice([2, 3, 4, 5, 6]))
        k = sp.Integer(rng.choice([1, 2, 3]))
        dens_type = rng.choice(["rho", "rho2", "z"])
        phi_max = sp.pi / 2 if solid == "hemi" else sp.pi / 3
        # Angular integrals I_n = int_0^{phi_max} cos^n(phi) sin(phi) dphi
        I0 = sp.simplify(1 - sp.cos(phi_max))
        I1 = sp.simplify((1 - sp.cos(phi_max) ** 2) / 2)
        I2 = sp.simplify((1 - sp.cos(phi_max) ** 3) / 3)
        V = sp.simplify(2 * sp.pi * R**3 / 3 * I0)

        coef_tex = "" if k == 1 else f"{k}"
        if dens_type == "rho":
            dens_tex = rf"{coef_tex}\sqrt{{x^2+y^2+z^2}}"
            M = sp.simplify(2 * sp.pi * k * R**4 / 4 * I0)
            Mxy = sp.simplify(2 * sp.pi * k * R**5 / 5 * I1)
            ans = sp.simplify(Mxy / M)
            d_const = sp.simplify(sp.Rational(3, 4) * R * I1 / I0)
            d_vol = sp.simplify(Mxy / V)
            d_jac = sp.simplify(sp.Rational(2, 3) * R * I1 / I0)
            d_jac_why = r"This omits the $\rho^2$ factor from the spherical volume element $dV$."
            d_nocos = sp.simplify(sp.Rational(4, 5) * R)
        elif dens_type == "rho2":
            dens_tex = rf"{coef_tex}(x^2+y^2+z^2)" if k > 1 else r"x^2+y^2+z^2"
            M = sp.simplify(2 * sp.pi * k * R**5 / 5 * I0)
            Mxy = sp.simplify(2 * sp.pi * k * R**6 / 6 * I1)
            ans = sp.simplify(Mxy / M)
            d_const = sp.simplify(sp.Rational(3, 4) * R * I1 / I0)
            d_vol = sp.simplify(Mxy / V)
            d_jac = sp.simplify(sp.Rational(4, 5) * R * I1 / I0)
            d_jac_why = r"This uses $\rho\sin\varphi$ instead of $\rho^2\sin\varphi$ for the spherical volume element $dV$."
            d_nocos = sp.simplify(sp.Rational(5, 6) * R)
        else:
            dens_tex = rf"{coef_tex}z"
            M = sp.simplify(2 * sp.pi * k * R**4 / 4 * I1)
            Mxy = sp.simplify(2 * sp.pi * k * R**5 / 5 * I2)
            ans = sp.simplify(Mxy / M)
            d_const = sp.simplify(sp.Rational(3, 4) * R * I1 / I0)
            d_vol = sp.simplify(Mxy / V)
            d_jac = sp.simplify(sp.Rational(3, 4) * R * I2 / I1)
            d_jac_why = r"This uses $\rho\sin\varphi$ instead of $\rho^2\sin\varphi$ for the spherical volume element $dV$."
            d_nocos = sp.simplify(sp.Rational(4, 5) * R)

        if _all_distinct([ans, d_const, d_vol, d_jac, d_nocos]):
            break

    # Independent check in cylindrical coordinates via smooth 2D quadrature
    with mpmath.workdps(18):
        Rf, kf = mpmath.mpf(int(R)), mpmath.mpf(int(k))

        def dens_cyl(r2, z):
            if dens_type == "rho":
                return kf * mpmath.sqrt(r2 + z * z)
            if dens_type == "rho2":
                return kf * (r2 + z * z)
            return kf * z

        if solid == "hemi":
            m_num = mpmath.quad(lambda z, s: 0.5 * (Rf**2 - z * z) * dens_cyl(s * (Rf**2 - z * z), z), [0, Rf], [0, 1])
            z_num = mpmath.quad(lambda z, s: 0.5 * z * (Rf**2 - z * z) * dens_cyl(s * (Rf**2 - z * z), z), [0, Rf], [0, 1])
        else:
            # Cone z = (1/sqrt(3)) r => r_max(z) = sqrt(3)*z for 0 <= z <= R/2, and sqrt(R^2 - z^2) for R/2 <= z <= R
            z_int = Rf / 2
            m1 = mpmath.quad(lambda z, s: 1.5 * z * z * dens_cyl(3 * s * z * z, z), [0, z_int], [0, 1])
            m2 = mpmath.quad(lambda z, s: 0.5 * (Rf**2 - z * z) * dens_cyl(s * (Rf**2 - z * z), z), [z_int, Rf], [0, 1])
            z1 = mpmath.quad(lambda z, s: 1.5 * z**3 * dens_cyl(3 * s * z * z, z), [0, z_int], [0, 1])
            z2 = mpmath.quad(lambda z, s: 0.5 * z * (Rf**2 - z * z) * dens_cyl(s * (Rf**2 - z * z), z), [z_int, Rf], [0, 1])
            m_num, z_num = m1 + m2, z1 + z2
        chk = _mp_float(z_num / m_num)

    # Separated integrals shown in the solution: angular factor and power of rho for M and M_xy
    if dens_type == "z":
        m_ang, z_ang, m_i, z_i = r"\sin\varphi\cos\varphi", r"\sin\varphi\cos^2\varphi", I1, I2
    else:
        m_ang, z_ang, m_i, z_i = r"\sin\varphi", r"\sin\varphi\cos\varphi", I0, I1
    m_pow = 4 if dens_type == "rho2" else 3

    def factored(ang, n, ang_val):
        return (
            rf"\int_0^{{2\pi}}d\theta\int_0^{{{tex(phi_max)}}}{ang}\,d\varphi\int_0^{{{R}}}{coef_tex}\rho^{n}\,d\rho "
            rf"= 2\pi\cdot{tex(ang_val)}\cdot{tex(k * R**(n + 1) / sp.Integer(n + 1))}"
        )

    if solid == "hemi":
        reg_desc = rf"the upper solid hemisphere $x^2+y^2+z^2 \le {R**2}$, $z \ge 0$"
    else:
        reg_desc = rf"the solid inside the sphere $x^2+y^2+z^2 = {R**2}$ and above the cone $z = \frac{{1}}{{\sqrt{{3}}}}\sqrt{{x^2+y^2}}$"

    return Q(
        stem=(
            rf"Find the $z$-coordinate $\bar{{z}}$ of the center of mass of {reg_desc} "
            rf"with variable density $\delta(x,y,z) = {dens_tex}$."
        ),
        answer=ans,
        distractors=[
            (d_const, "concept", r"This computes the geometric centroid (constant density) instead of weighting by the variable density $\delta$."),
            (d_vol, "formula", r"This divides the moment $M_{xy}$ by the volume of the solid instead of its total mass $M$."),
            (d_jac, "formula", d_jac_why),
            (d_nocos, "coordinates", r"This replaces $z$ by $\rho$ instead of $\rho\cos\varphi$ in the moment integral $M_{xy} = \iiint_E z\delta\,dV$."),
        ],
        solution=[
            rf"In spherical coordinates, the solid is $0 \le \rho \le {R}$, $0 \le \varphi \le {tex(phi_max)}$, and $0 \le \theta \le 2\pi$.",
            rf"With $dV = \rho^2\sin\varphi\,d\rho\,d\varphi\,d\theta$, the mass is $M = \iiint_E \delta\,dV = {factored(m_ang, m_pow, m_i)} = {tex(M)}$.",
            rf"With $z = \rho\cos\varphi$, the moment is $M_{{xy}} = \iiint_E z\delta\,dV = {factored(z_ang, m_pow + 1, z_i)} = {tex(Mxy)}$.",
            rf"Dividing gives $\bar{{z}} = \frac{{M_{{xy}}}}{{M}} = {tex(ans)}$.",
        ],
        idea=r"The center-of-mass coordinate $\bar z = M_{xy}/M$ weights every point by $\delta\,dV$; never divide the moment by volume when the density is non-constant.",
        hints=[
            r"Set up both $M = \iiint_E \delta\,dV$ and $M_{xy} = \iiint_E z\delta\,dV$ in spherical coordinates.",
            r"Remember to substitute $z = \rho\cos\varphi$ inside $M_{xy}$ and divide $M_{xy}$ by the total mass $M$, not by volume.",
        ],
        check=chk,
    )


# 14. Level 4 | reverse | spherical
@family("int_spherical.reverse_cone_angle", ["spherical", "pre-trig"], 4, "reverse", 125, "Recover cone slope from ice-cream cone volume")
def reverse_cone_angle(rng):
    triples = [
        (3, 4, 5), (4, 3, 5),
        (5, 12, 13), (12, 5, 13),
        (8, 15, 17), (15, 8, 17),
        (7, 24, 25), (24, 7, 25),
    ]
    while True:
        a, b, c = rng.choice(triples)
        R = sp.Integer(rng.choice([2, 3, 4, 5, 6]))
        V = sp.simplify(sp.Rational(2, 3) * sp.pi * R**3 * (1 - sp.Rational(a, c)))
        ans = sp.Rational(a, b)
        d1 = sp.Rational(b, a)
        d2 = sp.Rational(a, c)
        d3 = sp.Rational(b, c)
        d4 = sp.Rational(c - a, c)
        if _all_distinct([ans, d1, d2, d3, d4]):
            break

    # Independent check: solve for m > 0 from the cylindrical volume integral
    with mpmath.workdps(18):
        Rf = mpmath.mpf(int(R))
        Vt = mpmath.mpf(float(sp.N(V, 20)))

        def cyl_err(m_val):
            r_hi = Rf / mpmath.sqrt(1 + m_val * m_val)
            v_cyl = 2 * mpmath.pi * mpmath.quad(lambda r: r * (mpmath.sqrt(Rf * Rf - r * r) - m_val * r), [0, r_hi])
            return v_cyl - Vt

        m_root = mpmath.findroot(cyl_err, (mpmath.mpf("0.05"), mpmath.mpf("10.0")), solver="ridder")
        chk = _mp_float(m_root)

    return Q(
        stem=(
            rf"A solid $E$ lies inside the sphere $x^2+y^2+z^2 = {R**2}$ and above the cone "
            rf"$z = m\sqrt{{x^2+y^2}}$, where $m > 0$ is a constant. "
            rf"If the volume of $E$ is ${tex(V)}$, find the exact value of $m$."
        ),
        answer=ans,
        distractors=[
            (d1, "coordinates", r"This computes $m = \tan\varphi_0$ instead of $\cot\varphi_0$, measuring $\varphi_0$ from the $xy$-plane."),
            (d2, "algebra", r"This stops at $\cos\varphi_0$ instead of finding $m = \cot\varphi_0 = \cos\varphi_0 / \sin\varphi_0$."),
            (d3, "coordinates", r"This reports $\sin\varphi_0$ instead of $\cot\varphi_0$."),
            (d4, "calculation", r"This reports $1 - \cos\varphi_0$ directly instead of solving for $\cos\varphi_0$ and computing $\cot\varphi_0$."),
        ],
        solution=[
            rf"In spherical coordinates, the cone has constant angle $\varphi_0 \in (0, \frac{{\pi}}{{2}})$ and the volume is $V = \int_0^{{2\pi}}\!\int_0^{{\varphi_0}}\!\int_0^{{{R}}}\rho^2\sin\varphi\,d\rho\,d\varphi\,d\theta = \frac{{2\pi ({R})^3}}{{3}}(1 - \cos\varphi_0)$.",
            rf"Setting $\frac{{2\pi\cdot {R**3}}}{{3}}(1 - \cos\varphi_0) = {tex(V)}$ gives $1 - \cos\varphi_0 = {tex(sp.Rational(c - a, c))}$, so $\cos\varphi_0 = {tex(sp.Rational(a, c))}$.",
            rf"Since $0 < \varphi_0 < \frac{{\pi}}{{2}}$, $\sin\varphi_0 = \sqrt{{1 - \cos^2\varphi_0}} = {tex(sp.Rational(b, c))}$.",
            rf"On the cone $z = m\sqrt{{x^2+y^2}}$, $m = \frac{{\rho\cos\varphi_0}}{{\rho\sin\varphi_0}} = \cot\varphi_0 = {tex(ans)}$.",
        ],
        idea=r"The volume of a spherical cone of radius $R$ and half-angle $\varphi_0$ is $\frac{2}{3}\pi R^3(1 - \cos\varphi_0)$, and the cone slope in $z = m\sqrt{x^2+y^2}$ is $m = \cot\varphi_0$.",
        hints=[
            r"Write the volume of the solid in terms of the unknown cone half-angle $\varphi_0$ and solve for $\cos\varphi_0$.",
            r"Use $z = \rho\cos\varphi$ and $\sqrt{x^2+y^2} = \rho\sin\varphi$ to express $m$ in terms of $\cos\varphi_0$ and $\sin\varphi_0$.",
        ],
        check=chk,
    )


# 15. Level 5 | missing-info | mass-center
@family("int_spherical.missing_info_com", ["mass-center", "triple-integrals"], 5, "missing-info", 105, "What information determines the center of mass")
def missing_info_com(rng):
    p1, p2 = rng.choice([("a", "b"), ("c", "d"), ("p", "q")])
    case = rng.choice(["hemi_z", "hemi_rho", "cyl_z2", "box_z"])
    if case in ("hemi_z", "hemi_rho"):
        R = rng.choice([2, 3, 4, 5])
        H = R
        solid_desc = rf"the upper solid hemisphere $x^2+y^2+z^2 \le {R**2}$, $z \ge 0$"
        g_tex = "z" if case == "hemi_z" else r"\sqrt{x^2+y^2+z^2}"
    elif case == "cyl_z2":
        R = rng.choice([2, 3])
        H = rng.choice([2, 3, 4])
        solid_desc = rf"the solid cylinder $x^2+y^2 \le {R**2}$, $0 \le z \le {H}$"
        g_tex = "z^2"
    else:
        R = rng.choice([2, 3])
        H = rng.choice([2, 3, 4])
        solid_desc = rf"the solid box $[0, {R}] \times [0, {R}] \times [0, {H}]$"
        g_tex = "z"

    # z-bar for the constant term alone and for the variable term alone
    z_const, z_var = {
        "hemi_z": (sp.Rational(3 * R, 8), sp.Rational(8 * R, 15)),
        "hemi_rho": (sp.Rational(3 * R, 8), sp.Rational(2 * R, 5)),
        "cyl_z2": (sp.Rational(H, 2), sp.Rational(3 * H, 4)),
        "box_z": (sp.Rational(H, 2), sp.Rational(2 * H, 3)),
    }[case]

    opts = [
        rf"Only the ratio ${p2}/{p1}$.",
        r"Only the total mass $M$ of the solid.",
        rf"Only the sum ${p1} + {p2}$.",
        rf"Only the density at the origin, $\delta(0,0,0) = {p1}$.",
        rf"No extra information is needed because both ${p1}$ and ${p2}$ cancel in $\bar{{z}} = M_{{xy}}/M$.",
    ]

    def check():
        rho, phi, th, x, y, z, r = sp.symbols("rho phi th x y z r", real=True, positive=True)
        if case in ("hemi_z", "hemi_rho"):
            jac = rho**2 * sp.sin(phi)
            z_s = rho * sp.cos(phi)
            g_s = z_s if case == "hemi_z" else rho
            I0 = sp.integrate(jac, (rho, 0, R), (phi, 0, sp.pi / 2), (th, 0, 2 * sp.pi))
            I1 = sp.integrate(z_s * jac, (rho, 0, R), (phi, 0, sp.pi / 2), (th, 0, 2 * sp.pi))
            J0 = sp.integrate(g_s * jac, (rho, 0, R), (phi, 0, sp.pi / 2), (th, 0, 2 * sp.pi))
            J1 = sp.integrate(z_s * g_s * jac, (rho, 0, R), (phi, 0, sp.pi / 2), (th, 0, 2 * sp.pi))
        elif case == "cyl_z2":
            I0 = sp.integrate(r, (r, 0, R), (z, 0, H), (th, 0, 2 * sp.pi))
            I1 = sp.integrate(z * r, (r, 0, R), (z, 0, H), (th, 0, 2 * sp.pi))
            J0 = sp.integrate(z**2 * r, (r, 0, R), (z, 0, H), (th, 0, 2 * sp.pi))
            J1 = sp.integrate(z**3 * r, (r, 0, R), (z, 0, H), (th, 0, 2 * sp.pi))
        else:
            I0 = sp.integrate(1, (x, 0, R), (y, 0, R), (z, 0, H))
            I1 = sp.integrate(z, (x, 0, R), (y, 0, R), (z, 0, H))
            J0 = sp.integrate(z, (x, 0, R), (y, 0, R), (z, 0, H))
            J1 = sp.integrate(z**2, (x, 0, R), (y, 0, R), (z, 0, H))

        def zbar(v1, v2):
            return sp.simplify((v1 * I1 + v2 * J1) / (v1 * I0 + v2 * J0))

        # Test whether each constraint fixes zbar across two distinct positive pairs (v1, v2)
        M0 = I0 + J0
        pair_ratio = ((sp.Integer(1), sp.Integer(2)), (sp.Integer(3), sp.Integer(6)))
        pair_mass = ((sp.Integer(1), sp.Integer(1)), (sp.Rational(1, 2), (M0 - I0 / 2) / J0))
        pair_sum = ((sp.Integer(1), sp.Integer(4)), (sp.Integer(4), sp.Integer(1)))
        pair_a = ((sp.Integer(2), sp.Integer(1)), (sp.Integer(2), sp.Integer(5)))
        pair_none = ((sp.Integer(1), sp.Integer(1)), (sp.Integer(1), sp.Integer(5)))
        return [
            bool(zbar(*p_a) == zbar(*p_b))
            for (p_a, p_b) in (pair_ratio, pair_mass, pair_sum, pair_a, pair_none)
        ]

    return Q(
        stem=(
            rf"Let $E$ be {solid_desc}, with density $\delta(x,y,z) = {p1} + {p2}\,{g_tex}$, "
            rf"where ${p1} > 0$ and ${p2} > 0$ are unknown constants. "
            rf"Which single piece of additional information is sufficient by itself to determine $\bar{{z}}$ uniquely?"
        ),
        answer=opts[0],
        distractors=[
            (opts[1], "concept", rf"Knowing $M$ imposes one linear equation on ${p1}$ and ${p2}$, leaving infinitely many ratios ${p2}/{p1}$ and different values of $\bar{{z}}$."),
            (opts[2], "concept", rf"Knowing ${p1} + {p2}$ does not fix the ratio ${p2}/{p1}$, so the balance between the constant and variable terms can vary."),
            (opts[3], "concept", rf"Knowing ${p1}$ alone leaves ${p2}$ completely arbitrary, so $\bar{{z}}$ still varies."),
            (opts[4], "concept", rf"A single multiplicative scale factor cancels in $M_{{xy}}/M$, but two independent constants in a sum do not both cancel."),
        ],
        solution=[
            rf"Write $M = {p1}I_0 + {p2}J_0$ and $M_{{xy}} = {p1}I_1 + {p2}J_1$, where $I_0, I_1, J_0, J_1$ are fixed known integrals depending only on $E$.",
            rf"Dividing numerator and denominator of $\bar{{z}} = \frac{{{p1}I_1 + {p2}J_1}}{{{p1}I_0 + {p2}J_0}}$ by ${p1}$ gives $\bar{{z}} = \frac{{I_1 + ({p2}/{p1})J_1}}{{I_0 + ({p2}/{p1})J_0}}$.",
            rf"So $\bar{{z}}$ depends only on ${p2}/{p1}$, and it really does change with it: it is close to $I_1/I_0 = {tex(z_const)}$ when ${p2}/{p1}$ is near $0$ and close to $J_1/J_0 = {tex(z_var)}$ when ${p2}/{p1}$ is very large.",
            rf"Therefore the ratio ${p2}/{p1}$ is sufficient. Knowing only $M$, only ${p1} + {p2}$, or only ${p1}$ still allows different ratios, so none of these determines $\bar{{z}}$.",
        ],
        idea=r"Center of mass is invariant under multiplying density by any positive constant, so for a two-term density $a + b\,g$ it depends only on the ratio $b/a$.",
        hints=[
            r"Write $M$ and $M_{xy}$ as linear combinations of the two unknown constants using linearity of the triple integral.",
            rf"Factor ${p1}$ out of both the numerator and denominator of $\bar{{z}} = M_{{xy}}/M$.",
        ],
        check=check,
    )


# 16. Level 5 | unfamiliar | spherical
@family("int_spherical.unfamiliar_radial_transform", ["spherical", "triple-integrals", "pre-integration"], 5, "unfamiliar", 145, "Radial substitution enabled by the spherical Jacobian")
def unfamiliar_radial_transform(rng):
    while True:
        reg_key, Omega, Omega_bad, th_span, half_fac, reg_fmt = rng.choice([
            ("full", 4 * sp.pi, 2 * sp.pi, 2 * sp.pi, 2, r"the solid ball $x^2+y^2+z^2 \le {R2}$"),
            ("hemi", 2 * sp.pi, 4 * sp.pi, 2 * sp.pi, 1, r"the upper solid hemisphere $x^2+y^2+z^2 \le {R2}$, $z \ge 0$"),
            ("octant", sp.pi / 2, sp.pi, sp.pi / 2, 1, r"the first-octant region of the ball $x^2+y^2+z^2 \le {R2}$ ($x \ge 0$, $y \ge 0$, $z \ge 0$)"),
        ])
        ftype = rng.choice(["exp", "inv"])
        if ftype == "exp":
            R, k = rng.choice([(1, 2), (1, 3), (2, 1)])
            k_tex = "" if k == 1 else f"{k}"
            f_tex = rf"e^{{{k_tex}(x^2+y^2+z^2)^{{3/2}}}}"
            # Not simplified: sp.simplify would print these as -C(1 - e^n)
            ans = Omega / (3 * k) * (sp.exp(k * R**3) - 1)
            d1 = Omega / (3 * k) * sp.exp(k * R**3)
            d2 = Omega / k * (sp.exp(k * R**3) - 1)
            d3 = Omega_bad / (3 * k) * (sp.exp(k * R**3) - 1)
            d4 = Omega / (2 * k) * (sp.exp(k * R**3) - 1)
            dist_meta = [
                (d1, "calculation", r"This forgets to subtract $e^0 = 1$ at the lower limit $\rho = 0$."),
                (d2, "prerequisite", rf"This drops the factor $\frac{{1}}{{3}}$ from $du = {3 * k}\rho^2\,d\rho$."),
                (d3, "coordinates", _ANGLE_WHY[reg_key]),
                (d4, "formula", r"This uses $\frac{1}{2}$ instead of $\frac{1}{3}$ in the substitution, confusing $\rho^3$ with $\rho^2$."),
            ]
            sub_step = rf"Substituting $u = {k_tex}\rho^3$ ($du = {3 * k}\rho^2\,d\rho$) gives $\int_0^{{{R}}} \rho^2 e^{{{k_tex}\rho^3}}\,d\rho = \frac{{1}}{{{3 * k}}}\left(e^{{{k * R**3}}} - 1\right)$."
        else:
            R, k = rng.choice([(1, 2), (1, 3), (2, 1), (2, 2)])
            c = rng.choice([1, 2, 3])
            c_tex = "" if c == 1 else f"{c}"
            frac_tex = "" if c == 3 * k else tex(sp.Rational(c, 3 * k))
            k_tex = "" if k == 1 else f"{k}"
            f_tex = rf"\frac{{{c}}}{{1 + {k_tex}(x^2+y^2+z^2)^{{3/2}}}}"
            ans = sp.simplify(c * Omega / (3 * k) * sp.log(1 + k * R**3))
            d1 = sp.simplify(c * Omega / k * sp.log(1 + k * R**3))
            d2 = sp.simplify(c * Omega_bad / (3 * k) * sp.log(1 + k * R**3))
            d3 = sp.simplify(c * Omega / (2 * k) * sp.log(1 + k * R**3))
            if R >= 2:
                d4 = sp.simplify(c * Omega / (3 * k) * sp.log(1 + k * R**2))
                d4_cat, d4_why = "algebra", rf"This evaluates $(x^2+y^2+z^2)^{{3/2}}$ at $\rho = {R}$ as ${R}^2$ instead of ${R}^3$."
            else:
                d4 = sp.simplify(c * Omega / (3 * k) * sp.log(k * R**3))
                d4_cat, d4_why = "algebra", r"This drops the $+1$ inside the logarithm when evaluating at the upper limit."
            dist_meta = [
                (d1, "prerequisite", rf"This drops the factor $\frac{{1}}{{3}}$ from $du = {3 * k}\rho^2\,d\rho$."),
                (d2, "coordinates", _ANGLE_WHY[reg_key]),
                (d3, "formula", r"This uses $\frac{1}{2}$ instead of $\frac{1}{3}$ in the substitution, confusing $\rho^3$ with $\rho^2$."),
                (d4, d4_cat, d4_why),
            ]
            sub_step = rf"Substituting $u = 1 + {k_tex}\rho^3$ ($du = {3 * k}\rho^2\,d\rho$) gives $\int_0^{{{R}}} \frac{{{c_tex}\rho^2}}{{1 + {k_tex}\rho^3}}\,d\rho = {frac_tex}\ln({1 + k * R**3})$."

        if _all_distinct([ans, dist_meta[0][0], dist_meta[1][0], dist_meta[2][0], dist_meta[3][0]]):
            break

    # Independent check in cylindrical coordinates via smooth 2D quadrature
    with mpmath.workdps(18):
        Rf, kf = mpmath.mpf(R), mpmath.mpf(k)
        th_f = mpmath.mpf(float(sp.N(th_span)))
        if ftype == "exp":
            def f_cyl(rho2):
                return mpmath.exp(kf * rho2 * mpmath.sqrt(rho2))
        else:
            cf = mpmath.mpf(c)

            def f_cyl(rho2):
                return cf / (1 + kf * rho2 * mpmath.sqrt(rho2))

        q_val = mpmath.quad(
            lambda z, s: 0.5 * (Rf**2 - z * z) * f_cyl(z * z + s * (Rf**2 - z * z)),
            [0, Rf],
            [0, 1],
        )
        chk = _mp_float(half_fac * th_f * q_val)

    reg_desc = reg_fmt.format(R2=R * R)
    # Options are printed by sympy, which writes the natural logarithm as \log
    log_note = r" In the answer choices, $\log$ means the natural logarithm $\ln$." if ftype == "inv" else ""
    phi_lim = r"\pi" if reg_key == "full" else r"\frac{\pi}{2}"
    th_lim = r"\frac{\pi}{2}" if reg_key == "octant" else r"2\pi"
    ans_tex = tex(ans).replace(r"\log", r"\ln")
    return Q(
        stem=rf"Evaluate $\iiint_E {f_tex}\,dV$, where $E$ is {reg_desc}.{log_note}",
        answer=ans,
        distractors=dist_meta,
        solution=[
            rf"In spherical coordinates, $(x^2+y^2+z^2)^{{3/2}} = \rho^3$ and $0 \le \rho \le {R}$, and the angles contribute $\int_0^{{{th_lim}}}\!\int_0^{{{phi_lim}}}\sin\varphi\,d\varphi\,d\theta = {tex(Omega)}$.",
            r"The factor $\rho^2$ in $dV = \rho^2\sin\varphi\,d\rho\,d\varphi\,d\theta$ supplies the exact derivative needed for a substitution in $\rho^3$.",
            sub_step,
            rf"Multiplying by the angular factor ${tex(Omega)}$ gives ${ans_tex}$.",
        ],
        idea=r"The spherical Jacobian supplies $\rho^2\,d\rho = \frac{1}{3}d(\rho^3)$, which makes integrands depending on $(x^2+y^2+z^2)^{3/2}$ elementary to integrate.",
        hints=[
            r"Rewrite $(x^2+y^2+z^2)^{3/2}$ as a power of $\rho$ and include the full Jacobian $\rho^2\sin\varphi$.",
            r"Notice how $\rho^2\,d\rho$ pairs naturally with a $u$-substitution involving $\rho^3$.",
        ],
        check=chk,
    )
