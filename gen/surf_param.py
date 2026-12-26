"""Parametrized surfaces, surface area and surface integrals of scalar functions (Briggs 17.6)."""
import numpy as np
import sympy as sp
from scipy.optimize import brentq

from gen.core import Q, family, nz, tex, vec

pi = sp.pi
TAU = 2 * np.pi


# ---------- numerical tools used only by the independent checks ----------

def _grid(box, n=48):
    """Gauss-Legendre nodes and weights on the rectangle (u0, u1, v0, v1)."""
    t, w = np.polynomial.legendre.leggauss(n)
    u0, u1, v0, v1 = map(float, box)
    u, v = (u0 + u1 + (u1 - u0) * t) / 2, (v0 + v1 + (v1 - v0) * t) / 2
    U, V = np.meshgrid(u, v, indexing="ij")
    return U, V, np.outer(w, w) * (u1 - u0) * (v1 - v0) / 4


def _diff(fn, U, V):
    """Both partial derivatives of fn by the complex-step method (no symbolic formula)."""
    h = 1e-30
    one = np.ones_like(U)
    return np.imag(fn(U + 1j * h, V) * one) / h, np.imag(fn(U, V + 1j * h) * one) / h


def _surf(r, box, f=None):
    """Integral of f over the surface r(u, v), with tangent vectors found numerically."""
    U, V, W = _grid(box)
    parts = [_diff(lambda a, b, i=i: r(a, b)[i], U, V) for i in range(3)]
    tu, tv = (np.stack([p[j] for p in parts], axis=-1) for j in (0, 1))
    size = np.sqrt((np.cross(tu, tv) ** 2).sum(axis=-1))
    val = 1.0 if f is None else f(*[np.real(c) for c in r(U, V)])
    return float((W * size * val).sum())


def _plain(g, box):
    """Ordinary double integral of g(u, v) over a rectangle."""
    U, V, W = _grid(box)
    return float((W * g(U, V)).sum())


def _sphere_by_height(a):
    """Sphere of radius a with parameters (z, theta), not the spherical angles of the solutions."""
    return lambda z, t: (np.sqrt(a * a - z * z) * np.cos(t), np.sqrt(a * a - z * z) * np.sin(t), z)


def _distinct(vals):
    return len({round(float(v), 8) for v in vals}) == len(vals)


def _close(a, b):
    return abs(a - b) < 1e-8 * max(1, abs(a), abs(b))


# ---------- parametrized surfaces ----------

@family("surf_param.identify", ["surface-param"], 1, "concept", 60, "Identify a parametrized surface")
def identify(rng):
    a, h = rng.randint(2, 6), rng.randint(2, 6)
    cyl = (f"$x^2+y^2={a*a}$", lambda x, y, z: x**2 + y**2 - a * a)
    sphere = (f"$x^2+y^2+z^2={a*a}$", lambda x, y, z: x**2 + y**2 + z**2 - a * a)
    cone = (rf"$z={a}\sqrt{{x^2+y^2}}$", lambda x, y, z: z - a * np.sqrt(x**2 + y**2))
    par = (f"$z={a}(x^2+y^2)$", lambda x, y, z: z - a * (x**2 + y**2))
    case = rng.choice(["cylinder", "cone", "paraboloid", "sphere", "plane", "sideways"])
    if case == "cylinder":
        r = rf"\langle {a}\cos u,\ {a}\sin u,\ v\rangle"
        dom, box = rf"$0\le u\le 2\pi$, $0\le v\le {h}$", (0, TAU, 0, h)
        fn = lambda u, v: (a * np.cos(u), a * np.sin(u), v)
        opts = [cyl, (f"$x^2+y^2={a}$", lambda x, y, z: x**2 + y**2 - a), sphere, cone, par]
        why = [("algebra", "The radius must be squared on the right side."),
               ("concept", "Here z is free and is not tied to x and y, so the points do not stay at a fixed distance from the origin."),
               ("concept", "On a cone the radius grows with z, but here the radius is constant."),
               ("concept", "On a paraboloid z depends on the radius, but here z is an independent parameter.")]
        step = rf"$x^2+y^2={a*a}\cos^2u+{a*a}\sin^2u={a*a}$, while $z=v$ is free."
    elif case == "cone":
        r = rf"\langle v\cos u,\ v\sin u,\ {a}v\rangle"
        dom, box = rf"$0\le u\le 2\pi$, $0\le v\le {h}$", (0, TAU, 0, h)
        fn = lambda u, v: (v * np.cos(u), v * np.sin(u), a * v)
        opts = [cone, par, cyl, (rf"$z=\frac{{1}}{{{a}}}\sqrt{{x^2+y^2}}$", lambda x, y, z: z - np.sqrt(x**2 + y**2) / a), sphere]
        why = [("algebra", "This uses the squared radius, but z is proportional to the radius itself."),
               ("concept", "The radius is v, which changes, so the surface is not a cylinder."),
               ("algebra", "The slope was inverted: z is the larger multiple of the radius."),
               ("concept", "The distance from the origin grows with v, so this is not a sphere.")]
        step = rf"$\sqrt{{x^2+y^2}}=v$ because $v\ge 0$, and $z={a}v$."
    elif case == "paraboloid":
        r = rf"\langle v\cos u,\ v\sin u,\ {a}v^2\rangle"
        dom, box = rf"$0\le u\le 2\pi$, $0\le v\le {h}$", (0, TAU, 0, h)
        fn = lambda u, v: (v * np.cos(u), v * np.sin(u), a * v**2)
        opts = [par, cone, (f"$z={a*a}(x^2+y^2)$", lambda x, y, z: z - a * a * (x**2 + y**2)), cyl, sphere]
        why = [("algebra", "This makes z proportional to v, but z contains the square of v."),
               ("algebra", "Only v is squared in the third component, not the coefficient."),
               ("concept", "The radius is v, which changes, so the surface is not a cylinder."),
               ("concept", "The distance from the origin is not constant on this surface.")]
        step = rf"$x^2+y^2=v^2$ and $z={a}v^2$."
    elif case == "sphere":
        r = rf"\langle {a}\sin u\cos v,\ {a}\sin u\sin v,\ {a}\cos u\rangle"
        dom, box = r"$0\le u\le \pi$, $0\le v\le 2\pi$", (0, np.pi, 0, TAU)
        fn = lambda u, v: (a * np.sin(u) * np.cos(v), a * np.sin(u) * np.sin(v), a * np.cos(u))
        opts = [sphere, (f"$x^2+y^2+z^2={a}$", lambda x, y, z: x**2 + y**2 + z**2 - a), cyl, cone, par]
        why = [("algebra", "The radius must be squared on the right side."),
               ("concept", "The distance to the z-axis changes with u, so this is not a cylinder."),
               ("concept", "A cone needs a constant ratio of z to the radius, but here that ratio changes with u."),
               ("concept", "Here z can be negative, while this paraboloid has no points below the xy-plane.")]
        step = rf"$x^2+y^2={a*a}\sin^2u$ and $z^2={a*a}\cos^2u$, so the sum of all three squares is ${a*a}$."
    elif case == "plane":
        r = rf"\langle u+v,\ u-v,\ {2*a}u\rangle"
        dom, box = rf"$0\le u\le {h}$, $0\le v\le {h}$", (0, h, 0, h)
        fn = lambda u, v: (u + v, u - v, 2 * a * u)
        opts = [(f"$z={a}(x+y)$", lambda x, y, z: z - a * (x + y)), (f"$z={2*a}(x+y)$", lambda x, y, z: z - 2 * a * (x + y)),
                (f"$z={a}(x-y)$", lambda x, y, z: z - a * (x - y)), (f"$z={2*a}x$", lambda x, y, z: z - 2 * a * x), par]
        why = [("algebra", "Adding x and y gives 2u, not u, so a factor of one half is missing."),
               ("sign", "The difference of x and y gives 2v, but z depends on u."),
               ("concept", "The parameter u was confused with the coordinate x."),
               ("concept", "Every component is linear in u and v, so the surface is flat.")]
        step = rf"$x+y=2u$, so $u=\frac{{x+y}}{{2}}$ and $z={2*a}u={a}(x+y)$."
    else:
        r = rf"\langle {a}\cos u,\ v,\ {a}\sin u\rangle"
        dom, box = rf"$0\le u\le 2\pi$, $0\le v\le {h}$", (0, TAU, 0, h)
        fn = lambda u, v: (a * np.cos(u), v, a * np.sin(u))
        opts = [(f"$x^2+z^2={a*a}$", lambda x, y, z: x**2 + z**2 - a * a), cyl,
                (f"$y^2+z^2={a*a}$", lambda x, y, z: y**2 + z**2 - a * a), sphere,
                (f"$x^2+z^2={a}$", lambda x, y, z: x**2 + z**2 - a)]
        why = [("misread", "The sine is in the third component, so the circle uses x and z."),
               ("misread", "The cosine is in the first component, so the circle uses x and z."),
               ("concept", "The coordinate y is free, so the distance to the origin is not constant."),
               ("algebra", "The radius must be squared on the right side.")]
        step = rf"$x^2+z^2={a*a}\cos^2u+{a*a}\sin^2u={a*a}$, while $y=v$ is free."

    def check():
        U, V, _ = _grid(box, 9)
        return [bool(np.allclose(g(*fn(U, V)), 0, atol=1e-8)) for _, g in opts]
    return Q(
        stem=rf"A surface is parametrized by $\mathbf r(u,v)={r}$ for {dom}. Which equation is satisfied by every point of the surface?",
        answer=opts[0][0], distractors=[(o[0], *w) for o, w in zip(opts[1:], why)],
        solution=["Name the components $x$, $y$, $z$ and eliminate the parameters.", step, f"Every point satisfies {opts[0][0]}."],
        idea="To identify a parametrized surface, eliminate the parameters. A parameter that appears alone in one component gives a free direction.",
        hints=["Look for a combination of the components that removes a parameter.", r"Try $\cos^2+\sin^2=1$, or add two components."],
        check=check)


@family("surf_param.normal_vector", ["surface-param", "cross-product"], 2, "compute", 100, "Normal vector from the tangent vectors")
def normal_vector(rng):
    while True:
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        u0, v0 = nz(rng, -2, 3), nz(rng, -2, 3)
        if a * b == 1 or u0 == v0:
            continue

        def cross(u, v):
            return sp.Matrix([1, b, c * v]).cross(sp.Matrix([a, 1, c * u]))
        n = cross(u0, v0)
        opts = [sp.Tuple(*n), sp.Tuple(*(-n)), sp.Tuple(n[0], -n[1], n[2]), sp.Tuple(*cross(v0, u0)), sp.Tuple(a, b, c * c * u0 * v0)]
        if len(set(opts)) == 5 and n[0] and n[1]:
            break
    u, v, x, y = sp.symbols("u v x y")
    # Independent: write the surface as a graph z = g(x, y); the normal is the Jacobian times <-z_x, -z_y, 1>.
    s = sp.solve([u + a * v - x, b * u + v - y], [u, v])
    g = c * s[u] * s[v]
    at = {x: u0 + a * v0, y: b * u0 + v0}
    J = 1 - a * b
    chk = sp.Tuple(-J * sp.diff(g, x).subs(at), -J * sp.diff(g, y).subs(at), J)
    return Q(
        stem=rf"A surface is parametrized by $\mathbf r(u,v)={vec([u + a*v, b*u + v, c*u*v])}$ for all real $u,v$. "
             rf"Find the normal vector $\mathbf t_u\times\mathbf t_v$, in this order, at $(u,v)=({u0},{v0})$. Options list the components.",
        answer=opts[0],
        distractors=[(opts[1], "orientation", "This is the cross product in the reverse order, which points the opposite way."),
                     (opts[2], "sign", "The minus sign on the middle component of the determinant was missed."),
                     (opts[3], "misread", "The values of u and v were exchanged when they were substituted."),
                     (opts[4], "formula", "Matching components were multiplied, which is not a cross product.")],
        solution=[rf"$\mathbf t_u={vec([1, b, c*v])}$ and $\mathbf t_v={vec([a, 1, c*u])}$.",
                  rf"At $({u0},{v0})$: $\mathbf t_u={vec([1, b, c*v0])}$ and $\mathbf t_v={vec([a, 1, c*u0])}$.",
                  rf"$\mathbf t_u\times\mathbf t_v={vec(n)}$."],
        idea="The two partial derivatives of the parametrization are tangent to the surface. Their cross product is normal to it.",
        hints=["Differentiate each component with respect to u, then with respect to v.", "Substitute the point before taking the cross product."],
        check=chk)


@family("surf_param.cover_once", ["surface-param", "spherical"], 3, "region", 90, "Parameter ranges that cover a surface once")
def cover_once(rng):
    a = rng.randint(2, 9)
    P = sp.pi
    full, half, top = (0, P, 0, 2 * P), (0, P, 0, P), (0, P / 2, 0, 2 * P)
    twice = "concept", "Negative values of the first angle repeat points already reached, so the piece is covered twice."
    cases = [
        ("the whole sphere", lambda x, y, z: True, full, [
            ((0, 2 * P, 0, 2 * P), "coordinates", "Letting the first angle run to a full turn covers the sphere twice."),
            (half, "region", "This gives only the half of the sphere where y is not negative."),
            (top, "region", "This gives only the upper half of the sphere."),
            ((-P / 2, P / 2, 0, 2 * P), "coordinates", "This covers the upper half twice and misses the lower half.")]),
        (r"the half of the sphere with $z\ge 0$", lambda x, y, z: z > 0, top, [
            (full, "region", "This gives the whole sphere, not only the upper half."),
            (half, "region", "This gives the half where y is not negative, not the upper half."),
            ((-P / 2, P / 2, 0, 2 * P), *twice),
            ((0, P / 2, 0, P), "region", "This gives only half of the required piece.")]),
        (r"the half of the sphere with $z\le 0$", lambda x, y, z: z < 0, (P / 2, P, 0, 2 * P), [
            (top, "coordinates", "The first angle is measured from the positive z-axis, so this is the upper half."),
            ((0, P, P, 2 * P), "region", "This gives the half where y is not positive."),
            ((P / 2, 3 * P / 2, 0, 2 * P), "coordinates", "The first angle runs too far, so the lower half is covered twice."),
            ((P / 2, P, 0, P), "region", "This gives only half of the required piece.")]),
        (r"the half of the sphere with $y\ge 0$", lambda x, y, z: y > 0, half, [
            (full, "region", "This gives the whole sphere."),
            (top, "region", "This gives the upper half, where z is not negative."),
            ((0, P, -P / 2, P / 2), "coordinates", "This gives the half where x is not negative."),
            ((0, 2 * P, 0, P), "coordinates", "A full turn of the first angle also reaches points with negative y.")]),
        (r"the half of the sphere with $x\ge 0$", lambda x, y, z: x > 0, (0, P, -P / 2, P / 2), [
            (half, "coordinates", "This gives the half where y is not negative."),
            (top, "region", "This gives the upper half, where z is not negative."),
            ((0, P, P / 2, 3 * P / 2), "sign", "The cosine is negative on this range, so this is the half where x is not positive."),
            (full, "region", "This gives the whole sphere.")]),
        (r"the part of the sphere with $z\ge\sqrt{x^2+y^2}$", lambda x, y, z: z > np.hypot(x, y), (0, P / 4, 0, 2 * P), [
            ((P / 4, P / 2, 0, 2 * P), "region", "This gives the band between the cone and the xy-plane."),
            ((0, P / 4, 0, P), "region", "This gives only half of the required piece."),
            ((-P / 4, P / 4, 0, 2 * P), *twice),
            (top, "region", "This gives the whole upper half, including points below the cone.")]),
    ]
    name, inside, good, bad = rng.choice(cases)

    def show(d):
        return rf"${tex(d[0])}\le \varphi\le {tex(d[1])},\quad {tex(d[2])}\le\theta\le {tex(d[3])}$"
    boxes = [good] + [d[0] for d in bad]

    def check():
        # Count how many parameter pairs in each box hit each sample point; need 1 inside the piece and 0 outside.
        gen = np.random.default_rng(1)
        pts = gen.normal(size=(300, 3))
        pts /= np.linalg.norm(pts, axis=1)[:, None]
        res = []
        for d in boxes:
            p0, p1, t0, t1 = map(float, d)
            ok = True
            for x, y, z in pts:
                p, t = np.arccos(z), np.arctan2(y, x)
                hits = sum(p0 <= s + TAU * i <= p1 and t0 <= q + TAU * j <= t1
                           for s, q in ((p, t), (-p, t + np.pi)) for i in (-1, 0, 1) for j in (-2, -1, 0, 1, 2))
                ok = ok and hits == int(bool(inside(x, y, z)))
            res.append(ok)
        return res
    return Q(
        stem=rf"The sphere $x^2+y^2+z^2={a*a}$ is parametrized by $\mathbf r(\varphi,\theta)=\langle {a}\sin\varphi\cos\theta,\ {a}\sin\varphi\sin\theta,\ {a}\cos\varphi\rangle$. "
             f"Which parameter ranges cover {name} exactly once, except possibly for repeated points along curves?",
        answer=show(good), distractors=[(show(d[0]), d[1], d[2]) for d in bad],
        solution=[r"The angle $\varphi$ is measured from the positive $z$-axis. Values from $0$ to $\pi$ reach every height once.",
                  r"The angle $\theta$ turns around the $z$-axis. The signs of $x$ and $y$ follow $\cos\theta$ and $\sin\theta$ when $\sin\varphi\ge 0$.",
                  *([r"The cone condition becomes $\cos\varphi\ge\sin\varphi$. On $0\le\varphi\le\pi$, this gives $0\le\varphi\le\pi/4$, with a full turn in $\theta$."] if "sqrt" in name else []),
                  f"For {name}, the ranges are {show(good)}."],
        idea="A parametrization needs both a formula and a domain. A domain that is too large counts area twice, and one that is too small misses part of the surface.",
        hints=[r"Which values of $\varphi$ give the required heights?", "Then decide how far you must turn around the z-axis. Watch for points reached twice."],
        check=check)


@family("surf_param.revolution", ["surface-param"], 3, "equivalent", 90, "Parametrize a surface of revolution")
def revolution(rng):
    f, fn = rng.choice([("u^2", lambda u: u**2), ("e^{u}", np.exp), ("(1+u^2)", lambda u: 1 + u**2), ("u^3", lambda u: u**3),
                        (r"(2+\sin u)", lambda u: 2 + np.sin(u)), (r"\sqrt{u}", np.sqrt)])
    p = rng.randint(1, 2)
    q = p + rng.randint(1, 2)
    axis = rng.choice(["x", "z"])
    c, s = np.cos, np.sin
    aboutx = (rf"$\langle u,\ {f}\cos v,\ {f}\sin v\rangle$", lambda u, v: (u, fn(u) * c(v), fn(u) * s(v)))
    aboutz = (rf"$\langle {f}\cos v,\ {f}\sin v,\ u\rangle$", lambda u, v: (fn(u) * c(v), fn(u) * s(v), u))
    bowl = (rf"$\langle u\cos v,\ u\sin v,\ {f}\rangle$", lambda u, v: (u * c(v), u * s(v), fn(u)))
    if axis == "x":
        opts = [aboutx, aboutz, bowl, (r"$\langle u,\ \cos v,\ \sin v\rangle$", lambda u, v: (u, c(v), s(v))),
                (rf"$\langle u,\ {f}\cos v,\ u\sin v\rangle$", lambda u, v: (u, fn(u) * c(v), u * s(v)))]
        curve = f"y={f.replace('u', 'x')}"
    else:
        opts = [aboutz, aboutx, bowl, (r"$\langle \cos v,\ \sin v,\ u\rangle$", lambda u, v: (c(v), s(v), u)),
                (rf"$\langle {f}\cos v,\ u\sin v,\ u\rangle$", lambda u, v: (fn(u) * c(v), u * s(v), u))]
        curve = f"x={f.replace('u', 'z')}"
    curve = curve.replace("(", "").replace(")", "")
    plane = "xy" if axis == "x" else "xz"

    def check():
        U, V, _ = _grid((p, q, 0, TAU), 12)
        res = []
        for _, r in opts:
            x, y, z = r(U, V)
            t, m, n = (x, y, z) if axis == "x" else (z, x, y)
            on = np.allclose(m**2 + n**2, fn(np.abs(t)) ** 2) and t.min() >= p and t.max() <= q
            allround = len({(bool(i), bool(j)) for i, j in zip((m > 0).ravel(), (n > 0).ravel())}) == 4
            res.append(bool(on and allround))
        return res
    return Q(
        stem=rf"The curve ${curve}$, ${p}\le {axis}\le {q}$, in the ${plane}$-plane is revolved about the ${axis}$-axis. "
             rf"Which $\mathbf r(u,v)$, with ${p}\le u\le {q}$ and $0\le v\le 2\pi$, parametrizes the resulting surface?",
        answer=opts[0][0],
        distractors=[(opts[1][0], "coordinates", "This has the right circles, but they turn about the wrong axis."),
                     (opts[2][0], "concept", "Here the parameter is the radius and the function is the height, so the two roles are exchanged."),
                     (opts[3][0], "formula", "Every circle has radius 1, so this is a cylinder and the curve is ignored."),
                     (opts[4][0], "algebra", "The cosine and sine have different multipliers, so the cross sections are not circles of the right radius.")],
        solution=[rf"Use $u$ for the position along the ${axis}$-axis.",
                  rf"The cross section at $u$ is a circle of radius ${f}$, so the other two coordinates are ${f}\cos v$ and ${f}\sin v$.",
                  rf"$\mathbf r(u,v)=$ {opts[0][0]}."],
        idea="For a surface of revolution, one parameter moves along the axis and the other turns around it. The function gives the radius.",
        hints=["Which coordinate stays unchanged during the rotation?", "What is the radius of the circle at a fixed position on the axis?"],
        check=check)


# ---------- surface area ----------

@family("surf_param.plane_area", ["surface-area"], 1, "compute", 60, "Area of a plane over a region")
def plane_area(rng):
    while True:
        p, q, c = nz(rng, -4, 4), nz(rng, -4, 4), rng.randint(5, 12)
        disk = rng.random() < 0.5
        a, b = rng.randint(1, 4), rng.randint(1, 5)
        base = pi * a * a if disk else sp.Integer(a * b)
        S = 1 + p * p + q * q
        vals = [base * sp.sqrt(S), base, base * S, base * sp.sqrt(p * p + q * q), base * (1 + abs(p) + abs(q))]
        if S in (3, 6, 9, 11, 14, 18, 19, 21) and _distinct(vals):
            break
    x, y = sp.symbols("x y")
    if disk:
        region = f"disk $x^2+y^2\\le {a*a}$"
        chk = _surf(lambda r, t: (r * np.cos(t), r * np.sin(t), c + p * r * np.cos(t) + q * r * np.sin(t)), (0, a, 0, TAU))
    else:
        region = rf"rectangle $0\le x\le {a}$, $0\le y\le {b}$"
        chk = _surf(lambda u, v: (u, v, c + p * u + q * v), (0, a, 0, b))
    return Q(
        stem=f"Find the area of the part of the plane $z={tex(c + p*x + q*y)}$ that lies directly above or below the {region} in the $xy$-plane.",
        answer=vals[0],
        distractors=[(vals[1], "concept", "This is the area of the shadow in the xy-plane, not of the tilted piece."),
                     (vals[2], "formula", "The square root in the stretching factor was forgotten."),
                     (vals[3], "formula", "The 1 under the square root was left out."),
                     (vals[4], "algebra", "The square root was taken term by term, which is not allowed for a sum.")],
        solution=[f"$z_x={p}$ and $z_y={q}$.", rf"The factor is $\sqrt{{1+z_x^2+z_y^2}}=\sqrt{{1+{p*p}+{q*q}}}={tex(sp.sqrt(S))}$, a constant.",
                  rf"The region has area ${tex(base)}$, so the surface area is ${tex(vals[0])}$."],
        idea="A plane has a constant stretching factor, so its area is that factor times the area of the shadow.",
        hints=["Find the two slopes of the plane.", "Is the stretching factor the same at every point?"],
        check=chk)


@family("surf_param.same_area", ["surface-area"], 2, "concept", 75, "Which change keeps the surface area")
def same_area(rng):
    pool = [("x^2+y^2", lambda x, y: x**2 + y**2), ("xy", lambda x, y: x * y), ("x^2-y", lambda x, y: x**2 - y),
            ("2x+y^2", lambda x, y: 2 * x + y**2), ("x^2+3y", lambda x, y: x**2 + 3 * y), ("x^2y", lambda x, y: x**2 * y)]
    while True:
        ft, f = rng.choice(pool)
        a, b, c, k, m = rng.randint(1, 3), rng.randint(1, 3), rng.randint(2, 9), rng.randint(2, 4), rng.randint(1, 4)
        flip = rng.random() < 0.6
        mt = "" if m == 1 else m
        opts = [(f"$z={c}-f(x,y)$", lambda x, y: c - f(x, y)) if flip else (f"$z=f(x,y)+{c}$", lambda x, y: f(x, y) + c),
                (f"$z={k}f(x,y)$", lambda x, y: k * f(x, y)), (f"$z=f(x,y)+{mt}x$", lambda x, y: f(x, y) + m * x),
                ("$z=[f(x,y)]^2$", lambda x, y: f(x, y) ** 2), (rf"$z=\frac{{1}}{{{k}}}f(x,y)$", lambda x, y: f(x, y) / k)]

        def check(opts=opts, f=f, a=a, b=b):
            def area(g):
                return _surf(lambda u, v: (u, v, g(u, v)), (0, a, 0, b))
            return [_close(area(g), area(f)) for _, g in opts]
        if check() == [True, False, False, False, False]:
            break
    return Q(
        stem=rf"Let $f(x,y)={ft}$ and let $R$ be the rectangle $0\le x\le {a}$, $0\le y\le {b}$. "
             "Which surface over $R$ has the same area as the surface $z=f(x,y)$ over $R$?",
        answer=opts[0][0],
        distractors=[(opts[1][0], "concept", "Scaling the height scales both slopes, so the stretching factor grows."),
                     (opts[2][0], "concept", "The added linear term changes the slope in the x direction."),
                     (opts[3][0], "algebra", "By the chain rule, squaring multiplies the slopes by twice the function."),
                     (opts[4][0], "concept", "Scaling the height down makes the surface flatter, so its area is smaller.")],
        solution=[r"The area is $\iint_R\sqrt{1+z_x^2+z_y^2}\,dA$. It depends only on the squares of the slopes.",
                  ("The surface is reflected and shifted, so both slopes only change sign." if flip else "The surface is only shifted up, so both slopes are unchanged."),
                  f"The surface with the same area is {opts[0][0]}."],
        idea="Surface area depends on slopes, not on height. Vertical shifts and reflections keep it, while scaling the height changes it.",
        hints=["Write the area integral. Which features of the function appear in it?", "Compare the squares of the two partial derivatives."],
        check=check)


@family("surf_param.cylinder_slanted", ["surface-area", "surface-param"], 3, "compute", 110, "Side of a cylinder under a slanted plane")
def cylinder_slanted(rng):
    while True:
        a, m = rng.randint(1, 5), nz(rng, -3, 3)
        h = abs(m) * a + rng.randint(1, 5)
        var = rng.choice("xy")
        vals = [2 * pi * a * h, pi * a * a * h, 2 * pi * h, pi * a * a * sp.sqrt(1 + m * m), 2 * pi * a * (h + abs(m) * a)]
        if _distinct(vals):
            break
    trig = r"\cos\theta" if var == "x" else r"\sin\theta"
    tr = np.cos if var == "x" else np.sin
    chk = _surf(lambda t, s: (a * np.cos(t), a * np.sin(t), s * (h + m * a * tr(t))), (0, TAU, 0, 1))
    top = tex(h + m * sp.Symbol(var))
    wave = tex(m * a) if abs(m * a) != 1 else ("" if m * a > 0 else "-")
    lin = f"{h}{'' if m < 0 else '+'}{wave}{trig}"
    return Q(
        stem=rf"Find the area of the part of the cylinder $x^2+y^2={a*a}$ between the plane $z=0$ and the plane $z={top}$. Count only the curved side.",
        answer=vals[0],
        distractors=[(vals[1], "concept", "This is the volume of the solid, not the area of its side."),
                     (vals[2], "formula", "The length of the normal vector, which equals the radius, was left out."),
                     (vals[3], "misread", "This is the area of the slanted top, not of the curved side."),
                     (vals[4], "region", "This uses the greatest height all the way around.")],
        solution=[rf"Use $\mathbf r(\theta,z)=\langle {a}\cos\theta,{a}\sin\theta,z\rangle$. Then $\lVert\mathbf t_\theta\times\mathbf t_z\rVert={a}$.",
                  rf"The height at angle $\theta$ is ${lin}$, which is always positive.",
                  rf"Area $={a}\int_0^{{2\pi}}({lin})\,d\theta={tex(vals[0])}$, because the trigonometric term integrates to $0$."],
        idea="On the side of a cylinder the area element is the radius times the angle and height elements. The top limit may depend on the angle.",
        hints=["Use the angle and the height as the two parameters.", "Express the height of the top plane along the circle using the angle."],
        check=chk)


@family("surf_param.quadratic_area", ["surface-area"], 3, "compute", 150, "Area of a curved graph over a disk")
def quadratic_area(rng):
    k, m = rng.choice([(1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (2, 5)])
    a2 = sp.Rational(m * m - 1, k * k)
    c = rng.randint(1, 9)
    shape = rng.choice(["up", "down", "saddle"])
    x, y = sp.symbols("x y")
    co = "" if k == 2 else r"\frac{1}{2}"
    if shape == "up":
        zt, g = f"{co}(x^2+y^2)", lambda X, Y: k * (X**2 + Y**2) / 2
    elif shape == "down":
        zt, g = f"{c}-{co}(x^2+y^2)", lambda X, Y: c - k * (X**2 + Y**2) / 2
    else:
        zt, g = f"{tex(k*x*y)}+{c}", lambda X, Y: k * X * Y + c
    if shape == "up" and k == 2:
        zt = "x^2+y^2"
    zxy = {"up": (k * x, k * y), "down": (-k * x, -k * y), "saddle": (k * y, k * x)}[shape]
    C = 2 * pi / (3 * k * k)
    vals = [C * (m**3 - 1), pi * a2, C * m**3, 2 * C * (m**3 - 1), pi * a2 + pi * k * k * a2**2 / 2]
    assert _distinct(vals)
    chk = _surf(lambda r, t: (r * np.cos(t), r * np.sin(t), g(r * np.cos(t), r * np.sin(t))), (0, float(sp.sqrt(a2)), 0, TAU))
    kk = "" if k == 1 else k * k
    return Q(
        stem=rf"Find the area of the part of the surface $z={zt}$ that lies inside the cylinder $x^2+y^2={tex(a2)}$.",
        answer=vals[0],
        distractors=[(vals[1], "concept", "This is the area of the shadow, without the stretching factor."),
                     (vals[2], "calculation", "The lower limit was dropped, but the antiderivative is not zero there."),
                     (vals[3], "algebra", "The factor one half from the substitution was lost."),
                     (vals[4], "formula", "The square root in the stretching factor was forgotten.")],
        solution=[rf"$z_x={tex(zxy[0])}$ and $z_y={tex(zxy[1])}$, so the factor is $\sqrt{{1+{kk}(x^2+y^2)}}=\sqrt{{1+{kk}r^2}}$.",
                  rf"In polar coordinates, area $=\int_0^{{2\pi}}\int_0^{{{tex(sp.sqrt(a2))}}}\sqrt{{1+{kk}r^2}}\;r\,dr\,d\theta$.",
                  rf"With $w=1+{kk}r^2$, which runs from $1$ to ${m*m}$, this is ${tex(C)}\left[w^{{3/2}}\right]_1^{{{m*m}}}={tex(C)}({m**3}-1)={tex(vals[0])}$."],
        idea="When the slopes give a factor that depends only on the radius, use polar coordinates. The extra factor r makes the substitution work.",
        hints=["Find the stretching factor and write it with r.", "Do not forget the polar area element, then substitute for the whole expression under the root."],
        check=chk)


@family("surf_param.sphere_cap", ["surface-area", "surface-param", "spherical"], 3, "compute", 120, "Area of a spherical cap")
def sphere_cap(rng):
    while True:
        a = rng.randint(2, 8)
        h = rng.randint(1, a - 1)
        vals = [2 * pi * a * (a - h), pi * (a * a - h * h), 2 * pi * (a - h), 2 * pi * a * h, 2 * pi * a * a]
        if _distinct(vals):
            break
    ratio = sp.Rational(h, a)
    return Q(
        stem=rf"Find the area of the part of the sphere $x^2+y^2+z^2={a*a}$ with $z\ge {h}$. Do not include the flat disk below it.",
        answer=vals[0],
        distractors=[(vals[1], "concept", "This is the area of the shadow disk, not of the curved cap."),
                     (vals[2], "formula", "Only one factor of the radius was used in the area element instead of the radius squared."),
                     (vals[3], "region", "This is the band between the xy-plane and the cap, which is the wrong piece."),
                     (vals[4], "region", "This is the whole upper hemisphere.")],
        solution=[rf"On the sphere, $dS={a*a}\sin\varphi\,d\varphi\,d\theta$.",
                  rf"The edge $z={h}$ gives $\cos\varphi_0={tex(ratio)}$, so $0\le\varphi\le\varphi_0$ and $0\le\theta\le 2\pi$.",
                  rf"Area $=2\pi\cdot {a*a}\,(1-\cos\varphi_0)=2\pi\cdot {a*a}\cdot {tex(1-ratio)}={tex(vals[0])}$."],
        idea="The area element on a sphere is the radius squared times the sine of the polar angle. The area of a cap is proportional to its height.",
        hints=["Use the two spherical angles as parameters.", "You only need the cosine of the limiting angle, not the angle itself."],
        check=_surf(_sphere_by_height(a), (h, a, 0, TAU)))


@family("surf_param.cone_find_error", ["surface-area"], 3, "find-error", 110, "Find the wrong line in a cone area")
def cone_find_error(rng):
    k, R, err = rng.randint(2, 5), rng.randint(1, 5), rng.randint(1, 5)
    H = k * R
    g2 = k if err == 1 else k * k                 # claimed z_x^2 + z_y^2
    rad = H if err == 2 else R                    # claimed shadow radius
    has_r = err != 3
    root = sp.sqrt(1 + g2)
    inner = sp.Rational(rad * rad, 2) if has_r else sp.Integer(rad)
    final = 2 * pi * root * inner * (2 if err == 4 else 1)
    lines = [rf"$z_x^2+z_y^2={g2}$ for $(x,y)\ne(0,0)$.",
             rf"The shadow in the $xy$-plane is the disk $x^2+y^2\le {rad*rad}$.",
             rf"Area $=\int_0^{{2\pi}}\int_0^{{{rad}}}{tex(root)}\,{'r' if has_r else ''}\,dr\,d\theta$",
             rf"$={tex(final)}$"]
    labels = ["Line 1 is the first wrong line.", "Line 2 is the first wrong line.", "Line 3 is the first wrong line.",
              "Line 4 is the first wrong line.", "Every line is correct."]
    fine = [("algebra", "The two squared slopes add to the square of the slope of the cone, as the line says."),
            ("region", "Setting the cone height equal to the given height does give this disk."),
            ("formula", "This line uses the earlier results and the polar area element correctly."),
            ("calculation", "The value does follow from the integral in the line before."),
            ("concept", "One line does break a rule, so the work is not fully correct.")]
    truth = ["", rf"Here $z_x=\frac{{{k}x}}{{\sqrt{{x^2+y^2}}}}$ and $z_y=\frac{{{k}y}}{{\sqrt{{x^2+y^2}}}}$, so $z_x^2+z_y^2={k*k}$, not ${k}$.",
             rf"The height ${H}$ is reached when ${k}\sqrt{{x^2+y^2}}={H}$, so the shadow has radius ${R}$, not ${H}$.",
             r"The polar area element is $dA=r\,dr\,d\theta$, and the factor $r$ is missing in line 3.",
             rf"$\int_0^{{{R}}}r\,dr=\frac{{{R*R}}}{{2}}$, and the factor one half was lost in line 4.",
             "Slopes, shadow, polar area element and integration all agree with the rules."][err]
    order = [err - 1] + [i for i in range(5) if i != err - 1]
    F, G, final_f = float(root), float(g2), float(final)

    def check():
        U, V, _ = _grid((0.5, 2, 0.5, 2), 6)
        zx, zy = _diff(lambda x, y: k * np.sqrt(x * x + y * y), U, V)
        ok1 = np.allclose(zx**2 + zy**2, G)
        ok2 = _close(brentq(lambda t: k * t - H, 0, 100), rad)
        xr, xt = _diff(lambda r, t: r * np.cos(t), U, V)
        yr, yt = _diff(lambda r, t: r * np.sin(t), U, V)
        weight = U if has_r else np.ones_like(U)
        ok3 = np.allclose(np.abs(xr * yt - xt * yr) * np.sqrt(1 + G), weight * F)
        ok4 = _close(_plain(lambda r, t: F * (r if has_r else 1 + 0 * r), (0, rad, 0, TAU)), final_f)
        ok = [bool(o) for o in (ok1, ok2, ok3, ok4)]
        flags = [all(ok[:i]) and not ok[i] for i in range(4)] + [all(ok)]
        return [flags[i] for i in order]
    return Q(
        stem=rf"A student finds the area of the part of the cone $z={k}\sqrt{{x^2+y^2}}$ with $0\le z\le {H}$. The vertex has zero surface area and may be omitted from the calculation. Judge each line using the lines before it."
             + "".join(f"\n\nLine {i}: {t}" for i, t in enumerate(lines, 1)) + "\n\nWhich statement is true?",
        answer=labels[err - 1], distractors=[(labels[i], *fine[i]) for i in order[1:]],
        solution=["Check the slopes, the shadow, the polar area element and the integration in turn.", truth,
                  rf"{labels[err-1]} The true area is ${tex(pi*R*R*sp.sqrt(1+k*k))}$."],
        idea="A surface area setup has three separate parts: the stretching factor, the shadow region and the area element.",
        hints=["Compute the two slopes yourself and add their squares.", "Find the radius of the shadow from the top height, then inspect the polar area element."],
        check=check)


@family("surf_param.radius_from_area", ["surface-area"], 4, "reverse", 150, "Find the radius from the surface area")
def radius_from_area(rng):
    while True:
        k, m = rng.randint(1, 3), rng.randint(2, 6)
        area = 2 * pi * sp.Rational(m**3 - 1, 3 * k * k)
        vals = [sp.sqrt(m * m - 1) / k, sp.Rational(m, k), sp.Rational(m * m - 1, k * k), sp.sqrt(m * m + 1) / k,
                sp.sqrt(sp.Rational(2 * (m**3 - 1), 3 * k * k))]
        if _distinct(vals):
            break
    co = {1: r"\frac{1}{2}", 2: "", 3: r"\frac{3}{2}"}[k]
    zt = f"{co}(x^2+y^2)" if co else "x^2+y^2"
    kk = "" if k == 1 else k * k

    def check():
        def gap(a):
            return _surf(lambda r, t: (r * np.cos(t), r * np.sin(t), k * r * r / 2), (0, a, 0, TAU)) - float(area)
        return sp.Float(brentq(gap, 0.01, 20, xtol=1e-13, rtol=1e-13))
    return Q(
        stem=rf"The part of the paraboloid $z={zt}$ inside the cylinder $x^2+y^2=a^2$, with $a>0$, has area ${tex(area)}$. Find $a$.",
        answer=vals[0],
        distractors=[(vals[1], "algebra", "The 1 under the square root was ignored when solving for the radius."),
                     (vals[2], "misread", "This is the square of the radius, not the radius."),
                     (vals[3], "sign", "The 1 was added instead of subtracted when solving for the radius."),
                     (vals[4], "concept", "This treats the surface as a flat disk with the given area.")],
        solution=[rf"Area $=\int_0^{{2\pi}}\int_0^a\sqrt{{1+{kk}r^2}}\;r\,dr\,d\theta={tex(2*pi/(3*k*k))}\left[(1+{kk}a^2)^{{3/2}}-1\right]$.",
                  rf"Setting this equal to ${tex(area)}$ gives $(1+{kk}a^2)^{{3/2}}={m**3}$, so $1+{kk}a^2={m*m}$.",
                  rf"Since $a>0$, $a={tex(vals[0])}$."],
        idea="Keep the radius as a symbol, compute the area, and then solve. A power of three halves is undone by a cube root followed by a square.",
        hints=["Compute the area with the letter a as the upper limit.", "Isolate the three-halves power and compare it with a perfect cube."],
        check=check())


@family("surf_param.roof_missing_info", ["surface-area", "gradient"], 4, "missing-info", 110, "Which fact determines the area")
def roof_missing_info(rng):
    a, b, m, c = rng.randint(2, 6), rng.randint(2, 6), rng.randint(1, 4), rng.randint(3, 9)
    opts = [rf"$\lVert\nabla f(x,y)\rVert={m}$ at every point of $R$.", rf"The average value of $\lVert\nabla f\rVert$ on $R$ is ${m}$.",
            rf"The average value of $f$ on $R$ is ${c}$.", rf"$f(x,y)={c}$ at every boundary point of $R$.",
            rf"At the centre of $R$, $f_x={m}$ and $f_y=0$."]

    def check():
        U, V, W = _grid((0, a, 0, b))

        def slope(f):
            fx, fy = _diff(f, U, V)
            return np.sqrt(fx**2 + fy**2)

        def mean(g):
            return float((W * g).sum()) / (a * b)

        def boundary(f):
            s = np.linspace(0, 1, 9)
            return all(np.allclose(f(x, y), c) for x, y in ((a * s, 0 * s), (a * s, b + 0 * s), (0 * s, b * s), (a + 0 * s, b * s)))

        def centre(f):
            fx, fy = _diff(f, np.array([[a / 2]]), np.array([[b / 2]]))
            return np.allclose(fx, m) and np.allclose(fy, 0)
        flat = lambda x, y: c + 0 * x
        plane = lambda x, y: m * x
        # Each fact is paired with example roofs that satisfy it; a sufficient fact must give equal areas.
        tests = [(lambda f: np.allclose(slope(f), m), [plane, lambda x, y: m * (0.6 * x - 0.8 * y), lambda x, y: m * np.sqrt((x + 1) ** 2 + (y + 1) ** 2)]),
                 (lambda f: _close(mean(slope(f)), m), [plane, lambda x, y: m * x * x / a]),
                 (lambda f: _close(mean(f(U, V)), c), [flat, lambda x, y: c + x - a / 2]),
                 (boundary, [flat, lambda x, y: c + x * (a - x) * y * (b - y)]),
                 (centre, [plane, lambda x, y: m * x + (x - a / 2) ** 2])]
        res = []
        for fact, roofs in tests:
            assert all(fact(f) for f in roofs)
            areas = [_surf(lambda u, v, f=f: (u, v, f(u, v)), (0, a, 0, b)) for f in roofs]
            res.append(all(_close(t, areas[0]) for t in areas))
        return res
    S = sp.sqrt(1 + m * m)
    return Q(
        stem=rf"A roof is the surface $z=f(x,y)$ over the rectangle $R$: $0\le x\le {a}$, $0\le y\le {b}$. The function $f$ has continuous first partial derivatives on $R$. "
             "Which fact, on its own, is enough to find the area of the roof?",
        answer=opts[0],
        distractors=[(opts[1], "concept", r"Knowing the average of $s=\lVert\nabla f\rVert$ does not determine the average of the nonlinear function $\sqrt{1+s^2}$."),
                     (opts[2], "concept", "Average height determines the integral of f over the rectangle, but area depends on slopes."),
                     (opts[3], "concept", "The roof can bulge inside while its edge stays fixed, so its area can change."),
                     (opts[4], "concept", "Slopes at one point say nothing about the slopes elsewhere.")],
        solution=[r"The area is $\iint_R\sqrt{1+\lVert\nabla f\rVert^2}\,dA$, so we need the slope size over all of $R$.",
                  rf"If $\lVert\nabla f\rVert={m}$ everywhere, the factor is the constant ${tex(S)}$ and the area is ${tex(S)}\cdot {a*b}={tex(S*a*b)}$.",
                  f"The sufficient fact is: {opts[0]}"],
        idea="The area of a graph is controlled by the length of the gradient at every point. Heights, edge values and single slopes are not enough.",
        hints=["Write the area integral using the gradient.", "For each fact, try to imagine two different roofs that satisfy it."],
        check=check)


# ---------- surface integrals of scalar functions ----------

@family("surf_param.plane_integral", ["surface-scalar"], 2, "compute", 120, "Integrate a function over a plane piece")
def plane_integral(rng):
    x, y = sp.symbols("x y")
    while True:
        p, q = rng.choice([(2, 2), (2, -2), (-2, 2), (1, 1), (1, -1), (1, 2), (2, 1), (-1, 2), (4, 1), (2, -1)])
        a, b, c, n = rng.choice([2, 4]), rng.choice([1, 2, 3, 4]), rng.randint(1, 6), rng.randint(1, 4)
        S = 1 + p * p + q * q
        I = sp.integrate(n * x + c + p * x + q * y, (x, 0, a), (y, 0, b))
        I0 = sp.integrate(n * x + c, (x, 0, a), (y, 0, b))
        vals = [sp.sqrt(S) * I, I, S * I, sp.sqrt(S) * I0, sp.sqrt(S - 1) * I]
        if I > 0 and I.is_integer and _distinct(vals):
            break
    zt, f = tex(c + p * x + q * y), f"{'' if n == 1 else n}x+z"
    return Q(
        stem=rf"Let $S$ be the part of the plane $z={zt}$ over the rectangle $0\le x\le {a}$, $0\le y\le {b}$. Evaluate $\iint_S ({f})\,dS$.",
        answer=vals[0],
        distractors=[(vals[1], "formula", "The stretching factor was left out, so this integrates over the shadow only."),
                     (vals[2], "formula", "The square root in the stretching factor was forgotten."),
                     (vals[3], "concept", "Only the constant term of the plane was used for z, but z changes over the surface."),
                     (vals[4], "formula", "The 1 under the square root was left out.")],
        solution=[rf"$dS=\sqrt{{1+({p})^2+({q})^2}}\,dA={tex(sp.sqrt(S))}\,dA$.",
                  rf"On $S$, ${f}={tex(sp.expand(n*x + c + p*x + q*y))}$.",
                  rf"$\int_0^{{{b}}}\int_0^{{{a}}}\left({tex(sp.expand(n*x + c + p*x + q*y))}\right)dx\,dy={tex(I)}$, so the surface integral is ${tex(vals[0])}$."],
        idea="Replace z by its formula on the surface, multiply by the stretching factor, and integrate over the shadow region.",
        hints=["Write the function using only x and y.", "What constant converts shadow area to surface area on this plane?"],
        check=_surf(lambda u, v: (u, v, c + p * u + q * v), (0, a, 0, b), lambda X, Y, Z: n * X + Z))


@family("surf_param.cylinder_integral", ["surface-scalar", "surface-param"], 3, "compute", 130, "Scalar integral over the side of a cylinder")
def cylinder_integral(rng):
    while True:
        a, h = rng.randint(2, 4), rng.randint(1, 6)
        var = rng.choice("xy")
        P, Z = pi * a**3 * h, pi * a * h * h      # contributions of the square term and of z
        vals = [P + Z, (P + Z) / a, 2 * P + Z, P + 2 * Z, pi * h * sp.Rational(a**4, 4) + pi * h * h * sp.Rational(a * a, 2)]
        if _distinct(vals):
            break
    trig = r"\cos^2\theta" if var == "x" else r"\sin^2\theta"
    return Q(
        stem=rf"Let $S$ be the curved side of the cylinder $x^2+y^2={a*a}$, $0\le z\le {h}$, without the top and bottom disks. Evaluate $\iint_S ({var}^2+z)\,dS$.",
        answer=vals[0],
        distractors=[(vals[1], "formula", "The length of the normal vector, which equals the radius, was left out of the area element."),
                     (vals[2], "concept", f"This replaces the square of {var} by the full radius squared, but only the sum of both squares has that value."),
                     (vals[3], "calculation", "This uses the top height for z everywhere instead of integrating z."),
                     (vals[4], "region", "This integrates over the solid inside the cylinder instead of over its side.")],
        solution=[rf"With $\mathbf r(\theta,z)=\langle {a}\cos\theta,{a}\sin\theta,z\rangle$, $dS={a}\,dz\,d\theta$ and ${var}^2={a*a}{trig}$.",
                  rf"The first term gives ${a}\cdot {a*a}\cdot {h}\int_0^{{2\pi}}{trig}\,d\theta={tex(P)}$.",
                  rf"The second term gives ${a}\cdot 2\pi\int_0^{{{h}}}z\,dz={tex(Z)}$.",
                  rf"The total is ${tex(vals[0])}$."],
        idea="On the side of a cylinder the radius is fixed, so the parameters are the angle and the height. The area element carries one factor of the radius.",
        hints=["Is the radius a variable on this surface?", "Split the integral into two parts and use the average of a squared sine or cosine."],
        check=_surf(lambda s, t: (a * np.sin(3 * s + t), a * np.cos(3 * s + t), h * s), (0, 1, 0, TAU),
                    lambda X, Y, Z_: (X if var == "x" else Y) ** 2 + Z_))


@family("surf_param.shell_mass", ["surface-scalar", "spherical"], 3, "compute", 130, "Mass of a hemispherical shell")
def shell_mass(rng):
    mode = rng.choice(["height", "axis"])
    while True:
        a, k = rng.randint(2, 6), rng.randint(1, 6)
        if mode == "height":
            vals = [k * pi * a**3, k * pi * a, k * 2 * pi * sp.Rational(a**3, 3), 2 * k * pi * a**3, k * pi * sp.Rational(a**4, 4)]
        else:
            vals = [k * pi * sp.Rational(4 * a**4, 3), k * pi * sp.Rational(4 * a * a, 3), k * pi * sp.Rational(a**4, 2),
                    2 * k * pi * a**4, k * pi * sp.Rational(4 * a**5, 15)]
        if _distinct(vals):
            break
    kt = "" if k == 1 else k
    if mode == "height":
        dens, fn, on = f"{kt}z", lambda X, Y, Z: k * Z, rf"{k*a}\cos\varphi"
        fourth = ("formula", "The sine in the area element was left out.")
        step = rf"$M=2\pi\cdot {k*a**3}\int_0^{{\pi/2}}\cos\varphi\sin\varphi\,d\varphi=2\pi\cdot {k*a**3}\cdot\frac12={tex(vals[0])}$."
    else:
        dens, fn, on = f"{kt}(x^2+y^2)", lambda X, Y, Z: k * (X**2 + Y**2), rf"{k*a*a}\sin^2\varphi"
        fourth = ("concept", "This uses the radius squared for the density, but only all three squares together have that value.")
        step = rf"$M=2\pi\cdot {k*a**4}\int_0^{{\pi/2}}\sin^3\varphi\,d\varphi=2\pi\cdot {k*a**4}\cdot\frac23={tex(vals[0])}$."
    return Q(
        stem=rf"A thin shell has the shape of the hemisphere $x^2+y^2+z^2={a*a}$, $z\ge 0$, without a base. Its density is $\delta(x,y,z)={dens}$ mass units per unit area. Find its mass.",
        answer=vals[0],
        distractors=[(vals[1], "formula", "The factor of the radius squared in the area element was left out."),
                     (vals[2], "concept", "This integrates over the flat shadow disk without the stretching factor."),
                     (vals[3], *fourth),
                     (vals[4], "region", "This is a triple integral over the solid half ball, not over the shell.")],
        solution=[rf"On the shell, $dS={a*a}\sin\varphi\,d\varphi\,d\theta$ with $0\le\varphi\le\frac{{\pi}}{{2}}$ and $0\le\theta\le 2\pi$.",
                  rf"The density on the shell is $\delta={on}$.", step],
        idea="The mass of a thin shell is the surface integral of its density. On a sphere, write the density in the two angles and use the spherical area element.",
        hints=["The radius is constant on the shell. Which two variables remain?", "Write the density in terms of the polar angle and include the full area element."],
        check=_surf(_sphere_by_height(a), (0, a, 0, TAU), fn))


@family("surf_param.setup_integral", ["surface-scalar", "surface-area"], 3, "equivalent", 100, "Choose the correct polar setup")
def setup_integral(rng):
    while True:
        m, R = rng.randint(1, 3), rng.randint(1, 3)
        c = m * R * R
        kind = rng.choice(["z", "z^2", "(x^2+y^2)z"])
        mr = "r^2" if m == 1 else f"{m}r^2"
        lead = "r^2" if "x" in kind else ""
        sq = "^2" if kind == "z^2" else ""
        good = f"{lead}({c}-{mr}){sq}"
        bad = rf"({mr}){sq}" if sq else rf"{lead}\cdot {mr}" if lead else mr

        def val(r, z, kind=kind):
            return z if kind == "z" else z * z if kind == "z^2" else r * r * z
        root = rf"\sqrt{{1+{4*m*m}r^2}}"

        def show(body):
            return rf"$\int_0^{{2\pi}}\int_0^{{{R}}}{body}\,dr\,d\theta$"
        w = lambda r, m=m: np.sqrt(1 + 4 * m * m * r * r)
        z = lambda r, m=m, c=c: c - m * r * r
        opts = [(show(rf"{good}\,{root}\;r"), lambda r, t, w=w, z=z: val(r, z(r)) * w(r) * r),
                (show(rf"{good}\,{root}"), lambda r, t, w=w, z=z: val(r, z(r)) * w(r)),
                (show(rf"{good}\;r"), lambda r, t, z=z: val(r, z(r)) * r),
                (show(rf"{bad}\,{root}\;r"), lambda r, t, w=w, m=m: val(r, m * r * r) * w(r) * r),
                (show(rf"{good}\,(1+{4*m*m}r^2)\;r"), lambda r, t, w=w, z=z: val(r, z(r)) * w(r) ** 2 * r)]

        def check(opts=opts, m=m, R=R, c=c, kind=kind):
            f = lambda X, Y, Z: Z if kind == "z" else Z * Z if kind == "z^2" else (X * X + Y * Y) * Z
            # Direct surface integral with (height fraction, angle) as parameters.
            true = _surf(lambda s, t: (R * np.sin(s) * np.cos(t), R * np.sin(s) * np.sin(t), c * np.cos(s) ** 2), (0, np.pi / 2, 0, TAU), f)
            return [_close(_plain(g, (0, R, 0, TAU)), true) for _, g in opts]
        if check() == [True, False, False, False, False]:
            break
    zt = f"{c}-{'' if m == 1 else m}(x^2+y^2)"
    zt = zt if m > 1 else f"{c}-x^2-y^2"
    return Q(
        stem=rf"Let $S$ be the part of the paraboloid $z={zt}$ with $z\ge 0$. Which iterated integral equals $\iint_S {kind}\,dS$?",
        answer=opts[0][0],
        distractors=[(opts[1][0], "coordinates", "The factor r from the polar area element is missing."),
                     (opts[2][0], "formula", "The stretching factor is missing, so this integrates over the shadow only."),
                     (opts[3][0], "algebra", "The height was replaced by the wrong expression: the constant term and the minus sign were lost."),
                     (opts[4][0], "formula", "The stretching factor needs a square root.")],
        solution=[rf"The shadow is where $z\ge 0$, that is $x^2+y^2\le {R*R}$, so $0\le r\le {R}$.",
                  rf"$z_x=-{2*m}x$ and $z_y=-{2*m}y$, so $dS={root}\;r\,dr\,d\theta$.",
                  rf"On $S$, $z={c}-{mr}$. The integral is {opts[0][0]}."],
        idea="Three things change in the setup: z becomes a function of r, the stretching factor appears, and polar coordinates add their own factor r.",
        hints=["Rewrite the function on the surface using only r.", "Two separate factors multiply it: one from the slopes and one from polar coordinates."],
        check=check)


@family("surf_param.symmetry_zero", ["surface-scalar"], 3, "concept", 80, "Zero surface integrals by symmetry")
def symmetry_zero(rng):
    a = rng.randint(2, 5)
    st, r, box = rng.choice([
        (rf"the hemisphere $x^2+y^2+z^2={a*a}$, $z\ge 0$", _sphere_by_height(a), (0, a, 0, TAU)),
        (rf"the cone $z=\sqrt{{x^2+y^2}}$, $0\le z\le {a}$", lambda s, t: (s * np.cos(t), s * np.sin(t), s), (0, a, 0, TAU)),
        (rf"the paraboloid $z=x^2+y^2$, $0\le z\le {a*a}$", lambda s, t: (s * np.cos(t), s * np.sin(t), s * s), (0, a, 0, TAU)),
        (rf"the cylinder $x^2+y^2={a*a}$, $0\le z\le {a+1}$", lambda s, t: (a * np.cos(t), a * np.sin(t), s), (0, a + 1, 0, TAU))])
    zt, zf, odd = rng.choice([("xz", lambda x, y, z: x * z, "x"), ("yz", lambda x, y, z: y * z, "y"), ("xy", lambda x, y, z: x * y, "x"),
                              ("x^3", lambda x, y, z: x**3, "x"), ("yz^2", lambda x, y, z: y * z * z, "y"), ("xy^2", lambda x, y, z: x * y * y, "x")])
    pool = [("z", lambda x, y, z: z, "The height is never negative on this surface, so nothing cancels."),
            ("x^2", lambda x, y, z: x * x, "A square is never negative, so opposite points add instead of cancelling."),
            ("y^2z", lambda x, y, z: y * y * z, "Both factors are never negative on this surface, so nothing cancels."),
            ("x^2y^2", lambda x, y, z: x * x * y * y, "A product of squares is never negative, so nothing cancels."),
            ("(x+z)", lambda x, y, z: x + z, "The part with x cancels, but the part with z is positive."),
            ("(y+1)", lambda x, y, z: y + 1, "The part with y cancels, but the constant 1 gives the area of the surface.")]
    picks = rng.sample(pool, 4)
    funcs = [zf] + [p[1] for p in picks]

    def show(t):
        return rf"$\iint_S {t}\,dS$"
    return Q(
        stem=f"Let $S$ be {st}. Which of these surface integrals equals zero?",
        answer=show(zt), distractors=[(show(t), "concept", why) for t, _, why in picks],
        solution=[rf"The surface is unchanged when ${odd}$ is replaced by $-{odd}$.",
                  rf"The function ${zt}$ changes sign under this reflection, so matching pieces of equal area cancel.",
                  rf"{show(zt)} is zero. Each of the other integrals has a positive part that does not cancel."],
        idea="If a surface is symmetric under a reflection and the function changes sign under it, the surface integral is zero.",
        hints=["Which reflections leave the surface unchanged?", "Look for a function that changes sign under one of those reflections."],
        check=lambda: [abs(_surf(r, box, f)) < 1e-8 for f in funcs])


@family("surf_param.cap_centroid", ["surface-scalar", "surface-area", "mass-center"], 4, "multi-topic", 180, "Center of mass of a spherical cap")
def cap_centroid(rng):
    while True:
        a = rng.randint(2, 8)
        h = rng.randint(1, a - 1)
        vals = [sp.Rational(a + h, 2), sp.Rational(2 * (a**3 - h**3), 3 * (a * a - h * h)), sp.Rational(3 * (a + h) ** 2, 4 * (2 * a + h)),
                sp.Rational(a - h, 2), sp.Rational(a, 2)]
        if _distinct(vals):
            break
    r, box = _sphere_by_height(a), (h, a, 0, TAU)
    ratio = sp.Rational(h, a)
    return Q(
        stem=rf"A thin shell of constant density is the part of the sphere $x^2+y^2+z^2={a*a}$ with $z\ge {h}$, without the flat disk. Find the $z$-coordinate of its center of mass.",
        answer=vals[0],
        distractors=[(vals[1], "concept", "This averages the height over the flat shadow disk without the stretching factor."),
                     (vals[2], "region", "This is the center of mass of the solid cap, not of the thin shell."),
                     (vals[3], "coordinates", "This is the height above the edge of the cap, not above the xy-plane."),
                     (vals[4], "region", "This is the result for the whole upper hemisphere.")],
        solution=[rf"Use $dS={a*a}\sin\varphi\,d\varphi\,d\theta$ and $0\le\varphi\le\varphi_0$ with $\cos\varphi_0={tex(ratio)}$.",
                  rf"Area $=2\pi\cdot {a*a}\,(1-\cos\varphi_0)={tex(2*pi*a*(a-h))}$.",
                  rf"$\iint_S z\,dS=2\pi\cdot {a**3}\int_0^{{\varphi_0}}\cos\varphi\sin\varphi\,d\varphi=\pi\cdot {a**3}\,(1-\cos^2\varphi_0)={tex(pi*a*(a*a-h*h))}$.",
                  rf"$\bar z=\dfrac{{{tex(pi*a*(a*a-h*h))}}}{{{tex(2*pi*a*(a-h))}}}={tex(vals[0])}$."],
        idea="The center of mass of a uniform shell is the average of the coordinate over the surface. On a sphere, bands of equal height have equal area, so the answer is halfway up.",
        hints=["You need two surface integrals: the area, and the integral of z.", "The integral of z on the sphere is simple with the polar angle and a substitution."],
        check=_surf(r, box, lambda X, Y, Z: Z) / _surf(r, box))


@family("surf_param.sphere_quadratic", ["surface-scalar"], 5, "unfamiliar", 130, "Quadratic function on a sphere without angles")
def sphere_quadratic(rng):
    x, y, z = sp.symbols("x y z")
    while True:
        a = rng.randint(2, 4)
        A, B, C = (rng.randint(1, 6) for _ in range(3))
        D = nz(rng, -4, 4)
        s = A + B + C
        if len({A, B, C}) < 2 or s + D <= 0:
            continue
        unit = pi * sp.Rational(4 * a**4, 3)
        vals = [s * unit, 3 * s * unit, s * pi * sp.Rational(4 * a * a, 3), (s + D) * unit, s * pi * sp.Rational(4 * a**5, 15)]
        if _distinct(vals):
            break
    return Q(
        stem=rf"Let $S$ be the whole sphere $x^2+y^2+z^2={a*a}$. Evaluate $\iint_S \left({tex(A*x**2)}+{tex(B*y**2)}+{tex(C*z**2)}{'+' if D > 0 else ''}{tex(D*x*y)}\right)dS$.",
        answer=vals[0],
        distractors=[(vals[1], "concept", "Each square was replaced by the full radius squared, but only the sum of the three squares has that value."),
                     (vals[2], "formula", "The area of a sphere of radius 1 was used instead of the area of this sphere."),
                     (vals[3], "concept", "The mixed term was counted like a square, but it cancels by symmetry."),
                     (vals[4], "region", "This is the triple integral over the solid ball, not over its surface.")],
        solution=[r"By symmetry, $\iint_S x^2\,dS=\iint_S y^2\,dS=\iint_S z^2\,dS$.",
                  rf"Their sum is $\iint_S {a*a}\,dS={a*a}\cdot 4\pi\cdot {a*a}={tex(4*pi*a**4)}$, so each one is ${tex(unit)}$.",
                  r"The mixed term changes sign when $x$ is replaced by $-x$, so its integral is $0$.",
                  rf"The total is $({A}+{B}+{C})\cdot {tex(unit)}={tex(vals[0])}$."],
        idea="On a sphere the three squared coordinates have equal integrals, and their sum is constant. This replaces a long calculation with angles.",
        hints=["How do the integrals of the three squares compare with each other?", "What is the sum of the three squares at every point of the sphere?"],
        check=_surf(_sphere_by_height(a), (-a, a, 0, TAU), lambda X, Y, Z: A * X**2 + B * Y**2 + C * Z**2 + D * X * Y))
