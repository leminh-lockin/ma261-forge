"""Stokes' theorem and the choice of surface.

Solutions use Stokes' theorem. Checks integrate the other side numerically (line integral or flux through the
original surface), so a sign or orientation mistake in a solution cannot hide.
"""
import numpy as np
import sympy as sp
from scipy.optimize import minimize
from gen.core import Q, family, nz, tex, vec

x, y, z, t, s = sp.symbols("x y z t s", real=True)
pi = sp.pi
NODES, WEIGHTS = np.polynomial.legendre.leggauss(60)
CURL = r"\nabla\times\mathbf F"
CIRC = r"\oint_C\mathbf F\cdot d\mathbf r"
FLUX = r"\iint_S(\nabla\times\mathbf F)\cdot\mathbf n\,dS"


# ---------- helpers ----------
def curl(F):
    P, Q_, R = map(sp.sympify, F)
    return (sp.diff(R, y) - sp.diff(Q_, z), sp.diff(P, z) - sp.diff(R, x), sp.diff(Q_, x) - sp.diff(P, y))


def line_num(F, r, a, b):
    """Numeric line integral of F along r(t), a <= t <= b."""
    r = [sp.sympify(c) for c in r]
    sub = dict(zip((x, y, z), r))
    f = sum(sp.sympify(c).subs(sub, simultaneous=True) * sp.diff(p, t) for c, p in zip(F, r))
    a, b = float(a), float(b)
    pts = (b - a) / 2 * NODES + (a + b) / 2
    vals = np.broadcast_to(sp.lambdify(t, f, "numpy")(pts), pts.shape)
    return float((b - a) / 2 * np.dot(WEIGHTS, vals))


def polygon_num(F, pts):
    """Numeric line integral around the closed polygon with the given vertices, in order."""
    total = 0.0
    for p, q in zip(pts, [*pts[1:], pts[0]]):
        total += line_num(F, [u + t * (v - u) for u, v in zip(p, q)], 0, 1)
    return total


def flux_num(G, r, srange, trange):
    """Numeric flux of G through r(s, t) with the normal r_s x r_t."""
    r = sp.Matrix([sp.sympify(c) for c in r])
    n = r.diff(s).cross(r.diff(t))
    sub = dict(zip((x, y, z), r))
    f = sum(sp.sympify(c).subs(sub, simultaneous=True) * m for c, m in zip(G, n))
    (a, b), (c, d) = [tuple(map(float, q)) for q in (srange, trange)]
    S, T = np.meshgrid((b - a) / 2 * NODES + (a + b) / 2, (d - c) / 2 * NODES + (c + d) / 2, indexing="ij")
    vals = np.broadcast_to(sp.lambdify((s, t), f, "numpy")(S, T), S.shape)
    return float((b - a) * (d - c) / 4 * (WEIGHTS @ vals @ WEIGHTS))


def graph_flux(G, height, R):
    """Upward flux through z = height(s), where s is the distance from the z-axis, 0 <= s <= R."""
    return flux_num(G, (s * sp.cos(t), s * sp.sin(t), height), (0, R), (0, 2 * pi))


def sphere_flux(G, R, lo, hi):
    """Outward flux through the part lo <= phi <= hi of the sphere of radius R about the origin."""
    return flux_num(G, (R * sp.sin(s) * sp.cos(t), R * sp.sin(s) * sp.sin(t), R * sp.cos(s)), (lo, hi), (0, 2 * pi))


def box_faces(a, b, c):
    """Outward oriented faces: name -> four corners in positive order."""
    v = lambda i, j, k: (i * a, j * b, k * c)
    return {"bottom": [v(0, 0, 0), v(0, 1, 0), v(1, 1, 0), v(1, 0, 0)], "top": [v(0, 0, 1), v(1, 0, 1), v(1, 1, 1), v(0, 1, 1)],
            "front": [v(1, 0, 0), v(1, 1, 0), v(1, 1, 1), v(1, 0, 1)], "back": [v(0, 0, 0), v(0, 0, 1), v(0, 1, 1), v(0, 1, 0)],
            "right": [v(0, 1, 0), v(0, 1, 1), v(1, 1, 1), v(1, 1, 0)], "left": [v(0, 0, 0), v(1, 0, 0), v(1, 0, 1), v(0, 0, 1)]}


def face_flux(G, corners):
    p, q, _, w = [sp.Matrix(c) for c in corners]
    return flux_num(G, p + s * (q - p) + t * (w - p), (0, 1), (0, 1))


def distinct(vals):
    return len({round(float(v), 7) for v in vals}) == len(vals)


def par(e):
    """LaTeX of a number, in parentheses when it is negative."""
    return f"({tex(e)})" if sp.sympify(e).is_negative else tex(e)


def field(F, name="F"):
    return rf"$\mathbf {name}={vec(F)}$"


# ---------- computational: stokes ----------
@family("surf_stokes.flat_circle", ["stokes"], 1, "compute", 75, "Circulation around a horizontal circle")
def flat_circle(rng):
    while True:
        a, b, c, d = (nz(rng, -5, 5) for _ in range(4))
        R, h = rng.randint(2, 5), rng.randint(1, 4)
        k = b - d
        ans = k * pi * R**2
        wrong = [-ans, (b + d) * pi * R**2, 2 * pi * R * k, (c + a + k) * pi * R**2]
        if k and distinct([ans, *wrong]):
            break
    F = (a * z + d * y, b * x, c * y)
    return Q(
        stem=f"Let {field(F)}. The curve $C$ is the circle $x^2+y^2={R**2}$ in the plane $z={h}$, counterclockwise when seen from above. Find ${CIRC}$.",
        answer=ans,
        distractors=[(wrong[0], "orientation", "This uses the downward normal, but counterclockwise from above goes with the upward normal."),
                     (wrong[1], "sign", "The third component of the curl is a difference of partial derivatives, not a sum."),
                     (wrong[2], "formula", "This multiplies by the length of the circle instead of the area of the disk."),
                     (wrong[3], "concept", "This adds all components of the curl. Only the component along the normal counts.")],
        solution=[f"Take $S$ to be the flat disk inside $C$. Its normal is $\\mathbf n=\\mathbf k$, by the right-hand rule.",
                  f"${CURL}={vec(curl(F))}$, so $({CURL})\\cdot\\mathbf k={par(b)}-{par(d)}={k}$.",
                  f"${CIRC}={par(k)}\\cdot\\text{{area}}={par(k)}\\cdot{R**2}\\pi={tex(ans)}$."],
        idea="For a flat surface and a constant curl, the circulation is the normal component of the curl times the area.",
        hints=["Use the flat disk as the surface. What is its unit normal?", "You only need one component of the curl."],
        check=line_num(F, (R * sp.cos(t), R * sp.sin(t), h), 0, 2 * pi))


@family("surf_stokes.tilted_ellipse", ["stokes", "stokes-surface-choice"], 3, "compute", 150, "Circulation where a plane cuts a cylinder")
def tilted_ellipse(rng):
    while True:
        a, b, c = (nz(rng, -4, 4) for _ in range(3))
        m, n = nz(rng, -3, 3), nz(rng, -3, 3)
        R, k = rng.randint(1, 4), rng.randint(5, 9)
        D = -m * c - n * a + b
        A = pi * R**2
        ans = D * A
        wrong = [b * A, (m * c + n * a + b) * A, -ans, D * sp.sqrt(1 + m**2 + n**2) * A]
        if D and distinct([ans, *wrong]):
            break
    F = (a * z, b * x, c * y)
    plane = m * x + n * y + k
    return Q(
        stem=f"The curve $C$ is the intersection of the plane $z={tex(plane)}$ and the cylinder $x^2+y^2={R**2}$, counterclockwise when seen from above. For {field(F)}, find ${CIRC}$.",
        answer=ans,
        distractors=[(wrong[0], "concept", "This uses the normal of a horizontal disk and ignores the tilt of the plane."),
                     (wrong[1], "sign", "This uses the wrong signs for the slopes. For a graph the upward vector is $\\langle -z_x,-z_y,1\\rangle$."),
                     (wrong[2], "orientation", "This uses the downward normal, which does not match the direction of $C$."),
                     (wrong[3], "formula", "The length of the normal is counted twice. It is already inside $\\langle -z_x,-z_y,1\\rangle\\,dA$.")],
        solution=["Take $S$ to be the part of the plane inside the cylinder, with upward normal.",
                  f"${CURL}={vec(curl(F))}$ and $\\mathbf n\\,dS=\\langle -z_x,-z_y,1\\rangle\\,dA={vec((-m, -n, 1))}\\,dA$.",
                  f"The dot product is ${par(c)}\\cdot{par(-m)}+{par(a)}\\cdot{par(-n)}+{par(b)}\\cdot 1={D}$.",
                  f"The shadow of $S$ is a disk of area ${tex(A)}$, so ${CIRC}={tex(ans)}$."],
        idea="For a curve in a tilted plane, use the piece of the plane as the surface and integrate over its shadow in the $xy$-plane.",
        hints=["Which flat surface has $C$ as its boundary?", "The plane is a graph over the $xy$-plane. Use its upward normal vector.", "The integrand is constant, so you only need the area of the shadow."],
        check=line_num(F, (R * sp.cos(t), R * sp.sin(t), plane.subs({x: R * sp.cos(t), y: R * sp.sin(t)})), 0, 2 * pi))


@family("surf_stokes.triangle", ["stokes"], 3, "compute", 180, "Circulation around a triangle in space")
def triangle(rng):
    while True:
        a, b, c = (rng.randint(1, 4) for _ in range(3))
        p, q, r = (nz(rng, -3, 3) for _ in range(3))
        total = r * b**2 * c + p * c**2 * a + q * a**2 * b
        ans = sp.Rational(total, 3)
        wrong = [-ans, 2 * ans, sp.Rational(q * a**2 * b, 3), sp.Rational(a * b * (r * b + p * c + q * a), 3)]
        if total and total % 3 == 0 and distinct([ans, *wrong]):
            break
    F = (p * z**2, q * x**2, r * y**2)
    V = [(a, 0, 0), (0, b, 0), (0, 0, c)]
    N = (b * c, c * a, a * b)
    return Q(
        stem=f"The closed curve $C$ is the triangle that goes from $({a},0,0)$ to $(0,{b},0)$ to $(0,0,{c})$ and back to $({a},0,0)$ along straight segments. For {field(F)}, find ${CIRC}$.",
        answer=ans,
        distractors=[(wrong[0], "orientation", "This uses the normal that points toward the origin. The given vertex order needs the opposite one."),
                     (wrong[1], "formula", "This uses the full cross product, which is the parallelogram, not the triangle."),
                     (wrong[2], "concept", "This keeps only the $\\mathbf k$ component of the curl and ignores the tilt of the triangle."),
                     (wrong[3], "formula", "This uses the normal $\\langle 1,1,1\\rangle$ over the shadow, but the intercepts are not all equal.")],
        solution=[f"${CURL}={vec(curl(F))}$. Take $S$ to be the flat triangle.",
                  f"With $\\mathbf u=\\langle {-a},{b},0\\rangle$ and $\\mathbf v=\\langle {-a},0,{c}\\rangle$, $\\mathbf u\\times\\mathbf v={vec(N)}$. It agrees with the vertex order, and the vector area of $S$ is $\\tfrac12{vec(N)}$.",
                  f"The curl is linear, so its average on $S$ is its value at the centroid $\\left({tex(sp.Rational(a, 3))},{tex(sp.Rational(b, 3))},{tex(sp.Rational(c, 3))}\\right)$, which is ${vec([e.subs({x: sp.Rational(a, 3), y: sp.Rational(b, 3), z: sp.Rational(c, 3)}) for e in curl(F)])}$.",
                  f"The dot product of this average with the vector area is ${tex(ans)}$. So ${CIRC}={tex(ans)}$."],
        idea="One flux integral over a flat triangle replaces three line integrals. The order of the vertices fixes the normal.",
        hints=["Replace the three segments by the flat triangle they bound.", "Use the cross product of two edges, taken in the order of travel, to get the normal.", "The average of a linear function on a triangle is its value at the centroid."],
        check=polygon_num(F, V))


@family("surf_stokes.cylinder_two_rims", ["stokes"], 4, "compute", 180, "Curl flux through a surface with two boundary circles")
def cylinder_two_rims(rng):
    while True:
        R, h = rng.randint(1, 3), rng.randint(1, 3)
        c, e, power = nz(rng, -3, 3), nz(rng, -4, 4), rng.choice([1, 2])
        g = c * z**power + e
        g0, g1 = e, g.subs(z, h)
        A = 2 * pi * R**2
        ans = A * (g0 - g1)
        wrong = [-ans, A * (g0 + g1), A * g0, -A * g1]
        if distinct([ans, *wrong]) and g1:
            break
    extra = rng.choice([x * y, x**2 * z, y * z, x + z**2])
    F = (-y * g, x * g, extra)
    return Q(
        stem=f"Let $S$ be the side of the cylinder $x^2+y^2={R**2}$, $0\\le z\\le {h}$, without the top and bottom disks. The normal $\\mathbf n$ points away from the $z$-axis. For {field(F)}, find ${FLUX}$.",
        answer=ans,
        distractors=[(wrong[0], "orientation", "Both rims are traversed the wrong way for an outward normal."),
                     (wrong[1], "orientation", "This takes both rims counterclockwise from above. The two rims must have opposite directions."),
                     (wrong[2], "concept", "This uses the bottom rim only, but the top rim is also part of the boundary."),
                     (wrong[3], "concept", "This uses the top rim only, but the bottom rim is also part of the boundary.")],
        solution=["The boundary of $S$ has two circles. With the outward normal, the bottom circle is counterclockwise from above and the top circle is clockwise from above.",
                  f"On a circle at height $z$, counterclockwise, $dz=0$ and the first two components of $\\mathbf F$ give circulation $2\\pi\\cdot{R**2}\\,({tex(g)})$.",
                  f"At $z=0$ this is ${tex(A * g0)}$. At $z={h}$ it is ${tex(A * g1)}$.",
                  f"Flux $={tex(A * g0)}-{par(A * g1)}={tex(ans)}$."],
        idea="Stokes' theorem uses the whole boundary. A tube has two rims, and they run in opposite directions.",
        hints=["How many closed curves make up the edge of $S$?", "Walk along each rim with your head along $\\mathbf n$. The surface must be on your left."],
        check=flux_num(curl(F), (R * sp.cos(s), R * sp.sin(s), t), (0, 2 * pi), (0, h)))


@family("surf_stokes.find_parameter", ["stokes"], 4, "reverse", 150, "Make every circulation in a plane vanish")
def find_parameter(rng):
    while True:
        m, n, a, b = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -6, 6), nz(rng, -6, 6)
        if b % m or (a * n) % m:
            continue
        ans = -sp.Rational(b + a * n, m)
        wrong = [-ans, sp.Rational(a * n - b, m), -sp.Rational(b, m), -sp.Rational(a * n, m)]
        if ans and distinct([ans, *wrong]):
            break
    d = rng.randint(1, 9)
    k = sp.Symbol("k")
    F = (a * z, b * x, k * y)
    plane = m * x + n * y + z
    lift = lambda u, v: (u, v, d - m * u - n * v)
    loop = [lift(0, 0), lift(2, 0), lift(3, 1), lift(0, 2)]
    c0, c1 = (polygon_num([sp.sympify(e).subs(k, v) for e in F], loop) for v in (0, 1))
    return Q(
        stem=f"Let {field(F)}, where $k$ is a constant. For which $k$ is ${CIRC}=0$ for every piecewise smooth simple closed curve $C$ in the plane ${tex(plane)}={d}$?",
        answer=ans,
        distractors=[(wrong[0], "algebra", "The other terms were moved across the equation without changing their sign."),
                     (wrong[1], "sign", "The $\\mathbf j$ component of the curl has the wrong sign here."),
                     (wrong[2], "calculation", "The $\\mathbf j$ component of the curl was left out of the dot product."),
                     (wrong[3], "calculation", "The $\\mathbf k$ component of the curl was left out of the dot product.")],
        solution=[f"${CURL}={vec(curl(F))}$, which is constant.",
                  f"For a curve in the plane, use the flat region inside it. A normal vector of the plane is $\\mathbf N={vec((m, n, 1))}$.",
                  f"The circulation is zero for every such curve exactly when $({CURL})\\cdot\\mathbf N=0$, that is ${par(m)}k+{par(n)}\\cdot{par(a)}+{par(b)}=0$.",
                  f"So $k={tex(ans)}$."],
        idea="Circulation in a plane only feels the part of the curl along the normal of that plane. It vanishes when the curl is parallel to the plane.",
        hints=["Use the flat region inside $C$ as the surface.", "What must be true about the curl and the normal of the plane?"],
        check=-c0 / (c1 - c0))


@family("surf_stokes.largest_circulation", ["stokes"], 5, "unfamiliar", 150, "Turn a circle to get the largest circulation")
def largest_circulation(rng):
    while True:
        base, L = rng.choice([((1, 2, 2), 3), ((2, 3, 6), 7), ((1, 4, 8), 9), ((2, 4, 4), 6)])
        p, q, r = (v * rng.choice([-1, 1]) for v in rng.sample(base, 3))
        R = rng.choice([1, 3, 4, 5])
        A = pi * R**2
        ans = L * A
        wrong = [(abs(p) + abs(q) + abs(r)) * A, max(base) * A, L**2 * A, 2 * pi * R * L]
        if distinct([ans, *wrong]):
            break
    F = (q * z, r * x, p * y)

    def minus_circ(ang):
        th, ph = ang
        e1 = (np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), -np.sin(ph))
        e2 = (-np.sin(th), np.cos(th), 0.0)
        w = 2 * np.pi * np.arange(24) / 24  # exact for trigonometric polynomials of low degree
        X = [R * (np.cos(w) * u + np.sin(w) * v) for u, v in zip(e1, e2)]
        dX = [R * (-np.sin(w) * u + np.cos(w) * v) for u, v in zip(e1, e2)]
        val = np.array([q * X[2], r * X[0], p * X[1]])
        return -float(np.sum(val * np.array(dX)) * 2 * np.pi / 24)
    best = max(-minimize(minus_circ, g, tol=1e-12).fun for g in [(0.3, 0.8), (2.0, 0.8), (3.8, 0.8), (5.4, 0.8), (0.3, 2.2), (2.0, 2.2), (3.8, 2.2), (5.4, 2.2)])
    return Q(
        stem=f"Let {field(F)}. A circle $C$ of radius ${R}$ is centered at the origin. You may choose the plane through the origin that contains $C$, and the direction of travel. What is the largest possible value of ${CIRC}$?",
        answer=ans,
        distractors=[(wrong[0], "formula", "This adds the sizes of the components of the curl instead of taking its length."),
                     (wrong[1], "concept", "This only tries the three coordinate planes. A tilted plane does better."),
                     (wrong[2], "calculation", "The square root in the length of the curl was forgotten."),
                     (wrong[3], "formula", "This multiplies by the length of the circle instead of the area of the disk.")],
        solution=[f"${CURL}={vec((p, q, r))}$ is constant.",
                  f"For the flat disk with unit normal $\\mathbf n$, the circulation is $({CURL})\\cdot\\mathbf n$ times the area ${tex(A)}$.",
                  f"A dot product with a unit vector is largest when $\\mathbf n$ points along the curl. The value is $\\lVert{CURL}\\rVert=\\sqrt{{{p**2}+{q**2}+{r**2}}}={L}$.",
                  f"The largest circulation is ${L}\\cdot{tex(A)}={tex(ans)}$."],
        idea="The curl points along the axis that gives the most circulation, and its length is that largest circulation per unit area.",
        hints=["Write the circulation with the unit normal $\\mathbf n$ of the disk.", "For which unit vector is a dot product with a fixed vector the largest?"],
        check=float(best))


# ---------- computational: choice of surface ----------
@family("surf_stokes.dome_to_disk", ["stokes-surface-choice", "stokes"], 3, "compute", 150, "Replace a dome by a flat disk")
def dome_to_disk(rng):
    while True:
        a, b, R = nz(rng, -5, 5), nz(rng, -5, 5), rng.choice([1, 3, 4])
        k = b - a
        ans = k * pi * R**2
        wrong = [-ans, (a + b) * pi * R**2, 2 * pi * R * k, sp.Integer(0)]
        if distinct([ans, *wrong]):
            break
    name, height = rng.choice([(f"the hemisphere $x^2+y^2+z^2={R**2}$, $z\\ge 0$", None),
                               (f"the part of the paraboloid $z={R**2}-x^2-y^2$ with $z\\ge 0$", R**2 - s**2),
                               (f"the part of the cone $z={R}-\\sqrt{{x^2+y^2}}$ with $z\\ge 0$", R - s)])
    F = (a * y + rng.choice([z * sp.exp(x), z**2 * sp.cos(y), x * z**3]), b * x + rng.choice([z * sp.sin(y), z**2 * sp.exp(x), y * z]),
         rng.choice([x * y * z, sp.sin(x) + y**2, x**2 * y**2]))
    G = curl(F)
    flux = sphere_flux(G, R, 0, pi / 2) if height is None else graph_flux(G, height, R)
    return Q(
        stem=f"Let $S$ be {name}, with normal pointing upward. For {field(F)}, find ${FLUX}$.",
        answer=ans,
        distractors=[(wrong[0], "orientation", "This uses the disk with a downward normal. The disk must keep the same boundary direction as $S$."),
                     (wrong[1], "sign", "For $\\mathbf F=\\langle f,g,h\\rangle$ the third component of the curl is $g_x-f_y$, not $g_x+f_y$."),
                     (wrong[2], "formula", "This multiplies by the length of the boundary circle instead of the area of the disk."),
                     (wrong[3], "concept", "The flux of a curl is always zero for a closed surface, but $S$ is open at the bottom.")],
        solution=[f"The boundary of $S$ is the circle $x^2+y^2={R**2}$, $z=0$, counterclockwise from above.",
                  *(["For the cone, remove a small neighborhood of the tip and apply Stokes' theorem to the smooth remainder. The extra rim's circulation tends to zero as it shrinks because the field is smooth near the tip."] if height == R - s else []),
                  "The flat disk $D$ in the plane $z=0$ with $\\mathbf n=\\mathbf k$ has the same oriented boundary, so it gives the same flux of the curl.",
                  f"Write $\\mathbf F=\\langle f,g,h\\rangle$. On $D$ we have $z=0$, and $({CURL})\\cdot\\mathbf k=g_x-f_y={par(b)}-{par(a)}={k}$.",
                  f"Flux $={par(k)}\\cdot{tex(pi * R**2)}={tex(ans)}$."],
        idea="The flux of a curl depends only on the oriented boundary. Swap a curved surface for a flat one with the same rim.",
        hints=["What is the boundary curve of $S$?", "Find a flat surface with that boundary.", "Put $z=0$ in the one component of the curl that you need."],
        check=flux)


@family("surf_stokes.bowl_outward", ["stokes-surface-choice", "stokes"], 4, "sign-orientation", 180, "A bowl with a downward normal")
def bowl_outward(rng):
    k, R = nz(rng, -4, 4), rng.randint(1, 3)
    mag = k * pi * R**4
    ans = -sp.Rational(3, 2) * mag
    wrong = [-ans, -2 * pi * k * R**3, -3 * mag, -mag / 2]
    sphere = rng.random() < 0.5
    name = (f"the lower hemisphere $x^2+y^2+z^2={R**2}$, $z\\le 0$, with normal pointing away from the origin" if sphere
            else f"the part of the paraboloid $z=x^2+y^2-{R**2}$ with $z\\le 0$, with normal pointing downward")
    F = (-k * y**3 + rng.choice([x * z, z**2]), k * x**3 + rng.choice([y * z, z * sp.exp(y)]), rng.choice([x * y, x * z**2, sp.cos(x)]))
    G = curl(F)
    flux = sphere_flux(G, R, pi / 2, pi) if sphere else -graph_flux(G, s**2 - R**2, R)
    return Q(
        stem=f"Let $S$ be {name}. For {field(F)}, find ${FLUX}$.",
        answer=ans,
        distractors=[(wrong[0], "orientation", "This uses the disk with an upward normal, but the normal of $S$ goes with a downward one."),
                     (wrong[1], "coordinates", "The factor $r$ in $dA=r\\,dr\\,d\\theta$ was forgotten."),
                     (wrong[2], "region", "This replaces $x^2+y^2$ by its value on the rim. Inside the disk it is smaller."),
                     (wrong[3], "calculation", "The factor $3$ from differentiating the cubes was lost.")],
        solution=[f"The boundary of $S$ is the circle $x^2+y^2={R**2}$, $z=0$. The given normal makes it clockwise from above.",
                  "Replace $S$ by the flat disk $D$ in $z=0$ with $\\mathbf n=-\\mathbf k$, which has the same oriented boundary.",
                  f"On $D$, $({CURL})\\cdot\\mathbf k={tex(3 * k)}(x^2+y^2)$.",
                  f"Flux $=-\\int_0^{{2\\pi}}\\int_0^{{{R}}}{par(3 * k)}r^2\\,r\\,dr\\,d\\theta={tex(ans)}$."],
        idea="When you swap surfaces, the normal of the new surface must give the same direction on the boundary. A bowl with downward normal becomes a disk with downward normal.",
        hints=["Find the boundary of $S$ and its direction.", "Which normal must the flat disk have?", "Use polar coordinates on the disk."],
        check=flux)


@family("surf_stokes.open_box", ["stokes-surface-choice", "stokes"], 4, "multi-topic", 200, "Curl flux through a box without its top")
def open_box(rng):
    while True:
        a, b, c = (rng.randint(1, 4) for _ in range(3))
        al, be, ga = (nz(rng, -3, 3) for _ in range(3))
        u, v = be * a**2 * b, al * a * b * c
        T = sp.Integer(u - v)
        ans = -T
        wrong = [T, sp.Integer(0), sp.Integer(-u), sp.Integer(-u - v)]
        if distinct([ans, *wrong]):
            break
    F = (al * y * z, be * x**2, ga * x * y)
    G = curl(F)
    flux = sum(face_flux(G, f) for nm, f in box_faces(a, b, c).items() if nm != "top")
    return Q(
        stem=f"A box has $0\\le x\\le {a}$, $0\\le y\\le {b}$, $0\\le z\\le {c}$. Let $S$ be its four sides and its bottom, without the top face. The normal $\\mathbf n$ points out of the box. For {field(F)}, find ${FLUX}$.",
        answer=ans,
        distractors=[(wrong[0], "orientation", "This is the upward flux through the missing top. The five faces give the opposite value."),
                     (wrong[1], "concept", "Zero is the total for the closed box, but the top face is missing."),
                     (wrong[2], "region", f"This puts $z=0$ in the curl, but the opening is at $z={c}$."),
                     (wrong[3], "sign", "For $\\mathbf F=\\langle f,g,h\\rangle$ the term $f_y$ was added instead of subtracted in the curl.")],
        solution=["The flux of a curl through the whole closed box is $0$. So the flux through $S$ is minus the outward flux through the top face.",
                  f"Write $\\mathbf F=\\langle f,g,h\\rangle$. On the top face $\\mathbf n=\\mathbf k$ and $z={c}$, so $({CURL})\\cdot\\mathbf k=g_x-f_y={tex(G[2].subs(z, c))}$.",
                  f"The flux through the top is $\\int_0^{{{b}}}\\int_0^{{{a}}}({tex(G[2].subs(z, c))})\\,dx\\,dy={tex(T)}$.",
                  f"Therefore ${FLUX}={tex(ans)}$."],
        idea="Instead of five faces, use the single missing face. Together they form a closed surface, and a curl has zero flux through it.",
        hints=["Is there one flat surface with the same boundary as these five faces?", "What is the total flux of a curl through the closed box?", "Compare the outward normal of the missing face with the direction you need."],
        check=flux)


@family("surf_stokes.sphere_pieces", ["stokes-surface-choice"], 3, "equivalent", 100, "One known flux gives three others")
def sphere_pieces(rng):
    K, R = 2 * nz(rng, -7, 7), rng.randint(2, 6)
    T = lambda *v: sp.Tuple(*map(sp.Integer, v))
    F = (-K * y / (2 * pi * R**2) + z**2, K * x / (2 * pi * R**2) + y * z, x * z)
    G = curl(F)
    disk, low, full = graph_flux(G, sp.Integer(0), R), sphere_flux(G, R, pi / 2, pi), sphere_flux(G, R, 0, pi)
    return Q(
        stem=f"$\\mathbf F$ has continuous partial derivatives on all of space. Through the upper hemisphere $x^2+y^2+z^2={R**2}$, $z\\ge 0$, with upward normal, the flux of ${CURL}$ is ${K}$. "
             f"Let $A$ be the flux of ${CURL}$ through the disk $x^2+y^2\\le {R**2}$, $z=0$, with normal $\\mathbf k$. Let $B$ be its flux through the lower hemisphere with normal pointing away from the origin. "
             "Let $E$ be its flux through the whole sphere with outward normal. Find $(A,B,E)$.",
        answer=T(K, -K, 0),
        distractors=[(T(K, K, 2 * K), "orientation", "The outward normal of the lower hemisphere points down, so it reverses the direction of the shared circle."),
                     (T(K // 2, -K, 0), "concept", "The flux of a curl does not scale with the area of the surface. Only the boundary matters."),
                     (T(-K, K, 0), "sign", "Both signs are reversed. The disk with normal $\\mathbf k$ agrees with the upper hemisphere."),
                     (T(0, -K, 0), "concept", "A flat disk can have flux. It has the same oriented boundary as the upper hemisphere.")],
        solution=["All of these pieces share the circle in the plane $z=0$.",
                  f"The disk with normal $\\mathbf k$ and the upper hemisphere give the same direction on the circle, so $A={K}$.",
                  f"The lower hemisphere with outward normal gives the opposite direction, so $B={-K}$.",
                  f"The whole sphere is both hemispheres together, so $E={K}+{par(-K)}=0$. The answer is $({K},{-K},0)$."],
        idea="Same oriented boundary, same flux of the curl. Opposite direction, opposite sign. No boundary, zero.",
        hints=["Which curve do the disk and the two hemispheres share?", "For each normal, find the direction on that curve with the right-hand rule."],
        check=(disk, low, full))


# ---------- conceptual ----------
@family("surf_stokes.boundary_direction", ["stokes"], 2, "sign-orientation", 90, "Parametrize the boundary to match the normal")
def boundary_direction(rng):
    R = rng.randint(2, 4)
    text, f = rng.choice([(f"$z=x^2+y^2$ with $z\\le {R**2}$", s**2), (f"$z={R**2}-x^2-y^2$ with $z\\ge 0$", R**2 - s**2),
                          (f"$z=\\sqrt{{x^2+y^2}}$ with $z\\le {R}$", s), (f"$z={R}-\\sqrt{{x^2+y^2}}$ with $z\\ge 0$", R - s)])
    up = rng.random() < 0.5
    h, apex = int(f.subs(s, R)), int(f.subs(s, 0))
    ccw = [("cos", 1, "sin", 1), ("sin", 1, "cos", -1), ("cos", -1, "sin", -1)]
    cw = [("cos", 1, "sin", -1), ("sin", 1, "cos", 1), ("cos", -1, "sin", 1)]
    good, bad = (ccw, cw) if up else (cw, ccw)
    g, b = rng.sample(good, 3), rng.sample(bad, 2)
    curves = [(g[0], R, h), (b[0], R, h), (b[1], R, h), (g[1], R, apex), (g[2], 2 * R, h)]

    def show(c):
        (f1, s1, f2, s2), rad, ht = c
        part = lambda fn, sg: f"{'-' if sg < 0 else ''}{rad}\\{fn} t"
        return f"$\\mathbf r(t)=\\langle {part(f1, s1)},\\ {part(f2, s2)},\\ {ht}\\rangle$"

    def check():
        out = []
        for (f1, s1, f2, s2), rad, ht in curves:
            r = sp.Matrix([s1 * rad * getattr(sp, f1)(t), s2 * rad * getattr(sp, f2)(t), ht])
            ok = True
            for t0 in (0.4, 1.9, 4.4):
                X, V = (np.array([float(c) for c in m.subs(t, t0)]) for m in (r, r.diff(t)))
                rho = np.hypot(X[0], X[1])
                on_rim = abs(rho - R) < 1e-9 and abs(X[2] - float(f.subs(s, rho))) < 1e-9
                slope = float(sp.diff(f, s).subs(s, R))
                e = np.array([X[0], X[1], 0]) / rho
                normal = (np.array([0, 0, 1.0]) - slope * e) * (1 if up else -1)
                inward = -e - np.array([0, 0, slope])  # tangent to the surface, pointing away from the rim into S
                ok = ok and on_rim and np.dot(np.cross(normal, V), inward) > 0
            out.append(bool(ok))
        return out
    way = "counterclockwise" if up else "clockwise"
    other = "clockwise" if up else "counterclockwise"
    return Q(
        stem=f"Let $S$ be the surface {text}, with normal $\\mathbf n$ pointing {'upward' if up else 'downward'}. Which parametrization, for $0\\le t\\le 2\\pi$, gives the boundary of $S$ in the direction required by Stokes' theorem?",
        answer=show(curves[0]),
        distractors=[(show(curves[1]), "orientation", f"This is the correct circle, but it runs {other} seen from above."),
                     (show(curves[2]), "orientation", f"This traces the correct circle, but testing $t=0$ and $t=\\pi/2$ shows it runs {other} seen from above."),
                     (show(curves[3]), "region", f"The rim of $S$ is at height $z={h}$, not at the height of the tip of the surface."),
                     (show(curves[4]), "region", f"The rim of $S$ has radius ${R}$. This circle is not on $S$.")],
        solution=[f"The rim of $S$ is the circle of radius ${R}$ at height $z={h}$.",
                  f"By the right-hand rule, {'an upward' if up else 'a downward'} normal goes with the {way} direction seen from above.",
                  f"Compare the position at $t=0$ and just after it. The curve on this circle that runs {way} is {show(curves[0])}."],
        idea="Point your right thumb along the normal. Your fingers curl in the direction of the boundary.",
        hints=["First find the radius and the height of the rim.", "Point your right thumb along $\\mathbf n$. Which way do your fingers turn?", "Test each curve at $t=0$ and $t=\\pi/2$."],
        check=check)


@family("surf_stokes.closed_box_reason", ["stokes"], 2, "concept", 75, "Why a curl has no flux through a closed surface")
def closed_box_reason(rng):
    while True:
        a, b, c = (rng.randint(1, 4) for _ in range(3))
        al, be, ga = (nz(rng, -3, 3) for _ in range(3))
        T = be * a**2 * b - al * a * b * c
        if T and T != a * b * c:
            break
    F = (al * y * z, be * x**2, ga * x * y)
    G = curl(F)
    vol = a * b * c
    options = ["$0$, because $S$ is closed and has no boundary curve.", f"$0$, because ${CURL}=\\mathbf 0$ at every point.",
               f"$0$, because $({CURL})\\cdot\\mathbf n=0$ at every point of $S$.", f"${T}$, because only the top face has nonzero flux.",
               f"${vol}$, because the flux of a curl equals the enclosed volume."]

    def check():
        faces = box_faces(a, b, c)
        fl = {k: face_flux(G, f) for k, f in faces.items()}
        total = sum(fl.values())
        is_val = lambda v: abs(total - v) < 1e-8
        edges = [(p, q) for f in faces.values() for p, q in zip(f, f[1:] + f[:1])]
        no_boundary = all((q, p) in edges for p, q in edges)
        mid = {x: sp.Rational(a, 3), y: sp.Rational(b, 3), z: sp.Rational(c, 5)}
        zero_curl = all(sp.simplify(g) == 0 for g in G)
        tangent = all(sp.simplify(e) == 0 for e in (G[0].subs(x, a), G[0].subs(x, 0), G[1].subs(y, b), G[1].subs(y, 0), G[2].subs(z, c), G[2].subs(z, 0)))
        only_top = all(abs(v) < 1e-8 for k, v in fl.items() if k != "top")
        return [is_val(0) and no_boundary, is_val(0) and zero_curl and all(g.subs(mid) == 0 for g in G), is_val(0) and tangent,
                is_val(T) and only_top, is_val(vol)]
    return Q(
        stem=f"Let $S$ be the complete surface of the box $0\\le x\\le {a}$, $0\\le y\\le {b}$, $0\\le z\\le {c}$ (all six faces), with outward normal. For {field(F)}, what is ${FLUX}$, and why?",
        answer=options[0],
        distractors=[(options[1], "calculation", f"The value is right but the reason is false. Here ${CURL}={vec(G)}$."),
                     (options[2], "concept", "The value is right but the reason is false. Single faces have nonzero flux, and the total cancels."),
                     (options[3], "concept", "The other faces also contribute, and they cancel the top face."),
                     (options[4], "theorem", "No theorem says this. The volume appears for a field with divergence $1$, and a curl has divergence $0$.")],
        solution=["Cut $S$ into the top face and the other five faces. Both pieces have the same boundary rectangle, in opposite directions.",
                  "By Stokes' theorem their fluxes are opposite numbers, so the total is $0$.",
                  f"The curl itself is not zero: ${CURL}={vec(G)}$. The correct choice is: {options[0]}"],
        idea="The flux of a curl through any closed surface is zero, even when the curl is not zero.",
        hints=["What is the boundary curve of a complete box surface?", "Compute the curl before you accept a reason that says something about it."],
        check=check)


@family("surf_stokes.zero_circulation_counterexample", ["stokes"], 3, "counterexample", 110, "Zero circulation does not mean zero curl")
def zero_circulation_counterexample(rng):
    R = rng.randint(1, 6)
    k, m, n = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -4, 4)
    good = rng.choice([(0, k * x**2, 0), (k * y**2, 0, 0), (0, 0, k * x * y), (k * z, 0, 0)])
    grads = rng.sample([(k * x, m * y, n * z), (k * y * z, k * x * z, k * x * y), (2 * m * x * y, m * x**2, 0), (n * z, 0, n * x)], 2)
    j = abs(m)
    spins = rng.sample([(-j * y, abs(n) * x, 0), (0, k * x, 0), (m * y, 0, 0), (-j * y**3, j * x**3, 0)], 2)
    fields = [good, *grads, *spins]
    options = [field(F) for F in fields]

    def check():
        circle = (R * sp.cos(t), R * sp.sin(t), 0)
        return [abs(line_num(F, circle, 0, 2 * pi)) < 1e-8 and any(sp.expand(c) != 0 for c in curl(F)) for F in fields]
    why_g = "This field has zero curl everywhere, so it agrees with the claim and does not disprove it."
    why_s = lambda F: f"Its circulation around $C$ is ${tex(sp.integrate(sp.integrate(sp.expand(curl(F)[2].subs({x: s * sp.cos(t), y: s * sp.sin(t)}) * s), (t, 0, 2 * pi)), (s, 0, R)))}$, not $0$, so the claim says nothing about it."
    g3 = curl(good)[2]
    last = (f"On the disk inside $C$, the normal component of the curl is ${tex(g3)}$. " + ("It is odd, so its integral over the disk is $0$." if g3 != 0 else "So the circulation is $0$."))
    return Q(
        stem=f"Let $C$ be the circle $x^2+y^2={R**2}$ in the plane $z=0$, counterclockwise when seen from above. A student claims: \"If ${CIRC}=0$ for this one curve $C$, then ${CURL}=\\mathbf 0$ everywhere.\" Which field shows that the claim is false?",
        answer=options[0],
        distractors=[(options[1], "concept", why_g), (options[2], "concept", "This is a gradient field. " + why_g),
                     (options[3], "misread", why_s(spins[0])), (options[4], "misread", why_s(spins[1]))],
        solution=["A counterexample needs zero circulation around $C$ and a curl that is not zero everywhere.",
                  f"For {options[0]}, ${CURL}={vec(curl(good))}$, which is not the zero field.",
                  last, f"So the counterexample is {options[0]}."],
        idea="Zero circulation around one curve only says that the total flux of the curl is zero. The curl can still be nonzero.",
        hints=["A counterexample must satisfy the \"if\" part and break the \"then\" part.", "Compute the curl of each field first. Then look at its flux through the flat disk."],
        check=check)


@family("surf_stokes.enough_information", ["stokes"], 3, "missing-info", 100, "What decides the circulation in a plane")
def enough_information(rng):
    while True:
        a, b, c, m, n = (nz(rng, -4, 4) for _ in range(5))
        D = m * c + n * a + b
        if D:
            break
    F = (a * z, b * x, c * y)
    plane = m * x + n * y + z
    options = ["The area of the region enclosed by $C$", "The length of $C$", "The centroid of the region enclosed by $C$",
               "The largest distance between two points of $C$", "The value of $d$"]

    def check():
        N = np.array([m, n, 1.0])
        e1 = np.cross(N, [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(N, e1); e2 /= np.linalg.norm(e2)
        vec_f = lambda X: np.array([a * X[2], b * X[0], c * X[1]])
        rows = []
        for p, q in [(1, 8), (2, 4), (3, 6), (4, 5), (4, 7)]:       # rectangles with sides p and q
            for d in (1.0, 4.0):
                for shift in (0.0, 2.5):
                    mid = N * d / N.dot(N) + shift * e1
                    P = [mid + i * p / 2 * e1 + j * q / 2 * e2 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                    # the field is linear, so the midpoint rule is exact on each side
                    circ = abs(sum(vec_f((A + B) / 2).dot(B - A) for A, B in zip(P, P[1:] + P[:1])))
                    rows.append(((p * q,), (2 * (p + q),), tuple(np.round(mid, 6)), (p * p + q * q,), (d,), circ))
        return [all(abs(r[-1] - w[-1]) < 1e-8 for r in rows for w in rows if r[i] == w[i]) for i in range(5)]
    return Q(
        stem=f"Let {field(F)}. A piecewise smooth simple closed curve $C$ lies in the plane ${tex(plane)}=d$, where $d$ is an unknown constant. Which single extra fact is enough to find $\\left|{CIRC}\\right|$?",
        answer=options[0],
        distractors=[(options[1], "concept", "Curves of the same length can enclose different areas, and then the circulations differ."),
                     (options[2], "concept", "The curl is constant, so the position of the region does not matter. Its size does."),
                     (options[3], "concept", "A thin region and a wide region can have the same largest distance but different areas."),
                     (options[4], "concept", "Parallel planes have the same normal, so $d$ does not change the circulation.")],
        solution=[f"${CURL}={vec((c, a, b))}$ is constant, and $\\mathbf n=\\dfrac{{{vec((m, n, 1))}}}{{{tex(sp.sqrt(m * m + n * n + 1))}}}$ up to sign is constant too.",
                  f"So $({CURL})\\cdot\\mathbf n$ is a known constant. Its size is $\\dfrac{{{abs(D)}}}{{{tex(sp.sqrt(m * m + n * n + 1))}}}$, which is not zero.",
                  "By Stokes' theorem the size of the circulation is this constant times the area enclosed by $C$. The area is the only missing fact."],
        idea="With a constant curl and a flat region, the circulation is the normal component of the curl times the area. Shape and position do not matter.",
        hints=["Compute the curl. Does it depend on the point?", "Write the flux of the curl through the flat region inside $C$."],
        check=check)


@family("surf_stokes.first_error", ["stokes", "stokes-surface-choice"], 3, "find-error", 150, "Find the first wrong step")
def first_error(rng):
    while True:
        a, b, c = (nz(rng, -4, 4) for _ in range(3))
        m, n = nz(rng, -3, 3), nz(rng, -3, 3)
        R, k0 = rng.choice([1, 3, 4, 5]), rng.randint(5, 9)
        if -m * c - n * a + b and -m * c + n * a + b and m * c + n * a + b:
            break
    err = rng.randint(1, 5)  # 5 means that every step is right
    F = (a * z, b * x, c * y)
    plane = m * x + n * y + k0
    cu = (c, -a if err == 1 else a, b)
    N = (m, n, 1) if err == 2 else (-m, -n, 1)
    D = sum(p * q for p, q in zip(cu, N))
    if err == 3:
        D -= 2 * cu[1] * N[1]
    if D == 0:  # only possible through a combination of slips; keep the work nontrivial
        return first_error(rng)
    size = 2 * pi * R if err == 4 else pi * R**2
    steps = [f"${CURL}={vec(cu)}$.", f"For the part of the plane inside the cylinder, $\\mathbf n\\,dS=\\mathbf N\\,dA$ with $\\mathbf N={vec(N)}$.",
             f"$({CURL})\\cdot\\mathbf N={D}$.", f"The shadow in the $xy$-plane has area ${tex(size)}$, so ${CIRC}={par(D)}\\cdot{tex(size)}={tex(D * size)}$."]
    labels = [f"The first wrong step is step {i}." for i in range(1, 5)] + ["All four steps are correct."]
    order = [err - 1] + [i for i in range(5) if i != err - 1]

    def check():
        u, v = sp.Matrix([1, 0, sp.diff(plane, x)]), sp.Matrix([0, 1, sp.diff(plane, y)])
        shadow = flux_num((0, 0, 1), (s * sp.cos(t), s * sp.sin(t), 0), (0, R), (0, 2 * pi))
        valid = [all(sp.expand(p - q) == 0 for p, q in zip(cu, curl(F))), list(u.cross(v)) == list(N),
                 sp.Matrix(cu).dot(sp.Matrix(N)) == D, abs(float(size) - shadow) < 1e-8]
        first = valid.index(False) if False in valid else 4
        return [i == first for i in order]
    facts = [f"The curl is ${vec((c, a, b))}$.", f"For a graph the upward vector is $\\langle -z_x,-z_y,1\\rangle={vec((-m, -n, 1))}$.",
             "The dot product adds the products of matching components.", f"The shadow is a disk of radius ${R}$ with area ${tex(pi * R**2)}$."]
    fix = [f"Step 1 has the wrong sign in the $\\mathbf j$ component. For $\\mathbf F=\\langle f,g,h\\rangle$ it should be $f_z-h_x={a}$.",
           f"Step 2 has the wrong signs. The vector should be ${vec((-m, -n, 1))}$.",
           f"Step 3 has a sign mistake in the second product. The correct value is ${sum(p * q for p, q in zip(cu, N))}$.",
           "Step 4 uses the length of the circle instead of the area of the disk.", "Every step agrees with these facts."]
    kinds = ["sign", "orientation", "calculation", "formula", "misread"]

    def why(i):
        if i == 4:
            return "One of the steps does contain a mistake. Check each line on its own."
        if i < err - 1:
            return "This step is correct. " + facts[i]
        return "This step is done correctly. Any wrong number in it comes from an earlier step."
    true_D = -m * c - n * a + b
    return Q(
        stem=f"The curve $C$ is the intersection of the plane $z={tex(plane)}$ and the cylinder $x^2+y^2={R**2}$, counterclockwise from above. For {field(F)}, a student finds ${CIRC}$ with Stokes' theorem:\n\n"
             + "\n\n".join(f"Step {i}: {st}" for i, st in enumerate(steps, 1)) + "\n\nWhich statement about this work is true?",
        answer=labels[err - 1],
        distractors=[(labels[i], kinds[i], why(i)) for i in order[1:]],
        solution=["Check the steps in order. " + " ".join(facts[:2]), " ".join(facts[2:]), fix[err - 1],
                  f"The correct circulation is ${par(true_D)}\\cdot{tex(pi * R**2)}={tex(true_D * pi * R**2)}$. {labels[err - 1]}"],
        idea="Check the curl, the normal, the dot product and the area one at a time. A later step can be fine even if its input is wrong.",
        hints=["Recompute the curl yourself before you read further.", "For a graph, which signs do the slopes have in the upward normal vector?", "Is the last factor an area or a length?"],
        check=check)


@family("surf_stokes.surface_with_rim", ["stokes-surface-choice"], 2, "theorem-choice", 90, "Which surface has this circle as its boundary")
def surface_with_rim(rng):
    while True:
        R, h = rng.randint(1, 4), rng.randint(1, 6)
        if h != R**2:
            break
    cst = h - R**2
    # Each surface is a surface of revolution. Its profile (distance from axis, height) is given for 0 <= w <= 1.
    good = rng.choice([
        (f"The paraboloid piece $z=x^2+y^2{cst:+d}$, $z\\le {h}$", lambda w: (R * w, (R * w)**2 + cst)),
        (f"The cone piece $z={h + R}-\\sqrt{{x^2+y^2}}$, $z\\ge {h}$", lambda w: (R * w, h + R - R * w)),
        (f"The hemisphere $x^2+y^2+(z-{h})^2={R**2}$, $z\\ge {h}$", lambda w: (R * np.sin(np.pi / 2 * w), h + R * np.cos(np.pi / 2 * w)))])
    rho = np.sqrt(R**2 + h**2)
    root = tex(sp.sqrt(h))
    items = [good,
             (f"The cylinder side $x^2+y^2={R**2}$, $0\\le z\\le {h}$", lambda w: (R, h * w)),
             (f"The whole sphere $x^2+y^2+z^2={R**2 + h**2}$", lambda w: (rho * np.sin(np.pi * w), rho * np.cos(np.pi * w))),
             (f"The flat disk $x^2+y^2\\le {R**2}$, $z=0$", lambda w: (R * w, 0)),
             (f"The paraboloid piece $z=x^2+y^2$, $z\\le {h}$", lambda w: (np.sqrt(h) * w, h * w**2))]

    def check():
        out = []
        for _, prof in items:
            rims = [prof(w) for w in (0.0, 1.0)]
            rims = [p for p in rims if p[0] > 1e-9]  # an end on the axis is a point, not a boundary circle
            out.append(len(rims) == 1 and abs(rims[0][0] - R) < 1e-9 and abs(rims[0][1] - h) < 1e-9)
        return out
    return Q(
        stem=f"Let $C$ be the circle $x^2+y^2={R**2}$ in the plane $z={h}$, and let $\\mathbf F$ have continuous partial derivatives on all of space. You want to write ${CIRC}$ as the flux of ${CURL}$ through one surface $S$, with a suitable normal. Which $S$ is a correct choice?",
        answer=good[0],
        distractors=[(items[1][0], "region", "This surface has a second boundary circle at $z=0$, so its flux involves two circulations."),
                     (items[2][0], "theorem", "The sphere contains $C$, but a closed surface has no boundary curve."),
                     (items[3][0], "region", "This disk has the right radius, but its boundary is at $z=0$, not on $C$."),
                     (items[4][0], "region", f"At $z={h}$ this surface has radius ${root}$, not ${R}$, so its rim is a different circle.")],
        solution=["Stokes' theorem needs a surface whose complete boundary is $C$. It is not enough that $C$ lies on the surface.",
                  "The cylinder has two rims, the sphere has none, and the disk and the paraboloid $z=x^2+y^2$ have the wrong rim.",
                  *(["The cone is smooth away from its tip. Apply Stokes' theorem with a small neighborhood of the tip removed, then let it shrink; the extra rim's circulation tends to zero because the field is smooth near the tip."] if good[0].startswith("The cone") else []),
                  f"The remaining surface has a single rim, with radius ${R}$ at height ${h}$. {good[0]} is correct."],
        idea="For a field with continuous partial derivatives on all of space, choose an orientable spanning surface whose whole boundary is the given curve, with matching orientation. Always check the rim and the surface regularity required by Stokes' theorem.",
        hints=["For each surface, find where its edge is.", "Count the boundary curves. Some surfaces have none, one or two."],
        check=check)


@family("surf_stokes.valid_swap", ["stokes-surface-choice", "stokes", "divergence-theorem"], 4, "invalid-use", 130, "When a surface may be swapped")
def valid_swap(rng):
    while True:
        a, b, c = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -4, 4)
        if a + b and (a + b) % 2 == 0:
            break
    R = rng.randint(1, 5)
    e, half = a + b, (a + b) // 2
    good = rng.choice([(a * x, b * y, -e * z), (a * y, b * z, c * x), (a * x * z, b * y * z, -half * z**2)])
    fields = [good, (a * x, b * y, e * z), (a * x, b * y, 0), (a * y, b * z, c * z), (a * x * z, b * y * z, half * z**2)]
    div = lambda G: sp.expand(sum(sp.diff(g, v) for g, v in zip(G, (x, y, z))))
    options = [field(G, "G") for G in fields]
    text, height = rng.choice([(f"the hemisphere $x^2+y^2+z^2={R**2}$, $z\\ge 0$", None),
                               (f"the paraboloid piece $z={R**2}-x^2-y^2$, $z\\ge 0$", R**2 - s**2)])

    def check():
        out = []
        for G in fields:
            dome = sphere_flux(G, R, 0, pi / 2) if height is None else graph_flux(G, height, R)
            out.append(abs(dome - graph_flux(G, sp.Integer(0), R)) < 1e-7)
        return out
    return Q(
        stem=f"Let $S$ be {text}, and let $D$ be the disk $x^2+y^2\\le {R**2}$, $z=0$. Both have upward normals. For which field is it correct to replace $\\iint_S\\mathbf G\\cdot\\mathbf n\\,dS$ by $\\iint_D\\mathbf G\\cdot\\mathbf n\\,dS$?",
        answer=options[0],
        distractors=[(o, "theorem", f"Its divergence is ${tex(div(G))}$, {'which keeps one sign between $D$ and $S$' if div(G).has(z) else 'a nonzero constant'}, so it is not a curl and the two fluxes differ.") for o, G in zip(options[1:], fields[1:])],
        solution=["The swap is justified by Stokes' theorem when $\\mathbf G=\\nabla\\times\\mathbf F$ for some $\\mathbf F$, because $S$ and $D$ have the same oriented boundary.",
                  "Every curl has divergence $0$. On all of space, a smooth field with divergence $0$ is also a curl. So compute each divergence.",
                  "If $V$ is the solid between $D$ and $S$, the divergence theorem gives $\\iint_S\\mathbf G\\cdot\\mathbf n\\,dS-\\iint_D\\mathbf G\\cdot\\mathbf n\\,dS=\\iiint_V\\nabla\\cdot\\mathbf G\\,dV$, since the outward normal on the bottom disk points downward.",
                  "In the other four fields the divergence is a nonzero constant, or a nonzero multiple of $z$. It has one sign between $D$ and $S$, so the fluxes are different.",
                  f"Only {options[0]} has divergence $0$, so the swap is correct for this field."],
        idea="A curl has equal fluxes through surfaces with the same oriented boundary when Stokes' theorem applies. Other fields can also give equal fluxes for a particular pair of surfaces if their divergence integrates to zero over the solid between them.",
        hints=["Stokes' theorem speaks about the flux of a curl, not of any field.", "What is the divergence of every curl?"],
        check=check)
