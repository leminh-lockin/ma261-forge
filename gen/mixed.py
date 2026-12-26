"""MA 26100 transfer families, using Briggs' spherical-coordinate convention.

Only levels 4 and 5 are intentional: the requested transfer-only restriction
overrides the usual level 1--5 spread. Each of the eight requested skills has
both computational and conceptual coverage. Checkers use constructed fields,
direct integrals, or explicit tests of the claims, not stored answer keys.
"""
import math
import random

import numpy as np
import sympy as sp
from scipy.integrate import dblquad, fixed_quad
from scipy.optimize import minimize_scalar
from scipy.special import roots_legendre

from gen.core import Q, family, nz, tex, vec

pi, R_ = sp.pi, sp.Rational
X, Y, Z = sp.symbols("x y z", real=True)
NODES, WEIGHTS = roots_legendre(48)

# ---------- shared helpers ----------


def distinct(vals):
    """All values (numbers or tuples of numbers) are different."""
    pts = [tuple(float(c) for c in v) if isinstance(v, (tuple, sp.Tuple)) else (float(v),) for v in vals]
    return all(max(abs(a - b) for a, b in zip(p, q)) > 1e-6 for i, p in enumerate(pts) for q in pts[:i])


def gauss(a, b):
    return (b - a) / 2 * NODES + (a + b) / 2, (b - a) / 2 * WEIGHTS


def line_int(F, r, a, b):
    """Numeric line integral. F(*point) and r(t) give tuples; the velocity comes from a complex step."""
    def integrand(t):
        pos = r(t)
        vel = [np.imag(c) / 1e-20 * np.ones_like(t) for c in r(t + 1e-20j)]
        return sum(np.asarray(f) * v for f, v in zip(F(*pos), vel))
    return float(fixed_quad(integrand, a, b, n=48)[0])


def surf_int(F, r, u0, u1, v0, v1):
    """Numeric flux with normal r_u x r_v."""
    u, wu = gauss(u0, u1)
    v, wv = gauss(v0, v1)
    U, V = np.meshgrid(u, v, indexing="ij")
    one = np.ones_like(U)
    ru = [np.imag(c) / 1e-20 * one for c in r(U + 1e-20j, V)]
    rv = [np.imag(c) / 1e-20 * one for c in r(U, V + 1e-20j)]
    n = [ru[1] * rv[2] - ru[2] * rv[1], ru[2] * rv[0] - ru[0] * rv[2], ru[0] * rv[1] - ru[1] * rv[0]]
    vals = sum(f * c for f, c in zip(F(*r(U, V)), n))
    return float((vals * np.outer(wu, wv)).sum())


def sphere(R):
    """Sphere patch; r_phi x r_theta points outward."""
    return lambda p, t: (R * np.sin(p) * np.cos(t), R * np.sin(p) * np.sin(t), R * np.cos(p))


def circle(R, cx=0, cy=0):
    return lambda t: (cx + R * np.cos(t), cy + R * np.sin(t))


def vortex(x, y):
    return -y / (x * x + y * y), x / (x * x + y * y)


CONES = [(pi / 6, r"z=\sqrt3\,\sqrt{x^2+y^2}"), (pi / 4, r"z=\sqrt{x^2+y^2}"), (pi / 3, r"z=\frac{1}{\sqrt3}\sqrt{x^2+y^2}")]

# ---------- gradient ----------


@family("mixed.table_chain_gradient", ["gradient", "chain-rule"], 4, "multi-topic", 150, "Gradient of a composition from a table")
def table_chain_gradient(rng):
    while True:
        u, v, m = nz(rng, -3, 3), nz(rng, -3, 3), rng.randint(2, 4)
        P, T = (u * u - m * v, u * v), (u, v)
        fP, fT = rng.randint(-5, 5), rng.randint(-5, 5)
        (a, b), (c, d) = ((nz(rng, -5, 5), nz(rng, -5, 5)) for _ in range(2))
        g = lambda p, q: sp.Tuple(2 * u * p + v * q, -m * p + u * q)
        ans = g(a, b)
        wrong = [g(c, d), sp.Tuple(a, b), sp.Tuple(2 * u * a - m * b, v * a + u * b), sp.Tuple(2 * u * a, u * b)]
        if P != T and distinct([ans, *wrong]):
            break

    def check():
        # Build a real polynomial f with exactly this table, compose it, and differentiate g directly.
        us, vs = sp.symbols("u v")
        dx, dy = T[0] - P[0], T[1] - P[1]
        t = ((X - P[0]) * dx + (Y - P[1]) * dy) / sp.Integer(dx * dx + dy * dy)
        s = 3 * t**2 - 2 * t**3
        f = (fP + a * (X - P[0]) + b * (Y - P[1])) * (1 - s) + (fT + c * (X - T[0]) + d * (Y - T[1])) * s
        comp = f.subs({X: us**2 - m * vs, Y: us * vs}, simultaneous=True)
        return sp.Tuple(*[sp.diff(comp, q).subs({us: u, vs: v}) for q in (us, vs)])
    rows = [(P, fP, a, b), (T, fT, c, d)]
    if rng.random() < 0.5:
        rows.reverse()
    table = "".join(f"| $({p[0]},{p[1]})$ | ${k}$ | ${q}$ | ${r}$ |\n" for p, k, q, r in rows)
    return Q(
        stem=f"The function $f(x,y)$ is differentiable, and some of its values are given below.\n\n"
             f"| $(x,y)$ | $f$ | $f_x$ | $f_y$ |\n|---|---|---|---|\n{table}\n"
             f"Let $g(u,v)=f(u^2-{m}v,\\;uv)$. Find $\\nabla g({u},{v})$.",
        answer=ans,
        distractors=[(wrong[0], "misread", f"This reads the partials of $f$ at $({u},{v})$, but that is the point $(u,v)$, not the point $(x,y)$."),
                     (wrong[1], "concept", "This is the gradient of $f$ in $x$ and $y$. The inner derivatives are missing."),
                     (wrong[2], "formula", "This multiplies by the derivative matrix with its rows and columns exchanged."),
                     (wrong[3], "formula", "This keeps only one path of the chain rule for each variable.")],
        solution=[f"At $(u,v)=({u},{v})$ the inner point is $(x,y)=({P[0]},{P[1]})$. There $f_x={a}$ and $f_y={b}$.",
                  f"The inner derivatives are $x_u=2u={2 * u}$, $x_v={-m}$, $y_u=v={v}$, $y_v=u={u}$.",
                  f"$g_u=f_xx_u+f_yy_u=({a})({2 * u})+({b})({v})={ans[0]}$.",
                  f"$g_v=f_xx_v+f_yy_v=({a})({-m})+({b})({u})={ans[1]}$.",
                  f"$\\nabla g({u},{v})={vec(ans)}$."],
        idea="In a composition, the outer partials are evaluated at the inner output. Each new partial adds one term for every path to that variable.",
        hints=["Which point $(x,y)$ belongs to the given $(u,v)$?", "Both $x$ and $y$ depend on $u$, so $g_u$ has two terms."],
        check=check)


@family("mixed.gradient_flow", ["gradient", "chain-rule", "vector-fields"], 5, "unfamiliar", 110, "A particle steered by the gradient")
def gradient_flow(rng):
    name, story = rng.choice([("T", "temperature"), ("h", "height"), ("p", "pressure"), ("c", "concentration")])
    mode = rng.choice(["up", "down", "turn"])
    G = f"\\nabla {name}"
    law = {"up": f"\\mathbf r'(t)={G}(\\mathbf r(t))", "down": f"\\mathbf r'(t)=-{G}(\\mathbf r(t))",
           "turn": f"\\mathbf r'(t)=\\langle -{name}_y(\\mathbf r(t)),\\,{name}_x(\\mathbf r(t))\\rangle"}[mode]
    rate = f"\\frac{{d}}{{dt}}\\,{name}(\\mathbf r(t))"
    L = f"|{G}(\\mathbf r(t))|"
    opts = {"sq": f"${rate}={L}^2$", "nsq": f"${rate}=-{L}^2$", "zero": f"${rate}=0$", "len": f"${rate}={L}$", "nlen": f"${rate}=-{L}$"}
    value = {"sq": lambda n: n * n, "nsq": lambda n: -n * n, "zero": lambda n: 0, "len": lambda n: n, "nlen": lambda n: -n}
    right = {"up": "sq", "down": "nsq", "turn": "zero"}[mode]
    unit = f"This is the rate per unit distance. The speed here is ${L}$, which need not be $1$, so the rate per unit time has another factor."
    if mode == "turn":
        why = {"sq": ("concept", "This would need a velocity equal to the gradient, but here the velocity is perpendicular to it."),
               "nsq": ("concept", "This would need a velocity opposite to the gradient, but here the velocity is perpendicular to it."),
               "len": ("formula", "This is the largest directional derivative, which needs motion along the gradient."),
               "nlen": ("formula", "This is the smallest directional derivative, which needs motion against the gradient.")}
        step = f"$\\langle {name}_x,{name}_y\\rangle\\cdot\\langle -{name}_y,{name}_x\\rangle=-{name}_x{name}_y+{name}_y{name}_x=0$."
    else:
        s = "" if mode == "up" else "-"
        other = "nsq" if mode == "up" else "sq"
        same_len, other_len = ("len", "nlen") if mode == "up" else ("nlen", "len")
        why = {other: ("sign", "The sign is reversed. Compare the direction of the velocity with the direction of the gradient."),
               "zero": ("concept", "This would hold on a level curve, but the gradient is perpendicular to level curves."),
               same_len: ("formula", unit),
               other_len: ("sign", "This has the wrong sign, and it also treats the speed as if it were 1.")}
        step = f"${G}\\cdot({s}{G})={s}|{G}|^2$."

    def check():
        a, b, c = 1.3, -0.7, 0.4
        T = lambda p: a * p[0]**2 + b * p[1]**2 + c * p[0] * p[1] + p[0]

        def velocity(p):
            gx, gy = 2 * a * p[0] + c * p[1] + 1, 2 * b * p[1] + c * p[0]
            return np.array({"up": (gx, gy), "down": (-gx, -gy), "turn": (-gy, gx)}[mode])

        def rk(p, h):
            k1 = velocity(p); k2 = velocity(p + h / 2 * k1); k3 = velocity(p + h / 2 * k2); k4 = velocity(p + h * k3)
            return p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ok = {k: True for k in opts}
        for start in [(1.0, 2.0), (-1.5, 0.5), (0.3, -1.1)]:
            p = np.array(start)
            measured = (T(rk(p, 1e-4)) - T(rk(p, -1e-4))) / 2e-4
            n = math.hypot(*velocity(p))
            for k in opts:
                ok[k] &= abs(measured - value[k](n)) < 1e-4
        return [ok[k] for k in [right, *why]]
    return Q(
        stem=f"The {story} ${name}(x,y)$ has continuous partial derivatives. A particle moves in the plane so that at every time $t$\n\n"
             f"$${law}.$$\n\nThe gradient of ${name}$ is never zero on the path. Which statement holds for every such ${name}$?",
        answer=opts[right],
        distractors=[(opts[k], *w) for k, w in why.items()],
        solution=[f"By the chain rule, ${rate}={G}(\\mathbf r(t))\\cdot\\mathbf r'(t)$.", f"Insert the given velocity: {step}", f"So {opts[right]}."],
        idea="The rate of change along a path is the gradient dotted with the velocity. It depends on both the direction and the speed.",
        hints=["Use the chain rule along the path.", "Replace the velocity by the expression that is given for it."],
        check=check)


# ---------- lagrange ----------


@family("mixed.max_work_to_ellipse", ["lagrange", "ftli", "potentials"], 4, "multi-topic", 180, "Largest work when the endpoint is free")
def max_work_to_ellipse(rng):
    while True:
        a, b = rng.sample(range(1, 5), 2)
        k, s, t = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        top, start = abs(k) * a * b, k * s * t
        vals = [sp.Integer(v) for v in (top - start, top, -top - start, top + start, -start)]
        if distinct(vals):
            break

    def check():
        F = lambda x, y: (k * y, k * x)

        def work(th):
            ex, ey = a * math.sqrt(2) * math.cos(th), b * math.sqrt(2) * math.sin(th)
            return line_int(F, lambda q: (s + (ex - s) * q, t + (ey - t) * q), 0, 1)
        grid = np.linspace(0, 2 * math.pi, 73)
        best = max(grid, key=work)
        return -minimize_scalar(lambda th: -work(th), bounds=(best - 0.1, best + 0.1), method="bounded", options={"xatol": 1e-9}).fun
    F_tex = vec((k * Y, k * X))
    ell = f"{tex(X**2 / a**2)}+{tex(Y**2 / b**2)}=2"
    good = "xy>0" if k > 0 else "xy<0"
    return Q(
        stem=f"A particle moves in the force field $\\mathbf F={F_tex}$ on the whole plane. It starts at $({s},{t})$ and may follow any smooth path to any point of the ellipse "
             f"${ell}$. What is the largest possible work done by $\\mathbf F$?",
        answer=vals[0],
        distractors=[(vals[1], "concept", "This is the largest potential on the ellipse. The potential at the starting point was not subtracted."),
                     (vals[2], "sign", "This is the smallest possible work. It uses the endpoints where the potential is a minimum."),
                     (vals[3], "sign", "The starting potential was added instead of subtracted."),
                     (vals[4], "concept", "This checks only the points where the ellipse meets the axes. The potential is zero there.")],
        solution=[f"$\\mathbf F=\\nabla\\varphi$ with $\\varphi={tex(k * X * Y)}$, so the work is $\\varphi(x,y)-\\varphi({s},{t})$ for every path.",
                  f"Maximize $\\varphi$ on the ellipse. The Lagrange equations are ${tex(k * Y)}=\\lambda\\,{tex(2 * X / a**2)}$ and ${tex(k * X)}=\\lambda\\,{tex(2 * Y / b**2)}$.",
                  f"Multiply the first by $x$ and the second by $y$. Since $\\lambda\\ne0$ here, ${tex(X**2 / a**2)}={tex(Y**2 / b**2)}=1$, so $|x|={a}$ and $|y|={b}$.",
                  f"The maximum of $\\varphi$ is ${top}$, at the points with ${good}$. Also $\\varphi({s},{t})={start}$.",
                  f"The largest work is ${top}-({start})={vals[0]}$."],
        idea="For a conservative force, work depends only on the endpoints. A free endpoint on a curve turns the question into a Lagrange problem for the potential.",
        hints=["Does the work depend on the path?", "Find a potential. Only its value at the endpoint can still vary."],
        check=check)


@family("mixed.extremum_from_velocity", ["lagrange", "chain-rule", "gradient"], 4, "concept", 110, "Find a constrained critical point in a table")
def extremum_from_velocity(rng):
    while True:
        vs = [(nz(rng, -4, 4), nz(rng, -4, 4)) for _ in range(5)]
        k, m = rng.choice([-2, 2]), rng.choice([-2, 2])
        gs = [(-k * vs[0][1], k * vs[0][0]), (m * vs[1][0], m * vs[1][1]), vs[2], (vs[3][1], vs[3][0]), (nz(rng, -9, 9), nz(rng, -9, 9))]
        dots = [p[0] * q[0] + p[1] * q[1] for p, q in zip(vs, gs)]
        sizes = [q[0]**2 + q[1]**2 for q in gs]
        if dots[0] == 0 and all(dots[1:]) and abs(vs[3][0]) != abs(vs[3][1]) and sizes[4] > max(sizes[:4]) and len(set(vs)) == 5:
            break
    times = rng.sample(range(1, 6), 5)
    order = sorted(range(5), key=lambda i: times[i])
    f, g = rng.choice([("f", "g"), ("T", "g"), ("P", "h")])
    table = "".join(f"| ${times[i]}$ | ${vec(vs[i])}$ | ${vec(gs[i])}$ |\n" for i in order)

    def check():
        # Model f by its linear part and the curve by a bent path with the given velocity, then test the slope of f along the path.
        out = []
        for v, q in zip(vs, gs):
            F = lambda h: q[0] * (v[0] * h - v[1] * h * h) + q[1] * (v[1] * h + v[0] * h * h)
            out.append(abs(F(1e-4) - F(-1e-4)) / 2e-4 < 1e-6)
        return out
    return Q(
        stem=f"The level curve ${g}(x,y)=c$, with $\\nabla {g}\\ne\\mathbf 0$ on it, is traced by a smooth path $\\mathbf r(t)$ for $0\\le t\\le 6$. "
             f"The function ${f}(x,y)$ is differentiable. The table lists five times.\n\n"
             f"| $t$ | $\\mathbf r'(t)$ | $\\nabla {f}(\\mathbf r(t))$ |\n|---|---|---|\n{table}\n"
             f"At which of these times can ${f}$, restricted to the curve, have a local maximum or minimum?",
        answer=f"$t={times[0]}$",
        distractors=[(f"$t={times[1]}$", "concept", f"Here $\\nabla {f}$ is parallel to the velocity. The Lagrange condition asks for $\\nabla {f}$ parallel to $\\nabla {g}$, which is perpendicular to the velocity."),
                     (f"$t={times[2]}$", "concept", f"Equal vectors give a positive dot product, so ${f}$ is increasing along the curve at this time."),
                     (f"$t={times[3]}$", "sign", "Exchanging the components without changing one sign does not give a perpendicular vector."),
                     (f"$t={times[4]}$", "concept", f"The longest gradient does not mark an extreme value of ${f}$ on the curve.")],
        solution=[f"Along the curve, $\\frac{{d}}{{dt}}{f}(\\mathbf r(t))=\\nabla {f}\\cdot\\mathbf r'(t)$. It must be zero at an interior local extremum.",
                  f"$\\nabla {g}$ is perpendicular to the curve, so this is the same as $\\nabla {f}=\\lambda\\nabla {g}$.",
                  "The dot products, in the order of the table, are " + ", ".join(f"${dots[i]}$" for i in order) + ".",
                  f"Only $t={times[0]}$ gives zero."],
        idea="The Lagrange condition says that the gradient of the objective has no component along the constraint curve.",
        hints=["How fast does the function change as the point moves along the curve?", f"How is $\\nabla {g}$ placed relative to $\\mathbf r'(t)$?"],
        check=check)


# ---------- order reversal ----------


@family("mixed.reversal_unknown_function", ["order-reversal", "double-general"], 5, "unfamiliar", 180, "Reverse the order with an unknown integrand")
def reversal_unknown_function(rng):
    while True:
        a, A, B, c = rng.randint(2, 4), rng.randint(2, 9), rng.randint(2, 12), 2 * rng.randint(1, 3)
        const = R_(c * a * a, 2)
        vals = [a * A - B + const, B + const, a * A + 2 * const, a * A - B + c * a, R_(a * A, 2) + const]
        vals = [sp.Integer(v) if v == int(v) else sp.nsimplify(v) for v in vals]
        if distinct(vals):
            break

    def check():
        # The linear function g(y)=p+qy with the two given integrals, then direct integration in the given order.
        p, q = np.linalg.solve([[a, a * a / 2], [a * a / 2, a**3 / 3]], [A, B])
        return dblquad(lambda y, x: p + q * y + c, 0, a, 0, lambda x: x)[0]
    return Q(
        stem=f"The function $g$ is continuous on $[0,{a}]$, and\n\n$$\\int_0^{{{a}}} g(y)\\,dy={A},\\qquad \\int_0^{{{a}}} y\\,g(y)\\,dy={B}.$$\n\n"
             f"Find $\\displaystyle\\int_0^{{{a}}}\\!\\int_0^{{x}}\\bigl(g(y)+{c}\\bigr)\\,dy\\,dx$.",
        answer=vals[0],
        distractors=[(vals[1], "region", "This uses the triangle above the line $y=x$, where the slice at height $y$ has length $y$."),
                     (vals[2], "region", f"This integrates over the whole square $[0,{a}]\\times[0,{a}]$ instead of the triangle."),
                     (vals[3], "calculation", f"The constant was multiplied by the side length ${a}$ instead of the area of the triangle."),
                     (vals[4], "concept", "This takes half of the square's integral. That is valid only for special integrands, not for every $g$.")],
        solution=[f"The region is $0\\le y\\le x\\le {a}$. For a fixed $y$, the variable $x$ runs from $y$ to ${a}$.",
                  f"$\\int_0^{{{a}}}\\int_y^{{{a}}}g(y)\\,dx\\,dy=\\int_0^{{{a}}}({a}-y)g(y)\\,dy={a}\\cdot{A}-{B}={a * A - B}$.",
                  f"The constant gives ${c}$ times the area of the triangle: ${c}\\cdot{tex(R_(a * a, 2))}={tex(const)}$.",
                  f"The total is ${a * A - B}+{tex(const)}={tex(vals[0])}$."],
        idea="If the integrand depends on only one variable, integrate first in the other one. This gives the slice length as a weight.",
        hints=["The inner integral cannot be computed as written. Which variable is missing from the integrand?", "Sketch the triangle and find the length of a horizontal slice."],
        check=check)


@family("mixed.symmetric_integrand", ["order-reversal", "double-general"], 5, "equivalent", 130, "Use a symmetry of the integrand on a triangle")
def symmetric_integrand(rng):
    a, anti, low = 2 * rng.randint(1, 4), rng.random() < 0.5, rng.random() < 0.5
    sgn = -1 if anti else 1
    # An option is (coefficient, upper x limit, lower y limit, upper y limit), integrated in the order dy dx.
    other = (X, a) if low else (0, X)
    data = [(sgn, a, *other), (-sgn, a, *other), (1, a, 0, a - X), (1, sp.Integer(a) / 2, 0, a),
            (R_(1, 2), a, 0, a) if anti else (1, a, 0, a)]

    def show(o):
        k = {1: "", -1: "-", R_(1, 2): r"\frac12"}[o[0]]
        return f"$\\displaystyle {k}\\int_0^{{{tex(o[1])}}}\\!\\int_{{{tex(o[2])}}}^{{{tex(o[3])}}} f(x,y)\\,dy\\,dx$"

    def check():
        tests = [X - Y, X**3 - Y**3, X**2 * Y - X * Y**2] if anti else [X + Y, X * Y, X**2 + Y**2 + 1, (X - Y)**2]
        lo, hi = (Y, a) if low else (0, Y)
        ok = [True] * 5
        for f in tests:
            given = sp.integrate(f, (X, lo, hi), (Y, 0, a))
            for i, o in enumerate(data):
                ok[i] &= sp.simplify(o[0] * sp.integrate(f, (Y, o[2], o[3]), (X, 0, o[1])) - given) == 0
        return ok
    lims = f"\\int_y^{{{a}}}" if low else "\\int_0^y"
    rule = "f(y,x)=-f(x,y)" if anti else "f(y,x)=f(x,y)"
    here, there = ("below", "above") if low else ("above", "below")
    last = ("concept", "This is half of the integral over the square. The two triangles cancel, so it is zero.") if anti else \
           ("region", "This is the integral over the whole square, which is twice the given integral.")
    return Q(
        stem=f"The function $f$ is continuous on the square $[0,{a}]\\times[0,{a}]$ and satisfies ${rule}$ for all points of the square. Which expression equals\n\n"
             f"$$\\int_0^{{{a}}}\\!{lims} f(x,y)\\,dx\\,dy$$\n\nfor every such $f$?",
        answer=show(data[0]),
        distractors=[(show(data[1]), "sign", "The region is right, but the sign does not match the symmetry rule for $f$."),
                     (show(data[2]), "region", f"This triangle is cut off by $x+y={a}$. It is not the reflection of the given triangle in the line $y=x$."),
                     (show(data[3]), "concept", "This rectangle has the same area as the triangle, but equal areas do not give equal integrals."),
                     (show(data[4]), *last)],
        solution=[f"The given region is the triangle {here} the line $y=x$ in the square.",
                  f"Exchanging the names $x$ and $y$ reflects it to the triangle {there} the line and replaces $f(x,y)$ by $f(y,x)$.",
                  f"Since ${rule}$, the reflected integral has " + ("the opposite value." if anti else "the same value."),
                  f"With vertical slices, the triangle {there} the line is $0\\le x\\le {a}$, ${tex(other[0])}\\le y\\le {tex(other[1])}$. The answer is {show(data[0])}."],
        idea="Exchanging the variables reflects the region in the line $y=x$. A symmetry of the integrand then relates the two triangles.",
        hints=["Sketch the region. On which side of $y=x$ does it lie?", "What happens to the region and to $f$ if you exchange the letters $x$ and $y$?"],
        check=check)


# ---------- spherical ----------


@family("mixed.flux_ice_cream", ["spherical", "divergence-theorem"], 4, "multi-topic", 180, "Flux through a cone with a spherical top")
def flux_ice_cream(rng):
    while True:
        al, cone = rng.choice(CONES)
        m, R = rng.choice([(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (4, 1), (4, 2)])
        c = sp.cos(al)
        cap = 2 * pi * (1 - c)
        ans = cap * R**(m + 3)
        swap = 2 * pi * c * R**(m + 3) if al == pi / 4 else 2 * pi * (1 - sp.sin(al)) * R**(m + 3)
        wrong = [swap, cap * R_(m + 3, m + 1) * R**(m + 1), 3 * cap * R_(R**(m + 3), m + 3), 4 * pi * R**(m + 3)]
        ans, *wrong = [sp.factor_terms(sp.expand(w)) for w in (ans, *wrong)]
        if distinct([ans, *wrong]):
            break
    factor = {1: r"\sqrt{x^2+y^2+z^2}", 2: r"(x^2+y^2+z^2)", 4: r"(x^2+y^2+z^2)^2"}[m]
    rho_m = r"\rho" if m == 1 else f"\\rho^{m}"

    def check():
        F = lambda x, y, z: tuple((x * x + y * y + z * z)**(m / 2) * q for q in (x, y, z))
        A = float(al)
        top = surf_int(F, sphere(R), 0, A, 0, 2 * math.pi)
        side = surf_int(F, lambda t, s: (s * math.sin(A) * np.cos(t), s * math.sin(A) * np.sin(t), s * math.cos(A)), 0, 2 * math.pi, 0, R)
        return top + side
    why0 = "This uses the solid between the cone and the $xy$-plane, with $\\varphi$ from $\\pi/4$ to $\\pi/2$." if al == pi / 4 else \
           "This measures the cone angle from the $xy$-plane. In spherical coordinates $\\varphi$ is measured from the positive $z$-axis."
    return Q(
        stem=f"Let $D$ be the solid above the cone ${cone}$ and inside the sphere $x^2+y^2+z^2={R * R}$. "
             f"Find the outward flux of $\\mathbf F={factor}\\,\\langle x,y,z\\rangle$ through the whole boundary of $D$.",
        answer=ans,
        distractors=[(wrong[0], "coordinates", why0),
                     (wrong[1], "coordinates", "The factor $\\rho^2$ of the volume element was left out."),
                     (wrong[2], "formula", "This takes the divergence as $3$ times the scalar factor and forgets to differentiate the factor itself."),
                     (wrong[3], "region", "This is the flux through the complete sphere, not through the boundary of $D$.")],
        solution=[f"$\\mathbf F={rho_m}\\,\\mathbf r$, and the product rule gives $\\nabla\\cdot\\mathbf F=3{rho_m}+{'' if m == 1 else m}{rho_m}={m + 3}{rho_m}$.",
                  f"$D$ is $0\\le\\rho\\le {R}$, $0\\le\\varphi\\le{tex(al)}$, $0\\le\\theta\\le2\\pi$.",
                  f"Flux $=\\int_0^{{2\\pi}}\\int_0^{{{tex(al)}}}\\int_0^{{{R}}}{m + 3}\\rho^{{{m + 2}}}\\sin\\varphi\\,d\\rho\\,d\\varphi\\,d\\theta"
                  f"=2\\pi\\left(1-{tex(c)}\\right)\\cdot {R**(m + 3)}$.",
                  f"The flux is ${tex(ans)}$. Check: $\\mathbf F$ is tangent to the cone, so all of the flux leaves through the spherical top."],
        idea="A closed surface made of a cone and a sphere suits the Divergence Theorem in spherical coordinates, because every bound is constant.",
        hints=["The surface is closed. Which theorem avoids two surface integrals?", "Write the field as a power of $\\rho$ times $\\langle x,y,z\\rangle$, and use the product rule."],
        check=check)


@family("mixed.cylinder_in_spherical", ["spherical", "cylindrical"], 5, "region", 150, "Describe a cylinder in spherical coordinates")
def cylinder_in_spherical(rng):
    k, wide = rng.randint(1, 6), rng.random() < 0.5
    a, h = (sp.sqrt(3) * k, sp.Integer(k)) if wide else (sp.Integer(k), sp.sqrt(3) * k)
    al = pi / 3 if wide else pi / 6
    pre = lambda c: "" if c == 1 else tex(c)
    fa, fh = float(a), float(h)
    sec, csc = (f"{pre(h)}\\sec\\varphi", lambda p: fh / math.cos(p)), (f"{pre(a)}\\csc\\varphi", lambda p: fa / math.sin(p))
    asec, hcsc = (f"{pre(a)}\\sec\\varphi", lambda p: fa / math.cos(p)), (f"{pre(h)}\\csc\\varphi", lambda p: fh / math.sin(p))
    hcos, asin = (f"{pre(h)}\\cos\\varphi", lambda p: fh * math.cos(p)), (f"{pre(a)}\\sin\\varphi", lambda p: fa * math.sin(p))
    corner = (f"{2 * k}", lambda p: 2 * k)
    data = [(sec, csc, al), (asec, hcsc, al), (sec, csc, pi / 2 - al), (hcos, asin, al), (sec, corner, al)]
    show = lambda o: (f"$0\\le\\rho\\le {o[0][0]}$ for $0\\le\\varphi\\le{tex(o[2])}$, and $0\\le\\rho\\le {o[1][0]}$ for ${tex(o[2])}\\le\\varphi\\le\\frac{{\\pi}}{{2}}$")

    def check():
        r = random.Random(7)
        ok = [True] * 5
        cases = [(f1[1], f2[1], float(split)) for f1, f2, split in data]
        for _ in range(3000):
            rad, z = r.uniform(0.01, 1.3) * fa, r.uniform(0.01, 1.3) * fh
            rho, phi = math.hypot(rad, z), math.atan2(rad, z)
            inside = rad <= fa and z <= fh
            for i, (f1, f2, split) in enumerate(cases):
                ok[i] &= (rho <= (f1 if phi <= split else f2)(phi)) == inside
        return ok
    return Q(
        stem=f"The solid cylinder $x^2+y^2\\le {tex(a**2)}$, $0\\le z\\le {tex(h)}$ is described in spherical coordinates with $0\\le\\theta\\le2\\pi$. "
             "The angle $\\varphi$ is measured from the positive $z$-axis. Which bounds describe the solid?",
        answer=show(data[0]),
        distractors=[(show(data[1]), "coordinates", "The radius and the height were exchanged. The top is $z=\\rho\\cos\\varphi$ and the side is $r=\\rho\\sin\\varphi$."),
                     (show(data[2]), "coordinates", "The angle of the rim was measured from the $xy$-plane instead of the $z$-axis."),
                     (show(data[3]), "algebra", "The equations $\\rho\\cos\\varphi=\\text{height}$ and $\\rho\\sin\\varphi=\\text{radius}$ were solved by multiplying instead of dividing."),
                     (show(data[4]), "region", "A constant bound gives part of a sphere through the rim, not the vertical side of the cylinder.")],
        solution=[f"The top $z={tex(h)}$ is $\\rho\\cos\\varphi={tex(h)}$, so $\\rho={sec[0]}$.",
                  f"The side $r={tex(a)}$ is $\\rho\\sin\\varphi={tex(a)}$, so $\\rho={csc[0]}$.",
                  f"They meet at the rim, where $\\tan\\varphi=\\frac{{r}}{{z}}={tex(a / h)}$, so $\\varphi={tex(al)}$.",
                  f"Rays near the $z$-axis leave through the top, and the others leave through the side: {show(data[0])}."],
        idea="Follow a ray from the origin and ask which surface it leaves through. The description splits where the exit surface changes.",
        hints=["A ray from the origin leaves through the top or through the side. Which rays do which?", "Write the top and the side with $z=\\rho\\cos\\varphi$ and $r=\\rho\\sin\\varphi$."],
        check=check)


@family("mixed.spherical_student_error", ["spherical", "divergence-theorem"], 4, "find-error", 180, "Find the first wrong step in a flux solution")
def spherical_student_error(rng):
    bad = rng.randint(0, 4)  # 0 means that the solution is right
    al, cone = rng.choice(CONES)
    c, R = rng.randint(1, 4), rng.randint(1, 3)
    e, j = (1 if bad == 1 else 2), (0 if bad == 3 else 2)
    lo, hi = (0, al) if bad == 2 else (al, pi / 2)
    n = e + j + 1
    exact = 2 * pi * 3 * c * R_(R**n, n) * (sp.cos(lo) - sp.cos(hi))
    value = sp.factor_terms(sp.expand(exact * (n if bad == 4 else 1)))
    pw = lambda p: r"\rho" if p == 1 else f"\\rho^{{{p}}}"
    steps = [f"The boundary is closed, so the flux is $\\iiint_D\\nabla\\cdot\\mathbf F\\,dV$ with $\\nabla\\cdot\\mathbf F={3 * c}(x^2+y^2+z^2)={3 * c}{pw(e)}$.",
             f"In spherical coordinates $D$ is $0\\le\\rho\\le{R}$, ${tex(lo)}\\le\\varphi\\le{tex(hi)}$, $0\\le\\theta\\le2\\pi$.",
             f"So the flux is $\\int_0^{{2\\pi}}\\int_{{{tex(lo)}}}^{{{tex(hi)}}}\\int_0^{{{R}}}{3 * c}{pw(e + j)}\\sin\\varphi\\,d\\rho\\,d\\varphi\\,d\\theta$.",
             f"The value of this integral is ${tex(value)}$."]
    fine = ["This step is right: $x^2+y^2+z^2=\\rho^2$, and the boundary of $D$ is closed.",
            f"This step is right: $D$ lies between the cone $\\varphi={tex(al)}$ and the plane $\\varphi=\\pi/2$.",
            "This step follows from the earlier ones: it includes the full volume element $\\rho^2\\sin\\varphi$.",
            "This step follows from the line before it: the three integrals are computed correctly."]
    fault = ["", "Step 1 is wrong: $x^2+y^2+z^2$ equals $\\rho^2$, not $\\rho$.",
             f"Step 2 is wrong: $0\\le\\varphi\\le{tex(al)}$ is the solid above the cone. Below the cone, $\\varphi$ runs from ${tex(al)}$ to $\\frac{{\\pi}}{{2}}$.",
             "Step 3 is wrong: the volume element is $\\rho^2\\sin\\varphi\\,d\\rho\\,d\\varphi\\,d\\theta$, and the factor $\\rho^2$ is missing.",
             f"Step 4 is wrong: the integral of $\\rho^{{{n - 1}}}$ is $\\frac{{\\rho^{{{n}}}}}{{{n}}}$, and the division by ${n}$ was forgotten."][bad]
    names = ["No step is wrong", "Step 1", "Step 2", "Step 3", "Step 4"]
    cats = ["misread", "coordinates", "region", "coordinates", "calculation"]
    rest = [i for i in range(5) if i != bad]

    def check():
        r = random.Random(3)
        good = [True] * 4
        F = lambda p: [c * q**3 for q in p]
        A = float(al)
        for _ in range(400):
            p = [r.uniform(-R, R), r.uniform(-R, R), r.uniform(0.001, R)]
            rho, rad = math.sqrt(sum(q * q for q in p)), math.hypot(p[0], p[1])
            div = 0
            for i in range(3):
                up, dn = p[:], p[:]
                up[i] += 1e-4; dn[i] -= 1e-4
                div += (F(up)[i] - F(dn)[i]) / 2e-4
            good[0] &= abs(div - 3 * c * rho**e) < 1e-5
            inside = rho <= R and p[2] <= rad / math.tan(A)
            phi = math.atan2(rad, p[2])
            good[1] &= inside == (rho <= R and float(lo) <= phi <= float(hi))
            point = lambda s: np.array([s[0] * np.sin(s[1]) * np.cos(s[2]), s[0] * np.sin(s[1]) * np.sin(s[2]), s[0] * np.cos(s[1])])
            s0 = np.array([rho, phi, 0.7])
            J = np.column_stack([(point(s0 + d) - point(s0 - d)) / 2e-4 for d in 1e-4 * np.eye(3)])
            good[2] &= abs(3 * c * rho**e * abs(np.linalg.det(J)) - 3 * c * rho**(e + j) * math.sin(phi)) < 1e-4
        (q, wq), (f, wf) = gauss(0, R), gauss(float(lo), float(hi))
        good[3] = abs(2 * math.pi * (3 * c * q**(e + j) * wq).sum() * (np.sin(f) * wf).sum() - float(value)) < 1e-6
        first = next((i + 1 for i, ok in enumerate(good) if not ok), 0)
        return [first == i for i in [bad, *rest]]
    F_tex = vec((c * X**3, c * Y**3, c * Z**3))
    return Q(
        stem=f"$D$ is the solid inside the sphere $x^2+y^2+z^2={R * R}$, below the cone ${cone}$ and above the plane $z=0$. A student computes the outward flux of "
             f"$\\mathbf F={F_tex}$ through the whole boundary of $D$.\n\n" + "\n\n".join(f"**Step {i + 1}.** {s}" for i, s in enumerate(steps))
             + "\n\nWhich is the first wrong step? A step is wrong if it does not follow from the problem and the steps before it.",
        answer=names[bad],
        distractors=[(names[i], cats[i], fine[i - 1] if i else "One line does contain a mistake. Check the divergence, the bounds, the volume element and the integration in turn.")
                     for i in rest],
        solution=["Check in order: the divergence, the bounds, the volume element, the integration.",
                  fault or f"The divergence is ${3 * c}\\rho^2$, the bounds describe the solid below the cone, and the factor $\\rho^2\\sin\\varphi$ is present. The final value is also right.",
                  f"The correct flux is ${tex(sp.factor_terms(sp.expand(2 * pi * 3 * c * R_(R**5, 5) * sp.cos(al))))}$.", f"Answer: {names[bad].lower() if not bad else names[bad]}."],
        idea="A spherical setup has three separate risks: the integrand in $\\rho$, the range of $\\varphi$ measured from the $z$-axis, and the factor $\\rho^2\\sin\\varphi$.",
        hints=["Test each line on its own before you look at the final number.", "Which values of $\\varphi$ belong to points below the cone?"],
        check=check)


# ---------- conservative test ----------


@family("mixed.unknown_factor_work", ["conservative-test", "ftli", "potentials"], 4, "reverse", 160, "Work with an unknown function in the field")
def unknown_factor_work(rng):
    while True:
        a, b = nz(rng, -3, 3), nz(rng, -4, 4)
        x1, x2 = rng.sample(range(-2, 4), 2)
        y1, y2 = nz(rng, -3, 3), nz(rng, -3, 3)
        q, dq = (lambda x: a * x * x + b * x), (lambda x: 2 * a * x + b)
        ans = y2 * q(x2) - y1 * q(x1)
        vals = [sp.Integer(v) for v in (ans, 2 * ans, y2 * q(x2) + y1 * q(x1), q(x2) * (y2 - y1), y2 * dq(x2) - y1 * dq(x1))]
        if y1 != y2 and q(x1) and q(x2) and ans and distinct(vals):
            break
    qx = a * X**2 + b * X

    def check():
        # h comes from a difference quotient of the second component; integrate along a curved path, not with a potential.
        h = lambda x: (q(x + 0.5) - q(x - 0.5)) / 1.0
        F = lambda x, y: (y * h(x), q(x))
        return line_int(F, lambda t: (x1 + (x2 - x1) * t, y1 + (y2 - y1) * t + 2 * t * (1 - t)), 0, 1)
    return Q(
        stem=f"For some continuously differentiable function $h$ on $\\mathbb R$, the field $\\mathbf F=\\langle y\\,h(x),\\;{tex(qx)}\\rangle$ is conservative on the whole plane. "
             f"Find $\\int_C\\mathbf F\\cdot d\\mathbf r$, where $C$ is a smooth curve from $({x1},{y1})$ to $({x2},{y2})$.",
        answer=vals[0],
        distractors=[(vals[1], "algebra", "Both components were integrated and the results added, so the shared term was counted twice."),
                     (vals[2], "sign", "The potential at the starting point was added instead of subtracted."),
                     (vals[3], "concept", f"This counts only the vertical move at $x={x2}$ and ignores the work of the first component."),
                     (vals[4], "formula", "This uses $y\\,h(x)$ as the potential. It is a component of the field and must be integrated first.")],
        solution=[f"The test $f_y=g_x$ gives $h(x)=\\frac{{d}}{{dx}}\\left({tex(qx)}\\right)={tex(2 * a * X + b)}$.",
                  f"A potential is $\\varphi=y\\left({tex(qx)}\\right)$, since $\\varphi_y={tex(qx)}$ and $\\varphi_x=y\\,h(x)$.",
                  f"$\\varphi({x2},{y2})={y2 * q(x2)}$ and $\\varphi({x1},{y1})={y1 * q(x1)}$.",
                  f"The integral is ${y2 * q(x2)}-({y1 * q(x1)})={ans}$."],
        idea="Being conservative is strong information. The cross partial test can determine an unknown part of the field.",
        hints=["What does the cross partial test say about $h$?", "Once $h$ is known, look for a potential. The shape of $C$ is not needed."],
        check=check)


@family("mixed.ring_missing_fact", ["conservative-test", "greens-circulation"], 5, "missing-info", 130, "What makes a field on a ring conservative")
def ring_missing_fact(rng):
    p, q = rng.randint(-3, 3), rng.randint(-3, 3)
    a = rng.randint(1, 3)
    m = a + rng.randint(1, 2)
    b = m + rng.randint(1, 2)
    opts = [f"The circulation of $\\mathbf F$ around the circle of radius ${m}$ centered at $({p},{q})$ is $0$.",
            f"The circulation of $\\mathbf F$ around the circle of radius $\\frac12$ centered at $({p + m},{q})$ is $0$.",
            f"The integral of $\\mathbf F$ along the upper half of the circle of radius ${m}$ centered at $({p},{q})$, from $({p + m},{q})$ to $({p - m},{q})$, is $0$.",
            "The divergence $f_x+g_y$ is $0$ at every point of $D$.",
            "The components $f$ and $g$ are bounded on $D$, and all their second partial derivatives are continuous on $D$."]

    def check():
        # Fields c*(vortex) + s*(gradient of x) satisfy f_y=g_x on D. A fact is enough if it holds for no field with nonzero loop integral.
        def field(c, s):
            def F(x, y):
                u, v = vortex(x - p, y - q)
                return c * u + s, c * v
            return F
        two = 2 * math.pi

        def facts(F):
            zero = lambda v: abs(v) < 1e-8
            pts = [(p + r * math.cos(t), q + r * math.sin(t)) for r in np.linspace(a + 0.05, b - 0.05, 5) for t in np.linspace(0, 6, 9)]
            h = 1e-4
            div = [(F(x + h, y)[0] - F(x - h, y)[0] + F(x, y + h)[1] - F(x, y - h)[1]) / (2 * h) for x, y in pts]
            second = [(F(x + h, y)[i] - 2 * F(x, y)[i] + F(x - h, y)[i]) / h**2 for x, y in pts for i in (0, 1)]
            return [zero(line_int(F, circle(m, p, q), 0, two)), zero(line_int(F, circle(0.5, p + m, q), 0, two)),
                    zero(line_int(F, circle(m, p, q), 0, math.pi)), max(map(abs, div)) < 1e-5,
                    max(abs(c) for P in pts for c in F(*P)) < 100 and max(map(abs, second)) < 1e4]
        bad_fields = [field(1, 0), field(1, math.pi / (2 * m)), field(-2, 1)]
        loop = [line_int(F, circle((a + m) / 2, p, q), 0, two) for F in bad_fields]
        assert all(abs(v) > 1 for v in loop)
        rows = [facts(F) for F in bad_fields]
        return [not any(r[i] for r in rows) for i in range(5)]
    return Q(
        stem=f"Let $D$ be the open ring of points whose distance from $({p},{q})$ is between ${a}$ and ${b}$. The field $\\mathbf F=\\langle f,g\\rangle$ has continuous partial derivatives on $D$ "
             "and satisfies $f_y=g_x$ there. Closed circles are oriented counterclockwise. Nothing is known inside the hole. Which additional fact guarantees that $\\mathbf F$ is conservative on $D$?",
        answer=opts[0],
        distractors=[(opts[1], "region", "This small circle does not go around the hole, so its circulation is already $0$ by Green's Theorem. The fact adds nothing."),
                     (opts[2], "concept", "One half of the circle can give $0$ while the other half does not. The full circulation can still be nonzero."),
                     (opts[3], "theorem", "Zero divergence concerns flux, not circulation. The rotation field around the hole has zero divergence and is not conservative."),
                     (opts[4], "theorem", "Smoothness on $D$ does not remove the hole. The rotation field around the hole is smooth and bounded on $D$.")],
        solution=["Since $f_y=g_x$ on $D$, a loop in $D$ that does not go around the hole has circulation $0$.",
                  "By Green's Theorem between two curves, every loop that goes once counterclockwise around the hole has the same circulation $K$.",
                  f"If the circle of radius ${m}$ gives $0$, then $K=0$ and every closed curve in $D$ gives $0$. So $\\mathbf F$ is conservative.", opts[0]],
        idea="On a region with one hole, equal cross partials leave one unknown number: the circulation around the hole. The field is conservative exactly when that number is zero.",
        hints=["Which closed curves in $D$ are not covered by the cross partial test?", "Think of a rotation field centered in the hole, and test each fact on it."],
        check=check)


# ---------- stokes ----------


@family("mixed.curl_from_three_circles", ["stokes", "curl", "dot-product"], 5, "reverse", 200, "Three measured circulations predict a fourth")
def curl_from_three_circles(rng):
    while True:
        base, L = rng.choice([((1, 2, 2), 3), ((2, 3, 6), 7), ((1, 4, 8), 9)])
        n = [c * rng.choice([-1, 1]) for c in rng.sample(base, 3)]
        w = [nz(rng, -5, 5) for _ in range(3)]
        rad = [rng.randint(1, 3) for _ in range(3)]
        R = rng.randint(2, 4)
        d = sum(p * q for p, q in zip(w, n))
        raw = sum(p * r * r * q for p, r, q in zip(w, rad, n))
        if d == 0 or d % L or len(set(rad)) == 1:
            continue
        vals = [pi * R * R * R_(d, L), pi * R * R * d, pi * R_(d, L), pi * R * R * R_(raw, L), pi * R * R * sum(w)]
        if distinct(vals):
            break

    def check():
        nn = np.array(n) / L
        e1 = np.cross(nn, [1.0, 0.3, 0.2]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(nn, e1)
        cen = (1.0, -2.0, 0.5)
        F = lambda x, y, z: ((w[1] * z - w[2] * y) / 2 + 3 * x + y, (w[2] * x - w[0] * z) / 2 + x, (w[0] * y - w[1] * x) / 2 - z)
        return line_int(F, lambda t: tuple(cen[i] + R * (np.cos(t) * e1[i] + np.sin(t) * e2[i]) for i in range(3)), 0, 2 * math.pi)
    rows = "".join(f"| $\\mathbf {u}$ | ${r}$ | ${tex(pi * c * r * r)}$ |\n" for u, r, c in zip("ijk", rad, w))
    dens = ", ".join(f"$\\frac{{{tex(pi * c * r * r)}}}{{{tex(pi * r * r)}}}={c}$" for r, c in zip(rad, w))
    return Q(
        stem="The field $\\mathbf F$ is defined on all of space, and each component is a linear function of $x,y,z$. The circulation of $\\mathbf F$ was measured around three circles. "
             "Each circle is counterclockwise when seen from the tip of its normal vector.\n\n"
             f"| normal | radius | circulation |\n|---|---|---|\n{rows}\n"
             f"Find the circulation of $\\mathbf F$ around a circle of radius ${R}$ in a plane with normal vector ${vec(n)}$, counterclockwise when seen from the tip of this normal.",
        answer=vals[0],
        distractors=[(vals[1], "formula", f"The normal vector has length ${L}$ and was not changed to a unit vector."),
                     (vals[2], "calculation", f"The area of the new circle was not used correctly. The radius is ${R}$, not $1$."),
                     (vals[3], "concept", "Each measured circulation was divided by $\\pi$ instead of by the area $\\pi r^2$ of its circle."),
                     (vals[4], "concept", "The curl components were added without projecting the curl onto the new normal.")],
        solution=["Linear components give a constant curl. For a flat circle, Stokes' Theorem gives circulation $=(\\nabla\\times\\mathbf F)\\cdot\\mathbf n\\cdot(\\text{area})$.",
                  f"Divide each circulation by its area: {dens}. So $\\nabla\\times\\mathbf F={vec(w)}$.",
                  f"The unit normal is $\\frac{{1}}{{{L}}}{vec(n)}$, so $(\\nabla\\times\\mathbf F)\\cdot\\mathbf n=\\frac{{{d}}}{{{L}}}={d // L}$.",
                  f"The circulation is ${d // L}\\cdot\\pi\\cdot{R}^2={tex(vals[0])}$."],
        idea="Circulation per unit area around a small flat loop is one component of the curl. Three independent directions determine the whole vector.",
        hints=["What does linearity of the components say about the curl?", "Each row gives one component of the curl after you divide by an area."],
        check=check)


@family("mixed.can_it_be_a_curl", ["stokes", "divergence-theorem", "curl-div-identities"], 5, "concept", 150, "Two fluxes with the same rim")
def can_it_be_a_curl(rng):
    while True:
        R = rng.randint(1, 3)
        gap = {1: 2, 2: 16, 3: 9}[R] * rng.choice([-2, -1, 1, 2])
        B = nz(rng, -12, 12)
        A = B + gap
        v = R_(3 * gap, 2 * R**3)
        plus = R_(3 * (A + B), 2 * R**3)
        if A and A + B:
            break
    data = [(False, v), (False, plus), (False, -v), (True, sp.Integer(0)), (True, v)]
    show = lambda o: f"$\\mathbf G$ {'can' if o[0] else 'cannot'} be the curl of such a field, and the average of $\\nabla\\cdot\\mathbf G$ over $D$ is ${tex(o[1])}$."

    def check():
        # Build G=<0,0,s+qz> with the two given fluxes by numeric integration, then examine it.
        half = lambda F: surf_int(F, sphere(R), 0, math.pi / 2, 0, 2 * math.pi)
        zero, one = (lambda x: 0 * x), (lambda x: 0 * x + 1)
        s = B * math.pi / surf_int(lambda x, y, z: (zero(x), zero(x), one(x)), lambda r, t: (r * np.cos(t), r * np.sin(t), 0 * r), 0, R, 0, 2 * math.pi)
        base = half(lambda x, y, z: (zero(x), zero(x), one(x)))
        slope = half(lambda x, y, z: (zero(x), zero(x), z))
        q = (A * math.pi - s * base) / slope
        G3 = lambda z: s + q * z
        zs, wz = gauss(0, R)
        div = (G3(zs + 1e-3) - G3(zs - 1e-3)) / 2e-3
        area = math.pi * (R * R - zs**2)
        average = (div * area * wz).sum() / (area * wz).sum()
        possible = bool(np.max(np.abs(div)) < 1e-8)  # a curl must have zero divergence everywhere
        return [o[0] == possible and abs(float(o[1]) - average) < 1e-7 for o in data]
    return Q(
        stem=f"Let $D$ be the half ball $x^2+y^2+z^2\\le {R * R}$, $z\\ge0$. The field $\\mathbf G$ has continuous partial derivatives on all of space. "
             f"Its upward flux through the curved top of $D$ is ${tex(A * pi)}$, and its upward flux through the flat base of $D$ is ${tex(B * pi)}$. "
             "Can $\\mathbf G$ be the curl of a field with continuous second partial derivatives on all of space, and what is the average of $\\nabla\\cdot\\mathbf G$ over $D$?",
        answer=show(data[0]),
        distractors=[(show(data[1]), "orientation", "The two fluxes were added. The outward normal on the base points down, so the base flux must be subtracted."),
                     (show(data[2]), "sign", "The difference was taken in the wrong order. On the curved top, up is the outward direction."),
                     (show(data[3]), "concept", "For a curl, two surfaces with the same oriented rim must have equal fluxes. These two are different."),
                     (show(data[4]), "theorem", "The average is right, but a curl has zero divergence everywhere, so a nonzero average is impossible.")],
        solution=["The top and the base have the same rim. By Stokes' Theorem, a curl would have the same upward flux through both. The fluxes differ, so $\\mathbf G$ is not a curl.",
                  f"The outward flux through the closed boundary of $D$ is ${tex(A * pi)}-({tex(B * pi)})={tex(gap * pi)}$.",
                  f"By the Divergence Theorem this equals the average divergence times the volume $\\frac{{2}}{{3}}\\pi\\cdot{R}^3={tex(R_(2 * R**3, 3) * pi)}$.",
                  f"The average is ${tex(v)}$."],
        idea="Equal fluxes through surfaces with the same rim is a test for a curl field. The difference of the fluxes measures the divergence between the surfaces.",
        hints=["The two surfaces share a boundary curve. What would Stokes' Theorem say if $\\mathbf G$ were a curl?", "Together the two surfaces are closed. Which way does the outward normal point on the base?"],
        check=check)


# ---------- divergence theorem ----------


@family("mixed.divergence_from_flux_profile", ["divergence-theorem", "spherical"], 5, "reverse", 170, "Recover the divergence from flux through every sphere")
def divergence_from_flux_profile(rng):
    while True:
        n, a, b, r0 = rng.choice([4, 5]), nz(rng, -4, 5), nz(rng, -3, 4), rng.randint(1, 3)
        p = r0**(n - 3)
        div = 3 * a + n * b * p
        vals = [sp.Integer(div), sp.Integer(3 * a + 3 * b * p), sp.Integer(a * r0 + b * p * r0), sp.Integer(3 * a), 4 * pi * r0**2 * div]
        if div and distinct(vals):
            break
    r = sp.Symbol("r", positive=True)
    Phi = 4 * pi * a * r**3 + 4 * pi * b * r**n

    def check():
        # A radial field with this flux profile, differentiated in Cartesian coordinates at a point with rho=r0.
        rho = sp.sqrt(X**2 + Y**2 + Z**2)
        size = (Phi / (4 * pi * r**2)).subs(r, rho)
        pt = {X: R_(2 * r0, 3), Y: R_(2 * r0, 3), Z: R_(r0, 3)}
        return sum(sp.diff(size * c / rho, c).subs(pt) for c in (X, Y, Z))
    return Q(
        stem=f"The field $\\mathbf F$ has continuous partial derivatives on all of space, and its divergence depends only on the distance $\\rho$ from the origin. For every $r>0$, the outward flux of $\\mathbf F$ "
             f"through the sphere of radius $r$ centered at the origin is\n\n$$\\Phi(r)={tex(Phi)}.$$\n\nFind $\\nabla\\cdot\\mathbf F$ at the points where $\\rho={r0}$.",
        answer=vals[0],
        distractors=[(vals[1], "concept", f"This is the average divergence over the ball of radius ${r0}$, not the value on its surface."),
                     (vals[2], "concept", "This divides the flux by the area of the sphere. That gives the average normal component of the field, not its divergence."),
                     (vals[3], "concept", "This is the divergence at the origin. It is the limit of flux divided by volume as $r\\to0$."),
                     (vals[4], "formula", f"This is $\\Phi'({r0})$. It must still be divided by the area of the sphere.")],
        solution=["Let $\\delta(\\rho)$ be the divergence. The Divergence Theorem in spherical coordinates gives $\\Phi(r)=\\int_0^r\\delta(\\rho)\\,4\\pi\\rho^2\\,d\\rho$.",
                  "Differentiate with respect to $r$: $\\Phi'(r)=4\\pi r^2\\,\\delta(r)$.",
                  f"$\\Phi'(r)={tex(sp.diff(Phi, r))}$, so $\\delta(r)={tex(sp.expand(sp.diff(Phi, r) / (4 * pi * r**2)))}$.",
                  f"At $r={r0}$ the divergence is ${div}$."],
        idea="The change of flux from one sphere to a slightly larger one comes from the thin shell between them. So the divergence is the derivative of the flux divided by the area.",
        hints=["Write the flux as an integral of the divergence over a ball, one spherical shell at a time.", "How can you undo an integral with a variable upper limit?"],
        check=check)


@family("mixed.two_boxes", ["divergence-theorem", "average-value"], 4, "concept", 140, "What fluxes out of two joined boxes force")
def two_boxes(rng):
    while True:
        p, w, q, h = (rng.randint(1, 3) for _ in range(4))
        S = q * h
        V1, V = p * S, (p + w) * S
        A, B, s = V1 * rng.randint(1, 4), nz(rng, -15, 15), nz(rng, -8, 8)
        v = R_(A + B, V)
        if A + B and v.q == 1 and v != R_(A, V1):
            break
    opts = [f"At some point of $D$, $\\nabla\\cdot\\mathbf F={v}$.",
            "At every point of $D_1$, $\\nabla\\cdot\\mathbf F>0$.",
            f"At the center of $D_1$, $\\nabla\\cdot\\mathbf F={tex(R_(A, V1))}$.",
            f"The outward flux of $\\mathbf F$ through the boundary of $D$ is ${A + B - s}$.",
            f"At every point of $D$, $\\nabla\\cdot\\mathbf F={v}$."]

    def check():
        # Fields <P(x),0,0> with exactly the given fluxes. A statement must hold for all of them.
        xs = np.array([0.0, p, p + w])
        co = np.polyfit(xs, [(s - A) / S, s / S, (s + B) / S], 2)
        cubic = np.poly(xs)
        ok = [True] * 5
        for K in (0, 1, -1, 60, -60):
            P = np.polyadd(K * cubic, co)
            dP = np.polyder(P)
            assert abs(S * (np.polyval(P, p) - np.polyval(P, 0)) - A) < 1e-6 and abs(S * (np.polyval(P, p + w) - np.polyval(P, p)) - B) < 1e-6
            d1, d = np.polyval(dP, np.linspace(0, p, 2001)), np.polyval(dP, np.linspace(0, p + w, 4001))
            out = S * (np.polyval(P, p + w) - np.polyval(P, 0))
            now = [d.min() - 1e-9 <= float(v) <= d.max() + 1e-9, d1.min() > 0, abs(np.polyval(dP, p / 2) - A / V1) < 1e-7,
                   abs(out - (A + B - s)) < 1e-7, np.abs(d - float(v)).max() < 1e-7]
            ok = [x and y for x, y in zip(ok, now)]
        return ok
    return Q(
        stem=f"The boxes $D_1=[0,{p}]\\times[0,{q}]\\times[0,{h}]$ and $D_2=[{p},{p + w}]\\times[0,{q}]\\times[0,{h}]$ share a face, and $D$ is their union. "
             f"The field $\\mathbf F$ has continuous partial derivatives on all of space. Its outward flux is ${A}$ through the whole boundary of $D_1$ and ${B}$ through the whole boundary of $D_2$. "
             f"Its flux through the shared face, from $D_1$ into $D_2$, is ${s}$. Which statement must be true?",
        answer=opts[0],
        distractors=[(opts[1], "concept", "A positive total flux makes the average divergence positive. The divergence can still be negative at some points."),
                     (opts[2], "concept", "This is the average divergence over $D_1$. The value at the center can be different."),
                     (opts[3], "orientation", "The shared face counts once with each sign in the two box fluxes, so it cancels already. Nothing more is subtracted."),
                     (opts[4], "concept", "This is the average over $D$. The divergence does not have to be constant.")],
        solution=[f"On the shared face the two outward normals are opposite, so its contributions cancel. The flux out of $D$ is ${A}+({B})={A + B}$.",
                  f"The volume of $D$ is ${V}$, so the Divergence Theorem gives the average divergence $\\frac{{{A + B}}}{{{V}}}={v}$.",
                  "The divergence is continuous on the connected solid $D$, so it takes its average value at some point.", opts[0]],
        idea="The Divergence Theorem gives the average divergence. Continuity then guarantees that the average is reached somewhere, but not where.",
        hints=["What happens to the flux through the shared face when the two box fluxes are added?", "The theorem gives information about an average, not about single points."],
        check=check)


# ---------- theorem selection ----------


@family("mixed.split_field_two_theorems", ["theorem-selection", "stokes", "divergence-open"], 4, "multi-topic", 200, "Split a field so that each part has its own theorem")
def split_field_two_theorems(rng):
    while True:
        p, q, b, R = nz(rng, -4, 4), nz(rng, -4, 4), rng.randint(1, 4), rng.randint(1, 3)
        k = p + q
        st, dv = pi * k * R**2, 2 * pi * b * R**3
        vals = [st + dv, st, dv, st + 2 * dv, pi * (q - p) * R**2 + dv]
        if k and distinct(vals):
            break
    g1, g2, g3 = rng.choice([Z * sp.exp(X), Z * sp.cos(X), Z * Y**2]), rng.choice([Z * sp.exp(Y), Z * sp.sin(Y), Z * X**2]), rng.choice([X * Y * Z, X * Y, Y * Z**2])
    A = (-p * Y + g1, q * X + g2, g3)

    def check():
        curl = (sp.diff(A[2], Y) - sp.diff(A[1], Z), sp.diff(A[0], Z) - sp.diff(A[2], X), sp.diff(A[1], X) - sp.diff(A[0], Y))
        G = sp.lambdify((X, Y, Z), [c + b * t for c, t in zip(curl, (X, Y, Z))], "numpy")
        return surf_int(G, sphere(R), 0, math.pi / 2, 0, 2 * math.pi)
    pos = "\\langle x,y,z\\rangle" if b == 1 else f"{b}\\langle x,y,z\\rangle"
    return Q(
        stem=f"Let $\\mathbf A={vec(A)}$ and $\\mathbf G=\\nabla\\times\\mathbf A+{pos}$. The surface $S$ is the hemisphere $x^2+y^2+z^2={R * R}$, $z\\ge0$, "
             "without its base, with upward normal. Find $\\iint_S\\mathbf G\\cdot\\mathbf n\\,dS$.",
        answer=vals[0],
        distractors=[(vals[1], "theorem", "Stokes' Theorem handles only the curl part. The flux of the position field was left out."),
                     (vals[2], "theorem", "The flux of a curl is always zero only through a closed surface. This hemisphere is open."),
                     (vals[3], "region", "The volume of the whole ball was used instead of the half ball."),
                     (vals[4], "sign", "This uses $g_x+f_y$ instead of $g_x-f_y$ for the $z$-component of the curl.")],
        solution=[f"Split $\\mathbf G$. On the rim $z=0$, $\\mathbf A={vec((-p * Y, q * X, g3.subs(Z, 0)))}$ and $dz=0$.",
                  f"By Stokes' Theorem and then Green's Theorem in the plane, the curl part gives $\\iint_{{x^2+y^2\\le{R * R}}}({k})\\,dA={tex(st)}$.",
                  f"For ${pos}$, close $S$ with the disk $z=0$. The disk has flux $0$, because the field is tangent to it. The divergence is ${3 * b}$, so the flux is ${3 * b}\\cdot\\frac{{2}}{{3}}\\pi\\cdot{R}^3={tex(dv)}$.",
                  f"The total is ${tex(sp.expand(vals[0]))}$."],
        idea="A flux integral is linear in the field. Split the field so that each part fits the hypotheses of one theorem.",
        hints=["The field is a sum of two very different parts. Treat them separately.", "One part needs only the rim. The other part needs a solid, so the surface must be closed first."],
        check=check)


@family("mixed.one_valid_claim", ["theorem-selection", "stokes", "divergence-open", "ftli"], 5, "theorem-choice", 160, "Only one of five arguments is valid")
def one_valid_claim(rng):
    R, k = rng.randint(1, 4), rng.randint(3, 7)
    two = 2 * math.pi
    zero = lambda t: 0 * t
    up = lambda F: surf_int(F, sphere(R), 0, math.pi / 2, 0, two)
    out = lambda F: surf_int(F, sphere(R), 0, math.pi, 0, two)
    vtex = r"\left\langle\frac{-y}{x^2+y^2},\frac{x}{x^2+y^2}\right\rangle"
    # Each claim: text, claimed value, numeric value.
    true = {
        "potential": (f"The circulation of $\\langle {k}x^{{{k - 1}}}y,\\;x^{{{k}}}\\rangle$ around $C$ is $0$, because the field has a potential on the whole plane.", 0,
                      lambda: line_int(lambda x, y: (k * x**(k - 1) * y, x**k), circle(R), 0, two)),
        "curl_closed": (f"The outward flux of $\\nabla\\times\\langle yz,{k}x,xy\\rangle$ through $S$ is $0$, because $S$ is closed and the divergence of a curl is $0$.", 0,
                        lambda: out(lambda x, y, z: (x, zero(y), k - z))),
        "swap": (f"The upward flux of $\\langle 0,0,{k}\\rangle$ through $H$ is ${k * R * R}\\pi$, because its divergence is $0$, so $H$ may be replaced by the flat disk with the same rim.",
                 k * R * R * math.pi, lambda: up(lambda x, y, z: (zero(x), zero(x), zero(x) + k))),
        "far_vortex": (f"The circulation of ${vtex}$ around the circle of radius $1$ centered at $({k},0)$ is $0$, because $f_y=g_x$ on and inside this circle.", 0,
                       lambda: line_int(vortex, circle(1, k, 0), 0, two))}
    false = {
        "vortex": (f"The circulation of ${vtex}$ around $C$ is $0$, because $f_y=g_x$ wherever the field is defined.", 0, lambda: line_int(vortex, circle(R), 0, two),
                   "theorem", "The field is undefined at the origin, which is inside $C$. The circulation is $2\\pi$."),
        "inverse": (f"The outward flux of $\\frac{{{k}\\langle x,y,z\\rangle}}{{(x^2+y^2+z^2)^{{3/2}}}}$ through $S$ is $0$, because its divergence is $0$ wherever the field is defined.", 0,
                    lambda: out(lambda x, y, z: tuple(k * c / (x * x + y * y + z * z)**1.5 for c in (x, y, z))),
                    "theorem", f"The field is undefined at the origin, which is inside $S$. The flux is ${4 * k}\\pi$."),
        "open": (f"The upward flux of $\\langle 0,0,{k}\\rangle$ through $H$ is $0$, because its divergence is $0$.", 0, lambda: up(lambda x, y, z: (zero(x), zero(x), zero(x) + k)),
                 "theorem", f"$H$ is not closed, so zero divergence does not give zero flux. The flux is ${k * R * R}\\pi$."),
        "loop": (f"The circulation of $\\langle -{k}y,{k}x\\rangle$ around $C$ is $0$, because the starting point and the endpoint of $C$ are the same.", 0,
                 lambda: line_int(lambda x, y: (-k * y, k * x), circle(R), 0, two),
                 "concept", f"Equal endpoints give $0$ only for a conservative field. Here $g_x-f_y={2 * k}$ and the circulation is ${2 * k * R * R}\\pi$."),
        "curl_open": (f"The upward flux of $\\nabla\\times\\langle -{k}y,{k}x,0\\rangle$ through $H$ is $0$, because the divergence of a curl is $0$.", 0,
                      lambda: up(lambda x, y, z: (zero(x), zero(x), zero(x) + 2 * k)),
                      "theorem", f"$H$ is open. By Stokes' Theorem the flux equals the circulation around the rim, which is ${2 * k * R * R}\\pi$.")}
    good = rng.choice(sorted(true))
    names = [f for f in sorted(false) if not (good == "swap" and f == "open")]
    picks = rng.sample(names, 4)
    chosen = [true[good], *[false[f] for f in picks]]

    def check():
        return [abs(c[2]() - c[1]) < 1e-6 for c in chosen]
    reason = {"potential": f"$\\varphi=x^{{{k}}}y$ is a potential on the whole plane, so the Fundamental Theorem for Line Integrals gives $0$ on a closed curve.",
              "curl_closed": "The curl has continuous partial derivatives everywhere and $S$ is closed, so the Divergence Theorem gives $0$.",
              "swap": f"$H$ and the disk enclose a half ball where the divergence is $0$, so their upward fluxes are equal. The disk gives ${k}\\cdot\\pi\\cdot{R}^2$.",
              "far_vortex": f"The origin is outside this circle because ${k}>1$. The field is smooth on the closed disk, so Green's Theorem gives $0$."}[good]
    return Q(
        stem=f"Let $C$ be the circle $x^2+y^2={R * R}$ in the plane. Let $S$ be the full sphere $x^2+y^2+z^2={R * R}$, and let $H$ be its upper half without the base. "
             "All plane circles are counterclockwise as seen from the positive $z$-axis. Sphere fluxes are outward; hemisphere fluxes are upward. "
             "Each displayed field has its natural domain: the whole plane or space, except where its denominator vanishes. Exactly one claim is correct. Which one?",
        answer=chosen[0][0],
        distractors=[(c[0], c[3], c[4]) for c in chosen[1:]],
        solution=["Test each claim against the hypotheses of the theorem it uses: a closed curve or surface, and a field that is smooth on the whole enclosed region.",
                  *[f"A wrong claim: {c[0]} {c[4]}" for c in chosen[1:]], f"The correct claim: {chosen[0][0]} {reason}"],
        idea="Before using zero curl or zero divergence to infer a zero integral, check the theorem's domain and boundary hypotheses.",
        hints=["For each claim ask: is the curve or surface closed?", "Then ask: is the field defined at every point of the enclosed region?"],
        check=check)
